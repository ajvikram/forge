//! Context compaction. Without it, an agent on a long task linearly grows
//! its `history: Vec<ChatMessage>` until it blows the token budget — even
//! when most of that history is duplicate `fs.read` results.
//!
//! M1 W3 ships two policies, applied in order at the top of each iteration:
//!
//! 1. **Pin** — pin `keep_first` messages (system + original user task) and
//!    `keep_last` (the recent working set). Pinned messages are never
//!    touched by other policies.
//! 2. **Dedup** — when the same tool call (same `name` + identical `args`)
//!    appears more than once, the *earlier* `tool_result` messages get
//!    their content collapsed to a short stub. The structure of the
//!    conversation (assistant + tool pairs) is preserved so the LLM
//!    doesn't see a hole, but the bulky payload disappears.
//!
//! LLM-based summarization (replace a span of N messages with one summary)
//! is sketched as a `Summarizer` trait but not wired into the default
//! pipeline yet — first prove Pin + Dedup carries real long tasks.

use std::collections::HashMap;
use std::sync::Arc;

use async_trait::async_trait;
use serde::{Deserialize, Serialize};

use forge_llm::{ChatMessage, ChatRequest, Client, Role};

/// Stub written into the `content` of older duplicate `tool_result`s. The
/// LLM sees this and learns "the answer is the next time this same call
/// appears". Kept short on purpose — every byte here counts against budget.
pub const DEDUP_STUB: &str = "<compacted: see later identical call>";

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct CompactionConfig {
    /// Always retain the first `keep_first` messages. Defaults to 2
    /// (system prompt + original user task).
    pub keep_first: usize,
    /// Always retain the last `keep_last` messages — the agent's recent
    /// working set.
    pub keep_last: usize,
    /// When true, replace older duplicate `tool_result` contents with
    /// [`DEDUP_STUB`].
    pub dedup_tool_results: bool,
    /// When `Some`, the async [`Compactor::compact_with_summarizer`] path
    /// will collapse the middle range of `history` into one summary
    /// message once estimated tokens stay above this threshold after
    /// Pin+Dedup. `None` disables LLM summarization (Pin+Dedup only).
    pub summarize_above_tokens: Option<usize>,
}

impl Default for CompactionConfig {
    fn default() -> Self {
        Self {
            keep_first: 2,
            keep_last: 4,
            dedup_tool_results: true,
            // 60% of the M0 default `max_tokens_per_task` (200_000).
            summarize_above_tokens: Some(120_000),
        }
    }
}

#[derive(Debug, Clone, Default, Serialize, Deserialize, PartialEq, Eq)]
pub struct Compaction {
    pub before_messages: usize,
    pub after_messages: usize,
    pub before_tokens: usize,
    pub after_tokens: usize,
    /// Number of `tool_result` messages whose content got stubbed.
    pub deduped_messages: usize,
    /// Number of messages dropped by the LLM-summary pass (replaced by 1
    /// summary message).
    pub summarized_messages: usize,
}

impl Compaction {
    pub fn fired(&self) -> bool {
        self.deduped_messages > 0
            || self.summarized_messages > 0
            || self.after_tokens < self.before_tokens
    }
}

/// LLM-backed compaction step. Implementors take a slice of dropped
/// messages and return a one-paragraph summary that will replace them.
/// Failure is non-fatal — the caller falls back to Pin+Dedup output.
#[async_trait]
pub trait Summarizer: Send + Sync {
    async fn summarize(&self, messages: &[ChatMessage]) -> anyhow::Result<String>;
}

/// Production summarizer: reuses the run's [`Client`] with a small prompt
/// telling it to compress an agent conversation into 2–4 sentences.
pub struct LlmSummarizer {
    client: Arc<dyn Client>,
    model: String,
}

impl LlmSummarizer {
    pub fn new(client: Arc<dyn Client>, model: impl Into<String>) -> Self {
        Self {
            client,
            model: model.into(),
        }
    }
}

#[async_trait]
impl Summarizer for LlmSummarizer {
    async fn summarize(&self, msgs: &[ChatMessage]) -> anyhow::Result<String> {
        let mut transcript = String::new();
        for m in msgs {
            let role = match m.role {
                Role::System => "system",
                Role::User => "user",
                Role::Assistant => "assistant",
                Role::Tool => "tool",
            };
            let content: String = m.content.chars().take(500).collect();
            transcript.push_str(&format!("[{role}] {content}\n"));
            for tc in &m.tool_calls {
                transcript.push_str(&format!("  → call: {}({})\n", tc.name, tc.args));
            }
        }
        let req = ChatRequest {
            model: self.model.clone(),
            messages: vec![
                ChatMessage::system(
                    "You compress agent conversations. Reply with 2–4 sentences: \
                     what was learned about the code, what files were changed, what \
                     decisions were made. Skip fine details — they're recoverable \
                     via fs.read. No preamble; just the summary.",
                ),
                ChatMessage::user(format!("Summarize:\n\n{transcript}")),
            ],
            tools: vec![],
            temperature: Some(0.0),
            seed: Some(1),
        };
        let resp = self
            .client
            .complete(req)
            .await
            .map_err(|e| anyhow::anyhow!(e.to_string()))?;
        Ok(resp.content.trim().to_string())
    }
}

pub struct Compactor {
    config: CompactionConfig,
}

impl Compactor {
    pub fn new(config: CompactionConfig) -> Self {
        Self { config }
    }

    pub fn default_pipeline() -> Self {
        Self::new(CompactionConfig::default())
    }

    pub fn config(&self) -> &CompactionConfig {
        &self.config
    }

    /// Compact `history` in place. Returns metadata describing what changed.
    pub fn compact(&self, history: &mut [ChatMessage]) -> Compaction {
        let before_messages = history.len();
        let before_tokens = estimate_tokens(history);

        let pinned_first = self.config.keep_first.min(history.len());
        let pinned_last = self
            .config
            .keep_last
            .min(history.len().saturating_sub(pinned_first));

        let deduped = if self.config.dedup_tool_results {
            dedup_tool_results(history, pinned_first, pinned_last)
        } else {
            0
        };

        Compaction {
            before_messages,
            after_messages: history.len(),
            before_tokens,
            after_tokens: estimate_tokens(history),
            deduped_messages: deduped,
            summarized_messages: 0,
        }
    }

    /// Same as [`Self::compact`], plus an LLM-summary pass at the end if
    /// the token estimate still exceeds `config.summarize_above_tokens`.
    /// The summary replaces the middle (un-pinned) span of `history` with
    /// a single `Role::System` message.
    pub async fn compact_with_summarizer(
        &self,
        history: &mut Vec<ChatMessage>,
        summarizer: &dyn Summarizer,
    ) -> Compaction {
        let mut r = self.compact(history.as_mut_slice());

        let Some(threshold) = self.config.summarize_above_tokens else {
            return r;
        };
        if r.after_tokens <= threshold {
            return r;
        }

        let pinned_first = self.config.keep_first.min(history.len());
        let pinned_last_start = history.len().saturating_sub(self.config.keep_last);
        if pinned_last_start <= pinned_first + 1 {
            // Nothing usefully in the middle.
            return r;
        }

        // Slide the kept-tail boundary forward so we don't strand a
        // tool_result whose tool_call is in the dropped span.
        let mut safe_start = pinned_last_start;
        while safe_start < history.len() && history[safe_start].role == Role::Tool {
            safe_start += 1;
        }
        if safe_start <= pinned_first + 1 || safe_start >= history.len() {
            return r;
        }
        let drop_range = pinned_first..safe_start;
        let dropped: Vec<ChatMessage> = history[drop_range.clone()].to_vec();
        if dropped.is_empty() {
            return r;
        }

        let summary_text = match summarizer.summarize(&dropped).await {
            Ok(s) => s,
            Err(e) => {
                tracing::warn!(err = %e, "summarizer failed; falling back to Pin+Dedup only");
                return r;
            }
        };

        let n = dropped.len();
        let replacement = ChatMessage::system(format!(
            "## Compacted earlier turns ({n} messages)\n{summary_text}"
        ));
        history.splice(drop_range, std::iter::once(replacement));

        r.summarized_messages = n;
        r.after_messages = history.len();
        r.after_tokens = estimate_tokens(history);
        r
    }
}

/// Token estimator calibrated by real LLM `prompt_eval_count` data.
///
/// Uses `bytes / ratio` where `ratio` defaults to 4.0 (English prose) but
/// can be calibrated at runtime via [`calibrate_token_ratio`] once the
/// first LLM response returns a real `prompt_eval_count`. Code-heavy
/// conversations typically tokenize at ~3.2 bytes/token, so the calibrated
/// ratio produces more accurate compaction thresholds.
///
/// The global ratio is protected by an atomic — no lock contention on the
/// hot path.
pub fn estimate_tokens(history: &[ChatMessage]) -> usize {
    let mut bytes: usize = 0;
    for m in history {
        bytes += m.content.len();
        if let Some(ref id) = m.tool_call_id {
            bytes += id.len();
        }
        for tc in &m.tool_calls {
            bytes += tc.name.len() + tc.id.len();
            bytes += tc.args.to_string().len();
        }
    }
    let ratio_bits = TOKEN_RATIO_BITS.load(std::sync::atomic::Ordering::Relaxed);
    let ratio = f64::from_bits(ratio_bits);
    (bytes as f64 / ratio) as usize
}

/// Atomic f64 (stored as u64 bits) for the calibrated bytes-per-token ratio.
static TOKEN_RATIO_BITS: std::sync::atomic::AtomicU64 =
    std::sync::atomic::AtomicU64::new(DEFAULT_RATIO_BITS);

// f64::to_bits is not const on our MSRV (1.80); 1.83+ would let us write
// `4.0_f64.to_bits()`. The literal is verified by the test below.
const DEFAULT_RATIO_BITS: u64 = 0x4010_0000_0000_0000;

/// Calibrate the global token ratio using a real `prompt_eval_count` from
/// the LLM and the byte size of the prompt that produced it. Call this
/// once per iteration (the first few are most informative); later calls
/// nudge the ratio with exponential smoothing (alpha=0.3).
pub fn calibrate_token_ratio(prompt_bytes: usize, prompt_tokens: u32) {
    if prompt_tokens == 0 || prompt_bytes == 0 {
        return;
    }
    let observed_ratio = prompt_bytes as f64 / prompt_tokens as f64;
    // Clamp to sane range: 1.5–8.0 bytes per token.
    let clamped = observed_ratio.clamp(1.5, 8.0);

    let prev_bits = TOKEN_RATIO_BITS.load(std::sync::atomic::Ordering::Relaxed);
    let prev = f64::from_bits(prev_bits);
    let alpha = 0.3;
    let new = prev * (1.0 - alpha) + clamped * alpha;
    TOKEN_RATIO_BITS.store(new.to_bits(), std::sync::atomic::Ordering::Relaxed);
    tracing::debug!(
        observed = format!("{observed_ratio:.2}"),
        calibrated = format!("{new:.2}"),
        "calibrated token ratio"
    );
}

/// In-place: replace the `content` of earlier duplicate `tool_result`
/// messages with [`DEDUP_STUB`]. We never *drop* messages — that creates
/// an assistant_with_tool_call / tool_result pairing mismatch which most
/// LLM backends reject. Returns the number of stubbed messages.
///
/// **Pin semantics for dedup:** `keep_first` protects the head against
/// modification (typically system + original user). `keep_last` only
/// protects structure — *content rewrite* via dedup is still allowed
/// inside the recent window, because the whole point of dedup is to
/// shrink an older identical even when its newer twin is also recent.
fn dedup_tool_results(
    history: &mut [ChatMessage],
    pinned_first: usize,
    _pinned_last: usize,
) -> usize {
    // Index every tool_call across the whole conversation, keyed by id.
    let mut id_meta: HashMap<String, (String, String)> = HashMap::new();
    for m in history.iter() {
        for tc in &m.tool_calls {
            id_meta.insert(tc.id.clone(), (tc.name.clone(), tc.args.to_string()));
        }
    }

    let mut last_seen: HashMap<(String, String), usize> = HashMap::new();
    let mut to_stub: Vec<usize> = Vec::new();

    for (idx, m) in history.iter().enumerate() {
        if m.role != Role::Tool {
            continue;
        }
        let Some(id) = m.tool_call_id.as_deref() else {
            continue;
        };
        let Some(meta) = id_meta.get(id) else {
            continue;
        };
        if let Some(prev_idx) = last_seen.insert(meta.clone(), idx) {
            // Earlier identical exists at prev_idx. Stub it unless the
            // *earlier* one falls inside the keep_first region (which is
            // sacred — typically just system + original user; tool_results
            // there are rare but still protected).
            if prev_idx >= pinned_first {
                to_stub.push(prev_idx);
            }
        }
    }

    let mut stubbed = 0;
    for idx in to_stub {
        if history[idx].content == DEDUP_STUB {
            continue;
        }
        // Only rewrite if the stub is actually smaller — otherwise dedup
        // would inflate the budget on tiny tool_results.
        if history[idx].content.len() > DEDUP_STUB.len() {
            history[idx].content = DEDUP_STUB.to_string();
            stubbed += 1;
        }
    }
    stubbed
}

#[cfg(test)]
mod tests {
    use super::*;
    use forge_llm::ToolCall;
    use serde_json::json;

    #[test]
    fn default_ratio_bits_matches_4_0_to_bits() {
        // Static check that our hand-written bit literal matches 4.0_f64.
        // Bumping MSRV to 1.83+ would let us write `4.0_f64.to_bits()` directly.
        assert_eq!(DEFAULT_RATIO_BITS, 4.0_f64.to_bits());
    }

    fn tool_call(id: &str, name: &str, args: serde_json::Value) -> ToolCall {
        ToolCall {
            id: id.into(),
            name: name.into(),
            args,
        }
    }

    fn assistant_with_call(id: &str, name: &str, args: serde_json::Value) -> ChatMessage {
        let mut m = ChatMessage::assistant("");
        m.tool_calls = vec![tool_call(id, name, args)];
        m
    }

    fn tool_result(id: &str, body: &str) -> ChatMessage {
        ChatMessage::tool(id, body)
    }

    fn long_history() -> Vec<ChatMessage> {
        // system + user, then 3 fs.read pairs with same args, then 1 last turn.
        let mut h = vec![
            ChatMessage::system("system prompt"),
            ChatMessage::user("do the thing"),
        ];
        let args = json!({"path": "src/lib.rs"});
        // assistant -> tool, three times for the same args
        h.push(assistant_with_call("c1", "fs.read", args.clone()));
        h.push(tool_result(
            "c1",
            "first read result: 1000 lines of source code go here",
        ));
        h.push(assistant_with_call("c2", "fs.read", args.clone()));
        h.push(tool_result(
            "c2",
            "second read result: same 1000 lines of source code",
        ));
        h.push(assistant_with_call("c3", "fs.read", args));
        h.push(tool_result(
            "c3",
            "third read result: same as the first two",
        ));
        h.push(ChatMessage::assistant("ok done"));
        h
    }

    #[test]
    fn dedup_stubs_earlier_duplicate_tool_results() {
        let mut h = long_history();
        let comp = Compactor::default_pipeline();
        let r = comp.compact(&mut h);
        // 3 reads, 2 earlier ones should be stubbed.
        assert_eq!(r.deduped_messages, 2);
        // Confirm the LAST result still has its original content.
        let last_tool_result = h
            .iter()
            .rev()
            .find(|m| m.role == Role::Tool)
            .expect("at least one tool message");
        assert!(last_tool_result.content.contains("third read"));
        // Confirm an earlier one got stubbed.
        let stubbed_count = h.iter().filter(|m| m.content == DEDUP_STUB).count();
        assert_eq!(stubbed_count, 2);
    }

    #[test]
    fn distinct_args_are_never_deduped() {
        let mut h = vec![
            ChatMessage::system(""),
            ChatMessage::user(""),
            assistant_with_call("a", "fs.read", json!({"path": "src/lib.rs"})),
            tool_result("a", "first"),
            assistant_with_call("b", "fs.read", json!({"path": "src/main.rs"})),
            tool_result("b", "second"),
        ];
        let comp = Compactor::default_pipeline();
        let r = comp.compact(&mut h);
        assert_eq!(r.deduped_messages, 0);
    }

    #[test]
    fn pinned_first_region_is_protected() {
        // 3 reads in a row; keep_first = 4 includes the first read pair,
        // so it should be protected.
        let mut h = vec![
            ChatMessage::system(""),
            ChatMessage::user(""),
            assistant_with_call("a", "fs.read", json!({"path": "x"})),
            tool_result("a", "first result, longer than the stub on purpose"),
            assistant_with_call("b", "fs.read", json!({"path": "x"})),
            tool_result("b", "second result, also longer than the stub here"),
            assistant_with_call("c", "fs.read", json!({"path": "x"})),
            tool_result("c", "third result, latest version"),
        ];
        let cfg = CompactionConfig {
            keep_first: 4, // pins through "first" tool_result
            keep_last: 0,
            dedup_tool_results: true,
            summarize_above_tokens: None,
        };
        let comp = Compactor::new(cfg);
        comp.compact(&mut h);
        // "first" should still be intact; "second" should be stubbed.
        assert!(h[3].content.starts_with("first"));
        assert_eq!(h[5].content, DEDUP_STUB);
    }

    #[test]
    fn keep_last_preserves_structure_but_dedup_collapses_older_duplicates() {
        // keep_last protects MESSAGES (no drops, no rewrite of role/structure)
        // but dedup is allowed to rewrite the CONTENT of older identicals so
        // we actually save tokens on long repetitive runs.
        let mut h = vec![
            ChatMessage::system(""),
            ChatMessage::user(""),
            assistant_with_call("a", "fs.read", json!({"path": "x"})),
            tool_result("a", "first read result, longer than the stub"),
            assistant_with_call("b", "fs.read", json!({"path": "x"})),
            tool_result("b", "second read result, longer than the stub"),
            assistant_with_call("c", "fs.read", json!({"path": "x"})),
            tool_result("c", "third read result, the latest one we keep"),
        ];
        let cfg = CompactionConfig {
            keep_first: 0,
            keep_last: 4,
            dedup_tool_results: true,
            summarize_above_tokens: None,
        };
        let comp = Compactor::new(cfg);
        let r = comp.compact(&mut h);
        // Most recent identical is intact.
        assert_eq!(h[7].content, "third read result, the latest one we keep");
        // Older identicals are stubbed (even though one sits inside keep_last).
        assert_eq!(h[3].content, DEDUP_STUB);
        assert_eq!(h[5].content, DEDUP_STUB);
        assert_eq!(r.deduped_messages, 2);
        // Structure preserved: same number of messages, tool_calls intact.
        assert_eq!(h.len(), 8);
        assert_eq!(h[2].tool_calls.len(), 1);
    }

    #[test]
    fn estimate_tokens_is_bytes_over_four() {
        let h = vec![
            ChatMessage::system("12345678"), // 8 bytes
            ChatMessage::user("abcdabcd"),   // 8 bytes
        ];
        // bytes=16 → 4 tokens
        assert_eq!(estimate_tokens(&h), 4);
    }

    #[test]
    fn compaction_records_token_drop() {
        let mut h = long_history();
        let comp = Compactor::default_pipeline();
        let r = comp.compact(&mut h);
        assert!(r.fired());
        assert!(
            r.after_tokens < r.before_tokens,
            "after_tokens ({}) should be < before_tokens ({})",
            r.after_tokens,
            r.before_tokens
        );
    }

    struct MockSummarizer(&'static str);
    #[async_trait]
    impl Summarizer for MockSummarizer {
        async fn summarize(&self, _: &[ChatMessage]) -> anyhow::Result<String> {
            Ok(self.0.into())
        }
    }

    #[tokio::test]
    async fn summarizer_collapses_middle_when_over_threshold() {
        let mut h = vec![ChatMessage::system("sys"), ChatMessage::user("task")];
        // Stuff a big middle to push tokens past the threshold.
        for i in 0..30 {
            h.push(ChatMessage::assistant(format!("step {i} of a long run")));
        }
        h.push(ChatMessage::assistant("DONE"));
        let cfg = CompactionConfig {
            keep_first: 2,
            keep_last: 1,
            dedup_tool_results: true,
            summarize_above_tokens: Some(10),
        };
        let c = Compactor::new(cfg);
        let r = c
            .compact_with_summarizer(&mut h, &MockSummarizer("agent explored and finished"))
            .await;
        assert!(r.summarized_messages > 0);
        // Pinned bookends preserved.
        assert_eq!(h[0].content, "sys");
        assert_eq!(h[1].content, "task");
        assert!(h[2].content.contains("Compacted earlier turns"));
        assert!(h[2].content.contains("agent explored"));
        assert_eq!(h.last().unwrap().content, "DONE");
    }

    #[tokio::test]
    async fn summarizer_skipped_when_under_threshold() {
        let mut h = vec![
            ChatMessage::system("sys"),
            ChatMessage::user("task"),
            ChatMessage::assistant("DONE"),
        ];
        let cfg = CompactionConfig {
            keep_first: 2,
            keep_last: 1,
            dedup_tool_results: true,
            summarize_above_tokens: Some(10_000),
        };
        let c = Compactor::new(cfg);
        let r = c
            .compact_with_summarizer(&mut h, &MockSummarizer("never called"))
            .await;
        assert_eq!(r.summarized_messages, 0);
    }

    #[test]
    fn dedup_off_means_no_changes() {
        let mut h = long_history();
        let cfg = CompactionConfig {
            keep_first: 2,
            keep_last: 4,
            dedup_tool_results: false,
            summarize_above_tokens: None,
        };
        let comp = Compactor::new(cfg);
        let r = comp.compact(&mut h);
        assert_eq!(r.deduped_messages, 0);
        assert_eq!(r.before_tokens, r.after_tokens);
    }
}

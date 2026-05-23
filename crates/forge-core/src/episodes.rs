//! Episodic-memory orchestration for the agent loop.
//!
//! Two hook points in `run_task`:
//!
//! - **At start** ([`build_context`]): embed the user's task, retrieve top-K
//!   similar past episodes, render them as a `## Past relevant work` block
//!   to be appended to the system prompt.
//! - **At end** ([`record_episode`]): summarize the just-finished run
//!   (outcome + files touched + final assistant message) and persist it as
//!   an [`Episode`].
//!
//! Either hook is a no-op when the embedder or episode store is missing —
//! tests and offline runs work unchanged.

use std::path::PathBuf;
use std::sync::Arc;

use forge_llm::{ChatMessage, Embedder};
use forge_store::{Episode, EpisodeStore};

const DEFAULT_TOP_K: usize = 3;
const DEFAULT_MIN_SCORE: f32 = 0.55;

/// Result of preparing context for a new run. `prefix` (if `Some`) gets
/// appended to the system prompt before the user message.
pub struct RetrievedContext {
    pub prefix: Option<String>,
    pub retrieved: Vec<Episode>,
}

/// Build the optional "## Past relevant work" block for `task`. Returns
/// `None` if there are no episodes above [`DEFAULT_MIN_SCORE`] or if the
/// store / embedder is empty/unavailable.
pub async fn build_context(
    store: &dyn EpisodeStore,
    embedder: &dyn Embedder,
    task: &str,
) -> RetrievedContext {
    if store.count().unwrap_or(0) == 0 {
        return RetrievedContext {
            prefix: None,
            retrieved: vec![],
        };
    }
    let q = match embedder.embed(task).await {
        Ok(v) => v,
        Err(e) => {
            tracing::warn!(err = %e, "embed failed; skipping memory retrieval");
            return RetrievedContext {
                prefix: None,
                retrieved: vec![],
            };
        }
    };
    let hits = match store.search_similar(&q, embedder.model_id(), DEFAULT_TOP_K, DEFAULT_MIN_SCORE)
    {
        Ok(h) => h,
        Err(e) => {
            tracing::warn!(err = %e, "episode search failed");
            return RetrievedContext {
                prefix: None,
                retrieved: vec![],
            };
        }
    };
    if hits.is_empty() {
        return RetrievedContext {
            prefix: None,
            retrieved: vec![],
        };
    }
    let prefix = render_context(&hits);
    RetrievedContext {
        prefix: Some(prefix),
        retrieved: hits.into_iter().map(|(e, _)| e).collect(),
    }
}

fn render_context(hits: &[(Episode, f32)]) -> String {
    let mut s = String::from(
        "## Past relevant work\n\
         The following entries are summaries of past runs on this repository \
         that are similar to the current task. They are FYI only — verify \
         anything you rely on against the current code.\n\n",
    );
    for (i, (ep, score)) in hits.iter().enumerate() {
        let outcome = if ep.success {
            "✓ done"
        } else {
            "✗ did not finish"
        };
        s.push_str(&format!(
            "{}. (similarity {:.2}) Task: {:?}\n   Outcome: {} in {} iterations, {} tool calls\n",
            i + 1,
            score,
            ep.task,
            outcome,
            ep.iterations,
            ep.tool_calls,
        ));
        if !ep.files_touched.is_empty() {
            let names: Vec<String> = ep
                .files_touched
                .iter()
                .map(|p| p.display().to_string())
                .collect();
            s.push_str(&format!("   Files: {}\n", names.join(", ")));
        }
        if !ep.summary.trim().is_empty() {
            // Keep summary on one line, truncated.
            let one_line: String = ep.summary.split_whitespace().collect::<Vec<_>>().join(" ");
            let trimmed = if one_line.len() > 200 {
                format!("{}…", &one_line[..200])
            } else {
                one_line
            };
            s.push_str(&format!("   Note: {trimmed}\n"));
        }
        s.push('\n');
    }
    s
}

/// Compute + persist an episode at the end of a run. Silently no-ops on
/// failure — episodes are best-effort, never block the user-facing outcome.
#[allow(clippy::too_many_arguments)]
pub async fn record_episode(
    store: &dyn EpisodeStore,
    embedder: &dyn Embedder,
    run_id: &str,
    task: &str,
    model: &str,
    harness_version: &str,
    success: bool,
    iterations: u32,
    tool_calls: u32,
    files_touched: Vec<PathBuf>,
    history: &[ChatMessage],
) {
    let embedding = match embedder.embed(task).await {
        Ok(v) => v,
        Err(e) => {
            tracing::warn!(err = %e, "embed failed; episode not recorded");
            return;
        }
    };
    let summary = derive_summary(history);
    let ep = Episode {
        run_id: run_id.to_string(),
        task: task.to_string(),
        summary,
        embedding,
        embedding_model: embedder.model_id().to_string(),
        files_touched,
        success,
        iterations,
        tool_calls,
        model: model.to_string(),
        harness_version: harness_version.to_string(),
        created_at: std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map(|d| d.as_secs() as i64)
            .unwrap_or(0),
    };
    if let Err(e) = store.insert(&ep) {
        tracing::warn!(err = %e, "failed to persist episode");
    }
}

/// Build a one-paragraph summary from the conversation history. v1: take
/// the last assistant message (where the agent typically wraps up), strip
/// any tool-call JSON, and truncate.
pub fn derive_summary(history: &[ChatMessage]) -> String {
    use forge_llm::Role;
    let last_assistant = history
        .iter()
        .rev()
        .find(|m| m.role == Role::Assistant && !m.content.trim().is_empty());
    let Some(m) = last_assistant else {
        return String::new();
    };
    let text = m.content.trim();
    // If the content looks like a tool-call JSON blob (Qwen-style), skip.
    if text.starts_with('{') && text.contains("\"name\"") {
        return String::new();
    }
    // Compact whitespace + cap length.
    let joined = text.split_whitespace().collect::<Vec<_>>().join(" ");
    if joined.len() > 400 {
        format!("{}…", &joined[..400])
    } else {
        joined
    }
}

/// Convenience: a no-op episode store for tests / runs without memory.
/// `store.count()` always returns 0; `insert` is a no-op; `search_similar`
/// returns nothing.
pub struct NullEpisodeStore;

impl EpisodeStore for NullEpisodeStore {
    fn insert(&self, _e: &Episode) -> Result<(), forge_store::StoreError> {
        Ok(())
    }
    fn search_similar(
        &self,
        _q: &[f32],
        _m: &str,
        _k: usize,
        _ms: f32,
    ) -> Result<Vec<(Episode, f32)>, forge_store::StoreError> {
        Ok(vec![])
    }
    fn list_all(&self) -> Result<Vec<Episode>, forge_store::StoreError> {
        Ok(vec![])
    }
    fn forget(&self, _r: &str) -> Result<bool, forge_store::StoreError> {
        Ok(false)
    }
    fn count(&self) -> Result<usize, forge_store::StoreError> {
        Ok(0)
    }
}

/// Convenience holder so RunInputs can pass memory deps as one bundle.
#[derive(Clone)]
pub struct Memory {
    pub store: Arc<dyn EpisodeStore>,
    pub embedder: Arc<dyn Embedder>,
}

#[cfg(test)]
mod tests {
    use super::*;
    use forge_llm::{ChatMessage, MockEmbedder};
    use forge_store::SqliteEpisodeStore;
    use std::sync::Arc;

    fn make_store() -> SqliteEpisodeStore {
        let store = Arc::new(forge_store::SqliteStore::in_memory().unwrap());
        SqliteEpisodeStore::new(store)
    }

    #[tokio::test]
    async fn empty_store_returns_no_context() {
        let s = make_store();
        let e = MockEmbedder::default();
        let r = build_context(&s, &e, "add greet").await;
        assert!(r.prefix.is_none());
        assert!(r.retrieved.is_empty());
    }

    #[tokio::test]
    async fn seeded_store_returns_relevant_episode() {
        let s = make_store();
        let e = MockEmbedder::default();
        // Seed with an episode whose task overlaps the query.
        record_episode(
            &s,
            &e,
            "r1",
            "add greet function returning hello world",
            "model",
            "0.1.0",
            true,
            3,
            2,
            vec![PathBuf::from("src/lib.rs")],
            &[ChatMessage::assistant("Wrote greet, all tests pass.")],
        )
        .await;
        let r = build_context(&s, &e, "add a greet function that returns hello").await;
        assert!(
            r.prefix.is_some(),
            "expected memory context for similar task"
        );
        let p = r.prefix.unwrap();
        assert!(p.contains("Past relevant work"));
        assert!(p.contains("add greet function returning hello world"));
        assert!(p.contains("src/lib.rs"));
        assert_eq!(r.retrieved.len(), 1);
    }

    #[tokio::test]
    async fn unrelated_task_yields_no_context() {
        let s = make_store();
        let e = MockEmbedder::default();
        record_episode(
            &s,
            &e,
            "r1",
            "aaaaa",
            "model",
            "0.1.0",
            true,
            1,
            0,
            vec![],
            &[ChatMessage::assistant("done")],
        )
        .await;
        // "aaaaa" vs "zzzzz" should not score above threshold under the
        // bag-of-bytes mock embedder.
        let r = build_context(&s, &e, "zzzzz").await;
        assert!(
            r.prefix.is_none(),
            "expected no context, got: {:?}",
            r.prefix
        );
    }

    #[tokio::test]
    async fn null_store_is_a_no_op() {
        let s = NullEpisodeStore;
        let e = MockEmbedder::default();
        let r = build_context(&s, &e, "anything").await;
        assert!(r.prefix.is_none());
        assert_eq!(r.retrieved.len(), 0);
    }

    #[test]
    fn derive_summary_strips_tool_call_json() {
        let h = vec![
            ChatMessage::user("do thing"),
            ChatMessage::assistant("{\"name\": \"fs.read\", \"arguments\": {}}"),
        ];
        assert_eq!(derive_summary(&h), "");
    }

    #[test]
    fn derive_summary_takes_last_assistant_msg() {
        let h = vec![
            ChatMessage::assistant("thinking…"),
            ChatMessage::user("ok"),
            ChatMessage::assistant("Wrote it. DONE"),
        ];
        let s = derive_summary(&h);
        assert!(s.contains("Wrote it"));
    }
}

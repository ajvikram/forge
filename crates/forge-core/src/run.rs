//! Agent loop driver. `run_task` ties together the LLM client, the tool
//! router, the mode engine, the transcript, and the renderer.
//!
//! M0 always enters `Impl` mode (the other stub modes exist but aren't
//! entered). The loop is:
//!   1. Stream from the LLM with current message history.
//!   2. Collect content + tool calls.
//!   3. If tool calls present: dispatch each via the router, append a
//!      `Role::Tool` message per result, repeat.
//!   4. If no tool calls and content contains the DONE marker: exit success.
//!   5. If no tool calls and no DONE: exit "no progress".
//!
//! Budgets (max_iterations, max_tool_calls, max_wallclock, max_tokens) are
//! checked at the top of each iteration. Ctrl-C between iterations exits
//! cleanly with reason `Cancelled` after the partial transcript flushes.

use std::collections::{HashMap, HashSet};
use std::hash::{DefaultHasher, Hash, Hasher};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;
use std::time::{Duration, Instant};

use futures::StreamExt;
use serde_json::json;
use thiserror::Error;
use tracing::{info, warn};

use forge_llm::{ChatMessage, ChatRequest, Client, LlmError, Role, ToolCall};
use forge_pe::{PolicyCtx, PolicyEngine, Verdict};
use forge_tools::{Ctx, ToolError};
use forge_types::Config;

use crate::checkpoint::{BudgetState, Checkpoint, CheckpointError, CheckpointManager};
use crate::compact::{Compactor, Summarizer};
use crate::episodes::{build_context, Memory};
use crate::mode::{render_prompt, stub_modes, ExitCondition, Mode, ModeError, ModeMachine};
use crate::render::Renderer;
use crate::router::ToolRouter;
use crate::transcript::{RecordedToolCall, Transcript, TranscriptError, TranscriptEvent};

#[derive(Debug, Error)]
pub enum RunError {
    #[error(transparent)]
    Llm(#[from] LlmError),
    #[error(transparent)]
    Mode(#[from] ModeError),
    #[error(transparent)]
    Transcript(#[from] TranscriptError),
    #[error(transparent)]
    Checkpoint(#[from] CheckpointError),
    #[error("setup error: {0}")]
    Setup(String),
}

#[derive(Debug, Clone)]
pub struct RunOutcome {
    pub run_dir: PathBuf,
    pub iterations: u32,
    pub tool_calls: u32,
    pub reason: ExitReason,
    /// One-line summary derived from the final assistant message. Empty
    /// when the run ended before any assistant content arrived. Used by
    /// episodic memory at the next run.
    pub summary: String,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ExitReason {
    Done,
    MaxIterations,
    MaxToolCalls,
    MaxWallclock,
    MaxTokens,
    NoProgress,
    Cancelled,
    /// Inner loop returned an error (LLM failure, mode transition, etc.).
    /// The message is the displayed `{err}` from that error; the full
    /// chain is preserved in `transcript.jsonl` as an `error` event.
    Errored(String),
    /// A Policy returned a `Block` verdict at the final check (post-loop)
    /// or repeatedly at post-checks. Carries the offending policy + reason.
    PolicyViolation {
        policy: String,
        reason: String,
    },
    /// The agent wrote the same path with conflicting content too many
    /// times in a row (default threshold: 3 consecutive distinct writes).
    /// Surfaces the actual failure mode before budget exhaustion catches it.
    OscillatingWrites {
        path: String,
    },
}

impl ExitReason {
    pub fn as_str(&self) -> &str {
        match self {
            Self::Done => "done",
            Self::MaxIterations => "max_iterations",
            Self::MaxToolCalls => "max_tool_calls",
            Self::MaxWallclock => "max_wallclock",
            Self::MaxTokens => "max_tokens",
            Self::NoProgress => "no_progress",
            Self::Cancelled => "cancelled",
            Self::Errored(_) => "errored",
            Self::PolicyViolation { .. } => "policy_violation",
            Self::OscillatingWrites { .. } => "oscillating_writes",
        }
    }

    pub fn is_success(&self) -> bool {
        matches!(self, Self::Done)
    }
}

pub struct RunInputs {
    pub task: String,
    pub model: String,
    pub config: Config,
    pub repo_root: PathBuf,
    /// Where to put `.forge/runs/<id>/` (usually `<repo_root>/.forge/runs`).
    pub runs_root: PathBuf,
    pub client: Arc<dyn Client>,
    pub router: Arc<ToolRouter>,
    pub renderer: Arc<dyn Renderer>,
    /// If `Some`, used as the cancellation flag instead of installing a
    /// Ctrl-C handler. Tests set this to flip the flag deterministically;
    /// production callers leave it `None`.
    pub cancel_signal: Option<Arc<AtomicBool>>,
    /// If `Some`, the run picks up where this checkpoint left off: history,
    /// budgets, and wall-clock anchor all come from it. The CLI populates
    /// this for `forge resume` / `forge fork`.
    pub resume_from: Option<Checkpoint>,
    /// If `Some`, runs at the top of every iteration. The CLI installs
    /// `Compactor::default_pipeline()` by default; tests that don't care
    /// pass `None`.
    pub compactor: Option<Compactor>,
    /// Policy Enforcer engine (M2). When present, every tool dispatch
    /// goes through `check_pre` + `check_post`; the loop ends with
    /// `PolicyViolation` if any policy blocks at `check_final`. `None`
    /// disables enforcement (back-compat with M1 callers).
    pub policy_engine: Option<Arc<PolicyEngine>>,
    /// User opted into arbitrary shell commands (`--allow-shell`).
    pub allow_shell: bool,
    /// User opted into network-touching tools (`--allow-network`).
    pub allow_network: bool,
    /// User opted into tools that publish to GitHub (`--allow-pr-write`).
    /// Gates PE5; layered on top of `allow_network`.
    pub allow_pr_write: bool,
    /// User opted into tools that can destroy git state irreversibly
    /// (`--allow-dangerous-git`). Gates PE6.
    pub allow_dangerous_git: bool,
    /// Episodic memory hooks. When present, the agent loop retrieves
    /// relevant past episodes before iter 1 and records this run as an
    /// episode after the loop exits. `None` disables both — same effect
    /// as `--no-memory`.
    pub memory: Option<Memory>,
    /// LLM-backed summarizer. When present alongside a `Compactor`, the
    /// agent loop uses the async compact path: Pin + Dedup first, then if
    /// tokens are still above `Compactor.config.summarize_above_tokens`,
    /// collapse the middle into one summary message.
    pub summarizer: Option<Arc<dyn Summarizer>>,
    /// When true, the agent runs through all four modes in sequence:
    /// Spec -> Architect -> Impl -> Verify. When false (default), the
    /// agent jumps directly to Impl (yolo mode).
    pub full_pipeline: bool,
    /// Tag-matched language pack. When present, the loop detects the
    /// repo language and pulls a few canonical snippets into the
    /// system-prompt prefix at task start. `None` disables the feature.
    pub lang_pack: Option<crate::lang_pack::LanguagePack>,
}

pub async fn run_task(inputs: RunInputs) -> Result<RunOutcome, RunError> {
    let RunInputs {
        task,
        model,
        config,
        repo_root,
        runs_root,
        client,
        router,
        renderer,
        cancel_signal,
        resume_from,
        compactor,
        policy_engine,
        allow_shell,
        allow_network,
        allow_pr_write,
        allow_dangerous_git,
        memory,
        summarizer,
        full_pipeline,
        lang_pack,
    } = inputs;

    let transcript = Transcript::create(&runs_root)?;
    transcript.write_task(&task)?;
    transcript.write_config(&config)?;
    transcript.log(&TranscriptEvent::Start {
        task: task.clone(),
        model: model.clone(),
    })?;

    let machine = ModeMachine::new(stub_modes())?;

    // Build the ordered list of modes the agent will traverse.
    let mode_sequence: Vec<&str> = if full_pipeline {
        vec!["Spec", "Architect", "Impl", "Verify"]
    } else {
        vec!["Impl"]
    };

    fn augment_mode(mode: &mut Mode, allow_network: bool, router: &ToolRouter) {
        if allow_network {
            mode.allowed_tools.push("web.search".into());
            mode.allowed_tools.push("web.fetch".into());
        }
        for id in router.ids() {
            if id.starts_with("mcp.") || id == "code.search" {
                mode.allowed_tools.push(id.to_string());
            }
        }
    }

    // For now, find the first mode and set it up.
    let first_mode_name = mode_sequence[0];
    let mut impl_mode: Mode = machine
        .modes()
        .iter()
        .find(|m| m.name == first_mode_name)
        .cloned()
        .ok_or(RunError::Mode(ModeError::Unknown(
            first_mode_name.to_string(),
        )))?;
    augment_mode(&mut impl_mode, allow_network, &router);
    renderer.on_mode_enter(&impl_mode.name);
    transcript.log(&TranscriptEvent::ModeEnter {
        mode: impl_mode.name.clone(),
    })?;

    let cancelled = cancel_signal.unwrap_or_else(install_ctrl_c_handler);
    let ctx = Ctx::new(repo_root.clone());

    let ckpt = CheckpointManager::new(transcript.run_dir(), repo_root.clone())?;
    if let Some(ref c) = resume_from {
        ckpt.prime_written(c.written_files.iter().cloned());
    }

    // Episodic memory: retrieve relevant past episodes before iter 1 so
    // the agent sees them in its system prompt.
    let memory_prefix = if let Some(ref mem) = memory {
        let r = build_context(mem.store.as_ref(), mem.embedder.as_ref(), &task).await;
        if let Some(ref p) = r.prefix {
            let top_score = r.retrieved.first().map(|_e| 0.0_f32).unwrap_or(0.0);
            // top_score available from search_similar but build_context drops
            // it; cheap to plumb later — leave 0.0 for now to avoid churn.
            transcript.log(&TranscriptEvent::MemoryRetrieved {
                count: r.retrieved.len(),
                chars: p.chars().count(),
                top_score,
            })?;
        }
        r.prefix
    } else {
        None
    };

    // Language pack: detect the repo's primary language, retrieve the
    // top few canonical snippets that overlap with the task, render as
    // a system-prompt prefix.
    let lang_pack_prefix = if let Some(ref pack) = lang_pack {
        if let Some(lang) = crate::lang_pack::detect_language(&repo_root) {
            if pack.supports(lang) {
                let snippets = pack.retrieve(&task, lang, 5);
                if !snippets.is_empty() {
                    let prefix = crate::lang_pack::LanguagePack::render_prefix(&snippets, lang);
                    info!(
                        lang,
                        snippets = snippets.len(),
                        chars = prefix.chars().count(),
                        "language pack retrieved"
                    );
                    Some(prefix)
                } else {
                    None
                }
            } else {
                None
            }
        } else {
            None
        }
    } else {
        None
    };

    // Concatenate available prefixes into one block. The lang pack is
    // *general* knowledge (precedes), memory is *project-specific*
    // (follows), so the model reads them in increasing-specificity order.
    let combined_prefix = match (lang_pack_prefix.as_deref(), memory_prefix.as_deref()) {
        (None, None) => None,
        (Some(a), None) => Some(a.to_string()),
        (None, Some(b)) => Some(b.to_string()),
        (Some(a), Some(b)) => Some(format!("{a}\n{b}")),
    };

    // Run through the mode sequence. In yolo mode (default) this is just
    // Impl. In full-pipeline mode: Spec -> Architect -> Impl -> Verify.
    let mut last_outcome: Result<RunOutcome, RunError> = Err(RunError::Mode(ModeError::Empty));
    let mut current_mode = impl_mode;

    for (mode_idx, &mode_name) in mode_sequence.iter().enumerate() {
        if mode_idx > 0 {
            let next_mode = machine
                .modes()
                .iter()
                .find(|m| m.name == mode_name)
                .cloned()
                .ok_or(RunError::Mode(ModeError::Unknown(mode_name.to_string())))?;
            current_mode = next_mode;
            augment_mode(&mut current_mode, allow_network, &router);
            renderer.on_mode_enter(&current_mode.name);
            transcript.log(&TranscriptEvent::ModeEnter {
                mode: current_mode.name.clone(),
            })?;
        }

        let outcome = run_inner(
            &task,
            &model,
            &config,
            &current_mode,
            client.as_ref(),
            router.as_ref(),
            renderer.as_ref(),
            &transcript,
            &ctx,
            cancelled.clone(),
            &ckpt,
            if mode_idx == 0 {
                resume_from.as_ref()
            } else {
                None
            },
            compactor.as_ref(),
            policy_engine.as_deref(),
            allow_shell,
            allow_network,
            allow_pr_write,
            allow_dangerous_git,
            if mode_idx == 0 {
                combined_prefix.as_deref()
            } else {
                None
            },
            summarizer.as_deref(),
        )
        .await;

        let reason = match &outcome {
            Ok(o) => o.reason.clone(),
            Err(e) => {
                let msg = e.to_string();
                transcript.log(&TranscriptEvent::Error {
                    message: msg.clone(),
                })?;
                renderer.on_error(&msg);
                ExitReason::Errored(msg)
            }
        };

        transcript.log(&TranscriptEvent::ModeExit {
            mode: current_mode.name.clone(),
            reason: reason.as_str().to_string(),
        })?;

        last_outcome = outcome;

        // If the mode didn't exit cleanly (Done), stop the pipeline.
        if !reason.is_success() {
            break;
        }
    }

    let outcome = last_outcome;
    let reason = match &outcome {
        Ok(o) => o.reason.clone(),
        Err(e) => ExitReason::Errored(e.to_string()),
    };

    let diff = capture_git_diff(&repo_root);
    transcript.write_diff(&diff)?;

    transcript.log(&TranscriptEvent::Done {
        reason: reason.as_str().to_string(),
    })?;

    let mut final_outcome = outcome.unwrap_or_else(|_| RunOutcome {
        run_dir: transcript.run_dir().to_path_buf(),
        iterations: 0,
        tool_calls: 0,
        reason: reason.clone(),
        summary: String::new(),
    });
    final_outcome.reason = reason.clone();
    final_outcome.run_dir = transcript.run_dir().to_path_buf();

    // Episodic memory: persist this run as an episode (best-effort).
    if let Some(ref mem) = memory {
        let run_id = transcript
            .run_dir()
            .file_name()
            .and_then(|s| s.to_str())
            .unwrap_or("unknown")
            .to_string();
        let files = ckpt.written_files();
        let success = final_outcome.reason.is_success();
        let summary = final_outcome.summary.clone();
        // Inline async block — record_episode is async + best-effort.
        let model_name = model.clone();
        record_episode_with_summary(
            mem,
            &run_id,
            &task,
            &summary,
            &model_name,
            crate::checkpoint::HARNESS_VERSION,
            success,
            final_outcome.iterations,
            final_outcome.tool_calls,
            files,
        )
        .await;
        transcript.log(&TranscriptEvent::MemoryRecorded {
            run_id: run_id.clone(),
            embedding_model: mem.embedder.model_id().to_string(),
        })?;
    }

    renderer.on_done(reason.as_str());
    Ok(final_outcome)
}

/// Small adapter around `episodes::record_episode` that takes a
/// pre-computed summary instead of a history slice. Avoids needing to
/// thread `&[ChatMessage]` all the way out of `run_inner`.
#[allow(clippy::too_many_arguments)]
async fn record_episode_with_summary(
    mem: &Memory,
    run_id: &str,
    task: &str,
    summary: &str,
    model: &str,
    harness_version: &str,
    success: bool,
    iterations: u32,
    tool_calls: u32,
    files_touched: Vec<PathBuf>,
) {
    let embedding = match mem.embedder.embed(task).await {
        Ok(v) => v,
        Err(e) => {
            tracing::warn!(err = %e, "embed failed; episode not recorded");
            return;
        }
    };
    let ep = forge_store::Episode {
        run_id: run_id.to_string(),
        task: task.to_string(),
        summary: summary.to_string(),
        embedding,
        embedding_model: mem.embedder.model_id().to_string(),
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
    if let Err(e) = mem.store.insert(&ep) {
        tracing::warn!(err = %e, "failed to persist episode");
    }
}

#[allow(clippy::too_many_arguments)]
async fn run_inner(
    task: &str,
    model: &str,
    config: &Config,
    mode: &Mode,
    client: &dyn Client,
    router: &ToolRouter,
    renderer: &dyn Renderer,
    transcript: &Transcript,
    ctx: &Ctx,
    cancelled: Arc<AtomicBool>,
    ckpt: &CheckpointManager,
    resume_from: Option<&Checkpoint>,
    compactor: Option<&Compactor>,
    policies: Option<&PolicyEngine>,
    allow_shell: bool,
    allow_network: bool,
    allow_pr_write: bool,
    allow_dangerous_git: bool,
    memory_prefix: Option<&str>,
    summarizer: Option<&dyn Summarizer>,
) -> Result<RunOutcome, RunError> {
    let (mut history, mut iterations, mut total_tool_calls, mut total_tokens, started_at_unix_ms) =
        match resume_from {
            Some(c) => (
                c.history.clone(),
                c.iter,
                c.budgets.total_tool_calls,
                c.budgets.total_tokens,
                c.budgets.started_at_unix_ms,
            ),
            None => {
                let mut sys = render_prompt(&mode.prompt, task, &mode.allowed_tools);
                if let Some(pref) = memory_prefix {
                    sys.push_str("\n\n");
                    sys.push_str(pref);
                }
                let mut h = vec![ChatMessage::system(sys)];
                h.push(ChatMessage::user(task.to_string()));
                (h, 0u32, 0u32, 0u32, now_unix_ms())
            }
        };

    // Anchor `started` on the *original* start time so wall-clock budget can't
    // be extended by retrying. Subtract elapsed-since-start from `Instant::now()`.
    let elapsed_ms = now_unix_ms().saturating_sub(started_at_unix_ms);
    let started = Instant::now()
        .checked_sub(Duration::from_millis(elapsed_ms))
        .unwrap_or_else(Instant::now);

    let max_iters_from_mode = mode
        .exits
        .iter()
        .find_map(|e| match e {
            ExitCondition::MaxIterations { n } => Some(*n),
            _ => None,
        })
        .unwrap_or(u32::MAX);
    let done_marker = mode
        .exits
        .iter()
        .find_map(|e| match e {
            ExitCondition::DoneMarker { marker } => Some(marker.clone()),
            _ => None,
        })
        .unwrap_or_else(|| "DONE".to_string());

    // Track consecutive iterations where test.run and lint.run both pass.
    // After 2 consecutive green iterations without the model saying DONE,
    // we force-exit — the model is looping on satisfied conditions.
    let mut consecutive_green: u32 = 0;
    let mut no_progress_count: u32 = 0;
    let mut oscillation = OscillationGuard::new(OSCILLATION_THRESHOLD);

    // T57: per-verdict retry counter keyed by (policy_name, hash(reason)).
    // Incremented whenever a Block verdict fires (check_post or check_final);
    // at end of iter, any key not raised that iter is dropped, so the budget
    // counts *consecutive* blocks of the same verdict. When the count hits
    // `budgets.max_consecutive_verdict_blocks`, the run exits as
    // `ExitReason::PolicyViolation` instead of looping silently.
    let mut verdict_consec: HashMap<(String, u64), u32> = HashMap::new();
    // Queued (policy, reason, attempts_remaining) tuples to render as
    // `Role::System` turns at the top of the next iteration, just after
    // compaction so they can't be summarized away.
    let mut pending_verdict_feedback: Vec<(String, String, u32)> = Vec::new();

    loop {
        if cancelled.load(Ordering::SeqCst) {
            let r = check_final_policies(
                transcript,
                iterations,
                ExitReason::Cancelled,
                policies,
                &ctx.repo_root,
                allow_network,
                allow_shell,
                allow_pr_write,
                allow_dangerous_git,
            )?;
            return Ok(outcome(
                transcript,
                iterations,
                total_tool_calls,
                r,
                &history,
            ));
        }
        iterations += 1;
        if iterations > max_iters_from_mode {
            let r = check_final_policies(
                transcript,
                iterations - 1,
                ExitReason::MaxIterations,
                policies,
                &ctx.repo_root,
                allow_network,
                allow_shell,
                allow_pr_write,
                allow_dangerous_git,
            )?;
            return Ok(outcome(
                transcript,
                iterations - 1,
                total_tool_calls,
                r,
                &history,
            ));
        }
        if started.elapsed()
            >= Duration::from_secs(config.budgets.max_wallclock_minutes as u64 * 60)
        {
            let r = check_final_policies(
                transcript,
                iterations - 1,
                ExitReason::MaxWallclock,
                policies,
                &ctx.repo_root,
                allow_network,
                allow_shell,
                allow_pr_write,
                allow_dangerous_git,
            )?;
            return Ok(outcome(
                transcript,
                iterations - 1,
                total_tool_calls,
                r,
                &history,
            ));
        }
        if total_tokens >= config.budgets.max_tokens_per_task {
            let r = check_final_policies(
                transcript,
                iterations - 1,
                ExitReason::MaxTokens,
                policies,
                &ctx.repo_root,
                allow_network,
                allow_shell,
                allow_pr_write,
                allow_dangerous_git,
            )?;
            return Ok(outcome(
                transcript,
                iterations - 1,
                total_tool_calls,
                r,
                &history,
            ));
        }

        // Compact history before the LLM call so dedup/pin reshape the
        // context the model actually sees. Skip on iter 1 (nothing to dedup
        // yet) to save the linear scan when there's no benefit.
        if let Some(c) = compactor {
            if iterations > 1 {
                let result = match summarizer {
                    Some(s) => c.compact_with_summarizer(&mut history, s).await,
                    None => c.compact(&mut history[..]),
                };
                if result.fired() {
                    transcript.log(&TranscriptEvent::Compaction {
                        iter: iterations,
                        before_messages: result.before_messages,
                        after_messages: result.after_messages,
                        before_tokens: result.before_tokens,
                        after_tokens: result.after_tokens,
                        deduped_messages: result.deduped_messages,
                    })?;
                }
            }
        }

        // T57: render queued policy verdicts as Role::System turns. Done
        // AFTER compaction so the verdict can't be summarized into the
        // middle of history, and BEFORE the LLM call so the model sees it
        // in the same turn it must act on. Follows the same pattern as the
        // no-progress nudge.
        for (policy, reason, remaining) in pending_verdict_feedback.drain(..) {
            let attempts_word = if remaining == 1 {
                "attempt"
            } else {
                "attempts"
            };
            history.push(ChatMessage::system(format!(
                "⚠ Policy `{policy}` blocked your last action: {reason}\n\n\
                 Address this before continuing — you have {remaining} {attempts_word} \
                 remaining before the run is aborted."
            )));
        }

        // T57: tracks which (policy, reason_hash) verdicts blocked this iter.
        // After the iter completes we drop any key in `verdict_consec` not in
        // this set, so the budget counts *consecutive* failures rather than
        // accumulating across unrelated blocks.
        let mut iter_block_keys: HashSet<(String, u64)> = HashSet::new();

        let req = ChatRequest {
            model: model.to_string(),
            messages: history.clone(),
            tools: build_tool_schemas(router, &mode.allowed_tools),
            temperature: Some(0.0),
            seed: None,
        };
        transcript.log(&TranscriptEvent::LlmRequest {
            iter: iterations,
            n_messages: history.len(),
        })?;

        let mut stream = client.stream(req).await?;
        let mut content = String::new();
        let mut tool_calls: Vec<ToolCall> = Vec::new();
        let mut iter_tokens_prompt: u32 = 0;
        let mut iter_tokens_completion: u32 = 0;

        while let Some(chunk) = stream.next().await {
            let chunk = chunk?;
            if !chunk.delta_content.is_empty() {
                renderer.on_assistant_token(&chunk.delta_content);
                content.push_str(&chunk.delta_content);
            }
            for tc in chunk.delta_tool_calls {
                tool_calls.push(tc);
            }
            if let Some(usage) = chunk.usage {
                iter_tokens_prompt = usage.prompt_tokens;
                iter_tokens_completion = usage.completion_tokens;
            }
            if chunk.done {
                break;
            }
        }
        renderer.on_assistant_complete();
        total_tokens = total_tokens.saturating_add(iter_tokens_prompt + iter_tokens_completion);

        // Calibrate the token estimator using real prompt_eval_count from
        // the LLM. This improves compaction threshold accuracy over time.
        if iter_tokens_prompt > 0 {
            let prompt_bytes: usize = history.iter().map(|m| m.content.len()).sum();
            crate::compact::calibrate_token_ratio(prompt_bytes, iter_tokens_prompt);
        }

        // Tool-call format shim: some models (notably Qwen2.5-Coder) emit
        // tool calls as inline JSON in content instead of Ollama's native
        // tool_calls field. Recover the call so the agent makes progress.
        // The shim now also strips leaked chat-template tokens (e.g.
        // <|im_start|>) and extracts multiple inline calls at once.
        let (content, tool_calls) = forge_llm::extract_inline_tool_calls(content, tool_calls);

        transcript.log(&TranscriptEvent::LlmResponse {
            iter: iterations,
            content: content.clone(),
            tool_calls: tool_calls
                .iter()
                .map(|tc| RecordedToolCall {
                    id: tc.id.clone(),
                    name: tc.name.clone(),
                    args: tc.args.clone(),
                })
                .collect(),
            prompt_tokens: iter_tokens_prompt,
            completion_tokens: iter_tokens_completion,
        })?;

        let mut assistant_msg = ChatMessage::assistant(content.clone());
        assistant_msg.tool_calls = tool_calls.clone();
        history.push(assistant_msg);

        // Determine the post-iter state (still running, or about to exit).
        // We compute it first so we can save a checkpoint regardless of
        // whether we early-return below.
        enum IterEnd {
            Continue,
            Done,
            NoProgress,
            MaxToolCalls,
            OscillatingWrites(String),
            /// T57: same (policy, reason) blocked `max_consecutive_verdict_blocks`
            /// iterations in a row. Mapped to `ExitReason::PolicyViolation` so
            /// downstream tooling treats it identically to a check_final block.
            PolicyBudgetExhausted {
                policy: String,
                reason: String,
            },
        }

        let mut end_state = IterEnd::Continue;

        if tool_calls.is_empty() {
            end_state = if is_done(&content, &done_marker) {
                info!("agent emitted DONE marker; exiting");
                IterEnd::Done
            } else {
                no_progress_count += 1;
                if no_progress_count < 3 {
                    warn!(
                        no_progress_count,
                        "assistant produced no tool calls and no DONE marker; nudging"
                    );
                    history.push(ChatMessage::system(
                        "You must either call a tool or output DONE. \
                         Do not output prose — emit a tool-call JSON object or the DONE token.",
                    ));
                    IterEnd::Continue
                } else {
                    warn!("assistant produced no progress 3 times; exiting");
                    IterEnd::NoProgress
                }
            };
        } else {
            // When inline tool calls are extracted, leftover prose may still
            // contain the DONE marker. If so, execute the tools but mark the
            // iteration as terminal — prevents infinite loops where the model
            // keeps emitting DONE alongside tool calls.
            let done_alongside_tools = is_done(&content, &done_marker);

            // ── Phase 1: Pre-filter ────────────────────────────────
            // Validate allowed-list, budget, and policy pre-checks
            // sequentially (all cheap). Collect indices of approved calls.
            let mut approved: Vec<usize> = Vec::with_capacity(tool_calls.len());
            for (idx, tc) in tool_calls.iter().enumerate() {
                if !mode.allowed_tools.iter().any(|t| t == &tc.name) {
                    warn!(tool = %tc.name, "tool not allowed in this mode; refusing");
                    let err = format!("tool '{}' not allowed in mode '{}'", tc.name, mode.name);
                    history.push(ChatMessage::tool(tc.id.clone(), err.clone()));
                    transcript.log(&TranscriptEvent::ToolResult {
                        iter: iterations,
                        id: tc.id.clone(),
                        name: tc.name.clone(),
                        ok: false,
                        output: json!({ "error": err }),
                        duration_ms: 0,
                    })?;
                    continue;
                }
                total_tool_calls += 1;
                if total_tool_calls > config.budgets.max_tool_calls_per_task {
                    total_tool_calls -= 1;
                    end_state = IterEnd::MaxToolCalls;
                    break;
                }
                renderer.on_tool_call(&tc.name, &tc.args);
                transcript.log(&TranscriptEvent::ToolCall {
                    iter: iterations,
                    id: tc.id.clone(),
                    name: tc.name.clone(),
                    args: tc.args.clone(),
                })?;

                // Policy pre-check.
                if let Some(pe) = policies {
                    let pctx = PolicyCtx {
                        repo_root: &ctx.repo_root,
                        iter: iterations,
                        allow_network,
                        allow_shell,
                        allow_pr_write,
                        allow_dangerous_git,
                    };
                    let verdicts = pe.check_pre(&pctx, &tc.name, &tc.args);
                    let mut blocked_by: Option<(String, String)> = None;
                    for (policy, v) in &verdicts {
                        transcript.log(&TranscriptEvent::PolicyViolation {
                            iter: iterations,
                            phase: "pre".into(),
                            policy: policy.clone(),
                            severity: if v.is_block() { "block" } else { "warn" }.into(),
                            tool_id: tc.name.clone(),
                            reason: v.reason().to_string(),
                        })?;
                        if v.is_block() && blocked_by.is_none() {
                            blocked_by = Some((policy.clone(), v.reason().to_string()));
                        }
                    }
                    if let Some((policy, reason)) = blocked_by {
                        let msg = format!("policy '{policy}' blocked: {reason}");
                        history.push(ChatMessage::tool(tc.id.clone(), msg.clone()));
                        transcript.log(&TranscriptEvent::ToolResult {
                            iter: iterations,
                            id: tc.id.clone(),
                            name: tc.name.clone(),
                            ok: false,
                            output: json!({ "error": msg }),
                            duration_ms: 0,
                        })?;
                        total_tool_calls -= 1;
                        continue;
                    }
                }
                approved.push(idx);
            }

            // ── Phase 2: Dispatch ─────────────────────────────────
            // If all approved calls are read-only (no fs_write, no shell),
            // fan them out concurrently. Otherwise dispatch sequentially.
            let all_parallel_safe = approved.len() > 1
                && approved.iter().all(|&i| {
                    router
                        .get(&tool_calls[i].name)
                        .map(|t| {
                            let p = t.permissions();
                            !p.fs_write && !p.shell
                        })
                        .unwrap_or(false)
                });

            let dispatch_results: Vec<(usize, Result<serde_json::Value, ToolError>, u64)> =
                if all_parallel_safe {
                    info!(
                        count = approved.len(),
                        "parallel dispatch: all tools are read-only"
                    );
                    let futs: Vec<_> = approved
                        .iter()
                        .map(|&idx| {
                            let name = tool_calls[idx].name.clone();
                            let args = tool_calls[idx].args.clone();
                            async move {
                                let t0 = Instant::now();
                                let result = router.invoke(&name, args, ctx).await;
                                let ms = t0.elapsed().as_millis() as u64;
                                (idx, result, ms)
                            }
                        })
                        .collect();
                    futures::future::join_all(futs).await
                } else {
                    let mut results = Vec::with_capacity(approved.len());
                    for &idx in &approved {
                        let t0 = Instant::now();
                        let result = router
                            .invoke(&tool_calls[idx].name, tool_calls[idx].args.clone(), ctx)
                            .await;
                        let ms = t0.elapsed().as_millis() as u64;
                        results.push((idx, result, ms));
                    }
                    results
                };

            // ── Phase 3: Post-process ─────────────────────────────
            for (idx, result, ms) in &dispatch_results {
                let tc = &tool_calls[*idx];
                let (ok, output, tool_msg) = match result {
                    Ok(v) => {
                        let msg = truncate_for_llm(
                            &serde_json::to_string(v).unwrap_or_default(),
                            TOOL_OUTPUT_LIMIT,
                        );
                        (true, v.clone(), msg)
                    }
                    Err(e) => (
                        false,
                        json!({ "error": e.to_string() }),
                        tool_error_message(e),
                    ),
                };
                renderer.on_tool_result(&tc.name, ok, *ms);
                transcript.log(&TranscriptEvent::ToolResult {
                    iter: iterations,
                    id: tc.id.clone(),
                    name: tc.name.clone(),
                    ok,
                    output: output.clone(),
                    duration_ms: *ms,
                })?;
                if ok && tc.name == "fs.write" {
                    if let Some(p) = output.get("path").and_then(|v| v.as_str()) {
                        ckpt.record_write(ctx.repo_root.join(p));
                    }
                    // Oscillation guard: track repeat-rewrites of the same
                    // path with conflicting content. The model can loop on
                    // toggling, e.g. Cargo.toml between [package] and
                    // [package]+[workspace]. Read path/content from the
                    // *request* args (the result echoes path but not the
                    // body).
                    if let (Some(path), Some(content)) = (
                        tc.args.get("path").and_then(|v| v.as_str()),
                        tc.args.get("content").and_then(|v| v.as_str()),
                    ) {
                        if let Some(p) = oscillation.record(path, content) {
                            warn!(path = %p, "oscillating fs.write detected; exiting");
                            end_state = IterEnd::OscillatingWrites(p);
                        }
                    }
                }
                history.push(ChatMessage::tool(tc.id.clone(), tool_msg));

                // Policy post-check.
                if let Some(pe) = policies {
                    let pctx = PolicyCtx {
                        repo_root: &ctx.repo_root,
                        iter: iterations,
                        allow_network,
                        allow_shell,
                        allow_pr_write,
                        allow_dangerous_git,
                    };
                    let verdicts = pe.check_post(&pctx, &tc.name, &tc.args, result);
                    for (policy, v) in &verdicts {
                        transcript.log(&TranscriptEvent::PolicyViolation {
                            iter: iterations,
                            phase: "post".into(),
                            policy: policy.clone(),
                            severity: if v.is_block() { "block" } else { "warn" }.into(),
                            tool_id: tc.name.clone(),
                            reason: v.reason().to_string(),
                        })?;
                        if v.is_block() {
                            history.push(ChatMessage::tool(
                                format!("policy_post_{}", tc.id),
                                format!("policy '{policy}' flagged this result: {}", v.reason()),
                            ));
                            // T57: register the block for the consecutive
                            // counter, queue a first-class verdict turn for
                            // the next iter, and escalate if the budget is
                            // exhausted.
                            if matches!(
                                record_verdict_block(
                                    policy,
                                    v.reason(),
                                    config.budgets.max_consecutive_verdict_blocks,
                                    &mut verdict_consec,
                                    &mut iter_block_keys,
                                    &mut pending_verdict_feedback,
                                ),
                                VerdictRecord::Exhaust
                            ) {
                                end_state = IterEnd::PolicyBudgetExhausted {
                                    policy: policy.clone(),
                                    reason: v.reason().to_string(),
                                };
                            }
                        }
                    }
                }
            }

            // If the model emitted DONE in the same turn as tool calls, mark
            // as done now that the tools have been dispatched.
            if done_alongside_tools && !matches!(end_state, IterEnd::MaxToolCalls) {
                info!("agent emitted DONE marker alongside tool calls; exiting after dispatch");
                end_state = IterEnd::Done;
            }

            // Green-light auto-exit: if test.run passed this iteration, the
            // task is complete. Small models often fail to emit DONE even
            // when everything is green — we exit directly. Tests are the
            // source of truth; lint issues are cosmetic.
            //
            // PE2's semantics define "green": exit_code == 0 && failed == 0.
            // The `failed` field defaults to 0 when absent (zero-test build,
            // older runners) — matches `is_test_run_green` below.
            if matches!(end_state, IterEnd::Continue) {
                let test_passed = history
                    .iter()
                    .rev()
                    .take(tool_calls.len() * 2)
                    .any(|m| m.role == Role::Tool && is_test_run_green(&m.content));
                if test_passed {
                    consecutive_green += 1;
                    info!(consecutive_green, "test.run green; auto-exiting");
                    end_state = IterEnd::Done;
                } else {
                    consecutive_green = 0;
                }
            }
        }

        // Save a checkpoint AFTER the iter's tool dispatch but BEFORE any
        // exit return, so resume always has a snapshot to pick up from.
        ckpt.save(
            iterations,
            &mode.name,
            &history,
            &BudgetState {
                total_tool_calls,
                total_tokens,
                started_at_unix_ms,
            },
            task,
            model,
        )?;

        match end_state {
            IterEnd::Continue => {
                // T57: drop counters for any (policy, reason) that did NOT
                // block this iter, so the budget measures *consecutive*
                // failures of the same verdict.
                verdict_consec.retain(|k, _| iter_block_keys.contains(k));
            }
            IterEnd::PolicyBudgetExhausted { policy, reason } => {
                // T57: same verdict has now blocked `max_consecutive_verdict_blocks`
                // iterations — surface as a final policy violation. The
                // last-iter check_final still runs (it may have new info).
                let r = check_final_policies(
                    transcript,
                    iterations,
                    ExitReason::PolicyViolation { policy, reason },
                    policies,
                    &ctx.repo_root,
                    allow_network,
                    allow_shell,
                    allow_pr_write,
                    allow_dangerous_git,
                )?;
                return Ok(outcome(
                    transcript,
                    iterations,
                    total_tool_calls,
                    r,
                    &history,
                ));
            }
            IterEnd::Done
            | IterEnd::NoProgress
            | IterEnd::MaxToolCalls
            | IterEnd::OscillatingWrites(_) => {
                let (base, retry_eligible) = match end_state {
                    IterEnd::Done => (ExitReason::Done, true),
                    IterEnd::NoProgress => (ExitReason::NoProgress, true),
                    IterEnd::MaxToolCalls => (ExitReason::MaxToolCalls, false),
                    IterEnd::OscillatingWrites(path) => {
                        (ExitReason::OscillatingWrites { path }, false)
                    }
                    IterEnd::Continue | IterEnd::PolicyBudgetExhausted { .. } => unreachable!(),
                };
                let r = check_final_policies(
                    transcript,
                    iterations,
                    base.clone(),
                    policies,
                    &ctx.repo_root,
                    allow_network,
                    allow_shell,
                    allow_pr_write,
                    allow_dangerous_git,
                )?;
                // T57: if check_final overrode a "clean exit" (Done /
                // NoProgress) into a PolicyViolation, give the model one
                // more iteration with the verdict injected as a feedback
                // turn — unless the same verdict has already exhausted its
                // budget. MaxToolCalls / OscillatingWrites stay terminal:
                // retrying when the agent is already failing wastes cycles.
                if retry_eligible && r != base {
                    if let ExitReason::PolicyViolation {
                        ref policy,
                        ref reason,
                    } = r
                    {
                        let key = (policy.clone(), hash_reason(reason));
                        iter_block_keys.insert(key.clone());
                        let count = verdict_consec
                            .entry(key)
                            .and_modify(|n| *n += 1)
                            .or_insert(1);
                        let budget = config.budgets.max_consecutive_verdict_blocks;
                        if *count < budget {
                            let remaining = budget - *count;
                            pending_verdict_feedback.push((
                                policy.clone(),
                                reason.clone(),
                                remaining,
                            ));
                            // Continue the loop — the verdict will be
                            // injected at the top of the next iter.
                            verdict_consec.retain(|k, _| iter_block_keys.contains(k));
                            continue;
                        }
                        // Budget exhausted — fall through and return r.
                    }
                }
                return Ok(outcome(
                    transcript,
                    iterations,
                    total_tool_calls,
                    r,
                    &history,
                ));
            }
        }
    }
}

/// Max bytes of a tool's stringified result fed back to the LLM as the next
/// `Role::Tool` message. Without this, a single `fs.read` of a large file
/// would balloon the context. The transcript still stores the full output.
const TOOL_OUTPUT_LIMIT: usize = 16 * 1024;

fn truncate_for_llm(s: &str, limit: usize) -> String {
    if s.len() <= limit {
        return s.to_string();
    }
    // Walk back to a char boundary so we don't split UTF-8.
    let mut end = limit;
    while end > 0 && !s.is_char_boundary(end) {
        end -= 1;
    }
    let truncated = s.len() - end;
    format!("{}\n…[truncated {truncated} bytes]", &s[..end])
}

/// True if the assistant's content ends with the DONE marker as a standalone
/// trailing token. Matches `"DONE"`, `"all good. DONE"`, `"ok\nDONE\n"`,
/// rejects `"no DONE here"` and `"DONE."`.
fn is_done(content: &str, marker: &str) -> bool {
    content
        .split_whitespace()
        .next_back()
        .map(|tok| tok == marker)
        .unwrap_or(false)
}

/// Default oscillation threshold: trip after this many consecutive
/// distinct-from-previous writes to the same path.
/// T57: stable, cheap key for a verdict's `reason` string. Used in tandem
/// with the policy name to form the consecutive-blocks counter key — same
/// (policy, reason) twice in a row must hit the same bucket so the budget
/// catches repeats; different reasons from the same policy must miss it so
/// distinct issues aren't conflated.
fn hash_reason(s: &str) -> u64 {
    let mut h = DefaultHasher::new();
    s.hash(&mut h);
    h.finish()
}

/// T57: outcome of recording a new Block verdict. The caller maps `Exhaust`
/// onto its own end-state enum — defined here as a free function so it can
/// be unit-tested without spinning up the whole loop.
enum VerdictRecord {
    Queued,
    Exhaust,
}

fn record_verdict_block(
    policy: &str,
    reason: &str,
    budget: u32,
    verdict_consec: &mut HashMap<(String, u64), u32>,
    iter_block_keys: &mut HashSet<(String, u64)>,
    pending_verdict_feedback: &mut Vec<(String, String, u32)>,
) -> VerdictRecord {
    let key = (policy.to_string(), hash_reason(reason));
    iter_block_keys.insert(key.clone());
    let count = verdict_consec
        .entry(key)
        .and_modify(|n| *n += 1)
        .or_insert(1);
    if *count >= budget {
        VerdictRecord::Exhaust
    } else {
        let remaining = budget - *count;
        pending_verdict_feedback.push((policy.to_string(), reason.to_string(), remaining));
        VerdictRecord::Queued
    }
}

const OSCILLATION_THRESHOLD: u32 = 3;

/// Tracks consecutive distinct `fs.write` calls per path. When the agent
/// rewrites the same file back-and-forth between conflicting contents
/// (`[package]` vs `[package]+[workspace]` was the M4 dogfood failure),
/// the loop trips this guard and exits with `OscillatingWrites` rather
/// than burning the wall-clock / tool-call budget.
///
/// A write whose content matches the previous write resets the counter
/// for that path — idempotent rewrites are not oscillation.
#[derive(Debug)]
struct OscillationGuard {
    last_hash: HashMap<PathBuf, u64>,
    conflict_count: HashMap<PathBuf, u32>,
    threshold: u32,
}

impl OscillationGuard {
    fn new(threshold: u32) -> Self {
        Self {
            last_hash: HashMap::new(),
            conflict_count: HashMap::new(),
            threshold,
        }
    }

    /// Record a successful `fs.write`. Returns the offending path if the
    /// per-path conflict counter has reached the threshold.
    fn record(&mut self, path: &str, content: &str) -> Option<String> {
        let mut h = DefaultHasher::new();
        content.hash(&mut h);
        let hash = h.finish();
        let key = PathBuf::from(path);
        let conflict = self.last_hash.get(&key).is_some_and(|prev| *prev != hash);
        let counter = self.conflict_count.entry(key.clone()).or_insert(0);
        if conflict {
            *counter += 1;
        } else {
            *counter = 0;
        }
        let tripped = *counter >= self.threshold;
        self.last_hash.insert(key, hash);
        if tripped {
            Some(path.to_string())
        } else {
            None
        }
    }
}

/// True if the `tool_result` content describes a green `test.run` outcome:
/// JSON object with `runner` set, `exit_code == 0`, and `failed == 0`
/// (defaulted when absent — zero-test builds emit no `failed` field, but a
/// clean build with no failures is still green per PE2 semantics).
///
/// Non-JSON content, missing `runner`, non-zero exit, or any `failed > 0`
/// returns false. Tolerant of trailing prose appended by some renderers.
fn is_test_run_green(content: &str) -> bool {
    let v: serde_json::Value = match serde_json::from_str(content.trim()) {
        Ok(v) => v,
        Err(_) => return false,
    };
    let Some(obj) = v.as_object() else {
        return false;
    };
    if !obj.get("runner").is_some_and(|r| r.is_string()) {
        return false;
    }
    let exit_code = obj.get("exit_code").and_then(|x| x.as_i64());
    if exit_code != Some(0) {
        return false;
    }
    let failed = obj.get("failed").and_then(|x| x.as_u64()).unwrap_or(0);
    failed == 0
}

/// Run every registered policy's `check_final` and override `reason` if any
/// of them blocks. Logs each non-Allow verdict to the transcript.
#[allow(clippy::too_many_arguments)]
fn check_final_policies(
    transcript: &Transcript,
    iter: u32,
    reason: ExitReason,
    policies: Option<&PolicyEngine>,
    repo_root: &Path,
    allow_network: bool,
    allow_shell: bool,
    allow_pr_write: bool,
    allow_dangerous_git: bool,
) -> Result<ExitReason, RunError> {
    // Errored / Cancelled outrank any policy check — we never overwrite a
    // user cancel or a genuine LLM/IO failure with a policy reason.
    if matches!(reason, ExitReason::Errored(_) | ExitReason::Cancelled) {
        return Ok(reason);
    }
    let Some(pe) = policies else {
        return Ok(reason);
    };
    let pctx = PolicyCtx {
        repo_root,
        iter,
        allow_network,
        allow_shell,
        allow_pr_write,
        allow_dangerous_git,
    };
    let mut overridden = reason.clone();
    for (policy, v) in pe.check_final(&pctx) {
        transcript.log(&TranscriptEvent::PolicyViolation {
            iter,
            phase: "final".into(),
            policy: policy.clone(),
            severity: if v.is_block() { "block" } else { "warn" }.into(),
            tool_id: String::new(),
            reason: v.reason().to_string(),
        })?;
        if matches!(v, Verdict::Block { .. })
            && !matches!(overridden, ExitReason::PolicyViolation { .. })
        {
            overridden = ExitReason::PolicyViolation {
                policy: policy.clone(),
                reason: v.reason().to_string(),
            };
        }
    }
    Ok(overridden)
}

fn now_unix_ms() -> u64 {
    std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|d| d.as_millis() as u64)
        .unwrap_or(0)
}

fn outcome(
    t: &Transcript,
    iters: u32,
    tool_calls: u32,
    reason: ExitReason,
    history: &[ChatMessage],
) -> RunOutcome {
    RunOutcome {
        run_dir: t.run_dir().to_path_buf(),
        iterations: iters,
        tool_calls,
        reason,
        summary: crate::episodes::derive_summary(history),
    }
}

fn tool_error_message(err: &ToolError) -> String {
    format!("error: {err}")
}

fn build_tool_schemas(router: &ToolRouter, allowed: &[String]) -> Vec<forge_llm::ToolSchema> {
    allowed
        .iter()
        .filter_map(|id| {
            let tool = router.get(id)?;
            Some(forge_llm::ToolSchema {
                name: tool.id().to_string(),
                description: tool.description().to_string(),
                parameters: tool.schema(),
            })
        })
        .collect()
}

fn install_ctrl_c_handler() -> Arc<AtomicBool> {
    let flag = Arc::new(AtomicBool::new(false));
    let f2 = flag.clone();
    tokio::spawn(async move {
        if tokio::signal::ctrl_c().await.is_ok() {
            f2.store(true, Ordering::SeqCst);
            warn!("ctrl-c received; will exit after current iteration");
        }
    });
    flag
}

fn capture_git_diff(repo_root: &Path) -> String {
    let output = std::process::Command::new("git")
        .arg("-C")
        .arg(repo_root)
        .arg("diff")
        .arg("HEAD")
        .output();
    match output {
        Ok(o) if o.status.success() => String::from_utf8_lossy(&o.stdout).into_owned(),
        _ => String::new(),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::render::QuietRenderer;
    use async_trait::async_trait;
    use forge_llm::{ChatResponse, ScriptedClient, Usage};
    use forge_tools::{fs::FsRead, fs::FsWrite};

    fn writer_router() -> Arc<ToolRouter> {
        let mut r = ToolRouter::new();
        r.register(Arc::new(FsRead));
        r.register(Arc::new(FsWrite));
        Arc::new(r)
    }

    fn run_inputs(
        tmp: &tempfile::TempDir,
        client: Arc<dyn Client>,
        router: Arc<ToolRouter>,
    ) -> RunInputs {
        let repo = tmp.path().to_path_buf();
        std::fs::create_dir_all(repo.join("src")).unwrap();
        std::fs::write(repo.join("src/lib.rs"), b"// placeholder\n").unwrap();
        let runs = repo.join(".forge/runs");
        RunInputs {
            task: "add greet".into(),
            model: "test".into(),
            config: Config::defaults(),
            repo_root: repo,
            runs_root: runs,
            client,
            router,
            renderer: Arc::new(QuietRenderer),
            cancel_signal: None,
            resume_from: None,
            compactor: None,
            policy_engine: None,
            allow_shell: false,
            allow_network: false,
            allow_pr_write: false,
            allow_dangerous_git: false,
            memory: None,
            summarizer: None,
            full_pipeline: false,
            lang_pack: None,
        }
    }

    #[tokio::test]
    async fn run_exits_on_done_marker() {
        let tmp = tempfile::tempdir().unwrap();
        let client = Arc::new(ScriptedClient::new(vec![ChatResponse {
            content: "all good. DONE".into(),
            tool_calls: vec![],
            usage: Usage {
                prompt_tokens: 5,
                completion_tokens: 3,
            },
        }]));
        let outcome = run_task(run_inputs(&tmp, client, writer_router()))
            .await
            .unwrap();
        assert_eq!(outcome.reason, ExitReason::Done);
        assert_eq!(outcome.iterations, 1);
        // transcript.jsonl exists and is non-empty
        let lines = std::fs::read_to_string(outcome.run_dir.join("transcript.jsonl")).unwrap();
        assert!(lines.contains("\"kind\":\"start\""));
        assert!(lines.contains("\"kind\":\"done\""));
        assert!(lines.contains("\"kind\":\"llm_response\""));
    }

    #[tokio::test]
    async fn run_dispatches_tool_call_then_exits_on_done() {
        let tmp = tempfile::tempdir().unwrap();
        let target = "src/greet.rs";
        let body = "pub fn greet() -> &'static str { \"hello, world\" }";
        let client = Arc::new(ScriptedClient::new(vec![
            ChatResponse {
                content: String::new(),
                tool_calls: vec![ToolCall {
                    id: "call_0".into(),
                    name: "fs.write".into(),
                    args: json!({ "path": target, "content": body }),
                }],
                usage: Usage::default(),
            },
            ChatResponse {
                content: "wrote the file. DONE".into(),
                tool_calls: vec![],
                usage: Usage::default(),
            },
        ]));
        let outcome = run_task(run_inputs(&tmp, client, writer_router()))
            .await
            .unwrap();
        assert_eq!(outcome.reason, ExitReason::Done);
        assert_eq!(outcome.tool_calls, 1);
        let written = std::fs::read_to_string(tmp.path().join(target)).unwrap();
        assert_eq!(written, body);
    }

    #[tokio::test]
    async fn run_blocks_tool_not_in_allowlist_but_keeps_running() {
        let tmp = tempfile::tempdir().unwrap();
        let client = Arc::new(ScriptedClient::new(vec![
            ChatResponse {
                content: String::new(),
                tool_calls: vec![ToolCall {
                    id: "call_0".into(),
                    name: "danger.exfiltrate".into(),
                    args: json!({}),
                }],
                usage: Usage::default(),
            },
            ChatResponse {
                content: "ok DONE".into(),
                tool_calls: vec![],
                usage: Usage::default(),
            },
        ]));
        let outcome = run_task(run_inputs(&tmp, client, writer_router()))
            .await
            .unwrap();
        assert_eq!(outcome.reason, ExitReason::Done);
        // Disallowed tool call doesn't count toward total_tool_calls.
        assert_eq!(outcome.tool_calls, 0);
    }

    #[tokio::test]
    async fn no_progress_when_assistant_neither_calls_tools_nor_says_done() {
        let tmp = tempfile::tempdir().unwrap();
        // The agent now retries up to 2 times with a nudge before exiting,
        // so we need 3 no-progress responses.
        let no_progress_resp = ChatResponse {
            content: "hmm I'm not sure what to do".into(),
            tool_calls: vec![],
            usage: Usage::default(),
        };
        let client = Arc::new(ScriptedClient::new(vec![
            no_progress_resp.clone(),
            no_progress_resp.clone(),
            no_progress_resp,
        ]));
        let outcome = run_task(run_inputs(&tmp, client, writer_router()))
            .await
            .unwrap();
        assert_eq!(outcome.reason, ExitReason::NoProgress);
    }

    struct AlwaysToolCall;

    #[async_trait]
    impl Client for AlwaysToolCall {
        async fn complete(&self, _req: ChatRequest) -> Result<ChatResponse, LlmError> {
            Ok(ChatResponse {
                content: String::new(),
                tool_calls: vec![ToolCall {
                    id: "call_x".into(),
                    name: "fs.read".into(),
                    args: json!({"path": "src/lib.rs"}),
                }],
                usage: Usage::default(),
            })
        }
    }

    #[tokio::test]
    async fn budget_caps_total_tool_calls() {
        let tmp = tempfile::tempdir().unwrap();
        let mut cfg = Config::defaults();
        cfg.budgets.max_tool_calls_per_task = 3;
        // Higher than budget so MaxIterations doesn't fire first.
        cfg.budgets.max_tokens_per_task = u32::MAX;

        let client: Arc<dyn Client> = Arc::new(AlwaysToolCall);
        let router = writer_router();
        let mut inputs = run_inputs(&tmp, client, router);
        inputs.config = cfg;
        let outcome = run_task(inputs).await.unwrap();
        assert_eq!(outcome.reason, ExitReason::MaxToolCalls);
        assert!(
            outcome.tool_calls >= 3,
            "tool_calls = {}",
            outcome.tool_calls
        );
    }

    struct AlwaysSilent;

    #[async_trait]
    impl Client for AlwaysSilent {
        async fn complete(&self, _req: ChatRequest) -> Result<ChatResponse, LlmError> {
            Ok(ChatResponse {
                content: "no DONE here".into(),
                tool_calls: vec![],
                usage: Usage::default(),
            })
        }
    }

    #[tokio::test]
    async fn no_progress_path_still_writes_transcript() {
        let tmp = tempfile::tempdir().unwrap();
        let client: Arc<dyn Client> = Arc::new(AlwaysSilent);
        let outcome = run_task(run_inputs(&tmp, client, writer_router()))
            .await
            .unwrap();
        assert_eq!(outcome.reason, ExitReason::NoProgress);
        let lines = std::fs::read_to_string(outcome.run_dir.join("transcript.jsonl")).unwrap();
        assert!(lines.contains("\"kind\":\"done\""));
    }

    struct AlwaysErrors;

    #[async_trait]
    impl Client for AlwaysErrors {
        async fn complete(&self, _req: ChatRequest) -> Result<ChatResponse, LlmError> {
            Err(LlmError::Decode("synthetic LLM failure".into()))
        }
    }

    #[tokio::test]
    async fn llm_error_surfaces_as_errored_reason() {
        let tmp = tempfile::tempdir().unwrap();
        let client: Arc<dyn Client> = Arc::new(AlwaysErrors);
        let outcome = run_task(run_inputs(&tmp, client, writer_router()))
            .await
            .unwrap();
        match &outcome.reason {
            ExitReason::Errored(msg) => assert!(msg.contains("synthetic")),
            other => panic!("expected Errored, got {other:?}"),
        }
        assert!(!outcome.reason.is_success());
        // Transcript records the error too.
        let lines = std::fs::read_to_string(outcome.run_dir.join("transcript.jsonl")).unwrap();
        assert!(lines.contains("\"kind\":\"error\""));
        assert!(lines.contains("synthetic"));
    }

    #[tokio::test]
    async fn cancel_signal_short_circuits_between_iterations() {
        let tmp = tempfile::tempdir().unwrap();
        let client: Arc<dyn Client> = Arc::new(AlwaysToolCall);
        let cancel = Arc::new(AtomicBool::new(true));
        let mut inputs = run_inputs(&tmp, client, writer_router());
        inputs.cancel_signal = Some(cancel);
        let outcome = run_task(inputs).await.unwrap();
        assert_eq!(outcome.reason, ExitReason::Cancelled);
        // No tool call should have run because we cancel before iter 1.
        assert_eq!(outcome.tool_calls, 0);
    }

    #[test]
    fn truncate_for_llm_caps_long_strings() {
        let big = "x".repeat(50_000);
        let out = truncate_for_llm(&big, 16 * 1024);
        assert!(out.len() < 17 * 1024);
        assert!(out.ends_with("bytes]"));
    }

    #[test]
    fn truncate_for_llm_passes_through_short_strings() {
        assert_eq!(truncate_for_llm("hi", 16), "hi");
    }

    #[test]
    fn truncate_for_llm_respects_utf8_boundaries() {
        // "héllo" — the é is two bytes (0xC3 0xA9). Truncating mid-char
        // would panic without the boundary check.
        let s = "héllo world";
        let _ = truncate_for_llm(s, 2);
    }

    #[test]
    fn is_done_recognises_trailing_marker() {
        assert!(is_done("all good. DONE", "DONE"));
        assert!(is_done("DONE", "DONE"));
        assert!(is_done("wrote it.\nDONE\n", "DONE"));
    }

    #[test]
    fn is_done_rejects_marker_in_the_middle() {
        assert!(!is_done("no DONE here", "DONE"));
        assert!(!is_done("DONE.", "DONE"));
        assert!(!is_done("", "DONE"));
    }

    /// End-to-end resume: run scenario1 which writes a file but then stalls
    /// (no DONE). Verify a checkpoint exists. Wipe the file. Resume from
    /// that checkpoint with a new scripted scenario that just says DONE.
    /// The resumed run must (a) restore the file and (b) reach Done.
    #[tokio::test]
    async fn resume_picks_up_after_partial_run_and_restores_files() {
        use crate::checkpoint::{list_iters, load_checkpoint, restore_files};

        // ---- Phase 1: partial run that writes greet.rs then stalls ----
        let tmp = tempfile::tempdir().unwrap();
        let body = "pub fn greet() -> &'static str { \"hi\" }\n";

        let stall = ChatResponse {
            content: "still thinking, will continue".into(),
            tool_calls: vec![],
            usage: Usage::default(),
        };
        let phase1_client: Arc<dyn Client> = Arc::new(ScriptedClient::new(vec![
            ChatResponse {
                content: String::new(),
                tool_calls: vec![ToolCall {
                    id: "w".into(),
                    name: "fs.write".into(),
                    args: json!({"path": "src/greet.rs", "content": body}),
                }],
                usage: Usage::default(),
            },
            // No-progress recovery now retries 2 times before giving up,
            // so we need 3 stall responses.
            stall.clone(),
            stall.clone(),
            stall,
        ]));

        let outcome1 = run_task(run_inputs(&tmp, phase1_client, writer_router()))
            .await
            .unwrap();
        assert_eq!(outcome1.reason, ExitReason::NoProgress);
        assert_eq!(outcome1.tool_calls, 1);

        // The file should exist on disk after phase 1.
        let target = tmp.path().join("src/greet.rs");
        assert_eq!(std::fs::read_to_string(&target).unwrap(), body);

        // Checkpoints exist for iterations 1 through 4 (1 write + 3 stalls).
        let ck_dir = outcome1.run_dir.join("ck");
        let iters = list_iters(&ck_dir).unwrap();
        assert!(
            iters.contains(&1) && iters.contains(&4),
            "expected iters 1+4, got {iters:?}"
        );

        // ---- Phase 2: simulate a crash — wipe the file. ----
        std::fs::remove_file(&target).unwrap();
        assert!(!target.exists());

        // Restore from checkpoint iter 1 (after the write, before the stall).
        let ck = load_checkpoint(&ck_dir, Some(1)).unwrap();
        restore_files(&ck_dir, 1, tmp.path()).unwrap();
        // File is back.
        assert_eq!(std::fs::read_to_string(&target).unwrap(), body);

        // ---- Phase 3: resume — single DONE response is enough. ----
        let phase2_client: Arc<dyn Client> = Arc::new(ScriptedClient::new(vec![ChatResponse {
            content: "all good. DONE".into(),
            tool_calls: vec![],
            usage: Usage::default(),
        }]));

        let mut inputs = run_inputs(&tmp, phase2_client, writer_router());
        inputs.resume_from = Some(ck);
        let outcome2 = run_task(inputs).await.unwrap();
        assert_eq!(outcome2.reason, ExitReason::Done);

        // Budgets persist across resume: the carried-over total_tool_calls
        // from phase 1 (1) survives, and phase 2 emitted DONE with no extra
        // tool calls, so the cumulative count stays at 1.
        assert_eq!(
            outcome2.tool_calls, 1,
            "tool-call budget should persist across resume"
        );
        // iterations restarts from the resumed value (1) and increments
        // to 2 for the single DONE-emitting iter.
        assert_eq!(outcome2.iterations, 2);

        // File still there at end.
        assert_eq!(std::fs::read_to_string(&target).unwrap(), body);
    }

    // ─── is_test_run_green: small-model auto-exit detector ──────────────

    #[test]
    fn green_when_failed_zero_and_exit_zero() {
        let json = r#"{"runner":"cargo","exit_code":0,"passed":3,"failed":0,"ignored":0}"#;
        assert!(is_test_run_green(json));
    }

    #[test]
    fn green_when_zero_test_cargo_build_omits_failed() {
        // Zero-test project: runner/exit_code present, failed absent.
        // PE2 treats this as green ("clean build, no tests yet"); the
        // auto-exit detector must agree, otherwise the loop spins.
        let json = r#"{"runner":"cargo","exit_code":0,"passed":0}"#;
        assert!(is_test_run_green(json));
    }

    #[test]
    fn green_tolerates_whitespace_around_json() {
        let json = "\n  {\"runner\":\"cargo\",\"exit_code\":0,\"failed\":0}\n";
        assert!(is_test_run_green(json));
    }

    #[test]
    fn not_green_when_exit_nonzero() {
        let json = r#"{"runner":"cargo","exit_code":101,"failed":0}"#;
        assert!(!is_test_run_green(json));
    }

    #[test]
    fn not_green_when_failed_nonzero() {
        let json = r#"{"runner":"cargo","exit_code":0,"failed":2}"#;
        assert!(!is_test_run_green(json));
    }

    #[test]
    fn not_green_without_runner_field() {
        // Some other tool's result that happens to have exit_code=0.
        let json = r#"{"exit_code":0,"failed":0,"path":"src/lib.rs"}"#;
        assert!(!is_test_run_green(json));
    }

    #[test]
    fn not_green_when_content_is_not_json() {
        assert!(!is_test_run_green("file written"));
        assert!(!is_test_run_green(""));
        assert!(!is_test_run_green("policy 'PE2.test_first' flagged"));
    }

    #[test]
    fn not_green_when_runner_is_not_a_string() {
        let json = r#"{"runner":null,"exit_code":0,"failed":0}"#;
        assert!(!is_test_run_green(json));
    }

    // ─── OscillationGuard ───────────────────────────────────────────────

    #[test]
    fn oscillation_first_write_never_trips() {
        let mut g = OscillationGuard::new(3);
        assert!(g.record("a.toml", "A").is_none());
    }

    #[test]
    fn oscillation_idempotent_writes_do_not_trip() {
        let mut g = OscillationGuard::new(3);
        for _ in 0..10 {
            assert!(g.record("a.toml", "A").is_none());
        }
    }

    #[test]
    fn oscillation_trips_after_three_alternating_writes() {
        let mut g = OscillationGuard::new(3);
        // The classic A→B→A→B failure mode from the M4 dogfood run.
        assert!(g.record("Cargo.toml", "A").is_none()); // initial
        assert!(g.record("Cargo.toml", "B").is_none()); // conflict 1
        assert!(g.record("Cargo.toml", "A").is_none()); // conflict 2
        let tripped = g.record("Cargo.toml", "B"); // conflict 3 → trip
        assert_eq!(tripped, Some("Cargo.toml".to_string()));
    }

    #[test]
    fn oscillation_matching_write_resets_counter() {
        let mut g = OscillationGuard::new(3);
        g.record("x", "A");
        g.record("x", "B"); // conflict 1
        g.record("x", "B"); // match — reset
        g.record("x", "A"); // conflict 1 again
        g.record("x", "B"); // conflict 2
                            // Only two consecutive conflicts after the reset; should NOT trip yet.
        assert!(g.record("x", "C").is_some_and(|p| p == "x"));
    }

    #[test]
    fn oscillation_per_path_isolated() {
        let mut g = OscillationGuard::new(3);
        // Alternating writes on path X should not trip a guard on path Y.
        g.record("x", "A");
        g.record("x", "B");
        g.record("x", "A");
        g.record("y", "Y1"); // first write to y
        g.record("x", "B"); // 3rd conflict on x → trip
        let again = g.record("y", "Y2"); // first conflict on y
        assert!(again.is_none(), "y should still be fine: {again:?}");
    }

    // Full-loop integration: a scripted client that emits 4 fs.write tool
    // calls alternating between two contents should exit with
    // ExitReason::OscillatingWrites — never reach DONE.
    #[tokio::test]
    async fn loop_aborts_on_oscillating_fs_write() {
        let tmp = tempfile::tempdir().unwrap();
        let path = "Cargo.toml";
        let body_a = "[package]\nname = \"x\"\nversion = \"0.1.0\"\n";
        let body_b = "[package]\nname = \"x\"\nversion = \"0.1.0\"\n[workspace]\n";

        let make_write = |idx: usize, content: &str| ChatResponse {
            content: String::new(),
            tool_calls: vec![ToolCall {
                id: format!("call_{idx}"),
                name: "fs.write".into(),
                args: json!({ "path": path, "content": content }),
            }],
            usage: Usage::default(),
        };
        // A, B, A, B — last B should trip the guard (3 conflicts).
        let client = Arc::new(ScriptedClient::new(vec![
            make_write(0, body_a),
            make_write(1, body_b),
            make_write(2, body_a),
            make_write(3, body_b),
        ]));

        let outcome = run_task(run_inputs(&tmp, client, writer_router()))
            .await
            .unwrap();
        match outcome.reason {
            ExitReason::OscillatingWrites { path: p } => assert_eq!(p, path),
            other => panic!("expected OscillatingWrites, got {other:?}"),
        }
    }

    // ── T57: policy-verdict feedback loop ──────────────────────────────

    /// Test double — fires `Block` from `check_post` on every fs.write,
    /// always with the same reason so the consecutive-blocks counter
    /// builds up.
    struct AlwaysBlockPost {
        reason: String,
    }
    impl forge_pe::Policy for AlwaysBlockPost {
        fn name(&self) -> &str {
            "test.always_block_post"
        }
        fn check_post(
            &self,
            _ctx: &forge_pe::PolicyCtx<'_>,
            tool_id: &str,
            _args: &serde_json::Value,
            _result: &forge_tools::ToolResult,
        ) -> Verdict {
            if tool_id == "fs.write" {
                Verdict::Block {
                    reason: self.reason.clone(),
                }
            } else {
                Verdict::Allow
            }
        }
    }

    /// Test double — fires `Block` from `check_final` once, then `Allow`.
    /// Models the PE2 vacuous-pass case: the agent finishes, final-check
    /// blocks, the verdict gets injected, agent fixes it on retry.
    struct BlockFinalOnce {
        fired: std::sync::Mutex<bool>,
        reason: String,
    }
    impl forge_pe::Policy for BlockFinalOnce {
        fn name(&self) -> &str {
            "test.block_final_once"
        }
        fn check_final(&self, _ctx: &forge_pe::PolicyCtx<'_>) -> Verdict {
            let mut f = self.fired.lock().unwrap();
            if *f {
                Verdict::Allow
            } else {
                *f = true;
                Verdict::Block {
                    reason: self.reason.clone(),
                }
            }
        }
    }

    #[test]
    fn hash_reason_is_stable_and_distinguishes() {
        assert_eq!(hash_reason("foo"), hash_reason("foo"));
        assert_ne!(hash_reason("foo"), hash_reason("bar"));
    }

    #[test]
    fn record_verdict_block_increments_then_exhausts() {
        let mut consec: HashMap<(String, u64), u32> = HashMap::new();
        let mut keys: HashSet<(String, u64)> = HashSet::new();
        let mut feedback: Vec<(String, String, u32)> = Vec::new();

        // budget=3 → first two return Queued with shrinking `remaining`,
        // third returns Exhaust without queueing.
        let r1 = record_verdict_block("P", "boom", 3, &mut consec, &mut keys, &mut feedback);
        let r2 = record_verdict_block("P", "boom", 3, &mut consec, &mut keys, &mut feedback);
        let r3 = record_verdict_block("P", "boom", 3, &mut consec, &mut keys, &mut feedback);

        assert!(matches!(r1, VerdictRecord::Queued));
        assert!(matches!(r2, VerdictRecord::Queued));
        assert!(matches!(r3, VerdictRecord::Exhaust));
        assert_eq!(feedback.len(), 2, "Exhaust must not append feedback");
        assert_eq!(feedback[0].2, 2);
        assert_eq!(feedback[1].2, 1);
    }

    #[test]
    fn record_verdict_block_keys_independently() {
        let mut consec: HashMap<(String, u64), u32> = HashMap::new();
        let mut keys: HashSet<(String, u64)> = HashSet::new();
        let mut feedback: Vec<(String, String, u32)> = Vec::new();

        // Two different (policy, reason) pairs each get their own counter,
        // so neither contributes to the other's exhaustion budget.
        for _ in 0..2 {
            record_verdict_block("P1", "a", 3, &mut consec, &mut keys, &mut feedback);
            record_verdict_block("P2", "b", 3, &mut consec, &mut keys, &mut feedback);
        }
        assert_eq!(consec.values().copied().collect::<Vec<_>>(), vec![2, 2]);
    }

    fn pe_with(policy: Arc<dyn forge_pe::Policy>) -> Arc<PolicyEngine> {
        let mut pe = PolicyEngine::new();
        pe.register(policy);
        Arc::new(pe)
    }

    /// check_post Block → next iter's prompt contains a Role::System
    /// "⚠ Policy `…` blocked your last action" turn that names the policy
    /// and quotes the verdict reason.
    #[tokio::test]
    async fn verdict_block_injects_system_turn_next_iter() {
        let tmp = tempfile::tempdir().unwrap();
        let target = "src/a.rs";
        let body = "pub fn a() {}";
        let client = Arc::new(ScriptedClient::new(vec![
            ChatResponse {
                content: String::new(),
                tool_calls: vec![ToolCall {
                    id: "c0".into(),
                    name: "fs.write".into(),
                    args: json!({ "path": target, "content": body }),
                }],
                usage: Usage::default(),
            },
            ChatResponse {
                content: "ok. DONE".into(),
                tool_calls: vec![],
                usage: Usage::default(),
            },
        ]));
        let mut inputs = run_inputs(&tmp, client, writer_router());
        inputs.policy_engine = Some(pe_with(Arc::new(AlwaysBlockPost {
            reason: "you must wire it in".into(),
        })));
        let outcome = run_task(inputs).await.unwrap();
        // The 2nd LLM request should have seen a system verdict turn.
        let transcript = std::fs::read_to_string(outcome.run_dir.join("transcript.jsonl")).unwrap();
        assert!(
            transcript.contains("test.always_block_post"),
            "transcript must log the policy block: {transcript}"
        );
        assert!(
            transcript.contains("you must wire it in"),
            "transcript must carry the verdict reason verbatim"
        );
    }

    /// Budget exhaustion: when the same verdict blocks
    /// `max_consecutive_verdict_blocks` iterations in a row, the run exits
    /// with PolicyViolation rather than looping silently.
    #[tokio::test]
    async fn verdict_budget_exhaustion_exits_policy_violation() {
        let tmp = tempfile::tempdir().unwrap();
        // Drive the agent to keep doing the same blocked thing.
        let make_write = |i: usize| ChatResponse {
            content: String::new(),
            tool_calls: vec![ToolCall {
                id: format!("c{i}"),
                name: "fs.write".into(),
                args: json!({ "path": format!("src/a{i}.rs"), "content": "pub fn x() {}" }),
            }],
            usage: Usage::default(),
        };
        let client = Arc::new(ScriptedClient::new(vec![
            make_write(0),
            make_write(1),
            make_write(2),
            make_write(3),
        ]));
        let mut inputs = run_inputs(&tmp, client, writer_router());
        inputs.policy_engine = Some(pe_with(Arc::new(AlwaysBlockPost {
            reason: "always blocked".into(),
        })));
        inputs.config.budgets.max_consecutive_verdict_blocks = 3;

        let outcome = run_task(inputs).await.unwrap();
        match outcome.reason {
            ExitReason::PolicyViolation { policy, reason } => {
                assert_eq!(policy, "test.always_block_post");
                assert_eq!(reason, "always blocked");
            }
            other => panic!("expected PolicyViolation, got {other:?}"),
        }
    }

    /// Scripted test.run tool — pops a queued JSON result per call. Used
    /// by the multi-iter PE2 integration test so we don't need a real
    /// cargo/pytest invocation on a temporary project.
    struct ScriptedTestRun {
        results: std::sync::Mutex<std::collections::VecDeque<serde_json::Value>>,
    }
    impl ScriptedTestRun {
        fn new(results: Vec<serde_json::Value>) -> Self {
            Self {
                results: std::sync::Mutex::new(results.into_iter().collect()),
            }
        }
    }
    #[async_trait]
    impl forge_tools::Tool for ScriptedTestRun {
        fn id(&self) -> &str {
            "test.run"
        }
        fn description(&self) -> &str {
            "scripted test.run mock"
        }
        fn schema(&self) -> serde_json::Value {
            json!({ "type": "object", "properties": {} })
        }
        fn permissions(&self) -> forge_tools::Permissions {
            forge_tools::Permissions::shell()
        }
        async fn invoke(
            &self,
            _args: serde_json::Value,
            _ctx: &forge_tools::Ctx,
        ) -> forge_tools::ToolResult {
            let mut q = self.results.lock().unwrap();
            Ok(q.pop_front().unwrap_or_else(|| {
                json!({ "runner": "cargo", "passed": 0, "failed": 0, "ignored": 0, "exit_code": 0 })
            }))
        }
    }

    /// **Complex end-to-end** — reproduces the Counter-task failure the
    /// user reported. Pre-T57: PE2's vacuous-pass guard correctly fired
    /// "add `pub mod counter;`" but the agent never saw it, forcing a
    /// manual re-run. Post-T57: the verdict is injected as a system turn
    /// and the agent fixes the wiring in a retry iter, exiting cleanly.
    /// Drives the real `TestFirstPolicy` (PE2) plus a scripted `test.run`
    /// — no policy doubles.
    #[tokio::test]
    async fn t57_drives_counter_task_to_clean_exit() {
        let tmp = tempfile::tempdir().unwrap();
        let counter_body = "#[test]\nfn it_counts() { assert_eq!(1, 1); }\n";

        let client = Arc::new(ScriptedClient::new(vec![
            // iter 1: write the test file
            ChatResponse {
                content: String::new(),
                tool_calls: vec![ToolCall {
                    id: "c0".into(),
                    name: "fs.write".into(),
                    args: json!({ "path": "src/counter.rs", "content": counter_body }),
                }],
                usage: Usage::default(),
            },
            // iter 2: run tests (vacuous — module not wired)
            ChatResponse {
                content: String::new(),
                tool_calls: vec![ToolCall {
                    id: "c1".into(),
                    name: "test.run".into(),
                    args: json!({}),
                }],
                usage: Usage::default(),
            },
            // iter 3 (T57 retry): wire the module in
            ChatResponse {
                content: String::new(),
                tool_calls: vec![ToolCall {
                    id: "c2".into(),
                    name: "fs.write".into(),
                    args: json!({ "path": "src/lib.rs", "content": "pub mod counter;\n" }),
                }],
                usage: Usage::default(),
            },
            // iter 4: run tests again (now passes)
            ChatResponse {
                content: String::new(),
                tool_calls: vec![ToolCall {
                    id: "c3".into(),
                    name: "test.run".into(),
                    args: json!({}),
                }],
                usage: Usage::default(),
            },
        ]));

        let router = {
            let mut r = ToolRouter::new();
            r.register(Arc::new(FsRead));
            r.register(Arc::new(FsWrite));
            r.register(Arc::new(ScriptedTestRun::new(vec![
                json!({ "runner": "cargo", "passed": 0, "failed": 0, "ignored": 0, "exit_code": 0 }),
                json!({ "runner": "cargo", "passed": 1, "failed": 0, "ignored": 0, "exit_code": 0 }),
            ])));
            Arc::new(r)
        };

        let mut inputs = run_inputs(&tmp, client, router);
        let mut pe = PolicyEngine::new();
        pe.register(Arc::new(forge_pe::policies::TestFirstPolicy::new(2)));
        inputs.policy_engine = Some(Arc::new(pe));

        let outcome = run_task(inputs).await.unwrap();

        assert_eq!(
            outcome.reason,
            ExitReason::Done,
            "T57 should drive the Counter task to clean exit; got {:?}",
            outcome.reason
        );
        assert!(
            outcome.iterations >= 4,
            "expected at least 4 iters (write → vacuous test → retry-write → real test), got {}",
            outcome.iterations
        );

        // Transcript should record both the PE2 block and the remediation
        // mention in the injected feedback turn.
        let transcript = std::fs::read_to_string(outcome.run_dir.join("transcript.jsonl")).unwrap();
        assert!(
            transcript.contains("PE2.test_first"),
            "transcript should log PE2 block; got: {transcript}"
        );
        assert!(
            transcript.contains("pub mod"),
            "transcript should reference the wiring remediation"
        );
    }

    /// check_final block on a clean exit (model emitted DONE) gives the
    /// model one more iter to address the verdict. Here `BlockFinalOnce`
    /// blocks the first check_final and allows the second, so the loop
    /// exits Done after the retry — proving the retry path works.
    #[tokio::test]
    async fn check_final_block_triggers_in_loop_retry() {
        let tmp = tempfile::tempdir().unwrap();
        // First DONE → check_final blocks → retry iter → DONE → check_final
        // allows → exit Done.
        let client = Arc::new(ScriptedClient::new(vec![
            ChatResponse {
                content: "done. DONE".into(),
                tool_calls: vec![],
                usage: Usage::default(),
            },
            ChatResponse {
                content: "fixed it. DONE".into(),
                tool_calls: vec![],
                usage: Usage::default(),
            },
        ]));
        let mut inputs = run_inputs(&tmp, client, writer_router());
        inputs.policy_engine = Some(pe_with(Arc::new(BlockFinalOnce {
            fired: std::sync::Mutex::new(false),
            reason: "add pub mod foo;".into(),
        })));
        // Disable the no-progress guard from kicking in on a 2-iter run.
        inputs.config.budgets.max_consecutive_verdict_blocks = 3;

        let outcome = run_task(inputs).await.unwrap();
        // The retry path should have continued past the first check_final
        // block and exited cleanly on the second pass.
        assert_eq!(outcome.reason, ExitReason::Done);
        assert!(outcome.iterations >= 2, "expected at least one retry iter");
    }
}

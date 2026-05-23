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

use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;
use std::time::{Duration, Instant};

use futures::StreamExt;
use serde_json::json;
use thiserror::Error;
use tracing::{info, warn};

use forge_llm::{ChatMessage, ChatRequest, Client, LlmError, ToolCall};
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
        memory,
        summarizer,
    } = inputs;

    let transcript = Transcript::create(&runs_root)?;
    transcript.write_task(&task)?;
    transcript.write_config(&config)?;
    transcript.log(&TranscriptEvent::Start {
        task: task.clone(),
        model: model.clone(),
    })?;

    let mut machine = ModeMachine::new(stub_modes())?;
    machine.enter("Impl", "M0 enters Impl directly")?;
    let impl_mode: Mode = machine.current().clone();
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

    let outcome = run_inner(
        &task,
        &model,
        &config,
        &impl_mode,
        client.as_ref(),
        router.as_ref(),
        renderer.as_ref(),
        &transcript,
        &ctx,
        cancelled.clone(),
        &ckpt,
        resume_from.as_ref(),
        compactor.as_ref(),
        policy_engine.as_deref(),
        allow_shell,
        allow_network,
        memory_prefix.as_deref(),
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
        mode: impl_mode.name.clone(),
        reason: reason.as_str().to_string(),
    })?;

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

        // Tool-call format shim: some models (notably Qwen2.5-Coder) emit
        // tool calls as inline JSON in content instead of Ollama's native
        // tool_calls field. Recover the call so the agent makes progress.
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
        }

        let mut end_state = IterEnd::Continue;

        if tool_calls.is_empty() {
            end_state = if is_done(&content, &done_marker) {
                info!("agent emitted DONE marker; exiting");
                IterEnd::Done
            } else {
                warn!(
                    "assistant produced no tool calls and no DONE marker; exiting with no_progress"
                );
                IterEnd::NoProgress
            };
        } else {
            for tc in &tool_calls {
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

                // Policy pre-check. A Block here skips the tool entirely
                // and reports a synthetic Role::Tool message so the LLM
                // sees the refusal in its next turn.
                if let Some(pe) = policies {
                    let pctx = PolicyCtx {
                        repo_root: &ctx.repo_root,
                        iter: iterations,
                        allow_network,
                        allow_shell,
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

                let t0 = Instant::now();
                let result = router.invoke(&tc.name, tc.args.clone(), ctx).await;
                let ms = t0.elapsed().as_millis() as u64;
                let (ok, output, tool_msg) = match &result {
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
                renderer.on_tool_result(&tc.name, ok, ms);
                transcript.log(&TranscriptEvent::ToolResult {
                    iter: iterations,
                    id: tc.id.clone(),
                    name: tc.name.clone(),
                    ok,
                    output: output.clone(),
                    duration_ms: ms,
                })?;
                if ok && tc.name == "fs.write" {
                    if let Some(p) = output.get("path").and_then(|v| v.as_str()) {
                        ckpt.record_write(ctx.repo_root.join(p));
                    }
                }
                history.push(ChatMessage::tool(tc.id.clone(), tool_msg));

                // Policy post-check. A Block here is logged + appended to
                // history as a synthetic warning, but does NOT abort the
                // loop on its own — that's `check_final`'s job at exit.
                if let Some(pe) = policies {
                    let pctx = PolicyCtx {
                        repo_root: &ctx.repo_root,
                        iter: iterations,
                        allow_network,
                        allow_shell,
                    };
                    let verdicts = pe.check_post(&pctx, &tc.name, &tc.args, &result);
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
                        }
                    }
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
            IterEnd::Continue => {}
            IterEnd::Done | IterEnd::NoProgress | IterEnd::MaxToolCalls => {
                let base = match &end_state {
                    IterEnd::Done => ExitReason::Done,
                    IterEnd::NoProgress => ExitReason::NoProgress,
                    IterEnd::MaxToolCalls => ExitReason::MaxToolCalls,
                    IterEnd::Continue => unreachable!(),
                };
                let r = check_final_policies(
                    transcript,
                    iterations,
                    base,
                    policies,
                    &ctx.repo_root,
                    allow_network,
                    allow_shell,
                )?;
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

/// Run every registered policy's `check_final` and override `reason` if any
/// of them blocks. Logs each non-Allow verdict to the transcript.
fn check_final_policies(
    transcript: &Transcript,
    iter: u32,
    reason: ExitReason,
    policies: Option<&PolicyEngine>,
    repo_root: &Path,
    allow_network: bool,
    allow_shell: bool,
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
            memory: None,
            summarizer: None,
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
        let client = Arc::new(ScriptedClient::new(vec![ChatResponse {
            content: "hmm I'm not sure what to do".into(),
            tool_calls: vec![],
            usage: Usage::default(),
        }]));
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
            ChatResponse {
                content: "still thinking, will continue".into(),
                tool_calls: vec![],
                usage: Usage::default(),
            },
        ]));

        let outcome1 = run_task(run_inputs(&tmp, phase1_client, writer_router()))
            .await
            .unwrap();
        assert_eq!(outcome1.reason, ExitReason::NoProgress);
        assert_eq!(outcome1.tool_calls, 1);

        // The file should exist on disk after phase 1.
        let target = tmp.path().join("src/greet.rs");
        assert_eq!(std::fs::read_to_string(&target).unwrap(), body);

        // Checkpoints exist for iter 1 and iter 2.
        let ck_dir = outcome1.run_dir.join("ck");
        let iters = list_iters(&ck_dir).unwrap();
        assert!(
            iters.contains(&1) && iters.contains(&2),
            "expected iters 1+2, got {iters:?}"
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
}

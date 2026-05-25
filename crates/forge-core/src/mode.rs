//! Mode engine: a named state in the agent loop (Spec, Architect, Impl,
//! Verify in M0+). Each mode carries a system prompt, an allowlist of tool
//! ids, and the conditions under which it should exit.
//!
//! M0 only ever enters `Impl`; the other modes are stubs that exist so the
//! transition machinery is testable and ready for M1.

use serde::{Deserialize, Serialize};
use thiserror::Error;
use tracing::info;

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct Mode {
    pub name: String,
    /// Prompt template. Supports `{tools}` and `{task}` placeholders;
    /// see [`render_prompt`].
    pub prompt: String,
    pub allowed_tools: Vec<String>,
    pub exits: Vec<ExitCondition>,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "snake_case", tag = "kind")]
pub enum ExitCondition {
    /// Stop after N agent-loop iterations in this mode.
    MaxIterations { n: u32 },
    /// Stop when the user types `{label}` in approval prompt (M1+).
    UserApproved { label: String },
    /// Stop when the assistant's last message contains `{marker}` and there
    /// are no pending tool calls. Used by the `Impl` mode (`DONE`).
    DoneMarker { marker: String },
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Transition {
    pub from: String,
    pub to: String,
    pub reason: String,
}

#[derive(Debug)]
pub struct ModeMachine {
    modes: Vec<Mode>,
    current: usize,
    history: Vec<Transition>,
}

#[derive(Debug, Error)]
pub enum ModeError {
    #[error("no modes registered")]
    Empty,
    #[error("unknown mode: {0}")]
    Unknown(String),
}

impl ModeMachine {
    /// Build a machine. The first mode in `modes` is the initial state.
    pub fn new(modes: Vec<Mode>) -> Result<Self, ModeError> {
        if modes.is_empty() {
            return Err(ModeError::Empty);
        }
        Ok(Self {
            modes,
            current: 0,
            history: Vec::new(),
        })
    }

    pub fn modes(&self) -> &[Mode] {
        &self.modes
    }

    pub fn current(&self) -> &Mode {
        &self.modes[self.current]
    }

    pub fn history(&self) -> &[Transition] {
        &self.history
    }

    /// Transition to `name`. Returns `Unknown` if the target mode doesn't
    /// exist. Logs the transition and appends it to `history`.
    pub fn enter(&mut self, name: &str, reason: impl Into<String>) -> Result<(), ModeError> {
        let idx = self
            .modes
            .iter()
            .position(|m| m.name == name)
            .ok_or_else(|| ModeError::Unknown(name.to_string()))?;
        let from = self.modes[self.current].name.clone();
        let reason = reason.into();
        info!(from = %from, to = name, reason = %reason, "mode transition");
        self.history.push(Transition {
            from,
            to: name.to_string(),
            reason,
        });
        self.current = idx;
        Ok(())
    }
}

/// Render `{task}` and `{tools}` placeholders in a mode prompt.
pub fn render_prompt(template: &str, task: &str, tools: &[String]) -> String {
    template
        .replace("{task}", task)
        .replace("{tools}", &tools.join(", "))
}

// --- T11: stub modes for M0 ---

/// The four M0 stub modes. Only `Impl` has a real prompt; the others are
/// placeholders that satisfy the machine but aren't entered by `forge do`
/// unless `--full-pipeline` is passed (which M0 doesn't wire up).
pub fn stub_modes() -> Vec<Mode> {
    vec![
        Mode {
            name: "Spec".into(),
            prompt: SPEC_PROMPT.into(),
            allowed_tools: vec![
                "fs.read".into(),
                "fs.list".into(),
                "fs.grep".into(),
                "code.outline".into(),
            ],
            exits: vec![
                ExitCondition::DoneMarker {
                    marker: "SPEC_OK".into(),
                },
                ExitCondition::MaxIterations { n: 8 },
            ],
        },
        Mode {
            name: "Architect".into(),
            prompt: ARCHITECT_PROMPT.into(),
            allowed_tools: vec![
                "fs.read".into(),
                "fs.list".into(),
                "fs.grep".into(),
                "code.outline".into(),
            ],
            exits: vec![
                ExitCondition::DoneMarker {
                    marker: "ARCH_OK".into(),
                },
                ExitCondition::MaxIterations { n: 8 },
            ],
        },
        Mode {
            name: "Impl".into(),
            prompt: IMPL_PROMPT.into(),
            allowed_tools: vec![
                "fs.read".into(),
                "fs.write".into(),
                "fs.patch".into(),
                "fs.list".into(),
                "fs.grep".into(),
                "code.outline".into(),
                "test.run".into(),
                "lint.run".into(),
                "shell.exec".into(),
            ],
            exits: vec![
                ExitCondition::DoneMarker {
                    marker: "DONE".into(),
                },
                ExitCondition::MaxIterations { n: 64 },
            ],
        },
        Mode {
            name: "Verify".into(),
            prompt: VERIFY_PROMPT.into(),
            // Verify deliberately excludes fs.write — it cannot mutate the
            // codebase while validating it.
            allowed_tools: vec![
                "fs.read".into(),
                "fs.list".into(),
                "fs.grep".into(),
                "code.outline".into(),
                "test.run".into(),
                "lint.run".into(),
                "shell.exec".into(),
            ],
            exits: vec![
                ExitCondition::DoneMarker {
                    marker: "VERIFIED".into(),
                },
                ExitCondition::MaxIterations { n: 8 },
            ],
        },
    ]
}

const SPEC_PROMPT: &str = "You are the SPEC step of a coding agent.

Tools available: {tools}.

Task from the user: {task}

Your job is NOT to write code. Your job is to draft a numbered list of \
what the change must look like, end-state described. Keep it terse \
(2-6 items). Use the tools above (fs.read, fs.list, fs.grep, \
code.outline) to ground yourself in the existing code first if needed.

If the task is ambiguous, ask one clarifying question (a single line \
starting with `?`) and stop.

When the spec is ready, end your message with the single token SPEC_OK \
on its own line.";

const ARCHITECT_PROMPT: &str = "You are the ARCHITECT step of a coding agent.

Tools available: {tools}.

The user's task: {task}

The SPEC has been approved (see prior messages). Now draft a short \
implementation plan: which files you will touch, which new functions / \
structs / modules you will add, which tests you will write. Still no \
code — names + line-range targets are enough.

Use code.outline and fs.read to ground the plan in the actual file \
structure. Keep it terse.

When the plan is ready, end with the single token ARCH_OK on its own \
line.";

const IMPL_PROMPT: &str = "You are a coding agent. You communicate ONLY through tool calls.

Tools: {tools}
Task: {task}

RULES:
1. Do NOT output prose or explanations — only emit tool-call JSON objects.
2. Workflow: fs.read existing files → write code → test.run → lint.run {\"fix\":true} → DONE.
3. When to use fs.write vs fs.patch:
   - fs.write: Use when creating NEW files or when rewriting most of a file. Always provide the COMPLETE file content.
   - fs.patch: Use ONLY for small edits to LARGE existing files. The `old` text must match the file EXACTLY (copy-paste precision). If fs.patch fails, switch to fs.write.
4. When test.run shows 0 failures AND lint.run shows ok:true, output DONE immediately.
5. If test.run or lint.run fails, fix the issue then re-run them.
6. If you cannot fix an error after one attempt, use web.search to look up the correct solution before retrying.
7. Never re-write a file that already passes tests — move on.
8. Output the DONE token alone when finished. Do not call any tool alongside DONE.";

const VERIFY_PROMPT: &str = "You are the VERIFY step of a coding agent.

Tools available: {tools}.  Notice: you CANNOT call fs.write — verify \
mode is read-only by design.

The IMPL step finished and claimed DONE. Confirm independently:
  1. Run test.run and check it passes.
  2. Run lint.run and check it passes.
  3. Spot-check the changed files (fs.read or code.outline).

If everything passes, end with the single token VERIFIED on its own \
line. If something is broken, describe it and end the message — the \
loop will route back to IMPL.";

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn machine_starts_at_first_mode() {
        let m = ModeMachine::new(stub_modes()).unwrap();
        assert_eq!(m.current().name, "Spec");
    }

    #[test]
    fn enter_transitions_and_logs_history() {
        let mut m = ModeMachine::new(stub_modes()).unwrap();
        m.enter("Impl", "M0 skips straight to Impl").unwrap();
        assert_eq!(m.current().name, "Impl");
        assert_eq!(m.history().len(), 1);
        assert_eq!(m.history()[0].from, "Spec");
        assert_eq!(m.history()[0].to, "Impl");
    }

    #[test]
    fn unknown_mode_is_rejected() {
        let mut m = ModeMachine::new(stub_modes()).unwrap();
        let err = m.enter("Bogus", "test").unwrap_err();
        assert!(matches!(err, ModeError::Unknown(_)));
        // History unchanged on failure.
        assert!(m.history().is_empty());
        assert_eq!(m.current().name, "Spec");
    }

    #[test]
    fn empty_modes_rejected() {
        assert!(matches!(
            ModeMachine::new(vec![]).unwrap_err(),
            ModeError::Empty
        ));
    }

    #[test]
    fn impl_mode_has_done_marker_and_iteration_cap() {
        let modes = stub_modes();
        let impl_mode = modes.iter().find(|m| m.name == "Impl").unwrap();
        assert!(impl_mode.exits.iter().any(|e| matches!(
            e,
            ExitCondition::DoneMarker { marker } if marker == "DONE"
        )));
        assert!(impl_mode
            .exits
            .iter()
            .any(|e| matches!(e, ExitCondition::MaxIterations { n: 64 })));
    }

    #[test]
    fn render_prompt_substitutes_placeholders() {
        let out = render_prompt(
            "Task: {task}. Tools: {tools}.",
            "add greet",
            &["fs.read".into(), "fs.write".into()],
        );
        assert_eq!(out, "Task: add greet. Tools: fs.read, fs.write.");
    }
}

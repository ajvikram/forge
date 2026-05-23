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
            prompt: "[Spec mode — placeholder, real prompt lands in M1]".into(),
            allowed_tools: vec!["fs.read".into(), "fs.list".into(), "fs.grep".into()],
            exits: vec![ExitCondition::UserApproved {
                label: "spec".into(),
            }],
        },
        Mode {
            name: "Architect".into(),
            prompt: "[Architect mode — placeholder, real prompt lands in M1]".into(),
            allowed_tools: vec!["fs.read".into(), "fs.list".into(), "fs.grep".into()],
            exits: vec![ExitCondition::UserApproved {
                label: "architecture".into(),
            }],
        },
        Mode {
            name: "Impl".into(),
            prompt: IMPL_PROMPT.into(),
            allowed_tools: vec![
                "fs.read".into(),
                "fs.write".into(),
                "fs.list".into(),
                "fs.grep".into(),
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
            prompt: "[Verify mode — placeholder, real prompt lands in M1]".into(),
            allowed_tools: vec!["fs.read".into(), "shell.exec".into()],
            exits: vec![ExitCondition::UserApproved {
                label: "verify".into(),
            }],
        },
    ]
}

const IMPL_PROMPT: &str = "You are a local coding agent operating inside a Rust project. \
Tools available: {tools}. \
Use them to inspect and modify the repository. \
Task: {task}\n\n\
When you have completed the task, reply with the single token DONE on its own line. \
Do not reply DONE if you still need to call a tool.";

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

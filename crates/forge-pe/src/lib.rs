//! Policy Enforcer — the auditable gate around every tool dispatch.
//!
//! M2 ships four policies:
//!
//! - **PE1 — syntax on disk** ([`policies::SyntaxOnDiskPolicy`]). Complements
//!   the M1 `fs.write` syntax fuse with a post-write check that re-parses
//!   the file from disk. Catches partial writes, races, and edits made by
//!   tools other than `fs.write`.
//! - **PE2 — test-first invariant** ([`policies::TestFirstPolicy`]). Once
//!   the agent writes to a source file in a test-bearing repo, the loop
//!   must see a passing `test.run` within K iterations or it ends with
//!   `PolicyViolation`.
//! - **PE3 — shell allowlist** ([`policies::ShellAllowlistPolicy`]).
//!   Defense-in-depth check before `shell.exec` is dispatched. Backstops
//!   the in-tool allowlist with a Policy-level audit event.
//! - **PE4 — network boundary** ([`policies::NetworkBoundaryPolicy`]).
//!   Blocks every tool whose `Permissions::network` is true unless
//!   `allow_network` is set on the engine. Independent of which specific
//!   network tools exist; you flip one bit to disable the entire surface.
//! - **PE5 — pr-write boundary** ([`policies::PrWriteBoundaryPolicy`]).
//!   Same shape as PE4, but for tools that publish a change visible to
//!   other humans (PR create/comment/review/merge). Gated by
//!   `--allow-pr-write`.
//! - **PE6 — dangerous-git boundary** ([`policies::DangerousGitBoundaryPolicy`]).
//!   Same shape as PE4, but for tools that can destroy git state
//!   irreversibly (reset --hard, push --force, branch -D, merge that
//!   deletes a branch). Gated by `--allow-dangerous-git`.

pub mod policies;

use std::sync::Arc;

use serde::{Deserialize, Serialize};

use forge_tools::{ToolError, ToolResult};

/// Per-invocation context handed to every policy. Borrows live state from
/// the run loop so policies can make decisions based on iter counters,
/// repo layout, etc.
#[derive(Debug, Clone, Copy)]
pub struct PolicyCtx<'a> {
    pub repo_root: &'a std::path::Path,
    pub iter: u32,
    /// True if the user (or default config) opted into network capabilities.
    pub allow_network: bool,
    /// True if the user passed `--allow-shell` (arbitrary commands).
    pub allow_shell: bool,
    /// True if the user passed `--allow-pr-write` (PR/issue create, comment,
    /// review, merge — anything that publishes to the GitHub UI).
    pub allow_pr_write: bool,
    /// True if the user passed `--allow-dangerous-git` (reset --hard,
    /// push --force, branch -D, PR merge with branch deletion).
    pub allow_dangerous_git: bool,
}

/// What a policy says about a tool invocation.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "verdict", rename_all = "snake_case")]
pub enum Verdict {
    /// Policy doesn't object.
    Allow,
    /// Policy *would* object but is in non-fatal mode. Loop continues; the
    /// transcript records a warning.
    Warn { reason: String },
    /// Policy blocks. For a `check_pre` verdict the tool is not dispatched.
    /// For a `check_post` verdict the run ends with `PolicyViolation`.
    Block { reason: String },
}

impl Verdict {
    pub fn is_block(&self) -> bool {
        matches!(self, Verdict::Block { .. })
    }
    pub fn is_warn(&self) -> bool {
        matches!(self, Verdict::Warn { .. })
    }
    pub fn reason(&self) -> &str {
        match self {
            Verdict::Allow => "",
            Verdict::Warn { reason } | Verdict::Block { reason } => reason,
        }
    }
}

/// The thing a policy operates on. We're explicit about pre vs post so a
/// policy can short-circuit before the tool runs (no side effects yet) or
/// validate after (e.g. re-parse the freshly-written file).
pub trait Policy: Send + Sync {
    fn name(&self) -> &str;

    fn check_pre(
        &self,
        _ctx: &PolicyCtx<'_>,
        _tool_id: &str,
        _args: &serde_json::Value,
    ) -> Verdict {
        Verdict::Allow
    }

    fn check_post(
        &self,
        _ctx: &PolicyCtx<'_>,
        _tool_id: &str,
        _args: &serde_json::Value,
        _result: &ToolResult,
    ) -> Verdict {
        Verdict::Allow
    }

    /// Called once at end of run, after the last iteration. Lets stateful
    /// policies fire their final verdict (e.g. test-first noticing that a
    /// write was never followed by a passing test).
    fn check_final(&self, _ctx: &PolicyCtx<'_>) -> Verdict {
        Verdict::Allow
    }
}

/// Holds the registered policies + dispatches checks.
pub struct PolicyEngine {
    policies: Vec<Arc<dyn Policy>>,
}

impl Default for PolicyEngine {
    fn default() -> Self {
        Self::new()
    }
}

impl PolicyEngine {
    pub fn new() -> Self {
        Self {
            policies: Vec::new(),
        }
    }

    pub fn register(&mut self, p: Arc<dyn Policy>) {
        self.policies.push(p);
    }

    pub fn len(&self) -> usize {
        self.policies.len()
    }
    pub fn is_empty(&self) -> bool {
        self.policies.is_empty()
    }

    pub fn check_pre(
        &self,
        ctx: &PolicyCtx<'_>,
        tool_id: &str,
        args: &serde_json::Value,
    ) -> Vec<(String, Verdict)> {
        self.policies
            .iter()
            .map(|p| (p.name().to_string(), p.check_pre(ctx, tool_id, args)))
            .filter(|(_, v)| !matches!(v, Verdict::Allow))
            .collect()
    }

    pub fn check_post(
        &self,
        ctx: &PolicyCtx<'_>,
        tool_id: &str,
        args: &serde_json::Value,
        result: &ToolResult,
    ) -> Vec<(String, Verdict)> {
        self.policies
            .iter()
            .map(|p| {
                (
                    p.name().to_string(),
                    p.check_post(ctx, tool_id, args, result),
                )
            })
            .filter(|(_, v)| !matches!(v, Verdict::Allow))
            .collect()
    }

    pub fn check_final(&self, ctx: &PolicyCtx<'_>) -> Vec<(String, Verdict)> {
        self.policies
            .iter()
            .map(|p| (p.name().to_string(), p.check_final(ctx)))
            .filter(|(_, v)| !matches!(v, Verdict::Allow))
            .collect()
    }
}

/// Helper: build a synthetic `ToolError::Other` from a blocked verdict so
/// the agent loop can append it to the conversation as a tool result.
pub fn verdict_to_error(policy_name: &str, v: &Verdict) -> ToolError {
    ToolError::Other(format!("policy '{policy_name}' blocked: {}", v.reason()))
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    struct AlwaysBlock(&'static str, &'static str);
    impl Policy for AlwaysBlock {
        fn name(&self) -> &str {
            self.0
        }
        fn check_pre(&self, _: &PolicyCtx<'_>, _: &str, _: &serde_json::Value) -> Verdict {
            Verdict::Block {
                reason: self.1.into(),
            }
        }
    }

    fn ctx() -> PolicyCtx<'static> {
        PolicyCtx {
            repo_root: std::path::Path::new("/tmp"),
            iter: 0,
            allow_network: false,
            allow_shell: false,
            allow_pr_write: false,
            allow_dangerous_git: false,
        }
    }

    #[test]
    fn empty_engine_yields_no_verdicts() {
        let e = PolicyEngine::new();
        assert!(e.check_pre(&ctx(), "fs.read", &json!({})).is_empty());
    }

    #[test]
    fn registered_policies_emit_their_verdicts() {
        let mut e = PolicyEngine::new();
        e.register(Arc::new(AlwaysBlock("p1", "nope")));
        let v = e.check_pre(&ctx(), "fs.read", &json!({}));
        assert_eq!(v.len(), 1);
        assert_eq!(v[0].0, "p1");
        assert!(v[0].1.is_block());
        assert_eq!(v[0].1.reason(), "nope");
    }

    #[test]
    fn allow_verdicts_are_filtered_out() {
        struct AllowAll;
        impl Policy for AllowAll {
            fn name(&self) -> &str {
                "allow"
            }
        }
        let mut e = PolicyEngine::new();
        e.register(Arc::new(AllowAll));
        e.register(Arc::new(AlwaysBlock("block", "boom")));
        let v = e.check_pre(&ctx(), "fs.read", &json!({}));
        assert_eq!(v.len(), 1);
        assert_eq!(v[0].0, "block");
    }
}

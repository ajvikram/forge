//! Tool trait + builtin tools (filesystem, shell).
//!
//! The `Tool` trait is the boundary between the LLM-facing world (which
//! sees only JSON arguments) and the host-facing world (which actually
//! reads files, spawns processes, etc.). Each builtin tool lives in its
//! own submodule.
//!
//! # M0 tool surface
//!
//! [`DEFAULT_ENABLED_TOOLS`] is the canonical list of tool ids registered
//! with the router by `forge do`. **Web search, web fetch, browser, and any
//! other network-touching tool is *not* on this list** — SPEC §8.7 reserves
//! those for M2+ behind explicit provider configuration. The agent loop
//! advertises only the listed tools in its `ChatRequest.tools`, so the
//! model literally cannot call anything else (no "google search" tool exists
//! in the catalog the LLM sees). If a future milestone adds new tools,
//! adding them here is the audit point.

mod tool;

pub mod browser;
pub mod code;
pub mod fs;
pub mod gh;
pub mod git;
pub mod github;
pub mod lint;
pub mod search;
pub mod shell;
pub mod test;
pub mod web;

pub use tool::{schema_for, Ctx, Permissions, Tool, ToolError, ToolResult};

/// IDs of the tools wired into `forge do` by default. Order matches the
/// order they're presented to the LLM in the tool catalog.
pub const DEFAULT_ENABLED_TOOLS: &[&str] = &[
    "fs.read",
    "fs.list",
    "fs.grep",
    "fs.write",
    "fs.patch",
    "shell.exec",
    "code.outline",
    "code.search",
    "test.run",
    "lint.run",
    // Local git — read-only, no network, no destructive ops.
    "git.status",
    "git.diff",
    "git.log",
    "git.show",
    "git.blame",
    "git.branch",
    // Local git — mutates working tree / index / refs but stays local
    // and non-destructive. (Destructive ops live in DANGEROUS_GIT_TOOL_IDS.)
    "git.add",
    "git.commit",
    "git.checkout",
    "git.stash",
];

/// IDs that are explicitly **never** registered through the normal CLI
/// path, even with `--allow-network` or `--allow-shell`. Editing this list
/// is the audit trail for adding a new capability.
///
/// Note: `web.search` was on this list through M1; M2 graduates it to an
/// opt-in tool (still off by default — needs `--allow-network`). The
/// browser surface stays forbidden until M3.
pub const M0_FORBIDDEN_TOOLS: &[&str] = &[];

/// IDs of tools that touch the network. The CLI consults this list when
/// building the runtime PolicyEngine (PE4) so a network tool is blocked
/// unless `--allow-network` is set.
pub const NETWORK_TOOL_IDS: &[&str] = &[
    "web.search",
    "web.fetch",
    "browser.navigate",
    "browser.content",
    "code.search.github",
    // git over the wire
    "git.push",
    "git.fetch",
    "git.pull",
    // GitHub REST / gh CLI
    "gh.pr.list",
    "gh.pr.view",
    "gh.pr.diff",
    "gh.pr.checks",
    "gh.pr.create",
    "gh.pr.comment",
    "gh.pr.review",
    "gh.pr.merge",
    "gh.issue.list",
    "gh.issue.view",
    "gh.issue.create",
    "gh.issue.comment",
    "gh.run.view",
];

/// IDs of tools whose effect is visible to other humans on GitHub
/// (PR/issue create, comment, review, merge). PE5 blocks these unless
/// `--allow-pr-write` is set. All entries here MUST also appear in
/// [`NETWORK_TOOL_IDS`] (you can't publish without the wire).
pub const PR_WRITE_TOOL_IDS: &[&str] = &[
    "gh.pr.create",
    "gh.pr.comment",
    "gh.pr.review",
    "gh.pr.merge",
    "gh.issue.create",
    "gh.issue.comment",
];

/// IDs of tools that can destroy git state irreversibly. PE6 blocks
/// these unless `--allow-dangerous-git` is set. They additionally need
/// `--allow-network` if remote, and `--allow-pr-write` if they publish.
pub const DANGEROUS_GIT_TOOL_IDS: &[&str] = &[
    "git.reset",
    "git.push.force",
    "git.branch.delete",
    "gh.pr.merge",
];

/// True if `id` is on [`M0_FORBIDDEN_TOOLS`]. Use this as a defensive check
/// in router-building code paths to make sure no future refactor silently
/// re-enables a network tool.
pub fn is_forbidden_in_m0(id: &str) -> bool {
    M0_FORBIDDEN_TOOLS.contains(&id)
}

#[cfg(test)]
mod lockdown_tests {
    use super::*;

    #[test]
    fn default_enabled_excludes_every_forbidden_id() {
        for forbidden in M0_FORBIDDEN_TOOLS {
            assert!(
                !DEFAULT_ENABLED_TOOLS.contains(forbidden),
                "{forbidden} appears in DEFAULT_ENABLED_TOOLS — that's a regression of the M0 web-tool lockdown"
            );
        }
    }

    #[test]
    fn forbidden_check_round_trips() {
        for id in M0_FORBIDDEN_TOOLS {
            assert!(is_forbidden_in_m0(id));
        }
        for id in DEFAULT_ENABLED_TOOLS {
            assert!(!is_forbidden_in_m0(id), "{id} flagged as forbidden");
        }
        assert!(!is_forbidden_in_m0("fs.read"));
    }

    /// Every PR-write tool also requires network. PE5 is a *stronger*
    /// gate than PE4 — it must never be reachable without also passing PE4.
    #[test]
    fn pr_write_tools_are_all_network_tools() {
        for id in PR_WRITE_TOOL_IDS {
            assert!(
                NETWORK_TOOL_IDS.contains(id),
                "{id} is on PR_WRITE_TOOL_IDS but missing from NETWORK_TOOL_IDS"
            );
        }
    }

    /// No destructive tool may be on the default-enabled list — a fresh
    /// invocation of `forge do` must never be able to call `git.reset`
    /// or `gh.pr.merge` without the user explicitly passing the flag.
    #[test]
    fn dangerous_tools_excluded_from_default_enabled() {
        for id in DANGEROUS_GIT_TOOL_IDS {
            assert!(
                !DEFAULT_ENABLED_TOOLS.contains(id),
                "{id} is destructive but appears on DEFAULT_ENABLED_TOOLS"
            );
        }
    }

    /// Read/write/dangerous lists must be disjoint w.r.t. write+dangerous
    /// (a destructive tool is not just a normal write). And no tool may
    /// appear on both PR_WRITE and DANGEROUS_GIT *unless* it is genuinely
    /// both — that's currently only `gh.pr.merge`.
    #[test]
    fn pr_write_and_dangerous_overlap_is_intentional() {
        let overlap: Vec<&&str> = PR_WRITE_TOOL_IDS
            .iter()
            .filter(|id| DANGEROUS_GIT_TOOL_IDS.contains(id))
            .collect();
        assert_eq!(
            overlap,
            vec![&"gh.pr.merge"],
            "unexpected overlap: {overlap:?}"
        );
    }
}

//! Concrete `Policy` implementations.
//!
//! Each one is `Mutex`-internally-mutable so the engine can be `Arc<dyn
//! Policy>` and shared across the agent loop without callers needing to
//! know which policies hold state.

use std::path::Path;
use std::sync::Mutex;

use serde_json::Value;

use forge_tools::ToolResult;

use crate::{Policy, PolicyCtx, Verdict};

/// **PE1 — syntax on disk**. After every successful `fs.write`, re-read the
/// file from disk and run it through `forge-ast`'s parser. If it doesn't
/// parse, block.
///
/// Why post-write when M1 already has a fuse inside `fs.write`? Three
/// reasons:
/// 1. Belt-and-suspenders against a future fs.write refactor that drops
///    the in-tool fuse.
/// 2. Catches edits made by `shell.exec` (e.g. `sed -i`, `cargo fmt`).
/// 3. The same check fires from a single auditable transcript event.
pub struct SyntaxOnDiskPolicy;

impl Policy for SyntaxOnDiskPolicy {
    fn name(&self) -> &str {
        "PE1.syntax_on_disk"
    }

    fn check_post(
        &self,
        ctx: &PolicyCtx<'_>,
        tool_id: &str,
        args: &Value,
        result: &ToolResult,
    ) -> Verdict {
        // Only check successful filesystem writes.
        if tool_id != "fs.write" || result.is_err() {
            return Verdict::Allow;
        }
        let Some(rel_path) = args.get("path").and_then(|v| v.as_str()) else {
            return Verdict::Allow;
        };
        let abs = ctx.repo_root.join(rel_path);
        let Some(lang) = forge_ast::Language::from_path(&abs) else {
            return Verdict::Allow;
        };
        let Ok(source) = std::fs::read_to_string(&abs) else {
            return Verdict::Allow;
        };
        match forge_ast::validate_syntax(lang, &source) {
            Ok(()) => Verdict::Allow,
            Err(e) => Verdict::Block {
                reason: format!("file on disk has syntax error after write: {e}"),
            },
        }
    }
}

/// **PE3 — shell allowlist (defense-in-depth)**. Pre-checks every
/// `shell.exec` invocation against an explicit allowlist. The `shell.exec`
/// tool has its own internal allowlist as a backstop; PE3 gives the same
/// check a Policy-level audit trail and a single override surface
/// (`--allow-shell`).
pub struct ShellAllowlistPolicy {
    allowlist: &'static [&'static str],
}

impl ShellAllowlistPolicy {
    pub fn new(allowlist: &'static [&'static str]) -> Self {
        Self { allowlist }
    }

    /// Default allowlist matches `forge_tools::shell::M0_ALLOWLIST`.
    pub fn default_m0() -> Self {
        Self {
            allowlist: forge_tools::shell::M0_ALLOWLIST,
        }
    }
}

impl Policy for ShellAllowlistPolicy {
    fn name(&self) -> &str {
        "PE3.shell_allowlist"
    }

    fn check_pre(&self, ctx: &PolicyCtx<'_>, tool_id: &str, args: &Value) -> Verdict {
        if tool_id != "shell.exec" {
            return Verdict::Allow;
        }
        if ctx.allow_shell {
            return Verdict::Allow;
        }
        let Some(cmd) = args.get("cmd").and_then(|v| v.as_str()) else {
            return Verdict::Allow;
        };
        if self.allowlist.contains(&cmd) {
            return Verdict::Allow;
        }
        Verdict::Block {
            reason: format!("command '{cmd}' not on allowlist; pass --allow-shell to override"),
        }
    }
}

/// **PE4 — network boundary**. Every tool whose `Permissions::network` is
/// `true` is blocked unless `PolicyCtx.allow_network` is set. Complements
/// the compile-time lockdown in `forge_tools::M0_FORBIDDEN_TOOLS` — even
/// if a future commit accidentally registers a network tool, PE4 blocks
/// every call to it at runtime.
pub struct NetworkBoundaryPolicy {
    /// Tool ids known to require network. Maintained alongside (and
    /// must agree with) the registered tools that declare
    /// `Permissions::network = true`.
    network_tools: &'static [&'static str],
}

impl NetworkBoundaryPolicy {
    pub fn new(network_tools: &'static [&'static str]) -> Self {
        Self { network_tools }
    }
}

impl Policy for NetworkBoundaryPolicy {
    fn name(&self) -> &str {
        "PE4.network_boundary"
    }

    fn check_pre(&self, ctx: &PolicyCtx<'_>, tool_id: &str, _args: &Value) -> Verdict {
        if !self.network_tools.contains(&tool_id) {
            return Verdict::Allow;
        }
        if ctx.allow_network {
            return Verdict::Allow;
        }
        Verdict::Block {
            reason: format!("network tool '{tool_id}' requires --allow-network (M2 default: off)"),
        }
    }
}

// ---------- PE2: test-first invariant ----------

#[derive(Debug, Default)]
struct TestFirstState {
    /// Iter of the last successful `fs.write` to a non-test source file.
    last_source_write_iter: Option<u32>,
    /// Iter of the last successful `test.run` (i.e. zero failures).
    last_pass_iter: Option<u32>,
    /// Path of the last write — used in the violation message.
    last_source_write_path: Option<String>,
}

/// **PE2 — test-first invariant**. In a test-bearing repo (Cargo.toml,
/// pyproject.toml, or go.mod present), once the agent has written to a
/// non-test source file, the loop must produce a passing `test.run`
/// within `window` iterations. Otherwise the run ends with
/// `PolicyViolation`.
pub struct TestFirstPolicy {
    state: Mutex<TestFirstState>,
    pub window: u32,
}

impl TestFirstPolicy {
    pub fn new(window: u32) -> Self {
        Self {
            state: Mutex::new(TestFirstState::default()),
            window,
        }
    }

    /// True if `repo_root` looks like a test-bearing project. Hardcoded
    /// to the languages M2 supports.
    fn is_test_bearing(repo_root: &Path) -> bool {
        ["Cargo.toml", "pyproject.toml", "setup.py", "go.mod"]
            .iter()
            .any(|p| repo_root.join(p).exists())
    }
}

impl Policy for TestFirstPolicy {
    fn name(&self) -> &str {
        "PE2.test_first"
    }

    fn check_post(
        &self,
        ctx: &PolicyCtx<'_>,
        tool_id: &str,
        args: &Value,
        result: &ToolResult,
    ) -> Verdict {
        if !Self::is_test_bearing(ctx.repo_root) {
            return Verdict::Allow;
        }
        let mut s = self.state.lock().expect("policy mutex poisoned");

        if tool_id == "fs.write" && result.is_ok() {
            if let Some(path) = args.get("path").and_then(|v| v.as_str()) {
                if !is_test_file(path) {
                    s.last_source_write_iter = Some(ctx.iter);
                    s.last_source_write_path = Some(path.to_string());
                }
            }
        }
        if tool_id == "test.run" {
            if let Ok(v) = result {
                // A "pass" for PE2 = test.run completed with exit code 0
                // and zero recorded failures. Greenfield projects with no
                // tests yet (passed=0, failed=0, exit_code=0) still count
                // — the agent ran the test step, and the build is clean.
                let failed = v.get("failed").and_then(|x| x.as_u64()).unwrap_or(0);
                let exit_code = v.get("exit_code").and_then(|x| x.as_i64());
                if failed == 0 && exit_code == Some(0) {
                    s.last_pass_iter = Some(ctx.iter);
                }
            }
        }
        Verdict::Allow
    }

    fn check_final(&self, ctx: &PolicyCtx<'_>) -> Verdict {
        let s = self.state.lock().expect("policy mutex poisoned");
        let Some(w) = s.last_source_write_iter else {
            return Verdict::Allow;
        };
        // No passing test ever, or last pass was before the write.
        let unmatched = match s.last_pass_iter {
            Some(p) => p < w,
            None => true,
        };
        if unmatched && ctx.iter - w >= self.window {
            return Verdict::Block {
                reason: format!(
                    "test-first invariant: wrote to '{}' at iter {}, ran for {} more iterations without a passing test.run",
                    s.last_source_write_path.as_deref().unwrap_or("<unknown>"),
                    w,
                    ctx.iter - w
                ),
            };
        }
        Verdict::Allow
    }
}

/// Path classification for PE2. Test patterns by language:
/// - Rust: anything under `tests/`, or `*_test.rs`.
/// - Python: under `tests/`, `test_*.py`, `*_test.py`.
/// - Go: `*_test.go`.
///
/// Build files (`Cargo.toml`, etc.) count as test-bearing infrastructure —
/// touching them shouldn't trigger PE2.
pub fn is_test_file(path: &str) -> bool {
    let p = path.replace('\\', "/");
    if p.starts_with("tests/") || p.contains("/tests/") {
        return true;
    }
    let name = p.rsplit('/').next().unwrap_or(&p);
    if name.ends_with("_test.rs") || name.ends_with("_test.go") || name.ends_with("_test.py") {
        return true;
    }
    if name.starts_with("test_") && name.ends_with(".py") {
        return true;
    }
    // Build / config files don't count as "source" for PE2.
    matches!(
        name,
        "Cargo.toml"
            | "Cargo.lock"
            | "pyproject.toml"
            | "setup.py"
            | "go.mod"
            | "go.sum"
            | "rust-toolchain.toml"
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    fn ctx<'a>(repo_root: &'a Path, iter: u32) -> PolicyCtx<'a> {
        PolicyCtx {
            repo_root,
            iter,
            allow_network: false,
            allow_shell: false,
        }
    }

    // ---------- PE1 ----------
    #[test]
    fn pe1_passes_on_valid_rust_write() {
        let dir = tempfile::tempdir().unwrap();
        std::fs::write(dir.path().join("a.rs"), b"pub fn ok() {}\n").unwrap();
        let v = SyntaxOnDiskPolicy.check_post(
            &ctx(dir.path(), 1),
            "fs.write",
            &json!({"path": "a.rs"}),
            &Ok(json!({})),
        );
        assert_eq!(v, Verdict::Allow);
    }

    #[test]
    fn pe1_blocks_on_broken_rust_on_disk() {
        let dir = tempfile::tempdir().unwrap();
        std::fs::write(dir.path().join("a.rs"), b"pub fn ok() { let x =").unwrap();
        let v = SyntaxOnDiskPolicy.check_post(
            &ctx(dir.path(), 1),
            "fs.write",
            &json!({"path": "a.rs"}),
            &Ok(json!({})),
        );
        assert!(v.is_block(), "expected block, got {v:?}");
    }

    #[test]
    fn pe1_ignores_failed_writes() {
        let dir = tempfile::tempdir().unwrap();
        // No file on disk; error result.
        let v = SyntaxOnDiskPolicy.check_post(
            &ctx(dir.path(), 1),
            "fs.write",
            &json!({"path": "missing.rs"}),
            &Err(forge_tools::ToolError::Other("nope".into())),
        );
        assert_eq!(v, Verdict::Allow);
    }

    #[test]
    fn pe1_ignores_non_language_extensions() {
        let dir = tempfile::tempdir().unwrap();
        std::fs::write(dir.path().join("README.md"), b"# hi\n").unwrap();
        let v = SyntaxOnDiskPolicy.check_post(
            &ctx(dir.path(), 1),
            "fs.write",
            &json!({"path": "README.md"}),
            &Ok(json!({})),
        );
        assert_eq!(v, Verdict::Allow);
    }

    // ---------- PE3 ----------
    #[test]
    fn pe3_allows_listed_command() {
        let p = ShellAllowlistPolicy::default_m0();
        let dir = tempfile::tempdir().unwrap();
        let v = p.check_pre(&ctx(dir.path(), 1), "shell.exec", &json!({"cmd": "cargo"}));
        assert_eq!(v, Verdict::Allow);
    }

    #[test]
    fn pe3_blocks_unlisted_command() {
        let p = ShellAllowlistPolicy::default_m0();
        let dir = tempfile::tempdir().unwrap();
        let v = p.check_pre(&ctx(dir.path(), 1), "shell.exec", &json!({"cmd": "rm"}));
        assert!(v.is_block());
    }

    #[test]
    fn pe3_allows_anything_when_shell_flag_set() {
        let p = ShellAllowlistPolicy::default_m0();
        let dir = tempfile::tempdir().unwrap();
        let mut c = ctx(dir.path(), 1);
        c.allow_shell = true;
        let v = p.check_pre(&c, "shell.exec", &json!({"cmd": "rm"}));
        assert_eq!(v, Verdict::Allow);
    }

    #[test]
    fn pe3_ignores_non_shell_tools() {
        let p = ShellAllowlistPolicy::default_m0();
        let dir = tempfile::tempdir().unwrap();
        let v = p.check_pre(&ctx(dir.path(), 1), "fs.read", &json!({"path": "x"}));
        assert_eq!(v, Verdict::Allow);
    }

    // ---------- PE4 ----------
    #[test]
    fn pe4_blocks_network_tool_when_off() {
        let p = NetworkBoundaryPolicy::new(&["web.search"]);
        let dir = tempfile::tempdir().unwrap();
        let v = p.check_pre(&ctx(dir.path(), 1), "web.search", &json!({}));
        assert!(v.is_block());
    }

    #[test]
    fn pe4_allows_network_tool_when_on() {
        let p = NetworkBoundaryPolicy::new(&["web.search"]);
        let dir = tempfile::tempdir().unwrap();
        let mut c = ctx(dir.path(), 1);
        c.allow_network = true;
        let v = p.check_pre(&c, "web.search", &json!({}));
        assert_eq!(v, Verdict::Allow);
    }

    #[test]
    fn pe4_ignores_non_network_tools() {
        let p = NetworkBoundaryPolicy::new(&["web.search"]);
        let dir = tempfile::tempdir().unwrap();
        let v = p.check_pre(&ctx(dir.path(), 1), "fs.read", &json!({}));
        assert_eq!(v, Verdict::Allow);
    }

    // ---------- PE2 ----------
    fn rust_repo() -> tempfile::TempDir {
        let dir = tempfile::tempdir().unwrap();
        std::fs::write(dir.path().join("Cargo.toml"), b"[package]\nname=\"t\"\n").unwrap();
        dir
    }

    #[test]
    fn pe2_allows_when_no_writes() {
        let dir = rust_repo();
        let p = TestFirstPolicy::new(3);
        let v = p.check_final(&ctx(dir.path(), 5));
        assert_eq!(v, Verdict::Allow);
    }

    #[test]
    fn pe2_allows_when_repo_not_test_bearing() {
        let dir = tempfile::tempdir().unwrap(); // no Cargo.toml etc.
        let p = TestFirstPolicy::new(3);
        // Even with a write, no Cargo.toml means PE2 stays quiet.
        p.check_post(
            &ctx(dir.path(), 1),
            "fs.write",
            &json!({"path": "src/lib.rs"}),
            &Ok(json!({})),
        );
        let v = p.check_final(&ctx(dir.path(), 10));
        assert_eq!(v, Verdict::Allow);
    }

    #[test]
    fn pe2_blocks_when_window_elapses_without_passing_tests() {
        let dir = rust_repo();
        let p = TestFirstPolicy::new(3);
        p.check_post(
            &ctx(dir.path(), 1),
            "fs.write",
            &json!({"path": "src/lib.rs"}),
            &Ok(json!({})),
        );
        // Iter advances to 5 without a passing test.run → window (3) exceeded.
        let v = p.check_final(&ctx(dir.path(), 5));
        assert!(v.is_block(), "expected block, got {v:?}");
        assert!(v.reason().contains("src/lib.rs"));
    }

    #[test]
    fn pe2_allows_when_test_run_passes_after_write() {
        let dir = rust_repo();
        let p = TestFirstPolicy::new(3);
        p.check_post(
            &ctx(dir.path(), 1),
            "fs.write",
            &json!({"path": "src/lib.rs"}),
            &Ok(json!({})),
        );
        p.check_post(
            &ctx(dir.path(), 2),
            "test.run",
            &json!({}),
            &Ok(json!({"passed": 5, "failed": 0, "exit_code": 0})),
        );
        let v = p.check_final(&ctx(dir.path(), 10));
        assert_eq!(v, Verdict::Allow);
    }

    #[test]
    fn pe2_treats_empty_test_suite_with_clean_exit_as_pass() {
        // Greenfield project: no #[test]s yet. cargo test exits 0 with
        // "0 passed, 0 failed". PE2 should accept that — the build is
        // clean even if there's nothing to test.
        let dir = rust_repo();
        let p = TestFirstPolicy::new(3);
        p.check_post(
            &ctx(dir.path(), 1),
            "fs.write",
            &json!({"path": "src/lib.rs"}),
            &Ok(json!({})),
        );
        p.check_post(
            &ctx(dir.path(), 2),
            "test.run",
            &json!({}),
            &Ok(json!({"passed": 0, "failed": 0, "exit_code": 0})),
        );
        let v = p.check_final(&ctx(dir.path(), 10));
        assert_eq!(v, Verdict::Allow);
    }

    #[test]
    fn pe2_does_not_count_nonzero_exit_as_pass() {
        let dir = rust_repo();
        let p = TestFirstPolicy::new(3);
        p.check_post(
            &ctx(dir.path(), 1),
            "fs.write",
            &json!({"path": "src/lib.rs"}),
            &Ok(json!({})),
        );
        // test.run "succeeded" (returned Ok) but the underlying test suite
        // exited non-zero — PE2 should still block.
        p.check_post(
            &ctx(dir.path(), 2),
            "test.run",
            &json!({}),
            &Ok(json!({"passed": 1, "failed": 1, "exit_code": 1})),
        );
        let v = p.check_final(&ctx(dir.path(), 10));
        assert!(v.is_block());
    }

    #[test]
    fn pe2_writes_to_test_files_are_ignored() {
        let dir = rust_repo();
        let p = TestFirstPolicy::new(2);
        p.check_post(
            &ctx(dir.path(), 1),
            "fs.write",
            &json!({"path": "tests/integration.rs"}),
            &Ok(json!({})),
        );
        let v = p.check_final(&ctx(dir.path(), 10));
        assert_eq!(v, Verdict::Allow);
    }

    #[test]
    fn is_test_file_classifies_rust() {
        assert!(is_test_file("tests/foo.rs"));
        assert!(is_test_file("crates/x/tests/bar.rs"));
        assert!(is_test_file("src/util_test.rs"));
        assert!(!is_test_file("src/lib.rs"));
    }

    #[test]
    fn is_test_file_classifies_python_and_go() {
        assert!(is_test_file("tests/test_x.py"));
        assert!(is_test_file("test_util.py"));
        assert!(is_test_file("foo_test.py"));
        assert!(is_test_file("foo_test.go"));
        assert!(!is_test_file("main.py"));
        assert!(!is_test_file("main.go"));
    }

    #[test]
    fn is_test_file_treats_build_configs_as_test_bearing() {
        // PE2 shouldn't fire on touching Cargo.toml.
        assert!(is_test_file("Cargo.toml"));
        assert!(is_test_file("pyproject.toml"));
    }
}

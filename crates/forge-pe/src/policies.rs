//! Concrete `Policy` implementations.
//!
//! Each one is `Mutex`-internally-mutable so the engine can be `Arc<dyn
//! Policy>` and shared across the agent loop without callers needing to
//! know which policies hold state.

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

/// **PE5 — pr-write boundary**. Same shape as PE4, but for tools whose
/// effect is visible to other humans on GitHub (PR/issue create, comment,
/// review, merge). Even if the user passed `--allow-network` (which is
/// enough to *read* PR data), publishing requires the stronger
/// `--allow-pr-write` opt-in.
pub struct PrWriteBoundaryPolicy {
    pr_write_tools: &'static [&'static str],
}

impl PrWriteBoundaryPolicy {
    pub fn new(pr_write_tools: &'static [&'static str]) -> Self {
        Self { pr_write_tools }
    }
}

impl Policy for PrWriteBoundaryPolicy {
    fn name(&self) -> &str {
        "PE5.pr_write_boundary"
    }

    fn check_pre(&self, ctx: &PolicyCtx<'_>, tool_id: &str, _args: &Value) -> Verdict {
        if !self.pr_write_tools.contains(&tool_id) {
            return Verdict::Allow;
        }
        if ctx.allow_pr_write {
            return Verdict::Allow;
        }
        Verdict::Block {
            reason: format!(
                "tool '{tool_id}' publishes to GitHub and requires --allow-pr-write"
            ),
        }
    }
}

/// **PE6 — dangerous-git boundary**. Tools that can destroy git state
/// irreversibly require `--allow-dangerous-git`. Stacks with PE4/PE5 —
/// `gh.pr.merge --delete-branch` needs all three opt-ins.
pub struct DangerousGitBoundaryPolicy {
    dangerous_tools: &'static [&'static str],
}

impl DangerousGitBoundaryPolicy {
    pub fn new(dangerous_tools: &'static [&'static str]) -> Self {
        Self { dangerous_tools }
    }
}

impl Policy for DangerousGitBoundaryPolicy {
    fn name(&self) -> &str {
        "PE6.dangerous_git_boundary"
    }

    fn check_pre(&self, ctx: &PolicyCtx<'_>, tool_id: &str, _args: &Value) -> Verdict {
        if !self.dangerous_tools.contains(&tool_id) {
            return Verdict::Allow;
        }
        if ctx.allow_dangerous_git {
            return Verdict::Allow;
        }
        Verdict::Block {
            reason: format!(
                "tool '{tool_id}' is destructive and requires --allow-dangerous-git"
            ),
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
    /// Iter of the last successful `fs.write` whose content contained a
    /// recognisable test definition (e.g. `#[test]`, `def test_`, `@Test`).
    /// Used to catch the "wrote tests in a file the build system never
    /// picked up" failure — vacuous green from `test.run` (0 ran, 0 failed).
    last_test_authored_iter: Option<u32>,
    /// Path of the last test-authoring write.
    last_test_authored_path: Option<String>,
    /// Iter of the last `test.run` that actually executed ≥1 test.
    last_nonzero_test_iter: Option<u32>,
}

/// **PE2 — test-first invariant**. Once the agent has written to a
/// non-test source file (extension-classified — see [`is_source_file`]),
/// the run cannot end until a `test.run` returns `exit_code == 0` with
/// zero failures. Otherwise the run ends with `PolicyViolation`.
///
/// The check is extension-based rather than gated on the presence of
/// `Cargo.toml` / `pyproject.toml`, so it fires on greenfield projects
/// too — the M4 failure mode being "agent says DONE on broken source
/// before any test infrastructure has been wired up".
///
/// `window` is preserved for backwards compatibility but no longer
/// gates the final-check verdict; it may be used by future in-loop
/// warnings.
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
        let mut s = self.state.lock().expect("policy mutex poisoned");

        if tool_id == "fs.write" && result.is_ok() {
            if let Some(path) = args.get("path").and_then(|v| v.as_str()) {
                // Track writes to source code in a supported language that
                // isn't a test file. We no longer short-circuit on the
                // presence of Cargo.toml / pyproject.toml — the failure
                // mode we're catching is "agent says DONE on broken
                // source without ever invoking test.run", which can
                // happen in a not-yet-configured project too.
                if is_source_file(path) && !is_test_file(path) {
                    s.last_source_write_iter = Some(ctx.iter);
                    s.last_source_write_path = Some(path.to_string());
                }
                // Independently: scan the WRITTEN content for a test
                // definition. The file may be a "source" (lib.rs) that
                // declares an inline `#[cfg(test)] mod tests`, OR a
                // dedicated test file. Either way, if the agent claims
                // to have written tests, the next test.run must actually
                // execute ≥1 test — otherwise the module wasn't wired
                // into the build.
                if let Some(content) = args.get("content").and_then(|v| v.as_str()) {
                    if contains_test_definition(path, content) {
                        s.last_test_authored_iter = Some(ctx.iter);
                        s.last_test_authored_path = Some(path.to_string());
                    }
                }
            }
        }
        if tool_id == "test.run" {
            if let Ok(v) = result {
                // A "pass" for PE2 = test.run completed with exit code 0
                // and zero recorded failures. Greenfield projects with no
                // tests yet (passed=0, failed=0, exit_code=0) still count
                // — the agent ran the test step, and the build is clean.
                let passed = v.get("passed").and_then(|x| x.as_u64()).unwrap_or(0);
                let failed = v.get("failed").and_then(|x| x.as_u64()).unwrap_or(0);
                let ignored = v.get("ignored").and_then(|x| x.as_u64()).unwrap_or(0);
                let exit_code = v.get("exit_code").and_then(|x| x.as_i64());
                if failed == 0 && exit_code == Some(0) {
                    s.last_pass_iter = Some(ctx.iter);
                }
                if passed + failed + ignored > 0 {
                    s.last_nonzero_test_iter = Some(ctx.iter);
                }
            }
        }
        Verdict::Allow
    }

    fn check_final(&self, ctx: &PolicyCtx<'_>) -> Verdict {
        let s = self.state.lock().expect("policy mutex poisoned");

        // Sub-check: agent authored test code but the build never ran it.
        // Catches "wrote tests in a non-wired module" — module file lives
        // on disk but `pub mod foo;` / equivalent was never added, so
        // cargo/pytest reports 0 tests and the parent green-light fires
        // vacuously. Surface as a distinct, actionable error.
        if let Some(ta) = s.last_test_authored_iter {
            let executed_after = s
                .last_nonzero_test_iter
                .is_some_and(|run_iter| run_iter >= ta);
            if !executed_after {
                return Verdict::Block {
                    reason: format!(
                        "wrote test code in '{}' at iter {ta}, but the last test.run reported 0 tests executed. \
                         The test file isn't wired into the build — for Rust, add `pub mod <name>;` to lib.rs; \
                         for Python, ensure the file matches the pytest discovery pattern (`test_*.py`).",
                        s.last_test_authored_path.as_deref().unwrap_or("<unknown>"),
                    ),
                };
            }
        }

        let Some(w) = s.last_source_write_iter else {
            return Verdict::Allow;
        };
        // No passing test ever, or last pass was before the write.
        let unmatched = match s.last_pass_iter {
            Some(p) => p < w,
            None => true,
        };
        // The window threshold is for in-loop warnings (not currently
        // used — check_post only sets state). At final, no more iterations
        // are coming, so the rule is absolute: if there's an outstanding
        // source write with no green test after it, block.
        if unmatched {
            return Verdict::Block {
                reason: format!(
                    "test-first invariant: wrote to '{}' at iter {}, run ended at iter {} without a passing test.run after that write",
                    s.last_source_write_path.as_deref().unwrap_or("<unknown>"),
                    w,
                    ctx.iter,
                ),
            };
        }
        Verdict::Allow
    }
}

/// True if `content` looks like it defines at least one runnable test
/// for the language implied by `path`'s extension. Heuristic — false
/// positives are tolerable (PE2 just demands a non-empty test run),
/// false negatives let bugs through, so we err on the inclusive side.
pub fn contains_test_definition(path: &str, content: &str) -> bool {
    let p = path.replace('\\', "/");
    let ext = std::path::Path::new(&p)
        .extension()
        .and_then(|e| e.to_str())
        .unwrap_or("");
    match ext {
        // Rust: `#[test]`, `#[tokio::test]`, etc. The `#[` plus `test` on
        // the same line is the canonical marker.
        "rs" => content.lines().any(|l| {
            let t = l.trim_start();
            t.starts_with("#[test]")
                || t.starts_with("#[tokio::test")
                || t.starts_with("#[async_std::test")
        }),
        // Python: pytest functions / unittest classes.
        "py" => content.lines().any(|l| {
            let t = l.trim_start();
            t.starts_with("def test_") || t.starts_with("class Test")
        }),
        // Go: top-level `func TestX(t *testing.T)`.
        "go" => content
            .lines()
            .any(|l| l.trim_start().starts_with("func Test")),
        // Java / Kotlin: JUnit `@Test`.
        "java" | "kt" | "kts" => content.lines().any(|l| l.trim_start().starts_with("@Test")),
        _ => false,
    }
}

/// True if `path` is source code in a language we support, by extension.
/// Used by PE2 to decide whether a write needs a follow-up `test.run`.
/// Excludes config / build files; those are handled separately by
/// [`is_test_file`]'s tail allowlist.
pub fn is_source_file(path: &str) -> bool {
    let p = path.replace('\\', "/");
    let name = p.rsplit('/').next().unwrap_or(&p);
    // Match on extension. Languages: M2 + M3 stack.
    [".rs", ".py", ".go", ".java", ".kt", ".kts"]
        .iter()
        .any(|ext| name.ends_with(ext))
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
    use std::path::Path;

    use super::*;
    use serde_json::json;

    fn ctx<'a>(repo_root: &'a Path, iter: u32) -> PolicyCtx<'a> {
        PolicyCtx {
            repo_root,
            iter,
            allow_network: false,
            allow_shell: false,
            allow_pr_write: false,
            allow_dangerous_git: false,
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

    // ---------- PE5 ----------
    #[test]
    fn pe5_blocks_pr_write_when_off() {
        let p = PrWriteBoundaryPolicy::new(&["gh.pr.create"]);
        let dir = tempfile::tempdir().unwrap();
        let v = p.check_pre(&ctx(dir.path(), 1), "gh.pr.create", &json!({}));
        assert!(v.is_block());
    }

    #[test]
    fn pe5_allows_pr_write_when_on() {
        let p = PrWriteBoundaryPolicy::new(&["gh.pr.create"]);
        let dir = tempfile::tempdir().unwrap();
        let mut c = ctx(dir.path(), 1);
        c.allow_pr_write = true;
        let v = p.check_pre(&c, "gh.pr.create", &json!({}));
        assert_eq!(v, Verdict::Allow);
    }

    #[test]
    fn pe5_ignores_non_pr_write_tools() {
        let p = PrWriteBoundaryPolicy::new(&["gh.pr.create"]);
        let dir = tempfile::tempdir().unwrap();
        let v = p.check_pre(&ctx(dir.path(), 1), "gh.pr.view", &json!({}));
        assert_eq!(v, Verdict::Allow);
    }

    // ---------- PE6 ----------
    #[test]
    fn pe6_blocks_dangerous_when_off() {
        let p = DangerousGitBoundaryPolicy::new(&["git.reset"]);
        let dir = tempfile::tempdir().unwrap();
        let v = p.check_pre(&ctx(dir.path(), 1), "git.reset", &json!({}));
        assert!(v.is_block());
    }

    #[test]
    fn pe6_allows_dangerous_when_on() {
        let p = DangerousGitBoundaryPolicy::new(&["git.reset"]);
        let dir = tempfile::tempdir().unwrap();
        let mut c = ctx(dir.path(), 1);
        c.allow_dangerous_git = true;
        let v = p.check_pre(&c, "git.reset", &json!({}));
        assert_eq!(v, Verdict::Allow);
    }

    #[test]
    fn pe6_ignores_non_dangerous_tools() {
        let p = DangerousGitBoundaryPolicy::new(&["git.reset"]);
        let dir = tempfile::tempdir().unwrap();
        let v = p.check_pre(&ctx(dir.path(), 1), "git.status", &json!({}));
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
    fn pe2_blocks_source_write_even_without_test_infra() {
        // Previous behavior: PE2 was a no-op until Cargo.toml / pyproject.toml
        // existed in the repo. That let small models say "DONE" on broken
        // source files in greenfield directories. PE2 now gates on the
        // *write itself* — extension-based — so it fires regardless of
        // whether test infrastructure has been set up.
        let dir = tempfile::tempdir().unwrap(); // no Cargo.toml etc.
        let p = TestFirstPolicy::new(3);
        p.check_post(
            &ctx(dir.path(), 1),
            "fs.write",
            &json!({"path": "src/lib.rs"}),
            &Ok(json!({})),
        );
        let v = p.check_final(&ctx(dir.path(), 10));
        assert!(
            v.is_block(),
            "expected block on bare source write, got {v:?}"
        );
        assert!(v.reason().contains("src/lib.rs"));
    }

    #[test]
    fn pe2_ignores_writes_to_non_source_files() {
        // README / Cargo.toml etc. don't carry the test-first requirement.
        let dir = tempfile::tempdir().unwrap();
        let p = TestFirstPolicy::new(3);
        for path in ["README.md", "Cargo.toml", "data/fixture.json", "notes.txt"] {
            p.check_post(
                &ctx(dir.path(), 1),
                "fs.write",
                &json!({"path": path}),
                &Ok(json!({})),
            );
        }
        let v = p.check_final(&ctx(dir.path(), 10));
        assert_eq!(v, Verdict::Allow);
    }

    #[test]
    fn is_source_file_classifies_known_languages() {
        for path in [
            "src/lib.rs",
            "tests/foo.rs",
            "module.py",
            "main.go",
            "Foo.java",
            "Foo.kt",
            "build.gradle.kts",
        ] {
            assert!(is_source_file(path), "{path} should be source");
        }
        for path in [
            "README.md",
            "Cargo.toml",
            "pyproject.toml",
            "data.json",
            "notes.txt",
            "Makefile",
        ] {
            assert!(!is_source_file(path), "{path} should NOT be source");
        }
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
            &json!({"path": "src/lib.rs", "content": "pub fn x() {}\n"}),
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
    fn pe2_blocks_when_test_authored_but_test_run_executed_zero_tests() {
        // The Counter-without-`pub mod`-wiring failure: agent writes
        // src/counter.rs with a #[test] inside, runs cargo test (which
        // can't see it because lib.rs doesn't declare the module),
        // cargo reports 0 ran. PE2 must catch this — otherwise the
        // green-light auto-exit treats it as success.
        let dir = rust_repo();
        let p = TestFirstPolicy::new(3);
        let counter_with_test = r#"pub struct Counter { count: u32 }
impl Counter {
    pub fn new() -> Self { Self { count: 0 } }
}
#[cfg(test)]
mod tests {
    #[test]
    fn it_counts() { assert_eq!(2 + 2, 4); }
}
"#;
        p.check_post(
            &ctx(dir.path(), 1),
            "fs.write",
            &json!({"path": "src/counter.rs", "content": counter_with_test}),
            &Ok(json!({})),
        );
        p.check_post(
            &ctx(dir.path(), 2),
            "test.run",
            &json!({}),
            &Ok(json!({"passed": 0, "failed": 0, "ignored": 0, "exit_code": 0})),
        );
        let v = p.check_final(&ctx(dir.path(), 3));
        assert!(v.is_block(), "expected block, got {v:?}");
        assert!(v.reason().contains("src/counter.rs"));
        assert!(v.reason().contains("0 tests"));
        assert!(v.reason().contains("pub mod"));
    }

    #[test]
    fn pe2_allows_when_authored_tests_actually_ran() {
        // Same write as the vacuous-pass test, but cargo discovered
        // the test (module was wired). 1 passed, 0 failed → green.
        let dir = rust_repo();
        let p = TestFirstPolicy::new(3);
        let counter_with_test = "#[cfg(test)]\nmod tests {\n    #[test]\n    fn ok() {}\n}\n";
        p.check_post(
            &ctx(dir.path(), 1),
            "fs.write",
            &json!({"path": "src/counter.rs", "content": counter_with_test}),
            &Ok(json!({})),
        );
        p.check_post(
            &ctx(dir.path(), 2),
            "test.run",
            &json!({}),
            &Ok(json!({"passed": 1, "failed": 0, "exit_code": 0})),
        );
        let v = p.check_final(&ctx(dir.path(), 3));
        assert_eq!(v, Verdict::Allow);
    }

    #[test]
    fn contains_test_definition_recognises_each_language() {
        assert!(contains_test_definition("src/foo.rs", "#[test]\nfn t() {}"));
        assert!(contains_test_definition(
            "src/foo.rs",
            "#[tokio::test]\nasync fn t() {}"
        ));
        assert!(contains_test_definition(
            "test_foo.py",
            "def test_thing():\n    assert True\n"
        ));
        assert!(contains_test_definition("TestX.java", "@Test\nvoid f() {}"));
        assert!(contains_test_definition(
            "foo_test.go",
            "func TestAdd(t *testing.T) {}"
        ));
        assert!(contains_test_definition("Foo.kt", "@Test\nfun f() {}"));
        // Not test code — just regular library content.
        assert!(!contains_test_definition("src/lib.rs", "pub fn greet() {}"));
        // Unknown extension → false.
        assert!(!contains_test_definition("foo.txt", "#[test]"));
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

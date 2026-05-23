//! `test.run` — language-aware test execution. M1 W4 ships the Rust
//! adapter (prefers `cargo nextest` if installed, falls back to
//! `cargo test --no-fail-fast`). Python + Go land in M2.
//!
//! The tool is `Cacheable`: its `cache_key` includes a fingerprint of the
//! workspace source tree, so a `test.run` against an unchanged workspace
//! returns the previous result instantly (T24).

use std::path::{Path, PathBuf};
use std::process::Stdio;
use std::time::{Duration, Instant};

use async_trait::async_trait;
use schemars::JsonSchema;
use serde::Deserialize;
use serde_json::{json, Value};
use tokio::process::Command;
use tokio::time::timeout;

use crate::fs::resolve_path;
use crate::tool::{schema_for, Ctx, Permissions, Tool, ToolError, ToolResult};

const DEFAULT_TIMEOUT_S: u64 = 600;
const OUTPUT_LIMIT_BYTES: usize = 16 * 1024;

#[derive(Debug, Deserialize, JsonSchema)]
struct TestArgs {
    /// Optional substring filter applied to test names. Maps to `cargo
    /// test <filter>` / `cargo nextest run -E 'test(<filter>)'`.
    #[serde(default)]
    filter: Option<String>,
    /// When true, the runner stops at the first failure. Default false —
    /// the agent usually wants the full failure list.
    #[serde(default)]
    fail_fast: bool,
    /// Optional sub-path of the repo to run tests in (default: repo_root).
    #[serde(default)]
    workspace: Option<String>,
    /// Per-call wall-clock cap in seconds (default 600, hard ceiling 1800).
    #[serde(default)]
    timeout_s: Option<u64>,
}

/// Adapter-agnostic test outcome.
#[derive(Debug, Clone, serde::Serialize)]
pub struct TestSummary {
    pub passed: u32,
    pub failed: u32,
    pub ignored: u32,
    pub measured: u32,
}

pub struct TestRun;

#[async_trait]
impl Tool for TestRun {
    fn id(&self) -> &str {
        "test.run"
    }
    fn description(&self) -> &str {
        "Run the project's tests. Detects Cargo project; prefers `cargo nextest` if installed, \
         otherwise `cargo test --no-fail-fast`. Returns summary counts + truncated output."
    }
    fn schema(&self) -> Value {
        schema_for::<TestArgs>()
    }
    fn permissions(&self) -> Permissions {
        Permissions {
            shell: true,
            fs_read: true,
            ..Permissions::NONE
        }
    }

    async fn invoke(&self, args: Value, ctx: &Ctx) -> ToolResult {
        let args: TestArgs = serde_json::from_value(args).map_err(|e| ToolError::InvalidArgs {
            tool: self.id().to_string(),
            detail: e.to_string(),
        })?;
        let workspace = match &args.workspace {
            Some(rel) => resolve_path(&ctx.repo_root, rel)?,
            None => ctx.repo_root.clone(),
        };
        if !workspace.join("Cargo.toml").exists() {
            return Err(ToolError::InvalidArgs {
                tool: self.id().to_string(),
                detail: format!(
                    "no Cargo.toml in {} — only Rust projects supported in M1",
                    workspace.display()
                ),
            });
        }

        let limit = args.timeout_s.unwrap_or(DEFAULT_TIMEOUT_S).clamp(5, 1800);
        let runner = pick_runner();
        let mut cmd = build_cmd(&runner, &args, &workspace);

        let t0 = Instant::now();
        let child = cmd.spawn().map_err(|source| ToolError::Io {
            tool: self.id().to_string(),
            source,
        })?;
        let waited = timeout(Duration::from_secs(limit), child.wait_with_output()).await;
        let output = match waited {
            Ok(res) => res.map_err(|source| ToolError::Io {
                tool: self.id().to_string(),
                source,
            })?,
            Err(_) => {
                return Err(ToolError::Timeout {
                    tool: self.id().to_string(),
                    seconds: limit,
                })
            }
        };
        let duration_ms = t0.elapsed().as_millis() as u64;

        let stdout_full = String::from_utf8_lossy(&output.stdout).into_owned();
        let stderr_full = String::from_utf8_lossy(&output.stderr).into_owned();
        let summary = parse_libtest_summary(&stdout_full);
        let (stdout, stdout_truncated) = truncate(&stdout_full, OUTPUT_LIMIT_BYTES);
        let (stderr, stderr_truncated) = truncate(&stderr_full, OUTPUT_LIMIT_BYTES);

        Ok(json!({
            "runner": runner.id(),
            "exit_code": output.status.code(),
            "passed": summary.passed,
            "failed": summary.failed,
            "ignored": summary.ignored,
            "measured": summary.measured,
            "duration_ms": duration_ms,
            "stdout": stdout,
            "stderr": stderr,
            "stdout_truncated": stdout_truncated,
            "stderr_truncated": stderr_truncated,
        }))
    }

    async fn cache_key(&self, args: &Value, ctx: &Ctx) -> Option<Vec<u8>> {
        let workspace = match args.get("workspace").and_then(|v| v.as_str()) {
            Some(rel) => resolve_path(&ctx.repo_root, rel).ok()?,
            None => ctx.repo_root.clone(),
        };
        let fingerprint = workspace_fingerprint(&workspace).ok()?;
        let runner = pick_runner();
        let mut h = blake3::Hasher::new();
        h.update(self.id().as_bytes());
        h.update(b"|");
        h.update(args.to_string().as_bytes());
        h.update(b"|");
        h.update(runner.id().as_bytes());
        h.update(b"|");
        h.update(&fingerprint);
        Some(h.finalize().as_bytes().to_vec())
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Runner {
    Nextest,
    CargoTest,
}

impl Runner {
    fn id(&self) -> &'static str {
        match self {
            Self::Nextest => "cargo-nextest",
            Self::CargoTest => "cargo-test",
        }
    }
}

fn pick_runner() -> Runner {
    if which::which("cargo-nextest").is_ok() {
        Runner::Nextest
    } else {
        Runner::CargoTest
    }
}

fn build_cmd(runner: &Runner, args: &TestArgs, workspace: &Path) -> Command {
    let mut cmd = Command::new("cargo");
    match runner {
        Runner::Nextest => {
            cmd.arg("nextest").arg("run");
            if !args.fail_fast {
                cmd.arg("--no-fail-fast");
            }
            if let Some(f) = &args.filter {
                cmd.arg("-E").arg(format!("test({})", f));
            }
        }
        Runner::CargoTest => {
            cmd.arg("test");
            if !args.fail_fast {
                cmd.arg("--no-fail-fast");
            }
            if let Some(f) = &args.filter {
                cmd.arg("--").arg(f);
            }
        }
    }
    cmd.current_dir(workspace)
        .env("CARGO_INCREMENTAL", "1")
        .stdin(Stdio::null())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped());
    cmd
}

/// Walk `root` looking for `*.rs` source files, hashing each one's path +
/// mtime + size. Skips `target/`, `.forge/`, and dotdirs. Good-enough proxy
/// for "did the testable surface area change?".
fn workspace_fingerprint(root: &Path) -> std::io::Result<Vec<u8>> {
    let mut h = blake3::Hasher::new();
    let mut paths: Vec<PathBuf> = Vec::new();
    collect_rs_files(root, &mut paths)?;
    paths.sort();
    for p in paths {
        h.update(p.to_string_lossy().as_bytes());
        if let Ok(meta) = std::fs::metadata(&p) {
            h.update(b"|");
            h.update(&meta.len().to_le_bytes());
            if let Ok(mt) = meta.modified() {
                if let Ok(d) = mt.duration_since(std::time::UNIX_EPOCH) {
                    h.update(b"|");
                    h.update(&d.as_nanos().to_le_bytes());
                }
            }
        }
    }
    Ok(h.finalize().as_bytes().to_vec())
}

fn collect_rs_files(dir: &Path, out: &mut Vec<PathBuf>) -> std::io::Result<()> {
    let read = match std::fs::read_dir(dir) {
        Ok(r) => r,
        Err(_) => return Ok(()),
    };
    for entry in read {
        let entry = entry?;
        let path = entry.path();
        let name = path.file_name().and_then(|s| s.to_str()).unwrap_or("");
        if name.starts_with('.') || name == "target" {
            continue;
        }
        if path.is_dir() {
            collect_rs_files(&path, out)?;
        } else if name.ends_with(".rs") {
            out.push(path);
        }
    }
    Ok(())
}

/// Parse libtest's terminal summary lines:
/// `test result: ok. 14 passed; 0 failed; 0 ignored; 0 measured; ...`
/// nextest emits a similar `Summary [<duration>] N tests run: X passed, Y failed...`.
/// We try the libtest format first; if absent, look for nextest's.
fn parse_libtest_summary(stdout: &str) -> TestSummary {
    let mut total = TestSummary {
        passed: 0,
        failed: 0,
        ignored: 0,
        measured: 0,
    };
    for line in stdout.lines() {
        let l = line.trim();
        if let Some(rest) = l.strip_prefix("test result:") {
            // ` ok. 14 passed; 0 failed; ...`
            let segments: Vec<&str> = rest.split(';').collect();
            for seg in segments {
                let seg = seg.trim();
                let (count, kind) = match parse_count_kind(seg) {
                    Some(x) => x,
                    None => continue,
                };
                match kind {
                    "passed" => total.passed += count,
                    "failed" => total.failed += count,
                    "ignored" => total.ignored += count,
                    "measured" => total.measured += count,
                    _ => {}
                }
            }
        } else if l.starts_with("Summary [") {
            // nextest: `Summary [   0.123s] 14 tests run: 14 passed, 0 failed, 0 skipped`
            for piece in l.split(',') {
                let p = piece.trim();
                if let Some((count, kind)) = parse_count_kind(p) {
                    match kind {
                        "passed" => total.passed = count,
                        "failed" => total.failed = count,
                        "skipped" | "ignored" => total.ignored = count,
                        _ => {}
                    }
                }
            }
        }
    }
    total
}

/// Slide a 2-wide window across the whitespace tokens, looking for the
/// first `(number, kind_keyword)` pair. Tolerates leading "ok." prefix and
/// nextest's `Summary [   0.123s] 14 tests run:` boilerplate.
fn parse_count_kind(s: &str) -> Option<(u32, &'static str)> {
    let tokens: Vec<&str> = s.split_whitespace().collect();
    for w in tokens.windows(2) {
        let count_str = w[0].trim_end_matches(',');
        let kind_str = w[1].trim_end_matches(',');
        let Ok(count) = count_str.parse::<u32>() else {
            continue;
        };
        let kind = match kind_str {
            "passed" => "passed",
            "failed" => "failed",
            "ignored" => "ignored",
            "skipped" => "skipped",
            "measured" => "measured",
            _ => continue,
        };
        return Some((count, kind));
    }
    None
}

fn truncate(s: &str, limit: usize) -> (String, bool) {
    if s.len() <= limit {
        return (s.to_string(), false);
    }
    let mut end = limit;
    while end > 0 && !s.is_char_boundary(end) {
        end -= 1;
    }
    (s[..end].to_string(), true)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn cargo_repo() -> tempfile::TempDir {
        let dir = tempfile::tempdir().unwrap();
        let p = dir.path();
        std::fs::create_dir_all(p.join("src")).unwrap();
        std::fs::write(
            p.join("Cargo.toml"),
            r#"[package]
name = "tinytest"
version = "0.0.1"
edition = "2021"

[lib]
path = "src/lib.rs"
"#,
        )
        .unwrap();
        std::fs::write(
            p.join("src/lib.rs"),
            r#"pub fn add(a: u8, b: u8) -> u8 { a + b }

#[cfg(test)]
mod tests {
    use super::*;
    #[test] fn it_passes() { assert_eq!(add(1, 2), 3); }
    #[test] #[ignore] fn it_is_ignored() {}
}
"#,
        )
        .unwrap();
        dir
    }

    #[test]
    fn libtest_summary_parses_passed_failed_ignored() {
        let stdout = "running 3 tests\n\
                      test it_passes ... ok\n\
                      test it_fails ... FAILED\n\
                      test it_skips ... ignored\n\
                      \n\
                      test result: ok. 2 passed; 1 failed; 1 ignored; 0 measured; 0 filtered out\n";
        let s = parse_libtest_summary(stdout);
        assert_eq!(s.passed, 2);
        assert_eq!(s.failed, 1);
        assert_eq!(s.ignored, 1);
    }

    #[test]
    fn nextest_summary_parses() {
        let stdout = "        Summary [   0.123s] 14 tests run: 14 passed, 0 failed, 0 skipped\n";
        let s = parse_libtest_summary(stdout);
        assert_eq!(s.passed, 14);
        assert_eq!(s.failed, 0);
    }

    #[test]
    fn workspace_fingerprint_changes_when_source_edited() {
        let dir = cargo_repo();
        let f1 = workspace_fingerprint(dir.path()).unwrap();
        // Edit the lib (changes mtime + size).
        std::thread::sleep(std::time::Duration::from_millis(15));
        std::fs::write(
            dir.path().join("src/lib.rs"),
            b"pub fn add(a: u8) -> u8 { a }\n",
        )
        .unwrap();
        let f2 = workspace_fingerprint(dir.path()).unwrap();
        assert_ne!(f1, f2);
    }

    #[test]
    fn workspace_fingerprint_skips_target_dir() {
        let dir = cargo_repo();
        let f1 = workspace_fingerprint(dir.path()).unwrap();
        // Drop a big stray file under target/ — fingerprint should not move.
        std::fs::create_dir_all(dir.path().join("target/debug/deps")).unwrap();
        std::fs::write(
            dir.path().join("target/debug/deps/junk.rs"),
            vec![0u8; 1024],
        )
        .unwrap();
        let f2 = workspace_fingerprint(dir.path()).unwrap();
        assert_eq!(f1, f2);
    }

    #[tokio::test]
    async fn cache_key_stable_when_workspace_unchanged() {
        let dir = cargo_repo();
        let ctx = Ctx::new(dir.path().canonicalize().unwrap());
        let args = json!({});
        let k1 = TestRun.cache_key(&args, &ctx).await.unwrap();
        let k2 = TestRun.cache_key(&args, &ctx).await.unwrap();
        assert_eq!(k1, k2);
    }

    #[tokio::test]
    async fn cache_key_shifts_after_source_edit() {
        let dir = cargo_repo();
        let ctx = Ctx::new(dir.path().canonicalize().unwrap());
        let args = json!({});
        let k1 = TestRun.cache_key(&args, &ctx).await.unwrap();
        std::thread::sleep(std::time::Duration::from_millis(15));
        std::fs::write(
            dir.path().join("src/lib.rs"),
            b"pub fn add(a: u8) -> u8 { a }\n",
        )
        .unwrap();
        let k2 = TestRun.cache_key(&args, &ctx).await.unwrap();
        assert_ne!(k1, k2);
    }

    #[tokio::test]
    async fn cache_key_differs_per_filter() {
        let dir = cargo_repo();
        let ctx = Ctx::new(dir.path().canonicalize().unwrap());
        let k_all = TestRun.cache_key(&json!({}), &ctx).await.unwrap();
        let k_a = TestRun
            .cache_key(&json!({"filter": "a"}), &ctx)
            .await
            .unwrap();
        let k_b = TestRun
            .cache_key(&json!({"filter": "b"}), &ctx)
            .await
            .unwrap();
        assert_ne!(k_all, k_a);
        assert_ne!(k_a, k_b);
    }

    #[tokio::test]
    async fn rejects_non_cargo_workspace() {
        let dir = tempfile::tempdir().unwrap();
        let ctx = Ctx::new(dir.path().canonicalize().unwrap());
        let err = TestRun.invoke(json!({}), &ctx).await.unwrap_err();
        match err {
            ToolError::InvalidArgs { detail, .. } => assert!(detail.contains("Cargo.toml")),
            other => panic!("expected InvalidArgs, got {other:?}"),
        }
    }

    #[tokio::test]
    #[ignore]
    /// Live integration: invokes `cargo test` on a tempdir crate. Enable via
    /// `cargo test -p forge-tools -- --ignored test::tests::actually_runs_cargo_test`.
    async fn actually_runs_cargo_test() {
        let dir = cargo_repo();
        let ctx = Ctx::new(dir.path().canonicalize().unwrap());
        let out = TestRun.invoke(json!({}), &ctx).await.unwrap();
        assert_eq!(out["passed"], 1);
        assert!(out["exit_code"].as_i64().unwrap() == 0);
    }
}

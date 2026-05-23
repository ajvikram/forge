//! `lint.run` — language-aware linter / formatter dispatch.
//!
//! M2 ships:
//! - Rust: `cargo clippy --all-targets -- -D warnings` (+ `cargo fmt` when `--fix`).
//! - Python: `ruff check .` (+ `ruff format` when `--fix`).
//! - Go: `gofmt -l .` (always; `gofmt -w .` when `--fix`) + `golangci-lint run`
//!   if installed.
//!
//! Like `test.run`, results are cached on the workspace fingerprint so
//! re-running with no source change is a cache hit.

use std::path::Path;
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

const DEFAULT_TIMEOUT_S: u64 = 300;
const OUTPUT_LIMIT_BYTES: usize = 16 * 1024;

#[derive(Debug, Deserialize, JsonSchema)]
struct LintArgs {
    /// When true, apply autofixes where the linter supports them (cargo
    /// fmt, ruff format, gofmt -w).
    #[serde(default)]
    fix: bool,
    #[serde(default)]
    workspace: Option<String>,
    #[serde(default)]
    timeout_s: Option<u64>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum LinterKind {
    Cargo,
    Ruff,
    Go,
}

impl LinterKind {
    fn id(&self) -> &'static str {
        match self {
            Self::Cargo => "cargo-clippy",
            Self::Ruff => "ruff",
            Self::Go => "gofmt-plus-golangci",
        }
    }
}

fn pick_linter(workspace: &Path) -> Option<LinterKind> {
    if workspace.join("Cargo.toml").exists() {
        return Some(LinterKind::Cargo);
    }
    if workspace.join("pyproject.toml").exists() || workspace.join("setup.py").exists() {
        return Some(LinterKind::Ruff);
    }
    if workspace.join("go.mod").exists() {
        return Some(LinterKind::Go);
    }
    None
}

pub struct LintRun;

#[async_trait]
impl Tool for LintRun {
    fn id(&self) -> &str {
        "lint.run"
    }
    fn description(&self) -> &str {
        "Run the project's linter / formatter. Detects Rust / Python / Go. \
         Pass {\"fix\": true} to apply autofixes."
    }
    fn schema(&self) -> Value {
        schema_for::<LintArgs>()
    }
    fn permissions(&self) -> Permissions {
        Permissions {
            shell: true,
            fs_read: true,
            ..Permissions::NONE
        }
    }

    async fn invoke(&self, args: Value, ctx: &Ctx) -> ToolResult {
        let args: LintArgs = serde_json::from_value(args).map_err(|e| ToolError::InvalidArgs {
            tool: self.id().to_string(),
            detail: e.to_string(),
        })?;
        let workspace = match &args.workspace {
            Some(rel) => resolve_path(&ctx.repo_root, rel)?,
            None => ctx.repo_root.clone(),
        };
        let kind = pick_linter(&workspace).ok_or_else(|| ToolError::InvalidArgs {
            tool: self.id().to_string(),
            detail: format!(
                "no Cargo.toml / pyproject.toml / setup.py / go.mod in {}",
                workspace.display()
            ),
        })?;
        let limit = args.timeout_s.unwrap_or(DEFAULT_TIMEOUT_S).clamp(5, 1800);

        let mut cmds = commands_for(kind, args.fix);
        let mut stdout_acc = String::new();
        let mut stderr_acc = String::new();
        let mut last_exit: Option<i32> = None;
        let mut any_failed = false;
        let t0 = Instant::now();

        for (cmd_name, mut cmd) in cmds.drain(..) {
            cmd.current_dir(&workspace)
                .stdin(Stdio::null())
                .stdout(Stdio::piped())
                .stderr(Stdio::piped());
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
            let code = output.status.code();
            last_exit = code;
            if code.unwrap_or(1) != 0 {
                any_failed = true;
            }
            stdout_acc.push_str(&format!("--- {cmd_name} ---\n"));
            stdout_acc.push_str(&String::from_utf8_lossy(&output.stdout));
            stderr_acc.push_str(&format!("--- {cmd_name} ---\n"));
            stderr_acc.push_str(&String::from_utf8_lossy(&output.stderr));
        }
        let duration_ms = t0.elapsed().as_millis() as u64;

        let (stdout, stdout_truncated) = truncate(&stdout_acc, OUTPUT_LIMIT_BYTES);
        let (stderr, stderr_truncated) = truncate(&stderr_acc, OUTPUT_LIMIT_BYTES);

        Ok(json!({
            "linter": kind.id(),
            "fix": args.fix,
            "exit_code": last_exit,
            "ok": !any_failed,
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
        let kind = pick_linter(&workspace)?;
        // Reuse the same workspace fingerprint as test.run.
        let fingerprint = crate::test::workspace_fingerprint_pub(&workspace).ok()?;
        let mut h = blake3::Hasher::new();
        h.update(self.id().as_bytes());
        h.update(b"|");
        h.update(args.to_string().as_bytes());
        h.update(b"|");
        h.update(kind.id().as_bytes());
        h.update(b"|");
        h.update(&fingerprint);
        Some(h.finalize().as_bytes().to_vec())
    }
}

fn commands_for(kind: LinterKind, fix: bool) -> Vec<(String, Command)> {
    match kind {
        LinterKind::Cargo => {
            let mut out = Vec::new();
            let mut clippy = Command::new("cargo");
            clippy
                .arg("clippy")
                .arg("--all-targets")
                .arg("--")
                .arg("-D")
                .arg("warnings");
            out.push(("cargo clippy".into(), clippy));
            let mut fmt = Command::new("cargo");
            if fix {
                fmt.arg("fmt").arg("--all");
            } else {
                fmt.arg("fmt").arg("--all").arg("--").arg("--check");
            }
            out.push(("cargo fmt".into(), fmt));
            out
        }
        LinterKind::Ruff => {
            let mut out = Vec::new();
            let mut check = Command::new("ruff");
            check.arg("check").arg(".");
            if fix {
                check.arg("--fix");
            }
            out.push(("ruff check".into(), check));
            let mut format = Command::new("ruff");
            if fix {
                format.arg("format").arg(".");
            } else {
                format.arg("format").arg("--check").arg(".");
            }
            out.push(("ruff format".into(), format));
            out
        }
        LinterKind::Go => {
            let mut out = Vec::new();
            let mut gofmt = Command::new("gofmt");
            if fix {
                gofmt.arg("-w").arg(".");
            } else {
                gofmt.arg("-l").arg(".");
            }
            out.push(("gofmt".into(), gofmt));
            if which::which("golangci-lint").is_ok() {
                let mut lint = Command::new("golangci-lint");
                lint.arg("run");
                out.push(("golangci-lint".into(), lint));
            }
            out
        }
    }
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

    #[test]
    fn pick_linter_detects_rust() {
        let dir = tempfile::tempdir().unwrap();
        std::fs::write(dir.path().join("Cargo.toml"), b"[package]\n").unwrap();
        assert!(matches!(pick_linter(dir.path()), Some(LinterKind::Cargo)));
    }

    #[test]
    fn pick_linter_detects_python() {
        let dir = tempfile::tempdir().unwrap();
        std::fs::write(dir.path().join("pyproject.toml"), b"x").unwrap();
        assert!(matches!(pick_linter(dir.path()), Some(LinterKind::Ruff)));
    }

    #[test]
    fn pick_linter_detects_go() {
        let dir = tempfile::tempdir().unwrap();
        std::fs::write(dir.path().join("go.mod"), b"module x\n").unwrap();
        assert!(matches!(pick_linter(dir.path()), Some(LinterKind::Go)));
    }

    #[test]
    fn pick_linter_none_for_unknown_workspace() {
        let dir = tempfile::tempdir().unwrap();
        assert!(pick_linter(dir.path()).is_none());
    }

    #[tokio::test]
    async fn rejects_unknown_workspace() {
        let dir = tempfile::tempdir().unwrap();
        let ctx = Ctx::new(dir.path().canonicalize().unwrap());
        let err = LintRun.invoke(json!({}), &ctx).await.unwrap_err();
        assert!(matches!(err, ToolError::InvalidArgs { .. }));
    }

    #[tokio::test]
    async fn cache_key_changes_when_source_edited() {
        let dir = tempfile::tempdir().unwrap();
        std::fs::write(dir.path().join("Cargo.toml"), b"[package]\nname=\"x\"\n").unwrap();
        std::fs::create_dir_all(dir.path().join("src")).unwrap();
        std::fs::write(dir.path().join("src/lib.rs"), b"// a\n").unwrap();
        let ctx = Ctx::new(dir.path().canonicalize().unwrap());
        let k1 = LintRun.cache_key(&json!({}), &ctx).await.unwrap();
        std::thread::sleep(std::time::Duration::from_millis(15));
        std::fs::write(dir.path().join("src/lib.rs"), b"// b\n").unwrap();
        let k2 = LintRun.cache_key(&json!({}), &ctx).await.unwrap();
        assert_ne!(k1, k2);
    }
}

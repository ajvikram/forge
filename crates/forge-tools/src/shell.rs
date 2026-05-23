//! `shell.exec` tool. Spawns a single subprocess with an explicit cmd +
//! argv vector (no shell interpolation). Allowlists the small set of
//! commands the agent needs to drive a Rust build during M0. Arbitrary
//! commands require the caller to construct [`ShellExec`] with
//! `allow_arbitrary = true`, which the CLI gates behind `--allow-shell`.

use std::path::PathBuf;
use std::process::Stdio;
use std::time::Duration;

use async_trait::async_trait;
use schemars::JsonSchema;
use serde::Deserialize;
use serde_json::{json, Value};
use tokio::process::Command;
use tokio::time::timeout;

use crate::tool::{schema_for, Ctx, Permissions, Tool, ToolError, ToolResult};

const DEFAULT_TIMEOUT_S: u64 = 60;
const MAX_TIMEOUT_S: u64 = 300;
const OUTPUT_LIMIT_BYTES: usize = 10 * 1024;

/// Commands the agent may run without `--allow-shell`. Per M0-PLAN T9.
pub const M0_ALLOWLIST: &[&str] = &["cargo", "ls", "pwd", "git", "cat", "echo"];

#[derive(Debug, Deserialize, JsonSchema)]
struct ExecArgs {
    cmd: String,
    #[serde(default)]
    args: Vec<String>,
    /// Working directory, relative to `repo_root`. Defaults to the root.
    #[serde(default)]
    cwd: Option<String>,
    /// Per-call timeout in seconds. Clamped to `MAX_TIMEOUT_S`.
    #[serde(default)]
    timeout_s: Option<u64>,
}

pub struct ShellExec {
    pub allow_arbitrary: bool,
    pub allowlist: &'static [&'static str],
}

impl Default for ShellExec {
    fn default() -> Self {
        Self {
            allow_arbitrary: false,
            allowlist: M0_ALLOWLIST,
        }
    }
}

impl ShellExec {
    pub fn allowing_arbitrary() -> Self {
        Self {
            allow_arbitrary: true,
            allowlist: M0_ALLOWLIST,
        }
    }
}

#[async_trait]
impl Tool for ShellExec {
    fn id(&self) -> &str {
        "shell.exec"
    }
    fn description(&self) -> &str {
        "Run an allowlisted command with explicit argv. Captures stdout/stderr (truncated to 10 KB) and exit code."
    }
    fn schema(&self) -> Value {
        schema_for::<ExecArgs>()
    }
    fn permissions(&self) -> Permissions {
        Permissions::shell()
    }
    async fn invoke(&self, args: Value, ctx: &Ctx) -> ToolResult {
        let args: ExecArgs = serde_json::from_value(args).map_err(|e| ToolError::InvalidArgs {
            tool: self.id().to_string(),
            detail: e.to_string(),
        })?;
        if !self.allow_arbitrary && !self.allowlist.contains(&args.cmd.as_str()) {
            return Err(ToolError::NotAllowed { cmd: args.cmd });
        }
        let cwd: PathBuf = match &args.cwd {
            Some(rel) => resolve_cwd(&ctx.repo_root, rel)?,
            None => ctx.repo_root.clone(),
        };
        let limit = args
            .timeout_s
            .unwrap_or(DEFAULT_TIMEOUT_S)
            .clamp(1, MAX_TIMEOUT_S);
        let mut command = Command::new(&args.cmd);
        command
            .args(&args.args)
            .current_dir(&cwd)
            .stdin(Stdio::null())
            .stdout(Stdio::piped())
            .stderr(Stdio::piped());

        let child = command.spawn().map_err(|source| ToolError::Io {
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

        let (stdout, stdout_truncated) = truncate_utf8(&output.stdout, OUTPUT_LIMIT_BYTES);
        let (stderr, stderr_truncated) = truncate_utf8(&output.stderr, OUTPUT_LIMIT_BYTES);
        let exit_code = output.status.code();
        Ok(json!({
            "cmd": args.cmd,
            "args": args.args,
            "exit_code": exit_code,
            "stdout": stdout,
            "stderr": stderr,
            "stdout_truncated": stdout_truncated,
            "stderr_truncated": stderr_truncated,
        }))
    }
}

fn resolve_cwd(root: &std::path::Path, rel: &str) -> Result<PathBuf, ToolError> {
    let root = root.canonicalize().map_err(|source| ToolError::Io {
        tool: "shell".into(),
        source,
    })?;
    let joined = if std::path::Path::new(rel).is_absolute() {
        PathBuf::from(rel)
    } else {
        root.join(rel)
    };
    let canon = joined.canonicalize().map_err(|source| ToolError::Io {
        tool: "shell".into(),
        source,
    })?;
    if !canon.starts_with(&root) {
        return Err(ToolError::PathEscape { path: rel.into() });
    }
    Ok(canon)
}

fn truncate_utf8(bytes: &[u8], limit: usize) -> (String, bool) {
    if bytes.len() <= limit {
        return (String::from_utf8_lossy(bytes).into_owned(), false);
    }
    let mut end = limit;
    while end > 0 && std::str::from_utf8(&bytes[..end]).is_err() {
        end -= 1;
    }
    (String::from_utf8_lossy(&bytes[..end]).into_owned(), true)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn ctx() -> (tempfile::TempDir, Ctx) {
        let dir = tempfile::tempdir().unwrap();
        let root = dir.path().canonicalize().unwrap();
        let ctx = Ctx::new(root);
        (dir, ctx)
    }

    #[tokio::test]
    async fn rejects_command_not_on_allowlist() {
        let (_d, c) = ctx();
        let err = ShellExec::default()
            .invoke(json!({"cmd": "rm", "args": ["-rf", "/"]}), &c)
            .await
            .unwrap_err();
        assert!(matches!(err, ToolError::NotAllowed { .. }));
    }

    #[tokio::test]
    async fn allows_echo_and_captures_output() {
        let (_d, c) = ctx();
        let out = ShellExec::default()
            .invoke(json!({"cmd": "echo", "args": ["hello"]}), &c)
            .await
            .unwrap();
        assert_eq!(out["exit_code"], 0);
        assert!(out["stdout"].as_str().unwrap().contains("hello"));
    }

    #[tokio::test]
    async fn arbitrary_flag_bypasses_allowlist() {
        let (_d, c) = ctx();
        let out = ShellExec::allowing_arbitrary()
            .invoke(json!({"cmd": "printf", "args": ["%s", "ok"]}), &c)
            .await
            .unwrap();
        assert_eq!(out["stdout"], "ok");
    }

    #[tokio::test]
    async fn nonzero_exit_is_propagated_not_errored() {
        let (_d, c) = ctx();
        let out = ShellExec::default()
            .invoke(
                json!({"cmd": "ls", "args": ["nonexistent_path_xyz_abc"]}),
                &c,
            )
            .await
            .unwrap();
        assert_ne!(out["exit_code"], 0);
        assert!(!out["stderr"].as_str().unwrap().is_empty());
    }

    #[tokio::test]
    async fn output_truncated_above_limit() {
        let (_d, c) = ctx();
        // Generate ~20 KB of output via repeated `echo`.
        // Use `cat` reading from /dev/zero through head — but cat isn't on
        // every PATH config; use python-free approach. The simplest is
        // running ls on /etc many times; even simpler: pre-write a big file
        // and `cat` it.
        let big = "x".repeat(20_000);
        std::fs::write(c.repo_root.join("big.txt"), &big).unwrap();
        let out = ShellExec::default()
            .invoke(json!({"cmd": "cat", "args": ["big.txt"]}), &c)
            .await
            .unwrap();
        assert!(
            out["stdout"].as_str().unwrap().len() <= OUTPUT_LIMIT_BYTES,
            "stdout not truncated"
        );
        assert_eq!(out["stdout_truncated"], true);
    }

    #[tokio::test]
    async fn timeout_returns_timeout_error() {
        // Hack: use `cat` with no args reads from stdin (which we set to null
        // → EOF immediately, so cat exits fast). Need a long-running command.
        // `sleep` isn't on our allowlist; use arbitrary mode.
        let (_d, c) = ctx();
        let err = ShellExec::allowing_arbitrary()
            .invoke(json!({"cmd": "sleep", "args": ["10"], "timeout_s": 1}), &c)
            .await
            .unwrap_err();
        match err {
            ToolError::Timeout { seconds, .. } => assert_eq!(seconds, 1),
            other => panic!("expected timeout, got {other:?}"),
        }
    }

    #[tokio::test]
    async fn cwd_outside_root_is_rejected() {
        let (_d, c) = ctx();
        let err = ShellExec::default()
            .invoke(json!({"cmd": "ls", "cwd": "/etc"}), &c)
            .await
            .unwrap_err();
        assert!(matches!(err, ToolError::PathEscape { .. }));
    }
}

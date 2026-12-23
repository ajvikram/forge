//! Structured git tools. Shells out to the `git` binary (already on the
//! M0 shell allowlist), parses porcelain output, returns JSON. The point
//! is to give the LLM tool-call schemas and the Policy Enforcer a
//! tool-id-granular view of what the agent is doing — not "shell.exec git
//! something" but `git.commit { message: ... }`.
//!
//! Permission model is layered:
//! - read-only ops declare [`Permissions::fs_read`] + shell,
//! - local-mutating ops declare [`Permissions::git_write`] (fs_write + shell),
//! - remote ops declare [`Permissions::git_network`].
//!
//! Anything destructive (`reset --hard`, `push --force`, `branch -D`)
//! additionally sets [`Permissions::dangerous_git`], which PE6 gates
//! behind `--allow-dangerous-git`.

use std::path::Path;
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
const NETWORK_TIMEOUT_S: u64 = 120;
const OUTPUT_LIMIT_BYTES: usize = 32 * 1024;

/// Run `git` with `args` in `cwd` under a timeout, capturing stdout/stderr.
/// Returns the full `Output` so callers can branch on exit code; the
/// caller is responsible for turning a non-zero exit into a structured
/// error if that's what its semantics demand. `tool_id` is used only to
/// tag IO errors.
async fn run_git(
    tool_id: &str,
    cwd: &Path,
    args: &[&str],
    timeout_s: u64,
) -> Result<std::process::Output, ToolError> {
    let mut cmd = Command::new("git");
    cmd.args(args)
        .current_dir(cwd)
        .stdin(Stdio::null())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped());
    let child = cmd.spawn().map_err(|source| ToolError::Io {
        tool: tool_id.to_string(),
        source,
    })?;
    match timeout(Duration::from_secs(timeout_s), child.wait_with_output()).await {
        Ok(res) => res.map_err(|source| ToolError::Io {
            tool: tool_id.to_string(),
            source,
        }),
        Err(_) => Err(ToolError::Timeout {
            tool: tool_id.to_string(),
            seconds: timeout_s,
        }),
    }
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

fn exit_to_err(tool_id: &str, output: &std::process::Output) -> Option<ToolError> {
    if output.status.success() {
        return None;
    }
    let (stderr, _) = truncate_utf8(&output.stderr, 4 * 1024);
    Some(ToolError::Other(format!(
        "{tool_id}: git exited {:?}: {}",
        output.status.code(),
        stderr.trim()
    )))
}

// ============================================================
// git.status — read-only
// ============================================================

#[derive(Debug, Deserialize, JsonSchema, Default)]
struct StatusArgs {}

/// `git.status` — current branch + porcelain-v2 parse of working-tree state.
/// Returns `{ branch, upstream, ahead, behind, files: [{ path, index,
/// worktree }, ...] }`. No mutation, no network.
pub struct GitStatus;

#[async_trait]
impl Tool for GitStatus {
    fn id(&self) -> &str {
        "git.status"
    }
    fn description(&self) -> &str {
        "Report current branch, upstream tracking, and working-tree state (staged/unstaged/untracked files). Read-only."
    }
    fn schema(&self) -> Value {
        schema_for::<StatusArgs>()
    }
    fn permissions(&self) -> Permissions {
        Permissions {
            fs_read: true,
            shell: true,
            ..Permissions::NONE
        }
    }
    async fn invoke(&self, _args: Value, ctx: &Ctx) -> ToolResult {
        let out = run_git(
            self.id(),
            &ctx.repo_root,
            &[
                "status",
                "--porcelain=v2",
                "--branch",
                "--untracked-files=all",
            ],
            DEFAULT_TIMEOUT_S,
        )
        .await?;
        if let Some(e) = exit_to_err(self.id(), &out) {
            return Err(e);
        }
        let (stdout, _) = truncate_utf8(&out.stdout, OUTPUT_LIMIT_BYTES);
        Ok(parse_porcelain_v2(&stdout))
    }
}

/// Parse `git status --porcelain=v2 --branch` output into structured JSON.
/// Public for tests.
pub fn parse_porcelain_v2(s: &str) -> Value {
    let mut branch: Option<String> = None;
    let mut upstream: Option<String> = None;
    let mut ahead: i64 = 0;
    let mut behind: i64 = 0;
    let mut files: Vec<Value> = Vec::new();

    for line in s.lines() {
        if let Some(rest) = line.strip_prefix("# branch.head ") {
            branch = Some(rest.to_string());
        } else if let Some(rest) = line.strip_prefix("# branch.upstream ") {
            upstream = Some(rest.to_string());
        } else if let Some(rest) = line.strip_prefix("# branch.ab ") {
            // Format: `+N -M`
            let mut parts = rest.split_whitespace();
            if let Some(p) = parts.next() {
                ahead = p.trim_start_matches('+').parse().unwrap_or(0);
            }
            if let Some(p) = parts.next() {
                behind = p.trim_start_matches('-').parse().unwrap_or(0);
            }
        } else if let Some(rest) = line.strip_prefix("1 ") {
            // Ordinary change: `XY sub mH mI mW hH hI path` (8 fields).
            let tokens: Vec<&str> = rest.splitn(8, ' ').collect();
            if tokens.len() == 8 {
                let xy = tokens[0];
                let (index_c, worktree_c) = (
                    xy.chars().next().unwrap_or('?'),
                    xy.chars().nth(1).unwrap_or('?'),
                );
                files.push(json!({
                    "path": tokens[7],
                    "index": index_c.to_string(),
                    "worktree": worktree_c.to_string(),
                    "kind": "changed",
                }));
            }
        } else if let Some(rest) = line.strip_prefix("2 ") {
            // Renamed/copied: `XY sub mH mI mW hH hI Rscore path<TAB>orig` (9 fields).
            let tokens: Vec<&str> = rest.splitn(9, ' ').collect();
            if tokens.len() == 9 {
                let xy = tokens[0];
                let (index_c, worktree_c) = (
                    xy.chars().next().unwrap_or('?'),
                    xy.chars().nth(1).unwrap_or('?'),
                );
                let mut path_split = tokens[8].splitn(2, '\t');
                let new_path = path_split.next().unwrap_or("");
                let orig_path = path_split.next().unwrap_or("");
                files.push(json!({
                    "path": new_path,
                    "orig_path": orig_path,
                    "index": index_c.to_string(),
                    "worktree": worktree_c.to_string(),
                    "kind": "renamed",
                }));
            }
        } else if let Some(rest) = line.strip_prefix("? ") {
            files.push(json!({
                "path": rest,
                "index": ".",
                "worktree": "?",
                "kind": "untracked",
            }));
        } else if let Some(rest) = line.strip_prefix("! ") {
            files.push(json!({
                "path": rest,
                "index": ".",
                "worktree": "!",
                "kind": "ignored",
            }));
        }
    }

    json!({
        "branch": branch,
        "upstream": upstream,
        "ahead": ahead,
        "behind": behind,
        "files": files,
        "clean": files.is_empty(),
    })
}

// ============================================================
// git.diff — read
// ============================================================

#[derive(Debug, Deserialize, JsonSchema)]
struct DiffArgs {
    /// `true` → diff the index against HEAD (staged changes). `false`
    /// (default) → diff the working tree against the index.
    #[serde(default)]
    staged: bool,
    /// Range base (e.g. `main`). When both `base` and `head` are set,
    /// diffs `base...head` regardless of `staged`.
    #[serde(default)]
    base: Option<String>,
    /// Range head; defaults to `HEAD` if `base` is set but `head` isn't.
    #[serde(default)]
    head: Option<String>,
    /// Limit diff to these paths (relative to repo root).
    #[serde(default)]
    paths: Vec<String>,
    /// Cap on diff body bytes returned (the stat line is always full).
    /// Defaults to 32 KiB.
    #[serde(default)]
    max_bytes: Option<usize>,
}

pub struct GitDiff;

#[async_trait]
impl Tool for GitDiff {
    fn id(&self) -> &str {
        "git.diff"
    }
    fn description(&self) -> &str {
        "Show a unified diff: working tree, staged changes, or a commit range. Returns the diff body and a stat summary. Read-only."
    }
    fn schema(&self) -> Value {
        schema_for::<DiffArgs>()
    }
    fn permissions(&self) -> Permissions {
        Permissions {
            fs_read: true,
            shell: true,
            ..Permissions::NONE
        }
    }
    async fn invoke(&self, args: Value, ctx: &Ctx) -> ToolResult {
        let args: DiffArgs = serde_json::from_value(args).map_err(|e| ToolError::InvalidArgs {
            tool: self.id().to_string(),
            detail: e.to_string(),
        })?;
        for p in &args.paths {
            if !is_within_repo(&ctx.repo_root, p) {
                return Err(ToolError::PathEscape { path: p.clone() });
            }
        }
        let limit = args.max_bytes.unwrap_or(32 * 1024);

        let mut diff_argv: Vec<String> = vec!["diff".into()];
        if let Some(base) = &args.base {
            let head = args.head.clone().unwrap_or_else(|| "HEAD".into());
            diff_argv.push(format!("{base}...{head}"));
        } else if args.staged {
            diff_argv.push("--staged".into());
        }
        if !args.paths.is_empty() {
            diff_argv.push("--".into());
            diff_argv.extend(args.paths.iter().cloned());
        }
        let body_args: Vec<&str> = diff_argv.iter().map(|s| s.as_str()).collect();
        let body = run_git(self.id(), &ctx.repo_root, &body_args, DEFAULT_TIMEOUT_S).await?;
        if let Some(e) = exit_to_err(self.id(), &body) {
            return Err(e);
        }
        let (diff_text, truncated) = truncate_utf8(&body.stdout, limit);

        // Stat summary uses the same arg shape with --stat injected.
        let mut stat_argv = diff_argv.clone();
        stat_argv.insert(1, "--stat".into());
        let stat_args: Vec<&str> = stat_argv.iter().map(|s| s.as_str()).collect();
        let stat = run_git(self.id(), &ctx.repo_root, &stat_args, DEFAULT_TIMEOUT_S).await?;
        let (stat_text, _) = truncate_utf8(&stat.stdout, 4 * 1024);

        Ok(json!({
            "diff": diff_text,
            "stat": stat_text.trim(),
            "truncated": truncated,
        }))
    }
}

// ============================================================
// git.log — read
// ============================================================

#[derive(Debug, Deserialize, JsonSchema)]
struct LogArgs {
    /// Max commits to return. Defaults to 20, clamped to 200.
    #[serde(default)]
    limit: Option<u32>,
    /// Only commits that touch this path (relative to repo root).
    #[serde(default)]
    path: Option<String>,
    /// Branch or revision to log from. Defaults to current HEAD.
    #[serde(default)]
    branch: Option<String>,
}

pub struct GitLog;

const LOG_SEPARATOR: &str = "\x1eFORGE_LOG_FIELD\x1e";
const LOG_RECORD: &str = "\x1eFORGE_LOG_REC\x1e";

#[async_trait]
impl Tool for GitLog {
    fn id(&self) -> &str {
        "git.log"
    }
    fn description(&self) -> &str {
        "List recent commits with author, date, and subject. Read-only."
    }
    fn schema(&self) -> Value {
        schema_for::<LogArgs>()
    }
    fn permissions(&self) -> Permissions {
        Permissions {
            fs_read: true,
            shell: true,
            ..Permissions::NONE
        }
    }
    async fn invoke(&self, args: Value, ctx: &Ctx) -> ToolResult {
        let args: LogArgs = serde_json::from_value(args).map_err(|e| ToolError::InvalidArgs {
            tool: self.id().to_string(),
            detail: e.to_string(),
        })?;
        let limit = args.limit.unwrap_or(20).clamp(1, 200);
        if let Some(p) = &args.path {
            if !is_within_repo(&ctx.repo_root, p) {
                return Err(ToolError::PathEscape { path: p.clone() });
            }
        }
        let fmt = format!(
            "%H{f}%an{f}%ae{f}%aI{f}%s{r}",
            f = LOG_SEPARATOR,
            r = LOG_RECORD
        );
        let limit_arg = format!("-{limit}");
        let pretty_arg = format!("--pretty=format:{fmt}");
        let mut argv: Vec<&str> = vec!["log", &limit_arg, &pretty_arg];
        if let Some(b) = &args.branch {
            argv.push(b.as_str());
        }
        let path_str;
        if let Some(p) = &args.path {
            argv.push("--");
            path_str = p.clone();
            argv.push(&path_str);
        }
        let out = run_git(self.id(), &ctx.repo_root, &argv, DEFAULT_TIMEOUT_S).await?;
        if let Some(e) = exit_to_err(self.id(), &out) {
            return Err(e);
        }
        let stdout = String::from_utf8_lossy(&out.stdout);
        Ok(json!({ "commits": parse_log_records(&stdout) }))
    }
}

pub fn parse_log_records(s: &str) -> Vec<Value> {
    let mut out = Vec::new();
    for rec in s.split(LOG_RECORD) {
        let rec = rec.trim_matches('\n');
        if rec.is_empty() {
            continue;
        }
        let parts: Vec<&str> = rec.split(LOG_SEPARATOR).collect();
        if parts.len() < 5 {
            continue;
        }
        out.push(json!({
            "sha": parts[0],
            "author_name": parts[1],
            "author_email": parts[2],
            "date": parts[3],
            "subject": parts[4],
        }));
    }
    out
}

// ============================================================
// git.show — read
// ============================================================

#[derive(Debug, Deserialize, JsonSchema)]
struct ShowArgs {
    /// Revision to show (`HEAD`, sha prefix, branch, tag…). Required.
    rev: String,
    /// Cap on diff body bytes returned. Defaults to 32 KiB.
    #[serde(default)]
    max_bytes: Option<usize>,
}

pub struct GitShow;

#[async_trait]
impl Tool for GitShow {
    fn id(&self) -> &str {
        "git.show"
    }
    fn description(&self) -> &str {
        "Show metadata and diff for a single commit/revision."
    }
    fn schema(&self) -> Value {
        schema_for::<ShowArgs>()
    }
    fn permissions(&self) -> Permissions {
        Permissions {
            fs_read: true,
            shell: true,
            ..Permissions::NONE
        }
    }
    async fn invoke(&self, args: Value, ctx: &Ctx) -> ToolResult {
        let args: ShowArgs = serde_json::from_value(args).map_err(|e| ToolError::InvalidArgs {
            tool: self.id().to_string(),
            detail: e.to_string(),
        })?;
        if args.rev.trim().is_empty() {
            return Err(ToolError::InvalidArgs {
                tool: self.id().to_string(),
                detail: "rev must be non-empty".into(),
            });
        }
        let limit = args.max_bytes.unwrap_or(32 * 1024);

        // Header (json-ish via separator format).
        let fmt = format!("%H{f}%an{f}%ae{f}%aI{f}%s{f}%b", f = LOG_SEPARATOR);
        let pretty_arg = format!("--pretty=format:{fmt}");
        let header_out = run_git(
            self.id(),
            &ctx.repo_root,
            &["show", "--no-patch", &pretty_arg, &args.rev],
            DEFAULT_TIMEOUT_S,
        )
        .await?;
        if let Some(e) = exit_to_err(self.id(), &header_out) {
            return Err(e);
        }
        let header_str = String::from_utf8_lossy(&header_out.stdout);
        let header = header_str.split(LOG_SEPARATOR).collect::<Vec<_>>();
        let (sha, author_name, author_email, date, subject, body) = if header.len() >= 6 {
            (
                header[0].trim().to_string(),
                header[1].trim().to_string(),
                header[2].trim().to_string(),
                header[3].trim().to_string(),
                header[4].trim().to_string(),
                header[5].trim().to_string(),
            )
        } else {
            (
                args.rev.clone(),
                String::new(),
                String::new(),
                String::new(),
                String::new(),
                String::new(),
            )
        };

        // Diff body.
        let body_out = run_git(
            self.id(),
            &ctx.repo_root,
            &["show", "--no-color", "--format=", &args.rev],
            DEFAULT_TIMEOUT_S,
        )
        .await?;
        let (diff_text, truncated) = truncate_utf8(&body_out.stdout, limit);

        // Numstat for files list.
        let stat_out = run_git(
            self.id(),
            &ctx.repo_root,
            &["show", "--numstat", "--format=", &args.rev],
            DEFAULT_TIMEOUT_S,
        )
        .await?;
        let stat_str = String::from_utf8_lossy(&stat_out.stdout);
        let files: Vec<Value> = stat_str
            .lines()
            .filter_map(|line| {
                let parts: Vec<&str> = line.split('\t').collect();
                if parts.len() != 3 {
                    return None;
                }
                Some(json!({
                    "additions": parts[0].parse::<u64>().unwrap_or(0),
                    "deletions": parts[1].parse::<u64>().unwrap_or(0),
                    "path": parts[2],
                }))
            })
            .collect();

        Ok(json!({
            "sha": sha,
            "author_name": author_name,
            "author_email": author_email,
            "date": date,
            "subject": subject,
            "body": body,
            "files": files,
            "diff": diff_text,
            "truncated": truncated,
        }))
    }
}

// ============================================================
// git.blame — read
// ============================================================

#[derive(Debug, Deserialize, JsonSchema)]
struct BlameArgs {
    /// File to blame. Required.
    path: String,
    /// 1-based first line (inclusive). Omit to blame the whole file.
    #[serde(default)]
    line_start: Option<u32>,
    /// 1-based last line (inclusive). Omit to blame to end of file.
    #[serde(default)]
    line_end: Option<u32>,
}

pub struct GitBlame;

#[async_trait]
impl Tool for GitBlame {
    fn id(&self) -> &str {
        "git.blame"
    }
    fn description(&self) -> &str {
        "Attribute each line of a file to a commit + author. Optionally restrict to a line range."
    }
    fn schema(&self) -> Value {
        schema_for::<BlameArgs>()
    }
    fn permissions(&self) -> Permissions {
        Permissions {
            fs_read: true,
            shell: true,
            ..Permissions::NONE
        }
    }
    async fn invoke(&self, args: Value, ctx: &Ctx) -> ToolResult {
        let args: BlameArgs = serde_json::from_value(args).map_err(|e| ToolError::InvalidArgs {
            tool: self.id().to_string(),
            detail: e.to_string(),
        })?;
        if !is_within_repo(&ctx.repo_root, &args.path) {
            return Err(ToolError::PathEscape { path: args.path });
        }
        let mut argv: Vec<String> = vec!["blame".into(), "--porcelain".into()];
        if let (Some(s), Some(e)) = (args.line_start, args.line_end) {
            argv.push("-L".into());
            argv.push(format!("{s},{e}"));
        } else if let Some(s) = args.line_start {
            argv.push("-L".into());
            argv.push(format!("{s},+1"));
        }
        argv.push(args.path.clone());
        let argv_ref: Vec<&str> = argv.iter().map(|s| s.as_str()).collect();
        let out = run_git(self.id(), &ctx.repo_root, &argv_ref, DEFAULT_TIMEOUT_S).await?;
        if let Some(e) = exit_to_err(self.id(), &out) {
            return Err(e);
        }
        let stdout = String::from_utf8_lossy(&out.stdout);
        Ok(json!({ "lines": parse_blame_porcelain(&stdout) }))
    }
}

pub fn parse_blame_porcelain(s: &str) -> Vec<Value> {
    let mut out = Vec::new();
    let mut sha: String = String::new();
    let mut author: String = String::new();
    let mut date: String = String::new();
    let mut lineno: u64 = 0;

    for line in s.lines() {
        if let Some(text) = line.strip_prefix('\t') {
            // Content line for the current header block.
            out.push(json!({
                "line": lineno,
                "sha": sha,
                "author": author,
                "date": date,
                "text": text,
            }));
        } else if let Some(rest) = line.strip_prefix("author ") {
            author = rest.to_string();
        } else if let Some(rest) = line.strip_prefix("author-time ") {
            date = rest.to_string();
        } else if line.len() >= 40 && line[..40].chars().all(|c| c.is_ascii_hexdigit()) {
            // SHA header: `<sha> <orig-line> <final-line> [<count>]`.
            let mut parts = line.split_whitespace();
            if let Some(s) = parts.next() {
                sha = s.to_string();
            }
            parts.next(); // orig-line
            if let Some(f) = parts.next() {
                lineno = f.parse().unwrap_or(0);
            }
        }
    }
    out
}

// ============================================================
// git.branch — list (read) + create (write); delete is a separate tool
// ============================================================

#[derive(Debug, Deserialize, JsonSchema)]
#[serde(rename_all = "lowercase", tag = "action")]
enum BranchAction {
    List,
    Create {
        /// New branch name.
        name: String,
        /// Starting point (sha / branch / tag). Defaults to HEAD.
        #[serde(default)]
        from: Option<String>,
    },
}

#[derive(Debug, Deserialize, JsonSchema)]
struct BranchArgs {
    #[serde(flatten)]
    action: BranchAction,
}

pub struct GitBranch;

#[async_trait]
impl Tool for GitBranch {
    fn id(&self) -> &str {
        "git.branch"
    }
    fn description(&self) -> &str {
        "List branches (action=list) or create a branch (action=create). Branch deletion lives in git.branch.delete and requires --allow-dangerous-git."
    }
    fn schema(&self) -> Value {
        schema_for::<BranchArgs>()
    }
    fn permissions(&self) -> Permissions {
        Permissions::git_write()
    }
    async fn invoke(&self, args: Value, ctx: &Ctx) -> ToolResult {
        let args: BranchArgs =
            serde_json::from_value(args).map_err(|e| ToolError::InvalidArgs {
                tool: self.id().to_string(),
                detail: e.to_string(),
            })?;
        match args.action {
            BranchAction::List => {
                let out = run_git(
                    self.id(),
                    &ctx.repo_root,
                    &["branch", "--list", "--format=%(HEAD)%00%(refname:short)"],
                    DEFAULT_TIMEOUT_S,
                )
                .await?;
                if let Some(e) = exit_to_err(self.id(), &out) {
                    return Err(e);
                }
                let stdout = String::from_utf8_lossy(&out.stdout);
                let mut current: Option<String> = None;
                let branches: Vec<Value> = stdout
                    .lines()
                    .filter_map(|line| {
                        let (marker, name) = line.split_once('\x00')?;
                        let is_current = marker.trim() == "*";
                        if is_current {
                            current = Some(name.to_string());
                        }
                        Some(json!({ "name": name, "current": is_current }))
                    })
                    .collect();
                Ok(json!({ "current": current, "branches": branches }))
            }
            BranchAction::Create { name, from } => {
                if name.trim().is_empty() {
                    return Err(ToolError::InvalidArgs {
                        tool: self.id().to_string(),
                        detail: "branch name must be non-empty".into(),
                    });
                }
                let mut argv: Vec<String> = vec!["branch".into(), name.clone()];
                if let Some(f) = &from {
                    argv.push(f.clone());
                }
                let argv_ref: Vec<&str> = argv.iter().map(|s| s.as_str()).collect();
                let out = run_git(self.id(), &ctx.repo_root, &argv_ref, DEFAULT_TIMEOUT_S).await?;
                if let Some(e) = exit_to_err(self.id(), &out) {
                    return Err(e);
                }
                Ok(json!({ "name": name, "from": from }))
            }
        }
    }
}

// ============================================================
// git.commit — local mutation (fs_write + shell)
// ============================================================

#[derive(Debug, Deserialize, JsonSchema)]
struct CommitArgs {
    /// Commit message. Required, non-empty.
    message: String,
    /// Paths to stage before committing. If empty, commits whatever is
    /// already staged. Use `["."]` to stage everything in the worktree.
    #[serde(default)]
    add: Vec<String>,
    /// Override author. Format `Name <email>`. Defaults to git config.
    #[serde(default)]
    author: Option<String>,
    /// Allow an empty commit (default false).
    #[serde(default)]
    allow_empty: bool,
}

/// `git.commit` — stage `add` (if any) then commit. Returns
/// `{ sha, summary, files_changed }`. Local mutation only; nothing is
/// pushed.
pub struct GitCommit;

#[async_trait]
impl Tool for GitCommit {
    fn id(&self) -> &str {
        "git.commit"
    }
    fn description(&self) -> &str {
        "Create a commit. Optionally stages paths first via `git add`. Returns the new commit SHA and summary line."
    }
    fn schema(&self) -> Value {
        schema_for::<CommitArgs>()
    }
    fn permissions(&self) -> Permissions {
        Permissions::git_write()
    }
    async fn invoke(&self, args: Value, ctx: &Ctx) -> ToolResult {
        let args: CommitArgs =
            serde_json::from_value(args).map_err(|e| ToolError::InvalidArgs {
                tool: self.id().to_string(),
                detail: e.to_string(),
            })?;
        if args.message.trim().is_empty() {
            return Err(ToolError::InvalidArgs {
                tool: self.id().to_string(),
                detail: "message must be non-empty".into(),
            });
        }

        // Optional stage step. Each path is resolved against repo_root and
        // refused if it escapes — same boundary the fs tools enforce.
        if !args.add.is_empty() {
            for p in &args.add {
                if p != "." && p != "-A" && !is_within_repo(&ctx.repo_root, p) {
                    return Err(ToolError::PathEscape { path: p.clone() });
                }
            }
            let mut add_args = vec!["add", "--"];
            add_args.extend(args.add.iter().map(|s| s.as_str()));
            let out = run_git(self.id(), &ctx.repo_root, &add_args, DEFAULT_TIMEOUT_S).await?;
            if let Some(e) = exit_to_err("git.add (inline)", &out) {
                return Err(e);
            }
        }

        // Build commit invocation. `-m <msg>` uses argv (no shell).
        let mut commit_args: Vec<String> = vec!["commit".into(), "-m".into(), args.message.clone()];
        if args.allow_empty {
            commit_args.push("--allow-empty".into());
        }
        if let Some(a) = &args.author {
            commit_args.push(format!("--author={a}"));
        }
        let commit_args_ref: Vec<&str> = commit_args.iter().map(|s| s.as_str()).collect();
        let out = run_git(
            self.id(),
            &ctx.repo_root,
            &commit_args_ref,
            DEFAULT_TIMEOUT_S,
        )
        .await?;
        if let Some(e) = exit_to_err(self.id(), &out) {
            return Err(e);
        }

        // Capture the new HEAD SHA + subject + numstat.
        let head = run_git(
            self.id(),
            &ctx.repo_root,
            &["rev-parse", "HEAD"],
            DEFAULT_TIMEOUT_S,
        )
        .await?;
        let sha = String::from_utf8_lossy(&head.stdout).trim().to_string();

        let subject = run_git(
            self.id(),
            &ctx.repo_root,
            &["log", "-1", "--pretty=%s"],
            DEFAULT_TIMEOUT_S,
        )
        .await?;
        let summary = String::from_utf8_lossy(&subject.stdout).trim().to_string();

        let stat = run_git(
            self.id(),
            &ctx.repo_root,
            &["show", "--stat", "--format=", "HEAD"],
            DEFAULT_TIMEOUT_S,
        )
        .await?;
        let (stat_out, _) = truncate_utf8(&stat.stdout, 8 * 1024);

        Ok(json!({
            "sha": sha,
            "summary": summary,
            "stat": stat_out.trim(),
        }))
    }
}

/// Cheap, conservative "this path stays inside the repo" check used
/// before handing user-supplied paths to `git add`. We refuse any
/// absolute path and any path with a `..` segment outright — git would
/// canonicalize them and might still operate inside the repo, but
/// allowing them obscures intent and gives the agent a knob to walk
/// outside its sandbox. Callers that genuinely want absolute paths can
/// resolve them first.
fn is_within_repo(_root: &Path, rel: &str) -> bool {
    if Path::new(rel).is_absolute() {
        return false;
    }
    !Path::new(rel)
        .components()
        .any(|c| matches!(c, std::path::Component::ParentDir))
}

// ============================================================
// git.add — write
// ============================================================

#[derive(Debug, Deserialize, JsonSchema)]
struct AddArgs {
    /// Paths to stage. `["."]` stages everything.
    paths: Vec<String>,
}

pub struct GitAdd;

#[async_trait]
impl Tool for GitAdd {
    fn id(&self) -> &str {
        "git.add"
    }
    fn description(&self) -> &str {
        "Stage paths for the next commit. Equivalent to `git add -- <paths>`."
    }
    fn schema(&self) -> Value {
        schema_for::<AddArgs>()
    }
    fn permissions(&self) -> Permissions {
        Permissions::git_write()
    }
    async fn invoke(&self, args: Value, ctx: &Ctx) -> ToolResult {
        let args: AddArgs = serde_json::from_value(args).map_err(|e| ToolError::InvalidArgs {
            tool: self.id().to_string(),
            detail: e.to_string(),
        })?;
        if args.paths.is_empty() {
            return Err(ToolError::InvalidArgs {
                tool: self.id().to_string(),
                detail: "paths must contain at least one entry".into(),
            });
        }
        for p in &args.paths {
            if p != "." && !is_within_repo(&ctx.repo_root, p) {
                return Err(ToolError::PathEscape { path: p.clone() });
            }
        }
        let mut argv: Vec<&str> = vec!["add", "--"];
        argv.extend(args.paths.iter().map(|s| s.as_str()));
        let out = run_git(self.id(), &ctx.repo_root, &argv, DEFAULT_TIMEOUT_S).await?;
        if let Some(e) = exit_to_err(self.id(), &out) {
            return Err(e);
        }
        Ok(json!({ "added": args.paths }))
    }
}

// ============================================================
// git.checkout — write
// ============================================================

#[derive(Debug, Deserialize, JsonSchema)]
struct CheckoutArgs {
    /// Branch, commit, or path to check out.
    #[serde(rename = "ref")]
    reference: String,
    /// Create a new branch with this name pointing at the current HEAD,
    /// then switch to it. Mutually exclusive with checking out a path.
    #[serde(default)]
    create: bool,
}

pub struct GitCheckout;

#[async_trait]
impl Tool for GitCheckout {
    fn id(&self) -> &str {
        "git.checkout"
    }
    fn description(&self) -> &str {
        "Switch the working tree to a branch or commit. Pass create=true to make a new branch off HEAD."
    }
    fn schema(&self) -> Value {
        schema_for::<CheckoutArgs>()
    }
    fn permissions(&self) -> Permissions {
        Permissions::git_write()
    }
    async fn invoke(&self, args: Value, ctx: &Ctx) -> ToolResult {
        let args: CheckoutArgs =
            serde_json::from_value(args).map_err(|e| ToolError::InvalidArgs {
                tool: self.id().to_string(),
                detail: e.to_string(),
            })?;
        if args.reference.trim().is_empty() {
            return Err(ToolError::InvalidArgs {
                tool: self.id().to_string(),
                detail: "ref must be non-empty".into(),
            });
        }
        let mut argv: Vec<&str> = vec!["checkout"];
        if args.create {
            argv.push("-b");
        }
        argv.push(&args.reference);
        let out = run_git(self.id(), &ctx.repo_root, &argv, DEFAULT_TIMEOUT_S).await?;
        if let Some(e) = exit_to_err(self.id(), &out) {
            return Err(e);
        }
        // Resolve current branch after the switch.
        let head = run_git(
            self.id(),
            &ctx.repo_root,
            &["symbolic-ref", "--short", "-q", "HEAD"],
            DEFAULT_TIMEOUT_S,
        )
        .await?;
        let current = if head.status.success() {
            String::from_utf8_lossy(&head.stdout).trim().to_string()
        } else {
            // Detached HEAD — return the sha instead.
            let sha = run_git(
                self.id(),
                &ctx.repo_root,
                &["rev-parse", "HEAD"],
                DEFAULT_TIMEOUT_S,
            )
            .await?;
            String::from_utf8_lossy(&sha.stdout).trim().to_string()
        };
        Ok(json!({ "current": current, "created": args.create }))
    }
}

// ============================================================
// git.stash — write
// ============================================================

#[derive(Debug, Deserialize, JsonSchema)]
#[serde(rename_all = "lowercase", tag = "action")]
enum StashAction {
    Push {
        #[serde(default)]
        message: Option<String>,
    },
    Pop,
    List,
    Drop {
        /// Stash ref to drop (e.g. `stash@{0}`).
        #[serde(rename = "ref")]
        reference: String,
    },
}

#[derive(Debug, Deserialize, JsonSchema)]
struct StashArgs {
    #[serde(flatten)]
    action: StashAction,
}

pub struct GitStash;

#[async_trait]
impl Tool for GitStash {
    fn id(&self) -> &str {
        "git.stash"
    }
    fn description(&self) -> &str {
        "Push, pop, list, or drop a stash entry."
    }
    fn schema(&self) -> Value {
        schema_for::<StashArgs>()
    }
    fn permissions(&self) -> Permissions {
        Permissions::git_write()
    }
    async fn invoke(&self, args: Value, ctx: &Ctx) -> ToolResult {
        let args: StashArgs = serde_json::from_value(args).map_err(|e| ToolError::InvalidArgs {
            tool: self.id().to_string(),
            detail: e.to_string(),
        })?;
        match args.action {
            StashAction::Push { message } => {
                let mut argv: Vec<String> = vec!["stash".into(), "push".into()];
                if let Some(m) = &message {
                    argv.push("-m".into());
                    argv.push(m.clone());
                }
                let argv_ref: Vec<&str> = argv.iter().map(|s| s.as_str()).collect();
                let out = run_git(self.id(), &ctx.repo_root, &argv_ref, DEFAULT_TIMEOUT_S).await?;
                if let Some(e) = exit_to_err(self.id(), &out) {
                    return Err(e);
                }
                let (stdout, _) = truncate_utf8(&out.stdout, 4 * 1024);
                Ok(json!({ "action": "push", "stdout": stdout.trim() }))
            }
            StashAction::Pop => {
                let out = run_git(
                    self.id(),
                    &ctx.repo_root,
                    &["stash", "pop"],
                    DEFAULT_TIMEOUT_S,
                )
                .await?;
                if let Some(e) = exit_to_err(self.id(), &out) {
                    return Err(e);
                }
                let (stdout, _) = truncate_utf8(&out.stdout, 4 * 1024);
                Ok(json!({ "action": "pop", "stdout": stdout.trim() }))
            }
            StashAction::List => {
                let out = run_git(
                    self.id(),
                    &ctx.repo_root,
                    &["stash", "list"],
                    DEFAULT_TIMEOUT_S,
                )
                .await?;
                if let Some(e) = exit_to_err(self.id(), &out) {
                    return Err(e);
                }
                let stdout = String::from_utf8_lossy(&out.stdout);
                let entries: Vec<Value> = stdout
                    .lines()
                    .map(|line| {
                        let mut it = line.splitn(2, ": ");
                        let r = it.next().unwrap_or("").to_string();
                        let summary = it.next().unwrap_or("").to_string();
                        json!({ "ref": r, "summary": summary })
                    })
                    .collect();
                Ok(json!({ "action": "list", "entries": entries }))
            }
            StashAction::Drop { reference } => {
                if reference.trim().is_empty() {
                    return Err(ToolError::InvalidArgs {
                        tool: self.id().to_string(),
                        detail: "ref must be non-empty".into(),
                    });
                }
                let out = run_git(
                    self.id(),
                    &ctx.repo_root,
                    &["stash", "drop", &reference],
                    DEFAULT_TIMEOUT_S,
                )
                .await?;
                if let Some(e) = exit_to_err(self.id(), &out) {
                    return Err(e);
                }
                Ok(json!({ "action": "drop", "ref": reference }))
            }
        }
    }
}

// ============================================================
// git.fetch — network
// ============================================================

#[derive(Debug, Deserialize, JsonSchema)]
struct FetchArgs {
    /// Remote to fetch from. Defaults to `origin`.
    #[serde(default)]
    remote: Option<String>,
    /// Fetch from all configured remotes.
    #[serde(default)]
    all: bool,
    /// Prune deleted upstream refs.
    #[serde(default)]
    prune: bool,
}

pub struct GitFetch;

#[async_trait]
impl Tool for GitFetch {
    fn id(&self) -> &str {
        "git.fetch"
    }
    fn description(&self) -> &str {
        "Fetch refs from a remote. Optionally prune deleted upstream branches."
    }
    fn schema(&self) -> Value {
        schema_for::<FetchArgs>()
    }
    fn permissions(&self) -> Permissions {
        Permissions::git_network()
    }
    async fn invoke(&self, args: Value, ctx: &Ctx) -> ToolResult {
        let args: FetchArgs = serde_json::from_value(args).map_err(|e| ToolError::InvalidArgs {
            tool: self.id().to_string(),
            detail: e.to_string(),
        })?;
        let mut argv: Vec<String> = vec!["fetch".into()];
        if args.all {
            argv.push("--all".into());
        }
        if args.prune {
            argv.push("--prune".into());
        }
        let remote_used = if !args.all {
            let r = args.remote.unwrap_or_else(|| "origin".to_string());
            argv.push(r.clone());
            Some(r)
        } else {
            None
        };
        let argv_ref: Vec<&str> = argv.iter().map(|s| s.as_str()).collect();
        let out = run_git(self.id(), &ctx.repo_root, &argv_ref, NETWORK_TIMEOUT_S).await?;
        let (stdout, _) = truncate_utf8(&out.stdout, OUTPUT_LIMIT_BYTES);
        let (stderr, _) = truncate_utf8(&out.stderr, OUTPUT_LIMIT_BYTES);
        if !out.status.success() {
            return Err(ToolError::Other(format!(
                "git.fetch: exit {:?}: {}",
                out.status.code(),
                stderr.trim()
            )));
        }
        Ok(json!({
            "remote": remote_used,
            "all": args.all,
            "prune": args.prune,
            "stdout": stdout.trim(),
            "stderr": stderr.trim(),
        }))
    }
}

// ============================================================
// git.pull — network
// ============================================================

#[derive(Debug, Deserialize, JsonSchema)]
struct PullArgs {
    /// Remote name. Defaults to `origin`.
    #[serde(default)]
    remote: Option<String>,
    /// Branch to pull. Defaults to upstream of current branch.
    #[serde(default)]
    branch: Option<String>,
    /// Use rebase instead of merge.
    #[serde(default)]
    rebase: bool,
    /// Refuse to create a merge commit (`--ff-only`).
    #[serde(default)]
    ff_only: bool,
}

pub struct GitPull;

#[async_trait]
impl Tool for GitPull {
    fn id(&self) -> &str {
        "git.pull"
    }
    fn description(&self) -> &str {
        "Fetch and integrate with the current branch's upstream. Supports rebase and --ff-only modes."
    }
    fn schema(&self) -> Value {
        schema_for::<PullArgs>()
    }
    fn permissions(&self) -> Permissions {
        Permissions::git_network()
    }
    async fn invoke(&self, args: Value, ctx: &Ctx) -> ToolResult {
        let args: PullArgs = serde_json::from_value(args).map_err(|e| ToolError::InvalidArgs {
            tool: self.id().to_string(),
            detail: e.to_string(),
        })?;
        let mut argv: Vec<String> = vec!["pull".into()];
        if args.rebase {
            argv.push("--rebase".into());
        }
        if args.ff_only {
            argv.push("--ff-only".into());
        }
        if let Some(r) = &args.remote {
            argv.push(r.clone());
        }
        if let Some(b) = &args.branch {
            argv.push(b.clone());
        }
        let argv_ref: Vec<&str> = argv.iter().map(|s| s.as_str()).collect();
        let out = run_git(self.id(), &ctx.repo_root, &argv_ref, NETWORK_TIMEOUT_S).await?;
        let (stdout, _) = truncate_utf8(&out.stdout, OUTPUT_LIMIT_BYTES);
        let (stderr, _) = truncate_utf8(&out.stderr, OUTPUT_LIMIT_BYTES);
        if !out.status.success() {
            return Err(ToolError::Other(format!(
                "git.pull: exit {:?}: {}",
                out.status.code(),
                stderr.trim()
            )));
        }
        Ok(json!({
            "stdout": stdout.trim(),
            "stderr": stderr.trim(),
        }))
    }
}

// ============================================================
// git.push — network
// ============================================================

#[derive(Debug, Deserialize, JsonSchema)]
struct PushArgs {
    /// Remote to push to. Defaults to `origin`.
    #[serde(default)]
    remote: Option<String>,
    /// Branch / refspec to push. Defaults to the current branch.
    #[serde(default)]
    branch: Option<String>,
    /// Set upstream tracking on the pushed branch.
    #[serde(default)]
    set_upstream: bool,
}

/// `git.push` — push the current (or named) branch to a remote. Network
/// tool; gated by PE4 (`--allow-network`). Force-pushing is intentionally
/// a separate tool id (`git.push.force`) so it goes through PE6 as well.
pub struct GitPush;

#[async_trait]
impl Tool for GitPush {
    fn id(&self) -> &str {
        "git.push"
    }
    fn description(&self) -> &str {
        "Push a branch to a remote. Refuses force-push (use git.push.force, which requires --allow-dangerous-git)."
    }
    fn schema(&self) -> Value {
        schema_for::<PushArgs>()
    }
    fn permissions(&self) -> Permissions {
        Permissions::git_network()
    }
    async fn invoke(&self, args: Value, ctx: &Ctx) -> ToolResult {
        let args: PushArgs = serde_json::from_value(args).map_err(|e| ToolError::InvalidArgs {
            tool: self.id().to_string(),
            detail: e.to_string(),
        })?;
        let remote = args.remote.unwrap_or_else(|| "origin".to_string());
        let mut argv: Vec<String> = vec!["push".into()];
        if args.set_upstream {
            argv.push("--set-upstream".into());
        }
        argv.push(remote.clone());
        if let Some(b) = &args.branch {
            // Refuse refspecs that contain `+` (force-update syntax).
            // Force pushes go through git.push.force, which carries
            // dangerous_git and is gated by PE6.
            if b.starts_with('+') {
                return Err(ToolError::InvalidArgs {
                    tool: self.id().to_string(),
                    detail: "force refspecs (leading `+`) are not allowed in git.push; use git.push.force".into(),
                });
            }
            argv.push(b.clone());
        }
        let argv_ref: Vec<&str> = argv.iter().map(|s| s.as_str()).collect();
        let out = run_git(self.id(), &ctx.repo_root, &argv_ref, NETWORK_TIMEOUT_S).await?;
        let (stdout, _) = truncate_utf8(&out.stdout, OUTPUT_LIMIT_BYTES);
        let (stderr, _) = truncate_utf8(&out.stderr, OUTPUT_LIMIT_BYTES);
        if !out.status.success() {
            return Err(ToolError::Other(format!(
                "git.push: exit {:?}: {}",
                out.status.code(),
                stderr.trim()
            )));
        }
        Ok(json!({
            "remote": remote,
            "branch": args.branch,
            "stdout": stdout.trim(),
            "stderr": stderr.trim(),
        }))
    }
}

// ============================================================
// git.reset — destructive (dangerous_git)
// ============================================================

#[derive(Debug, Deserialize, JsonSchema)]
struct ResetArgs {
    /// Revision to reset to (e.g. `HEAD~1`, sha). Required.
    #[serde(rename = "ref")]
    reference: String,
    /// Reset mode. Default `mixed`.
    #[serde(default = "default_reset_mode")]
    mode: ResetMode,
}

#[derive(Debug, Deserialize, JsonSchema)]
#[serde(rename_all = "lowercase")]
enum ResetMode {
    Soft,
    Mixed,
    Hard,
    Keep,
}

fn default_reset_mode() -> ResetMode {
    ResetMode::Mixed
}

pub struct GitReset;

#[async_trait]
impl Tool for GitReset {
    fn id(&self) -> &str {
        "git.reset"
    }
    fn description(&self) -> &str {
        "Move HEAD to a revision. Modes: soft (keep index+worktree), mixed (default, keep worktree), hard (DISCARD worktree), keep. Destructive — gated by --allow-dangerous-git."
    }
    fn schema(&self) -> Value {
        schema_for::<ResetArgs>()
    }
    fn permissions(&self) -> Permissions {
        Permissions::dangerous_git()
    }
    async fn invoke(&self, args: Value, ctx: &Ctx) -> ToolResult {
        let args: ResetArgs = serde_json::from_value(args).map_err(|e| ToolError::InvalidArgs {
            tool: self.id().to_string(),
            detail: e.to_string(),
        })?;
        if args.reference.trim().is_empty() {
            return Err(ToolError::InvalidArgs {
                tool: self.id().to_string(),
                detail: "ref must be non-empty".into(),
            });
        }
        let mode_flag = match args.mode {
            ResetMode::Soft => "--soft",
            ResetMode::Mixed => "--mixed",
            ResetMode::Hard => "--hard",
            ResetMode::Keep => "--keep",
        };
        let out = run_git(
            self.id(),
            &ctx.repo_root,
            &["reset", mode_flag, &args.reference],
            DEFAULT_TIMEOUT_S,
        )
        .await?;
        if let Some(e) = exit_to_err(self.id(), &out) {
            return Err(e);
        }
        Ok(json!({
            "ref": args.reference,
            "mode": mode_flag.trim_start_matches("--"),
        }))
    }
}

// ============================================================
// git.push.force — network + destructive (dangerous_git)
// ============================================================

#[derive(Debug, Deserialize, JsonSchema)]
struct PushForceArgs {
    /// Remote to push to. Defaults to `origin`.
    #[serde(default)]
    remote: Option<String>,
    /// Branch / refspec to push. Defaults to current branch.
    #[serde(default)]
    branch: Option<String>,
    /// Use `--force-with-lease` (safer) instead of plain `--force`.
    /// Default true.
    #[serde(default = "default_true_pf")]
    with_lease: bool,
}

fn default_true_pf() -> bool {
    true
}

pub struct GitPushForce;

#[async_trait]
impl Tool for GitPushForce {
    fn id(&self) -> &str {
        "git.push.force"
    }
    fn description(&self) -> &str {
        "Force-push a branch. Uses --force-with-lease by default. Network + destructive — needs both --allow-network and --allow-dangerous-git."
    }
    fn schema(&self) -> Value {
        schema_for::<PushForceArgs>()
    }
    fn permissions(&self) -> Permissions {
        Permissions::dangerous_git()
    }
    async fn invoke(&self, args: Value, ctx: &Ctx) -> ToolResult {
        let args: PushForceArgs =
            serde_json::from_value(args).map_err(|e| ToolError::InvalidArgs {
                tool: self.id().to_string(),
                detail: e.to_string(),
            })?;
        let remote = args.remote.unwrap_or_else(|| "origin".to_string());
        let mut argv: Vec<String> = vec!["push".into()];
        if args.with_lease {
            argv.push("--force-with-lease".into());
        } else {
            argv.push("--force".into());
        }
        argv.push(remote.clone());
        if let Some(b) = &args.branch {
            argv.push(b.clone());
        }
        let argv_ref: Vec<&str> = argv.iter().map(|s| s.as_str()).collect();
        let out = run_git(self.id(), &ctx.repo_root, &argv_ref, NETWORK_TIMEOUT_S).await?;
        let (stdout, _) = truncate_utf8(&out.stdout, OUTPUT_LIMIT_BYTES);
        let (stderr, _) = truncate_utf8(&out.stderr, OUTPUT_LIMIT_BYTES);
        if !out.status.success() {
            return Err(ToolError::Other(format!(
                "git.push.force: exit {:?}: {}",
                out.status.code(),
                stderr.trim()
            )));
        }
        Ok(json!({
            "remote": remote,
            "branch": args.branch,
            "with_lease": args.with_lease,
            "stdout": stdout.trim(),
            "stderr": stderr.trim(),
        }))
    }
}

// ============================================================
// git.branch.delete — destructive (dangerous_git)
// ============================================================

#[derive(Debug, Deserialize, JsonSchema)]
struct BranchDeleteArgs {
    /// Branch name to delete.
    name: String,
    /// Force-delete even if not fully merged.
    #[serde(default)]
    force: bool,
}

pub struct GitBranchDelete;

#[async_trait]
impl Tool for GitBranchDelete {
    fn id(&self) -> &str {
        "git.branch.delete"
    }
    fn description(&self) -> &str {
        "Delete a local branch. Pass force=true to delete an unmerged branch (git branch -D). Destructive — gated by --allow-dangerous-git."
    }
    fn schema(&self) -> Value {
        schema_for::<BranchDeleteArgs>()
    }
    fn permissions(&self) -> Permissions {
        Permissions::dangerous_git()
    }
    async fn invoke(&self, args: Value, ctx: &Ctx) -> ToolResult {
        let args: BranchDeleteArgs =
            serde_json::from_value(args).map_err(|e| ToolError::InvalidArgs {
                tool: self.id().to_string(),
                detail: e.to_string(),
            })?;
        if args.name.trim().is_empty() {
            return Err(ToolError::InvalidArgs {
                tool: self.id().to_string(),
                detail: "name must be non-empty".into(),
            });
        }
        let flag = if args.force { "-D" } else { "-d" };
        let out = run_git(
            self.id(),
            &ctx.repo_root,
            &["branch", flag, &args.name],
            DEFAULT_TIMEOUT_S,
        )
        .await?;
        if let Some(e) = exit_to_err(self.id(), &out) {
            return Err(e);
        }
        Ok(json!({ "name": args.name, "force": args.force }))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn init_repo() -> (tempfile::TempDir, Ctx) {
        let dir = tempfile::tempdir().unwrap();
        let repo = dir.path().to_path_buf();
        // Init + identity so commits succeed in CI environments.
        std::process::Command::new("git")
            .args(["init", "-q", "-b", "main"])
            .current_dir(&repo)
            .output()
            .unwrap();
        std::process::Command::new("git")
            .args(["config", "user.email", "test@forge.local"])
            .current_dir(&repo)
            .output()
            .unwrap();
        std::process::Command::new("git")
            .args(["config", "user.name", "Forge Test"])
            .current_dir(&repo)
            .output()
            .unwrap();
        let ctx = Ctx::new(repo);
        (dir, ctx)
    }

    fn write_file(ctx: &Ctx, rel: &str, content: &str) {
        let p = ctx.repo_root.join(rel);
        if let Some(parent) = p.parent() {
            std::fs::create_dir_all(parent).unwrap();
        }
        std::fs::write(p, content).unwrap();
    }

    // ---- porcelain parser ----

    #[test]
    fn parse_porcelain_v2_extracts_branch_and_ab() {
        let s = "# branch.head main\n# branch.upstream origin/main\n# branch.ab +2 -1\n";
        let v = parse_porcelain_v2(s);
        assert_eq!(v["branch"], "main");
        assert_eq!(v["upstream"], "origin/main");
        assert_eq!(v["ahead"], 2);
        assert_eq!(v["behind"], 1);
        assert_eq!(v["clean"], true);
    }

    #[test]
    fn parse_porcelain_v2_classifies_file_kinds() {
        let s = "\
# branch.head main
1 M. N... 100644 100644 100644 abc def src/lib.rs
? new.txt
! .DS_Store
";
        let v = parse_porcelain_v2(s);
        let files = v["files"].as_array().unwrap();
        assert_eq!(files.len(), 3);
        assert_eq!(files[0]["kind"], "changed");
        assert_eq!(files[0]["path"], "src/lib.rs");
        assert_eq!(files[0]["index"], "M");
        assert_eq!(files[0]["worktree"], ".");
        assert_eq!(files[1]["kind"], "untracked");
        assert_eq!(files[1]["path"], "new.txt");
        assert_eq!(files[2]["kind"], "ignored");
        assert_eq!(v["clean"], false);
    }

    #[test]
    fn parse_porcelain_v2_handles_renames() {
        let s = "\
# branch.head main
2 R. N... 100644 100644 100644 abc def R100 new.rs\told.rs
";
        let v = parse_porcelain_v2(s);
        let files = v["files"].as_array().unwrap();
        assert_eq!(files[0]["kind"], "renamed");
        assert_eq!(files[0]["path"], "new.rs");
        assert_eq!(files[0]["orig_path"], "old.rs");
    }

    // ---- permission flags ----

    #[test]
    fn git_status_is_readonly() {
        let p = GitStatus.permissions();
        assert!(p.fs_read);
        assert!(p.shell);
        assert!(!p.fs_write);
        assert!(!p.network);
        assert!(!p.pr_write);
        assert!(!p.dangerous_git);
    }

    #[test]
    fn git_commit_requires_fs_write_and_shell() {
        let p = GitCommit.permissions();
        assert!(p.fs_write);
        assert!(p.shell);
        assert!(!p.network);
        assert!(!p.pr_write);
        assert!(!p.dangerous_git);
    }

    #[test]
    fn git_push_requires_network_not_pr_write() {
        let p = GitPush.permissions();
        assert!(p.network);
        assert!(p.shell);
        assert!(!p.pr_write);
        assert!(!p.dangerous_git);
    }

    // ---- live status / commit (requires git on PATH) ----

    #[tokio::test]
    async fn status_reports_clean_then_dirty() {
        let (_dir, ctx) = init_repo();
        // Empty repo: clean (porcelain emits no `?` lines, no `1` lines).
        let v = GitStatus.invoke(json!({}), &ctx).await.unwrap();
        assert_eq!(v["clean"], true);

        write_file(&ctx, "a.txt", "hi");
        let v = GitStatus.invoke(json!({}), &ctx).await.unwrap();
        assert_eq!(v["clean"], false);
        let files = v["files"].as_array().unwrap();
        assert!(files
            .iter()
            .any(|f| f["path"] == "a.txt" && f["kind"] == "untracked"));
    }

    #[tokio::test]
    async fn commit_records_a_new_sha_and_summary() {
        let (_dir, ctx) = init_repo();
        write_file(&ctx, "a.txt", "hi");
        let v = GitCommit
            .invoke(json!({"message": "add a.txt", "add": ["a.txt"]}), &ctx)
            .await
            .unwrap();
        let sha = v["sha"].as_str().unwrap();
        assert_eq!(sha.len(), 40, "expected 40-char sha, got {sha:?}");
        assert_eq!(v["summary"], "add a.txt");

        // Status should now be clean.
        let s = GitStatus.invoke(json!({}), &ctx).await.unwrap();
        assert_eq!(s["clean"], true);
    }

    #[tokio::test]
    async fn commit_rejects_empty_message() {
        let (_dir, ctx) = init_repo();
        let err = GitCommit
            .invoke(json!({"message": "   "}), &ctx)
            .await
            .unwrap_err();
        assert!(matches!(err, ToolError::InvalidArgs { .. }));
    }

    #[tokio::test]
    async fn commit_refuses_path_escape() {
        let (_dir, ctx) = init_repo();
        let err = GitCommit
            .invoke(json!({"message": "x", "add": ["../../etc/passwd"]}), &ctx)
            .await
            .unwrap_err();
        assert!(matches!(err, ToolError::PathEscape { .. }));
    }

    #[tokio::test]
    async fn push_rejects_force_refspec() {
        let (_dir, ctx) = init_repo();
        let err = GitPush
            .invoke(json!({"branch": "+main"}), &ctx)
            .await
            .unwrap_err();
        assert!(matches!(err, ToolError::InvalidArgs { .. }));
    }

    // ---- permissions: rest of the surface ----

    #[test]
    fn read_tools_only_have_fs_read() {
        for p in [
            GitDiff.permissions(),
            GitLog.permissions(),
            GitShow.permissions(),
            GitBlame.permissions(),
        ] {
            assert!(p.fs_read);
            assert!(p.shell);
            assert!(!p.fs_write);
            assert!(!p.network);
            assert!(!p.pr_write);
            assert!(!p.dangerous_git);
        }
    }

    #[test]
    fn local_write_tools_have_fs_write_no_network() {
        for p in [
            GitAdd.permissions(),
            GitCheckout.permissions(),
            GitStash.permissions(),
            GitBranch.permissions(),
        ] {
            assert!(p.fs_write);
            assert!(p.shell);
            assert!(!p.network);
            assert!(!p.dangerous_git);
        }
    }

    #[test]
    fn remote_tools_have_network_not_dangerous() {
        for p in [GitFetch.permissions(), GitPull.permissions()] {
            assert!(p.network);
            assert!(p.shell);
            assert!(!p.pr_write);
            assert!(!p.dangerous_git);
        }
    }

    #[test]
    fn destructive_tools_have_dangerous_git() {
        for p in [
            GitReset.permissions(),
            GitPushForce.permissions(),
            GitBranchDelete.permissions(),
        ] {
            assert!(p.dangerous_git);
        }
    }

    // ---- porcelain parsers ----

    #[test]
    fn parse_log_records_handles_multi_record_input() {
        let s = format!(
            "abc{f}Alice{f}a@x{f}2026-05-01{f}fix: bar{r}def{f}Bob{f}b@y{f}2026-05-02{f}feat: baz{r}",
            f = LOG_SEPARATOR,
            r = LOG_RECORD,
        );
        let v = parse_log_records(&s);
        assert_eq!(v.len(), 2);
        assert_eq!(v[0]["sha"], "abc");
        assert_eq!(v[0]["author_name"], "Alice");
        assert_eq!(v[0]["subject"], "fix: bar");
        assert_eq!(v[1]["author_email"], "b@y");
    }

    #[test]
    fn parse_log_records_drops_partial_record() {
        let s = format!("abc{f}Alice", f = LOG_SEPARATOR);
        let v = parse_log_records(&s);
        assert!(v.is_empty());
    }

    #[test]
    fn parse_blame_porcelain_extracts_line_attribution() {
        let s = "\
abc1234567890123456789012345678901234567890 1 1 1
author Alice
author-time 1700000000
\thello world
";
        let v = parse_blame_porcelain(s);
        assert_eq!(v.len(), 1);
        assert_eq!(v[0]["sha"], "abc1234567890123456789012345678901234567890");
        assert_eq!(v[0]["author"], "Alice");
        assert_eq!(v[0]["text"], "hello world");
        assert_eq!(v[0]["line"], 1);
    }

    // ---- diff / log / branch live tests ----

    #[tokio::test]
    async fn diff_shows_unstaged_change() {
        let (_dir, ctx) = init_repo();
        write_file(&ctx, "a.txt", "v1\n");
        GitCommit
            .invoke(json!({"message": "init", "add": ["a.txt"]}), &ctx)
            .await
            .unwrap();
        write_file(&ctx, "a.txt", "v1\nv2\n");
        let v = GitDiff.invoke(json!({}), &ctx).await.unwrap();
        let diff = v["diff"].as_str().unwrap();
        assert!(diff.contains("+v2"), "expected +v2 in diff:\n{diff}");
    }

    #[tokio::test]
    async fn diff_rejects_path_escape() {
        let (_dir, ctx) = init_repo();
        let err = GitDiff
            .invoke(json!({"paths": ["../etc/passwd"]}), &ctx)
            .await
            .unwrap_err();
        assert!(matches!(err, ToolError::PathEscape { .. }));
    }

    #[tokio::test]
    async fn log_returns_commits_in_order() {
        let (_dir, ctx) = init_repo();
        write_file(&ctx, "a.txt", "1");
        GitCommit
            .invoke(json!({"message": "c1", "add": ["a.txt"]}), &ctx)
            .await
            .unwrap();
        write_file(&ctx, "a.txt", "2");
        GitCommit
            .invoke(json!({"message": "c2", "add": ["a.txt"]}), &ctx)
            .await
            .unwrap();
        let v = GitLog.invoke(json!({}), &ctx).await.unwrap();
        let commits = v["commits"].as_array().unwrap();
        assert_eq!(commits.len(), 2);
        assert_eq!(commits[0]["subject"], "c2");
        assert_eq!(commits[1]["subject"], "c1");
    }

    #[tokio::test]
    async fn show_returns_subject_and_diff() {
        let (_dir, ctx) = init_repo();
        write_file(&ctx, "a.txt", "hi");
        GitCommit
            .invoke(json!({"message": "add hi", "add": ["a.txt"]}), &ctx)
            .await
            .unwrap();
        let v = GitShow.invoke(json!({"rev": "HEAD"}), &ctx).await.unwrap();
        assert_eq!(v["subject"], "add hi");
        let files = v["files"].as_array().unwrap();
        assert_eq!(files[0]["path"], "a.txt");
    }

    #[tokio::test]
    async fn show_rejects_empty_rev() {
        let (_dir, ctx) = init_repo();
        let err = GitShow.invoke(json!({"rev": ""}), &ctx).await.unwrap_err();
        assert!(matches!(err, ToolError::InvalidArgs { .. }));
    }

    #[tokio::test]
    async fn branch_list_includes_current() {
        let (_dir, ctx) = init_repo();
        // Need at least one commit before branch list shows anything.
        write_file(&ctx, "a.txt", "hi");
        GitCommit
            .invoke(json!({"message": "init", "add": ["a.txt"]}), &ctx)
            .await
            .unwrap();
        let v = GitBranch
            .invoke(json!({"action": "list"}), &ctx)
            .await
            .unwrap();
        assert_eq!(v["current"], "main");
        let branches = v["branches"].as_array().unwrap();
        assert!(branches
            .iter()
            .any(|b| b["name"] == "main" && b["current"] == true));
    }

    #[tokio::test]
    async fn branch_create_makes_new_branch() {
        let (_dir, ctx) = init_repo();
        write_file(&ctx, "a.txt", "hi");
        GitCommit
            .invoke(json!({"message": "init", "add": ["a.txt"]}), &ctx)
            .await
            .unwrap();
        let v = GitBranch
            .invoke(json!({"action": "create", "name": "feature"}), &ctx)
            .await
            .unwrap();
        assert_eq!(v["name"], "feature");

        // Confirm it shows up in list.
        let list = GitBranch
            .invoke(json!({"action": "list"}), &ctx)
            .await
            .unwrap();
        let branches = list["branches"].as_array().unwrap();
        assert!(branches.iter().any(|b| b["name"] == "feature"));
    }

    #[tokio::test]
    async fn branch_create_rejects_empty_name() {
        let (_dir, ctx) = init_repo();
        let err = GitBranch
            .invoke(json!({"action": "create", "name": ""}), &ctx)
            .await
            .unwrap_err();
        assert!(matches!(err, ToolError::InvalidArgs { .. }));
    }

    // ---- add / checkout / stash ----

    #[tokio::test]
    async fn add_stages_file() {
        let (_dir, ctx) = init_repo();
        write_file(&ctx, "a.txt", "hi");
        GitAdd
            .invoke(json!({"paths": ["a.txt"]}), &ctx)
            .await
            .unwrap();
        let s = GitStatus.invoke(json!({}), &ctx).await.unwrap();
        let files = s["files"].as_array().unwrap();
        // a.txt should now be staged (index = 'A').
        assert!(files
            .iter()
            .any(|f| f["path"] == "a.txt" && f["index"] == "A"));
    }

    #[tokio::test]
    async fn add_rejects_empty_paths() {
        let (_dir, ctx) = init_repo();
        let err = GitAdd.invoke(json!({"paths": []}), &ctx).await.unwrap_err();
        assert!(matches!(err, ToolError::InvalidArgs { .. }));
    }

    #[tokio::test]
    async fn add_rejects_path_escape() {
        let (_dir, ctx) = init_repo();
        let err = GitAdd
            .invoke(json!({"paths": ["../foo"]}), &ctx)
            .await
            .unwrap_err();
        assert!(matches!(err, ToolError::PathEscape { .. }));
    }

    #[tokio::test]
    async fn checkout_switches_to_new_branch() {
        let (_dir, ctx) = init_repo();
        write_file(&ctx, "a.txt", "hi");
        GitCommit
            .invoke(json!({"message": "init", "add": ["a.txt"]}), &ctx)
            .await
            .unwrap();
        let v = GitCheckout
            .invoke(json!({"ref": "feat-x", "create": true}), &ctx)
            .await
            .unwrap();
        assert_eq!(v["current"], "feat-x");
        assert_eq!(v["created"], true);
    }

    #[tokio::test]
    async fn checkout_rejects_empty_ref() {
        let (_dir, ctx) = init_repo();
        let err = GitCheckout
            .invoke(json!({"ref": ""}), &ctx)
            .await
            .unwrap_err();
        assert!(matches!(err, ToolError::InvalidArgs { .. }));
    }

    #[tokio::test]
    async fn stash_push_then_list_then_pop() {
        let (_dir, ctx) = init_repo();
        // Commit something so we have a HEAD to stash against.
        write_file(&ctx, "a.txt", "v1");
        GitCommit
            .invoke(json!({"message": "init", "add": ["a.txt"]}), &ctx)
            .await
            .unwrap();
        // Dirty the worktree.
        write_file(&ctx, "a.txt", "v2");
        GitStash
            .invoke(json!({"action": "push", "message": "test"}), &ctx)
            .await
            .unwrap();
        let v = GitStash
            .invoke(json!({"action": "list"}), &ctx)
            .await
            .unwrap();
        let entries = v["entries"].as_array().unwrap();
        assert!(!entries.is_empty());
        GitStash
            .invoke(json!({"action": "pop"}), &ctx)
            .await
            .unwrap();
    }

    // ---- destructive ----

    #[tokio::test]
    async fn reset_hard_discards_worktree() {
        let (_dir, ctx) = init_repo();
        write_file(&ctx, "a.txt", "v1");
        GitCommit
            .invoke(json!({"message": "init", "add": ["a.txt"]}), &ctx)
            .await
            .unwrap();
        write_file(&ctx, "a.txt", "v2");
        GitReset
            .invoke(json!({"ref": "HEAD", "mode": "hard"}), &ctx)
            .await
            .unwrap();
        let content = std::fs::read_to_string(ctx.repo_root.join("a.txt")).unwrap();
        assert_eq!(content, "v1");
    }

    #[tokio::test]
    async fn reset_rejects_empty_ref() {
        let (_dir, ctx) = init_repo();
        let err = GitReset.invoke(json!({"ref": ""}), &ctx).await.unwrap_err();
        assert!(matches!(err, ToolError::InvalidArgs { .. }));
    }

    #[tokio::test]
    async fn branch_delete_removes_branch() {
        let (_dir, ctx) = init_repo();
        write_file(&ctx, "a.txt", "hi");
        GitCommit
            .invoke(json!({"message": "init", "add": ["a.txt"]}), &ctx)
            .await
            .unwrap();
        GitBranch
            .invoke(json!({"action": "create", "name": "doomed"}), &ctx)
            .await
            .unwrap();
        GitBranchDelete
            .invoke(json!({"name": "doomed"}), &ctx)
            .await
            .unwrap();
        let list = GitBranch
            .invoke(json!({"action": "list"}), &ctx)
            .await
            .unwrap();
        let branches = list["branches"].as_array().unwrap();
        assert!(!branches.iter().any(|b| b["name"] == "doomed"));
    }

    #[tokio::test]
    async fn branch_delete_rejects_empty_name() {
        let (_dir, ctx) = init_repo();
        let err = GitBranchDelete
            .invoke(json!({"name": ""}), &ctx)
            .await
            .unwrap_err();
        assert!(matches!(err, ToolError::InvalidArgs { .. }));
    }
}

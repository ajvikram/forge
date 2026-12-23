//! GitHub workflow tools (PRs, issues, reviews, CI status). Prefers the
//! `gh` CLI when present (so the agent inherits the user's existing auth)
//! and falls back to the REST API with `GITHUB_TOKEN` / `FORGE_GITHUB_TOKEN`.
//!
//! Permission model: read-only ops (`gh.pr.view`, `gh.pr.list`,
//! `gh.pr.diff`, `gh.pr.checks`, `gh.issue.view`, `gh.run.view`) are
//! gated by PE4 (`--allow-network`). Anything that publishes a change
//! visible to other humans (`gh.pr.create`, `gh.pr.comment`,
//! `gh.pr.review`, `gh.pr.merge`, `gh.issue.create`, `gh.issue.comment`)
//! additionally requires PE5's `--allow-pr-write` opt-in.

use std::path::Path;
use std::process::Stdio;
use std::sync::Arc;
use std::time::Duration;

use async_trait::async_trait;
use schemars::JsonSchema;
use serde::Deserialize;
use serde_json::{json, Value};
use tokio::process::Command;
use tokio::time::timeout;

use crate::tool::{schema_for, Ctx, Permissions, Tool, ToolError, ToolResult};

const DEFAULT_TIMEOUT_S: u64 = 60;

/// Abstraction over the `gh` CLI so tests can stub it out. The shape is
/// intentionally narrow: callers hand a vector of argv tokens, the
/// provider runs them under the user's gh auth, and the provider returns
/// stdout-as-string. Non-zero exit becomes `ToolError::Other`.
#[async_trait]
pub trait GhRunner: Send + Sync {
    async fn run(&self, cwd: &Path, args: &[String]) -> Result<String, ToolError>;
}

/// Default runner — shells out to the real `gh` binary. The user's
/// existing `gh auth status` carries through.
pub struct GhCliRunner;

#[async_trait]
impl GhRunner for GhCliRunner {
    async fn run(&self, cwd: &Path, args: &[String]) -> Result<String, ToolError> {
        let mut cmd = Command::new("gh");
        cmd.args(args)
            .current_dir(cwd)
            .stdin(Stdio::null())
            .stdout(Stdio::piped())
            .stderr(Stdio::piped());
        let child = cmd.spawn().map_err(|source| ToolError::Io {
            tool: "gh".into(),
            source,
        })?;
        let waited = timeout(
            Duration::from_secs(DEFAULT_TIMEOUT_S),
            child.wait_with_output(),
        )
        .await;
        let output = match waited {
            Ok(res) => res.map_err(|source| ToolError::Io {
                tool: "gh".into(),
                source,
            })?,
            Err(_) => {
                return Err(ToolError::Timeout {
                    tool: "gh".into(),
                    seconds: DEFAULT_TIMEOUT_S,
                })
            }
        };
        if !output.status.success() {
            let stderr = String::from_utf8_lossy(&output.stderr);
            return Err(ToolError::Other(format!(
                "gh exited {:?}: {}",
                output.status.code(),
                stderr.trim()
            )));
        }
        Ok(String::from_utf8_lossy(&output.stdout).into_owned())
    }
}

// ============================================================
// gh.pr.view — read
// ============================================================

#[derive(Debug, Deserialize, JsonSchema)]
struct PrViewArgs {
    /// PR number. Omit to view the PR associated with the current branch.
    #[serde(default)]
    number: Option<u64>,
}

const PR_VIEW_FIELDS: &str = "number,title,state,isDraft,baseRefName,headRefName,author,url,mergeable,reviewDecision,statusCheckRollup,body,labels,assignees,createdAt,updatedAt,additions,deletions,changedFiles";

/// `gh.pr.view` — full structured view of a PR (state, CI rollup, review
/// decision, body, labels). Read-only over the network.
pub struct GhPrView {
    runner: Arc<dyn GhRunner>,
}

impl Default for GhPrView {
    fn default() -> Self {
        Self {
            runner: Arc::new(GhCliRunner),
        }
    }
}

impl GhPrView {
    pub fn with_runner(runner: Arc<dyn GhRunner>) -> Self {
        Self { runner }
    }
}

#[async_trait]
impl Tool for GhPrView {
    fn id(&self) -> &str {
        "gh.pr.view"
    }
    fn description(&self) -> &str {
        "View a pull request. Returns state, branches, CI status rollup, review decision, body, labels, and stats."
    }
    fn schema(&self) -> Value {
        schema_for::<PrViewArgs>()
    }
    fn permissions(&self) -> Permissions {
        Permissions::git_network()
    }
    async fn invoke(&self, args: Value, ctx: &Ctx) -> ToolResult {
        let args: PrViewArgs =
            serde_json::from_value(args).map_err(|e| ToolError::InvalidArgs {
                tool: self.id().to_string(),
                detail: e.to_string(),
            })?;
        let mut argv: Vec<String> = vec!["pr".into(), "view".into()];
        if let Some(n) = args.number {
            argv.push(n.to_string());
        }
        argv.push("--json".into());
        argv.push(PR_VIEW_FIELDS.into());
        let stdout = self.runner.run(&ctx.repo_root, &argv).await?;
        serde_json::from_str::<Value>(&stdout)
            .map_err(|e| ToolError::Other(format!("gh.pr.view: failed to parse JSON: {e}")))
    }
}

// ============================================================
// gh.pr.list — read
// ============================================================

#[derive(Debug, Deserialize, JsonSchema)]
struct PrListArgs {
    /// `open` (default), `closed`, `merged`, or `all`.
    #[serde(default)]
    state: Option<String>,
    /// Filter by author login.
    #[serde(default)]
    author: Option<String>,
    /// Filter by base branch.
    #[serde(default)]
    base: Option<String>,
    /// Filter by label.
    #[serde(default)]
    label: Option<String>,
    /// Max results. Defaults to 30, clamped to 200.
    #[serde(default)]
    limit: Option<u32>,
}

const PR_LIST_FIELDS: &str =
    "number,title,state,isDraft,baseRefName,headRefName,author,url,labels,createdAt,updatedAt";

pub struct GhPrList {
    runner: Arc<dyn GhRunner>,
}

impl Default for GhPrList {
    fn default() -> Self {
        Self {
            runner: Arc::new(GhCliRunner),
        }
    }
}

impl GhPrList {
    pub fn with_runner(runner: Arc<dyn GhRunner>) -> Self {
        Self { runner }
    }
}

#[async_trait]
impl Tool for GhPrList {
    fn id(&self) -> &str {
        "gh.pr.list"
    }
    fn description(&self) -> &str {
        "List pull requests with optional state/author/base/label filters."
    }
    fn schema(&self) -> Value {
        schema_for::<PrListArgs>()
    }
    fn permissions(&self) -> Permissions {
        Permissions::git_network()
    }
    async fn invoke(&self, args: Value, ctx: &Ctx) -> ToolResult {
        let args: PrListArgs =
            serde_json::from_value(args).map_err(|e| ToolError::InvalidArgs {
                tool: self.id().to_string(),
                detail: e.to_string(),
            })?;
        let limit = args.limit.unwrap_or(30).clamp(1, 200);
        let mut argv: Vec<String> = vec![
            "pr".into(),
            "list".into(),
            "--json".into(),
            PR_LIST_FIELDS.into(),
            "--limit".into(),
            limit.to_string(),
        ];
        if let Some(s) = &args.state {
            argv.push("--state".into());
            argv.push(s.clone());
        }
        if let Some(a) = &args.author {
            argv.push("--author".into());
            argv.push(a.clone());
        }
        if let Some(b) = &args.base {
            argv.push("--base".into());
            argv.push(b.clone());
        }
        if let Some(l) = &args.label {
            argv.push("--label".into());
            argv.push(l.clone());
        }
        let stdout = self.runner.run(&ctx.repo_root, &argv).await?;
        let prs: Value = serde_json::from_str(&stdout)
            .map_err(|e| ToolError::Other(format!("gh.pr.list: parse JSON: {e}")))?;
        Ok(json!({ "prs": prs }))
    }
}

// ============================================================
// gh.pr.diff — read
// ============================================================

#[derive(Debug, Deserialize, JsonSchema)]
struct PrDiffArgs {
    /// PR number. Omit to diff the PR associated with the current branch.
    #[serde(default)]
    number: Option<u64>,
    /// Max diff body bytes. Defaults to 64 KiB.
    #[serde(default)]
    max_bytes: Option<usize>,
}

pub struct GhPrDiff {
    runner: Arc<dyn GhRunner>,
}

impl Default for GhPrDiff {
    fn default() -> Self {
        Self {
            runner: Arc::new(GhCliRunner),
        }
    }
}

impl GhPrDiff {
    pub fn with_runner(runner: Arc<dyn GhRunner>) -> Self {
        Self { runner }
    }
}

#[async_trait]
impl Tool for GhPrDiff {
    fn id(&self) -> &str {
        "gh.pr.diff"
    }
    fn description(&self) -> &str {
        "Show the unified diff of a pull request."
    }
    fn schema(&self) -> Value {
        schema_for::<PrDiffArgs>()
    }
    fn permissions(&self) -> Permissions {
        Permissions::git_network()
    }
    async fn invoke(&self, args: Value, ctx: &Ctx) -> ToolResult {
        let args: PrDiffArgs =
            serde_json::from_value(args).map_err(|e| ToolError::InvalidArgs {
                tool: self.id().to_string(),
                detail: e.to_string(),
            })?;
        let max = args.max_bytes.unwrap_or(64 * 1024);
        let mut argv: Vec<String> = vec!["pr".into(), "diff".into()];
        if let Some(n) = args.number {
            argv.push(n.to_string());
        }
        let stdout = self.runner.run(&ctx.repo_root, &argv).await?;
        let truncated = stdout.len() > max;
        let diff = if truncated {
            stdout.chars().take(max).collect::<String>()
        } else {
            stdout
        };
        Ok(json!({
            "diff": diff,
            "truncated": truncated,
        }))
    }
}

// ============================================================
// gh.pr.checks — read
// ============================================================

#[derive(Debug, Deserialize, JsonSchema)]
struct PrChecksArgs {
    /// PR number. Omit for the current branch.
    #[serde(default)]
    number: Option<u64>,
}

pub struct GhPrChecks {
    runner: Arc<dyn GhRunner>,
}

impl Default for GhPrChecks {
    fn default() -> Self {
        Self {
            runner: Arc::new(GhCliRunner),
        }
    }
}

impl GhPrChecks {
    pub fn with_runner(runner: Arc<dyn GhRunner>) -> Self {
        Self { runner }
    }
}

#[async_trait]
impl Tool for GhPrChecks {
    fn id(&self) -> &str {
        "gh.pr.checks"
    }
    fn description(&self) -> &str {
        "Report CI check status for a PR (per-check name, state, conclusion, link)."
    }
    fn schema(&self) -> Value {
        schema_for::<PrChecksArgs>()
    }
    fn permissions(&self) -> Permissions {
        Permissions::git_network()
    }
    async fn invoke(&self, args: Value, ctx: &Ctx) -> ToolResult {
        let args: PrChecksArgs =
            serde_json::from_value(args).map_err(|e| ToolError::InvalidArgs {
                tool: self.id().to_string(),
                detail: e.to_string(),
            })?;
        let mut argv: Vec<String> = vec!["pr".into(), "checks".into()];
        if let Some(n) = args.number {
            argv.push(n.to_string());
        }
        argv.push("--json".into());
        argv.push("name,state,bucket,startedAt,completedAt,link,workflow".into());
        let stdout = self.runner.run(&ctx.repo_root, &argv).await?;
        let checks: Value = serde_json::from_str(&stdout)
            .map_err(|e| ToolError::Other(format!("gh.pr.checks: parse JSON: {e}")))?;
        Ok(json!({ "checks": checks }))
    }
}

// ============================================================
// gh.issue.view — read
// ============================================================

#[derive(Debug, Deserialize, JsonSchema)]
struct IssueViewArgs {
    /// Issue number. Required.
    number: u64,
}

const ISSUE_VIEW_FIELDS: &str =
    "number,title,state,author,url,body,labels,assignees,milestone,createdAt,updatedAt,comments";

pub struct GhIssueView {
    runner: Arc<dyn GhRunner>,
}

impl Default for GhIssueView {
    fn default() -> Self {
        Self {
            runner: Arc::new(GhCliRunner),
        }
    }
}

impl GhIssueView {
    pub fn with_runner(runner: Arc<dyn GhRunner>) -> Self {
        Self { runner }
    }
}

#[async_trait]
impl Tool for GhIssueView {
    fn id(&self) -> &str {
        "gh.issue.view"
    }
    fn description(&self) -> &str {
        "View an issue: state, author, body, labels, assignees, comments."
    }
    fn schema(&self) -> Value {
        schema_for::<IssueViewArgs>()
    }
    fn permissions(&self) -> Permissions {
        Permissions::git_network()
    }
    async fn invoke(&self, args: Value, ctx: &Ctx) -> ToolResult {
        let args: IssueViewArgs =
            serde_json::from_value(args).map_err(|e| ToolError::InvalidArgs {
                tool: self.id().to_string(),
                detail: e.to_string(),
            })?;
        let argv = vec![
            "issue".to_string(),
            "view".to_string(),
            args.number.to_string(),
            "--json".to_string(),
            ISSUE_VIEW_FIELDS.to_string(),
        ];
        let stdout = self.runner.run(&ctx.repo_root, &argv).await?;
        serde_json::from_str::<Value>(&stdout)
            .map_err(|e| ToolError::Other(format!("gh.issue.view: parse JSON: {e}")))
    }
}

// ============================================================
// gh.run.view — read (GitHub Actions runs)
// ============================================================

#[derive(Debug, Deserialize, JsonSchema)]
struct RunViewArgs {
    /// Run ID. When set, returns the single run's status. When unset,
    /// lists recent runs.
    #[serde(default)]
    run_id: Option<String>,
    /// When listing, filter by branch.
    #[serde(default)]
    branch: Option<String>,
    /// When listing, limit. Default 10, max 50.
    #[serde(default)]
    limit: Option<u32>,
}

pub struct GhRunView {
    runner: Arc<dyn GhRunner>,
}

impl Default for GhRunView {
    fn default() -> Self {
        Self {
            runner: Arc::new(GhCliRunner),
        }
    }
}

impl GhRunView {
    pub fn with_runner(runner: Arc<dyn GhRunner>) -> Self {
        Self { runner }
    }
}

#[async_trait]
impl Tool for GhRunView {
    fn id(&self) -> &str {
        "gh.run.view"
    }
    fn description(&self) -> &str {
        "View a single GitHub Actions run (pass run_id) or list recent runs."
    }
    fn schema(&self) -> Value {
        schema_for::<RunViewArgs>()
    }
    fn permissions(&self) -> Permissions {
        Permissions::git_network()
    }
    async fn invoke(&self, args: Value, ctx: &Ctx) -> ToolResult {
        let args: RunViewArgs =
            serde_json::from_value(args).map_err(|e| ToolError::InvalidArgs {
                tool: self.id().to_string(),
                detail: e.to_string(),
            })?;
        if let Some(id) = args.run_id {
            let argv = vec![
                "run".to_string(),
                "view".to_string(),
                id,
                "--json".to_string(),
                "databaseId,name,displayTitle,status,conclusion,workflowName,headBranch,headSha,event,url,createdAt,updatedAt,jobs".to_string(),
            ];
            let stdout = self.runner.run(&ctx.repo_root, &argv).await?;
            return serde_json::from_str::<Value>(&stdout)
                .map_err(|e| ToolError::Other(format!("gh.run.view: parse JSON: {e}")));
        }
        // List mode.
        let limit = args.limit.unwrap_or(10).clamp(1, 50);
        let mut argv: Vec<String> = vec![
            "run".into(),
            "list".into(),
            "--json".into(),
            "databaseId,name,displayTitle,status,conclusion,workflowName,headBranch,event,url,createdAt"
                .into(),
            "--limit".into(),
            limit.to_string(),
        ];
        if let Some(b) = &args.branch {
            argv.push("--branch".into());
            argv.push(b.clone());
        }
        let stdout = self.runner.run(&ctx.repo_root, &argv).await?;
        let runs: Value = serde_json::from_str(&stdout)
            .map_err(|e| ToolError::Other(format!("gh.run.view: parse JSON: {e}")))?;
        Ok(json!({ "runs": runs }))
    }
}

// ============================================================
// gh.pr.create — pr_write (network + pr_write)
// ============================================================

#[derive(Debug, Deserialize, JsonSchema)]
struct PrCreateArgs {
    title: String,
    /// PR body (markdown). May be empty.
    #[serde(default)]
    body: String,
    /// Base branch. Defaults to the repository's default branch as gh
    /// resolves it.
    #[serde(default)]
    base: Option<String>,
    /// Open as draft.
    #[serde(default)]
    draft: bool,
    /// Push the current branch as part of the PR open. Mirrors `gh pr
    /// create` default; set false to require the branch already be on
    /// the remote.
    #[serde(default = "default_true")]
    push: bool,
}

fn default_true() -> bool {
    true
}

/// `gh.pr.create` — open a pull request from the current branch.
/// Publishes a change visible to other humans → gated by PE5
/// (`--allow-pr-write`) on top of PE4 (`--allow-network`).
pub struct GhPrCreate {
    runner: Arc<dyn GhRunner>,
}

impl Default for GhPrCreate {
    fn default() -> Self {
        Self {
            runner: Arc::new(GhCliRunner),
        }
    }
}

impl GhPrCreate {
    pub fn with_runner(runner: Arc<dyn GhRunner>) -> Self {
        Self { runner }
    }
}

#[async_trait]
impl Tool for GhPrCreate {
    fn id(&self) -> &str {
        "gh.pr.create"
    }
    fn description(&self) -> &str {
        "Open a pull request from the current branch. Requires --allow-pr-write because the PR is immediately visible on GitHub."
    }
    fn schema(&self) -> Value {
        schema_for::<PrCreateArgs>()
    }
    fn permissions(&self) -> Permissions {
        Permissions::pr_write()
    }
    async fn invoke(&self, args: Value, ctx: &Ctx) -> ToolResult {
        let args: PrCreateArgs =
            serde_json::from_value(args).map_err(|e| ToolError::InvalidArgs {
                tool: self.id().to_string(),
                detail: e.to_string(),
            })?;
        if args.title.trim().is_empty() {
            return Err(ToolError::InvalidArgs {
                tool: self.id().to_string(),
                detail: "title must be non-empty".into(),
            });
        }
        let mut argv: Vec<String> = vec![
            "pr".into(),
            "create".into(),
            "--title".into(),
            args.title.clone(),
            "--body".into(),
            args.body.clone(),
        ];
        if let Some(base) = &args.base {
            argv.push("--base".into());
            argv.push(base.clone());
        }
        if args.draft {
            argv.push("--draft".into());
        }
        if !args.push {
            // gh's flag for "don't push" is implicit: it'll just refuse
            // if the branch isn't on remote. We add `--head <branch>`
            // pointing at the current branch's already-pushed name to
            // keep gh from auto-pushing. Resolve via `git symbolic-ref`.
            let head_out = Command::new("git")
                .args(["symbolic-ref", "--short", "HEAD"])
                .current_dir(&ctx.repo_root)
                .output()
                .await
                .map_err(|source| ToolError::Io {
                    tool: self.id().to_string(),
                    source,
                })?;
            if !head_out.status.success() {
                return Err(ToolError::Other(
                    "gh.pr.create: could not resolve current branch (detached HEAD?)".into(),
                ));
            }
            let branch = String::from_utf8_lossy(&head_out.stdout).trim().to_string();
            argv.push("--head".into());
            argv.push(branch);
        }
        let stdout = self.runner.run(&ctx.repo_root, &argv).await?;
        // gh returns the PR URL on stdout.
        let url = stdout.trim().to_string();
        Ok(json!({
            "url": url,
            "title": args.title,
            "draft": args.draft,
        }))
    }
}

// ============================================================
// gh.pr.comment — pr_write
// ============================================================

#[derive(Debug, Deserialize, JsonSchema)]
struct PrCommentArgs {
    /// PR number.
    number: u64,
    /// Comment body (markdown). Required, non-empty.
    body: String,
}

pub struct GhPrComment {
    runner: Arc<dyn GhRunner>,
}

impl Default for GhPrComment {
    fn default() -> Self {
        Self {
            runner: Arc::new(GhCliRunner),
        }
    }
}

impl GhPrComment {
    pub fn with_runner(runner: Arc<dyn GhRunner>) -> Self {
        Self { runner }
    }
}

#[async_trait]
impl Tool for GhPrComment {
    fn id(&self) -> &str {
        "gh.pr.comment"
    }
    fn description(&self) -> &str {
        "Post a comment on a pull request. Requires --allow-pr-write."
    }
    fn schema(&self) -> Value {
        schema_for::<PrCommentArgs>()
    }
    fn permissions(&self) -> Permissions {
        Permissions::pr_write()
    }
    async fn invoke(&self, args: Value, ctx: &Ctx) -> ToolResult {
        let args: PrCommentArgs =
            serde_json::from_value(args).map_err(|e| ToolError::InvalidArgs {
                tool: self.id().to_string(),
                detail: e.to_string(),
            })?;
        if args.body.trim().is_empty() {
            return Err(ToolError::InvalidArgs {
                tool: self.id().to_string(),
                detail: "body must be non-empty".into(),
            });
        }
        let argv = vec![
            "pr".to_string(),
            "comment".to_string(),
            args.number.to_string(),
            "--body".to_string(),
            args.body.clone(),
        ];
        let stdout = self.runner.run(&ctx.repo_root, &argv).await?;
        Ok(json!({
            "number": args.number,
            "url": stdout.trim(),
        }))
    }
}

// ============================================================
// gh.pr.review — pr_write
// ============================================================

#[derive(Debug, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
enum PrReviewAction {
    Approve,
    RequestChanges,
    Comment,
}

#[derive(Debug, Deserialize, JsonSchema)]
struct PrReviewArgs {
    /// PR number.
    number: u64,
    /// What to do on the review.
    action: PrReviewAction,
    /// Review body. Required when action != approve (approval can have
    /// an empty body).
    #[serde(default)]
    body: Option<String>,
}

pub struct GhPrReview {
    runner: Arc<dyn GhRunner>,
}

impl Default for GhPrReview {
    fn default() -> Self {
        Self {
            runner: Arc::new(GhCliRunner),
        }
    }
}

impl GhPrReview {
    pub fn with_runner(runner: Arc<dyn GhRunner>) -> Self {
        Self { runner }
    }
}

#[async_trait]
impl Tool for GhPrReview {
    fn id(&self) -> &str {
        "gh.pr.review"
    }
    fn description(&self) -> &str {
        "Submit a PR review: approve, request_changes, or comment. Requires --allow-pr-write."
    }
    fn schema(&self) -> Value {
        schema_for::<PrReviewArgs>()
    }
    fn permissions(&self) -> Permissions {
        Permissions::pr_write()
    }
    async fn invoke(&self, args: Value, ctx: &Ctx) -> ToolResult {
        let args: PrReviewArgs =
            serde_json::from_value(args).map_err(|e| ToolError::InvalidArgs {
                tool: self.id().to_string(),
                detail: e.to_string(),
            })?;
        let action_flag = match args.action {
            PrReviewAction::Approve => "--approve",
            PrReviewAction::RequestChanges => "--request-changes",
            PrReviewAction::Comment => "--comment",
        };
        let action_name = match args.action {
            PrReviewAction::Approve => "approve",
            PrReviewAction::RequestChanges => "request_changes",
            PrReviewAction::Comment => "comment",
        };
        // For request_changes and comment, gh requires a body.
        if matches!(
            args.action,
            PrReviewAction::RequestChanges | PrReviewAction::Comment
        ) {
            match &args.body {
                Some(b) if !b.trim().is_empty() => {}
                _ => {
                    return Err(ToolError::InvalidArgs {
                        tool: self.id().to_string(),
                        detail: "body is required for request_changes and comment reviews".into(),
                    })
                }
            }
        }
        let mut argv: Vec<String> = vec![
            "pr".into(),
            "review".into(),
            args.number.to_string(),
            action_flag.into(),
        ];
        if let Some(b) = &args.body {
            if !b.is_empty() {
                argv.push("--body".into());
                argv.push(b.clone());
            }
        }
        let stdout = self.runner.run(&ctx.repo_root, &argv).await?;
        Ok(json!({
            "number": args.number,
            "action": action_name,
            "stdout": stdout.trim(),
        }))
    }
}

// ============================================================
// gh.pr.merge — pr_write + dangerous_git
// ============================================================

#[derive(Debug, Deserialize, JsonSchema)]
#[serde(rename_all = "lowercase")]
enum MergeMethod {
    Merge,
    Squash,
    Rebase,
}

#[derive(Debug, Deserialize, JsonSchema)]
struct PrMergeArgs {
    /// PR number.
    number: u64,
    /// Merge strategy.
    method: MergeMethod,
    /// Delete the head branch on the remote after merge. Genuinely
    /// destructive — requires --allow-dangerous-git regardless.
    #[serde(default)]
    delete_branch: bool,
    /// Auto-merge when checks pass.
    #[serde(default)]
    auto: bool,
}

pub struct GhPrMerge {
    runner: Arc<dyn GhRunner>,
}

impl Default for GhPrMerge {
    fn default() -> Self {
        Self {
            runner: Arc::new(GhCliRunner),
        }
    }
}

impl GhPrMerge {
    pub fn with_runner(runner: Arc<dyn GhRunner>) -> Self {
        Self { runner }
    }
}

#[async_trait]
impl Tool for GhPrMerge {
    fn id(&self) -> &str {
        "gh.pr.merge"
    }
    fn description(&self) -> &str {
        "Merge a pull request. Methods: merge | squash | rebase. Optionally deletes the head branch. Network + dangerous — needs --allow-network, --allow-pr-write, and --allow-dangerous-git."
    }
    fn schema(&self) -> Value {
        schema_for::<PrMergeArgs>()
    }
    fn permissions(&self) -> Permissions {
        // dangerous_git already implies everything else (network +
        // pr_write + fs_write + shell). PE5 + PE6 both gate this tool.
        Permissions::dangerous_git()
    }
    async fn invoke(&self, args: Value, ctx: &Ctx) -> ToolResult {
        let args: PrMergeArgs =
            serde_json::from_value(args).map_err(|e| ToolError::InvalidArgs {
                tool: self.id().to_string(),
                detail: e.to_string(),
            })?;
        let method_flag = match args.method {
            MergeMethod::Merge => "--merge",
            MergeMethod::Squash => "--squash",
            MergeMethod::Rebase => "--rebase",
        };
        let method_name = match args.method {
            MergeMethod::Merge => "merge",
            MergeMethod::Squash => "squash",
            MergeMethod::Rebase => "rebase",
        };
        let mut argv: Vec<String> = vec![
            "pr".into(),
            "merge".into(),
            args.number.to_string(),
            method_flag.into(),
        ];
        if args.delete_branch {
            argv.push("--delete-branch".into());
        }
        if args.auto {
            argv.push("--auto".into());
        }
        let stdout = self.runner.run(&ctx.repo_root, &argv).await?;
        Ok(json!({
            "number": args.number,
            "method": method_name,
            "delete_branch": args.delete_branch,
            "auto": args.auto,
            "stdout": stdout.trim(),
        }))
    }
}

// ============================================================
// gh.issue.create — pr_write
// ============================================================

#[derive(Debug, Deserialize, JsonSchema)]
struct IssueCreateArgs {
    title: String,
    /// Issue body (markdown). May be empty.
    #[serde(default)]
    body: String,
    /// Labels to apply.
    #[serde(default)]
    labels: Vec<String>,
    /// Assignees (logins).
    #[serde(default)]
    assignees: Vec<String>,
}

pub struct GhIssueCreate {
    runner: Arc<dyn GhRunner>,
}

impl Default for GhIssueCreate {
    fn default() -> Self {
        Self {
            runner: Arc::new(GhCliRunner),
        }
    }
}

impl GhIssueCreate {
    pub fn with_runner(runner: Arc<dyn GhRunner>) -> Self {
        Self { runner }
    }
}

#[async_trait]
impl Tool for GhIssueCreate {
    fn id(&self) -> &str {
        "gh.issue.create"
    }
    fn description(&self) -> &str {
        "Open a new issue. Requires --allow-pr-write."
    }
    fn schema(&self) -> Value {
        schema_for::<IssueCreateArgs>()
    }
    fn permissions(&self) -> Permissions {
        Permissions::pr_write()
    }
    async fn invoke(&self, args: Value, ctx: &Ctx) -> ToolResult {
        let args: IssueCreateArgs =
            serde_json::from_value(args).map_err(|e| ToolError::InvalidArgs {
                tool: self.id().to_string(),
                detail: e.to_string(),
            })?;
        if args.title.trim().is_empty() {
            return Err(ToolError::InvalidArgs {
                tool: self.id().to_string(),
                detail: "title must be non-empty".into(),
            });
        }
        let mut argv: Vec<String> = vec![
            "issue".into(),
            "create".into(),
            "--title".into(),
            args.title.clone(),
            "--body".into(),
            args.body.clone(),
        ];
        if !args.labels.is_empty() {
            argv.push("--label".into());
            argv.push(args.labels.join(","));
        }
        if !args.assignees.is_empty() {
            argv.push("--assignee".into());
            argv.push(args.assignees.join(","));
        }
        let stdout = self.runner.run(&ctx.repo_root, &argv).await?;
        Ok(json!({
            "url": stdout.trim(),
            "title": args.title,
        }))
    }
}

// ============================================================
// gh.issue.comment — pr_write
// ============================================================

#[derive(Debug, Deserialize, JsonSchema)]
struct IssueCommentArgs {
    /// Issue number.
    number: u64,
    /// Comment body (markdown). Required, non-empty.
    body: String,
}

pub struct GhIssueComment {
    runner: Arc<dyn GhRunner>,
}

impl Default for GhIssueComment {
    fn default() -> Self {
        Self {
            runner: Arc::new(GhCliRunner),
        }
    }
}

impl GhIssueComment {
    pub fn with_runner(runner: Arc<dyn GhRunner>) -> Self {
        Self { runner }
    }
}

#[async_trait]
impl Tool for GhIssueComment {
    fn id(&self) -> &str {
        "gh.issue.comment"
    }
    fn description(&self) -> &str {
        "Post a comment on an issue. Requires --allow-pr-write."
    }
    fn schema(&self) -> Value {
        schema_for::<IssueCommentArgs>()
    }
    fn permissions(&self) -> Permissions {
        Permissions::pr_write()
    }
    async fn invoke(&self, args: Value, ctx: &Ctx) -> ToolResult {
        let args: IssueCommentArgs =
            serde_json::from_value(args).map_err(|e| ToolError::InvalidArgs {
                tool: self.id().to_string(),
                detail: e.to_string(),
            })?;
        if args.body.trim().is_empty() {
            return Err(ToolError::InvalidArgs {
                tool: self.id().to_string(),
                detail: "body must be non-empty".into(),
            });
        }
        let argv = vec![
            "issue".to_string(),
            "comment".to_string(),
            args.number.to_string(),
            "--body".to_string(),
            args.body.clone(),
        ];
        let stdout = self.runner.run(&ctx.repo_root, &argv).await?;
        Ok(json!({
            "number": args.number,
            "url": stdout.trim(),
        }))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::Mutex;

    struct StubRunner {
        calls: Mutex<Vec<Vec<String>>>,
        response: Mutex<Result<String, ToolError>>,
    }

    impl StubRunner {
        fn new(response: Result<String, ToolError>) -> Self {
            Self {
                calls: Mutex::new(Vec::new()),
                response: Mutex::new(response),
            }
        }
        fn calls(&self) -> Vec<Vec<String>> {
            self.calls.lock().unwrap().clone()
        }
    }

    #[async_trait]
    impl GhRunner for StubRunner {
        async fn run(&self, _cwd: &Path, args: &[String]) -> Result<String, ToolError> {
            self.calls.lock().unwrap().push(args.to_vec());
            // Take the response out — second call would error if reused;
            // tests should set up one response per expected call.
            std::mem::replace(
                &mut *self.response.lock().unwrap(),
                Err(ToolError::Other("stub: response already consumed".into())),
            )
        }
    }

    fn ctx() -> Ctx {
        Ctx::new(std::env::temp_dir())
    }

    // ---- permission flags ----

    #[test]
    fn pr_view_is_network_not_pr_write() {
        let p = GhPrView::default().permissions();
        assert!(p.network);
        assert!(!p.pr_write);
        assert!(!p.dangerous_git);
    }

    #[test]
    fn pr_create_requires_pr_write() {
        let p = GhPrCreate::default().permissions();
        assert!(p.network);
        assert!(p.pr_write);
        assert!(!p.dangerous_git);
    }

    // ---- pr.view ----

    #[tokio::test]
    async fn pr_view_with_number_passes_it_through() {
        let stub = Arc::new(StubRunner::new(Ok(
            r#"{"number": 42, "title": "fix"}"#.into()
        )));
        let tool = GhPrView::with_runner(stub.clone());
        let v = tool.invoke(json!({"number": 42}), &ctx()).await.unwrap();
        assert_eq!(v["number"], 42);
        assert_eq!(v["title"], "fix");
        let calls = stub.calls();
        assert_eq!(calls.len(), 1);
        assert_eq!(calls[0][0], "pr");
        assert_eq!(calls[0][1], "view");
        assert_eq!(calls[0][2], "42");
        assert_eq!(calls[0][3], "--json");
    }

    #[tokio::test]
    async fn pr_view_without_number_omits_it() {
        let stub = Arc::new(StubRunner::new(Ok(r#"{"number": 7}"#.into())));
        let tool = GhPrView::with_runner(stub.clone());
        let _ = tool.invoke(json!({}), &ctx()).await.unwrap();
        let calls = stub.calls();
        // pr view --json <fields>  → no positional PR number.
        assert_eq!(calls[0][0], "pr");
        assert_eq!(calls[0][1], "view");
        assert_eq!(calls[0][2], "--json");
    }

    #[tokio::test]
    async fn pr_view_propagates_non_json_error() {
        let stub = Arc::new(StubRunner::new(Ok("not valid json".into())));
        let tool = GhPrView::with_runner(stub);
        let err = tool.invoke(json!({}), &ctx()).await.unwrap_err();
        match err {
            ToolError::Other(msg) => assert!(msg.contains("parse JSON")),
            other => panic!("expected Other, got {other:?}"),
        }
    }

    // ---- pr.create ----

    #[tokio::test]
    async fn pr_create_rejects_empty_title() {
        let stub = Arc::new(StubRunner::new(Ok(String::new())));
        let tool = GhPrCreate::with_runner(stub);
        let err = tool
            .invoke(json!({"title": "  ", "body": ""}), &ctx())
            .await
            .unwrap_err();
        assert!(matches!(err, ToolError::InvalidArgs { .. }));
    }

    #[tokio::test]
    async fn pr_create_passes_title_and_body() {
        let stub = Arc::new(StubRunner::new(Ok(
            "https://github.com/x/y/pull/12\n".into()
        )));
        let tool = GhPrCreate::with_runner(stub.clone());
        let v = tool
            .invoke(
                json!({"title": "fix the bug", "body": "details", "base": "main", "draft": true}),
                &ctx(),
            )
            .await
            .unwrap();
        assert_eq!(v["url"], "https://github.com/x/y/pull/12");
        assert_eq!(v["draft"], true);
        let calls = stub.calls();
        let argv = &calls[0];
        assert!(argv.iter().any(|s| s == "--title"));
        assert!(argv.iter().any(|s| s == "fix the bug"));
        assert!(argv.iter().any(|s| s == "--body"));
        assert!(argv.iter().any(|s| s == "details"));
        assert!(argv.iter().any(|s| s == "--base"));
        assert!(argv.iter().any(|s| s == "main"));
        assert!(argv.iter().any(|s| s == "--draft"));
    }

    #[tokio::test]
    async fn pr_create_surfaces_runner_error() {
        let stub = Arc::new(StubRunner::new(Err(ToolError::Other(
            "gh exited 1: not authenticated".into(),
        ))));
        let tool = GhPrCreate::with_runner(stub);
        let err = tool
            .invoke(json!({"title": "x", "body": ""}), &ctx())
            .await
            .unwrap_err();
        match err {
            ToolError::Other(m) => assert!(m.contains("not authenticated")),
            other => panic!("expected Other, got {other:?}"),
        }
    }

    // ---- permissions for the rest ----

    #[test]
    fn read_tools_are_network_only() {
        for p in [
            GhPrList::default().permissions(),
            GhPrDiff::default().permissions(),
            GhPrChecks::default().permissions(),
            GhIssueView::default().permissions(),
            GhRunView::default().permissions(),
        ] {
            assert!(p.network);
            assert!(!p.pr_write);
            assert!(!p.dangerous_git);
        }
    }

    #[test]
    fn pr_write_tools_have_pr_write_not_dangerous() {
        for p in [
            GhPrComment::default().permissions(),
            GhPrReview::default().permissions(),
            GhIssueCreate::default().permissions(),
            GhIssueComment::default().permissions(),
        ] {
            assert!(p.pr_write);
            assert!(p.network);
            assert!(!p.dangerous_git);
        }
    }

    #[test]
    fn pr_merge_is_dangerous_and_pr_write() {
        let p = GhPrMerge::default().permissions();
        assert!(p.dangerous_git);
        assert!(p.pr_write);
        assert!(p.network);
    }

    // ---- gh.pr.list ----

    #[tokio::test]
    async fn pr_list_passes_filters_through() {
        let stub = Arc::new(StubRunner::new(Ok("[]".into())));
        let tool = GhPrList::with_runner(stub.clone());
        let _ = tool
            .invoke(
                json!({"state": "open", "author": "alice", "base": "main", "label": "bug", "limit": 5}),
                &ctx(),
            )
            .await
            .unwrap();
        let args = &stub.calls()[0];
        assert!(args.iter().any(|s| s == "--state"));
        assert!(args.iter().any(|s| s == "open"));
        assert!(args.iter().any(|s| s == "--author"));
        assert!(args.iter().any(|s| s == "alice"));
        assert!(args.iter().any(|s| s == "--base"));
        assert!(args.iter().any(|s| s == "main"));
        assert!(args.iter().any(|s| s == "--label"));
        assert!(args.iter().any(|s| s == "bug"));
        assert!(args.iter().any(|s| s == "--limit"));
        assert!(args.iter().any(|s| s == "5"));
    }

    #[tokio::test]
    async fn pr_list_clamps_limit() {
        let stub = Arc::new(StubRunner::new(Ok("[]".into())));
        let tool = GhPrList::with_runner(stub.clone());
        let _ = tool.invoke(json!({"limit": 10000}), &ctx()).await.unwrap();
        let args = &stub.calls()[0];
        // Limit clamps to 200 max.
        assert!(args.iter().any(|s| s == "200"));
    }

    // ---- gh.pr.diff ----

    #[tokio::test]
    async fn pr_diff_truncates_to_max_bytes() {
        let stub = Arc::new(StubRunner::new(Ok("x".repeat(100))));
        let tool = GhPrDiff::with_runner(stub);
        let v = tool
            .invoke(json!({"number": 1, "max_bytes": 10}), &ctx())
            .await
            .unwrap();
        assert_eq!(v["truncated"], true);
        assert_eq!(v["diff"].as_str().unwrap().len(), 10);
    }

    #[tokio::test]
    async fn pr_diff_without_number_omits_positional() {
        let stub = Arc::new(StubRunner::new(Ok(String::new())));
        let tool = GhPrDiff::with_runner(stub.clone());
        let _ = tool.invoke(json!({}), &ctx()).await.unwrap();
        let args = &stub.calls()[0];
        assert_eq!(args, &vec!["pr".to_string(), "diff".to_string()]);
    }

    // ---- gh.pr.checks ----

    #[tokio::test]
    async fn pr_checks_returns_parsed_checks() {
        let stub = Arc::new(StubRunner::new(Ok(
            r#"[{"name": "build", "state": "SUCCESS"}]"#.into(),
        )));
        let tool = GhPrChecks::with_runner(stub);
        let v = tool.invoke(json!({"number": 42}), &ctx()).await.unwrap();
        let checks = v["checks"].as_array().unwrap();
        assert_eq!(checks[0]["name"], "build");
    }

    // ---- gh.issue.view ----

    #[tokio::test]
    async fn issue_view_passes_number() {
        let stub = Arc::new(StubRunner::new(Ok(r#"{"number": 7}"#.into())));
        let tool = GhIssueView::with_runner(stub.clone());
        let v = tool.invoke(json!({"number": 7}), &ctx()).await.unwrap();
        assert_eq!(v["number"], 7);
        let args = &stub.calls()[0];
        assert_eq!(args[0], "issue");
        assert_eq!(args[1], "view");
        assert_eq!(args[2], "7");
    }

    // ---- gh.run.view ----

    #[tokio::test]
    async fn run_view_lists_when_no_id() {
        let stub = Arc::new(StubRunner::new(Ok("[]".into())));
        let tool = GhRunView::with_runner(stub.clone());
        let v = tool.invoke(json!({"limit": 3}), &ctx()).await.unwrap();
        assert!(v["runs"].is_array());
        let args = &stub.calls()[0];
        assert_eq!(args[0], "run");
        assert_eq!(args[1], "list");
        assert!(args.iter().any(|s| s == "3"));
    }

    #[tokio::test]
    async fn run_view_views_single_when_id() {
        let stub = Arc::new(StubRunner::new(Ok(r#"{"databaseId": 42}"#.into())));
        let tool = GhRunView::with_runner(stub.clone());
        let v = tool.invoke(json!({"run_id": "42"}), &ctx()).await.unwrap();
        assert_eq!(v["databaseId"], 42);
        let args = &stub.calls()[0];
        assert_eq!(args[1], "view");
        assert_eq!(args[2], "42");
    }

    // ---- gh.pr.comment / gh.issue.comment ----

    #[tokio::test]
    async fn pr_comment_rejects_empty_body() {
        let stub = Arc::new(StubRunner::new(Ok(String::new())));
        let tool = GhPrComment::with_runner(stub);
        let err = tool
            .invoke(json!({"number": 1, "body": "  "}), &ctx())
            .await
            .unwrap_err();
        assert!(matches!(err, ToolError::InvalidArgs { .. }));
    }

    #[tokio::test]
    async fn pr_comment_passes_number_and_body() {
        let stub = Arc::new(StubRunner::new(Ok(
            "https://github.com/x/y/pull/1#c1\n".into()
        )));
        let tool = GhPrComment::with_runner(stub.clone());
        let v = tool
            .invoke(json!({"number": 1, "body": "looks good"}), &ctx())
            .await
            .unwrap();
        assert_eq!(v["number"], 1);
        assert!(v["url"].as_str().unwrap().contains("#c1"));
        let args = &stub.calls()[0];
        assert!(args.iter().any(|s| s == "--body"));
        assert!(args.iter().any(|s| s == "looks good"));
    }

    #[tokio::test]
    async fn issue_comment_rejects_empty_body() {
        let stub = Arc::new(StubRunner::new(Ok(String::new())));
        let tool = GhIssueComment::with_runner(stub);
        let err = tool
            .invoke(json!({"number": 1, "body": ""}), &ctx())
            .await
            .unwrap_err();
        assert!(matches!(err, ToolError::InvalidArgs { .. }));
    }

    // ---- gh.pr.review ----

    #[tokio::test]
    async fn pr_review_approve_does_not_need_body() {
        let stub = Arc::new(StubRunner::new(Ok(String::new())));
        let tool = GhPrReview::with_runner(stub.clone());
        let v = tool
            .invoke(json!({"number": 9, "action": "approve"}), &ctx())
            .await
            .unwrap();
        assert_eq!(v["action"], "approve");
        let args = &stub.calls()[0];
        assert!(args.iter().any(|s| s == "--approve"));
        // No --body should have been passed.
        assert!(!args.iter().any(|s| s == "--body"));
    }

    #[tokio::test]
    async fn pr_review_request_changes_requires_body() {
        let stub = Arc::new(StubRunner::new(Ok(String::new())));
        let tool = GhPrReview::with_runner(stub);
        let err = tool
            .invoke(json!({"number": 9, "action": "request_changes"}), &ctx())
            .await
            .unwrap_err();
        assert!(matches!(err, ToolError::InvalidArgs { .. }));
    }

    #[tokio::test]
    async fn pr_review_comment_passes_body() {
        let stub = Arc::new(StubRunner::new(Ok(String::new())));
        let tool = GhPrReview::with_runner(stub.clone());
        let v = tool
            .invoke(
                json!({"number": 9, "action": "comment", "body": "nit"}),
                &ctx(),
            )
            .await
            .unwrap();
        assert_eq!(v["action"], "comment");
        let args = &stub.calls()[0];
        assert!(args.iter().any(|s| s == "--comment"));
        assert!(args.iter().any(|s| s == "nit"));
    }

    // ---- gh.pr.merge ----

    #[tokio::test]
    async fn pr_merge_passes_method_and_flags() {
        let stub = Arc::new(StubRunner::new(Ok(String::new())));
        let tool = GhPrMerge::with_runner(stub.clone());
        let v = tool
            .invoke(
                json!({"number": 12, "method": "squash", "delete_branch": true}),
                &ctx(),
            )
            .await
            .unwrap();
        assert_eq!(v["method"], "squash");
        assert_eq!(v["delete_branch"], true);
        let args = &stub.calls()[0];
        assert!(args.iter().any(|s| s == "--squash"));
        assert!(args.iter().any(|s| s == "--delete-branch"));
    }

    // ---- gh.issue.create ----

    #[tokio::test]
    async fn issue_create_rejects_empty_title() {
        let stub = Arc::new(StubRunner::new(Ok(String::new())));
        let tool = GhIssueCreate::with_runner(stub);
        let err = tool
            .invoke(json!({"title": "  "}), &ctx())
            .await
            .unwrap_err();
        assert!(matches!(err, ToolError::InvalidArgs { .. }));
    }

    #[tokio::test]
    async fn issue_create_joins_labels_and_assignees() {
        let stub = Arc::new(StubRunner::new(Ok(
            "https://github.com/x/y/issues/3\n".into()
        )));
        let tool = GhIssueCreate::with_runner(stub.clone());
        let v = tool
            .invoke(
                json!({
                    "title": "bug",
                    "body": "details",
                    "labels": ["bug", "p1"],
                    "assignees": ["alice"]
                }),
                &ctx(),
            )
            .await
            .unwrap();
        assert!(v["url"].as_str().unwrap().contains("/issues/3"));
        let args = &stub.calls()[0];
        assert!(args.iter().any(|s| s == "--label"));
        assert!(args.iter().any(|s| s == "bug,p1"));
        assert!(args.iter().any(|s| s == "--assignee"));
        assert!(args.iter().any(|s| s == "alice"));
    }
}

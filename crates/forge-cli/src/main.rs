//! `forge` — Forge agent harness CLI (M0).

mod tui;

use std::path::PathBuf;
use std::process::ExitCode;
use std::sync::Arc;

use anyhow::{Context, Result};
use clap::{Args, Parser, Subcommand, ValueEnum};
use forge_core::{
    checkpoint::{load_checkpoint, restore_files},
    episodes::Memory,
    hw, init as core_init,
    replay::{read_transcript_events, scripted_from_events},
    run::{ExitReason, RunInputs},
    run_task, Compactor, LlmSummarizer, QuietRenderer, Renderer, StdoutRenderer, Summarizer,
    ToolRouter,
};
use forge_llm::{
    ChatResponse, Client, Embedder, OllamaClient, OllamaEmbedder, OpenAiCompatClient,
    ScriptedClient, ToolCall, Usage,
};
use forge_pe::{
    policies::{
        DangerousGitBoundaryPolicy, NetworkBoundaryPolicy, PrWriteBoundaryPolicy,
        ShellAllowlistPolicy, SyntaxOnDiskPolicy, TestFirstPolicy,
    },
    PolicyEngine,
};
use forge_store::{MemoTool, SqliteCache, SqliteEpisodeStore, SqliteStore, ToolCache};
use forge_tools::{
    browser::{BrowserContent, BrowserNavigate},
    code::CodeOutline,
    fs::{FsGrep, FsList, FsPatch, FsRead, FsWrite},
    gh::{
        GhIssueComment, GhIssueCreate, GhIssueView, GhPrChecks, GhPrComment, GhPrCreate, GhPrDiff,
        GhPrList, GhPrMerge, GhPrReview, GhPrView, GhRunView,
    },
    git::{
        GitAdd, GitBlame, GitBranch, GitBranchDelete, GitCheckout, GitCommit, GitDiff, GitFetch,
        GitLog, GitPull, GitPush, GitPushForce, GitReset, GitShow, GitStash, GitStatus,
    },
    github::GitHubCodeSearch,
    is_forbidden_in_m0,
    lint::LintRun,
    shell::{SandboxConfig, ShellExec},
    test::TestRun,
    web::{WebFetch, WebSearch},
    DANGEROUS_GIT_TOOL_IDS as TOOLS_DANGEROUS_GIT_IDS, DEFAULT_ENABLED_TOOLS,
    NETWORK_TOOL_IDS as TOOLS_NETWORK_IDS, PR_WRITE_TOOL_IDS as TOOLS_PR_WRITE_IDS,
};
use forge_types::{Config, ConfigOverrides, LlmBackend, ModelProfile};

#[derive(Parser, Debug)]
#[command(name = "forge", version, about = "Local-first coding agent harness", long_about = None)]
struct Cli {
    /// Path to an alternate config file (default: ~/.forge/config.toml).
    #[arg(long, global = true, value_name = "PATH")]
    config: Option<PathBuf>,

    #[command(flatten)]
    overrides: CliOverrides,

    #[command(subcommand)]
    command: Command,
}

#[derive(Args, Debug, Default)]
struct CliOverrides {
    /// Hardware-tier profile (overrides config).
    #[arg(long, global = true, value_enum)]
    model_profile: Option<CliModelProfile>,

    /// Manual model name override (overrides config).
    #[arg(long, global = true, value_name = "NAME")]
    model_override: Option<String>,

    /// LLM backend URL (overrides config).
    #[arg(long, global = true, value_name = "URL")]
    model_backend_url: Option<String>,
}

#[derive(Subcommand, Debug)]
enum Command {
    /// Initialize Forge config in the user's home directory.
    Init {
        /// Overwrite an existing config file.
        #[arg(long)]
        force: bool,
    },
    /// Run a task end-to-end with the agent loop.
    Do {
        /// Natural-language description of the task.
        task: String,
        /// Allow arbitrary shell commands (default: M0 allowlist only).
        #[arg(long)]
        allow_shell: bool,
        /// Allow tools that touch the network (web.search etc.).
        #[arg(long)]
        allow_network: bool,
        /// Allow tools that publish to GitHub (PR/issue create, comment,
        /// review, merge). Implies a stronger opt-in than --allow-network.
        #[arg(long)]
        allow_pr_write: bool,
        /// Allow git operations that destroy state irreversibly
        /// (reset --hard, push --force, branch -D, PR merge with branch
        /// deletion).
        #[arg(long)]
        allow_dangerous_git: bool,
        /// Skip episodic-memory retrieval + recording for this run.
        #[arg(long)]
        no_memory: bool,
        /// Run every shell.exec inside this container image (docker/podman).
        /// Mounts `repo_root` at /work, network disabled by default. Example:
        /// `--sandbox python:3.12-slim`.
        #[arg(long, value_name = "IMAGE")]
        sandbox: Option<String>,
        /// Run through all four modes (Spec -> Architect -> Impl -> Verify)
        /// instead of jumping directly to Impl.
        #[arg(long)]
        full_pipeline: bool,
        /// Show a terminal user interface with panels for assistant output,
        /// tool calls, and status.
        #[arg(long)]
        tui: bool,
        /// Suppress progress output; print only the run directory on exit.
        #[arg(long)]
        quiet: bool,
        /// Working directory for the agent (default: cwd).
        #[arg(long, value_name = "PATH")]
        repo: Option<PathBuf>,
    },
    /// Run a self-contained end-to-end check using a scripted LLM client.
    /// No Ollama required — verifies wiring, tool dispatch, transcript, and
    /// the DONE termination path.
    Selftest {
        /// Keep the temp workspace + run dir after the check (printed path).
        #[arg(long)]
        keep: bool,
    },
    /// Resume a previous run from its latest (or specified) checkpoint.
    /// Restores files the agent wrote then continues the loop with a fresh
    /// run dir for the continuation.
    Resume {
        /// Source run id (subdirectory name under `.forge/runs/`).
        run_id: String,
        /// Specific iteration to resume from (default: latest checkpoint).
        #[arg(long)]
        at: Option<u32>,
        /// Working directory for the agent (default: cwd).
        #[arg(long, value_name = "PATH")]
        repo: Option<PathBuf>,
        /// Suppress progress output; print only the new run directory on exit.
        #[arg(long)]
        quiet: bool,
        /// Allow arbitrary shell commands (default: M0 allowlist only).
        #[arg(long)]
        allow_shell: bool,
        /// Allow tools that touch the network (web.search etc.).
        #[arg(long)]
        allow_network: bool,
        /// Allow tools that publish to GitHub (PR/issue create, comment,
        /// review, merge). Implies a stronger opt-in than --allow-network.
        #[arg(long)]
        allow_pr_write: bool,
        /// Allow git operations that destroy state irreversibly
        /// (reset --hard, push --force, branch -D, PR merge with branch
        /// deletion).
        #[arg(long)]
        allow_dangerous_git: bool,
        /// Skip episodic-memory retrieval + recording for this run.
        #[arg(long)]
        no_memory: bool,
    },
    /// Replay a past run with the original LLM responses (read from its
    /// transcript) and a scripted client. No Ollama needed. Verifies the
    /// harness reproduces the original outcome.
    Replay {
        run_id: String,
        #[arg(long, value_name = "PATH")]
        repo: Option<PathBuf>,
        #[arg(long)]
        quiet: bool,
    },
    /// Branch a past run at a specific checkpoint into a fresh continuation.
    /// Mechanically identical to `resume` — semantically signals you're
    /// exploring an alternative path from a shared starting point.
    Fork {
        /// Source run id (subdirectory name under `.forge/runs/`).
        run_id: String,
        /// Iteration to fork at.
        #[arg(long)]
        at: u32,
        #[arg(long, value_name = "PATH")]
        repo: Option<PathBuf>,
        #[arg(long)]
        quiet: bool,
        #[arg(long)]
        allow_shell: bool,
        /// Allow tools that touch the network (web.search etc.).
        #[arg(long)]
        allow_network: bool,
        /// Allow tools that publish to GitHub (PR/issue create, comment,
        /// review, merge). Implies a stronger opt-in than --allow-network.
        #[arg(long)]
        allow_pr_write: bool,
        /// Allow git operations that destroy state irreversibly
        /// (reset --hard, push --force, branch -D, PR merge with branch
        /// deletion).
        #[arg(long)]
        allow_dangerous_git: bool,
        /// Skip episodic-memory retrieval + recording for this run.
        #[arg(long)]
        no_memory: bool,
    },
    /// Inspect, search, and prune the episodic memory store.
    #[command(subcommand)]
    Memory(MemoryCmd),
    /// Debug helpers (not stable; subject to change).
    #[command(subcommand)]
    Config(ConfigCmd),
}

#[derive(Subcommand, Debug)]
enum MemoryCmd {
    /// List every recorded episode in this repo's memory store.
    List {
        #[arg(long, value_name = "PATH")]
        repo: Option<PathBuf>,
    },
    /// Search past episodes by similarity to a free-text query. Requires
    /// the embedder (Ollama + nomic-embed-text or override).
    Search {
        query: String,
        #[arg(long, default_value_t = 5)]
        top: usize,
        #[arg(long, value_name = "PATH")]
        repo: Option<PathBuf>,
    },
    /// Delete an episode by run id.
    Forget {
        run_id: String,
        #[arg(long, value_name = "PATH")]
        repo: Option<PathBuf>,
    },
}

#[derive(Subcommand, Debug)]
enum ConfigCmd {
    /// Render the merged effective config as TOML.
    Show,
}

#[derive(Copy, Clone, Debug, ValueEnum)]
enum CliModelProfile {
    LaptopCpu,
    LaptopGpu,
    Workstation,
    Server,
}

impl From<CliModelProfile> for ModelProfile {
    fn from(p: CliModelProfile) -> Self {
        match p {
            CliModelProfile::LaptopCpu => ModelProfile::LaptopCpu,
            CliModelProfile::LaptopGpu => ModelProfile::LaptopGpu,
            CliModelProfile::Workstation => ModelProfile::Workstation,
            CliModelProfile::Server => ModelProfile::Server,
        }
    }
}

impl CliOverrides {
    fn into_config_overrides(self) -> ConfigOverrides {
        ConfigOverrides {
            model_profile: self.model_profile.map(Into::into),
            model_override: self.model_override,
            model_backend_url: self.model_backend_url,
            ..Default::default()
        }
    }
}

fn default_config_path() -> Option<PathBuf> {
    std::env::var_os("HOME").map(|home| PathBuf::from(home).join(".forge/config.toml"))
}

fn load_config(cli: &Cli) -> Result<Config> {
    let path = cli.config.clone().or_else(default_config_path);
    let overrides = CliOverrides {
        model_profile: cli.overrides.model_profile,
        model_override: cli.overrides.model_override.clone(),
        model_backend_url: cli.overrides.model_backend_url.clone(),
    }
    .into_config_overrides();
    Config::load_layered(path.as_deref(), &overrides).context("loading config")
}

fn resolve_model(cfg: &Config) -> String {
    cfg.model
        .override_name
        .clone()
        .unwrap_or_else(|| core_init::default_model_for(cfg.model.profile).to_string())
}

/// Build the LLM client based on the configured backend.
fn build_llm_client(cfg: &Config) -> Result<Arc<dyn Client>> {
    match cfg.model.backend {
        LlmBackend::Ollama => {
            let client = OllamaClient::new(cfg.model.backend_url.clone())
                .context("building Ollama client")?;
            Ok(Arc::new(client))
        }
        LlmBackend::Openai => {
            let client =
                OpenAiCompatClient::new(cfg.model.backend_url.clone(), cfg.model.api_key.clone())
                    .context("building OpenAI-compatible client")?;
            Ok(Arc::new(client))
        }
    }
}

/// Build the tool router. Every builtin registered tool must appear in
/// `DEFAULT_ENABLED_TOOLS`; `is_forbidden_in_m0` is asserted as a sanity
/// check so a future refactor can't silently register a web tool.
///
/// When `cache` is `Some`, every tool is wrapped in `MemoTool`. Tools that
/// override `Tool::cache_key` to return `Some` use the cache; others
/// (`fs.write`, `shell.exec`, `fs.grep`) short-circuit through to the
/// underlying tool with no overhead.
///
/// `mcp_tools` are external tools discovered from MCP servers. They're
/// registered with their `mcp.<server>.<name>` ids, bypassing the
/// builtin allow-list checks.
#[allow(clippy::too_many_arguments)]
fn build_router(
    allow_shell: bool,
    allow_network: bool,
    allow_pr_write: bool,
    allow_dangerous_git: bool,
    sandbox: Option<&str>,
    cache: Option<Arc<dyn ToolCache>>,
    mcp_tools: Vec<Arc<dyn forge_tools::Tool>>,
    embedder: Option<Arc<dyn Embedder>>,
) -> ToolRouter {
    // PE-layer enforcement is the source of truth, but we ALSO skip
    // registering tools the user hasn't opted into so the LLM doesn't
    // even see them in the catalog (matches the M0/M2 pattern for
    // network tools).
    let mut r = ToolRouter::new();
    let mut tools: Vec<(&str, Arc<dyn forge_tools::Tool>)> = vec![
        ("fs.read", Arc::new(FsRead)),
        ("fs.write", Arc::new(FsWrite)),
        ("fs.list", Arc::new(FsList)),
        ("fs.patch", Arc::new(FsPatch)),
        ("fs.grep", Arc::new(FsGrep)),
        ("code.outline", Arc::new(CodeOutline)),
        ("test.run", Arc::new(TestRun)),
        ("lint.run", Arc::new(LintRun)),
        // Local git read (no mutation, no network).
        ("git.status", Arc::new(GitStatus)),
        ("git.diff", Arc::new(GitDiff)),
        ("git.log", Arc::new(GitLog)),
        ("git.show", Arc::new(GitShow)),
        ("git.blame", Arc::new(GitBlame)),
        // Local git write (mutates worktree/index/refs, stays local,
        // non-destructive). Destructive ops live under DANGEROUS_GIT_TOOL_IDS
        // and are registered separately below.
        ("git.branch", Arc::new(GitBranch)),
        ("git.add", Arc::new(GitAdd)),
        ("git.commit", Arc::new(GitCommit)),
        ("git.checkout", Arc::new(GitCheckout)),
        ("git.stash", Arc::new(GitStash)),
        (
            "shell.exec",
            Arc::new({
                let base = if allow_shell {
                    ShellExec::allowing_arbitrary()
                } else {
                    ShellExec::default()
                };
                match sandbox {
                    Some(image) => base.with_sandbox(SandboxConfig::new(image)),
                    None => base,
                }
            }),
        ),
    ];
    if allow_network {
        tools.push(("web.search", Arc::new(WebSearch::default())));
        tools.push(("web.fetch", Arc::new(WebFetch::default())));
        tools.push(("browser.navigate", Arc::new(BrowserNavigate::default())));
        tools.push(("browser.content", Arc::new(BrowserContent)));
        // GitHub code search needs GITHUB_TOKEN / FORGE_GITHUB_TOKEN at
        // invoke-time. We register the tool regardless so the model can
        // discover it; the token check happens inside the provider, where
        // a missing token surfaces as a structured ToolError the agent
        // can read and recover from.
        match GitHubCodeSearch::default_env() {
            Ok(tool) => tools.push(("code.search.github", Arc::new(tool))),
            Err(e) => {
                tracing::warn!(err = %e, "skipping code.search.github registration");
            }
        }
        // git over the wire.
        tools.push(("git.push", Arc::new(GitPush)));
        tools.push(("git.fetch", Arc::new(GitFetch)));
        tools.push(("git.pull", Arc::new(GitPull)));
        // GitHub workflow reads.
        tools.push(("gh.pr.view", Arc::new(GhPrView::default())));
        tools.push(("gh.pr.list", Arc::new(GhPrList::default())));
        tools.push(("gh.pr.diff", Arc::new(GhPrDiff::default())));
        tools.push(("gh.pr.checks", Arc::new(GhPrChecks::default())));
        tools.push(("gh.issue.view", Arc::new(GhIssueView::default())));
        tools.push(("gh.run.view", Arc::new(GhRunView::default())));
        // PE5 gates publishing tools; we still only put them in the
        // catalog when the user opted into pr_write, so the model can't
        // even propose calling them otherwise.
        if allow_pr_write {
            tools.push(("gh.pr.create", Arc::new(GhPrCreate::default())));
            tools.push(("gh.pr.comment", Arc::new(GhPrComment::default())));
            tools.push(("gh.pr.review", Arc::new(GhPrReview::default())));
            tools.push(("gh.issue.create", Arc::new(GhIssueCreate::default())));
            tools.push(("gh.issue.comment", Arc::new(GhIssueComment::default())));
        }
        // Destructive remote ops require --allow-dangerous-git on top.
        // gh.pr.merge sits at the intersection of pr_write + dangerous_git.
        if allow_dangerous_git {
            tools.push(("git.push.force", Arc::new(GitPushForce)));
            if allow_pr_write {
                tools.push(("gh.pr.merge", Arc::new(GhPrMerge::default())));
            }
        }
    }
    // Destructive local-only ops (no network needed): gated solely by
    // --allow-dangerous-git.
    if allow_dangerous_git {
        tools.push(("git.reset", Arc::new(GitReset)));
        tools.push(("git.branch.delete", Arc::new(GitBranchDelete)));
    }
    if let Some(emb) = embedder {
        tools.push((
            "code.search",
            Arc::new(forge_tools::search::CodeSearch::new(emb)),
        ));
    }
    for (id, tool) in tools {
        debug_assert!(
            !is_forbidden_in_m0(id),
            "tried to register forbidden tool: {id}"
        );
        debug_assert!(
            NETWORK_TOOL_IDS.contains(&id)
                || DEFAULT_ENABLED_TOOLS.contains(&id)
                || DANGEROUS_GIT_TOOL_IDS.contains(&id),
            "{id} not on any tool-id list (DEFAULT_ENABLED / NETWORK / DANGEROUS_GIT)"
        );
        let registered: Arc<dyn forge_tools::Tool> = match cache {
            Some(ref c) => Arc::new(MemoTool::new(tool, c.clone())),
            None => tool,
        };
        r.register(registered);
    }

    // Register MCP tools. These have ids like `mcp.<server>.<name>` and
    // bypass the builtin allow-list; the mode's allowed_tools list will
    // gate them at runtime.
    for mcp_tool in mcp_tools {
        let registered: Arc<dyn forge_tools::Tool> = match cache {
            Some(ref c) => Arc::new(MemoTool::new(mcp_tool, c.clone())),
            None => mcp_tool,
        };
        r.register(registered);
    }

    r
}

/// Build the default policy engine: PE1 (syntax on disk) + PE2 (test-
/// first, window=3) + PE3 (shell allowlist) + PE4 (network boundary) +
/// PE5 (pr-write boundary) + PE6 (dangerous-git boundary). The four ID
/// lists must agree with the corresponding `*_TOOL_IDS` constants in
/// `forge_tools`; the lockdown tests catch drift.
fn default_policy_engine(
    network_tool_ids: &'static [&'static str],
    pr_write_tool_ids: &'static [&'static str],
    dangerous_tool_ids: &'static [&'static str],
) -> Arc<PolicyEngine> {
    let mut pe = PolicyEngine::new();
    pe.register(Arc::new(SyntaxOnDiskPolicy));
    pe.register(Arc::new(TestFirstPolicy::new(3)));
    pe.register(Arc::new(ShellAllowlistPolicy::default_m0()));
    pe.register(Arc::new(NetworkBoundaryPolicy::new(network_tool_ids)));
    pe.register(Arc::new(PrWriteBoundaryPolicy::new(pr_write_tool_ids)));
    pe.register(Arc::new(DangerousGitBoundaryPolicy::new(
        dangerous_tool_ids,
    )));
    Arc::new(pe)
}

/// Tools registered through `build_router` that require network. Shared
/// with PE4 so the runtime gate and the registration list can't drift.
const NETWORK_TOOL_IDS: &[&str] = TOOLS_NETWORK_IDS;
const PR_WRITE_TOOL_IDS: &[&str] = TOOLS_PR_WRITE_IDS;
const DANGEROUS_GIT_TOOL_IDS: &[&str] = TOOLS_DANGEROUS_GIT_IDS;

/// Default embedding model. Override at runtime via `FORGE_EMBED_MODEL`.
const DEFAULT_EMBED_MODEL: &str = "nomic-embed-text";

/// Build the episodic-memory bundle. Reuses the per-repo SQLite at
/// `.forge/memory.db` (shared with `MemoTool`); the embedder targets the
/// same Ollama backend as the chat model. Returns `None` if the embedder
/// cannot be built, so memory is best-effort.
fn build_memory(repo_root: &std::path::Path, backend_url: &str) -> Result<Memory> {
    let dir = repo_root.join(".forge");
    std::fs::create_dir_all(&dir).context("creating .forge dir")?;
    let store = Arc::new(SqliteStore::open(dir.join("memory.db")).context("opening memory.db")?);
    let episode_store: Arc<dyn forge_store::EpisodeStore> =
        Arc::new(SqliteEpisodeStore::new(store));
    let model =
        std::env::var("FORGE_EMBED_MODEL").unwrap_or_else(|_| DEFAULT_EMBED_MODEL.to_string());
    let embedder: Arc<dyn Embedder> =
        Arc::new(OllamaEmbedder::new(backend_url, model).context("building embedder")?);
    Ok(Memory {
        store: episode_store,
        embedder,
    })
}

/// Open (or create) `<repo>/.forge/memory.db` and return a `ToolCache` over
/// it. Failures bubble up — the agent will only run when its memory layer
/// works.
fn open_repo_cache(repo_root: &std::path::Path) -> Result<Arc<dyn ToolCache>> {
    let dir = repo_root.join(".forge");
    std::fs::create_dir_all(&dir).context("creating .forge dir")?;
    let store = Arc::new(SqliteStore::open(dir.join("memory.db")).context("opening memory.db")?);
    Ok(Arc::new(SqliteCache::new(store)))
}

#[allow(clippy::too_many_arguments)]
async fn cmd_do(
    cli: &Cli,
    task: &str,
    allow_shell: bool,
    allow_network: bool,
    allow_pr_write: bool,
    allow_dangerous_git: bool,
    no_memory: bool,
    sandbox: Option<&str>,
    full_pipeline: bool,
    use_tui: bool,
    quiet: bool,
    repo: Option<PathBuf>,
) -> Result<()> {
    let cfg = load_config(cli)?;
    let repo_root = match repo {
        Some(p) => p,
        None => std::env::current_dir().context("getting cwd")?,
    };
    let runs_root = repo_root.join(".forge").join("runs");
    let model = resolve_model(&cfg);
    let client: Arc<dyn Client> = build_llm_client(&cfg)?;
    let cache = open_repo_cache(&repo_root)?;

    // Start configured MCP servers and collect their tools.
    let mcp_specs: Vec<forge_mcp::McpServerSpec> = cfg
        .mcp
        .servers
        .iter()
        .map(|s| forge_mcp::McpServerSpec {
            name: s.name.clone(),
            command: s.command.clone(),
            args: s.args.clone(),
            env: s.env.clone(),
        })
        .collect();
    let (mcp_tools, _mcp_clients) = forge_mcp::start_mcp_servers(&mcp_specs).await;

    // Build embedder once; share between memory and code.search.
    let embedder: Option<Arc<dyn Embedder>> = if no_memory {
        None
    } else {
        let model =
            std::env::var("FORGE_EMBED_MODEL").unwrap_or_else(|_| DEFAULT_EMBED_MODEL.to_string());
        match OllamaEmbedder::new(&cfg.model.backend_url, model) {
            Ok(e) => Some(Arc::new(e) as Arc<dyn Embedder>),
            Err(e) => {
                tracing::warn!(err = %e, "embedder disabled");
                None
            }
        }
    };

    let router = Arc::new(build_router(
        allow_shell,
        allow_network,
        allow_pr_write,
        allow_dangerous_git,
        sandbox,
        Some(cache),
        mcp_tools,
        embedder.clone(),
    ));
    let renderer: Arc<dyn Renderer> = if quiet {
        Arc::new(QuietRenderer)
    } else if use_tui {
        match tui::TuiRenderer::new() {
            Ok(t) => Arc::new(t),
            Err(e) => {
                tracing::warn!(err = %e, "TUI init failed; falling back to stdout");
                Arc::new(StdoutRenderer::new())
            }
        }
    } else {
        Arc::new(StdoutRenderer::new())
    };
    let memory = if no_memory {
        None
    } else {
        match build_memory(&repo_root, &cfg.model.backend_url) {
            Ok(m) => Some(m),
            Err(e) => {
                tracing::warn!(err = %e, "memory disabled (could not build embedder)");
                None
            }
        }
    };

    // Summarizer shares the run's Client. The Compactor only fires
    // summarization when est_tokens > config.summarize_above_tokens
    // (default 120k), so most short runs never call it.
    let summarizer: Option<Arc<dyn Summarizer>> =
        Some(Arc::new(LlmSummarizer::new(client.clone(), model.clone())));

    let outcome = run_task(RunInputs {
        task: task.to_string(),
        model,
        config: cfg,
        repo_root,
        runs_root,
        client,
        router,
        renderer,
        cancel_signal: None,
        resume_from: None,
        compactor: Some(Compactor::default_pipeline()),
        policy_engine: Some(default_policy_engine(
            NETWORK_TOOL_IDS,
            PR_WRITE_TOOL_IDS,
            DANGEROUS_GIT_TOOL_IDS,
        )),
        allow_shell,
        allow_network,
        allow_pr_write,
        allow_dangerous_git,
        memory,
        summarizer,
        full_pipeline,
        lang_pack: Some(forge_core::LanguagePack::builtin()),
    })
    .await
    .context("agent run")?;

    if quiet {
        println!("{}", outcome.run_dir.display());
    } else {
        println!("\nrun dir: {}", outcome.run_dir.display());
        println!(
            "  reason: {}, iterations: {}, tool_calls: {}",
            outcome.reason.as_str(),
            outcome.iterations,
            outcome.tool_calls
        );
    }
    if outcome.reason != ExitReason::Done {
        anyhow::bail!(
            "agent did not reach DONE (reason: {})",
            outcome.reason.as_str()
        );
    }
    Ok(())
}

/// Shared back-end for `forge resume` and `forge fork`. Both load a
/// checkpoint, restore the agent-written files into the repo, and start a
/// fresh continuation run with `resume_from = Some(checkpoint)`.
#[allow(clippy::too_many_arguments)]
async fn cmd_resume_or_fork(
    cli: &Cli,
    run_id: &str,
    at: Option<u32>,
    repo: Option<PathBuf>,
    quiet: bool,
    allow_shell: bool,
    allow_network: bool,
    allow_pr_write: bool,
    allow_dangerous_git: bool,
    no_memory: bool,
    label: &str,
) -> Result<()> {
    let cfg = load_config(cli)?;
    let repo_root = match repo {
        Some(p) => p,
        None => std::env::current_dir().context("getting cwd")?,
    };
    let runs_root = repo_root.join(".forge").join("runs");
    let source_dir = runs_root.join(run_id);
    if !source_dir.exists() {
        anyhow::bail!("source run dir not found: {}", source_dir.display());
    }
    let ck_dir = source_dir.join("ck");
    let ck = load_checkpoint(&ck_dir, at)
        .with_context(|| format!("loading checkpoint from {}", ck_dir.display()))?;
    restore_files(&ck_dir, ck.iter, &repo_root)
        .with_context(|| format!("restoring files from {}", ck_dir.display()))?;

    eprintln!(
        "{label}: iter {} of run {} (task: {})",
        ck.iter, run_id, ck.task
    );

    let task = ck.task.clone();
    let model = ck.model.clone();
    let client: Arc<dyn Client> = build_llm_client(&cfg)?;
    let cache = open_repo_cache(&repo_root)?;

    // Start configured MCP servers for the resumed run.
    let mcp_specs: Vec<forge_mcp::McpServerSpec> = cfg
        .mcp
        .servers
        .iter()
        .map(|s| forge_mcp::McpServerSpec {
            name: s.name.clone(),
            command: s.command.clone(),
            args: s.args.clone(),
            env: s.env.clone(),
        })
        .collect();
    let (mcp_tools, _mcp_clients) = forge_mcp::start_mcp_servers(&mcp_specs).await;

    // Build embedder for code.search in resumed runs.
    let resume_embedder: Option<Arc<dyn Embedder>> = if no_memory {
        None
    } else {
        let model =
            std::env::var("FORGE_EMBED_MODEL").unwrap_or_else(|_| DEFAULT_EMBED_MODEL.to_string());
        OllamaEmbedder::new(&cfg.model.backend_url, model)
            .ok()
            .map(|e| Arc::new(e) as Arc<dyn Embedder>)
    };

    let router = Arc::new(build_router(
        allow_shell,
        allow_network,
        allow_pr_write,
        allow_dangerous_git,
        None,
        Some(cache),
        mcp_tools,
        resume_embedder,
    ));
    let renderer: Arc<dyn Renderer> = if quiet {
        Arc::new(QuietRenderer)
    } else {
        Arc::new(StdoutRenderer::new())
    };

    let memory = if no_memory {
        None
    } else {
        match build_memory(&repo_root, &cfg.model.backend_url) {
            Ok(m) => Some(m),
            Err(e) => {
                tracing::warn!(err = %e, "memory disabled on resume (could not build embedder)");
                None
            }
        }
    };

    let summarizer: Option<Arc<dyn Summarizer>> =
        Some(Arc::new(LlmSummarizer::new(client.clone(), model.clone())));

    let outcome = run_task(RunInputs {
        task,
        model,
        config: cfg,
        repo_root,
        runs_root,
        client,
        router,
        renderer,
        cancel_signal: None,
        resume_from: Some(ck),
        compactor: Some(Compactor::default_pipeline()),
        policy_engine: Some(default_policy_engine(
            NETWORK_TOOL_IDS,
            PR_WRITE_TOOL_IDS,
            DANGEROUS_GIT_TOOL_IDS,
        )),
        allow_shell,
        allow_network,
        allow_pr_write,
        allow_dangerous_git,
        memory,
        summarizer,
        full_pipeline: false,
        lang_pack: Some(forge_core::LanguagePack::builtin()),
    })
    .await
    .context("agent run (continuation)")?;

    if quiet {
        println!("{}", outcome.run_dir.display());
    } else {
        println!("\nrun dir: {}", outcome.run_dir.display());
        println!(
            "  reason: {}, iterations: {}, tool_calls: {}",
            outcome.reason.as_str(),
            outcome.iterations,
            outcome.tool_calls
        );
    }
    if outcome.reason != ExitReason::Done {
        anyhow::bail!(
            "agent did not reach DONE (reason: {})",
            outcome.reason.as_str()
        );
    }
    Ok(())
}

/// `forge replay <run_id>`: read the source run's transcript, build a
/// scripted client from its `llm_response` events, and re-drive the agent
/// loop. Asserts the new outcome matches the original.
async fn cmd_replay(cli: &Cli, run_id: &str, repo: Option<PathBuf>, quiet: bool) -> Result<()> {
    let cfg = load_config(cli)?;
    let repo_root = match repo {
        Some(p) => p,
        None => std::env::current_dir().context("getting cwd")?,
    };
    let runs_root = repo_root.join(".forge").join("runs");
    let source_dir = runs_root.join(run_id);
    if !source_dir.exists() {
        anyhow::bail!("source run dir not found: {}", source_dir.display());
    }
    let transcript_path = source_dir.join("transcript.jsonl");
    let events = read_transcript_events(&transcript_path)
        .with_context(|| format!("reading {}", transcript_path.display()))?;
    let replay = scripted_from_events(&events);
    let original_reason = replay
        .original_reason
        .clone()
        .unwrap_or_else(|| "(unknown)".into());

    eprintln!(
        "replay: run_id={}, original reason={}, scripted responses={}",
        run_id,
        original_reason,
        replay.client.remaining()
    );

    let cache = open_repo_cache(&repo_root)?;
    let router = Arc::new(build_router(
        false,
        false,
        false,
        false,
        None,
        Some(cache),
        vec![],
        None,
    ));
    let renderer: Arc<dyn Renderer> = if quiet {
        Arc::new(QuietRenderer)
    } else {
        Arc::new(StdoutRenderer::new())
    };

    let outcome = run_task(RunInputs {
        task: replay.task,
        model: replay.model,
        config: cfg,
        repo_root,
        runs_root,
        client: Arc::new(replay.client),
        router,
        renderer,
        cancel_signal: None,
        resume_from: None,
        compactor: Some(Compactor::default_pipeline()),
        policy_engine: Some(default_policy_engine(
            NETWORK_TOOL_IDS,
            PR_WRITE_TOOL_IDS,
            DANGEROUS_GIT_TOOL_IDS,
        )),
        allow_shell: false,
        allow_network: false,
        allow_pr_write: false,
        allow_dangerous_git: false,
        memory: None,
        summarizer: None,
        full_pipeline: false,
        // Replay uses a scripted client; the system prompt content
        // doesn't affect determinism. Skip the pack to avoid drift
        // from the original run.
        lang_pack: None,
    })
    .await
    .context("replay run")?;

    let new_reason = outcome.reason.as_str();
    println!(
        "replay run dir: {}\n  original: {}\n  reproduced: {}",
        outcome.run_dir.display(),
        original_reason,
        new_reason
    );
    if new_reason != original_reason {
        anyhow::bail!(
            "replay diverged: original={}, reproduced={}",
            original_reason,
            new_reason
        );
    }
    Ok(())
}

async fn cmd_memory(cli: &Cli, sub: &MemoryCmd) -> Result<()> {
    use forge_core::episodes::Memory as MemBundle;
    let cfg = load_config(cli)?;
    let repo_root = match sub.repo() {
        Some(p) => p,
        None => std::env::current_dir().context("getting cwd")?,
    };
    let mem: MemBundle =
        build_memory(&repo_root, &cfg.model.backend_url).context("opening memory")?;
    match sub {
        MemoryCmd::List { .. } => {
            let eps = mem.store.list_all()?;
            println!("episodes: {}", eps.len());
            for e in eps {
                let outcome = if e.success { "✓" } else { "✗" };
                println!(
                    "{} [{}] {} ({} iters, {} tools) — {}",
                    outcome,
                    chrono::DateTime::from_timestamp(e.created_at, 0)
                        .map(|d| d.format("%Y-%m-%d %H:%M").to_string())
                        .unwrap_or_else(|| e.created_at.to_string()),
                    e.run_id,
                    e.iterations,
                    e.tool_calls,
                    one_line(&e.task, 80),
                );
            }
        }
        MemoryCmd::Search { query, top, .. } => {
            let q = mem.embedder.embed(query).await.context("embedding query")?;
            let hits = mem
                .store
                .search_similar(&q, mem.embedder.model_id(), *top, 0.0)?;
            println!("hits: {}", hits.len());
            for (e, score) in hits {
                println!("{:.3}  {}  {}", score, e.run_id, one_line(&e.task, 80));
            }
        }
        MemoryCmd::Forget { run_id, .. } => {
            let removed = mem.store.forget(run_id)?;
            if removed {
                println!("removed episode: {run_id}");
            } else {
                println!("no episode with run_id: {run_id}");
            }
        }
    }
    Ok(())
}

impl MemoryCmd {
    fn repo(&self) -> Option<PathBuf> {
        match self {
            Self::List { repo } | Self::Search { repo, .. } | Self::Forget { repo, .. } => {
                repo.clone()
            }
        }
    }
}

fn one_line(s: &str, max: usize) -> String {
    let collapsed = s.split_whitespace().collect::<Vec<_>>().join(" ");
    if collapsed.len() > max {
        format!("{}…", &collapsed[..max])
    } else {
        collapsed
    }
}

/// `forge selftest`: spin up a temp repo, drive `run_task` with a scripted
/// LLM that asks for `fs.read` → `fs.write` → DONE, then verify the file
/// was written and the transcript captures every event kind.
async fn cmd_selftest(keep: bool) -> Result<()> {
    let dir = tempfile::tempdir().context("creating selftest tempdir")?;
    let repo = dir.path().to_path_buf();
    std::fs::create_dir_all(repo.join("src")).context("creating src/")?;
    std::fs::write(repo.join("src/lib.rs"), b"// placeholder\n").context("writing seed lib.rs")?;
    // Seed a minimal Cargo.toml so the scripted `test.run` step has a real
    // runner to invoke. `cargo test` on a no-test crate exits 0, which
    // satisfies PE2 (test-first invariant).
    std::fs::write(
        repo.join("Cargo.toml"),
        b"[package]\nname = \"forge_selftest\"\nversion = \"0.0.0\"\nedition = \"2021\"\n",
    )
    .context("writing seed Cargo.toml")?;
    let runs = repo.join(".forge").join("runs");

    let body = "pub fn greet() -> &'static str { \"hello, world\" }\n";
    let client: Arc<dyn Client> = Arc::new(ScriptedClient::new(vec![
        // 1) List the repo root (cacheable)
        ChatResponse {
            content: String::new(),
            tool_calls: vec![ToolCall {
                id: "call_list_1".into(),
                name: "fs.list".into(),
                args: serde_json::json!({"path": "."}),
            }],
            usage: Usage::default(),
        },
        // 2) Read lib.rs (cacheable, MISS)
        ChatResponse {
            content: String::new(),
            tool_calls: vec![ToolCall {
                id: "call_read_1".into(),
                name: "fs.read".into(),
                args: serde_json::json!({"path": "src/lib.rs"}),
            }],
            usage: Usage::default(),
        },
        // 3) Re-read lib.rs — should HIT (file unchanged)
        ChatResponse {
            content: String::new(),
            tool_calls: vec![ToolCall {
                id: "call_read_2".into(),
                name: "fs.read".into(),
                args: serde_json::json!({"path": "src/lib.rs"}),
            }],
            usage: Usage::default(),
        },
        // 4) Re-list "." — should HIT (dir unchanged)
        ChatResponse {
            content: String::new(),
            tool_calls: vec![ToolCall {
                id: "call_list_2".into(),
                name: "fs.list".into(),
                args: serde_json::json!({"path": "."}),
            }],
            usage: Usage::default(),
        },
        // 5) Write greet() — non-cacheable
        ChatResponse {
            content: String::new(),
            tool_calls: vec![ToolCall {
                id: "call_write".into(),
                name: "fs.write".into(),
                args: serde_json::json!({"path": "src/lib.rs", "content": body}),
            }],
            usage: Usage::default(),
        },
        // 6) Run tests — satisfies PE2 (clean build + 0 failures).
        ChatResponse {
            content: String::new(),
            tool_calls: vec![ToolCall {
                id: "call_test".into(),
                name: "test.run".into(),
                args: serde_json::json!({}),
            }],
            usage: Usage::default(),
        },
        // 7) DONE
        ChatResponse {
            content: "Added greet(). DONE".into(),
            tool_calls: vec![],
            usage: Usage::default(),
        },
    ]));
    // In-memory store + cache so we can inspect hit/miss stats locally.
    let store = Arc::new(SqliteStore::in_memory().context("opening in-memory store")?);
    let cache: Arc<dyn ToolCache> = Arc::new(SqliteCache::new(store));
    let router = Arc::new(build_router(
        false,
        false,
        false,
        false,
        None,
        Some(cache.clone()),
        vec![],
        None,
    ));

    let outcome = run_task(RunInputs {
        task: "add greet that returns hello, world to src/lib.rs".into(),
        model: "selftest-mock".into(),
        config: Config::defaults(),
        repo_root: repo.clone(),
        runs_root: runs,
        client,
        router,
        renderer: Arc::new(QuietRenderer),
        cancel_signal: None,
        resume_from: None,
        compactor: Some(Compactor::default_pipeline()),
        policy_engine: Some(default_policy_engine(
            NETWORK_TOOL_IDS,
            PR_WRITE_TOOL_IDS,
            DANGEROUS_GIT_TOOL_IDS,
        )),
        allow_shell: false,
        allow_network: false,
        allow_pr_write: false,
        allow_dangerous_git: false,
        memory: None,
        summarizer: None,
        full_pipeline: false,
        // Selftest is a deterministic harness check; no need to
        // inject extra system context.
        lang_pack: None,
    })
    .await
    .context("agent run")?;

    // Verify the post-conditions.
    let written = std::fs::read_to_string(repo.join("src/lib.rs")).context("reading result")?;
    let mut failures: Vec<String> = Vec::new();
    if !written.contains("fn greet") {
        failures.push(format!(
            "expected 'fn greet' in src/lib.rs, got:\n{written}"
        ));
    }
    if outcome.reason != ExitReason::Done {
        failures.push(format!("expected Done, got {}", outcome.reason.as_str()));
    }
    // 5 fs.* calls + 1 test.run. The green-light auto-exit fires on the
    // passing test.run, so the trailing DONE scripted response is never
    // consumed — its absence from the tool count is the point.
    if outcome.tool_calls != 6 {
        failures.push(format!("expected 6 tool calls, got {}", outcome.tool_calls));
    }

    // Cache stats: 2 cacheable tools x 1st-call miss + 2nd-call hit.
    // (fs.write is non-cacheable so doesn't touch stats.)
    let stats = cache.stats();
    if stats.hits < 2 {
        failures.push(format!(
            "expected ≥2 cache hits, got {} (misses={})",
            stats.hits, stats.misses
        ));
    }
    if stats.misses < 2 {
        failures.push(format!("expected ≥2 cache misses, got {}", stats.misses));
    }

    // Walk the transcript and check the canonical event kinds.
    let transcript_path = outcome.run_dir.join("transcript.jsonl");
    let transcript = std::fs::read_to_string(&transcript_path)
        .with_context(|| format!("reading {}", transcript_path.display()))?;
    for kind in &[
        "start",
        "mode_enter",
        "llm_request",
        "llm_response",
        "tool_call",
        "tool_result",
        "mode_exit",
        "done",
        // The scripted scenario re-reads + re-lists the same paths, so the
        // dedup pass MUST fire at least once.
        "compaction",
    ] {
        let needle = format!("\"kind\":\"{kind}\"");
        if !transcript.contains(&needle) {
            failures.push(format!("transcript missing kind={kind}"));
        }
    }

    if failures.is_empty() {
        println!("forge selftest: OK");
        println!("  run_dir: {}", outcome.run_dir.display());
        println!(
            "  iterations: {}, tool_calls: {}, cache hits/misses: {}/{}",
            outcome.iterations, outcome.tool_calls, stats.hits, stats.misses
        );
        if keep {
            let kept = dir.keep();
            println!("  kept workspace: {}", kept.display());
        }
        Ok(())
    } else {
        eprintln!("forge selftest: FAIL");
        for f in &failures {
            eprintln!("  - {f}");
        }
        eprintln!("  run_dir: {}", outcome.run_dir.display());
        if keep {
            let kept = dir.keep();
            eprintln!("  kept workspace: {}", kept.display());
        }
        anyhow::bail!("{} selftest check(s) failed", failures.len())
    }
}

async fn run(cli: Cli) -> Result<()> {
    match &cli.command {
        Command::Init { force } => {
            let path = cli
                .config
                .clone()
                .or_else(default_config_path)
                .context("could not determine config path (set --config or HOME)")?;
            if path.exists() && !force {
                anyhow::bail!(
                    "{} already exists; pass --force to overwrite",
                    path.display()
                );
            }
            let snap = hw::probe().context("probing hardware")?;
            let cfg = core_init::config_for(&snap);
            core_init::write_config(&cfg, &path).context("writing config")?;
            println!("wrote {}", path.display());
            println!(
                "  profile: {:?}, ram: {} GB, vram: {} GB, gpu: {:?}",
                cfg.model.profile,
                snap.ram_gb,
                snap.vram_gb.unwrap_or(0),
                snap.gpu_kind,
            );
        }
        Command::Do {
            task,
            allow_shell,
            allow_network,
            allow_pr_write,
            allow_dangerous_git,
            no_memory,
            sandbox,
            full_pipeline,
            tui,
            quiet,
            repo,
        } => {
            cmd_do(
                &cli,
                task,
                *allow_shell,
                *allow_network,
                *allow_pr_write,
                *allow_dangerous_git,
                *no_memory,
                sandbox.as_deref(),
                *full_pipeline,
                *tui,
                *quiet,
                repo.clone(),
            )
            .await?;
        }
        Command::Selftest { keep } => {
            cmd_selftest(*keep).await?;
        }
        Command::Replay {
            run_id,
            repo,
            quiet,
        } => {
            cmd_replay(&cli, run_id, repo.clone(), *quiet).await?;
        }
        Command::Resume {
            run_id,
            at,
            repo,
            quiet,
            allow_shell,
            allow_network,
            allow_pr_write,
            allow_dangerous_git,
            no_memory,
        } => {
            cmd_resume_or_fork(
                &cli,
                run_id,
                *at,
                repo.clone(),
                *quiet,
                *allow_shell,
                *allow_network,
                *allow_pr_write,
                *allow_dangerous_git,
                *no_memory,
                "resume",
            )
            .await?;
        }
        Command::Fork {
            run_id,
            at,
            repo,
            quiet,
            allow_shell,
            allow_network,
            allow_pr_write,
            allow_dangerous_git,
            no_memory,
        } => {
            cmd_resume_or_fork(
                &cli,
                run_id,
                Some(*at),
                repo.clone(),
                *quiet,
                *allow_shell,
                *allow_network,
                *allow_pr_write,
                *allow_dangerous_git,
                *no_memory,
                "fork",
            )
            .await?;
        }
        Command::Memory(sub) => {
            cmd_memory(&cli, sub).await?;
        }
        Command::Config(ConfigCmd::Show) => {
            let cfg = load_config(&cli)?;
            let toml = cfg
                .to_toml_string()
                .context("serializing effective config")?;
            print!("{toml}");
            println!();
            println!("# tools registered with `forge do`:");
            for id in DEFAULT_ENABLED_TOOLS {
                println!("#   - {id}");
            }
            println!("# tools forbidden in M0 (never registered):");
            for id in forge_tools::M0_FORBIDDEN_TOOLS {
                println!("#   - {id}");
            }
        }
    }
    Ok(())
}

#[tokio::main]
async fn main() -> ExitCode {
    tracing_subscriber::fmt()
        .with_env_filter(
            tracing_subscriber::EnvFilter::try_from_default_env()
                .unwrap_or_else(|_| tracing_subscriber::EnvFilter::new("info")),
        )
        .with_writer(std::io::stderr)
        .init();

    let cli = Cli::parse();
    match run(cli).await {
        Ok(()) => ExitCode::SUCCESS,
        Err(err) => {
            eprintln!("error: {err:#}");
            ExitCode::from(1)
        }
    }
}

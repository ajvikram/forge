//! `forge` — Forge agent harness CLI (M0).

use std::path::PathBuf;
use std::process::ExitCode;
use std::sync::Arc;

use anyhow::{Context, Result};
use clap::{Args, Parser, Subcommand, ValueEnum};
use forge_core::{
    checkpoint::{load_checkpoint, restore_files},
    hw, init as core_init,
    replay::{read_transcript_events, scripted_from_events},
    run::{ExitReason, RunInputs},
    run_task, Compactor, QuietRenderer, Renderer, StdoutRenderer, ToolRouter,
};
use forge_llm::{ChatResponse, Client, OllamaClient, ScriptedClient, ToolCall, Usage};
use forge_pe::{
    policies::{NetworkBoundaryPolicy, ShellAllowlistPolicy, SyntaxOnDiskPolicy, TestFirstPolicy},
    PolicyEngine,
};
use forge_store::{MemoTool, SqliteCache, SqliteStore, ToolCache};
use forge_tools::{
    code::CodeOutline,
    fs::{FsGrep, FsList, FsRead, FsWrite},
    is_forbidden_in_m0,
    lint::LintRun,
    shell::ShellExec,
    test::TestRun,
    web::{WebFetch, WebSearch},
    DEFAULT_ENABLED_TOOLS, NETWORK_TOOL_IDS as TOOLS_NETWORK_IDS,
};
use forge_types::{Config, ConfigOverrides, ModelProfile};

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
    },
    /// Debug helpers (not stable; subject to change).
    #[command(subcommand)]
    Config(ConfigCmd),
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

/// Build the tool router. Every registered tool must appear in
/// `DEFAULT_ENABLED_TOOLS`; `is_forbidden_in_m0` is asserted as a sanity
/// check so a future refactor can't silently register a web tool.
///
/// When `cache` is `Some`, every tool is wrapped in `MemoTool`. Tools that
/// override `Tool::cache_key` to return `Some` use the cache; others
/// (`fs.write`, `shell.exec`, `fs.grep`) short-circuit through to the
/// underlying tool with no overhead.
fn build_router(
    allow_shell: bool,
    allow_network: bool,
    cache: Option<Arc<dyn ToolCache>>,
) -> ToolRouter {
    let mut r = ToolRouter::new();
    let mut tools: Vec<(&str, Arc<dyn forge_tools::Tool>)> = vec![
        ("fs.read", Arc::new(FsRead)),
        ("fs.write", Arc::new(FsWrite)),
        ("fs.list", Arc::new(FsList)),
        ("fs.grep", Arc::new(FsGrep)),
        ("code.outline", Arc::new(CodeOutline)),
        ("test.run", Arc::new(TestRun)),
        ("lint.run", Arc::new(LintRun)),
        (
            "shell.exec",
            Arc::new(if allow_shell {
                ShellExec::allowing_arbitrary()
            } else {
                ShellExec::default()
            }),
        ),
    ];
    if allow_network {
        tools.push(("web.search", Arc::new(WebSearch::default())));
        tools.push(("web.fetch", Arc::new(WebFetch::default())));
    }
    for (id, tool) in tools {
        debug_assert!(
            !is_forbidden_in_m0(id),
            "tried to register forbidden tool: {id}"
        );
        // Opt-in network tools (web.*) only get registered when
        // allow_network is on; not in the default catalog. Everything
        // else must be on DEFAULT_ENABLED_TOOLS.
        debug_assert!(
            NETWORK_TOOL_IDS.contains(&id) || DEFAULT_ENABLED_TOOLS.contains(&id),
            "{id} not on DEFAULT_ENABLED_TOOLS"
        );
        let registered: Arc<dyn forge_tools::Tool> = match cache {
            Some(ref c) => Arc::new(MemoTool::new(tool, c.clone())),
            None => tool,
        };
        r.register(registered);
    }
    r
}

/// Build the default M2 policy engine: PE1 (syntax on disk) + PE2 (test-
/// first, window=3) + PE3 (shell allowlist) + PE4 (network boundary).
/// `network_tool_ids` is the list of tools currently registered that
/// require network — keep it in sync with `build_router` when network
/// tools land.
fn default_policy_engine(network_tool_ids: &'static [&'static str]) -> Arc<PolicyEngine> {
    let mut pe = PolicyEngine::new();
    pe.register(Arc::new(SyntaxOnDiskPolicy));
    pe.register(Arc::new(TestFirstPolicy::new(3)));
    pe.register(Arc::new(ShellAllowlistPolicy::default_m0()));
    pe.register(Arc::new(NetworkBoundaryPolicy::new(network_tool_ids)));
    Arc::new(pe)
}

/// Tools registered through `build_router` that require network. Shared
/// with PE4 so the runtime gate and the registration list can't drift.
const NETWORK_TOOL_IDS: &[&str] = TOOLS_NETWORK_IDS;

/// Open (or create) `<repo>/.forge/memory.db` and return a `ToolCache` over
/// it. Failures bubble up — the agent will only run when its memory layer
/// works.
fn open_repo_cache(repo_root: &std::path::Path) -> Result<Arc<dyn ToolCache>> {
    let dir = repo_root.join(".forge");
    std::fs::create_dir_all(&dir).context("creating .forge dir")?;
    let store = Arc::new(SqliteStore::open(dir.join("memory.db")).context("opening memory.db")?);
    Ok(Arc::new(SqliteCache::new(store)))
}

async fn cmd_do(
    cli: &Cli,
    task: &str,
    allow_shell: bool,
    allow_network: bool,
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
    let client: Arc<dyn Client> = Arc::new(
        OllamaClient::new(cfg.model.backend_url.clone()).context("building Ollama client")?,
    );
    let cache = open_repo_cache(&repo_root)?;
    let router = Arc::new(build_router(allow_shell, allow_network, Some(cache)));
    let renderer: Arc<dyn Renderer> = if quiet {
        Arc::new(QuietRenderer)
    } else {
        Arc::new(StdoutRenderer::new())
    };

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
        policy_engine: Some(default_policy_engine(NETWORK_TOOL_IDS)),
        allow_shell,
        allow_network,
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
async fn cmd_resume_or_fork(
    cli: &Cli,
    run_id: &str,
    at: Option<u32>,
    repo: Option<PathBuf>,
    quiet: bool,
    allow_shell: bool,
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
    let client: Arc<dyn Client> = Arc::new(
        OllamaClient::new(cfg.model.backend_url.clone()).context("building Ollama client")?,
    );
    let cache = open_repo_cache(&repo_root)?;
    // Resume/Fork don't expose --allow-network yet; hardcode off until
    // we have a use case for resuming with new privileges.
    let router = Arc::new(build_router(allow_shell, false, Some(cache)));
    let renderer: Arc<dyn Renderer> = if quiet {
        Arc::new(QuietRenderer)
    } else {
        Arc::new(StdoutRenderer::new())
    };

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
        policy_engine: Some(default_policy_engine(NETWORK_TOOL_IDS)),
        allow_shell,
        allow_network: false,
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
    let router = Arc::new(build_router(false, false, Some(cache)));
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
        policy_engine: Some(default_policy_engine(NETWORK_TOOL_IDS)),
        allow_shell: false,
        allow_network: false,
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

/// `forge selftest`: spin up a temp repo, drive `run_task` with a scripted
/// LLM that asks for `fs.read` → `fs.write` → DONE, then verify the file
/// was written and the transcript captures every event kind.
async fn cmd_selftest(keep: bool) -> Result<()> {
    let dir = tempfile::tempdir().context("creating selftest tempdir")?;
    let repo = dir.path().to_path_buf();
    std::fs::create_dir_all(repo.join("src")).context("creating src/")?;
    std::fs::write(repo.join("src/lib.rs"), b"// placeholder\n").context("writing seed lib.rs")?;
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
        // 6) DONE
        ChatResponse {
            content: "Added greet(). DONE".into(),
            tool_calls: vec![],
            usage: Usage::default(),
        },
    ]));
    // In-memory store + cache so we can inspect hit/miss stats locally.
    let store = Arc::new(SqliteStore::in_memory().context("opening in-memory store")?);
    let cache: Arc<dyn ToolCache> = Arc::new(SqliteCache::new(store));
    let router = Arc::new(build_router(false, false, Some(cache.clone())));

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
        policy_engine: Some(default_policy_engine(NETWORK_TOOL_IDS)),
        allow_shell: false,
        allow_network: false,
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
    if outcome.tool_calls != 5 {
        failures.push(format!("expected 5 tool calls, got {}", outcome.tool_calls));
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
            quiet,
            repo,
        } => {
            cmd_do(
                &cli,
                task,
                *allow_shell,
                *allow_network,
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
        } => {
            cmd_resume_or_fork(
                &cli,
                run_id,
                *at,
                repo.clone(),
                *quiet,
                *allow_shell,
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
        } => {
            cmd_resume_or_fork(
                &cli,
                run_id,
                Some(*at),
                repo.clone(),
                *quiet,
                *allow_shell,
                "fork",
            )
            .await?;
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

# Forge — M0 Implementation Plan

> Two-week skeleton phase. Build the bones of the harness so M1's test-enforcement work has something to plug into.

**Status:** Draft v0.1 — 2026-05-22
**Predecessor:** [SPEC.md](SPEC.md) §14 M0
**Successor:** M1 plan (drafted at end of M0)

---

## 1. Goal & Exit Criterion

### 1.1 Goal
Stand up a working Rust workspace with a single-agent loop that can talk to a local Ollama model, dispatch FS + shell tool calls, and produce a transcript. No test enforcement, no real Spec/Architect/Verify logic — just the skeleton everything else hangs from.

### 1.2 Exit criterion (M0 done)
On a workstation with Ollama running Qwen2.5-Coder-32B:

```
$ forge do "add a function called `greet` that returns 'hello, world' in src/lib.rs"
```

…runs end-to-end, produces a diff that the user can `git diff` and visually confirm, and writes a complete transcript to `.forge/runs/<ts>/`. **No correctness guarantees yet** — the agent might do the wrong thing. We just need the loop to *complete*.

### 1.3 Explicit non-goals for M0
- ❌ Policy Enforcer (PE1–PE4) — M1.
- ❌ Test/lint adapters — M1.
- ❌ Containers, browser, search — M2.
- ❌ TUI — plain stdout for M0; `ratatui` lands in M1.
- ❌ Polish, config flexibility beyond defaults — later.
- ❌ Cross-platform packaging — `cargo install` works, that's enough.

---

## 2. Crate Layout

```
forge/
├── Cargo.toml                  # workspace root
├── rust-toolchain.toml         # pin to stable
├── .github/workflows/ci.yml
├── crates/
│   ├── forge-cli/              # bin: CLI entry, argparse, top-level command dispatch
│   ├── forge-core/             # lib: agent loop, mode engine, tool router
│   ├── forge-llm/              # lib: LLM client trait + Ollama impl
│   ├── forge-tools/            # lib: tool trait + builtin tools (fs, shell)
│   └── forge-types/            # lib: shared types (Ctx, ToolId, errors, schemas)
├── tests/                      # workspace integration tests
└── examples/
    └── toy-repo/               # fixture for M0 exit-criterion test
```

### 2.1 Why this split

| Crate | Responsibility | Depends on |
|-------|----------------|------------|
| `forge-types` | Errors, IDs, config structs, JSON schemas. **No logic.** | (nothing internal) |
| `forge-llm` | LLM client abstraction + Ollama HTTP impl | `forge-types` |
| `forge-tools` | `Tool` trait + builtin tools | `forge-types` |
| `forge-core` | Agent loop, mode engine, tool router | `forge-types`, `forge-llm`, `forge-tools` |
| `forge-cli` | argparse, command dispatch, top-level error rendering | all of the above |

Keeping `forge-types` separate avoids circular deps later when `forge-tools` and `forge-llm` both need to share a `Ctx` or error type.

### 2.2 Key dependencies (Cargo.toml)
- `clap` (derive) — CLI
- `tokio` (rt-multi-thread, macros) — async runtime
- `reqwest` (json, stream) — HTTP to Ollama
- `serde`, `serde_json`, `toml` — serialization
- `anyhow` (binaries), `thiserror` (libs) — errors
- `tracing`, `tracing-subscriber` — structured logs
- `async-trait` — trait objects with async methods
- `schemars` — derive JSON schemas for tool args
- `chrono` — timestamps for run IDs
- `which` — locate `ripgrep`, `ollama` binaries
- `tempfile` — sandboxed workspaces in tests

---

## 3. Ticket Backlog (M0 — 15 tickets)

Each ticket has: ID, title, description, acceptance criteria, size (S/M/L), depends-on.

### Foundation

#### T1 — Workspace scaffolding + CI [S]
- Init Cargo workspace with the 5 crates above.
- `rust-toolchain.toml` pinning stable + clippy + rustfmt.
- `.github/workflows/ci.yml`: `cargo fmt --check`, `cargo clippy -- -D warnings`, `cargo test`.
- README with one-line description and "M0 in progress" badge.
- **Acceptance:** `cargo build --workspace` passes; CI green on a no-op PR.
- **Depends on:** —

#### T2 — CLI skeleton [S]
- `clap` derive setup in `forge-cli`.
- Subcommands: `init`, `do <task>`, `--version`, `--help`.
- All subcommands print a placeholder; no logic yet.
- **Acceptance:** `forge --help` lists subcommands; `forge do "x"` prints a placeholder.
- **Depends on:** T1

#### T3 — Config loading [M]
- TOML parser in `forge-types::config`.
- Layered load: built-in defaults → `~/.forge/config.toml` (if present) → CLI overrides.
- Only fields needed for M0: `model.profile`, `model.override`, `model.backend_url`, `budgets.*`.
- Validation: refuse unknown top-level keys.
- **Acceptance:** Unit tests for layering precedence; `forge config show` (debug subcommand) renders the merged config.
- **Depends on:** T1

#### T4 — Hardware probe + model profiles [M]
- `forge-core::hw::probe()` returns a `HwSnapshot { ram_gb, vram_gb, platform, gpu_kind }`.
- macOS: `sysctl hw.memsize` + `system_profiler SPDisplaysDataType` (parse Metal device info).
- Linux: `/proc/meminfo` + `nvidia-smi -q -x` (XML) if present, else `lspci` for GPU detection.
- Pick profile: `laptop-cpu` / `laptop-gpu` / `workstation` / `server` per SPEC §7.5.
- `forge init` writes `~/.forge/config.toml` with the detected profile.
- **Acceptance:** Probe works on at least one macOS dev machine and one Linux machine. Snapshot tests for parser output on captured fixtures.
- **Depends on:** T3

### LLM client

#### T5 — Ollama HTTP client (non-streaming) [M]
- `forge-llm::Client` trait: `async fn complete(&self, req: ChatRequest) -> Result<ChatResponse>`.
- `OllamaClient` impl using `reqwest`, hitting `POST /api/chat`.
- ChatRequest carries: model name, messages, optional tool schemas, temperature, seed.
- ChatResponse carries: assistant content, optional tool calls, token usage.
- **Acceptance:** Integration test against a live Ollama (skipped if not running) sends "hello" and gets a response. Unit tests against mocked responses.
- **Depends on:** T1

#### T6 — Ollama streaming + tool-call parsing [L]
- Extend `Client` trait with `async fn stream(&self, req: ChatRequest) -> Result<impl Stream<Item = ChatChunk>>`.
- Parse Ollama's NDJSON stream into `ChatChunk { delta_content, delta_tool_calls, done }`.
- Tool-call shim: handle Qwen-style and Llama-style tool-call formats; convert to internal `ToolCall { id, name, args: Value }`.
- **Acceptance:** Streaming test against live Ollama prints token-by-token to stdout. Tool-call test using a hardcoded "call this tool" prompt round-trips a `ToolCall`.
- **Depends on:** T5

### Tool layer

#### T7 — Tool trait + router + permission stub [M]
- `forge-tools::Tool` trait per SPEC §8 (`id`, `description`, `schema`, `permissions`, `invoke`).
- `forge-core::ToolRouter`: holds a `HashMap<ToolId, Box<dyn Tool>>`; dispatches by id; returns structured error if disabled.
- Permission stub: for M0, every tool is enabled. Real permission gate lands in M1.
- `schemars` integration: each tool exposes its JSON schema for the LLM.
- **Acceptance:** Unit tests: router dispatches to mock tool, returns "tool not found" for unknown id, returns "tool disabled" when manually disabled.
- **Depends on:** T1

#### T8 — FS tool [M]
- Tools: `fs.read(path)`, `fs.write(path, content)`, `fs.list(path)`, `fs.grep(pattern, path?)`.
- All paths canonicalized and checked against `repo_root` — reject traversal.
- `fs.grep` shells out to `ripgrep` (`which::which("rg")`); fail with clear message if absent.
- `fs.write` for M0 has no test-first invariant (that's PE1, M1) — just write.
- **Acceptance:** Unit tests per operation; symlink traversal test rejects; missing-rg test produces actionable error.
- **Depends on:** T7

#### T9 — Shell tool [M]
- `shell.exec(cmd, args, cwd?, timeout_s?)`.
- Allowlist for M0: just `cargo`, `ls`, `pwd`, `git`, `cat`, `echo`. Arbitrary shell requires `--allow-shell` CLI flag.
- Wall-clock timeout default 60s, hard ceiling 300s.
- Output truncated to 10 KB; full output saved to transcript.
- Captures stdout + stderr + exit code.
- **Acceptance:** Tests: allowlist enforcement, timeout, truncation, exit code propagation.
- **Depends on:** T7

### Loop + glue

#### T10 — Mode engine [M]
- `forge-core::Mode` per SPEC §7.1 — name, prompt template, allowed tools, exit conditions.
- `ModeMachine` holds current mode, transitions, logs transitions.
- For M0, exit conditions are stubs: `MaxIterations(n)` and `UserApproved(label)`.
- **Acceptance:** Unit tests for transitions; bogus transitions rejected.
- **Depends on:** T1

#### T11 — Stub modes [M]
- Hardcode four modes with placeholder prompts: Spec, Architect, Impl, Verify.
- For M0, the agent loop only enters Impl mode (Spec/Architect/Verify are wired but skipped unless `--full-pipeline` is passed).
- Impl prompt: "You are a coding agent. Tools available: …. Task: {task}. Use tools to complete it. Reply DONE when finished."
- **Acceptance:** `forge do "x"` enters Impl mode and stays there until the agent emits DONE or `MaxIterations` hits.
- **Depends on:** T10

#### T12 — Agent loop driver [L]
- The main loop in `forge-core::run_task`:
  1. Build ChatRequest with system prompt (from mode) + task.
  2. Stream from LLM.
  3. Parse tool calls; dispatch via ToolRouter; append tool results to messages.
  4. Re-prompt until: DONE marker / max iterations / fatal error.
- Budget enforcement: `max_tool_calls_per_task`, `max_wallclock_minutes`, `max_tokens_per_task` (from config).
- Graceful cancel on Ctrl-C: drains current LLM stream, writes partial transcript, exits.
- **Acceptance:** End-to-end test against live Ollama on a fixture task; budget tests with low limits.
- **Depends on:** T6, T7, T11

#### T13 — Transcript logging [M]
- Per-run directory: `.forge/runs/<ISO-timestamp>-<random6>/`
- Files written:
  - `task.txt` — original task
  - `config.toml` — effective config used
  - `transcript.jsonl` — one event per line: `{ts, kind, payload}`. Event kinds: `mode_enter`, `mode_exit`, `llm_request`, `llm_response`, `tool_call`, `tool_result`, `error`, `done`.
  - `diff.patch` — `git diff` of repo at run start vs. end (if repo is a git repo).
- Crash safety: flush after each event.
- **Acceptance:** A completed run produces a valid jsonl; replay would be possible (replay itself is M1).
- **Depends on:** T12

#### T14 — Plain stdout renderer [S]
- For M0, no TUI. Just structured stdout: mode banners, tool-call summaries, streamed assistant text.
- Color via `nu-ansi-term` or similar; respect `NO_COLOR` env var.
- `--quiet` flag suppresses everything except final diff path.
- **Acceptance:** Visual review; snapshot test of plain output (color-stripped) on a fixture run.
- **Depends on:** T12

### Dogfood

#### T15 — Exit-criterion dogfood [M]
- Fixture: `examples/toy-repo/` — a minimal Rust crate with `src/lib.rs` containing a comment placeholder.
- Manual test script `scripts/m0-dogfood.sh`:
  1. `cargo install --path crates/forge-cli`
  2. Verify Ollama is running with the configured model
  3. `cd examples/toy-repo && forge do "add a function called greet that returns 'hello, world' in src/lib.rs"`
  4. `cargo test` — should compile (no test required to pass)
  5. Inspect transcript — must contain `mode_enter Impl`, ≥1 `tool_call fs.read`, ≥1 `tool_call fs.write`, `done`.
- Documented expected outcomes + known-failure modes in `M0-DOGFOOD.md` (created as part of this ticket).
- **Acceptance:** Three consecutive successful runs (with different seeds) on the maintainer's workstation. Two known-flaky-but-acceptable failure modes documented.
- **Depends on:** T13, T14

---

## 4. Dependency Graph

```
T1 ──┬─► T2
     ├─► T3 ──► T4
     ├─► T5 ──► T6 ──┐
     ├─► T7 ──┬─► T8 │
     │        └─► T9 │
     └─► T10 ──► T11 │
                  │  │
                  ▼  ▼
                  T12 ──┬─► T13 ──┐
                        └─► T14 ──┴─► T15
```

Critical path: **T1 → T5 → T6 → T12 → T13 → T15** (≈ 8 ticket-equivalents serial; the rest run in parallel).

---

## 5. Week-by-Week Schedule

Assuming **2 engineers** on M0; solo would add ~1 week.

### Week 1 — Skeleton & wiring

| Day | Eng A | Eng B |
|-----|-------|-------|
| Mon | T1 (workspace + CI) | (waits for T1) |
| Tue | T2 (CLI) | T3 (config) |
| Wed | T4 (hw probe) | T5 (Ollama non-streaming) |
| Thu | T7 (tool trait + router) | T6 (Ollama streaming) |
| Fri | T8 (FS tool) | T9 (shell tool) |

**End of week 1:** Tools work in isolation; LLM client works in isolation; nothing is wired together yet. Daily 10-min sync.

### Week 2 — Loop, transcript, dogfood

| Day | Eng A | Eng B |
|-----|-------|-------|
| Mon | T10 (mode engine) | T11 (stub modes) — depends on T10 mid-day |
| Tue | T12 (agent loop) — pair on this | T12 cont. |
| Wed | T13 (transcript) | T14 (stdout renderer) |
| Thu | T15 (dogfood) — pair | T15 cont. |
| Fri | Buffer: fix dogfood issues, write M1 plan | M1 plan, retro |

**End of week 2:** Exit criterion met. M1 plan drafted.

---

## 6. Dev Environment Setup

Documented in `CONTRIBUTING.md` (ticket-attached to T1):

```bash
# 1. Rust
curl --proto '=https' --tlsv1.2 -sSf https://sh.rustup.rs | sh

# 2. Ollama (one-time, dev machine)
brew install ollama          # macOS
# or curl -fsSL https://ollama.com/install.sh | sh  on Linux
ollama serve &
ollama pull qwen2.5-coder:32b-instruct-q5_K_M   # ~22 GB

# 3. Ripgrep
brew install ripgrep         # macOS
# apt install ripgrep        # Linux

# 4. Build
git clone <repo>
cd forge
cargo build --workspace
cargo test --workspace
```

Pre-commit (manual for M0; `pre-commit` framework later):
```bash
cargo fmt --check && cargo clippy --workspace -- -D warnings && cargo test --workspace
```

---

## 7. Risks Specific to M0

| # | Risk | Mitigation |
|---|------|------------|
| M0-R1 | Ollama tool-call format is model-specific; Qwen and Llama differ | T6 includes a shim layer; test against both Qwen2.5-Coder and Llama3.1 in CI (with small models for speed) |
| M0-R2 | 32B model too slow on dev machines to iterate on the loop | Develop against `qwen2.5-coder:7b` locally; switch to 32B for dogfood only |
| M0-R3 | Streaming + tool-call interleaving has races | Pair on T6 + T12; capture failing transcripts as regression fixtures |
| M0-R4 | macOS GPU detection is fiddly via `system_profiler` | Fallback: assume Apple Silicon = unified memory, use total RAM × 0.75 as available "VRAM" |
| M0-R5 | `cargo install` from a workspace path has rough edges | Acceptable for M0; proper packaging is M4 |

---

## 8. M0-Only Open Questions

- **M0-OQ1** — Which Qwen2.5-Coder variant for the workstation profile default? `32b-instruct-q5_K_M` (best balance) or `32b-instruct-q4_K_M` (smaller, faster)? **Lean q5_K_M** — measure on Day 5.
- **M0-OQ2** — Do we ship a `forge models pull` wrapper around Ollama in M0, or wait for M1? **Wait.** `ollama pull` directly is fine.
- **M0-OQ3** — Tracing output: pretty (dev) or JSON (machine)? **Pretty for terminal, JSON to `.forge/runs/<id>/log.jsonl` simultaneously.**

---

## 9. Definition of Done

M0 is done when:
- ✅ All 15 tickets closed.
- ✅ Exit criterion script (`scripts/m0-dogfood.sh`) runs green on workstation tier 3 times in a row.
- ✅ CI green on `main`.
- ✅ M1 plan drafted (next document).
- ✅ Brief demo recorded (asciinema or screen capture).

---

## 10. After M0

The first thing M1 should do is **add the Policy Enforcer** (SPEC §7.3, PE1–PE4). Everything else in M1 (Spec mode, Architect mode, Python/Go test adapters, real prompts) leans on it. Don't start M1 work in any other order.

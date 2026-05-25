# Forge — User Guide

A practical, command-by-command reference. Pairs with [README.md](README.md)
for the architectural overview.

## Contents

1. [Installation](#installation)
2. [First run](#first-run)
3. [`forge do` — drive a task](#forge-do)
4. [Output modes](#output-modes)
5. [Model selection](#model-selection)
6. [Full pipeline mode](#full-pipeline-mode)
7. [Tool catalog](#tool-catalog)
8. [Permissions & flags](#permissions--flags)
9. [`forge memory` — episodic recall](#forge-memory)
10. [`forge resume` / `forge fork`](#resume-fork)
11. [`forge replay` — deterministic re-runs](#forge-replay)
12. [`forge selftest` — offline smoke](#forge-selftest)
13. [`forge config show` — audit surface](#forge-config-show)
14. [Configuration file](#configuration-file)
15. [OpenAI-compatible backends](#openai-compatible-backends)
16. [Environment variables](#environment-variables)
17. [Transcripts & checkpoints](#transcripts)
18. [MCP servers](#mcp-servers)
19. [Troubleshooting](#troubleshooting)

---

## Installation

```bash
# Prereqs (macOS):
brew install ollama ripgrep
ollama serve &
ollama pull qwen2.5-coder:32b-instruct-q5_K_M    # primary model (~22 GB)
ollama pull nomic-embed-text                     # embeddings for memory + code.search

# Smaller / faster models (good for iteration):
ollama pull gemma4:latest                        # ~12 GB, fast on Apple Silicon
ollama pull granite4.1:8b                        # ~5 GB, good tool use

# Linux:
# curl -fsSL https://ollama.com/install.sh | sh
# apt install ripgrep    (Debian/Ubuntu)

# Forge itself:
git clone <repo> forge && cd forge
cargo install --path crates/forge-cli

# Verify:
forge --version
forge selftest
```

`cargo install` puts the binary at `~/.cargo/bin/forge`. Make sure that's on
your `PATH`.

Optional for browser tools (`browser.navigate`, `browser.content`): a
Chromium-family browser (`google-chrome`, `chromium`, etc.) on your PATH or
in the standard macOS `/Applications` location.

---

## First run

```bash
forge init                # writes ~/.forge/config.toml from a hardware probe
cd path/to/your/repo
forge do "add a function called greet that returns 'hello, world' in src/lib.rs"
```

`forge init` detects RAM/GPU and picks a profile (`laptop-cpu`, `laptop-gpu`,
`workstation`, `server`). Edit `~/.forge/config.toml` to override the model or
backend URL.

For a new Rust project, run `cargo init` first — starting from an empty
directory can cause the agent to loop on `Cargo.toml` with some models.

---

<a id="forge-do"></a>
## `forge do` — drive a task

```
forge do "<task>" [--repo PATH]
                  [--allow-shell] [--allow-network]
                  [--no-memory] [--sandbox IMAGE]
                  [--full-pipeline] [--tui] [--quiet]
                  [--model-profile PROFILE]
                  [--model-override NAME]
                  [--model-backend-url URL]
                  [--config PATH]
```

**Required:** a natural-language task. Quote it.

**Behavior:** spins up the agent loop. By default the run enters **Impl** mode
directly. With `--full-pipeline`, it runs **Spec → Architect → Impl → Verify**
in sequence (see [Full pipeline mode](#full-pipeline-mode)). The loop runs
until the agent emits `DONE` (or the mode-specific marker), hits a budget, or a
policy blocks.

Exit code: `0` if `reason == done`, non-zero otherwise (`policy_violation`,
`no_progress`, `budget`, etc.).

### Examples

```bash
# Default: M0 shell allowlist, no network, episodic memory on.
forge do "wire up a /health endpoint that returns {status: ok}" --repo .

# Let the agent run anything in the shell:
forge do "set up a docker-compose for postgres + redis" --allow-shell

# Give the agent web research + browser tools:
forge do "look up the current axum 0.7 idiom for state and apply it" --allow-network

# Full four-mode pipeline for larger tasks:
forge do "build a thread-safe task queue with priority ordering" --full-pipeline

# Terminal UI instead of scrolling stdout:
forge do "add fibonacci with tests" --tui

# Use a smaller/faster model for this run only:
forge do "fix lint warnings" --model-override gemma4:latest

# Isolate every shell.exec inside a container:
forge do "run the migrations" --sandbox postgres:16-alpine

# Skip memory for this task (e.g. you don't want it indexed later):
forge do "throwaway: experiment with x" --no-memory

# Run somewhere else, quietly:
forge do "fix lint" --repo /tmp/scratch --quiet
```

---

<a id="output-modes"></a>
## Output modes

Three renderers control how progress is displayed during `forge do`:

| Mode | Flag | What you see |
|---|---|---|
| **Stdout** (default) | *(none)* | Streaming text: mode banner, tool calls with ✓/✗, durations |
| **TUI** | `--tui` | Full-screen terminal UI with three panels: assistant output (top), tool log (middle), status bar (bottom). Built with `ratatui` |
| **Quiet** | `--quiet` | Almost nothing until exit; prints the run directory at the end |

Notes:
- `--tui` and `--quiet` are mutually exclusive; `--quiet` wins if both are set.
- `--tui` is only wired to `forge do`. `resume`, `fork`, and `replay` use
  stdout or quiet.
- If the TUI fails to initialize (e.g. not a real terminal), Forge falls
  back to stdout automatically.

---

<a id="model-selection"></a>
## Model selection

### Hardware profiles

`forge init` picks a default model based on your machine:

| Profile | Default model |
|---|---|
| `laptop-cpu` | `qwen2.5-coder:7b-instruct-q4_K_M` |
| `laptop-gpu` | `qwen2.5-coder:14b-instruct-q5_K_M` |
| `workstation` | `qwen2.5-coder:32b-instruct-q5_K_M` |
| `server` | `deepseek-coder-v2:instruct` |

Override in `~/.forge/config.toml` with `model.override`, or per-run with
`--model-override`.

### Practical recommendations

| Model | Size | Best for |
|---|---|---|
| `qwen2.5-coder:32b-instruct-q5_K_M` | ~22 GB | Complex multi-file tasks, highest reliability |
| `gemma4:latest` | ~12 GB | Fast iteration on Apple Silicon; good for single-file Rust tasks |
| `granite4.1:8b` | ~5 GB | Very fast; uses `code.search` well; struggles with large rewrites (>150 lines) |
| `qwen2.5-coder:7b-instruct-q4_K_M` | ~5 GB | Quick smoke tests on CPU-only machines |

Tips for smaller models:
- Be explicit: "write the entire file in a single `fs.write` call".
- Start from an existing project (`cargo init` first for new Rust crates).
- For large edits, ask for one method at a time rather than rewriting a
  whole module.
- `gemma4` sometimes wraps Rust code in `r#"..."#` raw strings — the harness
  strips most of these, but occasional failures happen.

### Global CLI overrides

These flags apply to any subcommand and beat the config file:

```bash
forge do "task" --model-profile laptop-gpu
forge do "task" --model-override granite4.1:8b
forge do "task" --model-backend-url http://127.0.0.1:8080
forge do "task" --config /path/to/custom.toml
```

---

<a id="full-pipeline-mode"></a>
## Full pipeline mode

Pass `--full-pipeline` to run all four modes in order instead of jumping
straight to Impl:

```
Spec → Architect → Impl → Verify
```

| Mode | Purpose | Can write code? | Exit marker |
|---|---|---|---|
| **Spec** | Draft a numbered spec (2–6 items) grounded in existing code | No | `SPEC_OK` |
| **Architect** | Implementation plan: files, functions, tests | No | `ARCH_OK` |
| **Impl** | Write code, run tests, fix issues | Yes | `DONE` |
| **Verify** | Independently re-run tests/lints, spot-check files | No (read-only) | `VERIFIED` |

Each mode has its own tool allowlist and iteration budget. Spec and Architect
can only read (`fs.read`, `fs.list`, `fs.grep`, `code.outline`,
`code.search`). Verify can run tests and lints but cannot call `fs.write`.

Use the full pipeline for larger, multi-file tasks where planning helps. For
simple "add a function + test" jobs, the default Impl-only path is faster.

Example:

```bash
forge do "build a generic key-value store with Store trait and InMemoryStore" \
  --full-pipeline --model-override gemma4:latest
```

---

<a id="tool-catalog"></a>
## Tool catalog

Tools registered by default (always available unless a mode restricts them):

| Tool | Description |
|---|---|
| `fs.read` | Read a UTF-8 text file inside the repo |
| `fs.write` | Write or overwrite a file. Syntax fuse rejects broken Rust/Python/JS/TS/Go/Java before touching disk |
| `fs.patch` | Search-and-replace edits. `old` must match exactly once; use for small edits to large files |
| `fs.list` | List directory entries |
| `fs.grep` | Ripgrep-based search inside the repo |
| `code.outline` | Structural summary (functions, structs, classes) via tree-sitter. Languages: Rust, Python, JavaScript, TypeScript, TSX, Go, Java |
| `code.search` | Semantic code search over the repo using embeddings. Requires Ollama embedder (`nomic-embed-text`). Indexed per session |
| `test.run` | Run project tests. Detects: Cargo/nextest, pytest, `go test`, Maven, Gradle |
| `lint.run` | Run linters (clippy/fmt, ruff, gofmt/golangci-lint). Optional `fix: true` |
| `shell.exec` | Run a shell command. Default allowlist: `cargo`, `ls`, `pwd`, `git`, `cat`, `echo` |

Tools that require `--allow-network`:

| Tool | Description |
|---|---|
| `web.search` | DuckDuckGo HTML search. Results are cache-key'd by query + time bucket |
| `web.fetch` | HTTP GET, HTML→text extraction. Cache-key'd by URL + time bucket |
| `browser.navigate` | Launch headless Chromium/Chrome and navigate to a URL |
| `browser.content` | Extract page content from the current browser session |

MCP tools (when configured in `~/.forge/config.toml`):

| Tool pattern | Description |
|---|---|
| `mcp.<server>.<name>` | Any tool discovered from an MCP server at startup. Requires `--allow-network` |

### Caching

Read-only tools (`fs.read`, `fs.list`, `fs.grep`, `code.outline`, `web.search`,
`web.fetch`) use content-addressed cache keys. Repeated reads of unchanged
files return instantly from `.forge/memory.db`. Test results are cached by
workspace fingerprint.

### Parallel dispatch

When the model emits multiple read-only tool calls in one turn, Forge executes
them concurrently. Mixed batches (reads + writes) stay sequential.

### Auto-exit

When `test.run` reports zero failures, Forge auto-exits with `reason: done`
without waiting for the model to emit `DONE`. This prevents loops where the
model keeps tweaking passing code.

---

## Permissions & flags

Forge runs **default-deny** for anything bigger than a filesystem read or a
project-typical build command. Four toggles open it up:

| Flag | What it does | What it blocks otherwise |
|---|---|---|
| `--allow-shell` | Passes `ShellExec::allowing_arbitrary()` to the router | `shell.exec` is restricted to `cargo, ls, pwd, git, cat, echo` |
| `--allow-network` | Registers `web.search`, `web.fetch`, `browser.navigate`, `browser.content`, and all MCP tools | Those tools aren't in the catalog the model sees |
| `--sandbox IMAGE` | Wraps every `shell.exec` in `docker/podman run --network=none -v repo:/work <IMAGE> <cmd>` | Commands run on the host |
| `--no-memory` | Skips episodic memory retrieval and recording; also disables `code.search` (needs embedder) | Memory and semantic search are active |

Sandbox example: `--sandbox python:3.12-slim` runs commands inside the Python
container with the repo bind-mounted at `/work`. Network is off by default
inside the sandbox.

All flags are auditable via `forge config show`.

### Runtime policies (always active)

Four policies wrap every tool dispatch:

| Policy | What it enforces |
|---|---|
| **PE1** Syntax-on-disk | Rejects syntactically invalid code on `fs.write` / `fs.patch` |
| **PE2** Test-first | Blocks ending a run if source was written but tests haven't passed within 3 iterations |
| **PE3** Shell allowlist | Blocks disallowed commands unless `--allow-shell` |
| **PE4** Network boundary | Blocks network tools unless `--allow-network` |

---

<a id="forge-memory"></a>
## `forge memory` — episodic recall

Each completed `forge do` writes one row to `.forge/memory.db` (table:
`episodes`):

```
episode {
  run_id, task, summary, embedding, embedding_model,
  files_touched, success, iterations, tool_calls,
  model, harness_version, created_at
}
```

At the start of the *next* `forge do`, the harness embeds the new task,
retrieves up to 3 episodes whose cosine similarity ≥ 0.55, and prepends
`## Past relevant work` to the system prompt.

### Commands

```bash
forge memory list [--repo PATH]
forge memory search "your free-text query" [--top N] [--repo PATH]
forge memory forget <run_id>
```

### Examples

```bash
$ forge memory list --repo .
episodes: 2
✓ [2026-05-23 23:05] 20260523T230507Z-6sfjth (5 iters, 4 tools) — add a function called `greet` that returns 'hello, world' in src/lib.rs
✓ [2026-05-23 23:03] 20260523T230132Z-y0j80g (5 iters, 4 tools) — add a function called `greet` that returns 'hello, world' in src/lib.rs

$ forge memory search "add a greet helper" --repo .
hits: 2
0.572  20260523T230507Z-6sfjth  add a function called `greet` that returns 'hello, world' in src/lib.rs
0.572  20260523T230132Z-y0j80g  add a function called `greet` that returns 'hello, world' in src/lib.rs

$ forge memory forget 20260523T230132Z-y0j80g
removed episode: 20260523T230132Z-y0j80g
```

Memory is **per-repo**. Each repo has its own `.forge/memory.db`. Copy the
repo, copy the memory.

Opt out for a single run with `--no-memory`. If Ollama is unreachable or the
embedder fails, memory is silently disabled (the run still completes).

---

<a id="resume-fork"></a>
## `forge resume` / `forge fork`

Every iteration writes a checkpoint at `<run_dir>/ck/iter-NNNN.json` (plus
`iter-NNNN.tar.zst` of any files the agent has written this run).

```bash
# Continue a run that stalled or hit a budget:
forge resume <run_id> [--at N] [--repo PATH]
                  [--allow-shell] [--allow-network] [--no-memory] [--quiet]

# Branch a run at iteration N into a fresh continuation:
forge fork <run_id> --at N [--repo PATH]
              [--allow-shell] [--allow-network] [--no-memory] [--quiet]
```

Both restore the file snapshot and re-enter the loop with the original
history, budget counters, and wall-clock anchor (so a 30-min budget you
half-used can't be reset by retrying).

Resume and fork now have parity with `forge do` for `--allow-network`,
`--allow-shell`, and `--no-memory`. MCP servers are re-started; memory and
`code.search` are available when memory is enabled.

### Example

```bash
# Original run was at 15 iters, hit MaxIterations.
$ forge resume 20260523T230507Z-6sfjth

# Resume with network enabled (e.g. the original run needed web.search):
$ forge resume 20260523T230507Z-6sfjth --allow-network

# Fork at iter 3 to try a different approach:
$ forge fork 20260523T230507Z-6sfjth --at 3
```

---

<a id="forge-replay"></a>
## `forge replay` — deterministic re-runs

`forge replay <run_id>` reads `transcript.jsonl`'s `llm_response` events,
builds a `ScriptedClient` from them, and re-drives the agent loop. The cached
tool results (from `MemoTool`) handle deterministic tool dispatch. The output
should match the original modulo timestamps + run_dir.

```bash
$ forge replay 20260523T230507Z-6sfjth
replay: run_id=20260523T230507Z-6sfjth, original reason=done, scripted responses=6
done: done
replay run dir: .forge/runs/.../20260523T232105Z-…
  original: done
  reproduced: done
```

Cheap (24 ms vs the original ~19 s). Used by CI to catch harness regressions.

---

<a id="forge-selftest"></a>
## `forge selftest` — offline smoke

Spins up a temp repo, drives `run_task` with a hand-scripted client (no
Ollama), verifies that:

- `greet()` got written
- Reason is `done`
- All canonical transcript event kinds appeared
- Cache hits show up (the scripted scenario repeats `fs.list` + `fs.read`)

```bash
$ forge selftest
forge selftest: OK
  iterations: 6, tool_calls: 5, cache hits/misses: 2/2
```

Use as a wiring check. CI runs it on every push.

`--keep` retains the temp workspace for inspection.

---

<a id="forge-config-show"></a>
## `forge config show` — audit surface

Renders the merged config + the live tool catalog:

```bash
$ forge config show
[model]
profile = "workstation"
backend = "ollama"
backend_url = "http://127.0.0.1:11434"

[budgets]
max_tool_calls_per_task = 64
max_wallclock_minutes = 30
max_tokens_per_task = 200000

# tools registered with `forge do`:
#   - fs.read, fs.list, fs.grep, fs.write, fs.patch
#   - code.outline, code.search
#   - test.run, lint.run
#   - shell.exec
```

Run with `--allow-network` to see `web.search`, `web.fetch`,
`browser.navigate`, and `browser.content` join the registered list. MCP tools
appear when configured in the config file.

---

## Configuration file

`~/.forge/config.toml` (and any path passed via `--config <PATH>`):

```toml
[model]
profile = "workstation"                 # laptop-cpu | laptop-gpu | workstation | server
backend = "ollama"                      # ollama | openai
backend_url = "http://127.0.0.1:11434"  # backend URL (Ollama by default)
# override = "qwen2.5-coder:7b"         # overrides the profile's default
# api_key = "$OPENAI_API_KEY"           # only used when backend = "openai"
                                        # literal strings also work; $-prefix
                                        # is expanded from the env at request time

[budgets]
max_tool_calls_per_task = 64
max_wallclock_minutes   = 30
max_tokens_per_task     = 200000

# MCP (Model Context Protocol) servers.
# Each entry spawns a child process and discovers its tools at startup.
# Discovered tools are registered as `mcp.<server>.<name>` and require
# --allow-network at the CLI (every MCP tool declares network=true).
#
# [[mcp.servers]]
# name = "sqlite"
# command = "uvx"
# args    = ["mcp-server-sqlite", "--db-path", "./demo.db"]
# env     = { LOG_LEVEL = "info" }
```

CLI flags override config, which overrides built-in defaults. Unknown
top-level keys cause a hard error.

---

<a id="openai-compatible-backends"></a>
## OpenAI-compatible backends

Forge can drive any backend that implements the OpenAI `/v1/chat/completions`
API instead of Ollama. Set `backend = "openai"` in the config:

```toml
[model]
backend     = "openai"
backend_url = "https://openrouter.ai/api"   # /v1/chat/completions appended automatically
override    = "qwen/qwen-2.5-coder-32b-instruct"
api_key     = "$OPENROUTER_API_KEY"
```

Works with:
- **llama.cpp** HTTP server (`backend_url = "http://127.0.0.1:8080"`)
- **vLLM**, **LM Studio**, **OpenRouter**, **Together**, **Groq**, and similar

Features supported on OpenAI backends:
- Streaming responses
- Retry with exponential backoff on transient errors
- Same tool-call shim (inline JSON extraction, token stripping)

The embedder for memory and `code.search` still uses Ollama by default
(`nomic-embed-text`). Point `FORGE_EMBED_MODEL` and ensure Ollama is running
even when the chat backend is remote.

---

## Environment variables

| Var | Purpose |
|---|---|
| `FORGE_OLLAMA_MODEL` | Overrides the chat model name for `scripts/m0-dogfood.sh` |
| `FORGE_OLLAMA_URL` | Overrides the chat backend URL (default `http://127.0.0.1:11434`) |
| `FORGE_EMBED_MODEL` | Embedder model id (default `nomic-embed-text`). When you tag the model (e.g. `:latest`), use the tagged form everywhere so `model_id` matches the stored episodes |
| `FORGE_OLLAMA_LIVE` | Set to `1` to opt into the ignored live integration tests in `cargo test` |
| `FORGE_NO_RESET` | Keep the toy-repo modifications after `m0-dogfood.sh` |
| `RUST_LOG` | Standard `tracing` filter (`debug`, `forge_core=trace`, etc.) |

---

<a id="transcripts"></a>
## Transcripts & checkpoints — what gets written

Each `forge do` produces a directory under `.forge/runs/<id>/`:

```
.forge/runs/<id>/
  task.txt              # the user task verbatim
  config.toml           # the effective config used for this run
  transcript.jsonl      # one JSON event per line (flushed per event)
  diff.patch            # `git diff HEAD` if the repo is a git repo
  ck/
    iter-0001.json      # checkpoint metadata
    iter-0001.tar.zst   # files written this run, snapshotted (cumulative)
    iter-0002.json
    iter-0002.tar.zst
    ...
```

### Transcript event kinds

| `kind` | Emitted on |
|---|---|
| `start` | Once per run, at the top. Includes `task` + `model`. |
| `mode_enter` / `mode_exit` | Each mode transition. |
| `llm_request` / `llm_response` | One pair per iteration. Response carries `content`, `tool_calls`, and token counts. |
| `tool_call` / `tool_result` | One pair per tool dispatch. Result carries the full `output` JSON + `duration_ms`. |
| `compaction` | Top of each iter when Pin+Dedup (or LLM summary) fires. |
| `policy_violation` | Any non-Allow verdict from a `Policy` (with `phase` ∈ {pre, post, final}). |
| `memory_retrieved` | When episodic memory injected a `## Past relevant work` block. |
| `memory_recorded` | When the run was persisted as a new episode. |
| `error` | The inner loop returned an error. |
| `done` | Always last. Carries the final `reason` string. |

`forge replay` reads this file. Don't hand-edit it.

### Per-repo state

```
.forge/
  config.toml             # only if you copy ~/.forge/config.toml here
  memory.db               # SQLite — tool cache + episodes
  runs/
    <run_id>/             # per-run directories (see above)
```

`.forge/` is in the default `.gitignore`; you generally don't want to commit it.

---

<a id="mcp-servers"></a>
## MCP servers

Forge extends its tool catalog with **Model Context Protocol** servers
declared in `~/.forge/config.toml`. Each server runs as a child process
and communicates over JSON-RPC 2.0 on stdin/stdout; Forge runs the MCP
handshake (`initialize` → `notifications/initialized` → `tools/list`) at
startup and registers each discovered tool as `mcp.<server>.<name>`.

### Declaring a server

```toml
[[mcp.servers]]
name    = "sqlite"
command = "uvx"
args    = ["mcp-server-sqlite", "--db-path", "./demo.db"]

[[mcp.servers]]
name    = "fs-extra"
command = "node"
args    = ["./tools/fs-extra-mcp.js"]
env     = { LOG_LEVEL = "info" }
```

### Behavior

- Every MCP tool declares `Permissions::network = true`, so you must
  pass `--allow-network` to enable them. PE4 still gates each call.
- A server that fails to start logs a warning and is skipped — the
  forge run continues with the remaining servers' tools.
- Discovered tools show up in `forge config show` under the registered
  list, alongside the built-ins.
- When the run exits, Forge drops its `McpClient` handles, which kills
  the child processes.
- MCP tools are dynamically added to each mode's allowed-tools list when
  `--allow-network` is set.

### Caveats

- MCP servers can read/write anywhere their child process has
  permission to. Only declare servers you trust.
- Per-server `permissions` blocks are not yet supported.

---

## Troubleshooting

### "agent did not reach DONE (reason: no_progress)"

The model emitted nothing useful for 3 consecutive turns. Common causes:

1. **Tool calls came back as inline JSON** instead of native `tool_calls`.
   Forge's shim handles common Qwen / Llama / Hermes / Gemma shapes and
   extracts multiple inline calls per response. Open an issue with the
   offending transcript if a new model variant breaks it.
2. **The task is too vague.** Add detail — specify file paths, function
   names, and whether to use `fs.write` vs `fs.patch`.
3. **Output too large for small models.** Models under ~14B often fail to
   wrap large code blocks (>150 lines) in valid tool calls. Break the task
   into smaller steps or use a larger model.
4. **Budgets were too tight.** Bump `max_tool_calls_per_task` or
   `max_wallclock_minutes` in the config.

The harness nudges the model twice before exiting (injects a system message
asking it to emit tool calls or `DONE`).

### Loop spins forever rewriting Cargo.toml / `<|im_start|>` shows up in the terminal

Known issue when starting from an empty directory with no existing
`Cargo.toml`. Workarounds:

- Start from a project that already has a valid `Cargo.toml` (run
  `cargo init` first).
- Drop `max_tool_calls_per_task` to a small value (e.g. `12`) so the loop
  exits as `budget` rather than running to wall-clock.
- Use a smaller model like `qwen2.5-coder:7b` or `gemma4:latest`.

The `<|im_start|>` leakage is cosmetic: parsing strips it (see
`forge-llm::shim`), but the streaming renderer prints raw chunks before
parsing.

### Model wrote tests in a second fs.write that overwrote the main code

Some models split code and tests into separate `fs.write` calls to the same
file, overwriting their own work. Fix by being explicit in the task:

```
"Rewrite src/lib.rs with ALL code and tests in a SINGLE fs.write call."
```

### fs.patch keeps failing with "old text not found"

The `old` string must match the file **exactly** (whitespace, indentation).
Small models often hallucinate approximate matches. Either:

- Switch to `fs.write` for the whole file, or
- Have the model `fs.read` the file first and copy-paste the exact `old` text.

### Auto-exit triggered but code wasn't actually written

If `test.run` is called with a filter that matches zero tests, it returns
success (0 failures) and triggers green-light auto-exit even though nothing
new was tested. Use unfiltered `test.run` when verifying new code, or check
the file contents manually.

### "policy 'PE2.test_first' blocked: …"

You wrote a source file but the loop ended before a passing `test.run`. The
default window is 3 iterations. If your project genuinely has no tests, the
policy counts an `exit_code = 0 && failed = 0` test.run (i.e. "clean
build, no tests yet") as passing — make sure your adapter actually returns
exit_code 0.

### "policy 'PE4.network_boundary' blocked: …"

A network-permission tool tried to run without `--allow-network`. Either add
the flag or rephrase the task so the model doesn't reach for it.

### Python / Go / Java projects: test.run or lint.run don't work

`test.run` auto-detects pytest, Go, Maven, and Gradle projects, but
requires the test runner to be installed (`pytest`, `go`, `mvn`, `gradle`).
For Python tasks, install pytest first:

```bash
pip install pytest
```

The agent can write correct Python code but may exit with `no_progress` if
it can't verify the tests. Use `--allow-shell` to let it run `python3 -m pytest`
directly, or verify manually after the run.

### Memory list is empty after a successful run

Either:

- `--no-memory` was set, or
- the embedder couldn't connect (Ollama down, or `FORGE_EMBED_MODEL` isn't
  pulled). Memory is best-effort; the run still completed but didn't index.

Run `forge memory list --repo .` after a known-good run to confirm. The
embedder issue is logged at WARN level — re-run with `RUST_LOG=warn` to see.

### `forge memory search` returns 0 hits

Likely an `embedding_model` mismatch. Episodes are tagged with the
embedder's `model_id`, so a query embedded with model `A` won't match
episodes embedded with model `B` (or the same model with different tagging:
`nomic-embed-text` vs `nomic-embed-text:latest`). Pass
`FORGE_EMBED_MODEL=<same tag you stored under>`.

### `cargo install` fails with "tree-sitter not found"

Make sure your toolchain is stable Rust 1.80+. The tree-sitter grammar
crates compile native parsers; if the C compiler isn't found, install Xcode
CLT (macOS) or `build-essential` (Debian/Ubuntu).

### Live dogfood is slow

The 32B model on Apple Silicon does ~20–40 tok/s, so a 5-iter task takes
~15–60 s. Use `gemma4:latest` or `granite4.1:8b` for fast iteration (less
reliable on edge cases). The harness itself isn't the bottleneck; profile with
`RUST_LOG=forge_core=debug` to confirm.

### Replay fails with a divergent transcript

Either the harness changed between the recording and now, or a tool's
output is non-deterministic (e.g. timestamps in `fs.list`). Replay records
the `harness_version` field so you can diff. If you control the change,
re-record the corpus.

### Browser tools fail with "no browser found"

Install Chrome or Chromium, or ensure it's on your PATH. On macOS, the
standard `/Applications/Google Chrome.app` location is checked automatically.

---

## Getting help

Open an issue with:

1. The exact command line you ran.
2. The `transcript.jsonl` from `.forge/runs/<id>/` (sanitize before sharing
   if your task included secrets — the transcript captures the raw model
   responses).
3. `forge --version` and the model name from your config.

That's enough to reproduce most things locally.

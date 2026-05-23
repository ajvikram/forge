# Forge — User Guide

A practical, command-by-command reference. Pairs with [README.md](README.md)
for the architectural overview.

## Contents

1. [Installation](#installation)
2. [First run](#first-run)
3. [`forge do` — drive a task](#forge-do)
4. [Permissions & flags](#permissions--flags)
5. [`forge memory` — episodic recall](#forge-memory)
6. [`forge resume` / `forge fork`](#resume-fork)
7. [`forge replay` — deterministic re-runs](#forge-replay)
8. [`forge selftest` — offline smoke](#forge-selftest)
9. [`forge config show` — audit surface](#forge-config-show)
10. [Configuration file](#configuration-file)
11. [Environment variables](#environment-variables)
12. [Transcripts & checkpoints — what gets written](#transcripts)
13. [Troubleshooting](#troubleshooting)

---

## Installation

```bash
# Prereqs (macOS):
brew install ollama ripgrep
ollama serve &
ollama pull qwen2.5-coder:32b-instruct-q5_K_M    # primary model (~22 GB)
ollama pull nomic-embed-text                     # embeddings for memory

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

---

<a id="forge-do"></a>
## `forge do` — drive a task

```
forge do "<task>" [--repo PATH]
                  [--allow-shell] [--allow-network]
                  [--no-memory] [--sandbox IMAGE]
                  [--quiet]
```

**Required:** a natural-language task. Quote it.

**Behavior:** spins up the agent loop. Default mode is **Impl** (Spec/Architect/
Verify exist as separate modes; M3 keeps Impl as the entry point). Loop runs
until the agent emits `DONE`, hits a budget, or a policy blocks.

Exit code: `0` if `reason == done`, non-zero otherwise (`policy_violation`,
`no_progress`, etc).

### Examples

```bash
# Default: M0 shell allowlist, no network, episodic memory on.
forge do "wire up a /health endpoint that returns {status: ok}" --repo .

# Let the agent run anything in the shell:
forge do "set up a docker-compose for postgres + redis" --allow-shell

# Give the agent web research (only enables web.search + web.fetch):
forge do "look up the current axum 0.7 idiom for state and apply it" --allow-network

# Isolate every shell.exec inside a container:
forge do "run the migrations" --sandbox postgres:16-alpine

# Skip memory for this task (e.g. you don't want it indexed later):
forge do "throwaway: experiment with x" --no-memory

# Run somewhere else, quietly:
forge do "fix lint" --repo /tmp/scratch --quiet
```

---

## Permissions & flags

Forge runs **default-deny** for anything bigger than a filesystem read or a
project-typical build command. Three toggles open it up:

| Flag | What it does | What it blocks otherwise |
|---|---|---|
| `--allow-shell` | Passes `ShellExec::allowing_arbitrary()` to the router | `shell.exec` is restricted to `cargo, ls, pwd, git, cat, echo` (`M0_ALLOWLIST`) |
| `--allow-network` | Registers `web.search` + `web.fetch` and lets PE4 pass them | Those tools aren't even in the catalog the model sees |
| `--sandbox IMAGE` | Wraps every `shell.exec` in `docker/podman run --network=none -v repo:/work <IMAGE> <cmd>` | Commands run on the host |

Sandbox example: `--sandbox python:3.12-slim` runs `cargo test` (well, `python`
tests if any) inside the Python container with the repo bind-mounted at
`/work`. Network is off by default inside the sandbox.

All three are auditable via `forge config show`.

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

# Branch a run at iteration N into a fresh continuation:
forge fork <run_id> --at N [--repo PATH]
```

Both restore the file snapshot and re-enter the loop with the original
history, budget counters, and wall-clock anchor (so a 30-min budget you
half-used can't be reset by retrying).

### Example

```bash
# Original run was at 15 iters, hit MaxIterations.
$ forge resume 20260523T230507Z-6sfjth

# Or: you want to try the same task with a different prompt, starting from
# iter 3 of the original:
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
- All 9 canonical transcript event kinds appeared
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
backend_url = "http://127.0.0.1:11434"

[budgets]
max_tool_calls_per_task = 64
max_wallclock_minutes = 30
max_tokens_per_task = 200000

# tools registered with `forge do`:
#   - fs.read, fs.list, fs.grep, fs.write
#   - code.outline
#   - test.run, lint.run
#   - shell.exec
# tools forbidden in M0 (never registered):
#   - browser.navigate, browser.click, browser.screenshot
```

Run with `--allow-network` to see `web.search` and `web.fetch` join the
registered list (PE4 still gates each invocation).

---

## Configuration file

`~/.forge/config.toml` (and any path passed via `--config <PATH>`):

```toml
[model]
profile = "workstation"                 # laptop-cpu | laptop-gpu | workstation | server
backend_url = "http://127.0.0.1:11434"  # Ollama URL
# override = "qwen2.5-coder:7b"         # overrides the profile's default

[budgets]
max_tool_calls_per_task = 64
max_wallclock_minutes   = 30
max_tokens_per_task     = 200000
```

CLI flags override config, which overrides built-in defaults. Unknown
top-level keys cause a hard error.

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

## Troubleshooting

### "agent did not reach DONE (reason: no_progress)"
The model emitted nothing useful on its first/last turn. Common causes:
1. Tool calls are coming back as inline JSON instead of native `tool_calls`.
   Forge's shim handles common Qwen / Llama / Hermes shapes — open an issue
   with the offending transcript if a new model variant breaks it.
2. The task is too vague. Add detail.
3. Budgets were too tight. Bump `max_tool_calls_per_task` or
   `max_wallclock_minutes` in the config.

### "policy 'PE2.test_first' blocked: …"
You wrote a source file but the loop ended before a passing `test.run`. The
default window is 3 iterations. If your project genuinely has no tests, the
policy now counts an `exit_code = 0 && failed = 0` test.run (i.e. "clean
build, no tests yet") as passing — make sure your adapter actually returns
exit_code 0.

### "policy 'PE4.network_boundary' blocked: …"
A network-permission tool tried to run without `--allow-network`. Either add
the flag or rephrase the task so the model doesn't reach for it.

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
~15–60 s. Use `qwen2.5-coder:7b` for fast iteration (less reliable on
edge cases). The harness itself isn't the bottleneck; profile with
`RUST_LOG=forge_core=debug` to confirm.

### Replay fails with a divergent transcript
Either the harness changed between the recording and now, or a tool's
output is non-deterministic (e.g. timestamps in `fs.list`). Replay records
the `harness_version` field so you can diff. If you control the change,
re-record the corpus.

---

## Getting help

Open an issue with:

1. The exact command line you ran.
2. The `transcript.jsonl` from `.forge/runs/<id>/` (sanitize before sharing
   if your task included secrets — the transcript captures the raw model
   responses).
3. `forge --version` and the model name from your config.

That's enough to reproduce most things locally.

# Forge

> Local-first, agent-driven coding harness. Drives a local LLM (Ollama) through
> a deterministic agent loop, with persistent memory, structural code awareness,
> a hard policy boundary around every tool call, and bit-identical replay.

**Status:** v0.1.0 shipped (M0–M3 closed). M4 in flight on `main`: MCP client,
multi-call tool-shim, parallel read-only dispatch, green-light auto-exit, plus
robustness fixes for Qwen2.5-Coder and Gemma 4. See
[M4-PLAN.md](M4-PLAN.md) and [CHANGELOG.md](CHANGELOG.md#unreleased--m4-in-flight)
for the in-progress surface, including a known dogfood regression on empty
repos.

```
$ forge do "add a function called greet that returns 'hello, world' in src/lib.rs"
── mode: Impl ──
  → fs.read(path="src/lib.rs")          ✓ fs.read (1 ms)
  → fs.write(path="src/lib.rs", …)      ✓ fs.write (1 ms)
  → test.run(filter=greet)              ✓ test.run (820 ms)
done: done
run dir: .forge/runs/20260523T230507Z-6sfjth
```

---

## Why Forge

The harness is the part you keep when you swap the model. Forge invests in
the loop, the policy boundary, the cache, and the replay path so the model
stays cheap to swap.

- **Local-first.** Default backend is Ollama; no API keys; SQLite for state.
- **Capable.** 12+ tools across filesystem, code, tests, linters, web. Plus
  episodic memory, checkpoints, compaction, replay.
- **Auditable.** Every tool call (and every policy verdict) lands in
  `transcript.jsonl`. `forge replay` reproduces past runs byte-identically
  without burning model time.
- **Boundary-enforcing.** Four runtime policies — syntax-on-disk, test-first
  invariant, shell allowlist, network gate — wrap every tool dispatch.
- **Gets faster the more you use it.** Content-addressed tool cache for
  repeated `fs.read`/`fs.list`. Workspace-fingerprinted test cache. Episodic
  memory surfaces relevant past runs in the next prompt.

---

## Features at a glance

| Capability | Mechanism |
|---|---|
| Agent loop | Streaming LLM ↔ tool dispatch ↔ DONE detection, budgets, Ctrl-C drain |
| **Memory** | Content-addressed tool cache + per-run checkpoints + episodic memory (embeddings) |
| **Compaction** | Pin (keep system + recent) + Dedup (collapse repeat tool results) + LLM summarization for very long runs |
| **Replay** | `forge replay <run_id>` reconstructs a past run from its transcript with a scripted LLM and the memo cache |
| **Policies** | PE1 syntax-on-disk · PE2 test-first · PE3 shell allowlist · PE4 network boundary |
| **Languages** | Tests: Rust (nextest), Python (pytest), Go, Java (Maven), Kotlin (Gradle). Lints: clippy/fmt, ruff, gofmt + golangci-lint. AST: Rust, Python (tree-sitter) |
| **Network** | `web.search` (DuckDuckGo HTML) + `web.fetch` (HTTP GET, HTML→text), both cache-key'd. Off by default; PE4 gates both |
| **MCP** *(M4, unreleased)* | External tool servers via Model Context Protocol — declared in `~/.forge/config.toml`, bridged into the agent loop as `mcp.<server>.<name>` |
| **Sandboxing** | `--sandbox <image>` wraps every `shell.exec` in `docker/podman run --network=none -v repo:/work` |
| **Mode pipeline** | Spec → Architect → Impl → Verify (Verify is read-only) |
| **Tool catalog** | Auditable via `forge config show`; expanded only via `--allow-shell`/`--allow-network` |
| **Tool-call shim** | Multi-call extraction from inline JSON; strips leaked chat-template tokens (`<\|im_start\|>`) and Rust raw-string wrappers (`r#"..."#`) seen on Qwen and Gemma 4 |
| **Loop dispatch** | Read-only tool batches fan out concurrently via `futures::join_all`; mixed batches stay sequential. Green-light auto-exit when `test.run` passes |

---

## Architecture and design

```
                                       ┌─────────────┐
                                       │ forge-cli   │  argparse, command dispatch
                                       └──────┬──────┘
                                              ▼
                ┌──────────────────────  forge-core  ──────────────────────┐
                │                                                          │
   StdoutRenderer                Agent loop (run.rs)                 Transcript
   QuietRenderer       ┌─────────────────────────────────────┐       (jsonl + diff)
                       │  iter:  compact → stream LLM →      │
   Compactor + ◄───────┤         shim → PE pre → invoke →    ├─────► CheckpointManager
   LlmSummarizer       │         PE post → checkpoint        │       (per-iter snapshot)
                       └─────────────┬───────────────────────┘
                                     │
   ┌────────┐    ┌────────┐    ┌─────▼─────┐    ┌────────┐    ┌──────────┐
   │ Mode   │    │ Policy │    │ ToolRouter│    │ Memory │    │ Embedder │
   │ engine │    │ engine │    │ + MemoTool│    │ store  │    │ (Ollama) │
   └────────┘    └───┬────┘    └─────┬─────┘    └────┬───┘    └──────────┘
                     │               │               │
            ┌────────┴──────┐  ┌─────┴───────┐  ┌────┴──────────────┐
            │  forge-pe     │  │ forge-tools │  │   forge-store     │
            │  PE1–PE4      │  │ fs/code/    │  │  SQLite           │
            └───────────────┘  │ test/lint/  │  │ tool_cache        │
                               │ shell/web   │  │ episodes (v2)     │
                               └─────────────┘  └───────────────────┘
                                       │
                                  forge-ast (tree-sitter)
                                  forge-llm (Ollama client + shim)
                                  forge-types (Config, errors)
```

### Crate map

```
crates/
  forge-types    shared types, errors, layered TOML config
  forge-llm      Client trait, OllamaClient, streaming, tool-call shim,
                 Embedder trait + OllamaEmbedder, ScriptedClient (replay)
  forge-tools    Tool trait + fs.*, shell.exec, code.outline, test.run,
                 lint.run, web.{search,fetch}; sandbox config
  forge-store    SQLite store (v2 schema): tool_cache, episodes,
                 MemoTool wrapper, EpisodeStore
  forge-ast      tree-sitter parse + outline + syntax validate (Rust, Python)
  forge-pe       Policy trait, PolicyEngine, four concrete policies
  forge-mcp      MCP (Model Context Protocol) client — spawn external tool
                 servers over JSON-RPC stdio, bridge into the tool router
                 as `mcp.<server>.<name>` (M4, unreleased)
  forge-core     Agent loop (run_task), mode engine, compaction,
                 checkpoint, episodic memory, replay, transcript, render
  forge-cli      `forge` binary: argparse, command dispatch, subcommands
```

### Design tenets

1. **Default deny.** Shell uses an allowlist. Network is off. Browser tools
   aren't even registered. Every escape requires a flag.
2. **Auditability over inference.** Every decision lands in the transcript
   with a stable schema so `forge replay` can verify the harness against
   itself.
3. **Trait at every seam.** `Client`, `Tool`, `Policy`, `Renderer`,
   `Embedder`, `EpisodeStore`, `ToolCache`, `Summarizer`, `Fetcher`,
   `SearchProvider`. Swapping a backend is one impl, not a rewrite.
4. **Content-addressed everything.** Tool memoization keys on input file
   fingerprints. Test memoization keys on the source-tree fingerprint.
   Episode embeddings use the model id so embedder swaps stay safe.
5. **Tests measure the harness, not the model.** `forge selftest` drives
   the full loop with a ScriptedClient — no Ollama needed. `forge replay`
   re-derives past runs to catch regressions.

---

## Quick start

```bash
# Prerequisites
brew install ollama ripgrep    # macOS  (apt install ollama ripgrep on Linux)
ollama serve &
ollama pull qwen2.5-coder:32b-instruct-q5_K_M    # ~22 GB
ollama pull nomic-embed-text                      # ~270 MB, for memory

# Build + install
git clone <repo> forge && cd forge
cargo install --path crates/forge-cli       # → ~/.cargo/bin/forge

# Verify
forge --version                              # forge 0.1.0
forge selftest                               # no Ollama needed
forge init                                   # writes ~/.forge/config.toml

# Run on a project
cd <your project>
forge do "add a doc comment to greet()"
```

See [USER-GUIDE.md](USER-GUIDE.md) for a worked walkthrough of every
subcommand, including memory, resume/fork, replay, sandbox, and policy
overrides.

---

## Build, test, gate

```bash
cargo build --workspace
cargo test --workspace                            # 217+ unit tests
cargo fmt --all -- --check
cargo clippy --workspace --all-targets -- -D warnings
forge selftest                                    # full agent loop, offline
scripts/replay-corpus.sh                          # replays the recorded runs
```

To exercise the live model:

```bash
scripts/m0-dogfood.sh                             # one cold dogfood run
FORGE_OLLAMA_MODEL=qwen2.5-coder:7b scripts/m0-dogfood.sh   # smaller model
```

---

## Documents

- [SPEC.md](SPEC.md) — full project spec (architecture + capability surface)
- [M0-PLAN.md](M0-PLAN.md) — M0 skeleton (closed)
- [M1-PLAN.md](M1-PLAN.md) — M1 capabilities (closed)
- [M2-PLAN.md](M2-PLAN.md) — M2 PE + adapters (closed)
- [M3-PLAN.md](M3-PLAN.md) — M3 web.fetch + JVM (closed)
- [M4-PLAN.md](M4-PLAN.md) — M4 MCP + loop robustness (**in flight**)
- [M0-DOGFOOD.md](M0-DOGFOOD.md) — exit criterion + live numbers
- [CHANGELOG.md](CHANGELOG.md) — what shipped where
- [USER-GUIDE.md](USER-GUIDE.md) — end-user reference

---

## License

[MIT](LICENSE).

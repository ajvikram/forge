# Changelog

All notable changes to Forge are documented here.

The format is loosely based on [Keep a Changelog](https://keepachangelog.com/);
versioning will follow semver once we hit `cargo publish`. M0–M3 are tracked as
milestones rather than versions because the surface is still pre-1.0.

## [Unreleased] — M4 in flight

Work-in-progress on `main`, not yet cut. See [M4-PLAN.md](M4-PLAN.md).

### Added
- **`forge-mcp` crate** — Model Context Protocol client. Spawns external
  tool servers as child processes, speaks JSON-RPC 2.0 over stdio, and
  bridges discovered tools into the agent loop as `mcp.<server>.<name>`.
  Declared via `[[mcp.servers]]` in `~/.forge/config.toml`. A failed
  server logs a warning and is skipped — it can't take down the run.
- **Multi-call inline shim.** `extract_inline_tool_calls` now extracts
  *all* tool-call-shaped JSON objects from a single response and returns
  any leftover prose so the DONE detector still fires. Matches the
  behavior of small models that emit `test.run` + `lint.run` in one
  breath.
- **Parallel read-only tool dispatch.** When every approved call in an
  iteration is read-only (`!fs_write && !shell`), they fan out
  concurrently with `futures::join_all`. Sequential dispatch is preserved
  for any batch that touches the filesystem or shell.
- **Green-light auto-exit.** When `test.run` returns
  `exit_code = 0 && failed = 0`, the loop exits on its own, even when
  the model forgets to emit `DONE`. ⚠️  Known gap: zero-test projects can
  miss the heuristic (tracked as T45a in M4-PLAN).
- **DONE-with-tools handling.** If the model emits `DONE` alongside tool
  calls in the same turn, dispatch the tools then exit.
- **Network-tool caching.** `web.search` (1-hour bucket) and `web.fetch`
  (4-hour bucket) now provide `cache_key`s, so repeat queries within
  the bucket hit `MemoTool` instead of the network.
- **`McpConfig` / `McpServerConfig`** in `forge-types`. Each server
  declares `name`, `command`, `args`, optional `env`.
- **`OpenAiCompatClient`** in `forge-llm::openai_compat` — drives any
  backend that implements the OpenAI `/v1/chat/completions` API
  (llama.cpp server, vLLM, LM Studio, OpenRouter, Together, Groq, …).
  Streaming + non-streaming, retries on 5xx/429, supports `$ENV_VAR`
  references for `api_key`.
- **`LlmBackend` enum** in `forge-types::config` (`ollama` | `openai`) +
  `ModelConfig::api_key`. Pick a backend with `[model] backend =
  "openai"` and `api_key = "$OPENAI_API_KEY"`; `cmd_do` instantiates the
  right `Client` impl.
- **`fs.patch` tool** — search-and-replace with uniqueness checking and
  the same syntax fuse as `fs.write`. Each `{old, new}` patch must match
  `old` exactly once; multi-match returns a typed error so the agent can
  widen the context. Cheaper than `fs.write` for one-liner edits to
  large files.

### Changed
- **`IMPL_PROMPT` rewritten** — numbered, rule-style prompt that orders
  the read → write → test → lint → DONE sequence and forbids prose.
  Nudges small models toward tool-only output.
- **Chat-template token stripping.** The shim now unconditionally strips
  `<|im_start|>`, `<|im_end|>`, `<|im_sep|>`, `<|endoftext|>` from
  assistant content before parsing — closes a Qwen / Gemma 4 leakage
  path that was breaking tool-call extraction.
- **`think:false`** is now set on Ollama chat requests when tools are
  attached. Disables Gemma 4's internal-reasoning channel (forge's loop
  doesn't consume it and most downstream parsers drop the field).
- **`fs.write` raw-string strip.** Gemma 4 occasionally wraps `content`
  in Rust raw-string syntax (`r#"..."#`); `strip_raw_string_wrapper`
  peels matched `r#` / `r##` / `r###` prefixes before persisting.
- **Workspace fingerprint** now covers `.toml`, `Cargo.lock`, `go.mod`,
  `go.sum`, `pom.xml`, `build.gradle` — manifest edits invalidate the
  test cache.
- **`--allow-network` also unlocks `mcp.*` tools** in the active mode's
  allow-list.

### Known issues
- Oscillating `fs.write` loop on Qwen2.5-Coder 32B q5_K_M when starting
  from an empty repo (see M4-PLAN §6). Fix-up tickets T45a + T53 are
  open.
- `<|im_start|>` tokens still visible in the live terminal stream even
  though the parsed content is cleaned. Renderer-side filter (T52)
  pending.

## [0.1.0] — 2026-05-23

First user-installable cut: `cargo install --path crates/forge-cli` produces a
working `forge` binary that drives the full M3 capability stack.

### Added — M3
- `web.fetch` tool: HTTP GET via reqwest, HTML-to-text strip, byte cap.
  Off by default; PE4 gates it.
- Maven adapter for `test.run` (`mvn -B test`, Surefire summary).
- Gradle adapter for `test.run` (`./gradlew test`, completed/failed/skipped).
  Picks Gradle over Maven when both present (polyglot projects).
- Workspace fingerprint covers `.java`, `.kt`, `.kts`.
- Workspace + per-crate Cargo metadata for crates.io publication (still local).

### Added — M2 (recap)
- `forge-pe` crate with PE1–PE4 policies and `PolicyEngine` dispatched
  pre / post / final around every tool call.
- Real Spec / Architect / Verify mode prompts. Verify excludes `fs.write`.
- Python (`pytest`) + Go (`go test`) adapters with libtest+nextest peers.
- `lint.run` tool: cargo clippy+fmt / ruff / gofmt+golangci-lint.
- `web.search` (DuckDuckGo HTML scraper) as the first opt-in network tool.
- Replay corpus at `ci/replay-corpus/` + `scripts/replay-corpus.sh`,
  wired into CI.

### Added — M1 (recap)
- `forge-store` (SQLite) + `MemoTool` for content-addressed tool caching.
- Per-iteration checkpoints (`forge resume`, `forge fork`).
- Pin + Dedup compaction at top of each iter.
- `forge-ast` (tree-sitter Rust + Python) + `fs.write` syntax fuse +
  `code.outline` tool.
- `test.run` with `cargo nextest` detection + workspace-fingerprint cache.
- `forge replay` reconstructs past runs from their transcripts.

### Added — M0 (recap)
- Workspace scaffold, CLI, layered config.
- Hardware probe (`forge init`).
- Ollama HTTP client (streaming + tool-call shim for Qwen2.5-Coder inline JSON).
- `fs.read` / `fs.write` / `fs.list` / `fs.grep` + sandboxed `shell.exec`.
- Mode engine + agent loop driver + transcript + stdout renderer.
- Dogfood harness + `forge selftest` offline smoke.

### Live verification
- M0 dogfood gate (3 consecutive green runs) closed against
  `qwen2.5-coder:32b-instruct-q5_K_M`.
- M2 dogfood with full Policy Enforcer + new tools also green
  (5 iters / 4 tool_calls / 47.5 s).

### Known limitations
- Browser automation and `ratatui` TUI deferred to M4.
- `cargo publish` not yet performed — keep `path = ` workspace deps until then.
- Multi-machine memory sync is future work.

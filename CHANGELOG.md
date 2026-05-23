# Changelog

All notable changes to Forge are documented here.

The format is loosely based on [Keep a Changelog](https://keepachangelog.com/);
versioning will follow semver once we hit `cargo publish`. M0–M3 are tracked as
milestones rather than versions because the surface is still pre-1.0.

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

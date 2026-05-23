# Forge

Lite local-first agentic coding platform built in Rust.

**Status:** M0 + M1 + M2 code-complete. Live dogfood green on the M2 stack (full Policy Enforcer, real test/lint adapters, all 4 PE policies enforcing) against qwen2.5-coder:32b-instruct-q5_K_M.

## Documents

- [SPEC.md](SPEC.md) — full project spec
- [M0-PLAN.md](M0-PLAN.md) — M0 ticket plan (closed)
- [M0-DOGFOOD.md](M0-DOGFOOD.md) — exit-criterion harness + live numbers
- [M1-PLAN.md](M1-PLAN.md) — M1 ticket plan (closed)
- [M2-PLAN.md](M2-PLAN.md) — M2 ticket plan (closed)

## Requirements

- Rust stable (1.80+)
- [Ollama](https://ollama.com) running locally (only required for `forge do` against a real model; `forge selftest` works offline)
- `ripgrep` for the `fs.grep` tool

## Build + verify

```bash
cargo build --workspace
cargo test --workspace
cargo run -p forge-cli -- selftest     # end-to-end loop with a scripted LLM
```

## Layout

```
crates/
  forge-types/   shared types, errors, config
  forge-llm/     Client trait + Ollama impl + ScriptedClient + tool-call shim
  forge-tools/   Tool trait + built-in tools (fs, shell, code, test, lint, web)
  forge-store/   SQLite cache + MemoTool wrapper
  forge-ast/     tree-sitter parsing + outline + syntax validation
  forge-pe/      Policy Enforcer: PE1 (syntax-on-disk), PE2 (test-first),
                 PE3 (shell allowlist), PE4 (network boundary)
  forge-core/    agent loop, mode engine, tool router, transcript,
                 compaction, checkpoint, replay, render
  forge-cli/     `forge` binary entry point
```

## Tool surface (M2)

The agent advertises exactly these tools to the LLM by default (see `forge-tools::DEFAULT_ENABLED_TOOLS`):

- `fs.read`, `fs.list`, `fs.grep`, `fs.write`
- `code.outline` — tree-sitter–backed symbol outline (Rust + Python)
- `test.run` — cargo-nextest / cargo-test / pytest / go test, with workspace-fingerprint memoization
- `lint.run` — clippy + rustfmt / ruff / gofmt + golangci-lint
- `shell.exec` (M0 allowlist: `cargo`, `ls`, `pwd`, `git`, `cat`, `echo`; arbitrary commands need `--allow-shell`)

**Opt-in via `--allow-network`:**

- `web.search` — DuckDuckGo HTML scraper. Off by default; PE4 blocks it at runtime when the flag is absent.

**Still forbidden in M2** (`forge-tools::M0_FORBIDDEN_TOOLS`): `web.fetch`, `browser.*`. Never registered.

## Policy Enforcer

Four policies run around every tool dispatch:

- **PE1 syntax-on-disk** — after every `fs.write`, re-parse the file from disk; broken syntax blocks the run.
- **PE2 test-first** — in a test-bearing repo, every `fs.write` to a source file must be followed by a passing `test.run` within 3 iterations.
- **PE3 shell allowlist** — defense-in-depth before `shell.exec`. `--allow-shell` overrides.
- **PE4 network boundary** — every tool with `Permissions::network = true` is blocked unless `--allow-network`.

Violations land in the transcript as `policy_violation` events.

## Useful commands

```bash
forge init                        # write ~/.forge/config.toml from a hardware probe
forge config show                 # show effective config + registered tools
forge selftest                    # offline end-to-end smoke (no Ollama needed)
forge do "<task>" --repo <PATH>   # run the agent loop against a project
```

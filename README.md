# Forge

Lite local-first agentic coding platform built in Rust.

**Status:** M0 + M1 code-complete. M0 live-dogfood gate **closed** (3 consecutive green runs against qwen2.5-coder:32b-instruct-q5_K_M, 2026-05-23). M2 plan drafted.

## Documents

- [SPEC.md](SPEC.md) — full project spec
- [M0-PLAN.md](M0-PLAN.md) — M0 ticket plan (closed)
- [M0-DOGFOOD.md](M0-DOGFOOD.md) — M0 exit-criterion harness + first live numbers
- [M1-PLAN.md](M1-PLAN.md) — M1 ticket plan (closed)
- [M2-PLAN.md](M2-PLAN.md) — M2 ticket plan (next)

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
  forge-llm/     Client trait + Ollama impl + ScriptedClient (test/selftest)
  forge-tools/   Tool trait + built-in tools (fs, shell)
  forge-core/    agent loop, mode engine, tool router, transcript, render
  forge-cli/     `forge` binary entry point
```

## Tool surface (M0)

The agent advertises exactly these tools to the LLM (see `forge-tools::DEFAULT_ENABLED_TOOLS`):

- `fs.read`, `fs.list`, `fs.grep`, `fs.write`
- `shell.exec` (M0 allowlist: `cargo`, `ls`, `pwd`, `git`, `cat`, `echo`; arbitrary commands need `--allow-shell`)

**Not in M0:** `web.search`, `web.fetch`, `browser.*` and any other network tool. They aren't registered, so the model literally cannot call them. See `forge-tools::M0_FORBIDDEN_TOOLS` for the enforced list and `forge config show` for the live audit.

## Useful commands

```bash
forge init                        # write ~/.forge/config.toml from a hardware probe
forge config show                 # show effective config + registered tools
forge selftest                    # offline end-to-end smoke (no Ollama needed)
forge do "<task>" --repo <PATH>   # run the agent loop against a project
```

# Forge

Lite local-first agentic coding platform built in Rust.

**Status:** M0 code-complete. Live dogfood gate (3 consecutive green runs of `scripts/m0-dogfood.sh` against Ollama) is the last open item.

## Documents

- [SPEC.md](SPEC.md) — full project spec
- [M0-PLAN.md](M0-PLAN.md) — current milestone plan
- [M0-DOGFOOD.md](M0-DOGFOOD.md) — exit-criterion harness + expected outcomes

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

# M0 — Dogfood

The exit criterion for M0. Three consecutive green runs of `scripts/m0-dogfood.sh`
on the maintainer's workstation closes out the milestone (see M0-PLAN §9).

> **Offline wiring smoke:** before requiring Ollama, run
> `cargo run -p forge-cli -- selftest`. It drives the full agent loop
> against a scripted in-process LLM and proves that the harness, tool
> router, transcript, and DONE-detection are wired correctly. CI runs this
> on every push. If `selftest` fails, the dogfood will fail too — fix that
> first.

## Prerequisites

```bash
# 1. Ollama
brew install ollama                 # macOS  (or curl -fsSL https://ollama.com/install.sh | sh)
ollama serve &
ollama pull qwen2.5-coder:32b-instruct-q5_K_M  # ~22 GB; use 7b on laptops

# 2. ripgrep (for fs.grep)
brew install ripgrep                # or: apt install ripgrep

# 3. Rust toolchain — see rust-toolchain.toml
```

## Running

```bash
# default (32B model on a workstation)
scripts/m0-dogfood.sh

# smaller model on a laptop
FORGE_OLLAMA_MODEL=qwen2.5-coder:7b scripts/m0-dogfood.sh

# keep the modified examples/toy-repo after the run for inspection
FORGE_NO_RESET=1 scripts/m0-dogfood.sh
```

The script:
1. Builds `forge` in release mode.
2. Resets `examples/toy-repo/src/lib.rs` to the placeholder baseline.
3. Verifies Ollama is reachable at `FORGE_OLLAMA_URL` (default `http://127.0.0.1:11434`).
4. Runs `forge do "add a function called \`greet\` that returns 'hello, world' in src/lib.rs" --repo examples/toy-repo`.
5. Greps for `fn greet` in the modified file.
6. Builds `examples/toy-repo` to confirm compilation.
7. Walks the newest `.forge/runs/<id>/transcript.jsonl` and verifies it contains:
   - at least one `mode_enter` event,
   - at least one `tool_call` event for `fs.read` or `fs.write`,
   - a `done` event.

## Expected outcome

- `examples/toy-repo/src/lib.rs` contains a `greet` function returning `"hello, world"` (exact wording may vary; the test only checks `fn greet`).
- `cd examples/toy-repo && cargo build` succeeds.
- `examples/toy-repo/.forge/runs/<timestamp>/transcript.jsonl` is a sequence of valid JSON-per-line events.
- `diff.patch` in the run dir reflects the assistant's edits (empty if `examples/toy-repo` isn't a git repo, which is fine).

## Known-flaky-but-acceptable failure modes

These are model-quality issues, not harness bugs. They don't block M0 if at least three runs are green in a row.

| # | Symptom | Notes |
|---|---------|-------|
| F1 | Agent calls `fs.read` on a path outside the repo and gets a `path_escape` error, then recovers | Smaller models occasionally probe `/etc/hosts`-style paths. The router rejects them; the agent retries. Run still goes green. |
| F2 | Agent emits `DONE` after writing the file but before re-reading to confirm | The harness exits with `reason: done` even though a stricter agent would have verified. Acceptable for M0 (no PE1 yet). |
| F3 | Agent writes the function but with a different return type (`String` vs `&'static str`) | `cargo build` still passes; the dogfood only checks for `fn greet`. M1 with PE1 will tighten this. |
| F4 | Agent calls `shell.exec` with a command not on the M0 allowlist and hits `tool_not_allowed` | Router returns the error in the `tool_result`; the agent rephrases and continues. Run goes green. |

## Known hard failures (treat as bugs to file)

- Agent loops without producing tool calls and exits with `reason: no_progress` after iteration 1.
- `transcript.jsonl` truncated mid-line (suggests the flush-per-event invariant is broken).
- `forge do` panics or returns a non-zero exit before writing `done` to the transcript.
- `cargo build` fails on the toy repo after a "successful" run (look for the assistant inventing a non-existent type).

## After M0

Once dogfood is green three times in a row, draft the M1 plan and start with the Policy Enforcer (M0-PLAN §10).

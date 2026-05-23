#!/usr/bin/env bash
#
# M0 exit-criterion dogfood.
#
# Builds `forge`, points it at examples/toy-repo, asks it to add a `greet`
# function, then sanity-checks the result. Requires a running Ollama and a
# model (see FORGE_OLLAMA_MODEL).
#
# Usage:
#   scripts/m0-dogfood.sh
#   FORGE_OLLAMA_MODEL=qwen2.5-coder:7b scripts/m0-dogfood.sh
#   FORGE_NO_RESET=1 scripts/m0-dogfood.sh   # keep dogfood changes for inspection

set -euo pipefail

REPO_ROOT="$(cd "$(dirname "$0")/.." && pwd)"
TOY_REPO="$REPO_ROOT/examples/toy-repo"
MODEL="${FORGE_OLLAMA_MODEL:-qwen2.5-coder:32b-instruct-q5_K_M}"
BACKEND_URL="${FORGE_OLLAMA_URL:-http://127.0.0.1:11434}"

say() { printf '\033[1;36m==>\033[0m %s\n' "$*"; }
fail() { printf '\033[1;31m!!\033[0m %s\n' "$*" >&2; exit 1; }

# 1. Build
say "building forge"
cargo build --release -p forge-cli --quiet
FORGE="$REPO_ROOT/target/release/forge"

# 1b. Offline wiring smoke (no Ollama needed). Fail loudly if the harness
#     itself is broken so we don't blame the model later.
say "forge selftest (offline)"
"$FORGE" selftest

# 2. Reset toy repo
if [[ -z "${FORGE_NO_RESET:-}" ]]; then
  say "resetting examples/toy-repo to baseline"
  cat > "$TOY_REPO/src/lib.rs" <<'EOF'
// M0 dogfood fixture. The agent should be able to add a `greet` function
// here that returns "hello, world".
EOF
fi

# 3. Quick smoke: Ollama reachable?
say "checking Ollama at $BACKEND_URL"
if ! curl -sf -m 5 "$BACKEND_URL/api/tags" > /dev/null; then
  fail "Ollama not reachable at $BACKEND_URL (run 'ollama serve' first)"
fi

# 4. Run the agent
say "running forge do (model=$MODEL)"
"$FORGE" \
  --model-backend-url "$BACKEND_URL" \
  --model-override "$MODEL" \
  do \
  "add a function called \`greet\` that returns 'hello, world' in src/lib.rs" \
  --repo "$TOY_REPO"

# 5. Inspect result
say "checking that src/lib.rs now defines greet()"
if ! grep -q 'fn greet' "$TOY_REPO/src/lib.rs"; then
  fail "no 'fn greet' found in $TOY_REPO/src/lib.rs"
fi

# 6. Compile
say "compiling the toy repo"
(cd "$TOY_REPO" && cargo build --quiet) || fail "toy-repo failed to build"

# 7. Inspect the latest transcript
LATEST_RUN="$(ls -1dt "$TOY_REPO"/.forge/runs/*/ 2>/dev/null | head -n1 || true)"
if [[ -z "$LATEST_RUN" ]]; then
  fail "no .forge/runs/ directory found"
fi
say "latest run: $LATEST_RUN"

TRANSCRIPT="$LATEST_RUN/transcript.jsonl"
[[ -s "$TRANSCRIPT" ]] || fail "empty or missing transcript.jsonl"

for kind in mode_enter tool_call done; do
  grep -q "\"kind\":\"$kind\"" "$TRANSCRIPT" \
    || fail "transcript missing event kind=$kind"
done

grep -q 'fs.read\|fs.write' "$TRANSCRIPT" \
  || fail "transcript has no fs.read or fs.write tool_call"

say "ALL GREEN: greet() compiles, transcript looks complete"

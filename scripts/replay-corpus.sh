#!/usr/bin/env bash
#
# Replay every entry under ci/replay-corpus/ and assert each reaches the
# same exit reason as the original. Pure offline check — no Ollama needed.
#
# Usage: scripts/replay-corpus.sh

set -euo pipefail

REPO_ROOT="$(cd "$(dirname "$0")/.." && pwd)"
CORPUS="$REPO_ROOT/ci/replay-corpus"
FORGE="$REPO_ROOT/target/debug/forge"

if [[ ! -x "$FORGE" ]]; then
  echo "building forge…"
  cargo build -p forge-cli --quiet
fi

if [[ ! -d "$CORPUS" ]]; then
  echo "no corpus at $CORPUS"
  exit 0
fi

fail=0
total=0
for entry in "$CORPUS"/*/; do
  name="$(basename "$entry")"
  [[ "$name" == "README.md" ]] && continue
  [[ -f "$entry/transcript.jsonl" ]] || continue
  total=$((total+1))

  workdir="$(mktemp -d)"
  mkdir -p "$workdir/.forge/runs/$name"
  cp -r "$entry"/* "$workdir/.forge/runs/$name/"
  # Recreate the baseline fixture (matches the selftest seed). Cargo.toml gives
  # the recorded `test.run` step a crate to test.
  mkdir -p "$workdir/src"
  printf '// placeholder\n' > "$workdir/src/lib.rs"
  printf '[package]\nname = "forge_selftest"\nversion = "0.0.0"\nedition = "2021"\n' > "$workdir/Cargo.toml"

  printf '\n=== replay: %s ===\n' "$name"
  if "$FORGE" replay "$name" --repo "$workdir" --quiet > /dev/null; then
    echo "  OK"
  else
    echo "  FAIL"
    fail=$((fail+1))
  fi
  rm -rf "$workdir"
done

if [[ $fail -gt 0 ]]; then
  echo ""
  echo "replay-corpus: $fail of $total entries failed"
  exit 1
fi

echo ""
echo "replay-corpus: $total of $total entries replayed clean"

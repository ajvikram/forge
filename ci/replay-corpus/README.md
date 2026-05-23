# Replay corpus

Recorded `forge` runs that CI replays on every push to catch harness regressions
without burning model time.

## Layout

Each entry is a directory under this folder containing the artifacts of one
past `.forge/runs/<id>/`:

```
ci/replay-corpus/<name>/
  task.txt
  config.toml
  transcript.jsonl   ← canonical record; replay reads llm_response events
  ck/                ← per-iteration checkpoints (carried for reproducibility)
```

## Running locally

```bash
scripts/replay-corpus.sh
```

That script invokes `forge replay <name>` for each subdirectory after wiring
the corpus entry up as a synthetic `.forge/runs/<name>/` inside a tempdir.

## Adding an entry

1. Run any successful `forge do` / `forge selftest` against a clean fixture.
2. Copy the resulting `.forge/runs/<id>/` into `ci/replay-corpus/<descriptive-name>/`.
3. Strip any `.tmp` paths or absolute file references that won't reproduce on CI.
4. Make sure the entry replays cleanly on your machine, then commit.

Replays produce a new transcript each time — that's fine; CI only checks that
the **outcome** (exit reason, completed iterations, file written) matches.

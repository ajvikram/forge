# Forge — M1 Implementation Plan

> Four-week capabilities phase. Persistent memory, restartable runs, context discipline, AST-aware edits, sub-second test loops, deterministic replay.

**Status:** Draft v0.1 — 2026-05-23
**Predecessor:** [M0-PLAN.md](M0-PLAN.md) (M0 code-complete; live dogfood still pending)
**Successor:** M2 plan (drafted at end of M1)

---

## 1. Goal & Exit Criterion

### 1.1 Goal
Turn the M0 skeleton into a harness that gets **faster and more reliable the more you use it.** Persistent tool cache, restartable / forkable runs, context that fits in budget, syntax-aware edits, sub-second test loops, and bit-identical replay of past runs.

### 1.2 Exit criterion (M1 done)
On the maintainer's workstation:

```
$ forge selftest                              # M0 baseline still passes
$ forge selftest --cached-run                 # duplicate fs.read hits the cache
$ forge do "..." && forge resume <run_id>     # resumes from checkpoint and finishes
$ forge fork <run_id> --at 3                  # branches at iter 3 in <1s
$ forge replay <run_id>                       # bit-identical reproduction
$ forge do <30-iter task>                     # stays <100k tokens via compaction
$ forge run-tests --twice                     # 2nd invocation <10ms (cache hit)
```

All 10 M1 tickets close. Selftest extends to cover every capability.

### 1.3 Explicit non-goals for M1
- ❌ Policy Enforcer beyond the AST syntax fuse — PE2–PE4 land in M2
- ❌ Multi-machine memory sync — M3+
- ❌ Browser, web search — still locked down via `M0_FORBIDDEN_TOOLS`
- ❌ Real test runners outside Rust + Python — M2

### 1.4 Scope-shift from original M0-PLAN §10
The original M0 plan reserved M1 for the Policy Enforcer. We're trading that for capabilities. **PE1 ("no syntactically broken code on disk") is partially absorbed by the AST syntax fuse (T22).** Full PE2–PE4 move to M2.

---

## 2. Crate Layout (additions only)

```
crates/
  forge-store/         # NEW — SQLite-backed memory + tool cache + checkpoints + test cache
  forge-ast/           # NEW — tree-sitter parsers + syntax guard
  forge-core/
    src/compact.rs     # NEW — CompactionPolicy + impls; hook into run_task
    src/checkpoint.rs  # NEW — per-iter snapshot, resume, fork
    src/replay.rs      # NEW — deterministic replay
  forge-tools/
    src/code.rs        # NEW — code.outline tool
    src/test.rs        # NEW — test.run tool
```

### 2.1 Dep additions

| Crate | New deps |
|-------|---------|
| `forge-store` | `rusqlite` (bundled), `blake3`, `bincode`, `tar`, `zstd` |
| `forge-ast` | `tree-sitter`, `tree-sitter-rust`, `tree-sitter-python` |
| `forge-tools` | (none beyond existing) |
| `forge-core` | `forge-store`, `forge-ast`, `bincode` |

---

## 3. Ticket Backlog (M1 — 10 tickets)

### Foundation

#### T16 — forge-store crate + SQLite store [M]
- New crate with `SqliteStore` (rusqlite bundled).
- Schema versioning via `schema_version(version INTEGER)`.
- Tables landing across M1: `tool_cache`, `episodes`, `checkpoints`, `test_results`. **T16 lands `tool_cache` only;** others appear with their feature tickets.
- API: `SqliteStore::open(path)` and `SqliteStore::in_memory()` for tests.
- **Acceptance:** Round-trip get/put; migrations idempotent; in-memory store passes the same tests as on-disk.
- **Depends on:** —

#### T17 — ToolCache + MemoTool wrapper [M]
- Extend `forge_tools::Tool` with default-impl `async fn cache_key(&self, args, ctx) -> Option<Vec<u8>>`. Default returns `None` (no caching).
- Override in `FsRead`, `FsList` using `blake3(tool_id || canonical_path || mtime_nanos || size)`.
- `MemoTool<T: Tool>` in `forge-store`: pre-invoke `get`, post-invoke `put`. Skips when `cache_key` returns `None`.
- `forge-cli::build_router` wraps cacheable tools with `MemoTool`.
- Telemetry: `CacheStats { hits, misses }` exposed for selftest assertions.
- **Acceptance:** Scripted selftest with a duplicate `fs.read` records ≥1 cache hit; first call is a miss.
- **Depends on:** T16

### Checkpoint / fork / resume

#### T18 — Per-iteration checkpoint [M]
- After each iter's `LlmResponse` log: serialize `Checkpoint { iter, history, budgets, mode_name, written_files }` via `bincode`.
- Snapshot only files the agent wrote this run (tracked via fs.write event log).
- Stored at `.forge/runs/<id>/ck/<iter>.bin` + `<iter>.tar.zst`.
- **Acceptance:** Crashing run leaves a valid latest checkpoint; round-trip restores history + files.
- **Depends on:** T16

#### T19 — `forge resume` + `forge fork` [M]
- `forge resume <run_id>` — load latest checkpoint, restore files, continue from `iter+1`.
- `forge fork <run_id> --at N` — clone checkpoint N into a new run_id and start fresh from there.
- Selftest variant: pause via `cancel_signal` at iter 3, resume, reach DONE.
- **Depends on:** T18

### Compaction

#### T20 — Token estimator + compaction policies [M]
- `CompactionPolicy` trait. Three impls composed in a `Pipeline`:
  - `Pin` (system + original user + last N turns retained)
  - `Dedup` (same `(tool_id, args)` repeated → drop earlier results)
  - `Summarize` (LLM-driven, only when est_tokens > threshold)
- Token estimator: `bytes/4` heuristic; reconcile from `prompt_eval_count` after each LLM call.
- Hook at top of each iter in `run_task`.
- Transcript: `Compaction { before, after, dropped, summarized }`.
- **Acceptance:** Scripted 30-iter run stays under 100k tokens; transcript shows ≥1 compaction event.
- **Depends on:** —

### AST + syntax fuse

#### T21 — forge-ast crate (Rust + Python) [M]
- `parse(lang, src) -> Result<Tree, ParseError>` with line/col reporting.
- `outline(tree) -> Vec<Symbol { name, kind, line_range }>`.
- `find_symbol(tree, name)`.
- Bundled grammars: tree-sitter-rust, tree-sitter-python.
- **Acceptance:** Parses & outlines `examples/toy-repo/src/lib.rs` after greet is added; rejects deliberately broken code with line number.
- **Depends on:** —

#### T22 — fs.write syntax guard + code.outline tool [S]
- `fs.write` looks at path extension; for `.rs` / `.py` calls forge-ast `parse` before disk write. Reject with `ToolError::InvalidArgs { detail: <line>:<col>: <message> }`.
- New tool `code.outline { path }` returns the symbol outline. Far cheaper than `fs.read` of large files.
- Selftest variant: scripted write of `pub fn greet() { let x =` is rejected pre-disk; original file untouched.
- **Depends on:** T21

### Fast tests

#### T23 — test.run tool + nextest detection [M]
- New tool `test.run { filter?, fail_fast }` in `forge-tools::test`.
- Adapter per language. M1 ships Rust + Python:
  - Rust: prefers `cargo nextest run --message-format libtest-json` (detected via `which`), falls back to `cargo test --no-fail-fast`. Always `CARGO_INCREMENTAL=1`.
  - Python: `pytest --json-report` then `pytest --lf`.
- Parses output into `Vec<TestResult { id, status, duration_ms, output }>`.
- **Acceptance:** Selftest invokes `test.run` against `examples/toy-repo`; structured results round-trip.
- **Depends on:** —

#### T24 — Fingerprinted test memoization [M]
- `test_results(fingerprint BLOB PK, status, output, duration_ms, last_run)` in forge-store.
- Fingerprint = `blake3(test_id || hash(test_source) || hash(direct_dep_sources) || compiler_version || features)`.
- `test.run` skips tests whose fingerprint matches a cached `pass`. Cached failures are re-run (fresh output).
- Bench: cold full / warm full / cache-hit numbers reported in `M1-DOGFOOD.md`.
- **Acceptance:** 2nd `test.run` without source change reports >50% cache hits; total wall-clock <10ms after warm.
- **Depends on:** T16, T23

### Replay / harness regression

#### T25 — `forge replay` [M]
- Replay = restore iter-0 checkpoint + `ScriptedClient::from_transcript(<run_id>)` + `MemoTool` enabled.
- Asserts the new run's transcript matches the original (modulo timestamps + run_dir).
- CI step: replays a corpus of recorded selftest+dogfood runs on every push.
- Refuses to replay across harness-version mismatches (recorded in transcript).
- **Acceptance:** Recorded selftest replays byte-identical 100/100 times in CI.
- **Depends on:** T17, T18, T19

---

## 4. Dependency Graph

```
T16 ──┬─► T17 ──┬─► (selftest cached-run)
      │         └─► T25
      ├─► T18 ──► T19 ──► T25
      └─► T24 ◄── T23

T20  (independent, hooks into run_task)
T21 ──► T22  (AST + syntax fuse; independent of store)
```

Critical path: **T16 → T17 → T25** (replay infra). Parallel: T20, T21+T22, T23+T24.

---

## 5. Week-by-Week

Assuming 1–2 engineers (solo doubles the schedule).

| Week | Lands | Validation |
|------|-------|-----------|
| 1 | T16 + T17 | Selftest grows `cached-run` assertion |
| 2 | T18 + T19 | Resume + fork selftest variants |
| 3 | T20 (compaction) + T21 (AST) + T22 (syntax fuse) | Long-task + bad-write selftest variants |
| 4 | T23 (test.run) + T24 (test memo) + T25 (replay) | Bench in M1-DOGFOOD.md; replay corpus in CI |

---

## 6. Risks

| # | Risk | Mitigation |
|---|------|-----------|
| M1-R1 | Cache key collision silently corrupts output | Keys include content fingerprints (mtime+size, content-hash fallback). `--no-cache` CLI flag for paranoid mode. |
| M1-R2 | Compaction summary loses critical signal | Originals stay in transcript; mark events; `forge replay --no-compaction` for A/B. |
| M1-R3 | Tree-sitter grammar binaries bloat the release tarball | Start with Rust + Python only; feature-gate every additional grammar. |
| M1-R4 | Test fingerprint correctness across crate boundaries | Use `cargo metadata` to expand the dep set; on collision, conservative re-run. |
| M1-R5 | Replay drifts if Tool semantics change | Transcript records harness version; replay refuses on mismatch. |
| M1-R6 | SQLite contention if we ever go multi-threaded | Single `Mutex<Connection>` for M1; revisit with WAL + pool when concurrency lands. |

---

## 7. Open Questions

- **M1-OQ1** — Episodic embedding model: `nomic-embed-text` vs `all-minilm`. **Lean nomic-embed-text** (default in Ollama, 768-dim, fast).
- **M1-OQ2** — `fs.read` cache hit: trust `(mtime, size)` or verify content hash? **Trust `(mtime, size)` for v1; add content-hash verification behind a flag if false hits get reported.**
- **M1-OQ3** — Compaction summary model: same as run model, or cheaper? **Same model for v1; revisit when token cost becomes the dominant pain.**

---

## 8. Definition of Done

M1 is done when:
- ✅ All 10 tickets closed.
- ✅ Selftest variants cover memo, checkpoint, fork, compaction, AST, test cache, replay.
- ✅ CI runs `forge replay` over a recorded selftest+dogfood corpus on every push; 100% match.
- ✅ Bench numbers published in `M1-DOGFOOD.md` showing test-loop wall-clock drop (cold → warm → cache hit).
- ✅ M2 plan drafted (full Policy Enforcer + container orchestration + more test adapters).

---

## 9. After M1

M2 focus:
- Real Policy Enforcer (PE1–PE4 per SPEC §7.3) — beyond just AST.
- Container orchestration (SPEC §8.5) for test isolation.
- TS / Go / Java test adapters.
- Browser automation (SPEC §8.6) — first network capability, behind explicit opt-in.

# Forge — M2 Implementation Plan

> Hardening + breadth. Real Policy Enforcer, container isolation,
> Python/Go test adapters, and a first network capability (search) behind
> explicit opt-in.

**Status:** Draft v0.1 — 2026-05-23
**Predecessor:** [M1-PLAN.md](M1-PLAN.md) (M0 + M1 both code-complete + live-dogfood-closed)
**Successor:** M3 plan (drafted at end of M2)

---

## 1. Goal & Exit Criterion

### 1.1 Goal
Take the M1 capabilities and put real guardrails around them. Move from "agent works in toy-repo" to "agent works on a real OSS repo and you'd let it commit to your branch."

### 1.2 Exit criterion
On a non-trivial codebase (~10k LOC Rust, ~5k LOC Python):

```
$ forge do "fix this bug: <github issue link or short description>"
  → enters Spec mode, asks clarifying questions if needed
  → enters Architect, produces plan
  → enters Impl with PE1–PE4 enforced (no broken code, tests must pass)
  → enters Verify, runs full test suite (memoized) + lint + format
  → exits Done; cargo build && cargo test green
$ forge run-tests --twice    # warm hit < 50 ms

# CI step lands: replay corpus
$ ls ci/replay-corpus/*.tar.zst   # ≥3 recorded runs
$ # CI replays them all on every push; harness regressions fail loudly
```

10 tickets close. Spec/Architect/Verify modes carry real prompts.

### 1.3 Explicit non-goals for M2
- ❌ Browser automation (M3 — first complex network capability)
- ❌ Real-time multi-machine memory sync (M4)
- ❌ Java / Kotlin test adapters (M3 alongside browser)
- ❌ A TUI (M3)

---

## 2. Crate Layout (additions / promotions)

```
crates/
  forge-pe/         # NEW — Policy Enforcer (PE1–PE4)
  forge-tools/
    src/test.rs     # +Python, +Go adapters
    src/lint.rs     # NEW — lint/format adapters (clippy, ruff, golangci)
    src/web.rs      # NEW — search.web (one provider, opt-in)
  forge-core/
    src/mode.rs     # real prompts for Spec / Architect / Verify
    src/sandbox.rs  # NEW — container-or-process isolation glue
  ci/replay-corpus/ # NEW — recorded runs replayed on every PR
```

### 2.1 Dep additions
- `forge-pe` — no new external deps; pulls from forge-ast + forge-tools
- `forge-tools::web` — `reqwest` already present
- container shim: `bollard` (Docker API) OR shell out to `docker`/`podman` — TBD M2-OQ1

---

## 3. Ticket Backlog (M2 — 10 tickets)

### Policy Enforcer (the M0/M1 IOU)

#### T26 — PE crate scaffold + Policy trait [S]
- New crate `forge-pe`. `Policy` trait: `name`, `applies(&Ctx, &ToolCall) -> bool`, `check(&Ctx, &ToolCall, &ToolResult) -> Verdict`.
- `Verdict { Allow, Block(reason), Warn(reason) }`.
- Router consults registered policies before/after every tool invocation.
- **Depends on:** —

#### T27 — PE1: no syntactically broken code on disk [M]
- Subsumes the M1 fs.write syntax fuse and extends it to the *post-write* check (catches accidental races, partial writes).
- Applies to any language `forge_ast::Language::from_path` recognises.
- **Depends on:** T26

#### T28 — PE2: test-first invariant (no untested writes to test-bearing repos) [M]
- When `Cargo.toml` / `pyproject.toml` exists, every successful `fs.write` to a non-test file must be followed (within K iterations) by a successful `test.run`.
- If the budget elapses without a `test.run` passing, the run ends with `ExitReason::PolicyViolation`.
- **Depends on:** T26

#### T29 — PE3: shell allowlist enforcement [S]
- Promote the M0 in-tool allowlist to a router-level Policy so it's auditable in transcripts.
- `--allow-shell` flag becomes a Policy override, logged as `policy_override` transcript event.
- **Depends on:** T26

#### T30 — PE4: network boundary [S]
- Any tool with `Permissions::network` requires explicit `--allow-network` (M2 default off).
- Adds a top-level kill switch independent of which specific web tools exist.
- **Depends on:** T26

### Modes get real prompts

#### T31 — Spec mode prompt + transition [M]
- Real prompt: agent reads `task.txt` + repo layout, drafts a numbered list of *what the change must look like* (no code yet). Asks a clarifying question if the task is ambiguous.
- Exit: user approves the spec (or `--full-pipeline` auto-approves for batch use).
- Transcript: `spec.approved` event.
- **Depends on:** T26

#### T32 — Architect mode prompt + transition [M]
- Real prompt: given spec + outlines (via `code.outline`), draft an *implementation plan* — files to touch, new functions/structs, tests to add. Still no code.
- Exit: same approval gate as Spec.
- **Depends on:** T31

#### T33 — Verify mode prompt + transition [M]
- After Impl emits DONE, the loop enters Verify automatically.
- Verify runs: `test.run` (full), `lint`/`fmt` adapter, optional `code.outline` diff vs baseline.
- Verify is the only mode allowed to mark the *task* done — Impl can only complete its own step.
- **Depends on:** T34

### Adapters

#### T34 — Python + Go test adapters [M]
- `pytest` adapter: detects `pyproject.toml` or `pytest.ini`, runs `pytest --lf` then full; parses JSON summary.
- `go test` adapter: detects `go.mod`, runs with build cache.
- Both registered alongside the existing Rust adapter; `TestRun::invoke` picks via detection.
- Fingerprint memoization: extends the M1 workspace_fingerprint to `.py` / `.go` files.
- **Depends on:** —

#### T35 — Lint / format adapter [M]
- `lint.run { fix? }`: cargo clippy, cargo fmt, ruff, gofmt, golangci-lint.
- `lint.run --fix` applies autofixes; otherwise reports.
- Cached the same way as test.run.
- **Depends on:** —

### One opt-in network capability

#### T36 — search.web behind `--allow-network` [M]
- Single provider for v1. Lean: SearXNG (self-hosted, no API keys, queryable HTTP).
- Fallback: DuckDuckGo's HTML endpoint.
- Tool is *not* in `DEFAULT_ENABLED_TOOLS`. Adding `--allow-network` registers it.
- `Permissions::network = true`; PE4 enforces the gate.
- **Depends on:** T30

### CI replay corpus

#### T37 — Recorded corpus + replay-in-CI [S]
- Record 5 green runs (dogfood + selftest variants) into `ci/replay-corpus/`.
- New CI step: `for r in ci/replay-corpus/*; forge replay $r --strict; done`.
- `--strict` mode: fails if the new transcript's event sequence diverges from the original (modulo ts).
- **Depends on:** M1 T25 (done)

---

## 4. Dependency Graph

```
T26 ─┬─► T27 ─► (Impl mode)
     ├─► T28 ─► T33
     ├─► T29
     └─► T30 ─► T36

T31 ─► T32 ─► T33

T34   (independent)
T35   (independent)

T37   (depends only on M1 T25)
```

Critical path: **T26 → T27/T28/T30 → T31 → T32 → T33** (the real-prompt pipeline). T34/T35/T37 parallel.

---

## 5. Week-by-Week

Assuming 1–2 engineers.

| Week | Lands | Validation |
|------|-------|-----------|
| 1 | T26 + T27 + T29 + T30 | PE catches a deliberate broken-write; shell allowlist re-routed through Policy |
| 2 | T31 + T32 + T33 | Three-mode pipeline runs on toy-repo; spec/architect events in transcript |
| 3 | T28 + T34 | Test-first invariant fires on a write-without-test; pytest adapter passes |
| 4 | T35 + T36 + T37 | Lint adapter; opt-in search.web; replay corpus runs in CI |

---

## 6. Risks

| # | Risk | Mitigation |
|---|------|-----------|
| M2-R1 | Spec/Architect prompts get verbose and trip token budgets even with compaction | Token telemetry from M1; tune by replaying recorded corpus; degrade gracefully to direct Impl if `--quick` flag set |
| M2-R2 | PE2 (test-first) too strict for genuine refactors that touch many files | Budget K iterations between writes-and-tests, not 1; configurable per-repo via `.forge/policy.toml` |
| M2-R3 | Python adapter brittle across pytest plugin ecosystems | Start with `pytest --json-report` if available, fallback to summary-line scraping like Rust |
| M2-R4 | search.web provider becomes a single point of failure | Provider trait; M2 ships SearXNG only, M3 adds backups |
| M2-R5 | CI replay corpus gets stale as prompts evolve | Record corpus after every significant prompt change; mark with harness_version |

---

## 7. Open Questions

- **M2-OQ1** — Container shim: `bollard` (Docker API direct) vs shell out to `docker`/`podman`? **Lean shell-out for v1** (works with both Docker and Podman, no API surface to maintain).
- **M2-OQ2** — `search.web` provider: SearXNG (self-hosted), DuckDuckGo HTML, or Brave Search API? **Lean SearXNG** — no keys, no provider lock-in, can be run on a Pi next to Ollama.
- **M2-OQ3** — Should PE2's K-iteration window be configurable per task? **Yes**; default 3, override via `--test-window N`.
- **M2-OQ4** — Verify mode: should it have its own tool catalog (no `fs.write`) so it can't change the code while validating? **Yes** — `fs.write` is not on Verify's `allowed_tools`.

---

## 8. Definition of Done

M2 is done when:
- ✅ All 10 tickets closed
- ✅ Real-codebase walkthrough green on at least one external project (suggested: pick a public Rust crate with a known fixable bug)
- ✅ Three-mode pipeline (Spec → Architect → Impl → Verify) flows on the toy-repo with PE active
- ✅ Replay corpus passes in CI on every push
- ✅ M3 plan drafted (browser, TUI, more languages)

---

## 9. After M2

M3 focus:
- Browser automation (SPEC §8.6) — first complex network capability
- TUI (`ratatui`) replacing the plain stdout renderer
- Java/Kotlin test adapters (SPEC §8.3)
- First user-facing release (`cargo install forge-cli` from crates.io)

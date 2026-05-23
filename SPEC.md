# Forge — Spec-Driven Development Plan

> Working title. A lite, local-first agentic coding platform built in Rust, designed around the premise that **a robust test harness + good tools + a focused agent loop will outperform a weak local LLM left to its own devices.**

**Status:** Draft v0.1 — 2026-05-22
**Authors:** Ajay + Claude (paired drafting)
**Audience:** Small team / open-source release

---

## 1. Mission & Success Criteria

### 1.1 Mission
Build an agentic coding platform that runs primarily on local open-source LLMs, uses an aggressive test-first loop as its correctness oracle, and gives the user explicit control over which tools (including online search) the agent can use.

### 1.2 Success Criteria (measurable)
A v1.0 release is successful when, on a workstation-class machine (24GB VRAM) running Qwen2.5-Coder-32B:

| # | Criterion | Target |
|---|-----------|--------|
| S1 | SWE-bench Lite pass rate (Rust + Python subsets) | ≥ 25% |
| S2 | End-to-end task (spec → tests → impl → green) on a fresh repo | ≤ 15 min for a "small" task (defined in §4.2) |
| S3 | Generated code passes the project's own linter/formatter | 100% before agent reports task complete |
| S4 | Agent never reports "done" with red tests | Hard invariant — enforced by harness, not prompt |
| S5 | Cold-start install on a supported OS | ≤ 5 min, single command |
| S6 | Resource ceiling on laptop tier (16GB RAM, no GPU) | Tool can still run with Qwen2.5-Coder-7B-Q4 |

### 1.3 Non-goals
- Beating frontier hosted models on raw capability.
- Distributed/multi-machine inference.
- Fine-tuning or training models — we consume them.
- IDE plugin (out of scope for v1; CLI + TUI only).
- A general-purpose chatbot — this is a coding tool.

---

## 2. Personas & Primary Use Cases

### 2.1 Personas
- **P1 — The Pragmatist** (primary): Senior dev who wants an agent that drives their existing test suite and stays out of the way. Cares about correctness, reproducibility, and not paying API bills.
- **P2 — The Tinkerer**: Wants to swap models, add custom tools, run offline. Will read the config file.
- **P3 — The Skeptic** (OSS adopter): Will try it once. Bounces if install is painful or first task fails opaquely.

### 2.2 Primary Use Cases
- **UC1** — "Implement this feature in my existing repo, with tests."
- **UC2** — "Fix this failing test."
- **UC3** — "Refactor module X; keep all existing tests green."
- **UC4** — "Bootstrap a new project from a spec I'll write with you interactively."
- **UC5** — "Diagnose why this E2E test is flaky and propose a fix."

UC4 is where the **PM/Spec mode** earns its keep. UC1–3 are the bread and butter.

---

## 3. Goals & Non-Goals (architectural)

### 3.1 Goals
- **G1** — Local-first. Default config requires no network calls.
- **G2** — Toggleable network tools (search, doc lookup, AI search). All off by default; user opts in per-tool, per-session or in config.
- **G3** — Test-driven enforcement. The harness — not the prompt — enforces that no implementation code is accepted until failing tests exist for it.
- **G4** — Pluggable everything: models, search providers, language toolchains, MCP servers.
- **G5** — Single-agent loop with role-based "modes," not autonomous multi-agent. (See §6 for rationale.)
- **G6** — Reproducibility: a task run produces a transcript + diff + test results that can be replayed.

### 3.2 Non-goals
- **NG1** — Autonomous multi-agent orchestration in v1. May revisit in v2 if single-agent + modes proves insufficient.
- **NG2** — Real-time pair programming UI. Async task runs only.
- **NG3** — Cloud-hosted control plane. The tool is local; telemetry (if any) is opt-in and anonymous.

---

## 4. Functional Requirements

### 4.1 Core Loop (must-have for v1)
- **F1** — Accept a natural-language task description from CLI or stdin.
- **F2** — Run an interactive **Spec mode** (PM-style grilling) when the task is ambiguous, terminating with a written `SPEC.md` the user approves.
- **F3** — Run an **Architect mode** that proposes a design (file list, test list, tool/library choices) and gets user sign-off.
- **F4** — Run an **Implement mode** that writes tests first, then implementation, looping on test failures.
- **F5** — Run a **Verify mode** that runs the full test suite, linter, and (where applicable) E2E tests in a container.
- **F6** — Produce a final report: diff, test output, summary, and a replay log.

### 4.2 Task Size Classification (for sizing expectations)
- **Small** — single file, <200 LOC change, no new deps. Target: 5–15 min on workstation tier.
- **Medium** — 2–5 files, possibly new dep, possibly new container. Target: 15–45 min.
- **Large** — cross-module, schema changes, new infrastructure. Not targeted in v1; harness should detect and refuse with a "split this task" message.

### 4.3 Tool Layer (see §8 for full spec)
- **F7** — Filesystem read/write, scoped to repo root with allowlist for cache dirs.
- **F8** — Shell command execution, sandboxed (see §13).
- **F9** — Test runner abstraction with adapters per language.
- **F10** — Linter/formatter abstraction with adapters per language.
- **F11** — Container orchestration for E2E (Docker/Podman/Testcontainers).
- **F12** — Browser automation via Playwright (subprocess).
- **F13** — Web search with pluggable providers; off by default.
- **F14** — MCP client (we *consume* MCP servers; we also *expose* one — see §9).

### 4.4 Configuration & Control
- **F15** — TOML config file (`~/.forge/config.toml` + project-level `forge.toml`).
- **F16** — Per-tool enable/disable, with a session-level override (`--tools=+search,-shell`).
- **F17** — Model selection: auto-detect (default), explicit override, or named profile.
- **F18** — Cost/resource budget per task: max tool calls, max wall-clock, max tokens.

### 4.5 Observability
- **F19** — Structured transcript per task (`.forge/runs/<timestamp>/`).
- **F20** — Live TUI showing current mode, current tool call, test pass/fail counts.
- **F21** — `forge replay <run-id>` to re-execute or inspect a prior run.

---

## 5. Non-Functional Requirements

| # | Requirement | Notes |
|---|-------------|-------|
| N1 | Cold-start install ≤ 5 min | Single binary + `forge init` to fetch a model |
| N2 | First-token latency from local model | < 2s on workstation tier, < 8s on laptop tier |
| N3 | Tool call dispatch overhead | < 50ms (Rust harness; this is generous) |
| N4 | Memory ceiling for harness itself (excluding model) | < 500 MB resident |
| N5 | Crash recovery | Mid-task crashes leave repo in last-good state; transcript replayable |
| N6 | Cross-platform | macOS, Linux primary; Windows via WSL2 acceptable for v1 |
| N7 | Determinism | Same seed + same model + same prompt + same tools → identical first tool call |

---

## 6. System Architecture

### 6.1 High-level

```
┌─────────────────────────────────────────────────────────────┐
│                         CLI / TUI                           │
└──────────────────────────────┬──────────────────────────────┘
                               │
┌──────────────────────────────▼──────────────────────────────┐
│                     Harness (Rust core)                     │
│  ┌──────────────┐  ┌──────────────┐  ┌──────────────────┐   │
│  │ Mode Engine  │  │ Tool Router  │  │ Policy Enforcer  │   │
│  │ (Spec/Arch/  │  │ + Permissions│  │ (TDD invariants, │   │
│  │  Impl/Verify)│  │              │  │  budgets, locks) │   │
│  └──────────────┘  └──────┬───────┘  └──────────────────┘   │
│         │                 │                                 │
│  ┌──────▼──────┐   ┌──────▼───────────────────────────┐     │
│  │ LLM Client  │   │  Tool Implementations            │     │
│  │ (Ollama/    │   │  ┌─────┬─────┬──────┬──────────┐ │     │
│  │  llama.cpp/ │   │  │ FS  │Shell│ Test │ Lint/Fmt │ │     │
│  │  HTTP)      │   │  ├─────┼─────┼──────┼──────────┤ │     │
│  └─────────────┘   │  │Cont.│Brwsr│Search│ MCP cli  │ │     │
│                    │  └─────┴─────┴──────┴──────────┘ │     │
│                    └──────────────────────────────────┘     │
└─────────────────────────────────────────────────────────────┘
         │                          │                  │
         ▼                          ▼                  ▼
   ┌──────────┐               ┌──────────┐       ┌──────────┐
   │ Local    │               │ Docker / │       │ Search   │
   │ inference│               │ Podman   │       │ providers│
   └──────────┘               └──────────┘       └──────────┘
```

### 6.2 Why single-agent with modes (revisiting §3.1 G5)
A "mode" is a (prompt template + allowed tool set + termination predicate). The Harness controls transitions. This gets you the *workflow benefits* of multi-agent (PM grills → Architect plans → Dev codes → Tester verifies) without:
- Token bloat from inter-agent context passing.
- Coordination bugs in parallel dev agents.
- Compounding hallucinations across handoffs.

If a single-agent loop with modes proves inadequate during dogfooding, we can promote individual modes to separate processes/contexts in v2. Don't do it preemptively.

### 6.3 Control flow for UC1 ("implement feature with tests")

```
user task
   │
   ▼
[Spec mode]── unclear? ──► grill user ──► SPEC.md ──► user approves
   │
   ▼
[Architect mode]──► design.md (files, tests, deps) ──► user approves
   │
   ▼
[Impl mode] ──► write failing tests ──► (gate: tests must fail for the right reason)
   │              │
   │              ▼
   │         write impl ──► run tests ──► red? loop. green? continue.
   │              │
   │              ▼
   │         linter + formatter ──► fix on failure
   │
   ▼
[Verify mode] ──► full test suite + E2E in containers ──► report
   │
   ▼
[Done] ──► diff + transcript + replay log
```

---

## 7. Component Specs

### 7.1 Mode Engine
- Each mode is `struct Mode { name, prompt_template, allowed_tools: Vec<ToolId>, exit_conditions: Vec<ExitCondition> }`.
- Exit conditions are deterministic predicates (e.g., `TestsPassing`, `UserApproved("design.md")`, `MaxIterations(20)`).
- Mode transitions are logged with reason.

### 7.2 Tool Router & Permissions
- Every tool call passes through the router, which checks: (a) tool is enabled in config, (b) tool is allowed in current mode, (c) per-tool rate/budget not exceeded, (d) sandboxing policy.
- Denials produce a structured error visible to the LLM ("tool X disabled in mode Y") so the agent can adapt.

### 7.3 Policy Enforcer (the test-first invariant)
This is the single most important component. Specifically:
- **PE1** — In Impl mode, the agent cannot write to a non-test source file until at least one test file references the symbol/path being created. Enforced by the FS tool.
- **PE2** — A task cannot exit Impl mode until `cargo test` / `pytest` / etc. exits 0 *and* the modified test count > 0.
- **PE3** — A task cannot exit Verify mode until linter exits 0.
- **PE4** — These rules are checked in Rust, not asked of the LLM. The LLM sees an error; it doesn't see a knob.

### 7.4 LLM Client
- HTTP-first: Ollama and llama.cpp `server` both speak OpenAI-compatible APIs. Use that.
- Streaming + structured output (JSON mode or grammar-constrained) for tool calls.
- Backends, in priority order:
  1. Ollama (most ergonomic on macOS)
  2. llama.cpp `server`
  3. `mistral.rs` (pure-Rust, in-process — optional feature flag)
  4. Cloud passthrough (OpenAI/Anthropic/OpenRouter) — opt-in only, `--cloud=…` flag

### 7.5 Hardware Auto-Detection & Model Profiles
Probe at first run:
- macOS: `sysctl hw.memsize`, `system_profiler SPDisplaysDataType` for Metal GPU mem
- Linux: `/proc/meminfo`, `nvidia-smi` if present
- Pick a profile:

| Profile | RAM/VRAM | Default model | Notes |
|---------|----------|---------------|-------|
| `laptop-cpu` | 16 GB RAM, no GPU | Qwen2.5-Coder-7B-Q4_K_M | Slow but works |
| `laptop-gpu` | M-series 16-32 GB unified | Qwen2.5-Coder-14B-Q5 | Sweet spot for Mac laptops |
| `workstation` | 24 GB+ VRAM | Qwen2.5-Coder-32B-Q5 | Primary target for S1–S6 |
| `server` | 48 GB+ VRAM | DeepSeek-Coder-V2 | Best quality OSS available |

Profiles are config — user can override.

---

## 8. Tool Layer — Detailed Spec

Every tool implements a common trait:

```rust
trait Tool {
    fn id(&self) -> &str;                  // stable identifier
    fn description(&self) -> &str;          // shown to LLM
    fn schema(&self) -> JsonSchema;         // input validation
    fn permissions(&self) -> Permissions;   // network? fs writes? shell?
    fn invoke(&self, args: Value, ctx: &Ctx) -> Result<Value>;
}
```

### 8.1 Filesystem (`fs.read`, `fs.write`, `fs.list`, `fs.grep`)
- Scoped to `repo_root` + allowlisted cache dirs.
- `fs.write` honors PE1 (test-first invariant).
- `fs.grep` wraps `ripgrep` binary.

### 8.2 Shell (`shell.exec`)
- Allowlisted commands per-language adapter (`cargo`, `pytest`, `npm`, `mvn`, `gradle`, `go`, etc.).
- Arbitrary shell only with explicit user toggle (`--allow-shell`).
- Output truncated to 10 KB unless the agent asks for `--full`.
- Wall-clock timeout per call (default 60s).

### 8.3 Test Runner Adapters
Each language adapter implements:
```rust
trait TestAdapter {
    fn detect(repo: &Path) -> bool;        // is this a Rust/Python/... project?
    fn run(&self, scope: TestScope) -> TestResult;
    fn parse(&self, output: &str) -> Vec<TestCase>;
}
```

Phased rollout:
- **M1** — Python (`pytest`), Go (`go test`)
- **M2** — TypeScript (`vitest`, `jest`)
- **M3** — Java (`maven` / `gradle` + JUnit 5), Kotlin (Kotest + Gradle)
- **M4 (stretch)** — Rust (`cargo nextest`) as a user-target language. The harness already uses Rust tooling internally; promoting it to a user target is mostly packaging.

### 8.4 Linter/Formatter Adapters
- Rust: `cargo clippy`, `cargo fmt`
- Python: `ruff`, `mypy`
- TS: `eslint`, `prettier`, `tsc --noEmit`
- Go: `golangci-lint`, `gofmt`
- Java: `checkstyle` / `spotbugs` (M3)
- Kotlin: `ktlint` / `detekt` (M3)

### 8.5 Container Orchestration
- Wrap Docker/Podman CLI for v1 (no Rust Docker client dep).
- First-class `testcontainers`-style abstraction in Rust harness for E2E setups.
- Compose-file templates per stack (Postgres, Redis, etc.) shipped as built-in recipes.

### 8.6 Browser Automation
- Playwright subprocess (TS or Python binding, decided in M2).
- Headless by default; `--headed` for debugging.
- The agent gets a high-level API (`browser.click(selector)`, `browser.screenshot()`), not raw Playwright.

### 8.7 Search (the toggleable last-resort tool)

**Design principle:** Search is a *provider abstraction*. The agent calls `search.web(query)`; the harness routes to whichever provider is enabled. This is the right shape regardless of which provider you favor.

```rust
trait SearchProvider {
    fn id(&self) -> &str;
    fn search(&self, query: &str, opts: SearchOpts) -> Vec<SearchResult>;
}
```

**Providers (v1):**
| Provider | Default | Notes |
|----------|---------|-------|
| `searxng` | off | Self-hosted meta-search; recommended baseline |
| `brave` | off | API key, generous free tier, good results |
| `tavily` | off | Agentic-search API, returns snippets + URLs |
| `duckduckgo-html` | off | HTML scrape, fragile but no key needed |
| `google-ai-mode` | **off, requires explicit opt-in** | Headless browser to Google AI Overviews. See below. |

**`google-ai-mode` adapter — explicit notes since you asked for it:**
- Implemented via Playwright (same subprocess used for E2E browser tool).
- Disabled by default. Requires:
  - `forge.toml`: `[search.google_ai_mode] enabled = true`
  - First-use warning shown once, requiring `--i-understand` flag.
- Rate-limited to 10 queries/hour by harness; configurable but with warning.
- Result includes the AI Overview text, citation URLs, and a `provider: "google-ai-mode"` field so transcripts make the source obvious.
- Failure modes (captcha, layout change) surface as structured errors so the agent can fall back to another provider.
- A clearly written `SEARCH.md` doc ships with the project explaining why this provider is risky and what the user is responsible for.

**Fallback chain:** Config can declare `providers = ["searxng", "tavily", "google-ai-mode"]` and the harness tries them in order on failure.

### 8.8 MCP Client
- Use the official MCP Rust SDK (or wrap the TS one via subprocess if Rust SDK is immature at build time).
- User adds MCP servers via config; their tools become available alongside built-ins.

---

## 9. The Forge MCP Server

Forge also **exposes** an MCP server, so other agents (e.g., Claude Code, Cursor) can drive Forge's capabilities — particularly the test-enforcement harness and the polyglot adapter layer.

Exposed tools:
- `forge.spec.draft(task)` — runs Spec mode, returns SPEC.md
- `forge.test.run(scope)` — runs the appropriate test adapter
- `forge.test.first_check(symbol, file)` — verifies test-first invariant
- `forge.search.web(query, provider?)` — search with provider routing
- `forge.container.up(recipe)` / `forge.container.down(id)`

This is what makes Forge useful even to people who don't use its agent loop.

---

## 10. Testing Strategy (the keystone)

This section is intentionally heavyweight because you said it's the keystone.

### 10.1 Three layers of test enforcement

**Layer 1 — Harness invariants (§7.3, PE1–PE4).** Mechanical, deterministic, cannot be bypassed by prompt.

**Layer 2 — Per-task TDD loop.**
- Tests authored first, must fail with a specific, expected message (not "import error" — the harness checks this).
- Impl code written incrementally, tests re-run after each meaningful change.
- Agent has a budget for impl-iterations (default 10); exceeding it triggers a "step back, re-read spec" cycle.

**Layer 3 — Project-level acceptance.**
- Full test suite (not just affected tests) runs in Verify mode.
- Linter + formatter must pass.
- E2E suite runs against containers.
- Coverage delta is reported (info, not gated, for v1).

### 10.2 What "the right failure" means
When the agent writes a failing test before impl, the harness parses the failure. We require the failure mode to match the intended assertion (e.g., `AssertionError: expected 42, got 0`), not an unrelated error (e.g., `ImportError`). This catches the classic "test passes accidentally" trap with small models.

### 10.3 Mutation testing (stretch, M3)
Run `mutmut` / `cargo-mutants` against agent-written code; if mutations survive, the test suite is too weak — flag back to the agent.

### 10.4 Determinism
- Tests must be deterministic. Harness runs each test twice on first authoring; flaky tests are rejected.
- Fixtures use seeded randomness; the seed is logged.

### 10.5 E2E recipes
Container recipes shipped in M2:
- Postgres + app
- Redis + app
- Postgres + Redis + app
- Playwright + web app
- Kafka + consumer (stretch)

---

## 11. Configuration

### 11.1 Layered config
1. Built-in defaults
2. `~/.forge/config.toml` (user global)
3. `<repo>/forge.toml` (project)
4. CLI flags
5. Env vars (for secrets only)

### 11.2 Example `forge.toml`
```toml
[model]
profile = "auto"   # or "workstation", "laptop-gpu", etc.
# override = "qwen2.5-coder:32b-q5_k_m"

[tools]
enabled = ["fs", "shell", "test", "lint", "container"]
# search disabled by default

[search]
default_provider = "searxng"
providers = ["searxng", "tavily"]

[search.searxng]
url = "http://localhost:8888"

[search.google_ai_mode]
enabled = false                       # explicit opt-in required
rate_limit_per_hour = 10
require_warning_ack = true

[testing]
require_failing_test_first = true
require_specific_failure_match = true
flaky_test_runs = 2

[budgets]
max_tool_calls_per_task = 200
max_wallclock_minutes = 45
max_tokens_per_task = 1_000_000
```

---

## 12. CLI Surface (v1)

```
forge init                          # detect hw, pick model, write config
forge spec "<task>"                 # interactive spec mode only
forge do "<task>"                   # full pipeline
forge do --from-spec SPEC.md        # skip spec mode
forge resume <run-id>               # resume a paused/failed run
forge replay <run-id>               # re-execute deterministically
forge tools list                    # show tools + enabled state
forge models list                   # show installed models
forge models pull <name>            # pull a model via Ollama
forge mcp serve                     # run Forge as an MCP server
forge config edit                   # open config in $EDITOR
```

---

## 13. Security & Sandboxing

- **Shell sandbox:** default-deny; allowlisted commands per active language adapter. Arbitrary shell requires `--allow-shell` + interactive confirmation.
- **FS sandbox:** all writes scoped to repo root + cache dirs. Symlink traversal blocked.
- **Network sandbox:** off by default. Each network tool (search, MCP-with-net, container pulls) declares its egress and is individually gateable.
- **Container sandbox:** rootless by default (Podman preferred where available); no `--privileged` ever.
- **Secrets:** never written to transcripts. `FORGE_SECRET_*` env vars masked in logs.
- **Untrusted content:** search results and page contents are wrapped in a `<untrusted_content>` envelope in the LLM prompt with explicit instructions; we don't pretend this is a real defense, but it raises the bar against prompt injection from search.

---

## 14. Phased Delivery

### M0 — Skeleton (2 weeks)
- Rust workspace, CLI, Ollama HTTP client, single-agent loop with stub modes.
- FS + shell tools only; no test enforcement yet.
- Internal dogfooding target: Rust (because the harness is Rust — we use our own `cargo` toolchain to build/test ourselves). Rust is **not** a v1 user-facing target language.
- **Exit criterion:** agent can do "add a function to this file" on a toy repo, no tests.

### M1 — TDD core + Python/Go (4 weeks)
- Policy Enforcer (PE1–PE4) implemented and tested.
- Test/lint adapters for Python + Go.
- Spec mode + Architect mode prompts.
- Auto-detect hardware, model profiles.
- TUI v0.
- **Exit criterion:** SWE-bench Lite Python subset, ≥ 15% pass rate. Plus a hand-picked Go task suite, ≥ 30% pass rate (Go problems tend to be more self-contained, so the bar is higher).

### M2 — TS + containers + browser (4 weeks)
- TS adapter.
- Container orchestration (Docker + Podman).
- Playwright integration.
- Search providers: searxng, brave, tavily.
- MCP client.
- **Exit criterion:** S2 met (small task end-to-end in ≤ 15 min on workstation).

### M3 — JVM + Forge MCP server + Google AI mode (4 weeks)
- Java + Kotlin adapters.
- Forge exposes an MCP server.
- `google-ai-mode` adapter behind explicit opt-in.
- Mutation testing (stretch).
- **Exit criterion:** All success criteria S1–S6 met. v1.0 release candidate.

### M4 — Polish (2 weeks)
- Docs, examples, install scripts.
- Crash recovery + replay.
- Public release.

Total: **~16 weeks** to v1.0 with a small team (2–3 people). Solo: 6+ months.

---

## 15. Risks & Mitigations

| # | Risk | Likelihood | Impact | Mitigation |
|---|------|------------|--------|------------|
| R1 | Local OSS models too weak for multi-step tool use even at 32B | Medium | High | Aggressive test-first loop is exactly the mitigation. Plus cloud-passthrough escape hatch. |
| R2 | Polyglot tool layer eats the whole roadmap | High | High | Strict phasing (M1 ships only Python+Go). |
| R3 | `google-ai-mode` adapter breaks weekly due to layout changes | High | Medium | Treat as best-effort; provider abstraction lets others substitute; clear warning to user. |
| R4 | Test-first invariant frustrates the agent into loops | Medium | Medium | Budget + "step back" cycle; allow explicit override for prototype/spike tasks (`--no-tdd`). |
| R5 | MCP Rust SDK immaturity | Medium | Low | Subprocess fallback to TS SDK. |
| R6 | Container/Docker absent on user machine | Medium | Medium | Skip container-requiring tools with clear message; don't fail install. |
| R7 | "Multi-agent" temptation creeps back in | Medium | Medium | Modes are not processes. Reviews enforce this. |
| R8 | Single-agent loop *actually is* insufficient for hard tasks | Low–Medium | High | If S1 < 20% after M2, revisit multi-agent for Implement+Verify split only. |

---

## 16. Open Questions

- **~~OQ1~~ — RESOLVED:** Ollama is the v1 default inference backend. llama.cpp `server` is supported via config for users who want more control. Rationale: single-command install, manages GGUF storage, OpenAI-compatible API, large model registry.
- **OQ2** — TUI library: `ratatui` is the obvious pick. Confirm at M1.
- **OQ3** — MCP Rust SDK status as of build time — needs a check at M2 start.
- **OQ4** — JSON-mode vs grammar-constrained tool calling: model-dependent. Need a tool-call shim layer.
- **OQ5** — Internal Rust test runner: `cargo nextest` over `cargo test` (faster + machine-readable output). Confirm at M0.
- **~~OQ6~~ — RESOLVED:** `forge do` blocks at Spec and Architect checkpoints by default. `--yolo` flag skips both. Rationale: the PM/Architect grilling phases are the highest-leverage parts of the loop for small-model correctness; blocking is the feature, not friction.
- **OQ7** — Telemetry: any? If yes, anonymous, opt-in, local file with manual upload only. Default off. Decide at M3.

---

## 17. Decisions Locked & Still-Pending

### 17.1 Locked (2026-05-22)
- **D1** — Project name: **Forge**.
- **D2** — M1 target languages: **Python + Go** (Rust deferred to M4 stretch as a user-target; remains the harness language internally).
- **D3** — Architecture: **single-agent loop with role-based modes** (Spec / Architect / Impl / Verify). Not autonomous multi-agent.
- **D4** — Inference backend default: **Ollama** (OQ1 resolved).
- **D5** — Checkpoint behavior: **block on Spec + Architect approval by default**; `--yolo` skips (OQ6 resolved).

### 17.2 Still pending (does not block M0)
- Public repo location (GitHub org/handle).
- License — recommend **Apache-2.0** for the patent grant given the model ecosystem; defer final pick to M4 release prep.
- OQ2, OQ3, OQ4, OQ5, OQ7 — addressed at their respective milestones.

### 17.3 Next document
**M0 implementation plan** — concrete tickets, Rust crate layout, week-1 tasks. Ready to draft on request.

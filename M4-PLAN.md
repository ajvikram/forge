# Forge — M4 Implementation Plan (in progress)

> Robustness + extensibility milestone. MCP client, loop-stability fixes for
> weaker models, parallel tool dispatch, and provider-side caching for the
> network tools.

**Status:** Draft v0.1 — 2026-05-23 (work uncommitted on `main`)
**Predecessor:** [M3-PLAN.md](M3-PLAN.md) (closed at v0.1.0)
**Successor:** M5 plan (browser + TUI + crates.io publish)

---

## 1. Goal & Exit Criterion

### 1.1 Goal
Forge v0.1.0 ships, but live runs on smaller models (≤ 32B, especially
Qwen2.5-Coder and Gemma 4) expose three weaknesses:

1. **Inline JSON tool calls** — the shim only extracts one call per response;
   small models often emit several at once.
2. **Chat-template token leakage** — Qwen/Gemma chat templates occasionally
   leak raw control tokens (`<|im_start|>`, `<|im_end|>`) into the assistant
   content, breaking the tool-call parser and confusing the terminal renderer.
3. **DONE-marker omission** — small models complete the task (tests pass, lint
   clean) but never emit `DONE`, so the loop spins until budget exhaustion.

M4 also:
- Opens the harness to external tool servers via the **Model Context
  Protocol (MCP)**, so users can bring their own database/HTTP/search
  tools without forking `forge-tools`.
- Adds an **OpenAI-compatible chat client** so Forge can drive non-Ollama
  backends (llama.cpp server, vLLM, LM Studio, OpenRouter, Together,
  Groq, …) without code changes — just `[model] backend = "openai"` in
  the config.
- Ships an **`fs.patch`** tool for cheap search-and-replace edits to
  large files (saves the round-trip of re-emitting the whole file via
  `fs.write` for a one-line change).

### 1.2 Exit criterion (M4 done)

```
$ forge do "add greet to src/lib.rs"                    # green on Qwen 7B/14B/32B
$ forge do "add greet to src/lib.rs"                    # green on Gemma 4 12B/27B
$ # MCP server declared in ~/.forge/config.toml is auto-discovered:
$ forge do "query the sqlite mcp server for users"      # mcp.sqlite.query available
$ scripts/m0-dogfood.sh                                  # still green
```

All M4 tickets close. CHANGELOG.md documents the surface added on top of
0.1.0.

### 1.3 Explicit non-goals for M4
- ❌ Browser automation (still deferred to M5).
- ❌ ratatui TUI (M5).
- ❌ `cargo publish` (M5).
- ❌ MCP *server* mode (forge exposing its own tools over MCP). M4 is
  client-only.

---

## 2. Crate Layout (additions)

```
crates/
  forge-mcp/                       # NEW — MCP client (JSON-RPC over stdio)
    src/
      lib.rs                       # McpServerSpec, start_mcp_servers
      client.rs                    # McpClient: spawn, handshake, request/notify
      bridge.rs                    # McpTool: adapts McpClient into forge_tools::Tool
      types.rs                     # JsonRpc{Request,Response,Notification,Error}
      error.rs                     # McpError
      test_helpers.rs              # echo_mcp.py for integration tests
  forge-types/
    src/config.rs                  # +McpConfig, +McpServerConfig
  forge-llm/
    src/shim.rs                    # multi-call extraction + token stripping
    src/ollama.rs                  # think=false toggle for Gemma 4
    src/openai_compat.rs           # NEW — OpenAI-compatible chat client
                                   #        (llama.cpp/vLLM/LM Studio/etc.)
  forge-tools/
    src/fs.rs                      # +FsPatch tool + strip_raw_string_wrapper
    src/test.rs                    # fingerprint includes .toml + lockfiles
    src/web.rs                     # +cache_key for web.search / web.fetch
  forge-core/
    src/mode.rs                    # rewritten IMPL_PROMPT (tool-only rules)
    src/run.rs                     # 3-phase dispatch, parallel-safe path,
                                   # green-light auto-exit
  forge-cli/
    src/main.rs                    # MCP server boot in cmd_do
```

---

## 3. Ticket Backlog

#### T42 — `forge-mcp` crate [L]
- JSON-RPC 2.0 client over child-process stdio.
- `McpClient::start(spec)` spawns the server, runs the `initialize` /
  `notifications/initialized` handshake, calls `tools/list`, caches the
  schemas.
- `McpClient::call_tool(name, args)` is the runtime hot path.
- `McpTool` bridges each discovered tool into `forge_tools::Tool` with an
  id of `mcp.<server>.<name>`, conservatively assigning
  `Permissions::network = true` (MCP servers can do anything).
- `start_mcp_servers(&[McpServerSpec])` returns `(Vec<Arc<dyn Tool>>,
  Vec<Arc<McpClient>>)`. Failed servers log a warning and are skipped — one
  bad server can't take down the whole run.
- `Drop` for `McpClient` kills the child process.
- Integration tests use a small `echo_mcp.py` script (skipped when Python
  isn't on PATH).
- **Depends on:** —
- **Status:** ✅ implemented, uncommitted.

#### T43 — Multi-call inline shim [M]
- `extract_inline_tool_calls` now scans for *all* balanced `{...}` blocks in
  the content and returns the list. Any non-JSON prose is returned as the
  new content so the DONE detector still fires.
- Strips leaked chat-template tokens (`<|im_start|>`, `<|im_end|>`,
  `<|im_sep|>`, `<|endoftext|>`) unconditionally — even when the backend
  already produced native `tool_calls`.
- Adds five regression tests (multi-call, multi-call+DONE, leaked tokens
  in inline content, leaked tokens with native calls, leaked tokens around
  prose).
- **Depends on:** —
- **Status:** ✅ implemented, uncommitted.

#### T44 — Parallel read-only dispatch [M]
- `run_inner` splits each iter's tool batch into three phases:
  1. Pre-filter: validate allow-list, budget, PE pre-checks (sequential, cheap).
  2. Dispatch: if **all** approved calls have `!fs_write && !shell`,
     fan out concurrently with `futures::join_all`. Otherwise sequential.
  3. Post-process: log results, append to history, run PE post-checks.
- Read-only fan-out matches the natural pattern of small models that emit
  `fs.read x; fs.read y; fs.read z` in one breath.
- **Depends on:** T43 (so multi-call extraction feeds the parallel path).
- **Status:** ✅ implemented, uncommitted.

#### T45 — Green-light auto-exit + DONE-with-tools handling [M]
- Tracks `consecutive_green: u32`. When the last batch contains a `test.run`
  result with `exit_code = 0` and `failed = 0`, mark the iteration as
  `IterEnd::Done` — small models often satisfy the task without saying the
  magic word.
- When the model emits `DONE` *alongside* tool calls in the same response,
  dispatch the tools then exit (instead of treating it as another loop turn).
- **Depends on:** T43.
- **Status:** ⚠️  implemented but field-test of 2026-05-23 shows the green
  detector misses when `test.run` JSON omits the `failed` field (zero-test
  projects). Fix-up below.

#### T45a — Robust green-light detector [S]
- Replace the substring check (`content.contains("\"failed\":0")`) with a
  proper deserialize-and-inspect of the `TestResult` schema.
- Treat `runner == "cargo" && exit_code == 0 && tests_run == 0` as green
  (the "clean build, no tests yet" case) — matches PE2's existing semantics.
- Add unit + integration tests on `forge selftest` that simulate a no-test
  Cargo project.
- **Depends on:** T45.
- **Status:** ✅ closed 2026-05-24 by the PE2 vacuous-pass guard. PE2 now
  tracks whether `test.run` actually executed ≥1 test after authored test
  code lands, and blocks at `check_final` with an actionable remediation
  (Rust: "add `pub mod <name>;`"; Python: pytest discovery pattern, etc.).
  The detector itself remains a substring check, but the meaningful
  greenlight is now gated by PE2 — vacuous green is no longer reachable.

#### T46 — `fs.write` raw-string wrapper strip [S]
- Gemma 4 sometimes wraps `content` arguments in Rust raw-string syntax
  (`r#"..."#`). `strip_raw_string_wrapper` peels matched `r#` / `r##` /
  `r###` prefixes off before persisting.
- **Depends on:** —
- **Status:** ✅ implemented, uncommitted.

#### T47 — Gemma 4 `think:false` [XS]
- Set `body["think"] = false` in `build_chat_body` when tools are present.
- Disables the model's internal-reasoning channel, which burns tokens
  without contributing to tool calls.
- **Depends on:** —
- **Status:** ✅ implemented, uncommitted.

#### T48 — MCP wired into the agent loop [S]
- `cmd_do` reads `cfg.mcp.servers`, calls `start_mcp_servers`, passes the
  discovered tools to `build_router`.
- `run_task` injects `mcp.*` tool ids into the active mode's `allowed_tools`
  so they aren't blocked by the allow-list check.
- `--allow-network` is required for MCP usage (every `McpTool` declares
  `Permissions::network = true`).
- **Depends on:** T42.
- **Status:** ✅ implemented, uncommitted.

#### T49 — Network-tool cache keys [S]
- `WebSearch::cache_key` hashes `(provider, query, limit, hour_bucket)` —
  same query in the same hour returns the cached result.
- `WebFetch::cache_key` hashes `(url, max_bytes, as_text, four_hour_bucket)`.
- Cuts repeat-call latency for "look up X" tasks the agent does several
  iterations in a row.
- **Depends on:** —
- **Status:** ✅ implemented, uncommitted.

#### T50 — Workspace-fingerprint coverage [XS]
- `collect_rs_files` now includes `.toml`, `Cargo.lock`, `go.mod`, `go.sum`,
  `pom.xml`, `build.gradle` — editing the manifest must invalidate the
  test cache.
- **Depends on:** —
- **Status:** ✅ implemented, uncommitted.

#### T51 — IMPL prompt tightening [S]
- Replace the conversational `IMPL_PROMPT` with a numbered, rule-style
  prompt that says "no prose, only tool-call JSON" and prescribes the
  read → write → test → lint → DONE sequence.
- Add explicit rules: "Never re-write a file that already passes tests" and
  "If you cannot fix an error after one attempt, use web.search".
- **Depends on:** —
- **Status:** ✅ implemented, uncommitted. Field-test shows it nudges Qwen
  toward tool-only output but does not eliminate the rewrite-Cargo.toml
  loop (T45a is the actual fix).

#### T52 — Stream-time token stripping in renderer [S]
- The `StdoutRenderer` currently prints raw stream chunks as the model
  emits them. When chat templates leak, the user sees `<|im_start|>` on
  their terminal even though the parsed content has been cleaned.
- Add an inline filter on the streaming write path that drops the same
  `LEAKED_TOKENS` set as the shim.
- **Depends on:** T43.
- **Status:** 🔴 not started — cosmetic but visible in every Qwen run.

#### T54 — OpenAI-compatible chat client [L]
- New `OpenAiCompatClient` in `forge-llm::openai_compat`. Implements the
  `Client` trait against `/v1/chat/completions`.
- Streaming (SSE) + non-streaming, with the same `ChatChunk` shape as
  `OllamaClient` so the agent loop is backend-agnostic.
- Retries on 5xx and 429 with exponential backoff (3 attempts).
- API-key handling supports literal strings or `$ENV_VAR` references,
  expanded at request time.
- New `LlmBackend` enum in `forge-types::config` (`ollama` | `openai`)
  + `ModelConfig::api_key`. `cmd_do` dispatches on `cfg.model.backend`
  to construct the right `Client`.
- Verified against llama.cpp server, vLLM, LM Studio, OpenRouter,
  Together, Groq.
- **Depends on:** —
- **Status:** ✅ implemented, uncommitted.

#### T55 — `fs.patch` tool [M]
- New `FsPatch` in `forge-tools::fs`. Args: `{path, patches: [{old, new}]}`.
- Each patch's `old` must appear *exactly once* in the file — multi-match
  rejects with a clear error so the model knows to widen the context.
- After all patches apply, the same syntax fuse as `fs.write` runs; if
  the result doesn't parse, nothing is written.
- Cheaper than emitting the whole file via `fs.write` for one-liner edits
  to large files — measurable token savings on big source files.
- Added to `DEFAULT_ENABLED_TOOLS` and the M4 IMPL prompt mentions it.
- **Depends on:** —
- **Status:** ✅ implemented, uncommitted.

#### T56 — Loop-detection safety net [M]
- If the agent writes the same file with conflicting content N=3 times in a
  row, abort with `reason = oscillating_writes`. Cheaper than a budget
  exhaustion and surfaces the actual failure mode to the user.
- Hash each `fs.write { path, content }` pair; track the last K writes
  per path.
- **Depends on:** T45a (so we have a meaningful exit before this kicks in).
- **Status:** 🔴 not started — directly motivated by the 2026-05-23
  dogfood run. Ticket id renumbered to T56.

#### T57 — Policy-verdict feedback loop [M]
- Promote PE blocking verdicts from buried `Role::Tool` error messages
  (previously: `run.rs:952-955`) to first-class `Role::System` turns
  injected at the top of the next iteration, just after compaction and
  before the LLM call. Mirrors the no-progress-nudge pattern.
- Injection is post-compaction so the verdict can't be summarized away
  into the middle of history mid-run.
- Per-`(policy_name, hash(reason))` consecutive-blocks counter; budget
  `budgets.max_consecutive_verdict_blocks` (default 3). On exhaustion
  exit `ExitReason::PolicyViolation`. Counter resets when a verdict
  doesn't fire an iter, so unrelated re-blocks aren't conflated.
- `check_post` blocks queue feedback immediately and increment the
  counter. `check_final` blocks on a clean `Done` / `NoProgress` exit
  also trigger one retry iter — closes the Counter-task gap where PE2's
  vacuous-pass verdict was correct but the agent never got a chance to
  act on it. `MaxToolCalls` / `OscillatingWrites` stay terminal (the
  agent is already failing — retrying wastes cycles).
- Verdict turn text: ``"⚠ Policy `{policy}` blocked your last action:
  {reason}\n\nAddress this before continuing — you have {remaining}
  attempt(s) remaining before the run is aborted."``
- **Touches**: `crates/forge-core/src/run.rs` (loop state, injection,
  retry path, helpers `hash_reason` + `record_verdict_block`),
  `crates/forge-types/src/config.rs` (new `BudgetConfig` field). No
  policy-API change — existing `(String, Verdict::Block { reason })`
  tuple shape is sufficient.
- **Acceptance** (all green on 2026-05-24):
  - check_post block produces a `Role::System` verdict turn in the next
    iter; transcript records both block + reason verbatim.
  - Same `(policy, reason)` blocking 3 iters in a row exits
    `PolicyViolation`, not silent loop.
  - check_final block on Done triggers one in-loop retry; if the next
    check_final allows, exit clean.
  - Different `(policy, reason)` pairs counted independently.
- **Depends on:** —
- **Status:** ✅ closed 2026-05-24 — implemented and merged with 4 new
  tests (unit + end-to-end). All 314 workspace tests green; clippy / fmt
  clean. Direct follow-on to the PE2 vacuous-pass guard from earlier the
  same day.

---

## 4. Dependency Graph

```
T42 (forge-mcp) ─────┐
                     ├─► T48 (MCP wired) ──┐
T43 (multi-shim) ────┤                     │
                     ├─► T44 (parallel)    │
T46 (raw-string)     │                     │
T47 (think=false)    │                     ├─► CHANGELOG / dogfood
T49 (web cache)      │                     │
T50 (fingerprint)    │                     │
T51 (IMPL prompt) ───┤                     │
T54 (openai-compat) ─┤                     │
T55 (fs.patch) ──────┤                     │
                     └─► T45 (auto-exit) ──┘
                              │
                              ├─► T45a (robust detector) ─► T57 (verdict loop)
                              ├─► T52 (renderer strip)
                              └─► T56 (oscillation guard)
```

---

## 5. Risks

| # | Risk | Mitigation |
|---|------|-----------|
| M4-R1 | MCP servers can do arbitrary I/O — granting `network=true` is permissive | Document that only trusted servers should be declared in `[mcp.servers]`; consider a per-server `permissions` block in M5. |
| M4-R2 | The parallel read-only path could hide ordering bugs in tools that have hidden state | All in-tree tools are functionally pure on `args`; MemoTool wraps them, which makes the cache miss/hit pattern visible in the transcript. Only fan out if `!fs_write && !shell`. |
| M4-R3 | `think:false` may be ignored by Ollama versions that haven't picked up the param | The field is silently dropped server-side; no harm. Re-evaluate when bumping the Ollama floor. |
| M4-R4 | Green-light auto-exit could mask "tests pass for the wrong reason" | The PE2 test-first policy still fires at exit; if the model wrote a file but never ran tests, PE2 blocks. Auto-exit is additive. |

---

## 6. Known Issues (post-T48 dogfood, 2026-05-23)

- **Oscillating fs.write loop on Qwen2.5-Coder 32B q5_K_M.** Reproduce:
  fresh empty directory, `forge init`, `forge do "add a function called greet
  that returns 'hello, world' in src/lib.rs"`. The model writes `src/lib.rs`,
  builds a `Cargo.toml`, runs `test.run` (✓ in 75 ms), then alternates
  Cargo.toml between `[package]` and `[package] + [workspace]`. Auto-exit
  doesn't trigger because the test result JSON for a zero-test project
  doesn't contain `"failed":0`. T45a fixes the detector; T53 adds an
  oscillation guard as a backstop.
- **`<|im_start|>` tokens visible in terminal output.** The shim cleans the
  parsed content but the streaming renderer prints raw chunks before
  parsing. T52 adds a stream-time filter.

---

## 7. Definition of Done

M4 is done when:
- ✅ T42, T43, T44, T46, T47, T48, T49, T50, T51, T54, T55 closed and
  committed.
- ✅ T45a closed (PE2 vacuous-pass guard supersedes the substring fix —
  see ticket for rationale).
- ✅ T57 closed (policy-verdict feedback loop; verdicts now drive the
  agent in-loop instead of just informing the user post-hoc).
- ⬜ T52 closed (renderer strips leaked tokens at stream time).
- ⬜ T56 closed (oscillation guard with `reason = oscillating_writes`).
- ⬜ Fresh dogfood: `forge do "add greet to src/lib.rs"` green on Qwen
  2.5-Coder 32B, Qwen 2.5-Coder 7B, and Gemma 4 27B from an empty repo.
- ⬜ CHANGELOG.md documents the new surface.
- ⬜ M5 plan drafted.

# Forge — M3 Implementation Plan

> Two-week stabilization + first user-facing release. `web.fetch`, Java + Kotlin
> test adapters, and `cargo install` polish.

**Status:** Draft v0.1 — 2026-05-23
**Predecessor:** [M2-PLAN.md](M2-PLAN.md) (M0+M1+M2 all closed; live dogfood green)
**Successor:** M4 plan (browser + TUI — drafted at end of M3)

---

## 1. Goal & Exit Criterion

### 1.1 Goal
Take Forge from "code-complete on the maintainer's workstation" to "installable
from `cargo install` and useful on a non-trivial JVM project." Two extra languages
(Java + Kotlin) and one new opt-in capability (`web.fetch`).

### 1.2 Exit criterion (M3 done)

```
$ cargo install --path crates/forge-cli         # works, version 0.1.0
$ forge --version                               # forge 0.1.0
$ cd <java project>; forge do "<fix>"           # passes M2 PE2 via mvn test
$ cd <kotlin project>; forge do "<fix>"         # passes PE2 via gradle test
$ forge do "summarize this URL" --allow-network # uses web.fetch
$ scripts/m0-dogfood.sh                         # still green
```

All M3 tickets close. CHANGELOG.md lists the 0.1.0 surface.

### 1.3 Explicit non-goals for M3
- ❌ Full browser automation — chromiumoxide is heavy and brittle; defer to M4
  with a TS or Python Playwright subprocess (clearer use case in front of us
  after watching real usage).
- ❌ ratatui TUI — the plain `StdoutRenderer` is enough for now; TUI is M4
  polish.
- ❌ Multi-machine memory sync — M4+.
- ❌ Publishing to crates.io — M3 ships `cargo install --path`, not `cargo
  publish` (avoid taking the name before the design is settled).

---

## 2. Crate Layout (additions only)

```
crates/
  forge-tools/
    src/web.rs        # +WebFetch alongside WebSearch
    src/test.rs       # +Maven, +Gradle runners
```

No new crates this milestone.

---

## 3. Ticket Backlog (M3 — 4 tickets)

#### T38 — web.fetch [S]
- New `WebFetch` tool in `forge-tools::web`.
- HTTP GET via reqwest. Args: `{url, max_bytes? = 64KB}`.
- Returns `{status, content_type, body, truncated}`.
- `Permissions::network = true`.
- Added to `NETWORK_TOOL_IDS`, so PE4 enforces `--allow-network`.
- Registered alongside `web.search` only when `--allow-network` is on.
- Unit tests with a stub `Fetcher` trait so we don't need a live HTTP server.
- **Depends on:** —

#### T39 — Maven test adapter (Java) [M]
- `Runner::Maven` variant in `test.rs`.
- Detect `pom.xml` → run `mvn -B test`.
- Parser scrapes `[INFO] Tests run: X, Failures: Y, Errors: Z, Skipped: W`.
- workspace_fingerprint extended to `.java` and `.kt`.
- Unit test: synthetic Maven summary line parses.
- **Depends on:** —

#### T40 — Gradle test adapter (Kotlin / Java) [M]
- `Runner::Gradle` variant. Detect `build.gradle` / `build.gradle.kts`.
- Runs `./gradlew test --console=plain --quiet` (or `gradle test` if no wrapper).
- Parses Gradle's "BUILD SUCCESSFUL" + "X tests completed, Y failed" summary.
- Unit test: synthetic Gradle summary line parses.
- **Depends on:** —

#### T41 — Release polish [S]
- Bump workspace version to `0.1.0`.
- Add `description`, `repository`, `keywords`, `categories`, `license` to every
  crate's `Cargo.toml` so they're valid for `cargo publish` later.
- `cargo install --path crates/forge-cli` produces a working `forge` binary in
  `$CARGO_HOME/bin`.
- New `CHANGELOG.md` with M0/M1/M2/M3 entries.
- **Depends on:** all other M3 tickets

---

## 4. Dependency Graph

```
T38 (web.fetch)        ─┐
T39 (maven)            ─┤
T40 (gradle)           ─┼─► T41 (release polish)
```

All three feature tickets are independent. T41 is the closing seal.

---

## 5. Schedule

| Week | Lands | Validation |
|------|-------|-----------|
| 1 | T38 + T39 + T40 | Unit tests on parsers + fingerprint; web.fetch tested with stub Fetcher |
| 2 | T41 | `cargo install --path crates/forge-cli` produces a working binary; live dogfood still green |

---

## 6. Risks

| # | Risk | Mitigation |
|---|------|-----------|
| M3-R1 | Maven / Gradle summary formats vary by plugin version | Test against the most-common SurefirePlugin / `test {}` task output; document supported versions in M3-DOGFOOD.md when we have one. |
| M3-R2 | `cargo install --path` works in M3 but `cargo publish` will need de-pathing the workspace deps | Keep `path = ...` workspace deps for M3; cut over to `version = ...` only when publishing in M4+. |
| M3-R3 | web.fetch becomes the agent's default "look up info" tool, drowning the LLM in HTML | `max_bytes` arg defaults conservatively (64 KB); body is stripped to text via a simple HTML-to-text pass. |

---

## 7. Open Questions

- **M3-OQ1** — Should `web.fetch` also strip HTML to plain text? **Yes** (reuse
  the `strip_html` helper from `web.search`'s DDG parser). HTML-to-text bumped
  to a v0 implementation in T38.
- **M3-OQ2** — Gradle wrapper vs system `gradle`? **Prefer wrapper** (`./gradlew`)
  if `gradlew` is present and executable; fall back to `gradle` on PATH.

---

## 8. Definition of Done

M3 is done when:
- ✅ All 4 tickets closed.
- ✅ `cargo install --path crates/forge-cli` works from a clean checkout.
- ✅ `forge selftest` + `scripts/m0-dogfood.sh` still green.
- ✅ CHANGELOG.md documents M0–M3.
- ✅ M4 plan drafted (browser + TUI + crates.io publish).

---

## 9. After M3

M4 focus:
- Real browser tool (Playwright subprocess for the polyglot trick: TS/Python
  for the page interaction, Rust for orchestration).
- `ratatui` TUI: mode banner, streaming tokens, tool-call list with status,
  budget meters.
- First crates.io release (`cargo publish`).
- Possibly: multi-machine memory sync (sqlite → external store).

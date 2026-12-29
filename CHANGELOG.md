# Changelog

All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

## [0.66.1] - 2026-12-29

### Changed

- OpenRouter lists Pi, System 1 and one-shot requests under one app, `Daydream` (`https://daydream.tools`).
  Pi runs were listed as `pi` and the rest as `Unknown` (`daydream/config.py`,
  `daydream/backends/pi_extension.ts`).

## [0.66.0] - 2026-12-28

### Changed

- Every complete review scores its confidence from its most severe finding, without a model call: `5` for
  none or `low`, `3` for `medium`, `1` for `high`. The sealed scorer is the new id `rules` with a null
  `model`, so consumers that check `confidence.scorer.id` must accept it. The rationale names the
  severity instead of a readiness label (`daydream/review_enrichments.py`, #2323).

### Removed

- The confidence judge, its rubric, its System 1 question and `DAYDREAM_SYSTEM1_SCORE_CONFIDENCE`
  (`daydream/review_system1.py`, `daydream/committed_review_prompts.py`, #2323).

### Fixed

- One cause is reported once. Discovery and challenge ask for one claim that names every place a cause
  affects, instead of one claim per place, and the final System 1 duplicate check compares confirmed
  claims anywhere in a file rather than only within 2 lines of each other. The kept finding names the
  line of each claim merged into it. The default profile's digest changes, so prior decisions
  from earlier versions are not reused (`daydream/review_profile.py`,
  `daydream/review_confirmed_dedup.py`, #2322).

## [0.65.0] - 2026-12-28

### Changed

- Reviewers see the repository's root `AGENTS.md`, read from the base revision. Outside security and
  data loss, challenge rejects claims that need an unconfigured deployment, a hand-edited link or
  malformed input, that guess how a library behaves, or that `AGENTS.md` says not to fix. The default
  profile's digest changes, so prior decisions from earlier versions are not reused
  (`daydream/review_profile.py`, `daydream/review_dispatch_prompt.py`).

### Fixed

- A review that the model provider refuses because a spending limit or credit balance is used up stops
  with the new `provider_spending_limit` reason instead of `authentication_failure`
  (`daydream/retry.py`, `daydream/review_budget.py`). `daydream improve` marks a plan it blocks as `SPENDING_LIMIT`.

## [0.64.0] - 2026-12-28

### Added

- `CommittedReviewRequest.answered_findings` tells a follow-up review which points earlier rounds
  raised and the reply that settled each. Discovery and challenge still cover the whole change at the
  same severity bar, but are asked not to repeat a point whose answer the captured source supports.
  Titles and answers stay untrusted data, a list over 100 records or 32 KiB is refused, and omitting
  the field leaves prompts unchanged
  (`daydream/review_prior.py`, `daydream/review_dispatch_prompt.py`, #2309).

## [0.63.0] - 2026-12-28

### Changed

- Reviews separate defects in tests from coverage wishes. A test that fails on valid behavior, cannot
  fail or is non-deterministic keeps its severity. A claim that only asks for more tests over sound
  code is `low`, and is not reported when another test layer owns the invariant or it targets a
  defensive branch. Missing tests for a core security boundary or the change's primary contract still
  count in full. For a re-implemented test helper, reviews recommend deletion or the canonical import.
  The default profile's digest changes, so prior decisions from earlier versions are not reused
  (`daydream/committed_review_prompts.py`, `daydream/review_profile.py`, #2310, #2308, #2307).
- Reviews separate findings to resolve from `low` advisory notes. A complete review with only `low`
  findings scores 5 without a judge, and its rationale counts advisory notes apart. Posted reviews
  collect `low` findings in a collapsed advisory section instead of opening threads, and the
  actionable count leaves them out (`daydream/review_enrichments.py`, `daydream/review_publish/`, #2306).
- Development, CI and hosted Pi reviews run on Node 26.15.1 instead of 24.18.1, and hosted reviews
  refuse any other version (`.github/workflows/ci.yml`, `daydream/backends/pi.py`, #2313).

### Fixed

- Reviews of a local checkout no longer refuse repositories over 256 MiB, 100,000 files or 2 GiB of
  Git objects, and capturing one with uncommitted edits hashes its files in one Git process instead
  of one per file. Immutable PR inputs keep their limits (`daydream/git/snapshot.py`,
  `daydream/git/object_store.py`).
- Git is stopped as soon as a review diff passes its 256 MiB limit, instead of producing all of it in
  memory first (`daydream/git/repo.py`, `daydream/git/snapshot.py`).

## [0.62.0] - 2026-12-25

### Added

- Investigation assignments can admit verified claims early via `review_admit` so independent
  challenge workers start in parallel with remaining discovery; continuations preserve admitted
  claims and settled verdicts while keeping `Attempt.progress` separate from cumulative
  `Review.chain_progress` (`daydream/review_engine.py`, `daydream/review_capacity.py`,
  `daydream/review_scheduler.py`, `daydream/committed_review_prompts.py`,
  `daydream/review_dispatch_prompt.py`, #2293).
- Backend lifecycle telemetry records max stdout gap (frozen at `CliProcess.close()`), shortens
  the Pi idle window to 180s, and preserves the first retry error on `StopRecord`
  (`daydream/backends/driver.py`, `daydream/backends/__init__.py`, `daydream/agent_attempt.py`,
  `daydream/review_budget.py`, #2297).
- Backend launch-stage timestamps are recorded and pre-call backoff is skipped when no request
  was sent (`daydream/backends/`, `daydream/agent_attempt.py`, #2288).
- Import resolution adds JS/TS module suffixes and supports additional Python and TypeScript
  import forms (`daydream/import_resolution.py`, `daydream/tree_sitter_index.py`, #2280).

### Changed

- Evidence phase events use a typed Pydantic discriminated union (`PhaseRecord`) with signed
  64-bit `NonNegInt` bounds (`MAX_NONNEG_INT`), required non-empty timestamps across write,
  encode, decode, and `parse_phase_record`, recursion-safe parsing, required System 1 fallback
  reasons, malformed compaction exclusion, and free-form metadata redaction, while continuing to
  read historical `LegacyPhaseEvent` records (`daydream/evidence/models.py`,
  `daydream/evidence/journal.py`, `daydream/evidence/recorder.py`,
  `daydream/evidence/accumulator.py`, `daydream/review_telemetry.py`, #2289).
- Review scheduling replaces `CapacityGate` and pump shadow state with `PriorityLimiter` (#2291),
  replaces the `RLock`-tree `BudgetLedger` with flat `BudgetPool` (#2294), unifies the committed
  review kernel without the `items_file` round-trip (#2290), and moves attempt shadow state onto
  `Attempt` while folding sealing stops once (#2292).
- Findings export emits compact `findings.json` without the byte simulator (#2287) and collapses
  duplicated `Rule*` submission and entry models (#2286).
- The SQL migration lock analyzer is opt-in via `precompiled_analyzers` (#2284), target planning
  hunks share `diff_parser` hunk splitting (#2277), blunt file-LOC and dataclass-field caps are
  removed (#2275), and System 1 helpers and warning-code mappings are deduplicated (#2276).
- `pi_extension.ts` is tested against the pinned Pi package and scrubs oversized-line reads (#2279).

### Fixed

- `DAYDREAM_FANOUT_CONCURRENCY` overrides are honored as a review-wide `PriorityLimiter` ceiling
  across distinct phase backends while unset reviews remain at `FANOUT_CEILING = 10`
  (`daydream/review_capacity.py`, `daydream/committed_review.py`, `daydream/deep/review_terminal.py`,
  #2296).
- Deletion PRs converge cleanly and guide deleted-file citations (#2285).
- AST parsing accepts TypeScript generic tagged templates and Python PEP 696 defaults (#2283).
- `writable_copy` preserves unborn repository object format and deleted-file prior reuse is
  verified (#2278).

## [0.61.2] - 2026-12-24

### Fixed

- A review in a slow or freshly started sandbox no longer fails with `TimeoutError` or
  `StreamStalledError` while the host-tool endpoint or Pi starts. Each now gets about 60 seconds
  instead of 5 and 7, the same allowance as the version check (`daydream/host_tools.py`, #2273).

## [0.61.1] - 2026-12-24

### Fixed

- A hosted review in a slow or freshly started sandbox no longer fails as
  `UnsupportedHostedPolicy` when `node --version` and `pi --version` need more than five
  seconds. Each command now gets up to 60 seconds, and one that still has no answer ends
  the review with a `PiError` (`TIMEOUT`), because it says nothing about the installed version
  (`daydream/backends/pi.py`, #2245).

## [0.61.0] - 2026-12-24

### Changed

- A failed model request that Pi resends itself no longer restarts the invocation. When
  Pi announces the resend (`agent_end` with `willRetry`, which needs the operator's Pi
  `retry` settings enabled), the attempt continues: the failed turn is recorded with a
  `pi_request_retry` diagnostic, its partial text is not output, and the completed turns
  are kept. Without the announcement the turn's error ends the attempt as before. A
  failed turn's error now travels on `TurnEndEvent.error`, and a deadline or tool-limit
  stop later in the attempt records it as the stop's `error`. Retry hints (status,
  `retry-after`) belong to the turn whose request returned them
  (`daydream/backends/_pi_codec.py`, `daydream/agent_attempt.py`,
  `daydream/agent_stream.py`, #2267).

### Removed

- The run-scoped outage circuit. After three retryable failures with no invocation attempt
  completing between them, it refused every retry in the run for 30 seconds, which ended the
  refused invocations with `backend_failure` while the provider was answering the run's other
  invocations. A retryable failure is now retried until its own attempt count or the
  deadline ends it, whatever other invocations did. `retry_suppressed: outage_circuit` is
  still read from earlier results and no longer written. The `outage_circuit` phase event,
  the `daydream.outage_circuit` span event and `config.RETRY_CIRCUIT_*` are gone
  (`daydream/agent_attempt.py`, `daydream/retry.py`, #2264).

## [0.60.0] - 2026-12-23

### Changed

- The prior-review neighborhood digest (`TargetCacheKey.neighborhood_sha256`) is version 2, so
  a key stored by an earlier release never matches. The earlier import resolver missed the
  neighbors described below, which made its keys weaker.

### Fixed

- Reuse of a prior review (`CommittedReviewRequest.prior_decisions`) no longer switches off
  for the whole change when one changed file has no readable imports, such as a changelog,
  JSON, TOML, SQL or `.mjs` file. Before, that file made the import graph incomplete and
  every prior decision was rejected with `graph_incomplete`. Such a file is now a neighbor
  of every target: nothing is reused once it changes or carries an open claim, and it is
  never reused itself. A changed file with a syntax error is treated the same way; before,
  the imports that still parsed were trusted. So is a changed file not parsed within the
  five-second import budget, which bounds the parsing. The `graph_incomplete` rejection
  reason is removed.
- The import graph now resolves TypeScript imports that name an extension: one that names a
  JavaScript extension reaches the sources TypeScript substitutes for it (`./x.js` to `x.ts`,
  `x.tsx`, `x.d.ts`, `x.js` or `x.jsx`; `./x.mjs` to `x.mts`, `x.d.mts` or `x.mjs`), and one
  that names a TypeScript or declaration file (`./x.ts`, `./x.d.ts`) reaches exactly that
  file. A bare import also reaches JavaScript and declaration files (`./dir` to
  `dir/index.js`), and an import that names a directory (`..`, `./`) reaches that
  directory's index. Imports that climb more than one directory (`../../x`) now
  resolve, and imports that leave the repository are dropped. Before, an import that named
  an extension or climbed two directories produced no edge, so batching missed the coupling
  and a reused prior decision could survive a change to a file its target imports, and a
  root-level `../x` resolved to `x` inside the repository.

## [0.59.0] - 2026-12-21

### Changed

- **Streaming challenge floor lane:** Added `SlotPriority.STREAM_FLOOR` (`CROSS < STREAM_FLOOR < DISCOVERY < CHALLENGE < STREAM_CHALLENGE < BACKGROUND`) in `daydream/review_capacity.py` and updated `StreamingChallengePump` (`daydream/review_streaming.py`) so up to `min(2, min(gate.limit(challenge), gate.limit(discovery)) // 4)` active streaming challenge workers run at `STREAM_FLOOR` during discovery backlogs, promoting queued workers as floor slots free and yielding `0` when either backend has `cap < 4` (Closes [#2136](https://github.com/existential-birds/daydream/issues/2136)).
- **Barrierless continuous challenge pool:** Replaced the discovery-to-challenge drain barrier, lockstep `Schedule._challenge` rounds, and `uncommitted_calls()` with one event-driven continuous pool (`daydream/review_streaming.py`) using `BudgetLedger.carve_pool` (`minimum=2, limit=12` streaming on `SlotPriority.STREAM_CHALLENGE`; `minimum=1, limit=None` after promoting to final on `SlotPriority.CHALLENGE` without draining active workers or mutating `.parent`), dispatching single-revision inline revisions and worker retries immediately with per-revision framing tokens and running `dedup_confirmed_claims` only after all workers exit ([#2204](https://github.com/existential-birds/daydream/issues/2204)).

### Fixed

- Added a per-review `(backend_type, model)` fast-route circuit breaker (`FAST_MISSING_OUTPUT_THRESHOLD = 2`) on `System1Hooks` that disables both `discovery_fast` and `challenge_fast` with one `fast_route_disabled` schedule event once threshold `UnsubmittedTurn` failovers occur, while querying live `fast_available("challenge_fast", ...)` availability in `StreamingChallengePump` and `Schedule` ([#2202](https://github.com/existential-birds/daydream/issues/2202)).
- Added pool-safe fast-tier `UnsubmittedTurn` failover (`daydream/review_attempt_dispatch.py`) so unsubmitted `discovery_fast` and `challenge_fast` turns refund unspent calls, restore uncapped limits and pooled sibling reserves (`BudgetLedger.cap_remaining`), and escalate cleanly to the primary route on remaining work (Part of [#2202](https://github.com/existential-birds/daydream/issues/2202)).
- Added a per-review, per-`kind` (`discovery` vs. `challenge`) 6-outcome sliding-window timeout circuit breaker on `OneShotPool` that trips at 3 per-call timeout escalations (excluding `deadline_expired` hard stops), emits one `one_shot_circuit_open` schedule event, and bypasses `OneShotHttpBackend` for subsequent dispatches of that `kind` ([#2205](https://github.com/existential-birds/daydream/issues/2205)).
- Omitted unused `assignment.catalog` metadata from stateless one-shot prompts and gated prompts exceeding `OneShotConfig.max_prompt_bytes` (`36 * 1024`, `None` disables) in `prepare_one_shot_attempt` before budget carving, dispatch announcement, or HTTP POST, caching supplied target context for multi-turn fallback (Part of [#2205](https://github.com/existential-birds/daydream/issues/2205)).
- `ScheduleBudgets.carve()` now gives every review phase (`investigation`, `local`, `challenge`) the single productive window deadline `D` (aliasing `local` to `investigation` when unsplit and removing the `3W/8` / `W/2` sub-deadlines and dead `challenge_s`, `cross_assignment_s`, `protected_challenge_s` reserve fields), `BudgetLedger._child()` and `anchor()` require `<` rather than `<=` to claim `deadline_owner`, and `BudgetLedger(..., started=started)` eliminates pre-carve clock-anchor drift with `spent` clamped at `0.0` (Part of [#2136](https://github.com/existential-birds/daydream/issues/2136)).
- Wall-expired committed-review dispatches are now refused via attempt-owned `committed:<kind>` `AttemptRecord`s before slot entry, trajectory forking / prompt setup, and post-one-shot multi-turn continuation without mutating shared parent ledgers, and pre-skipped `PriorityBatch` reservations are released via `PriorityBatch.skip()` so lower-priority lanes do not stall ([#2203](https://github.com/existential-birds/daydream/issues/2203)).

## [0.58.0] - 2026-12-21

### Added

- `ReviewSummary` schema version `2` (`review-summary.json`): phase `reasoning_tokens` and `cache_write_tokens`, target skip counts (`host_binary`, `host_non_behavioral`, `host_cached_unchanged`, `system1_skipped`) and `duplicate` claim counts, and a bounded, sanitized `runtime_telemetry` section with whole-review token totals and `cost_source` (`reported`/`estimated`/`mixed`/`none`), total and per-phase timing, cumulative retry backoff, observed streaming `ttft_ns` median/max, compaction count, one-shot escalation counts by bounded reason, a System 1 call/error/latency/triage summary, and redacted enrichment/System 1 warning codes. `System1Client` emits bounded `system1_call` evidence and `daydream.system1.call` span events; enrichment and System 1 failures emit `diagnostic_warning` events and redact logged exception text ([#2181](https://github.com/existential-birds/daydream/issues/2181)).
- `StopRecord` optional lifecycle fields (`expired_stage`, `returncode`, `stdout_eof`, `lines`, `elapsed_s`) and `retry_suppressed` (`possibly_accepted`/`fatal_error`/`outage_circuit`), omitted from serialized JSON when unset so `SealedReview` version `3` output stays backward-compatible. `OutageCircuit` transitions emit identified `outage_circuit` phase/span events and retry waits emit `retry_backoff` evidence without raw monotonic timestamps ([#2181](https://github.com/existential-birds/daydream/issues/2181)).
- `OneShotHttpBackend` honors finite non-negative provider-reported `usage.cost` (`cost_source: "reported"`) before falling back to static estimates, emits per-turn `generation` metadata (`response_status`, allowlisted redacted `response_headers`, `upstream_provider`, `sampling`) on 200 and non-200 responses without fabricating `ttft_ns`, classifies bounded escalation reasons, and adds `z-ai/glm-5.3-flash` fallback pricing ([#2181](https://github.com/existential-birds/daydream/issues/2181)).
- OTLP run tracing honors `RunTelemetryIdentity.trace_id` through the owned provider's ID generator (root `parent` remains `None` and ambient context stays blocked) and optional explicit W3C `traceparent` remote parenting on a fresh context; committed reviews resolve the effective hosted telemetry before opening the trace, and attempt spans carry last-observed `daydream.ttft_ns`, `daydream.upstream_provider` and `daydream.response_status` ([#2181](https://github.com/existential-birds/daydream/issues/2181)).

### Changed

- Retry backoff treats a server `Retry-After` as the floor of its capped exponential jitter instead of the whole wait, so a provider that advertises one second during a rate-limit burst is no longer retried one second later. A rate limit no longer counts toward the outage circuit and is not refused by it, so siblings rate-limited together each back off and retry instead of all but one failing. The wait is credited back to the wall budget: every deadline of the invocation's `BudgetLedger` tree and the review's finalization allowance move out by the time waited (overlapping waits count once). `DAYDREAM_RETRY_WAIT_CREDIT_S` caps the credit in seconds; a hosted review credits nothing unless its operator environment sets it. `RetryPolicy` gains `wait_credit_s`, and `ReviewProgram.finish` is replaced by the live `Schedule.finish`.
- Active claims capacity (`Review._install`) now uses incremental O(1) export-exact byte accounting (`committed_export_envelope_bytes` and 4-space-indented `committed_finding_export_bytes`) aligned with `MAX_ARTIFACT_BYTES = 1_048_576`, measuring only `unresolved`/`confirmed` claims without verdicts so `rejected`/`duplicate` verdicts free capacity and non-growing batches (`claims=[]`, verdict-only, or shorter prose) always install, rejecting over-cap additions with actionable `HostToolRejected(code="claims_capacity_exceeded")` ([#2200](https://github.com/existential-birds/daydream/issues/2200)).
- On a split committed review `cross_assignment` now runs beside local discovery from the start instead of waiting for decided boundary targets: targetless, on its protected `X` calls, reserving its capacity before discovery. One attempt covers every four planned batches (each told its share of the changed files in `work.cross_scope`), and the phase completes only when every attempt is accepted. `BudgetLedger.carve_isolated` is removed; local work is already limited to `I - X`.
- Discovery target planning splits any diff hunk over 24 KiB (including large newly-added files) into balanced contiguous sub-hunks, packs batches within a fixed 32 KiB cap, isolates test files over 24 KiB from production batches, and orders production batches before test-only batches within each risk tier ([#2184](https://github.com/existential-birds/daydream/issues/2184)).
- `UsageLedger.usage()` and `FinalizedReview.usage`/headless `ReviewResult.usage` now include observed `reasoning_tokens` and `cache_write_tokens` (absent stays omitted, observed zero stays zero); evidence `final_metrics` keeps Harbor ATIF top-level totals and emits those totals in `final_metrics.extra` alongside folded-fork scope labels, preserving ATIF v1.7 validation ([#2181](https://github.com/existential-birds/daydream/issues/2181)).

### Fixed

- `HostToolBinding` bounds consecutive mutating submission rejections (`structured_output`, `review_admit`) at `CONSECUTIVE_SUBMISSION_REJECTION_LIMIT = 4` (reset on any accepted mutating call) and fails closed with `HostToolFatal(code="evidence_incomplete")` mapped to `ReasonCode.EVIDENCE_INCOMPLETE`, while reserving `PROTECTED_DENIAL_LIMIT = 32` for `_deny_protected()` ([#2200](https://github.com/existential-birds/daydream/issues/2200)).
- Incremental `discovery`/`follow_up` attempts that admit every target via `review_admit` and then stop or fail unaccepted now stay unfinished (`unrecovered_discovery_attempt`) in `Review.unfinished()` and `_phases()` while preserving admitted claims for challenge ([#2200](https://github.com/existential-birds/daydream/issues/2200)).
- Review sealing (`daydream/review_sealing.py`, re-exporting `seal` in `daydream/review_planning.py`) now filters recovered attempt and phase host stops through a single `_unrecovered_phase_stops` helper across `phases[*].reason_codes`, `terminal_result.reason_codes`, and `terminal_result.cause` (requiring `disposition != "unresolved"` in `_claim_settled`, keeping failed incremental `review_admit` attempts unrecovered even when all targets are covered, and excluding targetless overlapping `cross_assignment` stops from `discovery`), selects `terminal_result.cause` via 4-tier precedence (`INTERRUPTION` → non-`cleanup` global stops with `source_integrity` priority → unrecovered phase stops with budget priority → `cleanup` → `None`), and preserves all `global_stops` reason codes on `no_diff` ([#2201](https://github.com/existential-birds/daydream/issues/2201)).

## [0.57.0] - 2026-12-18

### Added

- `OneShotConfig.reasoning_effort` (forwarding provider-appropriate `reasoning` / `reasoning_effort` wire fields on one-shot completions), 2-shot frozen-blob `need_more_context(paths, symbols)` fulfillment (`daydream/context_fulfillment.py`), and deterministic tree-sitter coordinate-skeleton extraction for 1-shot grounded sequence diagrams (`daydream/review_diagram_skeleton.py`).
- `CommittedReviewRequest.prepared_source` and `daydream.git.snapshot.validate_prepared_immutable_source`: optional single-pass `IsolatedRepo` handoff for hosted immutable reviews so callers that already unpacked and verified a frozen bundle can reuse it across precompilation, target cache keys, and `run_committed_review` without re-unbundling, while preserving confinement, inert Git environment, identity, and live integrity validation.

### Changed

- **Streaming discovery-to-challenge DAG and parallel cross-assignment overlap:**
  - Added an event-driven streaming micro-challenge pump (`daydream/review_streaming.py`) that dispatches fresh-context 1–3 claim micro-challenges on the isolated challenge reserve (`T' - I`) as soon as discovery admits unresolved revision-1 claims, running concurrently with remaining discovery/follow-up/cross-assignment under strict `uid@rev` ownership locking before the final challenge pass and confirmed-set dedup.
  - Pre-inlined deterministic cross-batch boundary excerpts (`coupled_batch_pairs`) and overlapped `cross_assignment` on its protected `X`-call reserve with trailing decoupled local batches, with bounded overlap follow-up recovery when targets remain undecided.
- **Confirmed-set deduplication, side-aware incremental challenge triage, and inline cross-assignment targets:**
  - Added post-challenge confirmed-set deduplication (`System1Hooks.dedup_confirmed_claims` / `Review.mark_confirmed_duplicate`, recording `host:dedup`) over confirmed findings from distinct challenge attempts, preserving same-attempt confirmations and guarding by file, `rule_id`, line/range overlap, and evidence `side` (with an optional sub-second System 1 semantic pass lazily capped at `MAX_DUPLICATE_PAIRS`).
  - Extended `System1Hooks.challenge_triage` and `prepare_challenge_triage` to triage newly arrived unowned pending claims incrementally against prior pending claims, emit `evidence_sides` on duplicate-pair briefs, merge overlapping clusters, and evict stale clusters and `fast_rejected` entries on revision; fixed `find_cross_batch_edges` to skip self-edges and co-located endpoints across hunk-split batches.
  - Added `StageInputs.fits_inline_batch` and pre-inlined `cross_assignment` targets in `compose_first_message` whenever undecided targets fit within one inline batch's file-count and byte bounds.
- **Enriched first-message target context:**
  - Extended `supplied_target_context` (`daydream/target_context.py`) with pre-change `side="old"` definitions, enclosing container headers, bounded AST-verified direct callers (`tree_sitter_index.call_sites` / `first_call_line`), and matching test snippets, scaling per-target budgets up to 24 KiB within the 32 KiB message cap.
- **Concurrent multi-batch discovery (`B >= 2`) and risk/LPT batch ordering:**
  - Lowered the decomposition threshold in `ScheduleBudgets.carve()` from `B > 4` to `B >= 2` whenever `I - X >= MIN_WORK_CALLS * B` (preserving the single-batch fast path for `B == 1`), so 2–4 batch PRs immediately fan out concurrently across the shared `CapacityGate`.
  - Ordered decomposed discovery batches by hybrid `(risk_tier, -diff_bytes)` (Longest-Processing-Time-first within each risk tier, prioritizing hard-denied paths first when System 1 is off) and extracted lazy `OneShotPool` management into `daydream/review_oneshot.py`.
- **1–2 turn one-shot collapse:**
  - Pooled one shared HTTP/2 `httpx.AsyncClient` per review in `OneShotHttpBackend` (closed cleanly on review end), added automatic Turn-2 frozen context fulfillment for `need_more_context(paths, symbols)` on the identical `[system, user]` KV prefix before escalating to multi-turn, and raised default `OneShotConfig.max_discovery_bytes` to 32 KiB.
  - Switched eligible sequence diagrams to a 1-shot coordinate-skeleton completion (routing through the pooled `OneShotHttpBackend` when configured and not phase-overridden, falling back cleanly to the model backend and multi-turn exploration when skeleton extraction is insufficient) while preserving all grounding, single-repair, floor, and rendering invariants.
- **Committed-review infrastructure fast path:**
  - Cached per-revision `git ls-tree -r -l` inventories and replaced per-file `git cat-file blob` spawns in `read_blob()` with a thread-safe persistent `git cat-file --batch` worker (`daydream/git/blob_reader.py`) with bounded EOF restart and explicit `IsolatedRepo.close()` teardown.
  - Replaced the `Review._checking` lock convoy with single-flight coalescing, propagated off-loop `McpHostEndpoint.admitted()` validation failures without synchronous event-loop fallback, and cached verified `.git/index` bytes in `IsolatedRepo.validate()` (with `--no-optional-locks` and upfront stat-cache population) while preserving full SHA-256 canonical `diff.patch` revalidation in `StageInputs.revalidate()`.
  - Cached verified `node --version` / `pi --version` probes in-process by command, resolved binary identity (`path`, `dev`, `ino`, `mtime_ns`, `size`), and `PATH` in `PiBackend`.
  - Enabled `executionMode: "parallel"` in `pi_extension.ts` strictly for read-only non-mutating host tools (`review_source`), keeping `review_admit` and `structured_output` strictly `"sequential"`.
  - Parallelized independent post-confidence enrichments (`risk`, `change_summary`, `diagram`) in `Enrichments.run()` with `anyio.create_task_group()`, `CapacityGate` enforcement, isolated sibling evidence forks for model-backed calls, and preserved failure isolation and budget reserves.
  - Extended shared per-round host framing tokens to sibling `challenge` rounds and stabilized `captured_root` in the dispatch assignment JSON to a deterministic canonical root (`"/workspace"` for virtualized/one-shot backends and `"."` otherwise) to maximize KV prompt-cache prefix hits.
- Parallel committed-review `discovery` and `follow_up` rounds now share their local tool-call
  surplus across siblings while reserving `MIN_WORK_CALLS = 2` starts per assignment (including
  queued work and inline one-shot continuations) and protecting each final `structured_output`
  submission, replacing fixed equal and risk-weighted discovery call splits
  ([#2135](https://github.com/existential-birds/daydream/issues/2135)).
- Pooled `work_round` events record `shared_calls`, `minimum_per_assignment` and
  `allocations: []`, while pooled `work_dispatch` events and sealed `AttemptRecord`s record
  `allocation: null` with the original `assignment_id` preserved across inline continuations.
- Default discovery instructions now stop on verified evidence completeness rather than
  directing agents to spend most of their allowance.

### Removed

- Unused `psutil` runtime dependency and `types-psutil` development dependency
  ([#2183](https://github.com/existential-birds/daydream/issues/2183)).

## [0.56.0] - 2026-12-15

### Changed

- Committed-review discovery now checks each target against named review areas
  (correctness, completeness, companion changes, contracts, failure handling, security,
  performance, tests, documentation, maintainability and unexplained additions) and asks
  for every supportable problem, including low-severity ones, instead of only the most
  serious. Challenge no longer rejects a real claim for being minor, and treats the
  same defect at two places as two claims. The default profile's digest changes, so
  earlier cached target decisions are not reused.

## [0.55.2] - 2026-12-15

### Changed

- Pull requests run the same [`make check`](CONTRIBUTING.md#everyday-commands-and-the-required-gate)
  as the local pre-push hook. The suite no longer runs again after merge, and
  each run executes the release tests once.
- The test suite no longer calls openrouter.ai. Any test that resolves or connects
  beyond this host now fails, so live endpoints can't creep back in
  ([#2164](https://github.com/existential-birds/daydream/issues/2164)).

## [0.55.1] - 2026-12-15

### Fixed

- Pi now records the final tool schemas sent to OpenAI Chat Completions, OpenAI Responses and
  Anthropic Messages providers, including changes to required inputs
  ([#2156](https://github.com/existential-birds/daydream/issues/2156)).

## [0.55.0] - 2026-12-15

### Added

- **Offline System 1 calibration ([#2157](https://github.com/existential-birds/daydream/issues/2157)):**
  Hosted runs retain target, claim and cross-assignment decisions in shadow mode. Score a
  [frozen snapshot](docs/runbooks/record-dataset.md#frozen-system-1-calibration) with `calibrate-system1 --recorded`
  to compare those predictions with challenger verdicts and harvested finding judgments separately.
- **Host-supplied `repository_rules` and `rule_id` citations on committed reviews ([#2147](https://github.com/existential-birds/daydream/issues/2147)):**
  `CommittedReviewRequest.repository_rules` accepts a validated, bounded list of `{id, statement, scope}` repository
  rules (`daydream/repository_rules.py`, validated before source capture or any model call). Matching rules are
  injected per dispatch into standing review instructions only where their glob `scope` matches an assigned changed
  file (and withheld from recorded evidence/spans via `recorded_system_prompt`), with a content-free `{count, bytes,
  sha256}` descriptor recorded in `settings["repository_rules"]`, `assignment.profile`, and
  `PriorReviewDecisions.repository_rules_sha256`. Claims may cite a supplied `rule_id` (unknown ids are rejected at
  admission and never published), carried onto `ClaimPayload`, `Claim`, `ReviewFinding`, and findings export schemas
  `10` (ordinary) and `11` (immutable) with `rule_id` (`null` when absent) on every entry while keeping schemas `8`
  and `9` readable and leaving prompts, digests, and exports byte-identical when `repository_rules` is absent or empty
  ([docs/runtime.md](docs/runtime.md#repository-rules)).
- **Migration lock analysis for committed reviews ([#2137](https://github.com/existential-birds/daydream/issues/2137)):**
  each changed `.sql` migration is split into the transactions PostgreSQL runs, and a transaction that takes ACCESS
  EXCLUSIVE on more than one table, or rewrites rows while holding one, reaches its reviewer as a host-verified
  diagnostic, together with any repository SQL (code string literals included) that takes the same tables in the
  reverse order ([docs/runtime.md](docs/runtime.md#committed-review-requestresult)).

### Fixed

- [#2156](https://github.com/existential-birds/daydream/issues/2156) Request evidence now includes
  Pi's ordered tool declarations and records an empty tool list for one-shot HTTP requests.
- **Source capture survives Git's background maintenance ([#2048](https://github.com/existential-birds/daydream/issues/2048)):**
  the object-store copy reads only loose objects and pack pairs (never `maintenance.lock`, temporary files or derived
  indexes), hard-links them where the filesystem allows, and repeats its walk when a concurrent repack or prune
  removes a listed file, so a review started right after a commit no longer fails with a layout error. The test
  suite turns background maintenance off.

## [0.54.0] - 2026-12-14

### Changed

- **Distribution renamed from `daydream` to `daydream-review` for PyPI publication:** The Python import package
  (`daydream`) and CLI command (`daydream`) are unchanged; `0.54.0` is the first release published to PyPI as
  `daydream-review`. Because `uv tool` names tools after their distribution, existing `daydream` tool installs
  will clash on the `daydream` command—migrate by uninstalling the old tool and installing `daydream-review`:

  ```bash
  uv tool uninstall daydream
  uv tool install daydream-review
  ```

## [0.53.0] - 2026-12-14

### Changed

- **Hosted committed reviews default to `deepseek/deepseek-v4.1-flash-1214`:** `CommittedReviewRequest.model` now
  defaults to the new DeepSeek V4.1 Flash checkpoint, and `daydream.pricing.MODEL_PRICES` prices it at `$0.10`
  input and `$0.40` output per 1M tokens (cached input falls back to the input price). `1017` pricing is retained
  for existing runs.

### Fixed

- **Bounded host-tool validation rejections without echoing extra keys:** `host_tool_state.rejection()` no longer
  echoes untrusted `extra_forbidden` key names in validation rejections—reporting `"unexpected field"` at the
  declared parent location instead—and packs whole error details within `MAX_REJECTION_BYTES` (raw and
  post-redaction) with a clean fallback instead of clipping mid-token.
- **Review-wide aggregate concurrency and priority across distinct phase backends ([#2133](https://github.com/existential-birds/daydream/issues/2133)):**
  `CapacityGate` now enforces aggregate concurrency limits and discovery/challenge slot priority across all backends
  bound to a review rather than per backend instance, preventing concurrent `change_summary` runs on a distinct phase
  backend from starting while priority batches are queued or exceeding the active fan-out limit.
- **Bounded, non-echoing enrichment validation rejections ([#2132](https://github.com/existential-birds/daydream/issues/2132)):**
  Enrichment schema rejections omit untrusted extra field names (top-level and nested) instead of echoing them, and
  enforce `MAX_REJECTION_BYTES` (accounting for redaction and `; +N more` suffixes) from the first error onward,
  falling back to a concise generic schema error rather than overflowing or clipping mid-item.

## [0.52.0] - 2026-12-14

### Changed

- **CLI command discovery:** `daydream --help` (and `--help-all`) lists the commands (`review`, `setup`,
  `post-findings`, `evidence` and installed plugin verbs such as `improve`) with one line each.
  `daydream improve` without the `daydream-improve` plugin prints an install hint and exits 2 instead of
  reviewing a directory named `improve`. `daydream improve --help` shows common options and
  `--help-all` the advanced run flags, like review. Run-info summaries move to
  `daydream evidence summarize PATH`; `daydream summarize` remains a hidden alias with the same behavior,
  and the agent's `daydream search` helper is no longer listed in help.
- **One review spelling:** help and docs spell a review `daydream review [TARGET]`. `--review` and bare
  `daydream [TARGET]` still work; `--review` is no longer listed in `--help` or `--help-all`.
- **Default review target:** without `TARGET`, a review covers the top level of the Git repository
  containing the current directory instead of prompting for a directory; outside a Git repository it
  exits 1 with an error.
- **Prompts off without a terminal:** first-run docs drop `--non-interactive`, which stays accepted,
  because prompts are already off without a TTY or when `CI` is set.
- **Smaller default help:** `--review-profile` and `--reasoning-effort` move to `--help-all`; both parse
  as before.
- **Capture store:** `--capture-data [DIR]` takes the local store directory (default
  `~/.daydream/dataset`). `--dataset-store DIR`, `--no-capture-data` and `--no-tracing` stay accepted with
  unchanged behavior but are hidden from `--help` and `--help-all`, so existing automation such as
  `--capture-data --dataset-store DIR` keeps working.

### Removed

- **Review report cleanup:** the end-of-run "Cleanup review output after completion?" prompt and the
  `--cleanup` / `--no-cleanup` flags are gone. Daydream never deletes `.review-output.md`; remove it
  yourself when you no longer need it. Scripts that pass either flag must drop it; embedders lose
  `Presentation.cleanup`.
- **`--trace-content`:** set `DAYDREAM_TRACE_CONTENT=metadata` (or `full`) instead.
- **`--copy PATH`:** list ignored support files under `[workspace] copy` in the repository config instead.
  Embedders lose `FixLoopMode.copy` for the same reason.
- **`--worktree`:** a local review runs in the checkout; `--branch BRANCH` still reviews `origin/BRANCH` in
  an ephemeral worktree.

## [0.51.0] - 2026-12-14

### Changed

- **Batched independent read-only lookup guidance in cross-assignment review ([#2134](https://github.com/existential-birds/daydream/issues/2134)):**
  Appended guidance to the stable `cross_assignment` system instructions advising models to issue known independent
  read-only lookups together in one generation when the backend supports multiple calls, wait before dependent
  lookups or continuation cursors, inspect returned results before relying on them, and submit `structured_output`
  alone, while keeping separate call charging, correlation, source validation, and fresh challenge unchanged.
- **Concurrent change-summary generation during discovery ([#2133](https://github.com/existential-birds/daydream/issues/2133)):**
  When a review requests a change summary and both discovery and summary backends allow concurrency (`>= 2`), the
  scheduler starts the summary in a forked trajectory as soon as a spare slot opens during discovery while giving
  discovery and fresh challenge strict slot priority, preserving serial fallback, budget bounds, cancellation/join
  semantics, and single-owner sealing.
- **Clearer change-summary writing targets and field-indexed rejections ([#2132](https://github.com/existential-birds/daydream/issues/2132)):**
  The change-summary prompt now gives explicit character targets with headroom under the schema limits (<= 350 / 600
  for `overview`, 1–8 `key_changes` bullets of <= 150 / 240, and <= 120 / 200 per file description) derived from the
  enrichment models. Validation rejections report all failing fields and indices compactly without echoing repository
  or submitted content, preserving strict plain-text, redaction, path, count and length validation.

## [0.50.1] - 2026-12-13

### Security

- **The headless result file is redacted ([docs/headless.md](docs/headless.md#result-file)):** `--result-out`'s
  `findings` pass the redaction policy evidence records do, so a credential or the value of a secret-named
  environment variable quoted in a finding no longer reaches the file in clear text.

## [0.50.0] - 2026-12-13

### Added

- **Supported headless review contract ([docs/headless.md](docs/headless.md),
  [#2122](https://github.com/existential-birds/daydream/issues/2122)):** A local `--review` pinned with
  `--approved-head-sha` in place (without `--branch`, `--pr-number` or `--worktree`) runs offline from GitHub (no API request, `gh` run or credentials) and has no post, fix or
  commit side effects. New flags: `--expected-diff PATH` refuses a diff that is not byte-identical to the expected
  one, `--author-description-file PATH` supplies the frozen author description, and `--result-out PATH` writes the
  versioned `daydream.review-result.v1` result file (state, analysed base/head/merge base/diff key, reason codes,
  retained findings, usage, exit code) after evidence is sealed. SIGINT and SIGTERM seal evidence, write a
  `cancelled` result and exit 130. Evidence documents now carry `schema_version: "daydream.evidence.v1"` in their
  `open` record (earlier documents read as the same format), and the `daydream.run.v6` run record and the
  compatibility rule for all three formats are documented.

- **ATIF export package ([docs/headless.md](docs/headless.md#export-as-atif),
  [#2123](https://github.com/existential-birds/daydream/issues/2123)):** `daydream-atif export RUN_DIR OUT_DIR`, a
  workspace package released with core, writes a run directory or a `daydream.run.v6` run record as
  Harbor-compatible `ATIF-v1.7` from the documented evidence format alone. CI checks every export of an offline
  review with Harbor's own validator and usage reader.

- **Public embedder helpers for prior target caching and precompiled context:** Promoted `build_import_graph` in
  `daydream/review_prior.py` (replacing internal `review_planning._import_graph`) and `file_lines` and
  `validate_precompiled_block` in `daydream/review_precompiled.py` to public APIs so embedders do not import private
  underscore helpers.

### Changed

- **BREAKING — pinned local reviews review the committed head offline:** `--review --approved-head-sha SHA` on a
  checkout now reviews the committed `HEAD` against the base and excludes uncommitted and untracked edits (it
  previously reviewed them with the commits); run in place, it no longer resolves a GitHub identity, validates App
  credentials or discovers the branch's open PR. Migration: commit the edits you want reviewed before pinning, or
  drop `--approved-head-sha` to review the working tree; pass `--pr-number` for a review bound to a pull request.
- **BREAKING — ATIF export moved to `daydream-atif`:** The unpackaged `tools/harbor_export/` script and its vendored
  copy of Harbor's models are gone. Subagent files are named from the fork's trajectory id for either input, not from
  the fork document's file name, and an export refuses to replace an existing file. Migration: install the package
  at the matching release tag ([docs](docs/headless.md#export-as-atif)) and run `daydream-atif export INPUT OUT_DIR`
  instead of `python -m tools.harbor_export.harbor INPUT OUT_DIR`, into a directory without earlier trajectory files.
- Pi host tools now require Pi `1.10.0`. Upgrade from `1.6.0` before running bound reviews.
  Hosted reviews still require Node `24.18.1`.

### Fixed

- **Hunk-split (`part:NNNNNN`) open-claim neighbor invalidation in `daydream/review_prior.py`:** Clarified `TargetId`
  annotations on `PriorTargetDecision.target_id` and `PriorReviewDecisions.open_claim_targets`, mapped
  `open_claim_targets` through `prior.targets` in addition to current `inputs.targets` so 1-hop neighbors of a
  hunk-split file with an open claim still fail closed when `part:NNNNNN` IDs renumber across pushes, and failed closed
  globally (`unresolved_open_claim_target`) when a `part:NNNNNN` entry in `open_claim_targets` is absent from
  `prior.targets`.

## [0.49.0] - 2026-12-09

### Added

- **Opt-in `precompiled_context`, `prior_decisions`, and stateless `one_shot` fast path on `CommittedReviewRequest`:**
  Added three engine seams for lower-cost committed reviews while keeping the multi-turn review loop as the default:
  1. **Bounded `precompiled_context` (`daydream/review_precompiled.py`, `daydream/review_dispatch_prompt.py`):**
     Accepts up to 64 embedder-supplied `PrecompiledContextBlock` entries
     (`caller`/`callee`/`interface`/`diagnostic`/`context`, up to 8 KiB per block or 2 KiB per diagnostic) anchored to
     `(path, side, source_range)`. Validates fail-fast before capture, verifies confinement and exact frozen line
     slices via `SourceResolver` (dropping stale/forged/out-of-range blocks fail-closed), records a content-free
     descriptor in `settings["precompiled_context"]`, and injects deduplicated host-token-framed blocks into discovery,
     follow-up, and challenge dispatches within a 32 KiB metadata+body budget.
  2. **Fail-closed `prior_decisions` (`daydream/review_prior.py`, `HostCachedUnchangedDecision` in `SealedReview` v3):**
     Accepts `PriorReviewDecisions` for incremental delta reuse and admits `status: "host_cached_unchanged"` only
     when `graph_complete=True`, profile and operator-instruction digests match, the prior decision carried a reusable
     status (`reviewed` or `host_cached_unchanged`), current and pre-rename paths are outside `HARD_DENY_GLOBS` and
     open-claim neighborhoods, and exact diff and 1-hop frozen-blob neighborhood SHA-256 digests
     (`compute_target_cache_keys`) match verbatim. Excluded from System 1 triage, batches, and `scale`, recorded in
     `settings["prior_decisions"]`, and rendered in `render_committed_review`.
  3. **Opt-in stateless `one_shot` fast path with inline escalation (`daydream/backends/openai_compat.py`,
     `daydream/review_oneshot.py`):** Accepts `OneShotConfig` for eligible single-batch discovery and fully
     pre-inlined challenge dispatches through a strictly lazy OpenAI-compatible `httpx` backend (`OneShotHttpBackend`)
     recording full `daydream.run.v6` evidence. A structured `need_more_context` response or HTTP/schema/host-tool
     rejection escalates atomically inline to the multi-turn backend (partial submissions retain admitted items and
     escalate only undecided targets/claims), while tool/wall budget exhaustion, interruption, source-integrity errors,
     and indeterminate post-acceptance host-tool fatals fail closed
     ([docs/runtime.md](docs/runtime.md#assignment-policy-and-work),
     [#2114](https://github.com/existential-birds/daydream/issues/2114)).
- **BREAKING — deterministic `host_non_behavioral` pre-skip (`SealedReview` schema v3):** Added fail-closed,
  zero-LLM-call host classification (`daydream/non_behavioral.py`) before System 1 triage and batching for provably
  non-behavioral modified regular (`100644`) text files: explicit lockfiles, `*.snap` snapshots, allowlisted
  documentation (`.md`/`.rst` standard repository docs or `docs/`/`doc/` files excluding test paths, dot-prefixed
  directories, and the reserved agent/skill/rules/prompt/system/fixture/testdata/snapshot/golden/mock/template
  directories and filename stem prefixes defined in `daydream/non_behavioral.py`), and supported tree-sitter
  languages (`.py`, `.ts`, `.tsx`, `.js`, `.jsx`, `.go`, `.rs`) where both frozen `old` and `new` blobs parse with
  zero syntax errors and have identical shape- and byte-preserving CSTs after stripping only non-directive comments
  and line continuations. Hard-denied paths (`HARD_DENY_GLOBS`, now owned by `daydream/repository_paths.py`),
  non-allowlisted or reserved documentation files, recognized directive/doc/linter/type-checker/formatter/cgo
  comments, renames, copies, additions, deletions, executable files, mode changes, unknown languages, and parse
  errors always fail closed to normal review. Added `HostNonBehavioralDecision` (`status: "host_non_behavioral"`,
  `category`, `reason`, `evidence_refs`) to `TargetDecision`, `COVERED_STATUSES`, `HOST_STATUSES`, and
  `render_committed_review`, and bumped `SealedReview.schema_version` and `ReviewSummary.result_schema_version` from
  `2` to `3` ([docs/runtime.md](docs/runtime.md#assignment-policy-and-work),
  [#2113](https://github.com/existential-birds/daydream/issues/2113)).
- **Per-phase `(provider, model, thinking)` overrides on `HostedReviewPolicy`:** Added optional `thinking` and
  `phases: Mapping[HostedPhase, HostedPhaseOverride]` (`discovery`, `discovery_fast`, `cross_assignment`, `challenge`,
  `challenge_fast`, `change_summary`, `diagram`) on `daydream.committed_review.HostedReviewPolicy`. Every configured
  phase is strictly validated (nonblank exact provider/model strings, valid Pi thinking level, exact verbatim presence
  in `agent_dir/models.json` when present) before source preparation, and every bound phase passes `validate_hosted()`
  before model work. Decoupled `change_summary`, `diagram`, and `cross_assignment` from `discovery` when overridden
  while preserving backward-compatible single-model fallback when omitted, and recorded resolved per-phase provider,
  model, and reasoning effort in sealed `settings["hosted_policy"]["phases"]` and `review-summary.json`
  (`phases.*.provider` and `hosted_phases`) ([docs/runtime.md](docs/runtime.md#hosted-operator-policy),
  [#2112](https://github.com/existential-birds/daydream/issues/2112)).
- **Reviewed pricing for `deepseek/deepseek-v4.1-flash-1017`:** Added the official DeepSeek standard rate
  (`$0.30` input, `$0.006` cached input, `$1.20` output per 1M tokens) to `daydream.pricing.MODEL_PRICES` so cost
  synthesis prices `deepseek/deepseek-v4.1-flash-1017` runs when provider USD usage is absent
  ([#2111](https://github.com/existential-birds/daydream/issues/2111)).

### Changed

- **Side- and hunk-aware `claim_context` and coalesced challenge pre-inlining:** Updated
  `daydream/first_message_context.py` and `daydream/system1_triage.py` so challenge first messages and System 1
  pre-challenge triage preserve `evidence_refs`, extract the actual cited diff hunk(s) (including late-file hunks,
  concatenated `HunkTarget` diffs, deletions, and bare hunks) instead of slicing the first 6 KiB of the file diff,
  resolve enclosing source on the claim's frozen `old` vs. `new` side via `Review.source_text`, coalesce identical
  excerpts across claims (`shared_with`), and emit an explicit `omitted_claims` marker when the 32 KiB first-message
  budget is reached ([docs/runtime.md](docs/runtime.md#assignment-policy-and-work),
  [#2113](https://github.com/existential-birds/daydream/issues/2113)).
- **Committed-review prompt-cache stability and protocol slimming:** Removed floating-point wall-clock countdowns and
  per-attempt tool-call allocations from Pi and committed-review system prompts (keeping token-framed call allocations
  in the user prompt tail and live remaining capacity in host tool results), emitted search guidance once in system
  instructions rather than duplicating it into the user prompt, placed the host framing token on the final
  system-prompt line and shared a fresh per-round token across parallel sibling `discovery` dispatches, exposed a
  constant `/workspace` virtual working directory confined to `packet.source_root` in `pi_extension.ts`, slimmed
  `assignment.profile` to omit duplicated `strategies`, `native_contexts`, `hosted_policy`, and internal `system1_*`
  telemetry, and documented empty `reason=""` on clean `reviewed` target decisions while enforcing non-blank `reason`
  on `not_reviewed` and non-blank `grounds` on both claims and verdicts
  ([docs/runtime.md](docs/runtime.md#committed-review-requestresult),
  [#2111](https://github.com/existential-birds/daydream/issues/2111)).

## [0.48.0] - 2026-12-08

### Added

- **BREAKING — opt-in grounded sequence diagram in committed reviews:** `CommittedReviewRequest.diagram` (default
  `False`) asks a committed review to seal one sequence diagram of the change, so a consumer that keeps only
  `committed-review.json` can show it. After the challenge, at most two read-only calls on the `discovery` backend
  (author and one repair, on the review's ledger with 24 tool calls and 180 s each; hosted Pi under
  `HOSTED_PI_SUBMISSION_TOOLS`) propose a typed spec from the captured change and head tree. The host grounds every
  element against the captured head tree, drops what it cannot prove, omits a diagram with fewer than 3 messages or 2
  participants or no message in a changed hunk, and renders the Mermaid itself within 50,000 characters. The sealed
  result requires a `diagram` object, `{"kind": "sequence", "mermaid", "generator"}` or `{"kind": "unavailable",
  "reason"}` (`not_requested`, `not_eligible`, `ungrounded`, `incomplete_review`, `generation_failed`); a diagram
  never fails the review. Sealed results move to `schema_version` 2 and summaries to `result_schema_version` 2;
  version 1 is refused ([docs/runtime.md](docs/runtime.md#sequence-diagram),
  [#2052](https://github.com/existential-birds/daydream/issues/2052)).

## [0.47.0] - 2026-12-08

### Changed

- **BREAKING — final convergence & zero-debt ratchets:** Every static ratchet now runs with an empty allowlist:
  Ruff (`max-complexity`/`max-branches` 8, `max-statements` 40) with no legacy per-file ignores, complexipy capped at
  12 with no snapshot (a snapshot file is never honoured), mypy `disallow_any_explicit` across `daydream.*` with the
  Pydantic plugin's typed `__init__`, import-linter with no `ignore_imports` plus a six-band unidirectional `layers`
  contract, and an empty `scripts/architecture_baseline.json` (narrow `ALLOWED_FRAMEWORK_OVERRIDES` for stdlib/OTel
  override methods). `jsonschema` is gone: findings, immutable inputs, canonical items, host-tool submissions and
  repository paths validate through Pydantic models and strict generated schemas. `pyyaml` moves to
  `daydream-improve` with the Improve-only stack/framework detection, service discovery and schema-block modules.
  System 1 consolidates into `system1`, `system1_triage`, `review_system1` and `review_system1_hooks` (the
  reviewer-model fallback is unchanged; `Abstained` folds into a fail-closed `Decided`). Pi and Codex parse their
  wire formats with Pydantic models (`backends/_pi_wire.py`, `backends/driver.py`); `fix/` merges `footprint`,
  `isolation` and `commit_push` into `confine`, `dispatch` and `finalize`, with one `FixVerdict`, `RepairTurn`,
  `CIObservation` and `RemoteCIOutcome` carrying a `Literal` status; `redaction` keeps its exemption rules in a
  slimmed `redaction_filters`; the run-record shard name and `Record` move to `daydream_research.run_shards`.
  `daydream.git.snapshot.materialize_immutable_source` and `immutable_review_diff` are removed: hosts materialize
  the frozen head tree and compute `review_diff_key` themselves ([docs/runtime.md](docs/runtime.md#immutable-pr-inputs))
  ([#2070](https://github.com/existential-birds/daydream/issues/2070)).
- **BREAKING — deep-module consolidation (#2070 pass 2):** Single-caller modules fold into their owners, with no
  behaviour or CLI change: `artifacts.{models,fs,retention,workspace_owner}` → `artifacts.storage` (an artifact
  session's `bundle` is now `Path | None`); `deep.{render,report_context}` → `deep.report`, `deep.merge_steps` →
  `deep.review_terminal`, `deep.artifacts` → `deep.review_state`; `hosted_review`, `immutable_review`,
  `item_identity`, `review_capture`, `review_seal` and `committed_review_telemetry` → `committed_review`,
  `review_result`, `review_planning`, `review_engine`, `review_scheduler` and `review_admission`
  (`committed_review` no longer re-exports `bounded_author_description`/`fit_author_context`);
  `import_graph` and the `tree_sitter_index` package → `tree_sitter_index`, `review_navigation` →
  `first_message_context`, `review_source_refs` → `review_stage_inputs`, `quote_scrub` → `generated_files`;
  `producer_provenance` → `run_spec` and `run_record.capture`, `run_record.{store,hosted}` →
  `run_record.{stream,capture}`; `disposable_checkout` → `backends.codex`; `backends.{settings,lifecycle,wire}` →
  `backends` and `backends.driver`, `outage_circuit` → `retry`, `shell_display` → `backends.policy`,
  `agent_output` → `agent_stream`; `run_bundle` → `run_artifacts`, `ui.console` → `ui`, `commands.common` →
  `commands.review`; `evidence.documents` → `evidence.journal`/`evidence.recorder`, `observability.privacy` →
  `observability.runtime`; `fix.run` → `fix.loop`, `remote_ci.wait` → `remote_ci`. `open_audit_workspace` moves
  into `daydream-improve`. `scripts/check_architecture.py` drops `--init-baseline`/`--shrink-baseline` (the
  baseline is empty and fix-only). The test suite is pruned with per-test coverage evidence to one proof per
  contract.
- **BREAKING — fix loop & remote CI:** `daydream/phases/` and the deep fix, verify, repair and remote-CI step modules
  dissolve into `daydream/fix/` (`loop`, `run`, `finalize`, `dispatch`, `verify`, `heal`, `confine`, `footprint`,
  `isolation`, `testing`, `commit_push`, `models`), breaking the `deep`↔`phases` import cycle. Repair jobs and their
  durable checkpoints become one in-memory `RepairTurnResult = RepairTurnDone | RepairBudgetCut | RepairAborted`: a
  budget-cut turn still gets exactly one bounded rerun, and only a validated passing suite on the confined retained
  tree authorizes commit. Test evidence is `TestRun = TestPassed | TestFailed | TestBlocked` keyed by one
  `ExecutionKey`, post-fix verdicts are `FixVerdict = FixResolved | FixUnresolved | FixRetargeted`, and commit/push
  verifies the staged tree through one `TreeGuard`. The failed-test handoff is deterministic Markdown
  (`deep/handoff.md`) instead of a model summary. `remote_ci/` is two modules: Pydantic GitHub REST rows,
  `CIObservation = CheckRunObs | LegacyStatusObs`, `RemoteCIOutcome` variants, and branch policy fetched once
  before polling. `test-verdict.json` now records `runs` (typed test runs) and `repairs`; `fix-outcomes.json`
  absorbs recommendation verdicts, group failures, the recommended capture and stabilization failures
  ([#2066](https://github.com/existential-birds/daydream/issues/2066)).
- **BREAKING — committed review & System 1:** Rewrite committed review on Pydantic v2 discriminated unions
  (`committed_review_model.py`: target decisions, claim submissions, `ChallengeVerdict` with a
  `DuplicateVerdict(duplicate_of)` that replaces `source_uids`, confidence/risk/change-summary results) and split
  the engine into `review_engine`, `review_admission`, `review_navigation`, `review_seal`, `review_scheduler`,
  `review_planning`, `review_enrichments` (one generic judge, System 1 first with reviewer-model fallback) and
  `review_output` (merging `committed_review_output`, `committed_review_summary` and `review_reporting`).
  Attempts are flat: work supersession, salvage of a rejected final batch on close, fixed coverage shards and
  their attribution allocations, continuation fragments and per-reference hashes are gone. `committed-review.json`
  restarts at `schema_version: 1` with one `TerminalResult` (`analyzed_revision` discriminated by `kind`, typed
  `phases` and per-status `targets` counts); earlier sealed results are not read. System 1 takes nested
  `client`/`gates`/`fast` configuration and `FastPath | Escalate` decisions, its skipped targets carry at most
  four references ([#2005](https://github.com/existential-birds/daydream/issues/2005)) and challenge triage records
  per-claim decision evidence ([#2004](https://github.com/existential-birds/daydream/issues/2004)). Review
  profiles parse as Pydantic TOML models, `StopRecord` is a Pydantic model, verify verdicts carry typed
  `check_kind`/`check_only` fields, tree-sitter parsing is one `FileAstIndex` over data-driven `LANGUAGE_SPECS`,
  and `deep/dependency.py` becomes `daydream/import_graph.py`
  ([#2065](https://github.com/existential-birds/daydream/issues/2065)).
- **BREAKING — research package:** The offline record store, Hub exchange, harvest, adjudication, corpus
  projection and System 1 calibration move from core into the `daydream-research` workspace package
  (`daydream_research`, which depends on core one way). `daydream corpus …` becomes `daydream-research …`,
  `daydream.dataset`/`daydream.dataset_capture` become the `daydream.run_record` package (wire model, streaming
  I/O, store protocol, local and hosted capture), and `daydream.deep.records` becomes `daydream.item_identity`.
  Review runs no longer upload to the Hub: `--trajectory-hub-repo` and `EvidenceOptions.hub_repo` are removed
  and `daydream-research dataset publish` publishes the store; the `hub` extra moves to the research package.
  Run, observation, snapshot, Hub-manifest, harvest-row, rubric and calibration records validate as Pydantic
  `StrictModel` unions instead of JSON Schema while keeping byte-identical canonical JSON, and the corpus
  `schema.json` is generated from the record model. `daydream setup` is one module with `RepoScope | OrgScope`
  targets and one `Check(name, status, detail)` result (the App-manifest handshake moves to
  `github_app`), and `--verify` requires each installed workflow to match the packaged template at its pinned
  commit.
  ([#2069](https://github.com/existential-birds/daydream/issues/2069)).

- **BREAKING — Improve:** Improve moves out of core into the `daydream-improve` workspace plugin, which
  registers `daydream improve` through the new `daydream.commands` entry-point group and runs through the core
  `FlowMode` seam; install it with `--with-editable packages/daydream-improve`. Its records are Pydantic v2
  models (discriminated command scope/evidence, test-plan and plan-attempt unions) whose model-output schemas
  are generated rather than hand-written. The plan re-anchor worktrees and their CLI verbs are removed: plans
  land in `daydream_plans/` stamped with `planned_at`, and `daydream_plans/.index.json` (schema version 2)
  becomes the single record of plan numbers, statuses and vet rejections, replacing `rejected.json`, with
  `README.md` generated from it. Assembly issues carry their `stage`, the plan dict-patcher is gone, and
  secret redaction reuses `daydream/redaction.py`
  ([#2068](https://github.com/existential-birds/daydream/issues/2068)).

### Fixed

- **Agent budgets:** When the real-time wall backstop cancels a hung agent stream, the attempt now stops with
  `host_wall_budget_exhaustion` instead of failing as a backend error with `UnboundLocalError`
  ([#2102](https://github.com/existential-birds/daydream/issues/2102)).
- **Research performance:** Record evidence lookup, harvest row appends and labeler-signal comment fetches no
  longer repeat work per finding ([#2069](https://github.com/existential-birds/daydream/issues/2069)).

### Removed

- **BREAKING — fix loop:** Remove out-of-scope GitHub issue filing (`--file-scope-issues`, `[fix]
  scope_issue_filing`), the post-fix quality gate (`[fix.quality_gate]`, `fix-quality-gate.json`,
  `daydream.eval.quality`), the setup investigator and LLM failure summarizer, repair-job budgets (`[fix]
  repair_job_wall_s`, `repair_max_executions`, `repair_grant_job_wall_s`), and the `recommendation-verdicts.json`,
  `fix-failures.json`, `stabilization-failed.json`, `recommended-capture.json`, `generated-file-violations.json`,
  `fix-leftover-untracked.json`, `evidence-reuse.json`, `repair-job.json`, `repair-checkpoint.json`,
  `test-recipe.json` and `remote-ci-handoff.json` artifacts. Those configuration keys are now unknown-key errors
  ([#2066](https://github.com/existential-birds/daydream/issues/2066)).
- **BREAKING — diagrams:** Remove the default-off grounded Mermaid diagram compiler from core `daydream`
  (`deep/diagram_*`, `deep/diagram_grounding/`, `reviews/diagrams.py` and its System 1 gate). The `--diagram` and
  `--diagram-only` flags, `DiagramOnlyMode`, `ReviewOptions.diagram`, the `[diagram]` repository table,
  `DAYDREAM_SYSTEM1_DIAGRAM_THRESHOLD`, `SummaryContext.diagrams` and `post-findings --target` are gone; an existing
  `[diagram]` table is now an unknown-key error. The packaged bot workflows serve only `@<bot> review`, so rerun
  `daydream setup` to replace installed `add sequence` / `add flowchart` commands. Findings artifacts drop `kind` and
  `diagrams` and move from schema 6 to 8, and immutable PR exports from 7 to 9; `post-findings` refuses an earlier
  artifact with `artifact failed schema validation: unsupported schema version 6`. Tree-sitter statement
  classification that only diagram grounding used is removed with it
  ([#2067](https://github.com/existential-birds/daydream/issues/2067)).

## [0.46.0] - 2026-12-08

### Added

- **RL-mining telemetry & cloud identity:** Add strictly validated `ProducerProvenanceOverride`
  (`commit`, `wheel_sha256`, `runtime_sha256`, `install_source`) and `RunTelemetryIdentity`
  (`attempt_id`, `job_id`, `trace_id`, `producer`) wired through `HostedReviewPolicy.telemetry`,
  `EvidenceOptions.telemetry`, line-1 `daydream.run.v6` envelope `provenance`/`trace_id`, the evidence
  `open` record's `extra` (root-only `producer`), and each evidence record's fallback `trace_id`; add
  `DaydreamRunFlow.COMMITTED_REVIEW = "committed-review"` and populate
  `open.agent_model_name` when configured/known (upgrading configured aliases and `"pi-native"` to
  the first observed native model); project line-1 run-envelope `candidate_claims` (with originating
  `trajectory_id`/`invocation_id` for creation, revision, salvage, and challenge verdicts,
  `survived`, and `subsumed_by`) and sealed `confidence`/`risk` (enriched with System 1 metadata)
  in `daydream/committed_review_telemetry.py` while staying backward-compatible with v0.44/v0.45
  shards; extend `daydream/backends/pi_extension.ts` and `PiStream` (`_pi_codec.py` / `_pi_wire.py`)
  to capture wire sampling (`before_provider_request`, including `max_output_tokens`, resetting
  per-attempt state on retries), expanded case-insensitive safe response headers, `ttft_ns`,
  `upstream_provider`, Pi 1.6.0 `usage.reasoning` and `cache_write_tokens` (reconciled without
  fabricating zeros on unmetered turns), per-tool `duration_ns`/`started_at`/`completed_at` (with
  validated native Pi `durationMs`), step-only redacted `extra.generation` with optional 4 MiB
  bounded RL rollout `prompt_token_ids`/`token_ids`/`logprobs` (omitting raw `bytes`), and host
  planner/scheduler (`review_plan`, `work_round`, `work_dispatch` with `queue_wait_ns`) plus
  first-class `compaction` phase events
  ([#2080](https://github.com/existential-birds/daydream/issues/2080)).
- **lint & architectural ratchets:** Add `complexipy` (`max-complexity-allowed = 15`, baseline in
  `complexipy-snapshot.json`), `import-linter` (isolating `improve`, `training`, `eval`,
  enforcing leaf-package boundaries, and banning new sibling cycles across `daydream`), and
  `scripts/check_architecture.py` + `scripts/architecture_baseline.json` (enforcing file/function LOC
  ceilings, banning new `jsonschema`/raw `*_SCHEMA` dicts in favor of Pydantic v2 `StrictModel`, flagging
  `Optional`-soup status dataclasses, single-implementation `Protocol`s, private `_foo` imports in `tests/`,
  and prod-only `vulture` dead code with `--shrink-baseline`), wired into `Makefile` (`complexity`,
  `import-lint`, `arch-lint` in `STATIC_CHECKS`) and `.github/workflows/ci.yml`
  ([#2057](https://github.com/existential-birds/daydream/issues/2057)).
- **trace analysis:** Add `measure` subcommand to `.agents/skills/daydream-trace-analysis/scripts/trace.py`
  (`measure.py`) reporting `cross_assignment` ROI (cost, tokens, calls, claims) and >30s reasoning turns
  from capture/evidence JSONL files or cohort manifests
  ([#2081](https://github.com/existential-birds/daydream/issues/2081)).

### Changed

- **BREAKING — evidence & observability:** `daydream/trajectory/` and the span-side `AttemptObserver` collapse
  into `daydream/evidence/`: each document is canonical typed JSONL (`evidence.jsonl`, `forks/*.jsonl`) of
  strict Pydantic `EvidenceRecord`s discriminated by `kind`, with SHA-256 prefix references and an fsync'd
  seal, and one `AttemptAccumulator` reduces each attempt's events once and projects them to an optional
  `TraceSink`. Tracing becomes a thin `OtelTraceSink`; every OTLP destination posts protobuf over one
  synchronous `httpx.Client` with a whole-operation deadline and a typed `AckOutcome`
  (`AckOk | AckRejected | AckRetryable | AckFailed`). The gRPC protocol (and the `grpcio`, `grpc-stubs` and
  `opentelemetry-exporter-otlp-proto-grpc` dependencies), the `local` trace destination and its
  `otel-trace.jsonl` file are removed. Dataset run records move to `daydream.run.v6`, whose embedded documents
  carry `evidence_jsonl`. `evidence` never imports `observability`, enforced by import-linter
  ([#2063](https://github.com/existential-birds/daydream/issues/2063)).
- **BREAKING — backends & agent:** One `SubprocessJsonlDriver` (`daydream/backends/driver.py`) runs every CLI
  adapter through pure codecs; `Backend.execute(cwd, AgentRequest)` takes a typed `OutputMode`
  (`TextOutput | JsonOutput | HostToolOutput`) and backends declare `BackendCapabilities` instead of being probed.
  `run_agent` returns `AgentOutcome = Completed | InvalidStructuredOutput | Stopped` (its `result_schema`
  parameter and `StructuredOutputFailure` are removed), retry lives in `daydream/retry.py`, and usage is one
  `UsageEvent` with `TokenUsage` (the legacy Generation events and `generation_lifecycle` are retired;
  readers still accept older shards that carry them, and per-step `extra.generation` is populated from
  `TurnEndEvent` per `#2080`). One loopback endpoint
  (`backends/host_endpoint.py`) serves host tools to Claude, Codex and Pi (`host_tools_server.py` and Claude's
  private SDK patches are removed; Pi has one 140-line extension), one declarative `ToolPolicy` decides native
  tool calls, and `HostToolBinding` state is a `BindingState` union. Antigravity moves to the
  `daydream-backend-antigravity` uv workspace package, registered under the `daydream.backends` entry-point
  group; the core wheel no longer ships its guard
  ([#2062](https://github.com/existential-birds/daydream/issues/2062)).
- **trajectory evidence deduplication:** Store the full `extra.immutable_input` envelope once on the
  root `daydream.evidence.open` record while forks store a compact digest reference
  (`{"ref": "root", "envelope_sha256", "schema_version"}`), and record lightweight per-generation
  metadata directly on `daydream.transcript.step` under `extra.generation` (now populated from
  `TurnEndEvent` after `#2062` retired `generation_lifecycle` emission and extended by `#2080`).
  `LocalRecordStore`, `parse_run`, `read_document_view`, ATIF export, and the trace-analysis
  `measure` helper remain backward-compatible with existing v0.44.0/v0.45.0 `daydream.run.v5`
  shards (including legacy `generation_lifecycle` records)
  ([#2079](https://github.com/existential-birds/daydream/issues/2079)).
- **BREAKING — Git, GitHub & review publication:** Replace `daydream/git_ops/` with `daydream/git/`:
  explicit `GitRepo(root, env=...)` (no hidden `ContextVar` environment, no barrel re-exports, one
  `ls-tree`/`ls-files` parser), one `IsolatedRepo` snapshot engine for committed, local-tree and bundle
  sources under an inert Git environment, lean `worktree_state`, Pydantic discriminated unions
  (`GitPathState`, `CapturedFile`, `GitHubAuth`, `RepoId`/`RepoProvenance`), and one httpx + Pydantic
  `GitHubClient` with direct App RS256 JWT installation-token exchange, `Link` pagination and
  `Retry-After`. GitHub traffic no longer shells out to `gh api`/`gh pr`/`gh repo`/`gh issue`; `gh` runs
  only for `gh auth token` and `gh secret set`, and `DAYDREAM_GH_TIMEOUT_SECONDS`/`DAYDREAM_GH_RETRIES`
  are gone (reads retry timeouts twice; writes never replay). Repository provenance resolves locally
  (explicit `pr_repo`, `GH_REPO`, `gh-resolved` remote, `upstream`, `origin`). Replace `pr_review.py`,
  `pr_comment_renderer.py`, `pr_run_info.py`, `hunk_index.py`, `deep/diff.py` and
  `reviews/{models,rendering,identity}.py` with `daydream/review_publish/` (one frozen `ReviewFinding`,
  `FindingPlacement` and `PublishResult` unions, one `publish_review()`) and one
  `daydream/diff_parser.py`. The PR comment's run-details table now lists the usage ledger's phases only
  (no model/steps/duration columns)
  ([#2064](https://github.com/existential-birds/daydream/issues/2064)).
- **BREAKING — UI & redaction:** Collapse `daydream/ui/` into `__init__.py`, `console.py` and `stream.py` (one `DisplaySink = LogSink | CallbackSink | LiveSink` renderer on Rich `Status`/`Syntax`/`Markdown`), drop the `pyfiglet` dependency and the shutdown panel, and unify secret redaction in `daydream/redaction.py` behind one `RedactOutcome` walker that also owns environment-literal scrubbing and the dataset egress gate (`credential_patterns.py` and `secret_scan.py` are removed). Pi scrubs its `auth.json` credential literals from every stdout line before parsing instead of re-parsing the stream, and the attribution diff for smart-quote normalization passes `--no-ext-diff --no-textconv --no-color` ([#2061](https://github.com/existential-birds/daydream/issues/2061)).
- **committed review:** Surface bounded JSON-escaped previews of PR `historical_context` (`title`, `context`,
  `body`, capped at 4 KiB JSON-escaped bytes on a host-token-framed first-message line, never in system
  instructions and omitted on `supply=False` fallback) so workers read PR intent on turn 1 while keeping
  `profile.historical_context` size+SHA-256 descriptors and exact `review_source` verification intact;
  prune `review_admit` from tool schemas, standing instructions, and per-dispatch profile metadata when
  incremental batch admission is inactive (≤16 assigned targets/claims on normal dispatches) with a strictly
  narrower hosted Pi grant (`HOSTED_PI_SINGLE_BATCH_TOOLS`); and tighten challenge `structured_output`
  `evidence_refs` JSON schema descriptions and prompt instructions so `[]` inheritance versus required
  assigned `source_id` rules are explicit
  ([#2081](https://github.com/existential-birds/daydream/issues/2081)).
- **lint & typing:** Expand `[tool.ruff.lint]` to the strict AI-age ruleset (`E`, `W`, `F`, `I`, `UP`,
  `B`, `C90`, `PL`, `SIM`, `RET`, `TRY`, `BLE`, `FBT`, `ANN401`, `SLF`, `RUF`, `PERF`, `TC`, `ARG`,
  `C4`, `PTH`, `DTZ`, `PT`, with McCabe/Pylint complexity caps) using a shrinking legacy baseline in
  `scripts/ruff_legacy_baseline.toml`, and tighten `[tool.mypy]` with `warn_unreachable = true` plus
  `exhaustive-match`, `possibly-undefined`, `redundant-expr`, `truthy-bool`, and `ignore-without-code`
  ([#2057](https://github.com/existential-birds/daydream/issues/2057)).
- **BREAKING — run bundle:** `--dump-artifacts DIR` now holds only the run's evidence documents, diff,
  review output, deep artifacts, recommended patch and findings; it no longer contains `manifest.json`
  or `evaluation.json`. Finalization reports `Run bundle` instead of `Run bundle/evaluation`, and
  failure handoffs no longer link an archive manifest ([#2058](https://github.com/existential-birds/daydream/issues/2058)).
- **BREAKING — Harbor export:** The ATIF exporter moves out of the package from `daydream.benchmarks` to
  `tools/harbor_export/` (with its vendored `atif/` models, LICENSE and NOTICE); ordinary installs no
  longer ship it ([#2058](https://github.com/existential-birds/daydream/issues/2058)).
- **BREAKING — review artifacts:** Per-scope `review_context` in a findings artifact must be `null`;
  reviewer source-rationale notes are no longer accepted or rendered ([#2058](https://github.com/existential-birds/daydream/issues/2058)).
- **BREAKING — diagram prompts:** `diagram_sequence` and `diagram_flowchart` prompt overrides no longer
  receive `exploration_dir`, `inline_exploration` or `inline_dependencies`; the diagram-only flow is
  `diagram → post-diagram` ([#2058](https://github.com/existential-birds/daydream/issues/2058)).
- **BREAKING — artifacts:** `daydream.artifact_visibility` and its `daydream.artifacts` helpers collapse into
  `daydream.artifacts.{models,workspace_owner,session,fs,retention}`. Private state moves from
  `~/.daydream/runtime/<workspace>/` to `~/.daydream/workspaces/<sha256(source, git common dir)>/`
  (runs, worktrees, parked public roots and `.artifact.lock`); earlier private state is not migrated.
  A run starts with an empty private `.daydream/`; only an in-place run whose models work in the checkout
  parks the public roots, and a crashed run's parked roots return at the next open. Explicit outputs stay
  untouched until publication, which replaces each produced file atomically (preserving files the run did not
  produce) and installs the run's evidence with one directory rename; rollback only unparks. A competing tree
  that appears while one is parked is refused, keeping both. `open_artifact_session` takes the run's checkout
  and a `PublicationTarget` (`PublicCheckoutTarget`, `HostedOutputDir` or `PrivateOnly`), and
  `runner.run(..., private_base=)` replaces `private_roots=`
  ([#2060](https://github.com/existential-birds/daydream/issues/2060)).
- **BREAKING — run API:** `runner.run(spec, hooks=Hooks(...))` takes a frozen `RunSpec`
  (`daydream/run_spec.py`) whose `mode` is one of `LocalReviewMode`, `PRCommentMode`,
  `FindingsExportMode`, `FixLoopMode`, `DiagramOnlyMode`, `ImproveAuditMode` or `ImprovePlanMode`,
  replacing `RunConfig`; `CommittedReviewRequest(spec=RunSpec)` replaces
  `config=RunConfig` (repository policy always loads from the reviewed source), and `RunSpec.models` with `ModelPolicy` replaces the `daydream.run_config`
  `resolved_*` helpers. `Hooks` (`tool_supervisor`, `filter_findings`, `comment_renderer`,
  `trace_exporters`) is the one customization seam ([contract](docs/extensions.md#hooks)) ([#2059](https://github.com/existential-birds/daydream/issues/2059)).
- **BREAKING — repository settings:** `[tool.daydream]` and `.daydream.toml` are parsed once into a
  strict `RepoConfig` (`daydream/repo_config.py`). An unknown key, a wrong type (including a
  quoted number or a non-string phase value) or an out-of-range value now fails the run with
  `Configuration Error` instead of degrading to the default; `retained_runs = 0` is refused; the
  hyphenated spellings of `[improve]`/`[diagram]` keys are gone; and `[workspace] copy` is now
  also honored from `.daydream.toml`. Flat keys move into tables (`model`, `backend`,
  `reasoning_effort`, `[phases.<name>]`, `change_summary`, `risk`, `review_profile`,
  `retained_runs`, `[diagram]` and `[improve]` keep their place) ([#2059](https://github.com/existential-birds/daydream/issues/2059)):

  | Old key | New location |
  |---|---|
  | `scope_issue_filing`, `group_max_wall_s`, `group_max_serial_items` | `[fix]`, same names |
  | `repair_execution_wall_s`, `repair_job_wall_s`, `repair_max_executions`, `repair_grant_job_wall_s` | `[fix]`, same names |
  | `quality_gate_enabled`, `quality_gate_erosion_delta`, `quality_gate_verbosity_delta`, `quality_gate_erosion_absolute`, `quality_gate_verbosity_absolute` | `[fix.quality_gate]` `enabled`, `erosion_delta`, `verbosity_delta`, `erosion_absolute`, `verbosity_absolute` |
  | `tool_supervisor`, `supervisor_deny_globs`, `tool_bash_deny` | `[fix.supervisor]` `mode`, `deny_globs`, `bash_deny` |
  | `test_command`, `test_command_wall_s`, `test_required_suites` | `[test]` `command`, `wall_s`, `required_suites` |

### Removed

- **BREAKING — extension API and custom flows:** The `daydream_ext` package contract
  (`DAYDREAM_EXT_API`, `register(registry)`, `DAYDREAM_EXT_DIR`), the flow registry, prompt
  overrides, the `daydream ext validate` command and the `--flow NAME` flag are removed with
  `daydream/flows/` and `daydream/extensions/`. Pass `Hooks` to `runner.run` instead: a
  supervisor or exporter registration becomes the matching `Hooks` field, a findings-rewriting
  step becomes `Hooks.filter_findings`, and renderers become `Hooks.comment_renderer`. The
  built-in review, diagram and Improve step orders are fixed ([flows](docs/extensions.md#built-in-flows-and-steps)) ([#2059](https://github.com/existential-birds/daydream/issues/2059)).
- **dependencies:** Drop unused runtime dependencies `traceloop-sdk`,
  `opentelemetry-semantic-conventions-ai`, `opentelemetry-exporter-otlp-proto-http`, and `requests`
  (plus dev stub `types-requests`), removing the dead `traceloop.sdk` presence probe in
  `daydream/observability/runtime.py` while retaining the `daydream.observability.otlp_compat`
  tracing-dependency probe ([#2057](https://github.com/existential-birds/daydream/issues/2057)).
- **BREAKING — local archive and evaluation:** The write-only `~/.daydream/archive/` (run directories,
  `manifest.json`, `evaluation.json`, `index.db`) and its evaluation are gone, with the `--no-archive`
  and `--no-eval` flags and `DAYDREAM_ARCHIVE_DIR`. Use `--dump-artifacts` for a run bundle and dataset
  capture for durable records; existing archives are left in place and never read ([#2058](https://github.com/existential-birds/daydream/issues/2058)).
- **BREAKING — Osprey backend:** `--backend osprey`, `OspreyBackend` and `OspreyRequestConfig` are
  removed ([#2058](https://github.com/existential-birds/daydream/issues/2058)).
- **BREAKING — exploration:** The exploration pre-scan, its subagents and the four `exploration.*`
  review-profile strategies are removed; profiles that still set them load but steer nothing, and the
  default profile digest changes. Backends no longer accept `agents=` ([#2058](https://github.com/existential-birds/daydream/issues/2058)).
- **internals:** Delete dead modules and exports (`deep/review_steps.py`, `deep/dedup.py`,
  `phases/findings.py`, `phases/review_prompts.py`, `review_rationale.py`, `_tree_sitter_safety.py`,
  `tree_sitter_index/imports.py`, `trajectory/summary.py`, `trajectory/timing.py`, `eval/analyzer.py`,
  `git_ops.daydream_commits`, `git_ops.worktree_move` and the `GH_PR_*_FIELDS` re-exports), shrinking
  the Ruff, complexipy, architecture and import-linter baselines ([#2058](https://github.com/existential-birds/daydream/issues/2058)).

### Fixed

- **remote CI:** A PR with no configured CI could be reported `missing` at the discovery deadline when
  float rounding of the elapsed time fell one ulp short of the deadline; the deadline verdict now counts
  the full span ([#2058](https://github.com/existential-birds/daydream/issues/2058)).
- **Pi trajectory fidelity:** Unwrap Pi `AgentToolResult` envelopes so
  `observation.results[].content` records exact model-visible text blocks (newline-joined as sent on
  the wire, or serialized `content` for non-text blocks) and store compact, redacted non-redundant
  `details` metadata in `observation.results[].extra.details`—dropping empty `details: {}`,
  `structuredContent`, accepted `structured_output` payloads, and duplicated `truncation.content`
  bodies on truncated `read` calls; capture Pi's full assembled wire system prompt via
  `pi_extension.ts` (`agent_start`) and native `role: "system"` fallback, superseding the
  pre-spawn prompt in `daydream.request.context` and reconciling `host_dispatch.system_utf8_bytes`;
  and emit `llm_call_count: 0` on diagnostic-only terminal steps so downstream training projections
  do not treat them as empty trainable assistant turns
  ([#2077](https://github.com/existential-birds/daydream/issues/2077)).
- **redaction:** Preserve Daydream's ephemeral anti-prompt-injection host delimiter framing
  (`This dispatch's host token: <nonce>`) and non-literal code expressions (function/method calls
  such as `token = prompt.split(" ", 1)[0]`, subscripts, attribute access, template interpolations,
  scalar type annotations, closing string quotes, and Python compound block headers) during
  trajectory and request-context redaction while keeping fail-closed redaction intact for secret
  literals, API keys, bearer tokens, env vars, and private keys
  ([#2078](https://github.com/existential-birds/daydream/issues/2078)).

## [0.45.0] - 2026-12-07

### Added

- Bounded operator custom instructions on `CommittedReviewRequest.operator_instructions`
  (`daydream/operator_instructions.py`, up to 4,000 Unicode code points; no CLI flag or
  config-file key). Validated before tracing, source preparation, or dispatch — refusing carriage
  return (embedders must normalize line endings before calling), other C0/DEL/C1 controls except
  tab and line feed, Unicode line/paragraph separators, `Bidi_Control` characters, lone surrogates,
  BOM, and tag characters — and composed as a single JSON-encoded line into the system instructions
  of review work (`discovery`, `follow_up`, `cross_assignment`, `challenge`) only, never judges,
  System 1 calls, or user turns. Sealed `settings.operator_instructions` records only
  `{"characters", "sha256"}` (no schema version change), and `agent.run_agent` applies the caller's
  `recorded_system_prompt` (`OperatorInstructions.recorded` replaces the guidance line with a
  size-and-digest marker) before local evidence and spans record `RequestEvent.system_prompt`
  ([#2045](https://github.com/existential-birds/daydream/issues/2045)).

### Changed

- **Breaking (0.y.z):** the sealed `committed-review.json` result now uses schema versions 26–29
  (committed 26, immutable 27, local 28, worktree 29; up from 22–25) and carries two required
  top-level opt-in objects:
  - `change_summary` — opt-in via `CommittedReviewRequest.change_summary`, CLI `--summary` /
    `--no-summary` (`--summary` cannot be combined with `--diagram-only`), or
    `[tool.daydream] change_summary` — with host-computed per-file changed-line counts, top-25
    descending-churn ranking, validated plain-text overview/bullets/descriptions generated under
    the narrower `HOSTED_PI_SUBMISSION_TOOLS` grant on hosted Pi and rendered as escaped HTML in
    local reports, or a typed `unavailable` reason (`not_requested`, `no_changes`,
    `incomplete_review`, `generation_failed`) ([#2049](https://github.com/existential-birds/daydream/issues/2049)).
  - `risk` — opt-in via `CommittedReviewRequest.risk`, CLI `--risk` / `--no-risk` (`--risk` cannot
    be combined with `--diagram-only`), or `[tool.daydream] risk` — with a model-judged inherent
    risk level (`low`, `medium`, `high`, or `critical`), host-composed rationale, scorer identity
    (`system1` via standalone `DAYDREAM_SYSTEM1_SCORE_RISK`, or the challenge reviewer model on
    non-hosted reviews), local console/report display beside confidence when requested, or a typed
    `unrated` reason (`not_requested`, `incomplete_coverage`, `nothing_reviewed`,
    `scorer_unavailable`, `scorer_failed`) ([#2050](https://github.com/existential-birds/daydream/issues/2050)).

  Earlier versions 22–25 are refused; consumers pinned to 22–25 must update.
- Sealed `settings.system1_confidence` and `settings.system1_risk` now record `usage`
  (`prompt_tokens`, `completion_tokens`, `cached_tokens` or `null` when absent, and `cost_usd`
  matching the amount charged to the usage ledger — the response's cost or the host's price-table
  estimate, `null` only for an unpriced model) from the OpenRouter Decisions response while
  continuing to charge the run usage ledger
  ([#2053](https://github.com/existential-birds/daydream/issues/2053)).

## [0.44.0] - 2026-12-07

### Changed

- **Breaking (0.y.z):** the sealed `committed-review.json` result now uses schema versions 22–25
  (committed 22, immutable 23, local 24, worktree 25; up from 18–21) and carries a required
  top-level `confidence` object with a 0–5 merge-readiness score, host-composed rationale,
  scorer identity/version (`system1` via standalone `DAYDREAM_SYSTEM1_SCORE_CONFIDENCE`, or the
  reviewer model on non-hosted reviews), or typed `unscored` reason (`incomplete_coverage`,
  `nothing_reviewed`, `scorer_unavailable`, `scorer_failed`). Earlier versions 18–21 are refused;
  consumers pinned to 18–21 must update ([#2043](https://github.com/existential-birds/daydream/issues/2043)).

## [0.43.0] - 2026-12-06

### Added

- **agent skills:** Add the `abstraction-hunt` skill for choosing the next refactor. It runs
  read-only scouts across the repository, checks the single abstraction most worth eliminating against
  the code, and files its refactor issue. Claude Code finds it through `.claude/skills/abstraction-hunt`.

### Changed

- **committed review:** an undecomposed review (four batches or fewer, or more under a
  profile too small to split them) hands its one discovery assignment every
  target in its first message, framed as split work already receives them, so the reviewer no longer spends a
  `review_source` call per target. If that message cannot fit the native model (`native_capacity` before any
  admission), the assignment is dispatched once more without supplied targets
  ([#2018](https://github.com/existential-birds/daydream/issues/2018)).
- **committed review:** each target supplied in a discovery or follow-up first message is followed by bounded
  context read from the captured head tree with no model or network call: the definition enclosing each hunk and
  the file's import block, as exact captured lines with a path and `source_range` a supporting selector can cite,
  and the path of an existing conventionally named test file the change does not touch. It covers the indexed
  languages (Python, TypeScript, TSX, JavaScript, JSX, Go, Rust); other targets' messages are unchanged. Context is
  bounded per target (`SUPPLIED_TARGET_CONTEXT_MAX_BYTES`, 8 KiB) and per message
  (`SUPPLIED_CONTEXT_MESSAGE_MAX_BYTES`, 32 KiB) and dropped before any target bytes
  ([#2019](https://github.com/existential-birds/daydream/issues/2019)).
- **Breaking (0.y.z):** the bound run context is the only carrier of a run's `RunContext`. `run_agent`, the built-in
  phases, `pre_scan`/`repo_scan`, `post_review_to_pr_from_report` and the runner no longer take `run_context`, and
  `FlowContext` no longer accepts it: `ctx.run_context` is now a read-only property over the binding `run_flow`
  holds. `resolve_run_context()` takes no argument and `bind_resolved_run_context` is removed; unbound direct calls
  each get a default standalone context, so bind one with `bind_run_context` to share it. Extensions declare
  `DAYDREAM_EXT_API = 12` (was 11) and stop passing or assigning `run_context`; the keyword never changed behaviour,
  because `run_flow` already bound the same object. `phase_fix` now takes a list of items and their numbers and
  replaces `phase_fix_batched`; `phase_test_once` and `phase_commit_push` drop the `backend` they discarded, and
  `phase_test_once` also drops `continuation` and returns `(evidence, output)`
  ([#2011](https://github.com/existential-birds/daydream/issues/2011), #2013).
- **committed review:** at a fan-out above 1, a decomposed review dispatches its cross-assignment at the start, on
  one slot beside local discovery, with its protected calls and deadline, instead of after every local and
  follow-up conversation; a second cross-assignment inherits targets local work leaves undecided. Local and
  cross-assignment work on one backend share one fan-out limiter. Challenge work synthesizes a cross-assignment
  claim that restates a local one through `source_uids`, so the defect is delivered once; each challenge sees a
  bounded page of the pending claims other challenges judge, so it can name a restatement held elsewhere. Fan-out 1
  and the opt-in System 1 cross-assignment gate keep the 0.42.0 order
  ([#2027](https://github.com/existential-birds/daydream/issues/2027)).
- **committed review:** every challenge's first message now carries each claim's cited diff and bounded enclosing
  captured source, framed with the dispatch token, whether or not System 1 is configured; before, only the opt-in
  System 1 `challenge_fast` route did. Blocks stop at a 32 KiB per-message budget, and claims past it are read with
  `review_source` as before. The excerpt builder moved from `daydream.review_system1` to `daydream.first_message_context`,
  which System 1's triage also uses ([#2020](https://github.com/existential-birds/daydream/issues/2020)).

### Fixed

- **committed review:** follow-up and cross-assignment phase events carry their `committed-follow-up` and
  `committed-cross-assignment` stages, which evidence previously dropped
  ([#2027](https://github.com/existential-birds/daydream/issues/2027)).

## [0.42.0] - 2026-12-04

### Added

- Content-addressed `daydream.request.context` evidence records (post-redaction SHA-256 `context_sha256`,
  `system_prompt_sha256`, and `tools_sha256` referenced from `daydream.subtrajectory.requests[]` and surfaced via
  `read_document_view` `extra.request_contexts`, with pre-substitution `system_prompt` and ordered effective `tools`
  from `PiBackend` when `read_only=True`) and structured `extra.redacted`, `extra.redacted_surfaces`, and
  `extra.redaction_failed` step/context provenance flags
  ([#2007](https://github.com/existential-birds/daydream/issues/2007), #2008).
- Hosted committed reviews now stage a complete multi-document `daydream.run.v5` `run-record.jsonl` (or
  `run-record.jsonl.partial` on interrupted/partial runs) in `hosted.output_dir`, streaming the root
  `evidence.otlp.jsonl` and all `forks/*.otlp.jsonl` documents alongside `original_task.diff`, canonical `findings`, and
  `provenance`. `LocalRecordStore.commit_run` admits multi-line `run-record.jsonl` inputs directly while preserving
  single-line canonical shards, `daydream evidence unpack RUN_RECORD OUT_DIR` materializes run directories offline, and
  `daydream.benchmarks.harbor` exports `run-record.jsonl` directly to `ATIF-v1.7`
  ([#2006](https://github.com/existential-birds/daydream/issues/2006), #2009).

## [0.41.0] - 2026-12-01

### Added

- `daydream.git_ops.SourceTooLargeError` (subclass of `GitError`) is now raised when immutable source preparation or
  diffing exceeds objective size or file-count limits (`_MAX_BLOB_BYTES`, `_MAX_SOURCE_BYTES`, `_MAX_FILES`,
  `_MAX_OBJECT_BYTES`, and decoded diff byte limits), while metadata corruption, unsafe paths, digest mismatches, and
  general subprocess errors continue raising plain `GitError`
  ([daydream-cloud#326](https://github.com/existential-birds/daydream-cloud/issues/326), #2002).

### Fixed

- `.artifact.lock` now records the active holder's `pid`, `session_id`, and `started_at` (with `O_NOFOLLOW` and `0o600`
  permissions, cleared before `LOCK_UN` on release) so lock contention names the active holder and advises waiting
  for the active review to finish or running against a separate `git worktree`
  ([#2000](https://github.com/existential-birds/daydream/issues/2000), #2001).

## [0.40.0] - 2026-12-01

### Changed

- **Breaking (0.y.z):** `--dump-artifacts DIR` now replaces the local archive as the run bundle's only destination:
  the bundle is assembled for and merged into DIR, with no `~/.daydream/archive/` entry or `index.db` row, and the
  dump manifest's `archive_path` is `""`. `--no-archive` alongside a dump is redundant, and a failed dump assembly
  now leaves DIR untouched and is reported like any other bundle failure instead of failing the run (a stage that
  cannot be emptied still fails it). The finalization receipt `Archive/evaluation` is renamed `Run bundle/evaluation`.
  Callers that want both outputs must archive in a separate run; benchmark harnesses can drop their
  `DAYDREAM_ARCHIVE_DIR` redirection
  ([#1988](https://github.com/existential-birds/daydream/issues/1988), #1998).

- `BudgetLedger` holds only budget state: the write-only `reserved` field and the `investigation` mode flag are removed,
  along with `carve(reserved=...)`. `run_agent` now treats a call with `review_system_instructions` as a committed-review
  dispatch (absolute deadline required, dispatch-time allocation snapshots, staged output, 128 KiB per-turn text cap),
  so committed-review behaviour is unchanged. Internal API only
  ([#1991](https://github.com/existential-birds/daydream/issues/1991), #1995).

- Exploration pre-scan specialists run under one plain budget ledger: 50 tool calls and a 1020-second wall
  allowance, both scaled by the review's diff size and bounded by its shared discovery deadline. A specialist
  that stops (a budget limit or a policy veto) no longer gets a tool-less turn to synthesize a mapping:
  exploration is marked incomplete and only fully valid output it already produced is kept. Specialists
  previously had 16 tool calls, and their prompts no longer carry an investigation-allowance notice or stopping
  guidance; Pi still states the allowance in its budget preamble
  ([#1993](https://github.com/existential-birds/daydream/issues/1993), #1997).

### Removed

- **Breaking (0.y.z):** committed-review execution entries no longer record `observed_starts` or `overshoot`; each
  keeps its `allocation`. Committed result versions move to 18 (committed), 19 (immutable), 20 (local) and 21
  (worktree), and results of earlier versions (14 to 17 and before) are refused with "unsupported committed review
  result version; restart review" rather than migrated: rerun the review to produce a current result. The unused
  `BudgetLedger.observed` and `BudgetLedger.refunded` counters and `BudgetLedger.deny()` are removed as well. Denied
  and over-limit starts are still never charged and never shrink later allocations
  ([#1992](https://github.com/existential-birds/daydream/issues/1992), #1996).

- The `run_agent(review_limits=..., finalization_context=...)` rescue protocol (`ReviewLimits`,
  `review_limits_for_scope`, `daydream/review_evidence.py`, `REVIEW_STOPPING_GUIDANCE`) and backend finalization
  mode (`finalization=` on Claude, Codex and Pi, `supports_finalization`, sanctioned-input `finalization_text`).
  New request evidence no longer records the `finalization` control or Pi's `no_tools` control; nothing reads them
  back, so archived evidence that carries them still loads
  ([#1993](https://github.com/existential-birds/daydream/issues/1993), #1997).

### Fixed

- `--base` help now names the actual default (the target PR's base with `--comment`, or with `--findings-out` unless
  `--diagram-only`; else the base of `--branch`'s open PR, if any; otherwise `origin/HEAD`, else `main`, else
  `master`), and `--test-command` help says the command is split with shell-style quoting and run without a shell
  from the repository root ([#1989](https://github.com/existential-birds/daydream/issues/1989), #1998).

## [0.39.1] - 2026-11-30

### Fixed

- Sealing a decomposed committed-review plan before its cross-assignment runs no longer fails validation: the planned
  assignment policy, not the work dispatched so far, decides whether cross-assignment is owed (#1990).

## [0.39.0] - 2026-11-29

### Added

- Host-owned OpenRouter Decisions (`POST /api/alpha/decisions`) client for Jev / System 1
  (`typesafe/jev-1.13`, opt-in via `DAYDREAM_SYSTEM1_ENABLED=1`) with `noul`/`choice`/`score`
  primitives, context-ceiling preflight, prompt-injection and security hard-deny path guards,
  fail-open fallback, trajectory billing, and the offline `daydream corpus calibrate-system1`
  shadow-calibration harness ([#1969](https://github.com/existential-birds/daydream/issues/1969), #1980).
- System 1 pre-dispatch ranking for committed reviews: orders discovery targets and batches
  highest-risk first and attaches bounded advisory hints for `historical_context` and confined
  import/test supporting files without exposing raw author prose
  ([#1970](https://github.com/existential-birds/daydream/issues/1970), #1980).
- System 1 target triage for committed reviews: risk-weighted tool-call budget allocation,
  optional `discovery_fast` routing (`DAYDREAM_SYSTEM1_FAST_REVIEW_*` / `[phases.review_fast]`),
  and opt-in non-behavioral fast-path skipping (`DAYDREAM_SYSTEM1_SKIP_NON_BEHAVIORAL=1`) with
  validated host attribution ([#1971](https://github.com/existential-birds/daydream/issues/1971), #1980).
- System 1 pre-challenge claim triage for committed reviews: opt-in asymmetric fast-rejection
  (`DAYDREAM_SYSTEM1_FAST_REJECT_CLAIMS=1`, never confirming findings), same-file duplicate
  clustering, 2-tier `challenge_fast` arbiter routing (`DAYDREAM_SYSTEM1_FAST_ARBITER_*` /
  `[phases.arbiter_fast]`) with pre-inlined local context, and single-round calibrated severity
  normalization on confirmation ([#1972](https://github.com/existential-birds/daydream/issues/1972), #1980).
- Deterministic import-graph coupling-aware batch packing for committed reviews (keeping
  target inventory and `planned_work_id` invariant), plus System 1 cross-assignment gating
  (`DAYDREAM_SYSTEM1_GATE_CROSS_ASSIGNMENT=1`) and ranked coupled batch-pair focus
  ([#1973](https://github.com/existential-birds/daydream/issues/1973), #1980).
- System 1 semantic pre-checks for `--diagram auto` (bypassing explicit forced modes and
  recording explicit skip reasons) and Improve `vet` pre-triage (signal-ordered batching and
  opt-in `DAYDREAM_SYSTEM1_IMPROVE_PREFILTER=1` noise filtering retained in
  `vet-system1-prefilter.json`) ([#1974](https://github.com/existential-birds/daydream/issues/1974), #1980).

### Changed

- Updated the verified Pi host-tools baseline from Pi `1.4.0` to Pi `1.6.0` (retaining Node `24.18.1`
  and compaction defaults `reserveTokens=16384`, `keepRecentTokens=20000`) (#1980).

### Fixed

- Shared always-on dangerous-command guards for Claude and Antigravity now match per quote-aware
  chained command (closing the chained-command gap on Claude, cross-chain false positives on
  both backends, and quoted-separator background false positives on Antigravity) and recognize
  inline environment assignments and common execution wrappers (`sudo`, `env`, `nice`, `time`,
  `command`, `exec`) ([#1976](https://github.com/existential-birds/daydream/issues/1976), #1985).
- Repeated `SIGINT`/`SIGTERM` deliveries during shutdown (such as `uv run` forwarding `SIGINT` 200 ms
  after a process-group interrupt, or pressing Ctrl-C twice) no longer abort `asyncio.Runner.close()`
  mid-teardown and hang interpreter shutdown waiting on AnyIO worker threads
  ([#1975](https://github.com/existential-birds/daydream/issues/1975), #1984).
- The Pi backend retries a turn when the provider closes the connection mid-request, as Node's fetch
  reports it (`Connection error.: other side closed (UND_ERR_SOCKET)`). It was classed as an unknown,
  permanent failure and ended the review; OpenRouter does this about once in 80 requests (#1983).

## [0.38.1] - 2026-11-24

### Fixed

- The Antigravity backend, checked against live `agy` 1.5.15: turns that request schema output
  now list `agy`'s `finish` tool, without which they looped and returned no structured result;
  recorded prompt tokens include cache reads, which `agy` reports apart from `input_tokens`; and
  read-only search guidance no longer promises search tools that `agy` does not offer every model
  (#1981).

## [0.38.0] - 2026-11-24

### Added

- Merging a release PR now publishes the release: `.github/workflows/release.yml` runs
  `scripts/release.py`, which tags the merge commit `v<version>` (annotated, `Release v<version>`)
  and publishes the version's CHANGELOG section as the GitHub release. It refuses before tagging
  when `daydream/__init__.py` disagrees with `pyproject.toml` or the dated CHANGELOG section has no
  entries. It never moves an existing tag; when that tag's release is missing, it publishes it from
  the tagged commit's CHANGELOG, so a dispatch on `main` retries a failed publish even after later
  merges ([#1964](https://github.com/existential-birds/daydream/issues/1964), #1965).
- `--backend antigravity` runs reviews and the fix/test phases through Google's `agy` CLI
  (1.5.15 or newer) in headless stream-json mode, with a Daydream-owned agent, a
  deny-by-default tool hook and host tools over the loopback MCP server Codex uses. Set
  `DAYDREAM_ANTIGRAVITY_HOME` for a dedicated `agy` home. Improve stays Claude-only
  ([#1966](https://github.com/existential-birds/daydream/issues/1966), #1967).

### Changed

- Updated Claude Agent SDK to 0.2.185, Traceloop SDK to 0.63.1, and MCP Python SDK to
  2.3.0 (`mcp>=2.3.0,<3`), migrating Claude and Codex host-tool MCP servers to the MCP
  2.x lowlevel `Server` handler API alongside runtime (`pydantic>=2.14.4`) and development
  dependency updates (`grpcio`, `ruff`, `types-pyyaml`, `types-psutil`) (#1962).

## [0.37.0] - 2026-11-23

### Changed

- **Breaking (0.y.z):** a review step's stop is described once, where it is observed, and carried
  unchanged to the sealed result ([#1959](https://github.com/existential-birds/daydream/issues/1959), #1960).
  Each committed-review execution entry's `reason` is replaced by `stop`, a content-free
  [stop record](docs/runtime.md#budget-ledger) that names the ledger whose limit applied and keeps
  the last backend failure and progress facts. The terminal result gains `cause`, the first stop behind
  the failure; `evidence_incomplete` now marks only unfinished work with no stop behind it, and a
  dispatch the schedule refuses is an execution entry. Result versions move to 14 to 17; earlier
  results, and terminal results without `cause`, are refused. `run_agent` returns a `StopRecord`
  instead of a stop string, and a policy veto is code `policy_veto` rather than
  `tool_vetoed:<name>`; an Improve plan blocked by a stop names its code (such as
  `HOST_WALL_BUDGET_EXHAUSTION`). A retryable failure after the deadline keeps its facts on the deadline stop
  on every attempt. `PiError` carries `status` and `retry_after` from Pi's last provider response.
  The trace records stops as `daydream.stop.*`; the `daydream.budget.*` attributes, the
  `daydream.budget.stop` and `daydream.retry.stop` span events with their `daydream.retry.*`
  attributes, the `agent_budget_stop` and `schedule_budget_stop` events, the archive manifest's
  `retry_summary`, review coverage `diagnostics`, the repair record's `abort_reason` and
  `reason_code` (its `stop` replaces them) and the unproduced `host_pipeline_budget_exhaustion`
  code are removed.
- `.daydream/` and `.review-output.md` stay visible in the checkout during report-only,
  comment, `--branch`/`--worktree` and Improve runs
  ([#1947](https://github.com/existential-birds/daydream/issues/1947), #1957). They are hidden only
  while a model works in the checkout itself (in-place `--fix`, `--diagram-only` and custom
  flows); other runs move them aside only while publishing. If a shared entry such as
  `.review-output.md` or `.daydream/deep/` changes during such a run, publication refuses and
  both versions are kept; changes under `.daydream/runs/` are carried as they are. See
  [artifacts and recovery](docs/runtime.md#artifacts-and-recovery).
- A run no longer copies or hashes earlier runs' public evidence
  ([#1945](https://github.com/existential-birds/daydream/issues/1945), #1954). It publishes only its own
  `.daydream/runs/<session id>/`; when the checkout's `.daydream/` and `.review-output.md` must be
  hidden they wait in private storage, moved there by rename, and earlier runs' evidence is carried
  back by rename without being read. With 256 MiB of earlier evidence a review
  previously copied about 1 GB and hashed about 4.8 GB of it; it now does the same artifact work as
  with none. The public layout is unchanged. Unknown top-level entries in `.daydream/` are now
  carried instead of refused. **Breaking (0.y.z), private state only:** the private
  `canonical/` copy is gone. A stale one is deleted at the next run, and a pending transaction
  written by an earlier release is kept and refused with recovery steps (run that release once
  in the checkout, or restore the tree from its `canonical/` copy by hand). See
  [artifacts and recovery](docs/runtime.md#artifacts-and-recovery).
- The Codex backend supports Codex CLI 0.163.0, 0.169.0 and 0.171.0, the newest release
  ([#1942](https://github.com/existential-birds/daydream/issues/1942), #1955). Codex 0.139.0 and
  0.153.4 are no longer supported: a ChatGPT login refuses current models for them, and they let
  a model shell command read the host-tool callback secret from Codex's shell snapshot. The
  backend no longer reads `model`, `provider` or `finish_reason` from `turn.completed`, which no
  supported build sends, so records keep the configured model with no provider or finish reason.
  Usage and cost are unchanged; `cache_write_input_tokens` is not counted. See
  [Codex host tools](docs/runtime.md#codex-host-tools).
- Updated Claude Agent SDK to 0.2.181 and Traceloop SDK to 0.63.0, along with the
  runtime dependencies for Daydream's host-tool transport and configuration (#1948).
- Finished runs no longer accumulate without bound, in `~/.daydream/runtime` or in the checkout's
  `.daydream/runs/` ([#1789](https://github.com/existential-birds/daydream/issues/1789),
  [#1946](https://github.com/existential-birds/daydream/issues/1946), #1938, #1956). When a run closes it keeps
  the newest ten runs of its workspace in each place, itself included, deletes the older ones and
  drops each kept private run's `live/` copy once its `frozen/` copy exists. Set a different
  positive count with `retained_runs` in `[tool.daydream]` or `.daydream.toml`. Runs that recovery
  still holds are kept whole. A pruned public run keeps a copy in `~/.daydream/archive/` only if its
  run was archived (the default, unless `--no-archive` or archiving failed). See
  [artifacts and recovery](docs/runtime.md#artifacts-and-recovery).
- **Breaking (0.y.z):** A hosted immutable review with a bundle (`bundle_sha256` set) reviews
  the one tree the new `daydream.git_ops.immutable.materialize_immutable_source(identity, bundle,
  destination, *, environment=None)` writes, in place, instead of validating a Git checkout and
  reviewing a second private copy
  ([#1820](https://github.com/existential-birds/daydream/issues/1820), #1940). The engine verifies the
  bundle and then `source` (exact blobs, modes and symlink targets, plus an empty `.git`
  directory) before any native work and again before sealing. It never writes beside `source`:
  publish and restore stages move under `private_base/runtime/`, and only private Git storage
  under `private_base/immutable-inputs/` is created and removed. A checkout passed with a bundle
  is refused before native work. To migrate, replace your own checkout writer with
  `materialize_immutable_source(identity, bundle, tree)` into an absent or empty directory,
  optionally seal that tree for the whole review, and pass it as `source` with the same
  `immutable_input` and `immutable_bundle`. Inputs without a bundle, envelope v1 and the bundle
  format are unchanged. See [immutable PR inputs](docs/runtime.md#immutable-pr-inputs).
- **Breaking (0.y.z):** `daydream.run_config` names the resolved per-phase settings publicly:
  `resolved_backend_name`, `resolved_model`, `resolved_reasoning_effort` and the new
  `resolved_phase_settings(config, phases)`, which returns each phase's `backend`, `model` and
  `reasoning_effort` ([#1899](https://github.com/existential-birds/daydream/issues/1899), #1918). The
  private `_resolved_*` names are gone; callers such as a benchmark harness move to
  `resolved_phase_settings(config, sorted(PHASE_DEFAULT_MODELS[backend]))`.
- **Breaking (0.y.z):** Committed review delivers captured author text (an immutable
  input's title, body and context, a frozen author description or the pinned PR's
  description) by reference, so a long description can no longer push every assignment's
  first message past a native context window
  ([#1761](https://github.com/existential-birds/daydream/issues/1761), #1905). Each assignment's
  `profile.historical_context`, and the sealed result's `settings.historical_context`, now
  hold `{"delivery": "review_source", "fields": {...}}` with each field's UTF-8 size and
  SHA-256 instead of the text. `review_source` serves the exact text through its new
  `historical_context` argument, which every call now passes (null unless it selects a
  field). Readers of the sealed `settings.historical_context` text find an immutable input's
  text in `immutable_input`; a frozen description stays with the embedder that supplied it.
  See [committed review](docs/runtime.md#committed-review-requestresult).
- **Breaking (0.y.z):** Run evidence is local OpenTelemetry instead of ATIF
  ([#1717](https://github.com/existential-birds/daydream/issues/1717),
  [#1719](https://github.com/existential-birds/daydream/issues/1719),
  [#1720](https://github.com/existential-birds/daydream/issues/1720),
  [#1721](https://github.com/existential-birds/daydream/issues/1721),
  [#1723](https://github.com/existential-birds/daydream/issues/1723), #1903):
  - Every recorded run writes append-only OTLP/JSON log documents,
    `.daydream/runs/<session_id>/evidence.otlp.jsonl` and one
    `forks/<descriptor>.otlp.jsonl` per fork, in place of `trajectory.json` and
    `trajectories/*.json`. Each record is accepted as it is written, with no in-memory
    queue; a document is complete only when its seal's record count and SHA-256 verify.
    A write, encoding or fsync failure warns once and leaves the run's evidence
    truthfully partial. No tracing destination, network access or credential is needed.
  - Steps are appended as each invocation finishes, so no whole-run transcript stays in
    memory, and recording costs about the same CPU as the ATIF recorder did on identical
    events. Each step records the boundary that closed it as `extra.turn_boundary`.
  - Archive bundles, `--dump-artifacts`, `daydream summarize` and evaluation read the
    new documents. Dataset run records move to `daydream.run.v3`, which embeds each
    document's exact OTLP/JSON lines and their SHA-256; earlier records are refused with
    the existing message and nothing is converted or deleted.
  - `--trajectory PATH` and the hosted `output_dir` receive a copy of the root evidence
    document (`evidence.otlp.jsonl` under `output_dir`) instead of ATIF JSON.
  - The failure summarizer reads a rendered `handoff-evidence.json` view instead of a
    `.partial` trajectory.
- **Breaking (0.y.z):** `TrajectoryRecorder` is now `EvidenceRecorder`;
  `review_usage()` is replaced by the host-owned `trajectory.run_usage()`, and
  `build_trajectory()` and the `Redactor` class are deleted. `daydream.atif` moves to
  `daydream.benchmarks.atif`, which ordinary runs never import (#1903).

### Added

- `python -m daydream.benchmarks.harbor RUN_DIR OUT_DIR` exports a finished run's evidence
  as Harbor-compatible ATIF: `trajectory.json` with every fork embedded as a subagent
  trajectory, plus flat `trajectory.subagent-*.json` files for Harbor's trace extraction.
  Each file is checked with Harbor's validator (#1903).
- `daydream evidence verify RUN_DIR` reads a run's evidence back and reports each
  document's record count, size, SHA-256 and seal, exiting 1 when anything is incomplete (#1903).
- Every committed review writes a schema-versioned summary, `review-summary.json`, beside its
  sealed result (`.daydream/deep/review-summary.json` in the `deep` flow), and offers it as
  `FinalizedReview.summary` and `CommittedReviewResult.summary`
  ([#1899](https://github.com/existential-birds/daydream/issues/1899), #1918): counts, terminal
  states, budget stops and retries by reason, and each phase's resolved settings, usage, cost
  and wall time, with unrecorded values `null`. Local evidence gains per-phase usage shares,
  each retry's failure class and the host schedule's refused dispatches. See
  [committed-review summary](docs/runtime.md#committed-review-summary).
- `run_committed_review` opens its own tracing run (flow `committed-review`), so the
  operator's `--trace-to` / `DAYDREAM_TRACE_TO` destinations, including the `local` file,
  record committed reviews as they do runner flows
  ([#1788](https://github.com/existential-birds/daydream/issues/1788), #1937). Tracing stays off by
  default. See [committed-review evidence](docs/observability.md#committed-review-evidence).
- **agent skills:** Daydream trace analysis takes independent finding labels
  ([#1900](https://github.com/existential-birds/daydream/issues/1900), #1936).
  `cohort.py select --labels FILE` reads JSONL labels (`matched`, `valid_unmatched` or `wrong`
  for a finding's `item_uid`, or `missed` with free-text `issue`), each with its `source` and an
  optional `note`, and freezes them in the manifest with the file's SHA-256. A label for a run
  or finding outside the cohort is a selection error, and an unlabeled run stays `unknown`.
  `trace.py summary --manifest` and report templates show a run's labels, and `finding_quality`
  assessments can cite them as validated evidence.

### Removed

- The Codex adapter no longer reads `result` or `output` from `turn.completed`
  ([#1817](https://github.com/existential-birds/daydream/issues/1817), #1941). No observed Codex build
  (0.139.0, 0.163.0, 0.169.0) emits either key, with or without `--output-schema`; schema output
  still comes from the final `agent_message` text, and the `structured_output_parse_failed`
  parser warning is gone.
- **Breaking (0.y.z):** The training stages, outcome model, reward calibration and
  capture-time reward are deleted
  ([#1898](https://github.com/existential-birds/daydream/issues/1898), #1919):
  - `daydream train` and `daydream corpus calibrate-reward` are gone; `train` is no longer a
    recognized verb.
  - The training stage coordinator, stacks, lineage guard, gate, outcome reward model,
    calibration and capture-time reward scoring are deleted.
  - New records are `daydream.run.v4`, with no `scoring` section, and
    `daydream.observation.v4`, with no reward fields in harvest annotations.
  - Corpus projections drop the reward, posterior and decisive fields.
  - Earlier stores, `daydream.snapshot.v1` snapshots and Hub destinations are refused with the
    existing message and nothing is converted; use a fresh store or destination.
- **Breaking (0.y.z):** Persisted fields that stayed constant once every finding is verified by
  one reviewer are removed ([#1895](https://github.com/existential-birds/daydream/issues/1895), #1920):
  - New records are `daydream.run.v5`, with no `findings.claims`, `findings.derivation` or
    `verification.item_associations` (it repeated `findings.items` identities) and no `model` or `deep`
    in `provenance.effective_configuration`.
  - Run manifests are schema `4.0` and archive indexes schema 11, with no `run.model` or
    `run.deep`.
  - `recommendation-verdicts.json` has no `selection` block, and `phase_verify_recommendations`
    returns only the verdicts payload. The Verdict Join table now shows the flagged
    `contradicts`/`uncertain` counts in place of the separate "Recommendation verification" line.
  - The analyzer's `evaluation.json` has no `whole_file_anchors`, `location.items[].lens` or
    `pairs[].a_lens`/`b_lens`.
  - Earlier records, stores and archive indexes are refused with the existing messages and
    nothing is converted; use a fresh store, Hub destination or archive directory.
- **Breaking (0.y.z):** Data paths with no producer, or that only repeated another field, found during
  [#1920](https://github.com/existential-birds/daydream/pull/1920), are removed
  ([#1921](https://github.com/existential-birds/daydream/pull/1921)):
  - The unverified-location demotion is gone. Its producer was retired in
    [#1834](https://github.com/existential-birds/daydream/issues/1834), so no finding carried
    `location_cited_line` or `location_distrust`. `--findings-out` findings drop
    `location_distrust`, `severity_before_demotion` and the redundant `severity_off_vocabulary`
    (an unrecognized severity already withholds approval). Ordinary findings move to schema
    version 6 and immutable-input findings to 7. Readers refuse earlier versions with the
    existing "unsupported schema version" message.
  - The analyzer's `evaluation.json` drops `distrusted_items`, `relocated_items` and each
    location item's `cited_line` and `location_distrust`.
  - The corpus `stack` dimension, which no producer filled after
    [#1895](https://github.com/existential-birds/daydream/issues/1895), is removed along with
    `daydream corpus build --max-stack-share`. Corpus records move to training-record schema
    `"4"`, annotation queues to `daydream.annotation-queue.v3`, annotation exports to
    `daydream.annotation-export.v3`, annotation snapshots to `annotation-snapshot/1055-snapshot-r2` and the
    lineage `share_caps` block to version 2. Adjudication report strata are keyed by profile
    only. Earlier queues and exports are refused with the existing messages and nothing is
    converted; rebuild the corpus and re-export the queue.
  - `daydream corpus adjudicate report` drops `outcome_coverage.total`,
    `admission_gate.outcome_bearing_total`, `admission_gate.total` and the misnamed
    `admission_gate.passes_80pct`, which all repeated `outcome_coverage.adjudicated`
    ([#1927](https://github.com/existential-birds/daydream/issues/1927),
    [#1929](https://github.com/existential-birds/daydream/issues/1929), #1920, #1921). `admission_gate.gate_version`
    is 2; read `outcome_coverage.adjudicated > 0` where `passes_80pct` was read.
  - A merged item's `id` must be an integer display position
    ([finding identity](docs/extensions.md#finding-identity)). The fix gate now checks
    `merged-items.json` the same way review finalization does and stops before fixing when
    an extension step left malformed items. The Verdict Join table no longer has an "Other"
    row.
- **Breaking (0.y.z):** Built-in phases and helpers expect canonical items as the fix gate
  produces them, and some Python names are removed
  ([#1921](https://github.com/existential-birds/daydream/pull/1921)):
  - `daydream.phases.phase_fix`, `phase_fix_batched`, `phase_fix_parallel`,
    `group_items_by_footprint` and `phase_fix_verify` no longer default a missing
    `description`, drop non-string `related_files` entries, accept a missing integer `id`
    or report a missing `item_uid` as `ValueError`. A malformed item raises `TypeError` or
    `KeyError`; `phase_fix_parallel` records a missing `description` or a non-string
    `related_files` entry as that group's failure, and raises `KeyError` for a missing
    `item_uid` before any group starts
    ([#1924](https://github.com/existential-birds/daydream/issues/1924)).
  - `daydream.phases.phase_verify_recommendations(backend, work, items, *, deep_dir, strategy,
    run_context)` takes the fix gate's validated items instead of a `merged_items_path` that
    it re-read, so a later rewrite of `merged-items.json` can no longer crash verification or
    change which findings it verifies. In the built-in flow its prompt lists findings in the gate's
    severity order.
  - `daydream.pr_review.extract_item_fields` and `ItemFields` are removed; use
    `parsed_issues_from_items` ([#1922](https://github.com/existential-birds/daydream/issues/1922), #1921).
    `daydream.training.corpus_projection.provenance.extract_provenance` is now
    `extract_profile` and returns only the profile mapping. `ParsedIssue` and
    `daydream.findings.ArtifactFinding` drop `location_distrust`, `severity_before_demotion` and
    `severity_off_vocabulary`, and `BuildFrozenCorpusConfig` drops `max_stack_share`.

### Fixed

- Codex runs no longer report a parser coverage gap (`codex_parser_coverage`, analyzed as
  `parser_coverage_gap`) for Codex's own stderr. Codex always prints `Reading prompt from
  stdin...` there, and configured MCP servers can log to it. Stderr was merged into the JSON
  stdout stream, so every clean run counted at least one non-JSON line. Stderr now has its own pipe and is no longer
  counted as stream lines in lifecycle evidence. On a non-zero exit the `CodexError` still
  quotes Codex's redacted stderr cause, such as a required MCP server failing to initialize.
  See [Codex lifecycle evidence](docs/observability.md#codex-lifecycle-evidence) (#1958).
- A fixing run on a checkout with tracked uncommitted edits now reviews one diff, from the
  pinned merge base to the frozen working tree, instead of the commits' diff followed by a
  second diff from `HEAD`. A file changed both in a commit and in the working tree was
  offered in two line coordinates under one `head_sha` label, so a claim at the line the
  reviewer read in the checkout could be refused, or recorded and sent to the fixer at the
  committed `HEAD` line. For such runs `diff.patch`, `diff_key`, `hunk-index.json` and
  assignment ranges change: each path has one block whose new side counts working-tree lines.
  If the working tree cannot be frozen the run stops with a Git error before review, where it
  used to review the two-part diff. Clean checkouts and result schemas are unchanged
  ([#1910](https://github.com/existential-birds/daydream/issues/1910), #1939). See
  [captured local source](docs/runtime.md#captured-local-source).
- A review assignment that holds every diff block of a path, such as a type change's deletion
  then addition, no longer gives a hunk a source range one line too long. The last hunk of each
  block but the final one counted the next block's `---` and `+++` lines as source lines, so its
  range could run past end of file, and a deletion block gained a new-side `0..0` reference that
  no selector could match. A regular file changed to a symlink is now assigned `old 1..3` and
  `new 1..1` instead of `old 1..4`, `new 0..0` and `new 1..1`
  ([#1909](https://github.com/existential-birds/daydream/issues/1909), #1934).
- A `merged-items.json` nested too deeply for the JSON parser no longer crashes the run.
  Review finalization warns "Cannot validate terminal findings: RecursionError", as it
  already did for other malformed merged items, and the fix gate stops at its preflight
  ("merged items are malformed: RecursionError")
  ([#1931](https://github.com/existential-birds/daydream/issues/1931), #1921).
- PR posting no longer crashes or treats damage as a clean review when `merged-items.json`
  is too deeply nested, not UTF-8, not an object whose `items` is a list of objects, or holds
  items without a file. A completed review warns that it could not read the file and skips
  the post, so no approval follows. An unfinished review with a review summary, as the
  built-in flow always supplies, now posts that outcome as a comment without findings, and
  the comment says the findings could not be read. The same holds when review finalization
  rejected items an extension step rewrote or deleted (for example an unconfined path):
  such findings are no longer posted, and the comment no longer says the review did not
  finish ([#1932](https://github.com/existential-birds/daydream/issues/1932), #1921).
- Run-data capture records a too deeply nested artifact as `malformed_json` instead of
  losing the run record ("Run evidence could not be persisted (RecursionError)")
  ([#1932](https://github.com/existential-birds/daydream/issues/1932), #1921).
- A Codex invocation that asks for no persisted session, as every committed-review
  invocation does, now runs with `--ephemeral`, so Codex writes no session rollout or
  thread rows for it under its home. Before, the Codex backend accepted
  `persist_session=False` and ignored it, so Codex kept every invocation's session history
  ([#1816](https://github.com/existential-birds/daydream/issues/1816), #1914). Such an invocation
  is never resumed and returns no continuation; persisted invocations and resume are
  unchanged. Every Codex request's evidence now records `persist_session` instead of
  leaving it unset. See [Codex host tools](docs/runtime.md#codex-host-tools).
- When Codex exits with an error, such as a required MCP server it cannot initialize,
  the raised error now shows Codex's own cause line
  (`required MCP servers failed to initialize: <name>`). Before, the bounded excerpt kept
  only the last output lines, which were backtrace frames. Blank lines and backtraces
  (the `Stack backtrace:` header and its frames) are still counted but no longer shown;
  redaction and the excerpt's size bounds are unchanged
  ([#1818](https://github.com/existential-birds/daydream/issues/1818), #1914).
- A Codex MCP tool result is now recorded as its text blocks joined with newlines, or as
  JSON for any other content, including a result that carries only structured content.
  Before, it was recorded as the Python repr of the content list, such as
  `[{'type': 'text', 'text': 'refused'}]`. An empty result with no structured content is
  now recorded as empty instead of `[]`, so evaluation flags it as `empty_tool_result`.
  This changes the recorded tool-result evidence for every Codex invocation, including
  `daydream --backend codex` and committed review's host-tool results
  ([#1818](https://github.com/existential-birds/daydream/issues/1818), #1914).
- An archived fixing run whose review completed with no findings is now recorded with
  `pipeline_status: succeeded` instead of `partial`. Fix and test are no longer required
  when this session's sealed review is complete with zero findings; already archived rows
  are unchanged ([#1889](https://github.com/existential-birds/daydream/issues/1889), #1913).
- Finalized artifact trees that hold a directory beside a sibling whose name extends it with
  a byte that sorts before `/`, such as `evidence/` beside `evidence.otlp.jsonl`, publish and
  reopen again. Manifest validation now checks the depth-first order the tree walk writes
  instead of refusing those manifests as unsorted, a refusal that could leave a publication
  stuck in recovery ([#1904](https://github.com/existential-birds/daydream/issues/1904), #1911).
  Persisted manifests keep their format.
- A fixing run that reviews uncommitted tracked edits now attributes new-side supporting
  source references to the reviewed working bytes, frozen when the diff is taken, instead
  of the committed `HEAD` file, so a reference to an uncommitted line is no longer refused
  as out of range or recorded with `HEAD`'s digest
  ([#1890](https://github.com/existential-birds/daydream/issues/1890), #1908). Untracked files
  stay unavailable as supporting sources; result schemas are unchanged. See
  [captured local source](docs/runtime.md#captured-local-source).
- The test suite passes on macOS again: the committed-review test for a changed path whose
  diff header overflows an assignment staged a 4,000-byte path through the working tree, which
  macOS's 1,024-byte path limit refuses. It now records the path in Git without writing it to
  disk, so `make check` (and the pre-push hook) no longer fails there (#1902).
- The review-completion tests no longer run the `gh` found on `PATH`. Their runs called
  `gh api /user` and `gh pr view`, and the loop-mode finalization row sent a review POST to
  `o/r`, so the outcome depended on the host's `gh` and any credential it could still find.
  Every such call now goes to the FakeGh harness
  ([#1801](https://github.com/existential-birds/daydream/issues/1801), #1906).
- The post-findings test that forbids live trajectory reads no longer leaves stubs behind.
  Posting imported the built-in flow modules while the test's patches were active, so
  those modules kept the failing stubs and review and findings-artifact tests that ran
  later in the same process failed. The modules are now imported before patching, and the
  test patches the recorder's ContextVar instead of the package attribute, so it also
  catches code that imported `get_current_recorder` by name
  ([#1800](https://github.com/existential-birds/daydream/issues/1800), #1915).
- The CLI signal test no longer writes into the real `~/.daydream`. Its `daydream`
  subprocess inherited `HOME`, so every run left runtime and workspace directories
  for a temporary repository in the operator's home; the child now runs with `HOME`
  under the test's temporary directory
  ([#1790](https://github.com/existential-birds/daydream/issues/1790), #1915).
- Each committed-review sealed-result corruption case now pins the validator message of the
  guard it targets, so a corruption rejected by the wrong guard, or a new case with no
  expected message, fails the test instead of matching any error
  ([#1804](https://github.com/existential-birds/daydream/issues/1804), #1916).
- `ImmutableReviewInput` accepts every pull request title and description GitHub accepts,
  so hosted reviews of PRs with descriptions over 8 KiB no longer fail before analysis
  ([#1761](https://github.com/existential-birds/daydream/issues/1761), #1905). `title` and `body`
  are bounded to 256 and 65,536 characters (code points), GitHub's own limits, instead of
  512 and 8,192 UTF-8 bytes; `context` keeps its 65,536-byte bound. Daydream releases before
  this one refuse envelopes, results and findings that use the wider bounds, so upgrade
  readers before writers. A plan whose findings export cannot hold its coverage and any
  immutable input beside one maximal claim submission is now refused before review
  instead of running with no capacity to retain a claim. A `review_source` page of text
  dense in control characters, which a result's JSON escapes to six bytes each, no longer
  exceeds the host's result bound and ends the assignment: each page also stays within
  64 KiB escaped. See [immutable PR inputs](docs/runtime.md#immutable-pr-inputs).

### Security

- Require MCP Python SDK 1.30 or newer on the 1.x release line and Requests 2.33 or
  newer on the 2.x release line so package installs select versions with the upstream
  security fixes ([MCP advisory](https://github.com/advisories/GHSA-qx49-fqc8-xw99),
  [Requests advisory](https://github.com/advisories/GHSA-gc5v-m9x4-r6x2)) (#1948).

## [0.36.0] - 2026-11-15

### Changed

- The committed-review tests now pin the immutable review envelope's UTF-8 byte bounds for
  `title`, `body` and `context` (512, 8,192 and 65,536 bytes) from both sides, and every fault arm
  of their case helpers is either exercised or deleted. Newly exercised rows cover refusals no
  test protected before, including a review diff key that does not match the reconstructed diff
  and blank hosted provider or model names. Test-only; no runtime behaviour changes
  ([#1826](https://github.com/existential-birds/daydream/issues/1826),
  [#1827](https://github.com/existential-birds/daydream/issues/1827), #1894).

### Removed

- This repository no longer runs its own Daydream review bot: its repository-only
  `daydream-command.yml`, `daydream-review.yml` and `daydream-post.yml` workflows, the Codex CLI
  pin they installed (`.github/workflows/package.json`) and that pin's Dependabot npm block are
  gone. Reviews of this repository come from the hosted review service. No package user is
  affected: `daydream setup` and the packaged templates it installs do not depend on them (#1881).
- **Breaking (0.y.z):** The refusals that 0.35.0 kept only to name the replaced staged
  reviewer's review-profile keys, findings supervisor and prompt names are deleted
  ([#1859](https://github.com/existential-birds/daydream/issues/1859), #1892):
  - A review profile's former `[pipeline]` keys (`assignment_policy`, `structural_enabled`,
    `arbitration_enabled`, `arbitration_min_severity`, `arbitration_contested_location`,
    `suppression_enabled`, `suppression_severity_classes` and
    `suppression_confidence_classes`) get the generic `pipeline: unknown key` error that
    names the first one, instead of one naming each as removed.
    `review_profile.REMOVED_PROFILE_KEYS` is deleted.
  - The former strategy names (`intent`, `alternatives`, `discovery.per_stack`,
    `discovery.structural`, `suppression`, `merge`, `supervision` and `arbitration`) are
    accepted again, like any strategy name an extension step may read: they count in the
    profile digest and steer nothing. A profile that set `strategies.arbitration` to steer
    the challenge now loads silently; set `strategies.challenge` instead.
  - The `supervisor` repository setting and its `DaydreamFileConfig.supervisor` field are no
    longer recognized: a review no longer refuses `supervisor = "rules"` or `"llm"`, and the
    key is handled like any other top-level key Daydream does not read.
    `supervisor_deny_globs` and `tool_supervisor` are unchanged.
  - `extensions.registry.REMOVED_PROMPTS` is deleted. Overriding one of the former prompt
    names (`intent`, `alternatives`, `per-stack`, `structural`, `generic-fallback`,
    `arbiter`, `supervise`, `suppression`, `merge`) registers like any extension prompt and
    never runs; `daydream ext validate` no longer fails on it.
- **Breaking (0.y.z):** The replaced staged reviewer's command-line options, flow aliases and
  `RunConfig` fields, which 0.35.0 kept only to refuse them with guidance, are deleted
  ([#1857](https://github.com/existential-birds/daydream/issues/1857), #1885):
  - `--shallow`, `--stack`/`-s`, `--precision`, `--latency-profile`, `--no-review-cache`,
    `--start-at`, `--parse-model` and `--per-stack-review-model` now get the parser's own
    usage error and exit 2, for example `daydream: error: unrecognized arguments: --shallow`.
    Command lines that accepted some of them and ignored them are rejected the same way:
    `--start-at` or `--stack` with a custom `--flow`; `--stack`, `--precision` or
    `--latency-profile` with `--diagram-only`; and `--latency-profile` on `daydream improve`.
    Drop them.
  - `deep` is the only built-in flow alias. `review` and `shallow` (`--flow review`,
    `flow_name="shallow"`) are ordinary custom flow names: unless an extension registers
    one, the run stops with the Extension Error `flow 'shallow' is not registered; run
    'daydream ext validate' to check the extension registry` and exit 1. Omit the flow
    (`flow_name=None`) for the default review.
  - `RunConfig.stack`, `start_at`, `latency_profile`, `parse_model`, `shallow`,
    `precision_mode` and `review_cache_enabled`, and `run_config.replaced_review_options`.
    Passing one of these fields raises `TypeError` (unexpected keyword argument), where
    `runner.run` used to refuse it with exit 1 or ignore it.
  - The `daydream.stack` trace span attribute and the `stack` parameter of `step_scope`.
    The archive index's `skill` column goes with the stored-format change below.
- **Breaking (0.y.z):** The replaced staged reviewer's repository settings, which 0.35.0
  named in one warning and ignored, are no longer recognized
  ([#1858](https://github.com/existential-birds/daydream/issues/1858), #1888): `latency_profile`,
  `shallow_fanout_threshold`, `precision_mode`, `deep_shard_enabled`, `deep_shard_max_files`,
  `deep_shard_max_bytes`, `deep_shard_fanout_cap`, `deep_shard_frontier_max`,
  `review_cache_enabled`, `review_cache_max_entries`, `review_cache_max_bytes`,
  `review_cache_max_age_days` and `verify_all`, with their `DaydreamFileConfig` fields.
  - Any top-level key in `.daydream.toml` or `[tool.daydream]` that Daydream does not read now
    fails to load the configuration, before any work, with one error naming each key, for
    example `Unrecognized daydream settings in .daydream.toml or [tool.daydream]:
    precision_mode` and exit 1; such keys used to be ignored. This includes
    `[tool.daydream.bench]`, which used to log a warning, and misspellings such as
    `test-command` for `test_command`. `[tool.daydream.workspace]` is read from
    `pyproject.toml` only, as before. Every route that loads repository
    configuration is affected: CLI review and fixing, `--diagram-only`, Improve, and a
    non-hosted committed review without a supplied `file_config`. Remove the keys.
  - Phase tables still accept any phase name, for extension phases, so tables for the retired
    phases (`intent`, `merge`, `parse`, `per_stack_review`, `supervise`, `suppression` and
    `wonder`) are now ignored without notice.
- **Breaking (0.y.z):** Readers of files that only the replaced staged reviewer wrote are
  deleted ([#1860](https://github.com/existential-birds/daydream/issues/1860), #1896):
  - `daydream.deep.routing_record.read_routing_record`, which read `latency-routing.json`. The
    archived `evaluation.json` no longer has the `latency_profile` and `routing` keys, and
    archive finalization no longer requires them.
  - The evaluation's `findings.stacks`, `findings.dedup` and `findings.per_lens`, which counted
    `stack-*-records.json`, `dedup-candidates.json` and `alternatives.json`. Evaluating an old
    run directory reports no per-lens, per-stack or dedup counts, and its finding total comes
    only from `merged-items.json` or the rendered review, else 0.
  - The verifier's selection residue. `recommendation-verdicts.json`, and so the
    `verification` evidence a dataset record captures, no longer carries the selection's
    `mode`, `skipped`, `reused` and `rule_version`, or each decision's `provenance`,
    `content_digest` and `verdict_reused`. Each decision keeps `item_uid`, `item_id`,
    `selected`, `reason_code` and `reason`.
- **Breaking (0.y.z):** Leftovers of the replaced reviewer's phases, flags and public
  directories are deleted ([#1861](https://github.com/existential-birds/daydream/issues/1861), #1896):
  - `DaydreamPhase.PARSE`, `INTENT` and `ALTERNATIVES`, and the run-info labels "Parse
    Feedback", "Understand Intent", "Alternatives" and "Merge Findings". No build emits these
    phases; a stored trajectory that names one is rendered under its own name ("Parse"), like
    any phase the renderer does not know.
  - The refusals of `--review-backend`, `--fix-backend`, `--test-backend`,
    `--exploration-model`, `--review-model`, `--arbiter-model`, `--fix-model` and
    `--test-model` that named their configuration-table replacement. Each now gets the
    parser's own usage error and exit 2, for example
    `daydream: error: unrecognized arguments: --fix-backend=claude`; set
    `[tool.daydream.phases.<phase>] backend` or `model` instead.
  - The `intents` and `review-cache` public `.daydream/` directories. Nothing writes either
    one. A run now deletes an existing `.daydream/review-cache/` from an earlier build when it
    starts, instead of carrying it into its published outputs.
- **Breaking (0.y.z):** Stored formats drop the names of the replaced reviewer's phases and
  lenses, and each changed format has a new version. Earlier versions are refused with their
  existing messages and never converted or deleted
  ([#1852](https://github.com/existential-birds/daydream/issues/1852), #1896):
  - Findings artifacts (`--findings-out`, the bot's `findings.json`) drop each finding's
    `is_cross_stack` and move from schema 2 to 4, and immutable PR exports from 3 to 5.
    `post-findings` refuses an earlier artifact with `artifact failed schema validation:
    unsupported schema version 2`. The packaged producer and poster install the same release,
    so only a review started on an earlier release and posted after the upgrade is refused
    (the bot reports the failure on the PR); rerun the bot command. A consumer that reads
    findings artifacts must accept the new versions and stop reading `is_cross_stack`.
  - Dataset run records move from `daydream.run.v1` to `daydream.run.v2`: `provenance` no
    longer has `latency_profile`, `latency_route` or `latency_routing`, and its
    `effective_configuration` no longer has `skill` or `phases.per_stack_review` and takes the
    archive's renamed `review_backend` and `review_model` (below). A record store or Hub
    dataset holding version 1 records is refused (`invalid_or_unknown_record_schema`,
    `invalid_or_unknown_manifest`); capture into a fresh store and Hub dataset.
  - The archive index moves from schema 9 to 10 and the run manifest from `2.0` to `3.0`. The
    `skill` column and `run.skill` field are gone. `per_stack_review_backend` and
    `per_stack_review_model`, which already held the review phase's resolved backend and model,
    are renamed `review_backend` and `review_model`; `review_backend` therefore no longer holds
    only an explicitly configured review backend, and both are empty for a run without a
    review. An existing index is refused with `unsupported archive index schema ... use a
    fresh archive directory`; use one.
  - The default model and reasoning-effort tables (`PHASE_DEFAULT_MODELS`,
    `DEEP_PHASE_DEFAULT_EFFORT`) lose their `parse`, `per_stack_review`, `intent`, `wonder`
    and `merge` rows; no phase with these names runs.
  - Canonical items accept only `per-stack` as a `lens`; an extension step that writes
    `cross-stack`, `structural` or `wonder` fails the review's findings check. The report lists
    every finding under one Issues heading, without the Structural Review, Cross-Stack Issues
    and Wonder Findings groups or the `[cross-stack]` prefix, and the verifier no longer exempts
    a lens: every finding is verified. The Verdict Join table has no Structural row.
  - The extension API moves from 10 to 11: `CommentFinding`, which a finding renderer
    receives, no longer has `is_cross_stack`. Declare `DAYDREAM_EXT_API = 11`.
- **Breaking (0.y.z):** The tool-free agent mode that only the staged reviewer used is deleted
  ([#1850](https://github.com/existential-birds/daydream/issues/1850), #1896): `run_agent`'s
  `tools_disabled` argument, the backend capability `supports_tools_disabled` and `PiBackend`'s
  tools-disabled path, which sent the prompt on standard input. Passing `tools_disabled` raises
  `TypeError`, and `review_system_instructions` now requires an investigation ledger. The
  packaged Pi extension no longer reads a submission assignment that nothing sets, the Pi
  preamble no longer mentions staged reviews, and `git_ops.committed_diff`, which nothing
  called, is gone.

### Fixed

- Data capture commits again when the dataset store is on a Docker Desktop (macOS) bind mount, as
  it did before 0.35.0 (#1883, #1897). Those mounts can grant a held file lock to another descriptor, so a
  commit's interrupted-write recovery took a live staged record for abandoned and deleted it, and
  `commit_run` failed with `persistence_failed`. Recovery now also requires a staged `*.tmp` file
  to be untouched for an hour, so an interrupted write's leftover is removed an hour later
  instead of at the next commit.
- `daydream setup` now installs the Daydream version that ran it. The packaged bot workflows
  carried a hard-coded commit that always lagged the release shipping them (the 0.35.2 templates
  installed v0.35.1, and every release from 0.28 to 0.35.0 installed a 0.28.0-era commit). They now
  carry a placeholder, and setup pins every Daydream install line, producer and poster alike, to
  the full commit of the release tag `v<version>` of the Daydream running it, peeling an
  annotated tag to its commit. A build whose version has no release tag (a development build)
  refuses before registering or depositing anything. `daydream setup --verify` compares
  installed workflows with the templates pinned to the running release, so workflows installed by
  an earlier release read as customized: rerun `daydream setup` to move an existing install to
  the release you run. **Breaking (0.y.z)** for manual copies only: replace the placeholder as
  the [workflow README](daydream/templates/workflows/README.md#daydream-pin) describes
  ([#1884](https://github.com/existential-birds/daydream/issues/1884), #1886).
- Test healing saves and restores a forbidden generated-file edit whose bytes are not UTF-8,
  instead of stopping the fixing run with `UnicodeDecodeError`. Its recovery patch shows each
  such byte as U+FFFD, as review diffs do; the smart-quote scrub still skips an attribution diff
  that is not UTF-8 ([#1870](https://github.com/existential-birds/daydream/issues/1870), #1887).
- A changed path that fits the checkout but sits over the OS path limit at the capture
  destination fails capture with the path, its length there and the limit, instead of
  "captured native source population changed", which describes a concurrent change
  ([#1870](https://github.com/existential-birds/daydream/issues/1870), #1887).
- A Pi committed-review turn that settles with nothing accepted and no host failure now raises
  the shared `host_tools.UnsubmittedTurn`, as Claude and Codex do, instead of a retryable stream
  truncation: it gets one fresh conversation (none after an earlier retryable provider failure)
  and seals `missing_output` if that one ends unsubmitted too, and the outage circuit records it
  as a completed turn. Before, it was retried up to the full attempt count and each try counted
  as a provider failure, which could open the circuit for the whole run. A stream that ends
  before it settles is still a truncation
  ([#1872](https://github.com/existential-birds/daydream/issues/1872), #1887).
- A diagram can cite a route file such as `src/routes/[slug]/+page.ts` or
  `app/routes/users.$userId.tsx`. Its spec's `file` fields no longer carry the model-path
  pattern; grounding accepts a citation that exactly names a Git-observed path of the captured
  change or the checked-out tree and holds every other path to the model grammar, so a bracket
  path that names no such file is still refused. Posting reads each cited file from the head
  tree by its exact name, percent-encoded on GitHub's contents API, and never expands it
  ([#1879](https://github.com/existential-birds/daydream/issues/1879), #1887).
- A `--fix` run on a checkout with tracked uncommitted edits no longer presents the committed
  head as the whole reviewed subject. It prints that those edits are reviewed with the commits
  and committed with the fixes, and its review coverage and committed review result mark
  `analyzed_revision` with `tracked_worktree_edits: true`. That coverage and terminal result use
  the new version 3, and the committed review result the new schema 13
  (`RESULT_VERSIONS["worktree"]`), which earlier builds reject; only schema 13 may carry the
  marker. A clean checkout records and prints what it did before. A commit-bound findings
  artifact refuses the marker as it refuses a captured `source_id`
  ([#1828](https://github.com/existential-birds/daydream/issues/1828), #1891).
- An archived run whose base-to-head diff is empty now has pipeline status `succeeded` instead of
  `partial`. It returns before any merge, fix or test phase, and the archive now accepts its sealed
  no-diff review, bound to the same session, as the evidence that it finished
  ([#1847](https://github.com/existential-birds/daydream/issues/1847), #1891).
- A run captured with `--capture-data` is no longer recorded, or uploaded, as `success` when
  archive integrity or publication of its outputs then fails and the command exits 1. Capture
  and upload now run after archive finalization and publication, and such a run is recorded as
  `failed` ([#1853](https://github.com/existential-birds/daydream/issues/1853), #1891).

## [0.35.2] - 2026-11-15

### Changed

- The bot workflows install Daydream at the v0.35.1 release commit (`7e036838`) instead of the
  v0.35.0 one: the repository's review and post workflows, which take effect on merge, and the
  packaged split and single-file templates. The 0.35.1 package's templates still install the
  v0.35.0 pin; this release's templates install the v0.35.1 pin, so `daydream setup` users get
  it now; existing installs read as customized under `daydream setup --verify` until
  `daydream setup` is rerun. Both releases write findings schema 2, so the artifact of a review
  started before this change and posted after it is still accepted. That pin predates the
  route-file fixes below; the bot gets them when it moves to the v0.35.2 release commit
  ([#1641](https://github.com/existential-birds/daydream/issues/1641), #1876).

### Fixed

- A review with a finding on a file whose name has `[`, `]` or `$` (route files such as
  `src/routes/[slug]/+page.ts` or `app/routes/users.$userId.tsx`) no longer fails. The
  findings check after the review held each finding's file to the narrower grammar for paths a
  model writes, so one such finding failed the whole review with `malformed_artifact`, and
  nothing was posted or exported. A finding's file is a path of the captured Git change, so
  the check now only confines it as one (no absolute path, no empty, `.` or `..` part, no
  NUL byte, no symlinked parent directory), and every legal Git name passes. The fix flow
  accepts and edits these files, and every file path Daydream passes Git to diff or restore is
  now a literal pathspec, never a glob that could also match a sibling file. The export and
  posting keep a path with leading or trailing spaces exact instead of trimming it onto
  another name.
  A finding on a path that is not confined (absolute, or with a `..` or `.` part such as a
  leading `./`), which only an extension step that rewrites the findings can produce, still
  fails the review: the sealed result keeps every confirmed finding
  ([#1875](https://github.com/existential-birds/daydream/issues/1875), #1877).
- Console lines no longer drop bracketed text or crash on it. Info, success and dim lines,
  and error titles, used to read their text as Rich markup: the posting line printed
  `PR #7: 2 inline on src/routes//+page.ts` for `src/routes/[slug]/+page.ts`, and a path
  with an unbalanced closing tag, such as `docs/notes[/x].md`, raised `MarkupError` and
  stopped the run before anything was posted. These lines now print their text exactly,
  so `daydream setup --verify` also shows its check names such as `[secrets]`
  ([#1878](https://github.com/existential-birds/daydream/issues/1878), #1877).

## [0.35.1] - 2026-11-15

### Changed

- The bot workflows install Daydream at the v0.35.0 release commit (`feeda70f`) instead of a
  0.28.0-era commit: the repository's review and post workflows and the packaged split and
  single-file templates move together, because the release writes findings schema 2, which the
  old poster rejects. A review started before this change and posted after it may have its
  artifact rejected once; rerun the bot command. The 0.35.0 package's templates still install
  the old pin; this release's templates install the new one, so `daydream setup` users get it
  now; existing installs read as customized under `daydream setup --verify` until
  `daydream setup` is rerun ([#1641](https://github.com/existential-birds/daydream/issues/1641), #1863).
- The repository's own Codex bot review runs on Codex CLI 0.169.0 instead of 0.139.0. From
  v0.35.0 that review runs committed review through
  [Codex host tools](docs/runtime.md#codex-host-tools), and on 0.139.0 a model shell command
  can read the per-attempt callback secret; 0.169.0 does not expose it. The packaged
  templates do not install Codex (#1863).

### Fixed

- A review no longer delivers one defect twice when a later claim restates an earlier one.
  When the challenge confirmed both a claim and a claim that names it in `source_uids` (a
  cross-assignment claim that combines a discovery claim, for example), both were findings:
  the pull request got two comments, and the outcome line, severity counts and
  `--approve-on-clean` counted two. A confirmed claim now replaces every claim it names, so
  along a chain only the last is delivered. The sealed result's `findings`, the report, the
  outcome line, the findings export and posting all read that delivered set, on every route.
  A rejected or unresolved synthesis leaves its predecessors delivered, and `claims` keep
  every claim with its disposition. The result schema versions are unchanged, but v0.35.0
  rejects a 0.35.1 result whose findings leave out a subsumed claim, and 0.35.1 rejects a
  0.35.0 result that delivered one
  ([#1864](https://github.com/existential-birds/daydream/issues/1864), #1866).
- A retried review attempt is now told what its failed attempt admitted, and cannot admit
  the same claim twice. A retry is a fresh conversation that saw every target undecided and
  no claims, so it could install a claim the failed attempt had already admitted, deliver it
  as a second finding, and pay a rejected start for each target it re-decided. Its first
  message now ends with the work's undecided targets, admitted claims and verdicts, and a
  new claim whose payload exactly equals a retained claim's is refused as a correctable
  rejection. A Codex turn that ends unsubmitted after admitting a claim is now retried like
  any other unsubmitted turn
  ([#1831](https://github.com/existential-birds/daydream/issues/1831), #1866).
- The reviewer can run the search helper its guidance names when Daydream is embedded in
  another process or runs from a virtual environment whose `bin` is not on `PATH`. The
  guidance named a bare `daydream search`, which such a shell answered with
  `daydream: command not found`, at the cost of a tool start each time. It now names the
  helper through the running interpreter (`<python> -m daydream search`), and Claude's
  read-only Bash guard admits exactly that form instead of a bare `daydream search`. A
  read-only Codex turn that runs in a clone of the checkout keeps that interpreter path
  even when it lies in the checkout's ignored virtual environment, which the clone lacks
  ([#1830](https://github.com/existential-birds/daydream/issues/1830),
  [#1868](https://github.com/existential-birds/daydream/issues/1868), #1867).
- Author text that quotes the host's search guidance reaches the reviewer unchanged. On
  read-only Pi, a description that quoted it was rewritten before delivery, so the model
  did not read what the sealed result records, and on every backend quoted guidance in a
  prompt could stand in for the host's own copy. The host now appends its guidance, with
  read-only Pi's variant chosen there, once to every search turn's prompt and instructions
  and never rewrites composed text; committed review's first message no longer carries a
  token line for it ([#1825](https://github.com/existential-birds/daydream/issues/1825), #1867).
- An author description, frozen by an embedder or fetched from the pull request, is
  measured against its 65536-byte bound in UTF-8 bytes, as the immutable envelope's
  `context` is. It was measured JSON-escaped twice, for a command-line transport it no
  longer uses: it travels in each assignment's first message, never in the system
  instructions that Codex and Claude pass as one argument. A description heavy in quotes,
  backslashes or control characters was refused, or cut when fetched, well below 64 KiB
  ([#1849](https://github.com/existential-birds/daydream/issues/1849), #1867).
- A committed-review turn on Claude that ends without an accepted `structured_output` is now
  retried instead of leaving its assignment unfinished. The assignment was sealed
  `missing_output` at once, however much of its tool and time allowance remained. Such a
  turn now gets one fresh conversation as the invocation's first retry, as on Codex: it keeps
  what the turn admitted, is told about it, and is refused an exact repeat of an admitted
  claim. It is not retried after an earlier retryable provider failure, it never counts as a
  failure on the outage circuit, and an assignment that ends unsubmitted again is still
  reported as `missing_output` unless a budget or deadline limit stops it first
  ([#1832](https://github.com/existential-birds/daydream/issues/1832), #1871).
- The run details of a posted review now label the committed review's challenge
  "Challenge". It was recorded under the fix flow's verification phase, so every review
  posted with `--comment` showed a "Verify Recommendations" row for work that verified no
  recommendation, and a fixing run folded the challenge's cost into its real verification
  row. Trajectories now record the challenge under a new `challenge` phase; older
  trajectories keep `verify`
  ([#1851](https://github.com/existential-birds/daydream/issues/1851), #1873).
- The `deep` flow's `--findings-out` file no longer fails to write when diagrams or
  warnings push a review whose findings nearly fill the 1 MiB bound over it. The run
  printed "Findings Artifact", exited 1 and left no file for the poster. The writer now
  drops the review context, then the diagrams, then the warnings, each only while still
  over, and logs what it dropped; findings and coverage always stay
  ([#1848](https://github.com/existential-birds/daydream/issues/1848), #1873).
- Diagrams requested with a review keep their time after a large review. Once a review's
  allowances scaled with the change, its window could reach the flow's outer deadline and
  leave the diagram step about 120 seconds, so diagrams that needed longer were not
  produced. With the default profile the diagram step now runs until at least
  `review_wall_budget_s - reviewer_investigation_budget_s - 120` seconds (1,980 s) after it
  starts, what an unscaled review leaves it; runs without diagrams are unchanged. Other
  profiles keep `review_wall_budget_s` as the ceiling for diagrams too
  ([#1841](https://github.com/existential-birds/daydream/issues/1841), #1873).
- A change with a binary file no longer leaves the review incomplete when the reviewer marks that
  file `not_reviewed`. A changed file whose captured diff is binary (Git's `Binary files … differ`,
  with no text hunk) is now decided by the host as `reviewed` with the reason
  `binary change: no text content`; the reviewer owes it no decision but still sees it in the
  catalog and may cite it. Its sealed assignment carries `binary: true` and the report names it. A
  text file the reviewer marks `not_reviewed` still leaves the review incomplete, and a change of
  only binary files completes without a model call. v0.35.0 rejects a sealed result that holds
  such a host decision
  ([#1865](https://github.com/existential-birds/daydream/issues/1865), #1869).
- A changed path longer than 512 characters no longer stops the review before any model call with
  a "narrow the review base" capacity message. Target ids and scope files now accept paths up to
  4096 characters, as source references do. A path whose diff header alone cannot fit one review
  assignment is refused at planning with a message that names it. v0.35.0 rejects a sealed
  result whose target path exceeds 512 characters
  ([#1856](https://github.com/existential-birds/daydream/issues/1856), #1869).
- A changed file containing bytes that are not valid UTF-8, such as a Latin-1 source file, no
  longer crashes review or fixing with `UnicodeDecodeError` before any work starts. The review diff
  shows those bytes as U+FFFD, so the file is reviewed as text, while the captured source keeps the
  raw bytes and their identity. The hosted immutable route reads its diff the same way
  ([#1854](https://github.com/existential-birds/daydream/issues/1854), #1869).

## [0.35.0] - 2026-11-15

### Added

- Committed review (`run_committed_review`) now runs on Claude as well as Pi: select
  `RunConfig(backend="claude")`. Claude serves `review_source`, `review_admit` and the
  terminal `structured_output` from a fresh invocation-local Agent SDK MCP server bound
  to the same host authority, on both SDK client startup routes, with readiness checked
  before any provider request and the dangerous-command, background-Bash and read-only
  guards in force. Claude has no sole-terminal-call rule or output-limit preflight; see
  [Claude host tools](docs/runtime.md#claude-host-tools). Hosted and immutable inputs stay
  Pi-only. `mcp` is now a direct dependency
  ([#1647](https://github.com/existential-birds/daydream/issues/1647), #1784).
- Committed review (`run_committed_review`) now also runs on native Codex: select
  `RunConfig(backend="codex")`. For these invocations the adapter serves `review_source`,
  `review_admit` and the terminal `structured_output` from a fresh MCP server on loopback,
  bound to the same host authority and registered only through additive `-c` overrides
  on `codex exec`, so a rejected submission is corrected in the same conversation.
  A turn that completes without an accepted submission is retried as the invocation's
  first retry: one fresh conversation under the
  [renewal rule](docs/runtime.md#budget-ledger), keeping the target decisions it
  admitted. It is not retried after an earlier retryable provider failure or once it
  admitted a claim, and it never counts as a failure on the outage circuit. An
  assignment that ends unsubmitted is still reported as `missing_output` unless a budget
  or deadline limit stops it first
  ([#1829](https://github.com/existential-birds/daydream/issues/1829), #1833).
  Daydream writes nothing to the Codex home. Codex invocations without host tools (fixing,
  verification, test repair, diagrams and the diagram-only pre-scan) keep their command
  line and environment; their one change is the failed-tool-result fix listed under
  Fixed. Codex shows the model a schema without most
  length, range and pattern limits, replaces the user's developer instructions for the
  invocation, cannot deny its own tools before they run, cannot start an assignment whose
  instructions exceed the platform's single-argument size, and on 0.139.0 and 0.153.4
  lets a model shell command read the per-attempt callback secret; see
  [Codex host tools](docs/runtime.md#codex-host-tools) for these and the versions
  exercised. `uvicorn` is now a direct dependency
  ([#1646](https://github.com/existential-birds/daydream/issues/1646), #1819).
- Committed review (`run_committed_review`) no longer ignores
  `RunConfig.frozen_author_description` on a request without hosted policy.
  The reviewer receives non-blank text as captured untrusted context
  (`historical_context`), which the sealed result's `settings` record. It is context
  with no authority: nothing gives a stated intent precedence over a finding. A
  description bound to a `head_sha` other than the analyzed
  head is refused, and so is one whose encoded size (JSON-escaped twice, as a native
  argument carries it) exceeds 65536 UTF-8 bytes; both refusals precede any model
  work.
  Assignment JSON now escapes DEL, U+0085, U+2028 and U+2029, and quoted text that repeats
  the host's search guidance no longer displaces the host's own copy. See
  [committed review](docs/runtime.md#committed-review-requestresult)
  ([#1641](https://github.com/existential-birds/daydream/issues/1641), #1822).
- `--trace-to local` (or `DAYDREAM_TRACE_TO=local`) records a run's spans as OTLP/JSON
  lines in `otel-trace.jsonl` in its private run directory, with no network or credentials,
  alone or beside remote destinations. Like all tracing it is off by default and follows
  `--trace-content`; the file is never published, archived or captured, and a write failure
  warns once and leaves it without its root span. Extensions can no longer register a trace
  exporter named `local`; see [trace exporters](docs/extensions.md#trace-exporters)
  (part of [#1719](https://github.com/existential-birds/daydream/issues/1719),
  [#1791](https://github.com/existential-birds/daydream/pull/1791)).
- Trace spans record each phase scope as `daydream.phase.start` and `daydream.phase.end`
  events and each fan-out as `daydream.dispatch.start` and `daydream.dispatch.end` events
  on the active span, carrying the trajectory's phase scope and dispatch ids and the phase's
  terminal status ([#1792](https://github.com/existential-birds/daydream/issues/1792),
  [#1798](https://github.com/existential-birds/daydream/pull/1798)).

### Changed

- **Breaking:** one reviewer serves every route. `daydream`, `--review`, `--comment`,
  `--findings-out`, selected fixing (`--fix`), embedded `runner.run` and the packaged bot
  producer now run the [committed-review program](docs/runtime.md#committed-review-requestresult)
  as the `review` step of the `deep` flow; it writes the canonical items and coverage that
  posting, the findings export, capture, diagrams, the embedded result callback and the fix
  cycle already read, plus `.daydream/deep/committed-review.json`. Findings schema 2, the dataset
  record and the embedded callback keep their formats. What changes for callers
  ([#1641](https://github.com/existential-birds/daydream/issues/1641), #1834):
  - Findings carry `severity` (`low`, `medium` or `high`): the reviewer rates each claim and
    the challenge checks the rating with the claim, correcting it by revising the claim, which
    is then challenged again. Comments, the review body, the report, `--findings-out`, the
    hosted `findings.json`, the embedded callback items and the dataset record show it, and
    fixing takes findings in severity order. Findings carry no `confidence`, `lens`,
    `evidence` or `related_files`. `--approve-on-clean` approves a complete review whose
    findings are all `low`; any other finding, including one with an unknown severity or
    none, withholds approval on every route. A fix may no longer create a file the reviewer named; the fix
    footprint is the reviewed change and the finding's file.
  - Committed/immutable/local results move to schemas 10/11/12: every claim revision's
    payload requires `severity`. Restart reviews; results with versions 7/8/9 are rejected.
  - A finding's line is carried only when a new-side source reference of its file covers
    it. A location that only the old side has is placed on the file, with its text intact.
    `build_committed_findings_artifact` applies the same rule to a sealed result, so its
    artifact no longer places such a finding inline on an unrelated head line.
  - Exit status: a review whose analysis is `failed` (no usable evidence, or an unusable
    findings projection) exits 1 on review, comment, fixing and findings export, after its
    report, notice or artifact has been published. An `incomplete` review keeps exit 0 and
    says what was not finished. Every review prints one outcome line when it is sealed,
    before any fix gate: complete, incomplete or failed, the number of confirmed findings
    it delivers (with the reviewer's own count when an extension step changed it, so the
    line agrees with the report) and, when unfinished, the scopes or phases left with
    their reason codes.
    A cancelled review seals and publishes the claims and coverage it had before the
    cancellation propagates; an embedded result callback is not called for it and no
    `--findings-out` artifact is written.
  - `--shallow`, `--stack`, `--precision`, `--latency-profile`, `--no-review-cache` and
    `--start-at` are usage errors on the built-in review flows that say what replaces them;
    the same values on an
    embedded `RunConfig` are refused before any work, and `--shallow`,
    `--no-review-cache` and `--start-at` are refused on `--diagram-only` runs too. Every
    review starts fresh. Repository settings that no longer select anything
    (`precision_mode`, `latency_profile`, `shallow_fanout_threshold`, `deep_shard_*`,
    `review_cache_*`, `verify_all` and the `intent`, `merge`, `parse`, `per_stack_review`,
    `supervise`, `suppression` and `wonder` phase tables) are
    named in one warning and ignored.
  - The reviewer's model and reasoning effort now come from the `review` (discovery) and
    `arbiter` (challenge) phase tables; the `per_stack_review` table no longer selects
    anything. With defaults this changes what runs. On Claude the bulk of the review moves
    from the middle model tier, which per-stack reviews used, to the top tier that
    `review` and `arbiter` default to. On Codex the model is unchanged and the challenge
    runs at `high` effort. On Pi the model still comes from Pi's own settings, but the
    `medium` effort that per-stack reviews pinned is gone and Pi's own default applies. To
    keep the earlier tier, set `model` or `reasoning_effort` under `[phases.review]`
    (and `[phases.arbiter]` for the challenge) to what your `per_stack_review` table or
    its default used.
  - The findings supervisor (`supervisor = "rules"` or `"llm"`) is refused before any work
    until the setting is removed; an extension step in the `deep` flow can rewrite the
    canonical items instead.
  - The pull request description reaches the reviewer as untrusted context and never
    overrides a finding. A description over the context bound is cut to the longest prefix
    that fits, with an in-text marker saying how many bytes were kept. Embedder-supplied
    `frozen_author_description` over the bound, or frozen for another head than the
    approved one, is refused before any work.
  - A review whose review or arbiter backend serves no native host tools (Osprey) is
    refused before any work.
  - Extension API 10: extensions must declare `DAYDREAM_EXT_API = 10`, and one that
    declares an earlier version is rejected before any work. The staged review phases
    are no longer registered, so a flow that names one fails before any work, and only
    the `deep` flow plans the `review` phase.
    Insert steps into `deep` with `set_flow`; review profiles carry strategy text and
    budgets.
  - The artifact dump and the archive no longer contain per-stack records, intent or
    alternatives files. Both retain the sealed result as `deep/committed-review.json`; the
    dataset record does not carry it.

- **Changed defaults (0.y.z):** committed review's allowances grow with the change the
  way the staged reviewer's did. The profile's `reviewer_tool_call_budget` and
  `reviewer_investigation_budget_s` are multiplied by the larger of the diff tier (3, 6
  or 9 above 64 KiB or 1,000 lines, 256 KiB or 5,000, 512 KiB or 10,000) and one per
  four planned batches. A review of a large change therefore uses far more tool calls,
  time and tokens by default than before, in proportion to its size: a 237-file change
  of 1.47 MB that plans 134 batches on Pi had 120 tool calls and a 2,400 s window with
  one discovery conversation, and now has 4,080 tool calls across 134 discovery
  assignments, a cross-assignment and the challenge within 40,380 s. The staged reviewer
  at v0.34.0 planned 7,344 tool calls in 138 first-pass invocations within 37,800 s for
  it. With the default profile `review_wall_budget_s` grows by the tier, to hours for a
  very large change; in every other profile it stays a fixed ceiling, so an embedder
  with a hard outer deadline must set `review_wall_budget_s` to it. Every sealed result
  now records `scale` and `effective_tool_calls` in `settings.limits` beside the
  profile's own values, for small changes too, and the profile shown to the reviewer in
  each assignment carries them; scaling itself does not change the profile digest (the
  removed profile keys below do). With the default profile a change of more than four
  batches in the first tier, or one with a scale of at least 6, 12 or 17 in tiers 3, 6
  and 9, gets a review window as long as the flow's outer review deadline, so diagrams
  generated after a review that used all of it are left about 120 s. A report that names
  the profile keys raising a spent allowance now also says that the review multiplies
  `reviewer_tool_call_budget` and `reviewer_investigation_budget_s` by that `scale` and,
  for spent time, that `review_wall_budget_s` grows with the diff in the default profile
  only
  ([#1836](https://github.com/existential-birds/daydream/issues/1836), #1839, #1834).
- A change of more than four batches is reviewed as one discovery assignment per batch,
  followed by the cross-assignment and the challenge, when the allowance leaves every
  batch two starts. They run ten at a time on Pi and eight on Claude and Codex by default;
  `DAYDREAM_FANOUT_CONCURRENCY` changes that, up to ten. Such a change can no longer be
  reviewed in one conversation, and `settings.assignment_policy.decomposed` can be `true`
  while its `name` is `broad`. A change of at most four batches is one assignment; when
  its diff is in the first tier it is planned exactly as before
  ([#1836](https://github.com/existential-birds/daydream/issues/1836),
  [#1838](https://github.com/existential-birds/daydream/issues/1838), #1839, #1834).
- A split discovery or follow-up assignment receives each of its targets in its first
  message as `review_source` returns it, instead of fetching each with a charged call,
  so its prompt and recorded trajectory are larger. Because those bytes are untrusted
  and now sit in a message of the host's, each header and description line of a supplied
  target begins with a random token that the message's first line announces, and the
  instructions of such an assignment say that only those lines are host-authored
  ([#1836](https://github.com/existential-birds/daydream/issues/1836), #1839).
- Trace agent spans record each retry-ladder stop as a `daydream.retry.stop` event carrying
  the trajectory's `agent_budget_stop` fields as `daydream.retry.*`, with or without a
  trajectory recorder. The run span carries the run's GitHub repository and, when known,
  its pull request number as `daydream.pr_repo` and `daydream.pr_number`, and spans inside
  a dispatched fork carry that fork's trajectory id (`<session>:dispatch:<n>:fork:<m>`) as
  `daydream.trajectory.id` instead of `<session>:<descriptor>`, matching its trajectory
  document ([#1718](https://github.com/existential-birds/daydream/issues/1718),
  [#1793](https://github.com/existential-birds/daydream/pull/1793)).
- Trace attempt spans record each backend diagnostic as a `daydream.backend_diagnostic`
  event in observed order, with its code and, under full content only, its message and
  metadata. The events replace the `daydream.backend_diagnostic.codes` and `.counts`
  attributes. Attempt spans also carry the host's dispatch sizes as
  `daydream.host_dispatch.*` attributes, set before the backend starts, so an attempt
  that fails at startup keeps them, with or without a trajectory recorder
  ([#1718](https://github.com/existential-birds/daydream/issues/1718),
  [#1787](https://github.com/existential-birds/daydream/pull/1787)).
- Dataset publication (`daydream corpus dataset publish` and a review's synchronous
  upload) no longer loads the store's history into memory. It holds the store lock only
  while listing record files, so reviews can commit during a publish; it reads local
  records one at a time and commits at most 64 MiB of shards per commit, each with its
  own receipt, so its memory no longer grows with stored history or the pending backlog.
  `dataset status` no longer reads records. A pending record that fails validation or
  the publication scanner, or an observation whose run is missing from the local store,
  refused, or differs locally from the published run, is now left out while the other
  records publish, where one such record used to stop all publication. The `publish`
  JSON lists it under `skipped` with its kind, identity SHA-256 and error code and
  counts it as `failed`, so `publish` exits 1, `dataset status` reports
  `records_skipped` and exits 1 until a publish skips nothing, and a synchronous review
  reports the upload as failed. Shards now group pending records in store-file order. To
  keep Hub work out of review processes, capture without a destination and schedule
  `publish`; see
  [separate publication](docs/runbooks/record-dataset.md#separate-publication)
  ([#1715](https://github.com/existential-birds/daydream/issues/1715),
  [#1786](https://github.com/existential-birds/daydream/pull/1786)).
- Dataset publication reads the remote `manifest.json` but never remote shards, and
  reads a local published record only to check a run that a pending observation targets,
  so its time grows with the manifest and the pending backlog, not with shard content or
  stored history, and it no longer re-verifies a backlog once per commit. A published
  identity is never sent again, so a different local copy of it is no longer an
  `immutable_identity_conflict` and a damaged one is no longer skipped; an observation
  of a run whose local copy differs is held back as `run_differs_from_published`.
  Publish and `dataset download` no longer re-scan already-published records, so a
  scanner update cannot block either; each new record is still scanned before it is
  sent. A corrupt upload receipt no longer blocks publishing; the next commit replaces
  it. Observation targets resolve against runs in the local store only. Commits are
  sealed in memory, without staged shards under the store's `uploads/` directory;
  publish deletes any staged by earlier versions. `dataset download` reports a moving
  revision as `invalid_revision` instead of `exact_revision_required`
  ([#1678](https://github.com/existential-birds/daydream/issues/1678), #1799).
- Run finalization holds one trajectory document at a time, so its peak memory follows
  the largest document instead of the run's size times the number of consumers. One
  summary pass now feeds timing, evaluation and the archive manifest; dataset capture
  stages documents outside the record store's lock, refusing an oversized record early,
  and the captured record bytes are unchanged; live and `daydream summarize` run info
  fold documents one at a time. Trajectory documents are serialized straight to bytes,
  which spells some floats differently (`0.000015` instead of `1.5e-05`) with identical
  parsed values. For contributors: `snapshot_trajectories` and the package export of
  `compute_timing_summary` are removed; `analyze_session` and
  `build_manifest_from_snapshot` take the `RunSummary` from `summarize_run`, whose
  `timing` replaces `compute_timing_summary(write_snapshot)`
  ([#1714](https://github.com/existential-birds/daydream/issues/1714),
  [#1785](https://github.com/existential-birds/daydream/pull/1785)).
- **Breaking (0.y.z):** A review ends with findings unless fixing is selected.
  `daydream <target>` is now the report-only review that `--review` selects, and
  `RunConfig.output_mode` defaults to `"review"`. `daydream .` and `daydream --yes .` no
  longer apply fixes. To migrate, add `--fix` (`daydream --fix .`, or
  `daydream --fix --yes .` for an unattended run); embedded callers pass
  `output_mode="loop"`. An embedded caller that relied on the old default now gets a
  review that exits 0, with or without `assume="yes"`. `--yes` acts on a fixing run and
  is a usage error without `--fix`, naming what to use; a custom `--flow` keeps it.
  `--flow deep` is now the default review and rejects `--yes` (use `--fix`). To fix what
  a review reported, rerun with `--fix`; `--shallow` no longer exists and `--start-at` is
  refused outside a custom `--flow`, which still reads its own start point (see the
  removed staged reviewer below). A fixing request that could only end as a review used to
  exit 0 and is now refused: `--fix --non-interactive` without `--yes`, `--fix` with
  `--findings-out` and `--flow` with `--fix` are usage errors, and the runner returns 1
  before any work for `output_mode="loop"` whose fix gate cannot be confirmed (no
  terminal, `CI` set or `non_interactive` without `assume="yes"`, or `assume="no"`) or
  that also sets `flow_name="review"` or `findings_out`. On the base branch a default run
  no longer stops with the Wrong Branch error, which now binds a selected fixing run
  only: it reviews the local changes, and with none it prints "No diff found -- nothing
  to review" and exits 0, as a selected fixing run with no diff now also does. A selected
  fixing run's gates, `--comment`, `--diagram-only`, `--findings-out` exports and the
  packaged workflows behave as before. Improve and custom flows run as before with two
  differences in what is recorded and prepared: the `daydream.output_mode` trace
  attribute and a custom step's `config.output_mode` read `review` instead of `loop`
  unless the caller sets a mode, and a caller that explicitly passes a non-fixing mode to
  one of them now records `review_only` as false and, for a custom flow, gets its `.env`
  and `--copy` files in an operational worktree. See
  [fixing selection](docs/runtime.md#validation-and-repair)
  ([#1641](https://github.com/existential-birds/daydream/issues/1641), #1824).
- **Breaking (0.y.z):** Time and tool-call budgets live on one host ledger per
  budget owner: an absolute deadline plus one charged tool-call count
  (`daydream.review_budget.BudgetLedger`, which replaces `ReviewInvestigationBudget`).
  `run_agent` takes `budget=` in place of `wall_budget_s`, `deadline`,
  `tool_call_budget`, `retry_recovery_allowance_s`, `investigation_budget`,
  `tool_call_start_floor` and `max_turns`. `HostToolBinding` charges that ledger when
  Pi admits a tool start and accepts `budget=` (a bare `deadline=` still builds one);
  `restrict()` now only narrows `allowed_tools`, and `charged_starts` is gone. Backends
  that declare `supports_budget_preamble`, such as Pi, receive the ledger's absolute
  `deadline` instead of `wall_budget_s`. The extension API is
  unchanged because `run_agent` is not exported from `daydream.extensions`; callers
  migrate by building `BudgetLedger(owner, wall_s=..., limit=..., deadline=...)`
  ([#1773](https://github.com/existential-birds/daydream/issues/1773), #1774).
- **Breaking (0.y.z):** Committed review reads its limits from the review profile
  only: `[pipeline] reviewer_investigation_budget_s`, `review_wall_budget_s` and
  `reviewer_tool_call_budget`, which the size of the change scales (see the changed
  defaults above), plus a fixed 120 s finalization reserve.
  `CommittedReviewRequest.limits` and `HostedReviewPolicy.limits` are removed. With the
  default profile the window of a review in the first diff tier, of at most four
  batches, grows from about 600 s to about 2520 s
  ([#1773](https://github.com/existential-birds/daydream/issues/1773), #1774).
- **Breaking (0.y.z):** Committed review no longer takes an assignment policy, and the
  `adaptive` policy is gone. `CommittedReviewRequest.assignment_policy` is removed (no
  known caller) and nothing replaces it: every review splits a change of more than four
  batches and keeps a smaller one whole
  ([assignment policy](docs/runtime.md#assignment-policy-and-work)). A review profile that
  sets `[pipeline] assignment_policy`, which unreleased builds accepted, is refused before
  any review work with a message naming the key as removed, as are the staged reviewer's
  profile keys (see the removal of the staged reviewer below). `settings.assignment_policy`
  keeps its shape; its `name` is always `broad`. The profile digest covers no policy: a
  digest recorded by an unreleased build that had the key differs from the one computed
  now for the same profile, the default included, while against 0.34.0 the key changes
  no digest ([#1686](https://github.com/existential-birds/daydream/issues/1686),
  [#1838](https://github.com/existential-birds/daydream/issues/1838), #1814, #1834).
- **Breaking (0.y.z):** `DAYDREAM_FANOUT_CONCURRENCY` now sets the fan-out limit for
  every backend. Unset, each backend keeps its default: Pi 10, Claude and Codex 8,
  Osprey 4 ([#1773](https://github.com/existential-birds/daydream/issues/1773), #1774).
- Every budget stop records its owner, dimension (time or tool calls), limit, spend,
  remaining amount at dispatch and reserved calls once on the trace: as
  `daydream.budget.*` attributes on the agent span it ends, or as a
  `daydream.budget.stop` span event for a review-finalization turn's stop and a
  dispatch refused before any agent runs. A Pi read cut
  short by the deadline now stops as `wall_budget_exceeded` instead of a retryable
  idle stall that advised widening `DAYDREAM_STREAM_IDLE_TIMEOUT_S`
  ([#1773](https://github.com/existential-birds/daydream/issues/1773), #1774).
- The exploration repository survey and Improve's combined recon stop after 50 tool
  calls instead of 50 model turns. Retry backoff uses fixed delays (base 10 s for Pi
  and 2 s for other backends, at most 120 s); only `DAYDREAM_PI_RETRY_ATTEMPTS` remains
  configurable, read by one parser
  ([#1773](https://github.com/existential-birds/daydream/issues/1773), #1774).
- Daydream loads a native backend adapter and its SDK only when a run or phase
  selects it. CLI help, configuration and Codex, Pi or Osprey runs no longer
  import the Claude Agent SDK or unused adapters, which cuts startup memory per
  process. A run loads every adapter it can select when it starts, so a broken
  Claude SDK still fails before any work in runs that use Claude
  ([#1713](https://github.com/existential-birds/daydream/issues/1713),
  [#1762](https://github.com/existential-birds/daydream/pull/1762)).
- The default reviewer tool-call budget rises from 48 to 120. `[pipeline]
  reviewer_tool_call_budget` in a review profile still overrides it
  ([#1762](https://github.com/existential-birds/daydream/pull/1762)).
- **prompt_budget:** collapse sanctioned-transport wrappers (#1768)
- **intent:** remove unused advisory-intent variants and the always-true Pi capability gate (#1769)
- **review:** prove the Codex lifecycle diagnostic reaches staged-review failure coverage (#1770)
- **readme:** link the public benchmarks from the intro (#1823)

### Removed

- **Breaking (0.y.z):** The staged reviewer is removed; the committed-review program
  above is the only reviewer. This is a breaking change released as the next minor
  version under the `0.y.z` policy. No stored format is converted. A fresh review
  rebuilds its own `.daydream/deep/` working directory, as every fresh run did, so the
  previous run's files there are replaced, including the staged reviewer's. Everything
  else an earlier build wrote is left as it is: the review cache
  (`.daydream/review-cache/`, never read again), exploration output and earlier runs'
  records; archive indexes and dataset stores keep their schemas. An older build run
  after this one does the same to this build's `deep/` files. What ends, and what to do
  instead
  ([#1687](https://github.com/existential-birds/daydream/issues/1687),
  [#1641](https://github.com/existential-birds/daydream/issues/1641), #1834):
  - Passes: intent (and its interactive confirmation), design alternatives, per-language
    stack reviews, the structural lens, parse, arbiter, suppression, cross-stack merge,
    automatic sharding, latency profiles and risk-raised effort. Review depth, time and
    tool allowances come from the review profile's `[pipeline]` table; `[phases.review]`
    and `[phases.arbiter]` select the discovery and challenge backends.
  - Shallow mode and stack routing: no single-stack run, forced stack, stack detection for
    review or docs-only stack. Drop `--shallow` and `--stack`, including `--shallow` on a
    `--diagram-only` command line, where it used to be accepted and ignored.
  - Resume and review reuse: no run continues an earlier review or fix run and no
    completed review unit is reused. Rerun the review; delete `.daydream/exploration/`
    to force a fresh diagram-only pre-scan.
  - Diagrams requested with a review are generated after it, not alongside it, so such a
    run takes longer by the diagram time.
  - The exploration pre-scan runs only for `--diagram-only`. A review, the fix step and a
    diagram requested with a review no longer receive its affected-file index or test map.
  - The fixer no longer receives a confirmed-intent file, and earlier verifier verdicts
    are never carried over. Every finding is verified before a fix, because no reviewer
    certifies a finding as routine: the `verify_all` repository setting is ignored and
    named in the same warning as the other replaced settings, so remove it. The verdicts
    artifact always records mode `verify_all`, each selected decision carries reason
    `verify_all`, and its `skipped` and `reused` counters stay at zero.
  - Extensions: the prompt names `intent`, `alternatives`, `per-stack`, `structural`,
    `generic-fallback`, `arbiter`, `supervise`, `suppression` and `merge` are no longer
    seeded, and overriding one fails registration and `daydream ext validate`, naming the
    removed prompt; an extension's own prompt names still register. The step names `intent`,
    `per-stack-reviews`, `per-stack-parse`, `arbiter`, `cross-stack-merge`,
    `single-stack-merge` and `supervise` fail preflight, and `exploration` is a step of
    the diagram-only flow only; the flow data keys `stacks`, `single_stack_mode`,
    `latency_route`, `risk_summary`, `reuse_cache`, `record_pool`, `intent_path`,
    `alts_path`, `intent_authoritative` and `intent_summary` are gone. Put review
    guidance in a review profile and rewrite findings in a flow step after `load-items`.
    A `held` list that a step writes beside the canonical items is no longer rendered as
    `## Held Findings` (an undocumented key, no known caller): keep a finding in `items`
    to have it reported, or report what the step withholds from the step itself.
  - Review profiles: the keys only the staged reviewer read are refused when a profile is
    parsed, before any review work, with one message naming each key as removed:
    `[pipeline]` `structural_enabled`, `arbitration_enabled`, `arbitration_min_severity`,
    `arbitration_contested_location`, `suppression_enabled`,
    `suppression_severity_classes` and `suppression_confidence_classes`, and the strategies
    `intent`, `alternatives`, `discovery.per_stack`, `discovery.structural`,
    `suppression`, `merge`, `supervision` and `arbitration`. A profile that sets
    `strategies.arbitration` is refused until the key is dropped; steer the challenge
    with `strategies.challenge`. The packaged default no longer carries them
    and the digest no longer covers them, so every profile's digest changes, the
    default's included, against 0.34.0 and earlier unreleased builds alike.
    `review_profile.Arbitration`, `Suppression`, `Pipeline`'s
    `structural_enabled`, `arbitration` and `suppression` fields and the
    `INTENT_STRATEGY_JUDGMENT_MARKER`, `ALTERNATIVES_STRATEGY_JUDGMENT_MARKER` and
    `FOLDED_ALTERNATIVES_INSTRUCTION` constants are removed (no known caller).
  - Artifacts no run writes any more: `deep/intent.md`, `deep/alternatives.json`,
    `deep/stack-*-records.json`, `deep/stack-*-review.md`, per-scope report context
    files, the arbiter, suppression, dedup and adjudication files,
    `deep/latency-routing.json` and `.daydream/review-cache/`. Still written:
    `deep/merged-items.json`, `deep/review-coverage.json`, `deep/review-output.md`,
    `deep/diff-key`, the report context and `deep/committed-review.json`.
  - Records: dataset records keep `provenance.latency_profile`, `latency_route` and
    `latency_routing` with null values, and `findings.claims` and `derivation` are
    empty. `provenance.resolved_phases` lists the phases that run (`review`, `arbiter`,
    `verify`, `fix`, `test`); the rows for `intent`, `wonder`, `per_stack_review`, `parse`
    and `merge` are gone. The archive's `per_stack_review_backend` and
    `per_stack_review_model` columns keep their names and record the `review` phase.
    Archive rows carry no latency profile and empty per-lens and stack metrics.
    The recorded outcome follows the exit status. A provider failure after the reviewer
    accepted a submission now ends as an incomplete review that exits 0 and is recorded
    as `success` with incomplete coverage, where the staged reviewer raised and recorded
    `failed`; read the terminal coverage for the analysis state. A run that cannot
    publish because its source directory was lost or replaced exits 1 and is recorded as
    `failed`.
  - Tools: `python -m daydream.eval.latency_report` and the two staged-reviewer
    measurement scripts are deleted with their notes.
  - The staged pipeline's preflight notice (agent count and stages) and the
    `[stage 5/5]` banner are gone; a review prints one notice.
  - Python API with no known caller: `run_agent` no longer accepts
    `advisory_tool_call_target`, `review_evidence` or `schema_rejection_guard`;
    `phase_fix_parallel` and `phase_fix` no longer accept `intent_path`;
    `BudgetLedger.from_limits` is removed (construct `BudgetLedger` directly);
    `phase_verify_recommendations` no longer accepts `selection`;
    `FlowContext.backend_for_effort` is removed (use `backend_for`) and
    `review_limits_for_scope` no longer accepts `stages`;
    `daydream.phases.PER_STACK_RECORD_SCHEMA` and `review_budget.STAGED_REVIEW_GUIDANCE`
    are removed; and the modules of the staged phases are deleted.
    `daydream.deep.detection.detect_stacks` no longer returns the `structure` meta-stack,
    which repeated every changed file for the structural lens; take the union of the
    returned stacks' files instead.
  - Improve: the report no longer lists `structure` under `## Stacks`, and the closing
    "Improve audit complete" line counts one stack fewer. No step audited that stack; the
    files Improve partitions and audits are unchanged.

- **Breaking (0.y.z):** Turn limits: `max_turns` on `run_agent`, the backend protocol,
  `EffectiveRequestConfig` and every adapter, `MaxTurnsError` and its salvage path.
  `ReasonCode.MODEL_BUDGET_EXHAUSTION` is removed without a schema version bump because
  no current path emits it; regenerate any artifact that contains
  `model_budget_exhaustion` ([#1773](https://github.com/existential-birds/daydream/issues/1773), #1774).
- **Breaking (0.y.z):** The retry-recovery allowance: `RetryRecoveryBudget`,
  `DEFAULT_RETRY_RECOVERY_ALLOWANCE_S`, `RetryPolicy.retry_recovery_allowance_s`, the
  `retry_recovery_allowance_s` config-file key, the `retry_recovery_allowance_exhausted`
  stop and `retry_recovery_spent_s` in `agent_budget_stop` events and retry summaries.
  Retries stay bounded by the attempt count, the deadline and the outage circuit
  ([#1773](https://github.com/existential-birds/daydream/issues/1773), #1774).
- **Breaking (0.y.z):** Environment variables `DAYDREAM_PI_RETRY_BASE_DELAY_S`,
  `DAYDREAM_PI_RETRY_MAX_DELAY_S`, `DAYDREAM_PI_RETRY_RECOVERY_ALLOWANCE_S`,
  `DAYDREAM_PI_FANOUT_CONCURRENCY`, `DAYDREAM_OSPREY_FANOUT_CONCURRENCY`,
  `DAYDREAM_CODEX_TERMINAL_DRAIN_TIMEOUT_S`, `DAYDREAM_CODEX_PROCESS_REAP_TIMEOUT_S`,
  `DAYDREAM_CODEX_CLEANUP_TIMEOUT_S` and `DAYDREAM_REVIEW_PROFILE_CANDIDATE`; their
  defaults are now fixed ([#1773](https://github.com/existential-birds/daydream/issues/1773), #1774).
- **Breaking (0.y.z):** `SubmissionStatus` (`daydream.reviews.models` and its
  `daydream.pr_review` re-export) and the `ClassifiedReviewResult.status` and
  `final_review_posted` fields. They duplicated `review_url`, which is `None` whenever no
  successful response was confirmed; test `review_url is None` instead. No known caller
  used them ([#1679](https://github.com/existential-birds/daydream/issues/1679), #1802).
- **Breaking (0.y.z):** `approve_on_clean` in `[tool.daydream]` or `.daydream.toml`.
  Pass `--approve-on-clean` to `daydream --comment` or `daydream post-findings`.
  Repository content can no longer turn a posted review into an approval. A leftover
  key is ignored without a warning
  ([#1680](https://github.com/existential-birds/daydream/issues/1680), #1803).
- **Breaking (0.y.z):** Extension API 9, which API 10 above supersedes in this release.
  Removed, with no known caller:
  `Registry.insert_before`, `insert_after` and `remove` (edit the list
  `registry.flow(name)` returns and pass it to `set_flow`); fork stack rules
  (`StackRule`, `Registry.add_stack`, `Registry.stack_rules` and the `registry`
  parameter of `detect_stacks`) and `StackAssignment.has_explicit_rule`;
  `SummaryContext.agent_prompt`; `ExtensionVersionError` (version failures raise
  `ExtensionError`); and `MIN_SUPPORTED_EXTENSION_API_VERSION`
  ([#1680](https://github.com/existential-birds/daydream/issues/1680), #1805).
- **Breaking (0.y.z):** `RunConfig.verify_all` and `RunConfig.verify_extra_risk_categories`;
  the `extra_risk_categories` setting (`DaydreamFileConfig.extra_risk_categories`), which
  could only name categories that are always verified; `resolve_selection_config`,
  `UnknownRiskCategoryError` and `validate_extra_categories`;
  `SelectionConfig.extra_categories`; and `selection.extra_categories` in
  `recommendation-verdicts.json`. No known caller. A leftover `extra_risk_categories`
  key is ignored without a warning, so a misspelled category no longer stops a fix run
  ([#1631](https://github.com/existential-birds/daydream/issues/1631), #1808).
- **Breaking (0.y.z):** `RunConfig.test_required_suites`, which nothing set. No known
  caller. The setting still works: set `test_required_suites` in `[tool.daydream]` or
  `.daydream.toml`, or pass `file_config=DaydreamFileConfig(test_required_suites=[...])`
  ([#1681](https://github.com/existential-birds/daydream/issues/1681), #1809).
- Dead code no configuration path reached: `RepairJobPolicy.max_cost_usd`, the
  `setup_timeout_ms` Pi host packet field, `resolve_harbor_profile` and
  `config.DEFAULT_TOOL_CALL_BUDGET`, which was always `None`
  ([#1773](https://github.com/existential-birds/daydream/issues/1773), #1774).
- The `daydream benchmark` command, the `daydream.benchmark` package and the
  `benchmark` extra: both the public ReviewBench lane (`reviewbench harbor-export`
  and `harbor-run`, #1759) and the private Harbor benchmark workspace (`init`,
  `import-prs`, `curate`, `build-harbor`, `run`, `objective` and the rest).
  Benchmarks now run from
  [code-review-benchmarks](https://github.com/existential-birds/code-review-benchmarks),
  and `daydream benchmark` exits with a pointer there. Repair-job ownership keeps
  its cross-process lock on the same lock file (#1760).
- `scripts/redrive_post.py`, an untested manual re-post script
  ([#1679](https://github.com/existential-birds/daydream/issues/1679), #1802).
- `ReviewRenderers.fallback_finding` and `fallback_summary` (also via
  `daydream.pr_review`), which nothing set; a failed custom renderer always falls
  back to the built-in default. No known caller
  ([#1680](https://github.com/existential-birds/daydream/issues/1680), #1803).
- `RunContext.choice`'s undocumented `assume_yes` and `assume_no` keyword arguments,
  which only an unreachable menu path passed. No known caller
  ([#1633](https://github.com/existential-birds/daydream/issues/1633), #1806).
- `phase_fix_verify`'s unused `console_lock` keyword argument. No known caller
  ([#1631](https://github.com/existential-birds/daydream/issues/1631), #1808).
- Repair and test-evidence plumbing nothing set or read, with no known caller:
  `continue_repair_job(cost_usd=)`; `RepairJobRecord.cumulative_cost_usd` and
  `disproven_hypotheses`; `record_execution`'s `cost_usd`, `tool_calls` and
  `disproven_hypotheses` arguments; `RepairJobState.PAUSED`;
  `RepairOutcome.CANDIDATE_COMPLETE`; `RepairCheckpoint`'s `completed_experiments`,
  `disproven_hypotheses` and `test_cwd`; `RepairContinuationResult.passed`;
  `TestAttemptEvidence.abort_reason`; `canonical_test_command`. Their constant keys leave
  the repair and test-verdict artifacts, and a blocked repair job's reason no longer claims
  "0 tool call(s)" ([#1681](https://github.com/existential-birds/daydream/issues/1681), #1809).
- Improve internals nothing read: `AuditWorkspace.source`, `repo_git_common_dir` and
  `source_git_common_dir`; `PublishResult.package_id` and `plan_path`; and the
  `allow_standalone` and `allow_shell_composition` keyword arguments of `improve_dir` and
  `literal_command_error`. `improve_dir`, `filter_scope`, `enumerate_repository_commands`,
  `issue_body` and other Improve helpers now require the arguments every caller already
  passed. No known caller ([#1637](https://github.com/existential-birds/daydream/issues/1637), #1811).
- `diagram-complete.json` is no longer written. Diagram internals nothing read also go: the reason-code sets
  `REASON_CODES` and `OMIT_REASONS`, `DiagramInputs.settings`, and the
  `diagram_comment_kinds`, `render_diagram_comment_body` and `post_diagram_comment_to_pr`
  re-exports from `daydream.pr_review` (all three remain in `daydream.reviews.diagrams`).
  `post_diagram_artifact` now takes the diagram payload instead of the findings artifact.
  No known caller ([#1683](https://github.com/existential-birds/daydream/issues/1683), #1812).
- Corpus, dataset and harvest internals nothing set or read: `BuildFrozenCorpusConfig`'s
  `caps`, `emit_process_traces`, `labeler_policy_version`, `reply_classifier_version` and
  `rubric_schema_version`, so a projection's `lineage.json` no longer carries the
  always-empty `caps` entry; `classify_tier`'s `record_type`;
  `LocalRecordStore.select_snapshot`'s `run_ids` and `LocalRecordStore.download_source`;
  `make_harvest_services`'s `github_auth`; `daydream.dataset.run_record_schema`;
  `daydream.training.reply_classifier.is_qualifying_author`; and the `daydream.training`
  package re-exports of `PerFindingLabel`, `PerFindingResolution`,
  `derive_per_finding_labels` and `per_finding_resolution_signal`, which remain in their
  modules. `project_findings` also drops `return_adjudication` and always returns its
  adjudication entries, as every caller already asked. `build_frozen_corpus` returns only
  the `emitted` and `adjudication` counts `corpus build` prints; its other summary keys,
  which nothing read, can be derived from `lineage.json` and the output files.
  `LocalRecordStore.read_snapshot` takes only a snapshot id, not the mapping
  `select_snapshot` returns. No known caller
  ([#1684](https://github.com/existential-birds/daydream/issues/1684), #1813).
- **rl:** remove the unused RL review environment (#1776)
- **training:** delete the unused RFT replay and Stage-0 rubric scorer (#1781)
- **training:** remove the unused RFT stage and projection fixture copy (#1782)
- **training:** drop RL stack pins, unproduced task fields and a dead fixture (#1783)

### Fixed

- Committed review's challenge no longer receives the staged reviewer's arbiter prompt as its
  strategy. That text told every challenge that cheaper per-stack reviewers had flagged only
  high-severity or contested findings, named tools some backends lack, and forbade the new
  claims a challenge may submit. The default profile has a new `strategies.challenge`
  entry that describes the challenge as it runs on every backend, and committed review reads
  it. A profile that sets `strategies.arbitration` is now refused (see the removal of the
  staged reviewer above); override `strategies.challenge` instead. The default profile's
  digest changes
  ([#1845](https://github.com/existential-birds/daydream/issues/1845), #1846).
- Committed review now delivers the challenged findings of a large change. Before, challenge
  verdicts counted against the same fixed capacity of 128 claims in 128 KiB that discovery
  had filled, so on a change with a few dozen claims the challenge's verdicts were refused
  and the review sealed with no finding; discovery also refused valid claims past about 54
  of typical size, whatever the change's size. Verdicts no longer count against the
  retained claims' capacity, which is now what the review's findings export can hold: a
  batch is refused, correctably, when the 1 MiB export would overflow with every retained
  claim as a finding, so an admitted review's export always installs. No count applies
  beyond the per-batch 128. A review split across assignments challenges its claims in one
  conversation per four planned batches of the claims' files, split again at 64 KiB of
  claims so each fits Pi's capacity preflight, concurrently under the existing fan-out
  bound on equal shares of the challenge allowance; a review with one such group keeps a
  single challenge. The cross-assignment receives one bounded page instead of every pending
  claim in full: summaries (title, file, line) of the claims that fit 16 KiB and rows for up
  to 256 local assignments, with counts of the rest, which no tool returns.
  What users lose: large reviews run more challenge conversations and cost more (about 25
  on a change of 400 files); the cross-assignment no longer sees each claim's text and
  names only the claims that fit its page (about 60 of typical size) and at most 256
  assignments; a review retains at most what its findings
  export holds (about 470 claims of typical size, fewer with a long pull request
  description or on a very large change) and refuses the rest at discovery
  ([#1842](https://github.com/existential-birds/daydream/issues/1842), #1844).
- Committed review on Codex and Claude now starts the cross-assignment and every challenge
  of a large change. Before, each assignment travelled in the system instructions, which
  both pass as one command-line argument (131072 bytes on Linux): every pending claim, the
  work summaries, the catalog page and the author's description. On a change of about 400
  files they failed to start with "the review instructions exceed this platform's
  single-argument size", and the review delivered none of its admitted claims as findings.
  The system instructions now hold only committed review's policy text, the same for every
  dispatch of a kind, plus a per-dispatch token line, allowance snapshot and search guidance:
  under 10 KiB with the default profile. The assignment travels in the first message on a
  line that begins with that token, which only the instructions announce. Pi reads both from
  files; its capacity preflight counts about the same bytes as before (a few hundred more).
  What users lose: trajectories now record every dispatch's whole assignment, so they grow on
  large changes; native compaction can summarize the first message, including the author's
  description; and pending claims, unlike targets and catalog pages, cannot be requested
  again, so a compacted challenge can leave some claims unresolved, retained as unfinished
  work, and a compacted cross-assignment continues without its retained conclusions
  ([#1840](https://github.com/existential-birds/daydream/issues/1840), #1843).
- Committed review on Pi no longer aborts when one model generation issues more than
  three host-tool calls, or when a host callback outlasts the three-second transport
  allowance of a call waiting behind it. Before, the unanswered calls ended the review as
  `backend_failure` with "This operation was aborted". Pi now runs every tool call of a
  generation that calls `review_source` or `review_admit` in order, so each is answered;
  the stock reads in such a generation no longer run concurrently
  ([#1835](https://github.com/existential-birds/daydream/issues/1835), #1837).
- A final `structured_output` batch that committed review rejects on its reserved last
  tool start can now be corrected. Before, that rejection was fatal ("no calls remain
  for correction") and every decision in the batch was lost. The start is kept: its
  charge is refunded and the rejection stays correctable, up to the existing bound of 32
  denied starts, which these rejections now share, and the assignment deadline. A
  reviewer that keeps resubmitting a rejected batch is paid for until that bound, and an
  execution entry's `observed_starts` can exceed its `allocation` while `overshoot` stays
  0. Bindings without a reserved start keep the fatal outcome
  ([#1835](https://github.com/existential-birds/daydream/issues/1835), #1837).
- A committed-review assignment that ends on a rejected final batch no longer loses the
  whole batch. When its work closes without an accepted final submission and that batch
  was the last one it submitted, the target decisions, verdicts and claims in it that are
  valid on their own are retained as partial evidence. The review is then sealed
  `incomplete`, unless later work finishes the rest. Batches submitted while the
  assignment is live stay atomic. Nothing is kept that the batch as submitted would not
  have done:
  - no item whose target or claim another item of the batch was refused for;
  - no `reviewed` decision and no verdict when a claim or claim revision of the batch was
    refused. Those targets stay for later work, and such a challenge batch keeps nothing
    of its judgments: its claims are judged again or reported unresolved;
  - nothing when an item of the batch cannot be checked at all, or when the reviewer
    replaced the batch with any later submission.

  The sealed result does not mark such items; their work is recorded as not accepted. If
  the retained items together exceed retained capacity, nothing of the batch is kept
  ([#1835](https://github.com/existential-birds/daydream/issues/1835), #1837).
- One committed-review rejection now names every distinct violation in the batch instead
  of the first one only. Each states how many targets, verdicts or claims broke it and
  the first three of them: quoted ids cut to 160 characters, or the selector itself (a
  supporting path or a source id, with the allowed lines when a range was refused), so
  several unknown source ids or out-of-range selections are one violation. Ids are
  dropped before a violation when the 1,024-byte rejection bound is tight. A schema
  rejection still names its first fault. The rule that references need an assigned
  `source_id` no longer calls a claim or verdict "a reviewed target"
  ([#1835](https://github.com/existential-birds/daydream/issues/1835), #1837).
- A supporting `{path, side, source_range, basis}` selector is no longer refused because
  its whole file exceeds 65,536 bytes, a rule nothing stated to the reviewer. The existing
  8 MiB source retrieval limit still applies, and the retained reference is unchanged: the
  whole file's digest and the cited range
  ([#1835](https://github.com/existential-birds/daydream/issues/1835), #1837).
- The committed-review instructions now state the limits a reviewer is held to (batch and
  text sizes, part ids as target ids, the assigned and supporting selector rules, and what
  follows a rejected final submission) and ask it to admit decisions as it reaches them.
  Before, a reviewer learned several of them only from rejections, on Codex without a
  schema that shows them. Each assignment's instructions grow by about 1.6 KB. The Pi
  `review_source` description no longer tells the reviewer to omit arguments its schema
  requires ([#1835](https://github.com/existential-birds/daydream/issues/1835), #1837).
- When a committed review ends unfinished because current work ran out of tool calls or
  time, it now says so in one sentence and names the `[pipeline]` profile keys that raise
  the allowance: `reviewer_tool_call_budget`, or `reviewer_investigation_budget_s` with
  `review_wall_budget_s`, which caps the review window. The sentence appears once under
  "Unfinished work" in `run_committed_review`'s report, and once each in the console
  outcome line, the report's "Review outcome" and the pull request notice of every
  other review route ([#1835](https://github.com/existential-birds/daydream/issues/1835), #1837, #1834).
- Committed review no longer rejects a reviewed target submitted with empty
  `evidence_refs` when the target has more than four sources. The host expanded `[]` to
  every source of the target and then refused its own expansion ("supply at most four
  selectors"), which cost the whole batch and one tool start. `[]` now records the first
  four of the target's assigned sources; the complete inventory stays in
  `assignments[].source_refs`, and results for targets with at most four sources are
  unchanged. The reviewer instructions now state that every `evidence_refs` array holds
  at most four selectors, a bound Codex does not show in its tool schema
  ([#1829](https://github.com/existential-birds/daydream/issues/1829), #1833).
- A Codex MCP tool call whose server marked the result as an error is now recorded as a
  failed tool result. Codex reports such a result only through a `failed` status, which
  was recorded as a success. This applies to every Codex invocation, including
  `daydream --backend codex`, and changes the recorded tool-result evidence for such calls
  ([#1646](https://github.com/existential-birds/daydream/issues/1646), #1819).
- A retry after a retryable provider failure refunds the failed attempt's tool calls,
  so a stage whose stream drops late can still finish within its original allowance.
  Before, the retry restarted from scratch on the already spent budget and usually
  stopped with `tool_call_budget_exceeded`. Elapsed time is never refunded, and
  compaction never renews a budget
  ([#1767](https://github.com/existential-birds/daydream/issues/1767), #1774).
- When Daydream cannot run `pi --version` or `node --version` to check the hosted
  Pi baseline, the error now says the check timed out or failed instead of telling
  you to install Pi 1.4.0 and Node 24.18.1. A real version mismatch reports the
  version it found. `make check` and CI's test jobs no longer need Node.js or the Pi
  CLI: the tests that ran the installed Pi were removed
  ([#1772](https://github.com/existential-birds/daydream/pull/1772)).
- A complete review with no findings now posts a short COMMENT review saying so
  when the latest Daydream review on the same PR, for the same commit or one it
  supersedes, is an unfinished notice ("Review incomplete", "Review failed" or
  "Review completeness unavailable"). Before, the clean rerun posted nothing, so
  the unfinished notice stayed the newest Daydream review. The earlier notice is
  never edited, dismissed or minimized, and nothing is approved unless
  `--approve-on-clean` already allowed it. Without an earlier notice, a complete
  clean review posts nothing beyond that approval. Both `--comment` and
  `post-findings` follow this
  ([#1766](https://github.com/existential-birds/daydream/issues/1766), #1772).
- Claude trajectories, archives and embedded review usage no longer count a provider
  message's prompt and cache tokens once per content block, so recorded Claude prompt
  and cached totals now match the provider's figures. Claude records written before
  this change over-count them and are not rewritten. Trace attempt spans no longer let
  a lower invocation total replace observed turn usage
  ([#1718](https://github.com/existential-birds/daydream/issues/1718),
  [#1797](https://github.com/existential-birds/daydream/pull/1797)).
- When a review, diagram comment or file-level comment POST is not confirmed, `--comment`,
  `--diagram-only` and `post-findings` say it could not be confirmed instead of reporting
  a failure or "No comments were posted.", since the request may still have reached
  GitHub; they still report file-level comments already posted and the safe error
  ([#1679](https://github.com/existential-birds/daydream/issues/1679), #1802).
- `Registry.override_prompt` rejects a non-callable builder at registration with
  `ExtensionError`, as `override_renderer` already did, so the run stops before any
  work. Before, only `daydream ext validate` caught it, and a run failed when it first
  built that prompt ([#1680](https://github.com/existential-birds/daydream/issues/1680), #1803).
- Recommendation verification keeps only verdicts for the findings shown to the verifier.
  A verdict for an unknown finding number was saved to
  `recommendation-verdicts.json`, counted in the verification summary and scored in
  captured data, and the fixer saw it as evidence ([#1631](https://github.com/existential-birds/daydream/issues/1631), #1808).
- A replacement test command approved from the interactive retry menu no longer finalizes
  the tree for commit on its own result: Daydream now runs the configured test command on
  the final tree once, with the existing override prompt if that run is red
  ([#1681](https://github.com/existential-birds/daydream/issues/1681), #1809).
- Cancelling a run now stops a running test command, or a check a regression claim names,
  with its child processes; before, they kept running and could write to the checkout
  ([#1681](https://github.com/existential-birds/daydream/issues/1681), #1809).
- The fix loop's `git commit` and `git push`, and those of `daydream setup`, now run without
  a time limit, as they do when run by hand, so the repository's own hooks can finish.
  Interrupting the run still stops them. Before, Daydream stopped them after 30 and 60
  seconds and reported a failure while the hook kept running, so a pre-push hook that runs
  a full test suite could never let a push through
  ([#1682](https://github.com/existential-birds/daydream/issues/1682), #1810).
- Remote CI now uses the pull request's test merge commit results only when the pushed
  commit has none. Before, any result on the merge commit replaced the pushed commit's own,
  so a failed or pending required check on the pushed commit could be reported as passed
  ([#1682](https://github.com/existential-birds/daydream/issues/1682), #1810).
- Improve's report now counts findings that vetting dropped because a vet turn failed
  or returned no usable verdict, and a run in which no finding received a usable
  verdict stops with exit code 1 instead of printing
  "No vetted defect findings -- done." and exiting 0. The findings stay in
  `audit-findings.json` ([#1637](https://github.com/existential-birds/daydream/issues/1637), #1811).
- `post-findings` no longer rejects a valid sequence diagram whose calls were proven by
  the callee's name in files Daydream cannot parse (only `.go`, `.js`, `.jsx`, `.py`,
  `.rs`, `.ts` and `.tsx` files have a parser) as "not grounded in immutable head". Its
  check against the pull request head now finds those names in the cited files, as the
  run did. Before, such a diagram-only artifact failed to post, and a review artifact
  dropped its diagram ([#1683](https://github.com/existential-birds/daydream/issues/1683), #1812).
- `--diagram-only` without `--findings-out` now checks the diagram against the pull
  request's current head before posting it, as `post-findings` does, and exits 1 without
  posting when a cited line does not hold there. Before, a diagram drawn from unpushed
  commits or uncommitted edits was posted under that head's marker and the run exited 0
  ([#1683](https://github.com/existential-birds/daydream/issues/1683), #1812).
- `post-findings` and the live post no longer reject a valid flowchart whose file
  contains a form feed or another character Python treats as a line break before a
  cited line ([#1683](https://github.com/existential-birds/daydream/issues/1683), #1812).
- `daydream train` now refuses a projection whose files no longer match its `SHA256SUMS`,
  or that has none, as `corpus calibrate-reward` already did, and both commands now also
  refuse a `SHA256SUMS` that leaves out a `.jsonl` file or `lineage.json`. Before, a
  projection with an edited label or a dropped record, from a hand edit or an interrupted
  copy, was loaded and trained on, and the run reported "Training run complete"; an empty
  or partial `SHA256SUMS` also let `corpus calibrate-reward` read files it never checked
  ([#1684](https://github.com/existential-birds/daydream/issues/1684), #1813).
- `corpus build` now also refuses a captured run whose pull request belongs to a
  repository excluded as a benchmark holdout. Before, a run captured in a fork's clone was
  checked only under the fork's name, so the exclusion missed it and its findings could
  reach the corpus and training input
  ([#1684](https://github.com/existential-birds/daydream/issues/1684), #1813).
- Committed review on Pi and Codex no longer holds the host's event loop while it
  re-reads the captured source for each `review_admit` and final submission. That read
  grows with the repository (about 0.2 s for 700 files, 0.6 s for 5,000 and 2.7 s for
  20,000 on the measuring host), and with several Pi assignments running at once it made
  the others' three-second control requests time out, which aborted those assignments.
  The endpoint now performs the read on a worker thread when the request arrives, one
  such read at a time, and then runs the synchronous admission; a failed read is
  repeated and reported by the admission as before. What changes: the integrity check
  for an admission on Pi and Codex now runs just before the callback rather than inside
  it, so a change to the capture during that one callback's own resolution is not caught
  at that admission; per-reference blob checks and the seal-time whole-capture check
  still apply, and a persisting change still fails the review at sealing. A submission
  that is then rejected for its content has paid for one read, including a rejected
  final submission whose reserved start is refunded: up to 32 such reads per assignment
  beyond its charged starts. Claude's in-process admissions, and keeping a rejected final
  batch when its work closes, still read on the loop
  ([#1836](https://github.com/existential-birds/daydream/issues/1836), #1839).

## [0.34.0] - 2026-11-03

### Changed

- Per-stack review shares one validated copy of the patch and hunk index across
  every stack and shard scope. A queued scope no longer holds its own copy of the
  patch, block map and parsed index; it builds its inputs only once it gets a
  fan-out slot, and cache hits still validate without waiting for one. The private
  stage/cache contract moves to 17, so existing review-cache entries miss once
  ([#1711](https://github.com/existential-birds/daydream/issues/1711), #1755).
- Completed fork trajectories (reviewers, fixes, exploration, adjudication and
  similar child work) are no longer held in memory until the run ends. The run
  keeps a small reference to each written child file (path, size, SHA-256) and
  re-reads it with checks when needed. Retained memory no longer grows with
  finished child transcripts. A child file that goes missing or changes during
  the run is left out of that run's evidence and live run info with a warning,
  and review output is unaffected
  ([#1712](https://github.com/existential-birds/daydream/issues/1712), #1756).

### Fixed

- Reviews of a shallow clone work again. The captured source now keeps the clone's
  shallow history boundary, so Codex's read-only copy of it no longer fails with
  "failed to create disposable read-only checkout" ([#1757](https://github.com/existential-birds/daydream/issues/1757)).
- Review assignments for a file that changes type (a regular file becoming a
  symlink or the reverse) now carry old-side source refs for the removed lines,
  and oversized type changes split under each diff block's own header
  ([#1711](https://github.com/existential-birds/daydream/issues/1711)).

## [0.33.0] - 2026-11-03

### Changed

- Make the pre-push `make check` gate finish in under two minutes on a cold
  4-CPU Linux container. The suite keeps one proof per contract (5,886 to 1,384
  collected tests, every test in every run), static checks run in parallel as one
  `static` step, and JSON schemas compile once. Testing guidance now treats
  slowness and overlap as deletion reasons
  ([#1747](https://github.com/existential-birds/daydream/issues/1747), #1749).
- Move the `benchmark` extra's supported Harbor range to `[0.25, 0.26)`. Reinstall
  with `uv sync --all-extras`.
- Publish the simplification sweep skill for contributors. PR mode covers a PR's
  own files and is required only above 5 changed files or 500 added lines;
  full-repository sweeps run on request.
- Give large reviews 50% more time and tool calls at each diff-size tier (×3, ×6
  and ×9 above 1,000, 5,000 and 10,000 lines); automatic sharding thresholds are
  unchanged.
- Default the Claude backend to `claude-haiku-5-5`, `claude-sonnet-5-5` and
  `claude-opus-5-5` across the existing phase tiers. Claude effort stays ambient,
  and explicit model pins are unchanged
  ([#1734](https://github.com/existential-birds/daydream/issues/1734)).
- Committed review handles very large changes by navigating captured source with
  the charged read-only `review_source` lookup and admitting progressive
  `review_admit` batches, instead of refusing plans over 512 assignment parts or
  inlining the whole inventory ([#1677](https://github.com/existential-birds/daydream/issues/1677), #1738);
  see [the runtime contract](docs/runtime.md#committed-review-requestresult).
  **Breaking (0.y.z):** committed/immutable/local results move to schemas 4/5/6
  (earlier results must be restarted), the hosted grant becomes `pi-read-only-v2`,
  and native model registries must declare `contextWindow`/`maxTokens`. Extension
  API 8 is unchanged.
- Committed review accepts an optional `assignment_policy="adaptive"` that splits
  large changes into concurrent bounded assignments followed by a required
  cross-assignment investigation; the default broad review is unchanged. All work
  now shares one retry-recovery budget, and the final `structured_output` start is
  protected ([#1628](https://github.com/existential-birds/daydream/issues/1628));
  see [the runtime contract](docs/runtime.md#assignment-policy-and-work).
  **Breaking (0.y.z):** committed/immutable/local results move to schemas 7/8/9 with
  work records and per-execution capacity evidence. Restart reviews; results with
  versions 4/5/6 are rejected. Extension API 8 is unchanged.
- Stream captured review sources with bounded Python payload buffers and one raw
  Git reader per operation. Native submissions perform one complete integrity
  check before atomic admission, reducing capture memory and repeated validation
  work while retaining preparation and terminal checks
  ([#1710](https://github.com/existential-birds/daydream/issues/1710)).
- Review local changes as one captured net base-to-working comparison, including
  nonignored untracked files and dirty supporting context. Native browsing and
  canonical references share accepted source; unstable capture fails before model
  work. Comment and findings-export modes independently pin committed PR source
  and visibly exclude local edits ([#1676](https://github.com/existential-birds/daydream/issues/1676)).
  Local results use schema 3/terminal 2 with a separate source identity; committed
  results/exports remain distinct. Incompatible stage caches require a fresh review;
  extension API 8 remains supported. Stopped reviews restart.
- **deps:** bump minimatch (#1750)
- **deps:** roll up Dependabot updates and security fixes (#1743)
- **reviewbench:** condense credential concurrency note (#1730)

### Fixed

- Let `daydream --comment` and `daydream post-findings` post reviews where GitHub
  GraphQL is blocked, such as Claude Code cloud sessions. PR and repository lookups
  fall back to REST with the same repository selection. Prior findings are
  deduplicated from REST comments, with a warning that stale findings stay visible
  because only GraphQL can minimize them.
- Keep Codex, Claude and Osprey staged reviews from losing a scope when a model
  miscopies a host-supplied digest. Every backend now selects sources and the host
  builds canonical references; an invalid selection still rejects only that stage
  with truthful incomplete coverage. A reviewer check that writes into the captured
  checkout now fails the stage it was submitted in for every backend, as Pi already
  did. Cached staged results from earlier versions are not reused
  ([#1744](https://github.com/existential-birds/daydream/issues/1744), #1751).
- Keep Claude deep reviews from losing scopes to `evidence_incomplete`. Ignored
  output from reviewer checks no longer fails captured-source validation, integrity
  failures name the changed path
  ([#1735](https://github.com/existential-birds/daydream/issues/1735)).
- Allow Pi's captured-source validation to finish within the original review
  deadline without mistaking valid slow admission for a lost submission receipt.
- Align the packaged ReviewBench host and reviewer Claude Agent SDK dependencies
  so both runtimes install cleanly with the Daydream wheel ([#92](https://github.com/existential-birds/daydream/issues/92)).
- Allow concurrent ReviewBench Codex trials sharing credentials
  (existential-birds/code-review-benchmarks#9, #1727).
- Make the local gate pass in root-run containers with host-injected Git config,
  and remove a timing race in a Pi diagnostic test. The gate no longer pulls from
  Docker Hub: `make actionlint` runs actionlint 1.7.7 from the uv dev group, and
  the Docker-image tests and the root-incompatible native Claude finalization
  test are deleted.
- Size each staged reviewer's cumulative time and tool-call allowance to its
  first-pass batch count, so many-part scopes such as large lockfiles reach every
  assigned part instead of stopping with `tool_call_budget_exceeded`. The shared
  pipeline deadline still applies, and small scopes are unchanged
  ([#1746](https://github.com/existential-birds/daydream/issues/1746)).
- **review:** preserve admitted work across cancellation and retries (#1728)

### Security

- Require PyJWT 2.15.0 or later and ship patched LiteLLM, msgpack, mcp and undici
  in the locked runtimes, resolving the open Dependabot advisories.

## [0.32.0] - 2026-10-29

### Added

- **review:** allow review profiles to configure the cumulative staged-review
  tool-call budget while retaining host enforcement and diff-size scaling
  ([#1709](https://github.com/existential-birds/daydream/pull/1709)).
- **review:** consume versioned immutable PR inputs offline through the committed
  Pi API, with inert source materialization, distinct original/local identities,
  strict findings export and independent publisher target checks
  ([#1421](https://github.com/existential-birds/daydream/issues/1421)). The bounded
  Harbor consumer uses frozen two-commit bundles and installs candidates only from
  complete validated results; its packaged native baseline is Pi 1.4.0 / Node
  24.18.1. This compatible minor feature adds immutable request 1, committed result
  2 and findings 3 while preserving ordinary result 1/findings 2 and extension API 8.
  Source limits cover both comparison and head trees before diff expansion, and
  subprocess capture enforces the diff byte limit while reading.
  Saved benchmark source is identified by validated Git commits and trees; legacy
  rendered-diff checksums no longer gate reuse after upgrades. Execution patch,
  bundle and exported-artifact digests retain their independent checks.
- **review:** add an explicit hosted operator policy for committed Pi reviews,
  isolating configuration/resources, enforcing read/search and bounded submission
  grants, and delivering host-owned outputs without repository policy overrides
  ([#1420](https://github.com/existential-birds/daydream/issues/1420)). Requires
  official Pi 1.4.0 / Node 24.18.1 and trusted host-prepared source. Any exact
  operator-selected provider/model supported by isolated native configuration is
  accepted; hosted defaults are `nous` / `deepseek/deepseek-v4.1-flash-1017`, while
  ordinary Pi defaults are unchanged. This compatible minor feature retains
  committed result schema 1 and extension API 8.
- Add public ReviewBench reviewers through Harbor ([#1688](https://github.com/existential-birds/daydream/pull/1688), #92).
- **benchmark:** make Harbor own the ReviewBench workflow
- **benchmark:** run public Harbor reviews and judges with Codex subscriptions

### Changed

- Replace unreleased benchmark commands with `harbor-export`/`harbor-run` and
  wheel-based candidate identity. Fresh schema-4 exports/wheels are required; no version bump.
- Simplify ReviewBench source provenance and manifest loading; allow unrelated
  untracked files while rejecting source changes and extra scripts.
- **backends:** remove redundant transport and helper layers
- **trajectory:** clarify lifecycle field names
- **tests:** remove redundant guards and duplicated setup
- **reviewbench:** reuse shared reviewer dependency lock
- **redaction:** share structured scanner paths
- **reviewbench:** reuse Harbor task packager
- simplify shared helpers and require pre-PR sweeps
- **reviewbench:** replace custom process tracking and serialization
- **reviewbench:** retain raw checkpoints without readout machinery
- **reviewbench:** collapse runtime and contract test layers
- **reviewbench:** identify candidates by frozen wheels
- **reviewbench:** simplify native export and contract tests
- **reviewbench:** remove redundant agent documentation
- **reviewbench:** consolidate evidence and runtime ownership
- **benchmark:** use supplied test set for 1616 acceptance
- **benchmark:** condense agent runbook
- **benchmark:** separate reviewer and judge authentication
- **benchmark:** remove redundant ReviewBench machinery
- **benchmark:** generate pinned seccomp assets during export
- **benchmark:** remove standalone seccomp license asset
- **pi:** share native model resolution

### Fixed

- **review:** keep assignment authority and accepted findings across permitted
  live Pi retries, permanently reject revoked capabilities, and retain cumulative
  preparation, backoff and tool spending across conversations
  ([#1619](https://github.com/existential-birds/daydream/issues/1619)).
- **pi:** retain provider HTTP status and selected request/retry headers with
  generation correlation, plus bounded redacted diagnostic output and process
  cleanup evidence when native invocations fail.
- **artifacts:** diagnose unavailable source checkouts, retain validated frozen
  findings and evidence, and report capture, archive/evaluation and publication
  outcomes independently. Refuse restoration or publication into replacement
  checkouts while preserving recovery evidence. Keep source and Git ownership
  alive through worktree cleanup, with guarded operations shared by publication,
  recovery and live-code consumers
  ([#1700](https://github.com/existential-birds/daydream/issues/1700), #1716).
- **review:** bound compressed and reconstructed immutable object populations,
  Git allocations and captured output before validating supplied source
  ([#1709](https://github.com/existential-birds/daydream/pull/1709)).
- **benchmark:** reject missing or blank Harbor reviewer models before normal-run setup
  ([#1709](https://github.com/existential-birds/daydream/pull/1709)).
- **review:** offer compact, target-bound native source selectors while retaining
  canonical snapshot evidence and exact full-hash selector compatibility
  ([#1709](https://github.com/existential-birds/daydream/pull/1709)). Private
  stage/cache contract 14 invalidates prior stage caches; extension API 8 is unchanged.
- **review:** retain rejected submission details when the final native tool call
  exhausts its allowance, and report tool-budget exhaustion while preserving
  earlier admitted work ([#1709](https://github.com/existential-birds/daydream/pull/1709)).
- **review:** accept legal punctuation and Unicode in loose and packed symbolic
  HEAD refs during immutable source preparation while retaining path confinement
  ([#1709](https://github.com/existential-birds/daydream/pull/1709)).
- **review:** block approval for immutable findings with missing severity,
  including findings already posted on the PR, while preserving complete-empty
  approval and deduplication ([#1709](https://github.com/existential-birds/daydream/pull/1709)).
- Redact native API-key and OAuth credentials in quoted log prose with embedded payloads; preserve native
  budgets/scoring, cancellation, and final evidence export without separate session archives or readout machinery.
- Honor ReviewBench's declared Harbor timeout plus cleanup/output collection time, including budgets over one hour;
  leave the execution transport uncapped when the declared timeout is unavailable.
- Discover and reap late pipe-holding reviewer descendants during forced and fallback cleanup within the existing
  shutdown and reap allowances.
- Freeze reviewer retry, idle, and Codex terminal-drain, reap, and cleanup controls in exported profiles and restore
  them for native execution. Regenerate earlier schema-4 exports without these controls.
- Honor configured staged-review deadlines and retain bounded large-review source
  attribution through export and posting; pack original inline assignments into
  bounded dispatches without changing their frozen identities
  ([#1701](https://github.com/existential-birds/daydream/issues/1701)).
- **codex:** constrain staged native output to captured head and merge-base
  revisions, preventing abbreviated citations while preserving source admission.
- **reviewbench:** preserve finalization reads during shutdown
- **redaction:** preserve adjacent URL query parameters
- **reviewbench:** align native runtime with rebased review contracts
- **ci:** stabilize documentation and interruption checks
- **reviewbench:** retain execution policy and bound descendant cleanup
- **redaction:** protect native credentials in evidence and logs
- **reviewbench:** join writers and retain encodable diagnostics
- **reviewbench:** retain evidence after collector failures
- **redaction:** sanitize credentials in decoded JSON keys
- **redaction:** preserve diagnostic field boundaries across passes
- **redaction:** remove residual secrets beside retained markers
- **reviewbench:** preserve diagnostic privacy and native outcomes
- **reviewbench:** retain evidence when reviewers are interrupted
- **benchmark:** bind export publication and isolate Pi credentials
- **reviewbench:** bind reviewer export to captured wheel bytes
- **reviewbench:** retain interrupted evaluator evidence
- **benchmark:** average complete test-set rounds
- **benchmark:** revalidate candidate before publishing reviews
- **benchmark:** preserve native effort and sandbox bounds
- **benchmark:** preserve competing profile exports
- **benchmark:** isolate public adapter imports
- **benchmark:** freeze packaged executable extensions
- **benchmark:** retain joined review and judge evidence
- **benchmark:** exclude verifier sources from reviewer images
- **benchmark:** validate native sandbox and serialize subscription refresh
- **benchmark:** finalize native evidence before Harbor publication
- **benchmark:** require retained public job verification
- **benchmark:** reuse shared atomic writer for subscription auth
- **benchmark:** preserve host ownership across subscription handoff
- **benchmark:** bind local Harbor jobs to the supplied metric
- **benchmark:** keep admission callback compatible with dead-code gate
- **benchmark:** preserve refresh recovery and timed trial budgets
- **benchmark:** preserve Pi inputs and renamed source coordinates
- **backends:** preserve embedded execution input hashing
- **runtime:** align frozen Pi manifest identity
- **benchmark:** preserve frozen provider and source verification
- **benchmark:** preserve native review profile resolution
- **trajectory:** redact active request evidence
- **benchmark:** retain native configuration and usage evidence
- **benchmark:** publish evaluator evidence atomically

### Removed

- Remove public ReviewBench's periodic interruption checkpoints and `daydream/benchmark/reviewbench/diagnostics.py`.
  Ordinary timeout export remains; forced termination can leave detailed review evidence unavailable.
  Remove `RunnerExecutionInput.on_trajectory_snapshot`; embedded callers must stop passing this argument.

## [0.31.0] - 2026-10-26

### Added

- **review:** add a native-Pi committed-review API with fresh challenge of every
  finding and atomic, source-bound findings/coverage; CLI routing stays unchanged
  ([#1645](https://github.com/existential-birds/daydream/issues/1645), #1706).
- **pi:** admit review submissions inside the native terminal tool, with
  correctable source selectors and host-built canonical references while keeping
  stock reads, search and pagination
  ([#1620](https://github.com/existential-birds/daydream/issues/1620), #1694).
  Requires Pi 1.4.0; extension API 8 remains compatible. Private stage/cache contract 13
  invalidates prior stage caches.

### Changed

- **dependencies:** consolidate pending Dependabot updates for the root and RL
  projects, including Claude Agent SDK 0.2.172, aiohttp 3.14.4, Filelock 4.2.1,
  Pillow 13.0.0, certifi 2026.10.19, grpcio 1.84.1, and Ruff 0.17.2; refresh
  the benchmark runtime lock and pinned Python/uv setup actions (#1705).
- Reduce the README to agent setup, code review, and research entry points; remove
  historical documentation and retain concise agent contracts with source links
  (#1671, #1674, #1675).
- Default full GitHub CI to eight duration-weighted pytest jobs on free standard
  runners, retaining the required `check`, complete execution evidence and
  aggregate branch coverage
  ([#1644](https://github.com/existential-birds/daydream/issues/1644)).

### Fixed

- **pi:** explain rejected source selectors and review submissions with concrete
  corrections, and stop native continuation/retry when frozen inputs, host
  authority, cumulative capacity or valid closed-judgment contradictions make
  correction impossible. Preserve terminal
  host diagnostics, prior accepted work and incomplete coverage
  ([#1620](https://github.com/existential-birds/daydream/issues/1620)).
- **pi:** retain accepted findings across later native failures, reject mixed or
  incomplete terminal generations before admission, and preserve cumulative
  allowances during correction and safe preacceptance retry.
- Correlate benchmark dispatches with persisted UUIDs, preventing unrelated
  same-revision runs from being accepted.
- Isolate mutable test registries and consolidate equivalent cases; retain
  oversized-input regression coverage with a bounded case ID and unchanged
  payload and assertions.

## [0.30.0] - 2026-10-19

### Added

- Bind staged target decisions to bounded frozen-source references and retain their per-part attribution through
  folding, retry, reuse, resume and terminal coverage. Reference validation establishes correspondence, not semantic
  review quality or execution proof ([#1518](https://github.com/existential-birds/daydream/issues/1518)).
- **review:** record exact host-rendered user and persistent-system UTF-8 request sizes per backend attempt, with explicit system availability and invocation/stage identities ([#1509](https://github.com/existential-birds/daydream/issues/1509)).
- **agent skills:** add local Daydream trace analysis with bounded evidence retrieval, failure triage, and reviewer inefficiency mining helpers.
- **agent skills:** support reproducible trace cohorts, balanced analysis batches, evidence-validated synthesis, matched experiment proposals, and bounded decision windows in Daydream trace analysis.
- **review:** configure each staged reviewer's investigation time through `pipeline.reviewer_investigation_budget_s` in a review profile, retaining existing tool allowances and shared deadline limits; zero skips investigation with incomplete coverage ([#1535](https://github.com/existential-birds/daydream/issues/1535)).
- **review:** scope investigation stages and share cumulative budgets (#1503)
- **training:** retain source-bound harvested reply evidence (#1496)
- **dataset:** unify HF publication and record-based training (#1493)
- **dataset:** capture raw run evidence and scope archive scanning (#1485)
- **pi:** support finite reviews with tools disabled

### Changed

- **dependencies:** update Claude Agent SDK to 0.2.167, Pydantic to 2.14.1, the optional Hugging Face Hub extra to 2.2.0, Ruff to 0.17.1, typing stubs, and the GitHub App token action to 3.3.0; synchronize the RL and benchmark runtime locks. The Hub extra now uses the upstream 2.x HTTP transport.
- **review:** allow 15 minutes for model-driven pre-scan investigation and 75 minutes for the overall review pipeline, giving slow reasoning models more exploration time while preserving the staged reviewers' 40-minute allowance.
- **review:** raise the default staged reviewer investigation allowance from 480 to 2,400 seconds, subject to existing shared pipeline deadlines and tool-call limits.
- **pi:** replace recurring native budget messages with at most one final-submission system warning per attempt, and deliver bounded missing-submission recovery through system instructions. Existing extension API fields, allowances, cumulative host accounting and submission admission remain compatible; no migration is required ([#1595](https://github.com/existential-birds/daydream/issues/1595)).
- **workflows:** use standard GitHub-hosted Ubuntu 24.04 runners for repository CI and packaged review workflows, removing the third-party runner subscription requirement.
- **review:** simplify GitHub review comments with an actionable-comment total, prominent incomplete-review warnings, a linked reviewed commit, flatter additional findings and consolidated run details with a copyable run UUID; remove generic agent fix prompts and retain detailed analysis and evidence in local reports and artifacts.
- **improve:** assign disjoint primary files to mixed-stack audit specialists, keep cross-stack context available, and report owned counts, omitted files, and failed category coverage with readable snapshot manifests ([#1406](https://github.com/existential-birds/daydream/issues/1406)).
- **improve:** combine default survey and reconnaissance into one bounded discovery pass, reuse host inventory, and retain guidelines alongside admitted commands in audit/plan inputs; custom survey strategies keep the two-pass compatibility path ([#1405](https://github.com/existential-birds/daydream/issues/1405)).
- **eval:** prune excluded Python subtrees before traversal, share eligibility and parsing reads, and index function references once while preserving whole-workspace and candidate quality metrics; trace finalization, evaluation, and quality analysis separately ([#1402](https://github.com/existential-birds/daydream/issues/1402)).
- **review:** scope ordinary searches to relevant tracked and nonignored untracked files; preserve tracked hidden/ignored evidence, bound the new fixed-string `daydream search` helper, and require named, explained ignored-file expansion ([#1400](https://github.com/existential-birds/daydream/issues/1400)).
- **deep:** disable review diagrams by default; retain explicit CLI/repository opt-in and diagram-only mode, overlap enabled grounded generation with independent review when capacity permits, and attach diagrams after synthesis without starving primary reviewers ([#1401](https://github.com/existential-birds/daydream/issues/1401)).
- **deep:** overlap disjoint precision arbitration and suppression under the shared backend fan-out ceiling, preserving stable record identities, resumable arbiter groups and completed review reuse ([#1407](https://github.com/existential-birds/daydream/issues/1407)).
- **dependencies:** consolidate the pending runtime, development, RL, and GitHub Actions updates; validate Harbor 0.24 and OpenTelemetry 1.45.1 compatibility and refresh the hash-pinned benchmark runtime dependencies.
- **agent guidance:** condense AGENTS.md into core contribution, testing, and runtime rules with task-specific references; clarify arbiter sharding, backend guards, merge continuation, and exploration cache behavior against the implementation.
- **contributing:** make the contribution guide agent-facing, require the prepare-implement → goal prompt → execution workflow and complete PR template/checklist, document SemVer and Keep a Changelog requirements, and consolidate current repository guidance in AGENTS.md while retiring the outdated blanket testing policy.
- **codex:** use GPT-6.1 Sol for the former Sol and Terra default tiers, with `medium` review/wonder effort and `high` arbitration effort. Preserve explicit overrides, named latency profiles, and Improve effort defaults; add GPT-6.1 Sol cost synthesis including long-context rates.
- **review:** default Pi per-stack reasoning effort to `medium`, use neutral change-review framing, and remove instructions about assumed defects or hidden evaluation expectations. Carry reviewer-origin judgments with source-supported contradiction guidance; stage contract 10 invalidates prior cached reviews.
- **pi:** advertise each attempt's remaining enforced wall allowance, including preparation and retry time, and describe unbounded turns truthfully (#1521).
- **findings:** every `--findings-out` artifact, diagram included, now declares the commit its analysis read — the PR is captured and merge-base-rebound once at run start, a head that moved away ends the run non-zero before anything is written, and the shared artifact writer no longer falls back to resolving the target from live GitHub metadata at export (issue #1414).
- **retry:** honor a provider `Retry-After` hint from a status-prefixed JSON error (read through the existing `json_utils.extract_json` convention, case-insensitive header match, shared numeric decoder) and never shorten an admitted wait to the jitter cap — the hint is evaluated against the remaining recovery allowance and invocation deadline only, and a hint that exceeds either stops the retry ladder with the existing insufficient-budget reason (issue #1438).
- **cli:** `--log` was removed; use `--verbose` for the redacted plain agent-event stream on `stdout` plus redacted chained fatal diagnostics on `stderr` (issue #1236).
- **deps:** bump mcp from 1.28.1 to 1.30.0 (#1609)
- **deps:** roll up pending Dependabot updates (#1608)
- **review:** trim rendering and test scaffolding
- **improve:** consolidate repository discovery (#1578)
- **eval:** reduce repeated quality analysis work (#1576)
- **review:** bound relevant-root repository searches (#1575)
- **pi:** record successful-input convergence investigation (#1564)
- **skills:** track the shared test-audit workflow (#1555)
- **deps:** consolidate Dependabot updates and compatibility fixes (#1553)
- make AGENTS.md authoritative for contributions (#1552)
- **skills:** prepare fresh-session goals and track PR feedback workflow (#1548)
- **training:** remove built-in license enforcement (#1516)
- **cleanup:** delete orphaned readers/classifier and collapse duplicate parsers (#1505)
- **cleanup:** simplify code — remove 121 net lines (2026-10-07) (#1504)
- **cleanup:** simplify code — remove 69 net lines (2026-10-05) (#1489)
- **cleanup:** simplify code — remove 52 net lines (2026-10-05) (#1488)
- **cleanup:** simplify code — remove 23 net lines (2026-10-05) (#1487)
- **cleanup:** simplify code — remove 28 net lines (2026-10-05) (#1486)
- **deps:** bump ruff in /rl/daydream_review in the dependencies group (#1480)
- **cleanup:** simplify code — remove 9 net lines (2026-10-05) (#1484)
- collapse duplicated roster, charge-call, prompt and audit vocabularies (#1483)
- **cleanup:** simplify code — remove 130 net lines (2026-10-04) (#1482)
- **cleanup:** simplify code — remove 72 net lines (2026-10-04) (#1479)
- **tests,review-profile:** collapse duplicated test helpers and dead tables (-184 net) (#1478)
- Resolve #1210 (eb/daydream/issue-1210) (#1477)
- ignore local planning and scratch directories
- **backends,tests:** reuse shared env parse and collapse duplicate share-cap assertions (#1464)
- **cleanup:** simplify code — remove 100 net lines (2026-10-04) (#1461)
- **tests:** drop never-written files from projection-50 fixture (#1454)
- **tests:** extract verification/repair/diagram-map prompt helpers in deep prompt tests (#1453)
- **tests:** consolidate duplicated shims, matrices, and stamps (#1452)
- **cleanup:** simplify code — remove 72 net lines (2026-10-04) (#1450)
- **cleanup:** simplify code — remove 63 net lines (2026-10-03) (#1449)
- Resolve #1445 (eb/daydream/issue-1445) (#1448)
- **tests:** reuse shared fixtures, drop duplicate test coverage (#1447)
- **cleanup:** simplify code — remove 243 net lines (2026-10-03) (#1446)
- **cleanup:** simplify code — remove 46 net lines (2026-10-03) (#1442)
- **cleanup:** simplify code — remove 31 net lines (2026-10-02) (#1441)
- **deep:** synthesize eligible empty reviews without model calls (#1437)
- split core workflows and remove redundant scaffolding (#1436)
- **deps:** bump pyjwt from 2.15.0 to 2.15.1 in /rl/daydream_review (#1434)
- **deps:** roll up open Dependabot updates (#1433)
- refactor(review)!: remove read telemetry and harden fix validation (#1432)
- **cleanup:** simplify code — remove 180 net lines (2026-10-01) (#1429)
- **cleanup:** drop dead recipe identity and test-seed duplication (net -122) (#1428)
- **cleanup:** share diff parser and test fixtures (net -51) (#1427)
- Resolve #1397 (eb/daydream/issue-1397) (#1426)
- **training:** fold known_versions into labeler_versions, drop CI dry-run step (#1422)
- **cleanup:** sweep batch chunk-1 (net removed 70 lines) (#1419)
- **cleanup:** consolidate duplicated constants and dead params (net -7) (#1417)
- Resolve #1408 (eb/daydream/issue-1408) (#1416)
- **cleanup:** simplify code — remove 52 net lines (2026-09-30) (#1415)
- **cleanup:** simplify code — remove 70 net lines (2026-09-30) (#1413)
- **cleanup:** sweep batch chunk-1 (net removed 120 lines) (#1412)
- **cleanup:** simplify code — remove 102 net lines (2026-09-30) (#1411)
- **cleanup:** simplify code — remove 135 net lines (2026-09-30) (#1410)
- Resolve #735 (eb/daydream/issue-735) (#1409)
- **cleanup:** simplify code — remove 107 net lines (2026-09-30) (#1396)
- **cleanup:** collapse reuse restore, sidecar, and test setup duplication (net -77) (#1395)
- **cleanup:** simplify review-context and test setup (net -48) (#1394)
- **cleanup:** simplify code — remove 70 net lines (2026-09-29) (#1393)
- **cleanup:** simplify code — remove 58 net lines (2026-09-29) (#1392)
- **cleanup:** simplify code — remove 64 net lines (2026-09-29) (#1391)
- **cleanup:** simplify code — remove 131 net lines (2026-09-29) (#1390)
- **cleanup:** simplify code — remove 146 net lines (2026-09-29) (#1389)
- **cleanup:** simplify code — remove 110 net lines (2026-09-29) (#1388)
- **cleanup:** simplify code — remove 121 net lines (2026-09-29) (#1387)
- **cleanup:** simplify code — remove 46 net lines (2026-09-29) (#1386)
- **cleanup:** simplify code — remove 62 net lines (2026-09-29) (#1385)
- **cleanup:** simplify code — remove 115 net lines (2026-09-29) (#1384)
- Resolve #733 (eb/daydream/issue-733) (#1383)
- **cleanup:** simplify code — remove 49 net lines (2026-09-29) (#1382)
- **cleanup:** simplify code — remove 68 net lines (2026-09-29) (#1381)
- **cleanup:** dedupe benchmark/summarize/harvest tests (#1380)
- **cleanup:** simplify code — remove 91 net lines (2026-09-28) (#1379)
- **cleanup:** sweep batch chunk-1 (net removed 51 lines) (#1378)
- **cleanup:** simplify code — remove 56 net lines (2026-09-28) (#1377)
- **cleanup:** simplify code — remove 87 net lines (2026-09-28) (#1376)
- **cleanup:** simplify code — remove 54 net lines (2026-09-28) (#1375)
- **cleanup:** simplify code — remove 147 net lines (2026-09-28) (#1374)
- **cleanup:** simplify code — remove 47 net lines (2026-09-28) (#1373)
- **cleanup:** simplify code — remove 99 net lines (2026-09-28) (#1372)
- Resolve #732 (eb/daydream/issue-732) (#1371)
- **cleanup:** simplify code — remove 169 net lines (2026-09-28) (#1370)
- **cleanup:** simplify code — remove 121 net lines (2026-09-28) (#1369)
- **cleanup:** simplify code — remove 98 net lines (2026-09-28) (#1368)
- **cleanup:** simplify code — remove 130 net lines (2026-09-27) (#1367)
- **cleanup:** simplify code — remove 105 net lines (2026-09-27) (#1363)
- **training:** inline single-call readonly SQL wrappers (#1362)
- **cleanup:** simplify code — remove 110 net lines (2026-09-27) (#1361)
- Resolve #1228 (eb/daydream/issue-1228) (#1360)
- **cleanup:** simplify code — remove 99 net lines (2026-09-27) (#1359)
- **cleanup:** simplify code — remove 73 net lines (2026-09-27) (#1358)
- **cleanup:** simplify code — remove 79 net lines (2026-09-27) (#1357)
- **cleanup:** unify fanout terminals and trim dead plumbing (#1356)
- **cleanup:** simplify code — remove 98 net lines (2026-09-27) (#1355)
- **cleanup:** dedupe shard/flag/gate helpers and test fixtures (net -71) (#1354)
- **tests:** share dispatch-children assertions and corpus JSONL reader (#1352)
- **tests:** dedupe corpus reproducibility tests and improve-artifact JSON decodes (net -39) (#1351)
- **cleanup:** simplify code — remove 107 net lines (2026-09-26) (#1350)
- **cleanup:** share CLI failure helper, dry-run option, and test fixtures (net -57) (#1348)
- **cleanup:** dedupe scope overrides, merged resets, and test helpers (net -48) (#1347)
- Resolve #1227 (eb/daydream/issue-1227) (#1345)
- **cleanup:** dedupe validators, diagram failures, and test helpers (net -33) (#1346)
- **cleanup:** share pipeline fallback, fixtures, and editor tests (net -25) (#1344)
- **cleanup:** sweep batch chunk-1 dedupe test fixtures (net -124) (#1343)
- **cleanup:** sweep batch chunk-1 (net removed 111 lines) (#1342)
- **cleanup:** simplify code — remove 92 net lines (2026-09-26) (#1341)
- **cleanup:** simplify code — remove 58 net lines (2026-09-26) (#1340)
- **cleanup:** share test no-op doubles and adjudication filenames (#1339)
- **cleanup:** sweep batch chunk-1 (net removed 43 lines) (#1338)
- **cleanup:** drop dead fallbacks and duplicated helpers (net -35) (#1337)
- **cleanup:** simplify code — remove 28 net lines (2026-09-25) (#1336)
- **cleanup:** share UTC stamp helper and archive test fixture (net -67) (#1335)
- **cleanup:** reuse canonical JSON, dataclasses.replace, pytest chdir (net -29) (#1334)
- **cleanup:** simplify code — remove 239 net lines (2026-09-25) (#1333)
- **cleanup:** simplify code — remove 85 net lines (2026-09-25) (#1332)
- **cleanup:** dedupe suffix-glob matcher and UI render branches (#1331)
- **cleanup:** single-source label_observations columns (net -45) (#1330)
- **cleanup:** simplify code — remove 86 net lines (2026-09-25) (#1329)
- **cleanup:** simplify code — remove 64 net lines (2026-09-25) (#1328)
- **cleanup:** remove redundant guards and duplication (net -35) (#1327)
- **cleanup:** dedupe small helper paths across review/archive/training (#1326)
- **cleanup:** simplify code — remove 74 net lines (#1325)
- **cleanup:** simplify code — remove 51 net lines (2026-09-24) (#1324)
- **cleanup:** simplify code — remove 76 net lines (2026-09-24) (#1323)
- **cleanup:** simplify code — remove 77 net lines (2026-09-24) (#1322)
- **cleanup:** simplify code — remove 204 net lines (2026-09-24) (#1320)
- **cleanup:** simplify code — remove 181 net lines (2026-09-24) (#1319)
- **cleanup:** simplify Reward mapping and test doubles (#1318)
- **cleanup:** simplify code — remove 145 net lines (2026-09-24) (#1317)
- Resolve #1226 (eb/daydream/issue-1226) (#1316)
- **cleanup:** simplify code — remove 213 net lines (2026-09-24) (#1315)
- **cleanup:** simplify code — remove 51 net lines (2026-09-24) (#1314)
- **tests:** hoist function-local imports to module scope (#1313)
- Resolve #1225 (eb/daydream/issue-1225) (#1312)
- **cleanup:** simplify code — remove 96 net lines (2026-09-23) (#1311)
- **deps:** bump the dependencies group with 5 updates (#1272)
- **cleanup:** simplify code — remove 223 net lines (2026-09-23) (#1310)
- **cleanup:** simplify code — remove 129 net lines (2026-09-23) (#1308)
- **cleanup:** hoist test-local imports and share concurrency helper (#1307)
- **cleanup:** simplify code — remove 517 net lines (2026-09-23) (#1306)
- **cleanup:** simplify code — remove 146 net lines (2026-09-23) (#1305)
- **cleanup:** simplify code — remove 217 net lines (2026-09-23) (#1304)
- **cleanup:** simplify code — remove 319 net lines (2026-09-23) (#1303)
- **cleanup:** simplify code — remove 393 net lines (2026-09-23) (#1302)
- **cleanup:** simplify code — remove 350 net lines (2026-09-23) (#1301)
- **cleanup:** simplify code — remove 178 net lines (2026-09-22) (#1299)
- **cleanup:** sweep batch chunk-1 (net removed 76 lines) (#1298)
- **cleanup:** simplify code — remove 118 net lines (2026-09-22) (#1297)
- **git:** ignore local agents directory
- **cleanup:** simplify code — remove 214 net lines (2026-09-22) (#1296)
- **tests:** consolidate repeated backend and canonical-harvest fixtures (#1295)
- **cleanup:** sweep batch chunk-1 (net removed 104 lines) (#1294)
- **cleanup:** simplify code — remove 123 net lines (2026-09-22) (#1293)
- **cleanup:** simplify code — remove 301 net lines (2026-09-22) (#1292)
- **cleanup:** simplify code — remove 156 net lines (2026-09-22) (#1291)
- **cleanup:** simplify code — remove 262 net lines (2026-09-22) (#1290)
- **cleanup:** simplify code — remove 339 net lines (2026-09-21) (#1289)
- **cleanup:** finish chunk-1 test and review simplifications (#1288)
- **cleanup:** sweep batch chunk-1 (net removed 223 lines) (#1285)
- **cleanup:** simplify code — remove 185 net lines (2026-09-21) (#1283)
- **cleanup:** simplify processing and remove obsolete test machinery (#1281)
- **cleanup:** drop dead observability state, plan-task docs, and test noise (#1280)
- **cleanup:** hourly dead-code sweep — remove 300 lines (2026-09-21) (#1279)
- **cleanup:** hourly dead-code sweep — remove 216 lines (2026-09-21) (#1278)
- **cleanup:** hourly dead-code sweep — remove 317 lines (2026-09-21) (#1277)
- **cleanup:** hourly dead-code sweep — remove 660 lines (2026-09-21) (#1276)
- **cleanup:** hourly dead-code sweep — remove 493 lines (2026-09-21) (#1275)
- **cleanup:** hourly dead-code sweep — remove 133 lines (2026-09-20) (#1274)
- **cleanup:** hourly dead-code sweep — remove 331 lines (2026-09-20) (#1273)
- **deps:** bump ruff in /rl/daydream_review in the dependencies group (#1271)
- **cleanup:** hourly dead-code sweep — remove 543 lines (2026-09-20) (#1270)
- **cleanup:** hourly dead-code sweep — remove 1031 lines (2026-09-20) (#1269)
- **cleanup:** hourly dead-code sweep — remove 503 lines (2026-09-20) (#1268)
- **cleanup:** hourly dead-code sweep — remove 284 lines (2026-09-20) (#1267)
- **cleanup:** hourly dead-code sweep — remove 339 lines (2026-09-20) (#1266)
- **cleanup:** hourly dead-code sweep — remove 246 lines (2026-09-20) (#1265)
- **cleanup:** hourly dead-code sweep — remove 395 lines (2026-09-20) (#1264)
- Resolve #1224 (eb/daydream/issue-1224) (#1263)
- **cleanup:** hourly dead-code sweep — remove 395 lines (2026-09-20) (#1262)
- **cleanup:** hourly dead-code sweep — remove 423 lines (2026-09-20) (#1261)
- **cleanup:** hourly dead-code sweep — remove 344 lines (2026-09-20) (#1260)
- **cleanup:** hourly dead-code sweep — remove 425 lines (2026-09-19) (#1259)
- **cleanup:** hourly dead-code sweep — remove 385 lines (2026-09-19) (#1258)
- **tests:** replace the copied benchmark git-seed helper family with the shared git helpers (#1223) (#1257)
- **cleanup:** hourly dead-code sweep — remove 411 lines (2026-09-19) (#1256)
- **cleanup:** hourly dead-code sweep — remove 296 lines (2026-09-19) (#1255)
- **cleanup:** sweep batch chunk-2 (partial — continued by a later run) (#1254)
- **cleanup:** hourly dead-code sweep — remove 992 lines (2026-09-19) (#1253)
- **cleanup:** hourly dead-code sweep — remove 554 lines (2026-09-19) (#1252)
- **tests:** point test-local fake backends at the shared ScriptedBackend (#1222) (#1251)
- **cleanup:** hourly dead-code sweep — remove 428 lines (2026-09-19) (#1250)
- **cleanup:** hourly dead-code sweep — remove 537 lines (2026-09-19) (#1249)
- **cleanup:** hourly dead-code sweep — remove 930 lines (2026-09-19) (#1248)
- **cleanup:** hourly dead-code sweep — remove 350 lines (2026-09-19) (#1247)
- **backends:** unify the CLI subprocess reap, teardown and exit-diagnostic policy (#1221) (#1246)
- **cleanup:** hourly dead-code sweep — remove 1236 lines (2026-09-19) (#1245)
- **cleanup:** hourly dead-code sweep — remove 1112 lines (2026-09-18) (#1243)
- **trajectory:** give the per-run document layout one owner (#1220) (#1242)
- **archive:** declare the runs column set once instead of three times (closes #1219) (#1241)
- **severity:** derive model-facing severity enums from severity.CANONICAL_LEVELS (closes #1218) (#1240)
- **services:** give service-root containment one owner (closes #1216) (#1239)
- **training:** route every corpus and benchmark artifact writer through the shared crash-safe write primitive (#1215) (#1237)
- **agent:** retry-recovery allowance, failure classification, jitter/hints, and a run-scoped outage circuit (part of #734) (#1234)
- consolidate schemas and repetitive regression tests (#1233)
- consolidate event and archive processing (#1203)
- **core:** consolidate dispatch and test scaffolding (#1213)
- **tests:** split deep orchestrator suite (#1212)
- **agent:** one shared deadline + interruption contract per invocation and fix group (part of #734) (#1211)
- **deps:** sweep the six open dependabot updates into one change (#1208)
- simplify deep review orchestration (#1200)
- add contributor guide for development and PR workflow (#1202)
- Cover the Osprey subprocess spawn and cleanup lifecycle (#1201)
- simplify event handling and timing paths (#1199)
- remove unused loaders and versioned project names (Closes #1093) (#1197)
- **pr-review:** share classified submission workflow (#1196)
- **pr-review:** make payload assembly pure (#1195)
- **training:** separate harvest evidence from annotation reduction (#1194)
- **archive:** serialize captured run identity (#1193)
- **rl:** bake image ownership and reuse one mirror per repo per snapshot build (#1192)
- **deep:** make orchestrator a typed composition root (#1191)
- **artifacts:** require explicit session routing (#1190)
- **tests:** drop tree-sitter pin test and refresh stale dependency pins in docs (#1189)
- **deps:** bump the dependencies group across 1 directory with 6 updates (#1160)
- **harbor:** isolate reviewer execution environments (#1185)
- **deps:** bump actions/upload-artifact from 4.6.2 to 7.0.1 (#1169)
- **deps:** bump ruff (#1159)
- **github:** scope authentication to each run (#1184)
- **runner:** scope interaction and output per run (#1183)
- **exploration:** remove unsupported depth configuration (#1182)
- **benchmark:** publish candidate validation contract (#1181)
- **benchmark:** isolate transaction fault injection (#1180)
- **training:** use shared atomic writer for split sidecars (#1179)
- **daydream:** out-of-scope finding: daydream/benchmark/cli.py (#1178)

### Fixed

- **review:** retain bounded deferred-patch catalog navigation through native compaction and explain frozen before/after patch access without Git tools ([#1509](https://github.com/existential-birds/daydream/issues/1509)).
- **review:** render empty results with recorded completion, bounded source rationale and explicit check provenance; preserve missing evidence and existing publication authority ([#1519](https://github.com/existential-birds/daydream/issues/1519)).
- **capture:** retain the owned OTel root trace ID in new JSONL run records when available, including failed and cooperatively interrupted runs ([#1515](https://github.com/existential-birds/daydream/issues/1515)).
- **routing:** inspect JavaScript/TypeScript source and bounded local package/JSX metadata before selecting React review; preserve explicit stack rules and generic ownership through automatic tiny-diff routing ([#1287](https://github.com/existential-birds/daydream/issues/1287)).
- **review:** give a complete ignored-dependency search example with required positional roots and an explicit expansion reason ([#1584](https://github.com/existential-birds/daydream/issues/1584)).
- Supply retained structural findings to merge synthesis and publish its validated result without reintroducing absorbed or omitted findings; bind whole-file privileges to structural provenance and invalidate obsolete merge reuse ([#1582](https://github.com/existential-birds/daydream/issues/1582)).
- **eval/runner:** limit quality metrics and clone peers to Git's tracked plus nonignored untracked source, excluding ignored artifact trees, and show finalization stages and elapsed completion or failure in noninteractive runs. Git inventory failures no longer permit recursive fallback; standalone non-Git analysis retains its existing discovery behavior ([#1580](https://github.com/existential-birds/daydream/issues/1580)).
- **improve:** audit ordinary files alongside tracked submodule references, retain surviving branch type replacements, and explicitly report uncaptured submodule contents ([#1406](https://github.com/existential-birds/daydream/issues/1406)).
- **improve:** honor the selected effort and backend concurrency limits for branch audit and vet tasks while preserving branch scope and finding policies ([#1404](https://github.com/existential-birds/daydream/issues/1404)).
- **phases:** restore historical prompt-helper imports through `daydream.phases`, preserving the canonical prompt and schema objects for forks ([#1230](https://github.com/existential-birds/daydream/issues/1230)).
- Keep runner and Harbor tests out of operator JSONL datasets and live uploads by isolating the test store and HF boundary ([#1511](https://github.com/existential-birds/daydream/issues/1511)).
- **pi:** retain bounded, redacted native terminal error diagnostics in trajectories and frozen run records while preserving retry decisions and generic review summaries ([#1540](https://github.com/existential-birds/daydream/issues/1540)).
- **review:** preserve bounded, attributed supporting-dependency notes across staged assignments, and continue independent batches after isolated invocation failures without erasing failed coverage, later stopping diagnostics or shared budgets ([#1522](https://github.com/existential-birds/daydream/issues/1522), [#1530](https://github.com/existential-birds/daydream/issues/1530)).
- **codex:** classify recognized public capacity/overload failures through bounded retry recovery and stop on known login-required failures, while retaining public error metadata and non-retryable postcompletion failures ([#1530](https://github.com/existential-birds/daydream/issues/1530)).
- **codex:** honor bounded native shutdown after public completion, consume already-finished buffered output after slow consumers, and retain trusted lifecycle failure details in incomplete-review warnings ([#1556](https://github.com/existential-birds/daydream/issues/1556)).
- **pi:** recover from affirmative temporary at-capacity provider errors through the existing bounded retry policy, while preserving permanent and negated diagnostic handling ([#1506](https://github.com/existential-birds/daydream/issues/1506)).
- **review:** keep folded design-alternatives coverage aligned with structural failures, record validation, and successful per-stack reruns; preserve unfinished coverage on merge/fix-only resumes ([#1500](https://github.com/existential-birds/daydream/issues/1500)).
- **preflight:** label sharded work as review assignments, show the structural reviewer, and remove obsolete parse agents from the scoped review estimate, including only the applicable conditional arbiter allowance ([#1494](https://github.com/existential-birds/daydream/issues/1494)).
- **review:** preserve distinct diagnostics for shared names
- **review:** retain empty review conclusions and evidence (#1593)
- **routing:** inspect JS/TS framework evidence (#1590)
- **review:** make retained-record synthesis authoritative (#1588)
- **eval:** respect repository scope and report finalization progress (#1581)
- **phases:** preserve extracted prompt compatibility exports (#1567)
- **codex:** preserve completed-turn lifecycle and trusted failures (#1566)
- **review:** retain staged notes and isolate batch failures (#1565)
- **tests:** isolate datasets and uploader side effects (#1562)
- **ui:** clarify review assignments and agent estimates (#1554)
- **github:** resolve App repository identity before authentication (#1551)
- **codex:** bound stream and process lifecycle stalls (#1542)
- **deep:** automatically shard overloaded review stacks (#1539)
- **pi:** retain startup and progress evidence through timeout and cancellation (#1538)
- **review:** simplify native Pi budget feedback (#1537)
- **observability:** attribute detected reviewer stacks
- **observability:** omit None-valued inherited span attributes
- **testing:** stop missing canonical commands before fixes (#1531)
- **review:** align reviewer budgets, effort, and judgment policy (#1525)
- **deep:** compute review risk from the full captured change (#1520)
- **agent:** resolve staged review output in the host (#1514)
- **runner:** preserve review outputs when data collection fails (#1476)
- **review:** preserve terminal coverage in findings exports (#1440)
- **archive:** sanitize diagnostic dumps and preserve reviews on refusal (#1366)
- **pi:** use diff references and safe prompt transport (#1349)
- **training:** connect semantic preview and local adjudication history (#1309)
- **pi:** allow ten minutes of response silence by default
- **review:** scale large-PR budgets and shard discovery
- **artifacts:** accept legacy intents and Finder metadata
- **exploration:** allow slow Pi mapping to finish
- **codex:** omit resume tokens for disposable checkouts
- **review:** publish validated fixes after retry exhaustion
- **review:** preserve delegated structural provenance
- **review:** keep alternatives for custom structural prompts
- **review:** confine literal evidence to tracked files
- **review:** fall back from incomplete structural delegation
- **review:** preserve finite findings across final revisions
- **review:** preserve fallback for schema-incompatible assigned paths
- **eval:** account for completed source packet coverage
- **review:** keep finite judgments scoped and accept tracked route paths
- **review:** bound modest reviews with finite evidence packets
- **pi:** enforce bounded review guidance in the system prompt
- **review:** remove redundant discovery from modest changes
- **archive:** align live URL redaction with publication scanning
- **review:** isolate finalization and retain grounded runtime evidence (#1284)
- **review:** bound runtime and publish validated partial reviews (#1282)
- **diagrams:** budget advisory sanctioned inputs by actual transport for large PRs (#1214) (#1235)
- **observability:** LangSmith's empty 200 ack is graded OTLP_MALFORMED_ACK (false export failure) (#1209)

### Security

- Publish the supported-version, private vulnerability reporting, and coordinated disclosure policy ([#933](https://github.com/existential-birds/daydream/issues/933)).

## [0.29.0] - 2026-09-10

### Added

- **deep:** grounded mermaid diagrams in the review output — a new `diagram` phase (after merge and supervision) that decides deterministically which kinds a change deserves, authors them, verifies every element against the head tree, and renders the survivors folded into the PR summary comment, `review-output.md`, and `.daydream/deep/diagram.md`. **The model never writes mermaid.** It emits a strict JSON spec (`SEQUENCE_SPEC_SCHEMA` / `FLOWCHART_SPEC_SCHEMA`) in which every participant, message, block branch, node, and edge carries `file:line` evidence and, where one applies, a `symbol`; `deep/diagram_grounding.py` is the sole authority on what may be drawn, and it is pure — no LLM, no network. Each element is checked for path confinement, existence at head, line range, the cited symbol being on the cited line (a ±3-line snap is attempted and recorded, mirroring the location validator), the tree-sitter node kind actually being a branch/terminal statement in that file's language, definition lookup for callees and subroutines, and a completed read receipt for the evidence file in that kind's own fork trajectory — an unread file is never drawn, and a missing or unparseable fork file fails closed to zero receipts rather than open. The author then gets exactly one repair turn carrying the reason codes; ungrounded elements are pruned together with whatever depended on them (a block whose branch condition failed is flattened, an edge whose node went is dropped, an underspecified decision is demoted, nodes unreachable from `start` are removed); the render caps are applied *before* the omission floors, so a cap-induced drop can never leave a diagram rendered below the floor it was supposed to fail; and a kind left too thin is omitted with a stated reason instead of drawn. `spec_final` is rebuilt key-by-key rather than annotated, because the privileged post-findings phase re-validates it against an `additionalProperties: false` schema and re-renders the mermaid itself — model-authored markdown never reaches a comment. Eligibility is recorded on every enabled run, even when nothing qualifies and no agent is called, so `.daydream/deep/diagram.json` answers "why did this PR get no diagram?" rather than leaving silence indistinguishable from a broken run; it also re-runs `detect_stacks()` itself instead of reading `ctx.data["stacks"]`, which is published after the tiny-diff collapse and would read a two-file, two-language diff as containing no code at all. Sequence diagrams are eligible on a cross-service or cross-module change (`min_code_files` 3, `min_modules` 2, ≥1 cross-module import edge), flowcharts on a changed function with ≥3 changed branch points; a forced kind still goes through grounding, so forcing changes eligibility and never verification. Flowchart grounding deliberately does not claim the arrows: nodes are proven to be real statements of the stated kind inside the root function and subroutine calls are proven to exist and be defined, but edge order is checked only for structural validity and no control-flow graph is extracted, which is why the rendered caption says "each grounded to a statement inside that function". A per-kind failure is fail-open in every review mode (warn, record `status="failed"`, review continues) (#1113)
- **deep:** `daydream/deep/records.py` — the host-assigned per-record `uid` and its helpers (`mint_record_uid`, `stamp_record_uids`, `record_uid`, `stack_name_from_uid`, `stack_name_from_records_source`, `duplicate_record_uids`). It owns the *referential* question ("which record object is this?") and is deliberately separate from the content-derived matchers that answer "do these describe the same defect?" (#1111)
- **benchmark:** add `daydream benchmark run <workspace> [--oracle] [--yes]` command (supervised Harbor runs behind the Oracle self-match gate, private `runtime/harbor.json` cleanup ledger)
- **benchmark:** add `daydream benchmark calibrate-judge <workspace>` command (optional diagnostic of judge agreement against the unverified 24-pair fixture — it is not an authorization or correctness gate; writes an unverified `runtime/calibration-receipt.json`)
- **eval:** add two per-run metric axes that make mis-anchored and duplicated findings measurable (issue #1106). `location` scores every shipped `merged-items.json` item against the run's hunk index into four tiers (`in_hunk` / `within_tolerance` / `beyond_tolerance` / `file_absent`, tolerance shared with the pre-report validator via `pr_review.HUNK_TOLERANCE`), and reports `in_hunk_rate`, the count of items carrying `location_distrust`, and the count the validator relocated. Hunks resolve from the persisted `.daydream/hunk-index.json` when present and fall back to parsing `diff.patch` (archived runs keep only the patch), with the chosen `hunk_source` reported so "not measured" is distinguishable from "measured clean" — `in_hunk_rate` is `None` over zero scorable items, undefined rather than perfect. `findings.shipped_duplication` recomputes `deep/dedup.py` similarity over the shipped set and reports the whole distribution — `near_duplicate_pairs` (escapes at the 0.5 bar), `same_file_pairs`, `max_similarity` — because a threshold-only count would not fire on the reporting issue's own worked example (0.1538 similarity), so a mis-set threshold would stay invisible. Unlike the pre-merge candidate counter, this axis sees structural items, since the host appends them to `merged-items.json`
- **observability:** integrate OpenLLMetry with extensible OTLP exporters (#1141)
- trajectory phase attribution + push safety for issue #726 (#1137)
- **adjudication:** hydrated-stage materialization + preview/import pipeline (Closes #1095) (#1133)
- **backends:** snapshot source local branch refs into read-only clones (#1121) (#1131)
- **pr-review:** render linked reviewed-commit line in PR summary review-info block (#1115)
- **archive:** import observations from archive backups for adjudication (#1082) (#1086)
- **hydrate:** corpus hydrate-hub — pinned Hub hydration with dedupe, resumable download, and publication cycle (Closes #982) (#1003)
- **training:** four-stage training pipeline (reward gate → SFT → RFT → GRPO) (Closes #91) (#995)
- **benchmark:** score finding location and severity as reported axes alongside content F1 (#994)
- **harbor:** claude backend support for benchmark agent run gate (Closes #966) (#976)

### Changed

- **benchmark:** decouple the Oracle self-match/reward gate and the normal benchmark-after-Oracle gate from loaded calibration fixtures; `run.py` no longer treats a calibration receipt as a run prerequisite or tracks `calibration_receipt_sha256` in the shared Oracle-state mapping (old receipts with the legacy field stay usable)
- **benchmark:** re-scope the calibration fixture and receipts as explicit unverified, diagnostic-only artifacts; `pairs.json` carries machine-readable provenance and receipts validate it; the `0.90` judge-agreement diagnostic metric is distinct from the `0.70` retained-edge threshold
- **benchmark:** compile the workspace's persisted network policy from `benchmark.yaml` privacy allowlists into Harbor task TOML (`render_task_toml` now requires explicit reviewer/judge host lists and fails closed); an allowlist change invalidates existing Oracle receipts via the compiled lock digest
- **benchmark:** regression coverage for Oracle decoupling, fixture provenance, fail-closed host policies, and agent/verifier host separation; docs distinguish diagnostics, the Oracle gate, and the OpenRouter data-handling requirement
- **benchmark:** require `requested_base_sha` on ready/imported snapshot records; `migrate.migrate_workspace` backfills the field from `original_base_sha` on both v1 upgrade and v2 repair passes so pre-provenance-split workspaces stay loadable.
- **benchmark:** report location and severity agreement as reported-only axes over matched `tp` pairs (location tiers `exact/near/file/miss` via point-in-inclusive-range distance with `LOCATION_TOLERANCE = 3`; severity high=3/medium=2/low=1 with exact/within-1 counts, mean distance, and credit {0→1.0, 1→0.5, 2→0.0}); headline reward stays content-F1, tp/fp/fn/tiebreak numerically unchanged; axis-absent pairs contribute nothing (presence flags, never imputed 0.0); `TEMPLATE_VERSION` bumped 2→4 with regenerated `runtime-requirements.lock`; verifier twin byte-identity SHA-gated
- **benchmark:** digest re-approval sweep for the corrected Task.md prose: every `ready` curation's `task_spec_sha256` was recomputed under the new `render_task_spec` and re-approved via `mark_ready` before the compile gate saw the new prose (zero ready cases existed on the curation host; re-approval mechanism verified end-to-end against a real ready workspace, including the `CompileError` stale-digest rejection path)
- **tests:** enforce the branch-coverage floor (`fail_under`) on full-suite runs only — coverage flags moved out of global pytest `addopts` into `make test` and the CI check job so targeted `pytest tests/foo.py` runs stay plain, and `coverage.xml` is retained on failed runs for the CI artifact upload (#932)
- **review:** unify finding-severity policy under a single canonical `low|medium|high` vocabulary (`daydream/severity.py`) with a host-owned severity rubric appended to every severity-assigning prompt; missing or off-vocabulary severities no longer render with a fabricated `medium` default (issue #972)
- **review:** expose `Arbitration.min_severity` and `Suppression.severity_classes` review-profile knobs for the arbiter and suppression passes; arbitration defaults to high-severity (plus contested) findings and suppression defaults to low-severity findings only
- **eval:** tighten `analyze_grounding` from the file to the line. The predicate was `file_was_read and no unread rationale refs`, so a finding anchored outside every diff hunk still scored `grounded: true` and a run that double-posted one defect with one bad anchor was indistinguishable from a precise one at corpus-selection time. It now also requires the cited line to resolve in or within tolerance of a hunk. Every exemption is counted and surfaced rather than silently swallowed: a structural whole-file `line: 0` anchor (matching the validator's carve-out, detected via `lens` or the `structure` stack tag since structural records carry no `lens` key pre-merge), a finding with no usable integer line, and — critically — the case where no hunk data is readable at all, which falls back to the file-only predicate so a run is never penalized for an artifact the analyzer could not read. `file_grounding_rate` and `line_grounding_rate` are reported separately so the composite change is observable; `grounding_rate is None` over an empty finding set is unchanged (issue #1106)
- **eval:** three follow-up fixes to the `location`/`shipped_duplication` axes (issue #1106 R2). `analyze_location`'s `relocated_items` no longer double-counts a demoted citation as also relocated — `location_cited_line` is stamped on both the snap and the demote branch of the validator, so counting it unconditionally inflated `relocated_items` by the already-reported `distrusted_items`; each item now lands in exactly one bucket. `analyze_shipped_duplication`'s pairwise similarity scan — O(n^2) over the shipped set — is capped at `_DUPLICATION_INPUT_CAP` (200) items so a pathological review cannot turn one eval pass into an unbounded scan; `shipped_items` still reports the true, uncapped total, and a new `input_truncated` flag on the payload makes a capped (and therefore possibly incomplete) scan observable instead of silent. `near_duplicate_pairs` — the value archived as `manifest.shipped_duplicate_pairs` — is now `None`, not an imputed `0`, when `deep/merged-items.json` itself was never written (merge never ran); `deep/`'s mere existence (created earlier, in the coverage phase) is no longer treated as evidence merge produced a shipped set, closing the same "undefined, never 0.0" gap `location_in_hunk_rate` already covers
- **build:** `rl-check` is no longer a dependency of `make check`, mirroring `ci.yml`, whose `check` job carries no RL gate either — the standalone RL project has its own job (own runner, own `uv sync`, Python 3.12). One of its e2e tests drives the real `claude` CLI, which that runner never installs and the test skips there, so as a `check` dependency it failed the pre-push gate on every change that never touched `rl/`. Run `make rl-check` when you change `rl/daydream_review_v1`; its vulture scan still runs via `deadcode`
- **tests:** delete 119 build/CI/doc-shape tests (145 collected cases, 7782 → 7637) that restated repository configuration back to itself instead of exercising product behavior — Makefile target composition and recipe argv, hook→`make <target>` delegation, live-vs-template workflow byte-identity, action/image/install pin digests, a release-commit map validating its own shape (plus a tag-peel check that *skipped* in CI's shallow clone, so it guarded nothing where it mattered), actionlint selector parity across three files, `[tool.mypy] strict is True`, coverage/vulture/dependabot config values, `.editorconfig` key declarations, GitHub issue-template fields, training `.toml` constants, and ~60 doc-prose contains/omits assertions. Whole files removed: the six `test_deadcode_*`, `test_coverage_config`, `test_mypy_strict_config`, `test_dependabot_config`, `test_extension_contract_doc`, `test_calibration_docs`, `test_training_docs_v2`, `test_git_skill_isolation`, `test_runtime_no_skill_tokens`, `test_issue_templates`, `contract/test_editorconfig_contract`, `training/test_launch_docs`, `training/test_stage1_no_teacher`. Every real invariant was kept and re-verified: the self-hosted bot's head-bound anti-TOCTOU gate on all three shipped copies, no `${{ github.event.* }}` in any `run:` body, the privilege split (no job holds both PR code and the App key), the bounded `type: choice` command input, fail-closed dispatch, the 27-case match-step test that executes the real bash, the failure comment never sourced from the untrusted findings artifact, `uses:` refs pinned to full 40-hex SHAs, secret/PII scans over tracked docs, and the doc→code drift checks that name real symbols (README examples parsed by the production parser, `docs/extensions.md` symbols resolved against the registry). Also removed the pre-commit/pre-push guarantee that was only ever asserted as plumbing, keeping the one that is not: the hook's `git rev-parse --local-env-vars` scrub, without which a gate subprocess writes into the index of the worktree being pushed
- **ci:** re-enable Dependabot's `github-actions` ecosystem (weekly, grouped minor+patch, limit 5). It had been switched off because bump PRs were "structurally unmergeable" — but the blocker was a hand-maintained SHA→version map in `tests/test_workflow_templates.py`, not the SHA pinning: Dependabot rewrote the pin and its `# vX.Y.Z` comment fine and simply could not edit a dict in a test file. That map could not verify a SHA→release mapping against upstream (its own comment said so) and only cross-checked two hand-written copies of the same unverifiable claim, so a consistent typo passed. It is deleted; the actual supply-chain invariant — every non-local `uses:` is a full 40-hex commit SHA, never a mutable tag — is unchanged and still enforced
- cut ~3.7k lines from the artifact-visibility surface (#1163)
- **artifacts:** consolidate crash-safe primitives, unify session routing (#1164)
- preserve replayable shell commands in trajectories (#1146)
- **deps:** bump astral-sh/setup-uv from 4.2.0 to 10.0.1 (#1068)
- **deps:** bump actions/checkout from 4.3.1 to 7.0.1 (#1067)
- **deps:** bump actions/download-artifact from 4.3.0 to 8.0.1 (#1066)
- **mypy_stubs:** drop stale byte-parity twin wording from verifier_core shim (#1130)
- make production hydration license-gated and policy-addressed (#1118)
- render Bash command in quiet-mode tool panels (Closes #1108) (#1114)
- **daydream:** Consolidated: add delete_runs to archive index for hydration rerun pruning (#1101)
- Pin Daydream workflow installs to immutable release commits (#713) (#1100)
- make frozen corpus v2 directly consumable by Stage 0, SFT, and RFT (Closes #1081) (#1092)
- enforce corpus-v2 stack, repository, and profile output-share caps (#1090)
- degrade quality analysis on known-bad tree-sitter 0.26.0 install (fixes #1087) (#1089)
- carry repository and license identity and enforce C5/C8 in corpus v2 (Closes #1080) (#1088)
- **deps:** bump the dependencies group across 1 directory with 8 updates (#1070)
- **deps:** bump the dependencies group across 1 directory with 3 updates (#1069)
- **dev:** add repository-wide EditorConfig defaults (#1077)
- **deps:** bump mypy from 1.19.1 to 2.3.1 (#1073)
- **deps:** bump types-pyyaml from 6.0.12.20260518 to 6.0.12.20260815 (#1072)
- **deps:** bump rich from 14.3.1 to 15.0.0 (#1071)
- **deps:** drop github-actions Dependabot ecosystem; bump create-github-app-token to v3.2.0 manually (#1075)
- **deps:** bump actions/setup-python from 6.2.0 to 7.0.0 (#1064)
- **bug:** Make out-of-scope issue filing opt-in and prevent stale reverted-edit issues (#1062)
- **deps:** add dependabot config for four bounded weekly update ecosystems (#1060)
- Unify CLI backends behind an injectable subprocess and JSONL transport (#1053)
- add a deterministic per-finding adjudication queue and human-label workflow (#1054)
- deterministic reward-calibration tooling and artifact schema (#999) (#1036)
- project per-finding semantic labels and native-profile traces into corpus v2 (#1035)
- document DAYDREAM_GIT_TOKEN harvest clone auth (README + CLAUDE.md) (#1031)
- **benchmark:** remove obsolete implementation plan (#1026)
- remove generated audit artifact
- scrub credential-bearing Git remotes from archive manifests and Hub uploads (#988)
- bump version strings to 0.28.0 to match release v0.28.0
- **dev:** add fast pre-commit quality gate without weakening pre-push (#962)
- **scripts:** remove unused demo scripts and their regression test (issue #956) (#961)
- Route plan-anchor Git checks through the bounded Git operations seam (#955)

### Fixed

- **post-findings:** a diagram problem now costs only the diagram, not the whole findings comment (#1176) — the second half of #1167's story. That fix made diagram evidence readable without a checkout; this one removes the blast radius it left alone. `validate_diagram_payload` gated all posting: on *any* problem the poster printed an error and returned 1, before `fetch_prior_findings` was ever reached, so no path posted the findings and dropped the diagram. Everything landed in that one rejection — a forged attestation, an absent citation, a schema or cap violation, and equally a citation that merely could not be *read*, since the head-evidence check caught bare `GitError` and a throttled read, a timeout or an expired deadline are all bare `GitError`. Because the shipped post job holds the App key it has no checkout by design, so head evidence takes its contents-API branch on essentially every posted review, and `--diagram` resolves to `auto` when unset — this was the shipped default, and a finding that had passed its own schema, fingerprint and event-fact validation was discarded by a diagram it had nothing to do with. Phase A already failed open in every review mode (one kind's failure warns and the review continues, except under `--diagram-only`), so a diagram that could not be *produced* cost nothing while one that could not be *re-verified* at post time cost the entire comment; the asymmetry was backwards. A `kind == "review"` artifact now drops the diagram with a warning naming the kind and the cause, posts the findings, and exits 0. No-diagram was already a supported render state — one `if ctx.diagrams:` guard, and `build_payload` documents `diagram_blocks=None` as rendering a byte-identical no-diagram body — so nothing downstream changed. `kind == "diagram"` (`--diagram-only`) still exits 1: it carries an empty `findings` list and branches before the gate, so there is nothing to degrade to, the same exception Phase A makes. Dropping the diagram already satisfies the confused-deputy gate — the rejected diagram never reaches GitHub either way — and exit 1 added nothing to that property beyond a tripwire on artifact tampering that an adversary defeats by simply omitting the diagram, since findings pass the same gate and are exactly as forgeable. Two consequences follow from the poster no longer stopping at the gate, both deliberate and tested: a degraded artifact reaches the reconcile path, so an artifact with no new findings minimizes prior ones exactly as any other clean review does, and with `--approve-on-clean` it can emit an `APPROVE` review, since the approval decision reads only findings and never diagrams. Because the exit is now 0, the shipped workflow's `failure()`-gated *Surface failure on the PR* step no longer fires, which makes the console warning the operator's only signal — hence the classification fix below
- **post-findings:** stop reporting an unreadable diagram citation as a fabricated one (#1176). The head-evidence check claimed `<kind> diagram evidence is missing from immutable head` for every failure that was not a `RateLimitError`, so an HTTP 401, a plain 403 (`Resource not accessible by integration`, SSO enforcement, an IP allowlist), a timeout, an unauthenticated `gh`, a DNS failure, a missing `gh` binary and malformed API output all described a read that never happened as a citation the artifact had invented — sending an operator hunting a forged artifact that does not exist. Enumerating those failure classes could not fix it: several never pass through `_gh_error_for` at all, arriving as a bare `GitError` from the subprocess wrapper or the JSON parser. The default is inverted instead, keyed on whether the read itself proved the absence — the only fact that makes absence knowable. Neither source can tell the two apart after the fact, the local one included: `git show` runs once the head commit is proven present, but it can still fail on a timeout or a damaged object store, and reading "the commit is here" as "so the path is not" blames the artifact for the poster's failure just as the old default did. A new `git_ops.PathAbsentError` carries the positive claim and is raised by exactly the two reads that fetch a path at a ref — `show`, on git's own `does not exist in` / `exists on disk, but not in` diagnostic, and `gh_file_at_ref`, on gh's established 404 diagnostic or a response that does not name a file. Recognition is positive-only, like `_pr_view_is_absent`, so an unrecognized failure degrades to "could not be read" rather than to an accusation, and the classifier reads the exception type alone rather than guessing from the branch. A third verdict covers the citation no read was ever attempted for: the untrusted path is held to the repository-path grammar as a fullmatch, which the spec schema's `re.search` `pattern` does not enforce, so a path like `a.py\n` is neither absent nor unreadable and is named as the artifact defect it is. `_gh_error_for` is deliberately untouched, so its eleven call sites and the two places that assert a 404 stays exactly a `GitError` are unaffected. Retrying a throttled read remains out of scope: `retry_after` stays parsed and unused on this path
- **post-findings:** read a rendered diagram's head evidence without a checkout, so an artifact carrying a diagram no longer costs the whole post (#1167). `post_findings_from_artifact` validated every citation with `git_ops.show(target_dir, head_sha, path)`, and the shipped post workflow runs from the runner workspace with no `actions/checkout` at all — by design, since that job holds the App key and must never hold PR code. Outside a repository the `git show` raised, the poster reported `<kind> diagram evidence is missing from immutable head`, and exited 1 without posting anything, **findings included**; with `--diagram` defaulting to `auto`, that hit every PR complex enough to render one. A new `_HeadEvidence` reader keeps `git show` when `target_dir` already contains `head_sha` (unchanged for local and `--target` callers) and otherwise reads the same immutable bytes from GitHub's contents API at that exact SHA via `git_ops.gh_file_at_ref`, falling through to the blob endpoint past the contents endpoint's 1 MiB inline ceiling. The evidence is no weaker: it is the same commit, adjudicated by the same grounding checks, and a genuinely absent path still rejects the payload — the fallback is chosen once per run from whether the checkout holds the commit, never per path, so a missing file cannot be laundered into a hit. The untrusted, model-derived citation path is held to the repository-path grammar (`valid_repository_file_path`, a fullmatch — the spec schema's `pattern` is applied with `re.search`, whose `$` matches before a trailing newline) and percent-encoded before it becomes endpoint text, and the slug and SHA are likewise validated, since `git show` used to be the thing rejecting a traversal spelling. The posting job's minted token already carries `contents: read`, so no workflow permission changes; a contract test now pins that permission in all three shipped post jobs
- **backends/codex:** on macOS, the isolated read-only child environment used on the disposable-clone execution path — the clone that `--sandbox read-only` runs at a Git worktree root — now resolves the real Git binary via `xcrun --find git` in the parent process and prepends its directory to the child's PATH (validated, cached once per process, fail-open to the unchanged PATH with a warning on any resolution failure), so `git` inside the clone no longer selects the `/usr/bin/git` xcrun shim and Seatbelt no longer sprays xcrun diagnostic noise into shell output. A read-only run at a non-Git cwd (sandbox without clone) and non-Darwin platforms are, as before, behaviorally unchanged (#1122)
- **backends:** stop the Claude test-phase agent from backgrounding the test suite and handing the host its own narration as the verdict. `phase_test_and_heal` reads the turn's final text as the result, and the SDK session is torn down when the turn ends, at which point the CLI kills its background tasks -- so a `Bash(run_in_background=True)` `make test` could never report. In a real run the agent did exactly that twice: the turn ended with "I'll wait for the background task notification", `detect_test_success` read that as a failure, the `--yes` heal loop fed the narration to the fix agent as "the test output", and the run aborted with a handoff and no genuine verdict for the diff. The agent's incentive was real: the CLI clamps a foreground Bash call to 600s, shorter than this repo's own suite under coverage. Three changes, all in the Claude backend and the test prompt: the CLI subprocess env sets `CLAUDE_CODE_DISABLE_BACKGROUND_TASKS=1` and lifts `BASH_DEFAULT_TIMEOUT_MS`/`BASH_MAX_TIMEOUT_MS` to `TEST_WALL_BUDGET_S` (the host's largest per-turn wall budget, so no host-side bound is loosened); an always-on `PreToolUse` guard (`_background_bash_guard`, beside the dangerous-command guard, active in every phase and profile) denies a backgrounded Bash call with a reason that tells the agent to rerun in the foreground; and both test-phase prompts now say to run in the foreground to completion and quote the runner's summary line. Codex and Pi have no background-execution affordance, so nothing changes there
- **deep:** give per-stack records a referential identity, and fix the two record-loss bugs that its absence caused (#1111). Records carried no field saying *which record* they are: `id` is minted by the reviewer LLM, restarts at 1 for every stack, and has no `uniqueItems` constraint anywhere, so the first globally unique handle a finding received was assigned by `normalize_items` at the final merge write — after dedup, arbitration, suppression and the structural fold had all already needed one. Six stages each invented their own surrogate (a positional list index, `id(record)` object identity, `(file, line)`, `(id, file)`, the `source` string), and every one of them gets *less* discriminating as two records get more similar — which is the only condition those sites ever run under. A new `daydream/deep/records.py` mints a host-assigned `uid` (`stack:ordinal`, e.g. `python:1`) at record birth, at **both** producers: the per-stack reviewers and the uncovered-file sweep. Stamping is post-validation and host-side, so no strict `*_SCHEMA` changes — declaring `uid` would force the *model* to emit a host-owned field, because every declared property must also sit in `required`. The format is deterministic from `(stack_name, position)` rather than a uuid4 precisely so a pre-`uid` artifact backfills at load to the same values the producing run would have minted, and an existing `uid` is preserved rather than re-minted so adjudication's compacting write-back cannot renumber survivors. **Live bug:** the salvage path's `_drop_cross_stack_duplicates` (reached when the merge agent returns an unparseable reply) keyed its drop set on `(id, file)` and tested set membership over the whole list, so it deleted *every* record matching a dropped key rather than the single b-side it intended — including the a-side it exists to keep, which looks identical to the records being dropped for the same reason it was paired with them. Three stacks reporting one file with the reviewer's default `id: 1` therefore yielded a partial report with zero language findings, presenting as a clean partial success. **Latent bug:** `_rewrite_stack_records` had no `else` on its routing test, and because it rewrites each records file wholesale, a record whose `source` resolved outside the rewrite set was not skipped but *erased from disk*, silently; #1110 had to add the structural records path to that list precisely to avoid the branch, and nothing would have failed loudly had it been missed. Both are now keyed on `uid`, and the unroutable case warns instead of vanishing. Also converted: the `id(record)` sets guarding the structural partition and arbiter exclusions (which died at any JSON boundary or dict copy), the positional `arb_id`/`sup_id` → list-index rebinding in `_apply_adjudication_verdicts` (the agent still echoes the positional id; only the host-side binding moved to `uid`), the structural partition's dual-spelling `source` test — whose "bare stack name on a fresh run, filename on resume" comment was simply wrong, making half the test dead — and the arbiter's distinct-stack contest test, where one stack spelled two ways counted as two stacks and spuriously marked a location contested. A duplicate `uid` is fatal with an actionable panel rather than a warning: it is host-minted with no content-derived input, so a collision is never a near-miss judgement call, and continuing would drop or revise the wrong findings across four uid-keyed stages. Deliberately unchanged: `compute_fingerprint` and `deep.dedup`'s similarity matching answer "do these describe the same defect?", which is legitimately content-derived and out of scope
- **deep:** make the structural fold's tie-break deliberate and auditable (#1111). #1110 already selected the *best*-matching base item, but the strict `>` comparison could only ever express "better than what I hold", so two base items in one file tying on similarity resolved to scan order by accident and the severity boost landed on whichever came first. The scan now collects every clearing candidate before choosing, breaks a tie on the stronger severity (the only field the fold writes back, so boosting the strongest tied candidate is a no-op while boosting a weaker one promotes a sibling nothing asked to promote), and falls back to earlier position as a documented last resort. The `folded-structural.json` sidecar records `base_uid`, `base_index` and `tied_candidates`, so an arbitrary-looking pick is reviewable instead of invisible. Note this is *not* the `uid` fix issue #1111 proposed for this site — base items are merge-agent-authored and carry no `uid`, so identity could not resolve it; determinism and auditability are what actually close it
- **deep:** stop a structural/language twin from double-posting. The structural meta-stack's records were partitioned out of *every* cross-stack comparison, so one defect seen by both a language stack and the structural lens shipped as two comments, with the un-adjudicated copy carrying the higher severity. The partition is now scoped to what it was written to protect — the dedup pre-filter and the merge agent's record pool — while adjudication sees both: structural records rejoin `select_arbiter_targets` through a new `contested_only` argument (contest detection only, so no uncontested structural finding is newly pulled into arbitration, and the fail-closed suppression pass still never sees them), contested grouping treats `line: 0` as the whole-file anchor it is so a whole-file structural finding contests every line reported in that file, and the merge host folds a structural item that restates a merged finding into it — same file plus the `deep.dedup` similarity threshold — keeping the stronger of the two severities so the fold can never demote. Arbitrated structural verdicts are now written back to `stack-structure-records.json`, the file that cross-stack merge re-reads (#1103)
- **pr-review:** make posting-time line resolution diff-aware so it is a genuine no-op on an already-validated citation. `resolve_line` now takes the file's live hunk ranges (`classify` resolves them first): an in-hunk line hint is returned unchanged, and the whole-file anchor search prefers an in-hunk hit over the first hit anywhere in the file. Anchor ranking used for placement puts backtick-quoted identifiers ahead of bare words, so a short identifier such as `` `ttl` `` is no longer crowded out of the 8-token cap by rationale prose (the fingerprint's token selection is deliberately unchanged, so cross-run dedup identities are stable). When the posted line still differs from the cited one, the relocation is recorded on the finding instead of overwriting it silently. Previously a correct in-hunk citation with a prose-heavy rationale was relocated to unrelated code and then dropped off the diff entirely, demoting the comment to file-level or the review body (#1102)
- **pr-review:** drop a bad diagram instead of the findings comment (Closes #1176) (#1177)
- **observability:** correct OTLP and GenAI contracts for HoneyHive, LangSmith, and generic exports (#1175)
- **archive:** honor upload_run_bundle's never-raises contract (#1174)
- **archive:** tier the bundle secret scan, unwedge dump rollback (#1173)
- **pr-review:** read diagram head evidence without a checkout (Closes #1167) (#1168)
- **tests:** write the fake codex readiness marker atomically (#1166)
- **artifacts:** P10 artifact visibility — sanctioned inputs, private storage, routed handoff (#1161)
- verify exact pushed commit against remote CI (#1157)
- record truthful phase lifecycles and overlap-aware timing (#1158)
- make annotation checkpoint recovery and final publication immutable (#1154)
- **benchmark:** share strict manifest validation and approval state (#1155)
- isolate improve audits from source storage and tools (#1153)
- preserve authorized supporting files through fix finalization (#1151)
- validate benchmark snapshot scope and base provenance (#1152)
- scope review posting to an explicit compatible repository context (#1149)
- save every active trajectory on SIGINT and SIGTERM (#1150)
- **benchmark:** strip finding markers from candidate projection (#1148)
- **codex:** archive parser diagnostics and classify tool outcomes (#1147)
- **benchmark:** anchor Harbor verifier to its asset directory (#1145)
- **rl:** reject non-canonical protected test paths (#1144)
- **observability:** handle stale tracing dependencies at initialization (#1143)
- **diagrams:** inline host artifacts for Codex read-only author turns (#1140)
- **harbor:** render_job_config requires credentials the selected provider/backend never uses (#1139)
- **backends:** bound codex xcrun resolve + thread-safe cached real-git resolver (#1138)
- **codex:** parse current file_change contract (Closes #1125) (#1136)
- preserve failure metadata on interrupted tool calls (#1126) (#1132)
- **backends:** reject negative osprey telemetry at the JSONL boundary (Closes #710) (#1099)
- **benchmark:** correct stale 12-key reward-payload claims in docs, tests, and _emit_reward docstring (Closes #991) (#1091)
- **adjudication:** complete materialization + publish-final gates (#1078) (#1085)
- **hydrate:** discover root-level Hugging Face sessions (#1074)
- **training:** annotation snapshot pipeline hardening (temporal gold gate, dedup, bundle checks) (#1055) (#1076)
- **harbor:** scoring canonicalization + verifier_core cleanup (issue #1004) (#1034)
- **tests:** make test helpers importable
- **benchmark:** reply-thread identity, stale-view spin, facts gate (#879)
- **benchmark:** project gold from authoring-time anchors, not GitHub's re-anchored commit_id/line/path (#996)
- **osprey:** bound oversized backend streams (#990)
- **training:** derive labels from reply meaning, not reply/merge presence (Closes #980) (#987)
- **benchmark:** harden claude-cli judge and verifier image build (Closes #965) (#978)
- **osprey:** harden JSONL and thinking event streams (#958)
- **improve:** discover pre-PEP-621 Python services (#963) (#964)

## [0.28.0] - 2026-08-27

### Added

- **benchmark:** expose typed Harbor objectives and repository-suite aggregation (#908)
- **review:** add versioned benchmark-tunable review profiles (#885) (#895)
- **benchmark:** add safe private benchmark cleanup (#880)
- **benchmark:** supervise Harbor runs behind Oracle validation (#878)
- **benchmark:** add privacy-safe Daydream Harbor review agent (#873)
- **benchmark:** package compiled tasks for Harbor 0.21 (#867)
- **benchmark:** review and compile per-case Harbor Task Specs (#821) (#865)
- **cli:** expose all evidence and implement edit, split, and merge curation (#864)
- **benchmark:** compile deterministic private PR task content (Closes #778) (#823)
- **benchmark:** add isolated external judge verifier (Closes #777) (#804)
- **benchmark:** define review scoring and clean-case semantics (#800)
- **cli:** add terminal workflow for benchmark gold curation (Closes #775) (#799)
- **benchmark:** add auditable golden review curation (#797)
- **benchmark:** freeze reproducible PR snapshot bundles (#796)
- **benchmark:** import explicit private GitHub PR evidence (#795)
- **deep:** persist a hunk/symbol index and validate finding locations (#745)
- **benchmark:** define private PR benchmark workspace and schemas (#790)
- **extensions:** add PR-comment-formatting extension seam (#737)

### Changed

- type(daydream)!: establish strict mypy baseline for first-party Python (#931)
- **quality:** automate whole-project dead-code detection (#952)
- Make the local and pre-push gates cover every CI check (#951)
- fix snapshot.bundle_heads and compile_workspace for relative paths (#943)
- **benchmark:** remove obsolete sharding simulator (#926)
- refactor(benchmark)!: remove Martian benchmark stack (#925)
- **benchmark:** document private PR Harbor benchmarks (#784) (#920)
- **review:** remove Beagle setup and document native review profiles (#889) (#910)
- refactor!: remove feedback mode and all skill execution infrastructure (#887) (#907)
- **review:** replace Beagle-driven Deep and Improve reviews with native profiles (#902)
- remove stale documentation and fix references
- **benchmark:** add private PR Harbor implementation plan
- **deep:** shard large stack reviews and avoid redundant uncovered-file sweeps (#736)
- add .zenodo.json with Existential Birds affiliation (#729)
- rewrite README in ASD-STE100 Simplified Technical English (#728)

### Fixed

- **verifier:** capture staged+unstaged tracked fixes in candidate diff (#939)
- **pi:** detect stalled responses before wall budget (#938)
- **deep:** show structural review as preflight phase (#924)
- disable repo-configured external diff programs in supervisor Git calls (Closes #701) (#919)
- **benchmark:** run private Harbor flow on Docker Desktop (#917)
- **backends:** harden Claude read-only Bash guard against redirection and Git --output (#703) (#916)
- **benchmark:** decouple Oracle from unverified calibration and honor OpenRouter policy (#915)
- **agent:** redact extension supervisor failure diagnostics (Closes #702) (#914)
- **benchmark:** import-prs cannot complete against a real private repository (GraphQL schema, diff-digest abbreviation, shared base_tip refspec) (#883)
- **benchmark:** make evidence refresh snapshot-pinned and provenance-aware (Closes #813) (#860)
- **benchmark:** validate snapshot fidelity from frozen bundles (Closes #814) (#859)
- **benchmark:** complete reviewed-clean final attestation (Closes #815) (#858)
- **benchmark:** make workspace validation authoritative and path-contained (#852)
- **benchmark:** reconcile and fully paginate review-thread evidence (#851)
- **benchmark:** make verifier failures and metrics Harbor-native (Closes #820) (#849)
- **benchmark:** serialize curation mutations under the workspace lock (#848)
- **benchmark:** persist normalized historical PR intent (#810)
- **benchmark:** harden external judge endpoints and failure handling (#842)
- **benchmark:** make private-repository GitHub preflight operational (#839)
- **benchmark:** contain and fully recover authoring transactions (Closes #807) (#838)
- **benchmark:** support locationless review findings end to end (Closes #818) (#837)
- **tests:** make curation permission assertions portable (#831)
- **benchmark:** harden authoring schemas and canonical finding identity (Closes #806) (#827)
- **benchmark:** enforce exact task-bound verifier artifacts (Closes #817) (#825)
- **benchmark:** escape adversarial delimiters in Harbor judge prompts (Closes #704) (#824)
- **deep:** re-capture recommended.patch after the test phase so it ships suite-green (#743) (#769)
- **phases:** make the fix phase a fix/verify/re-dispatch loop (Closes #744) (#768)
- **archive:** record executable provenance and separate archival completion from run outcome (#766)
- **eval:** findings metrics exclude every wonder/alternatives item, inflating cost-per-finding ~2x (#741) (#761)
- **deep:** coverage receipts credit only files with findings, and shard bounds never bind (#758)
- **deep:** per-stack reviewers lack the anti-confabulation gate and cleared a file they never read (#756)
- **eval:** coverage read-detection blind to Claude Bash/grep reads (issue #739) (#755)
- **deep:** exploration's deterministic index reaches 1 of 34 agents; fix agents get none of it (#754)
- **backends:** Claude completion tokens under-counted 15-20x (#747)
## [0.27.0] - 2026-08-16

### Added

- **cli:** support osprey backend selection (#642) (#652)
- **backends:** add Osprey programmatic backend
- **backends:** add additive Osprey backend
- **improve:** surface re-anchored plans outside the README execution board (Closes #352) (#462)
- **improve:** operator-initiated pruning of executed re-anchor worktrees (#351) (#461)

### Changed

- **daydream:** Harden fixture-contract tests via shared conftest helpers (Closes #688) (#700)
- **daydream:** Preserve ASCII quotes in the pi fix-apply step (Closes #687) (#697)
- **daydream:** Gate primary structured output through the salvage check (Closes #669) (#696)
- **daydream:** Correct stale docker docstring claims + dedupe docstring-guard tests (Closes #676) (#695)
- **daydream:** Add real-path archive round-trip coverage for fix/test backend flows (Closes #666) (#689)
- **daydream:** rl sealed-run verification hardening (#637, #639, #640) (Closes #655) (#686)
- **daydream:** Gate fix/test backend labels on executed pipeline (#648) (#683)
- **daydream:** Persist per-stack review identity in archive index (Closes #646) (#682)
- **daydream:** Consolidated: rl docker/seal follow-ups (privilege-drop flow + candidate-diff dedup) (#637, #640) (#681)
- **daydream:** manifest records phase-agnostic general default backend + nullable review_backend (Closes #647)
- **daydream:** Consolidated: daydream input-handling hardening (host-command dedup + structured-output schema) (#649) (#678)
- **daydream:** Bound the deep-flow diff size (#625) (Closes #644) (#675)
- **daydream:** Consolidated: backend identity in trajectory metadata (#623) (Closes #643) (#671)
- Isolate RL reward scoring against mutable agent state (Closes #580) (#645)
- **daydream:** Harden intent analysis: treat PR-derived intent as data (Closes #579) (#631)
- Require trusted, head-bound approval before credential-bearing Daydream PR reviews (#626)
- **backends:** trim Osprey integration to backend surface
- Scope fix-gate quality analysis to reviewed Python candidates (#612)
- **daydream:** #456 Preserve stack-specific omissions in improve coverage reporting (#610)
- **daydream:** #578 Remove unused htmx sidecar from offline benchmark reports (#605)
- **daydream:** #562 Consolidate out-of-scope findings in daydream/phases.py (raw --log output, untracked files in commit) (#604)
- **daydream:** Consolidate out-of-scope findings in rl/daydream_review_v1/tests/ (base-layer coverage, trajectory.json fixture) (#602)
- **daydream:** #444 Isolate Codex read-only runs from the caller's Git metadata (#601)
- **daydream:** #443 Confine model-supplied finding paths before fix-agent dispatch (#600)
- **daydream:** #566 Consolidate out-of-scope findings in daydream/improve/ (command_contract abs paths, shared prune) (#599)
- **daydream:** #561 Consolidate out-of-scope findings in daydream/trajectory.py (PEM redaction variants, redact_value helper) (#595)
- **daydream:** Consolidate read-only Bash guard contract findings (claude.py deny-reason, prompts.py grep) (issue #565) (#592)
- record untracked-oracle caveat verification for issue #571 (#589)
- **daydream:** Consolidate out-of-scope findings in tests/test_rewards.py (duplicate gate tail, test coupling) (#588)
- **daydream:** Document format version in exploration cache-key contract (issue #569) (#587)
- **daydream:** Consolidate stale repo.Dockerfile network-claim comments (images/ + rl/daydream_review_v1/images/) (#586)
- remove stalled stream from never-retried list in CLAUDE.md (#577)
- **daydream:** Consolidate out-of-scope findings in tests/test_images.py (dedup _build, quoting bug, stale docstring) (#559)
- Restrict archive uploads to operator-controlled destinations (#551)
- **rl:** reuse one archived run snapshot across rollout scoring (Closes #435) (#542)
- Bound benchmark extraction and deduplication concurrency deterministically (#541)
- point PR checklist at make check and CI actionlint gates (#538)
- **rl:** pin rollout image inputs to immutable, integrity-verified references (#537)
- **benchmark:** reuse native HTTP clients for each direct-scoring invocation (Closes #424) (#527)
- Batch reverse-import searches and reuse the Go package index (Closes #425) (#526)
- Pin RL repository snapshot builds to an explicit immutable base identity (#525)
- Resolve Python parent-relative and bare-relative imports in exploration (#516)
- Share the scorer judge-error ratio threshold with the benchmark report (#515)
- **backends:** reuse fanout concurrency parser (#512)
- Pin and verify every remote input in the RL rollout base image (#506)
- Route redrive PR posting through canonical merged items (#400)
- Confine ephemeral workspace copy paths to both roots (Closes #399) (#500)
- Validate GitHub subprocess timeout and retry environment controls (Closes #393) (#497)
- **workflows:** document repository-specific Codex credentials (#486)
- **workflows:** replace stale dogfood setup docs with canonical install pointer (#483)
- **workflows:** align repository workflow setup docs with Codex authentication (#481)
- remove task-overriding directives from CLAUDE.md (#478)
- **benchmark:** filter direct benchmark extraction and deduplication by selected PR URLs (#470)
- Constrain workspace-copy entries to source and destination worktrees (#469)
- stop prune_stale_reanchor_worktrees racing a live *-reanchor worktree (#468)

### Fixed

- **security:** Close the residual approval TOCTOU in the `@<bot> review` command path — the dispatch now also binds the approving comment's creation time, and the review gate rejects when the head repo's server-set `pushed_at` (a repo-wide timestamp, never the PR head commit's date) postdates that comment.
- **bot:** Surface head-drift rejections on the PR (issue #336) — a failed `workflow_dispatch` analyze run uploads a failure-context artifact that `surface-analyze-failure` resolves, so the instructive "comment the review command again" message reaches the PR instead of staying in the Actions log.
- **security:** Restrict archive upload destinations to the operator-controlled `--trajectory-hub-repo` / `DAYDREAM_TRAJECTORY_HUB_REPO` sources; a `trajectory_hub_repo` key in the target checkout's file config is now ignored.
- **rl:** Verify untracked-oracle caveat for protected test-oracle paths (issue #571) — confirmed the fail-closed docstring and README manifest caveat are present and accurate at HEAD (b824946), landed by commit df1fd3f (#558); no code or behavior change.
- **deep:** handle unconfined parallel fix preflight rejection (#629)
- **daydream_review_v1:** harden fail-closed gate oracle in test_rewards (Closes #576) (#630)
- **improve:** attribute dot-slash evidence + ECMA-valid anchors + legal-filename path grammar (#572, #573) (#620)
- **backends:** type-check Osprey adapter
- **redaction:** broaden structured credential redaction in trajectory and archive artifacts (#613)
- **improve:** isolate improve model calls in a detached audit worktree (#560)
- **rl:** withhold fix-test reward when protected test-oracle paths change (#558)
- enforce an untrusted-content boundary for exploration specialists and artifacts (Closes #442) (#555)
- **redact:** redact agent log mode and benchmark subprocess output (Closes #438) (#553)
- **bench:** exclude incomplete benchmark tools so every rank uses one PR population (#437) (#548)
- **archive:** prevent pre-existing untracked files from entering recommended patch archives (#436) (#544)
- **bench:** rank every benchmark tool on one complete PR cohort per judge (#536)
- **benchmark:** preserve positional identity for duplicate comments (Closes #427) (#532)
- **rl:** guard golden trajectory fixtures at the RL scoring boundary (#422) (#524)
- **bench:** render zero-candidate benchmark reports as an empty-findings state (#521)
- **rl:** require a fixture target for --red baseline-gate proofs (Closes #416) (#519)
- **rl:** reject unknown keys in RL image manifests (#517)
- **rl:** verify the pi package tarball checksum before install (Closes #405) (#513)
- **demo:** honor --skip-setup in the full Python demo (#509)
- **bench:** preserve benchmark metrics when trajectory timestamps are malformed (#508)
- **rl:** verify pinned rollout CLI downloads before installation or extraction (Closes #403) (#505)
- **rewards:** sanitize and guard the committed RL rollout trajectory message (Closes #394) (#501)
- **bench:** unify benchmark report around largest-subset anchor judge (Closes #392) (#498)
- **benchmark-report:** reject duplicate canonical benchmark-trajectory identities (Closes #395) (#499)
- **tree_sitter_index:** resolve parent and grandparent Python relative imports (Closes #390) (#495)
- **codex:** treat non-zero Codex CLI exits as classified backend failures (Closes #391) (#494)
- **bench:** reject reports with no eligible judge panel (#493)
- **bench:** derive evidence-backed benchmark improvement recommendations (Closes #387) (#491)
- support pre-push hook installation from linked git worktrees (Closes #388) (#490)
- **clipboard:** bound clipboard copies without blocking the async failure handoff (#489)
- **workflows:** reject unvalidated artifact-derived failure targets (Closes #384) (#488)
- **benchmark-report:** exclude incomplete SaaS tools from common-subset rankings (Closes #382) (#487)
- **ui:** remove blocking thought-animation delay while preserving stable terminal output (#485)
- **bench:** join benchmark trajectories by canonical repository and PR identity (#484)
- **training:** remove stale corpus lineage metadata after empty rebuild (#480)
- **rl:** reject empty commits from the RL fix reward path (#479)
- redact GitHub App manifest-conversion codes from GitHub CLI errors (Closes #371) (#476)
- **phases:** enforce read-only profiles for setup and recommendation diagnostics (#475)
- **rl:** reject occupied fixture destinations before Git initialization (#372) (#474)
- **ci:** pin GitHub App token action in live and packaged posting workflows (#467)
- **workflows:** remove unusable post checkout (Closes #365) (#466)
- **scripts:** pass archive paths as python arguments (465)
- **deep:** arbiter cross-stack merge crash — salvage completed stack verdicts (Closes #361) (#464)
- **improve:** write the main index immediately on re-anchor (Closes #353) (#463)
- **pi:** survive transient stream failures in deep reviews (#459)

### Security

- **reviews:** Bind credential-bearing PR reviews to a maintainer-approved head SHA and reject head drift before model access.
## [0.26.0] - 2026-08-12

### Added

- **improve:** Aggregate cleanup plans and publish issues ([#362](https://github.com/existential-birds/daydream/pull/362))

  The `improve` flow now groups cleanup work into packages and can publish
  prioritized plans as GitHub issues, so approved remediation is filed back
  into the repository instead of sitting in local plan artifacts. Plans that
  get re-anchored to a different file group are landed durably in the plan
  index ([#354](https://github.com/existential-birds/daydream/pull/354)).

- **deep:** Route out-of-scope findings to GitHub issues instead of auto-fixing them ([#337](https://github.com/existential-birds/daydream/pull/337))

  The fix phase is now hard-bound to the reviewed-diff file set: valid changes
  that fall outside that scope are no longer auto-fixed in place — they are
  reverted and filed as GitHub issues, so the reviewer never silently edits
  files outside the diff under review.

- **bot:** Config-gated APPROVE review for clean deep reviews ([#347](https://github.com/existential-birds/daydream/pull/347))

  When enabled, a deep review that comes back clean can submit a GitHub
  `APPROVE` review, giving the bot a first-class approval path for PRs with no
  findings.

- **corpus:** Upload run trajectories to a private HuggingFace dataset repo (opt-in) ([#346](https://github.com/existential-birds/daydream/pull/346))

  Trajectories from runs can now be uploaded to a private HuggingFace dataset,
  feeding the SFT/RL corpus pipeline. No production training run has completed
  yet — the pipeline is validated at fixture scale only.

- **pi-backend:** Default to the Nous provider + deepseek-v4-flash-0731 ([#340](https://github.com/existential-birds/daydream/pull/340))

- **fix:** Anti-degradation quality gate for the fix phase ([#329](https://github.com/existential-birds/daydream/pull/329))

  A new gate blocks fixes that degrade quality metrics below their baselines,
  with separate absolute thresholds for runs where a baseline is undefined
  ([#331](https://github.com/existential-birds/daydream/pull/331)).

- **deep:** Uncovered-diff-file sweep second-pass reviewer ([#325](https://github.com/existential-birds/daydream/pull/325))

  After the per-stack reviews, a second-pass reviewer sweeps diff files no
  stack covered, so nothing in the diff escapes review.

- **prompts:** Anti-slop review rubric ([#322](https://github.com/existential-birds/daydream/pull/322)) and per-stack test-quality rubric ([#319](https://github.com/existential-birds/daydream/pull/319))

  New reviewer guidance flags structural erosion and verbosity, and checks
  tests for vacuous or internal-field assertions and nondeterminism.
  Cross-file verification (symbol existence, config-flow traces, trust-model
  checks) is now instructed directly ([#328](https://github.com/existential-birds/daydream/pull/328)), and a
  wire-contract checklist was added to the Rust and generic-fallback prompts
  ([#333](https://github.com/existential-birds/daydream/pull/333)).

- **eval:** Erosion + verbosity quality metrics ([#323](https://github.com/existential-birds/daydream/pull/323))

- **bench:** In-process OpenAI-compatible judge route ([#326](https://github.com/existential-birds/daydream/pull/326)) and CodeRabbit-parity regression corpus ([#320](https://github.com/existential-birds/daydream/pull/320))

- **fix:** Forbid editing generated files ([#313](https://github.com/existential-birds/daydream/pull/313))

  A guard snapshots generated files before fixing, prevents edits to them in
  all fix prompts, and reverts any forbidden generated-file edit at runtime.

- **rl:** Verifiers v1 environment for the deep loop ([#295](https://github.com/existential-birds/daydream/pull/295))

- **backends:** Reap subprocess groups and release pipes to stop improve-flow fd exhaustion ([#306](https://github.com/existential-birds/daydream/pull/306))

### Changed

- **extensions:** Bump the extension contract to v5 (hard-breaking, [#330](https://github.com/existential-birds/daydream/pull/330))

  The `review` / `shallow` / `pr-feedback` flows collapsed into modes of the
  single `deep` flow, so their flow names, the `review` prompt slot, and the
  `phase:review` skill-slot binding are gone. `EXTENSION_API_VERSION` and
  `MIN_SUPPORTED_EXTENSION_API_VERSION` both rise to `5` (supported range
  `5..5`); extensions must declare `DAYDREAM_EXT_API = 5`.

- **perf:** Deep-review speed and token efficiency (measured, quality-preserving) ([#299](https://github.com/existential-birds/daydream/pull/299))

### Fixed

- **deep:** Restore the `--cleanup` / `--no-cleanup` behavior dropped by the single-flow collapse ([#330](https://github.com/existential-birds/daydream/pull/330), [#348](https://github.com/existential-birds/daydream/pull/348))

  A terminal `cleanup` step at the end of the unified `deep` flow again owns
  the review-output cleanup: `--cleanup` removes `.review-output.md` after a
  successful run, `--no-cleanup` keeps it, and an unspecified flag falls back
  to the old shallow gate (interactive prompt, unattended default keeps). It
  runs in every mode that writes the report and only on successful completion;
  `feedback` mode writes no report and is gated off.

- **backends:** Classify pi `502` responses as retryable ([#358](https://github.com/existential-birds/daydream/pull/358))

  The pi backend's transient-error guard covered `429`/`503` but treated a
  `502` as fatal on first occurrence. `502` and `bad gateway` are now matched
  alongside the existing server-error literals, so a bounded backoff window
  replaces the fatal path.

- **eval:** Never crash on unbalanced-quote shell commands; log swallowed eval failures ([#344](https://github.com/existential-birds/daydream/pull/344))

- **eval:** Extract read paths from `shell`/`read`/`bash` tool calls in coverage and grounding analysis ([#318](https://github.com/existential-birds/daydream/pull/318))

- **reconcile:** Suppress forged daydream-finding markers from non-bot commenters ([#298](https://github.com/existential-birds/daydream/pull/298))

- **improve:** Make command-contract schema patterns lookaround-free ([#305](https://github.com/existential-birds/daydream/pull/305))

- **deep:** Fail-close on revert failure and recompute scope on resume; short-circuit the fix gate when all findings are out of scope

## [0.25.0] - 2026-07-26

### Added

- **improve:** Advisor flow for repository audit and plan generation ([#291](https://github.com/existential-birds/daydream/pull/291))

  `daydream improve <path>` runs a read-only reconnaissance pass over a
  repository, producing category-audited findings and prioritized plan
  artifacts. `daydream improve plan "<request>" <path>` investigates a single
  improvement request and renders a host-side plan. The flow registers as a
  first-class step sequence in the flow engine alongside deep, shallow, and
  review.

### Changed

- **config:** Move defaults to Sonnet 5 and the GPT-5.6 lineup ([#288](https://github.com/existential-birds/daydream/pull/288))

  `DEFAULT_CODEX_MODEL` moves to `gpt-5.6-sol` and the Claude mid tier to
  `claude-sonnet-5`. `PHASE_DEFAULT_MODELS["codex"]` is now tiered across the
  GPT-5.6 lineup (`gpt-5.6-luna` parse / `gpt-5.6-terra` mid / `gpt-5.6-sol`
  heavy) instead of uniform. A new `PHASE_DEFAULT_EFFORT` table supplies
  codex-only per-phase reasoning-effort defaults, resolved by
  `runner._resolved_reasoning_effort` as the lowest precedence tier below
  `--reasoning-effort` and both config-file tiers. Pricing entries are added for
  the new ids; existing entries are retained so archived runs still price.

### Fixed

- **deep:** Propagate authoritative PR-intent framing to the review phases ([#293](https://github.com/existential-birds/daydream/pull/293))

  The intent phase produces an authoritative framing of what the PR does and
  why. This framing was not being propagated to the downstream per-stack review
  phases, causing reviewers to occasionally flag intended behavior as defects.
  The framing is now threaded through to all review prompts.

- **git_ops:** Drop invalid `--body-file` flag from `gh secret set` ([#292](https://github.com/existential-birds/daydream/pull/292))

  `daydream setup` passed `--body-file` to `gh secret set`, which does not
  accept that flag. The tests that asserted the flag's presence guarded an
  invalid command shape rather than verifying real behavior.

- **training:** Make corpus labels evidenced, and make the evidence capturable ([#285](https://github.com/existential-birds/daydream/pull/285))

  Corpus harvest labels now require an evidence trace linking each label to
  the trajectory content that justifies it. The evidence is captured during
  harvest and projected alongside the label, so downstream training data
  consumers can audit label provenance.

- **benchmark:** Keep leaf precision consistent with tp/fp ([#283](https://github.com/existential-birds/daydream/pull/283))

  The benchmark scorer computed leaf-node precision from a denominator that
  diverged from the tp/fp counts used at parent nodes, producing impossible
  precision values at the leaves. Leaf precision now derives from the same
  tp/fp pair as the rest of the tree.

- **agent:** Capture structured output under `--log` mode ([#277](https://github.com/existential-birds/daydream/pull/277))

  `--log` mode bypassed the Rich UI but dropped the final structured-output
  result. The agent's structured response is now emitted as a `[result]` line
  in the raw log stream, matching what the UI path captures.

## [0.24.0] - 2026-07-15

### Added

- **extensions:** Support an extension API version range instead of strict equality ([#275](https://github.com/existential-birds/daydream/pull/275))

  Introduces `MIN_SUPPORTED_EXTENSION_API_VERSION` as an explicit floor
  alongside `EXTENSION_API_VERSION` (the ceiling). The strict-equality
  `DAYDREAM_EXT_API` check is replaced with an inclusive range so a newer
  daydream can run an older extension during a rolling upgrade. Absent,
  non-integer, or out-of-range declarations raise `ExtensionVersionError`
  naming the declared version and the supported range, and `daydream ext
  validate` reports the range.

- **cli:** Add `--log` flag for CI-friendly raw output ([#272](https://github.com/existential-birds/daydream/pull/272))

  Bypasses the Rich terminal UI and emits raw agent events as plain text to
  stdout (`[tool:name]`, `[thinking]`, `[cost]`, `[metrics]`, `[result]`
  prefixes), suitable for CI log capture. Orthogonal to `--non-interactive`
  and `--yes`; trajectory recording and benchmark scoring are unaffected.

- **backends/codex:** Expose reasoning-effort control ([#271](https://github.com/existential-birds/daydream/pull/271))

  Adds `--reasoning-effort` (and `[tool.daydream]` `reasoning_effort` /
  per-phase config override), resolved with the same CLI > file-phase >
  file-global precedence as `--model`, forwarded by `CodexBackend` as
  `-c model_reasoning_effort=<value>`. No-op for the Claude and Pi backends.

- **extensions:** Publish the tool-supervision seam as extension API v2 ([#268](https://github.com/existential-birds/daydream/issues/268))

  Extensions can register one synchronous tool supervisor that returns a
  `ToolDecision` for each tool invocation. `daydream ext validate` reports
  whether the supervisor is registered, and the stable `items_file` surface
  lets a step after `load-items` rewrite canonical findings before downstream
  consumers read them.

- **deep:** Add config-driven findings supervision with rule and batched LLM
  modes, including drop, edit, hold, and trajectory verdict events ([#256](https://github.com/existential-birds/daydream/issues/256))

- **agent:** Add the built-in rule tool supervisor for denied file paths and
  Bash commands, with turn-level veto events and conflict detection against
  extension registrations ([#257](https://github.com/existential-birds/daydream/issues/257))

### Fixed

- **github_app:** Refresh installation tokens before expiry ([#273](https://github.com/existential-birds/daydream/pull/273))

  Long reviews could outlive the one-hour installation token and fail their
  final GitHub write with a misleading 401. The server-provided expiry is now
  retained and the token refreshed before launching `gh`, so non-idempotent
  posts are never replayed after failure.

## [0.23.1] - 2026-07-11

### Fixed

- **backends/claude:** Upgrade `claude-agent-sdk` to 0.2.116 for shielded subprocess teardown ([#266](https://github.com/existential-birds/daydream/pull/266))

  Pins the Claude SDK to 0.2.116, whose cancellation path shields the CLI subprocess teardown. Earlier versions tore the subprocess down unshielded, so a budget/fan-out cancellation mid-stream corrupted anyio's cancel-scope stack ("Attempted to exit a cancel scope that isn't the current task's current cancel scope").

- **backends/pi:** Respect configured model defaults ([#265](https://github.com/existential-birds/daydream/pull/265))

  The Pi backend now resolves its own configured default model before falling back to `DEFAULT_PI_MODEL`, so per-phase and config-file model settings are honored instead of being overridden by the built-in default.

## [0.23.0] - 2026-07-10

### Added

- **runner:** `--flow <name>` selects a registered flow for dispatch ([#263](https://github.com/existential-birds/daydream/pull/263))

  A fork can register a brand-new flow via `registry.set_flow(...)` in `daydream_ext` and now run it end-to-end with `--flow <name>` (or `RunConfig(flow_name=...)`). Built-in names (`deep`/`shallow`/`review`) route to their existing dedicated helpers so behavior is unchanged; `pr-feedback` is not selectable this way (use `daydream feedback`); unknown names fail with the standard Extension Error panel. Custom flows open their recorder through the shared factory, so `--dump-artifacts`/archival apply automatically.

- **archive:** `--dump-artifacts` flag to export full run bundle for CI upload ([#258](https://github.com/existential-birds/daydream/pull/258))

  Emits a tarball containing the trajectory, manifest, review artifacts, and handoff (if any) for a completed run. Designed for CI environments where the workspace is ephemeral and the artifact needs to be uploaded as a GitHub Actions artifact or attached to a check run.

- **atif:** Re-vendor ATIF v1.7 from harbor and emit v1.7 ([#253](https://github.com/existential-birds/daydream/pull/253))

  Updates the vendored ATIF schema to v1.7, bringing the trajectory format in line with the latest harbor specification. All new trajectories are stamped with `atif_version: "1.7"`; the recorder's v1.6-to-v1.7 delta is limited to the added `metrics` block on `TurnEndEvent` and a `session_id` field on the root.

- **phases:** Per-file-group budgeting to fix phase ([#251](https://github.com/existential-birds/daydream/pull/251))

  The fix phase now allocates per-file-group wall-clock and tool-call budgets instead of a single global budget, preventing a single slow file group from consuming the entire fix allocation. Budgets scale with the number of findings in each group and fall back to a safe default when unspecified.

- **bench:** Repeated-trial benchmarking with variance reporting ([#250](https://github.com/existential-birds/daydream/pull/250))

  `daydream bench` now supports `--trials N` to run the benchmark N times against the same PR set and report mean plus standard deviation for precision, recall, and F1. Surfaces variance so a single noisy run doesn't mask regressions or false improvements.

- **review:** Precision-mode arbiter suppression for evidenced-but-minor findings ([#248](https://github.com/existential-birds/daydream/pull/248))

  The arbiter now drops findings that are evidence-backed but below a severity/confidence threshold, reducing noise from technically-correct-but-trivial comments. Suppressed findings are logged to a sidecar audit file. Activated via the `--precision` flag (or the corresponding file-config setting); there is no automatic diff-size trigger.

- **training:** Stable per-finding join key for accept/reject labels ([#246](https://github.com/existential-birds/daydream/pull/246))

  Findings now carry a stable `fingerprint` (hash of file, line range, and finding text) so accept/reject labels can be joined back to the finding across archive, harvest, and projection stages. Eliminates the positional matching that broke when findings were reordered or deduplicated.

- **bench:** Materiality gate — `--min-confidence` / `--min-severity` ([#245](https://github.com/existential-birds/daydream/pull/245))

  Benchmark scoring now filters submitted comments by configurable confidence and severity thresholds, so low-signal findings don't inflate recall. Defaults preserve the previous scoring behavior; values are validated at parse time.

- **bench:** Preserve confidence/severity as structured fields on submitted comments ([#244](https://github.com/existential-birds/daydream/pull/244))

  Submitted benchmark comments now carry `confidence` and `severity` as first-class structured fields rather than embedded in the comment body text. Enables the materiality gate and per-tier scoring breakdowns without parsing prose.

- **benchmark:** Direct Anthropic judge route ([#243](https://github.com/existential-birds/daydream/pull/243))

  The benchmark scorer can now use an Anthropic model directly as the judge via `--judge-model`, bypassing the OpenRouter routing layer. Eliminates a class of routing failures and reduces judge-call latency by ~40%.

### Fixed

- **backends:** Fold Claude cache tokens into `prompt_tokens` total ([#262](https://github.com/existential-birds/daydream/pull/262))

  Claude SDK reports cache read/write tokens separately from `input_tokens`. The backend now folds them into the `prompt_tokens` total on `CostEvent` and `MetricsEvent`, so cost synthesis and trajectory metrics reflect the true prompt-token count. Previously, cache tokens were silently excluded, understating cost by 30-60% on cached runs.

- **review:** Embed verification-protocol gates inline instead of a skill-file read in the structural and generic-fallback reviewers ([#260](https://github.com/existential-birds/daydream/pull/260))

  These two reviewers run with cwd set to the reviewed repo, so the previous `read review-verification-protocol/SKILL.md` instruction resolved against that repo, failed ("skill doesn't exist as a file"), and silently dropped the anchor/evidence/severity gates. The gates (0–3) are now stated inline in `VERIFICATION_PROTOCOL_INSTRUCTION`, mirroring the inline gate-0 embedding already used by `build_verification_prompt`. Both reviewers are language-agnostic, so the protocol's language-specific valid-pattern tables were of little use to them; the gate discipline is what mattered and is now self-contained.

- **corpus:** Archive `findings.json` so per-finding join reaches corpus

  The archive step now copies `findings.json` (the merged-items artifact) into the archive directory alongside the trajectory, so the corpus harvester's per-finding join can reach it without re-running the merge phase. Previously, a missing `findings.json` caused the harvester to silently skip label attribution for all findings in the run.

- **bench:** Validate `--min-confidence` / `--min-severity` values

  The materiality gate now rejects invalid confidence/severity values at parse time with an actionable error, instead of silently disabling the gate when a typo or unsupported value was passed.

- **archive:** Drop the destructive bootstrap purge of legacy 'Z' valid_at rows

  The archive SQLite index no longer purges legacy bitemporal rows with 'Z' suffix valid_at timestamps on connect. The purge was a migration-era safety net that destroyed legitimate historical data when run against an already-migrated database. Canonicalization now happens at the write boundary instead.

- **corpus:** Canonicalize bitemporal timestamps at the write and as_of boundaries

  Bitemporal timestamps in the corpus projection are now canonicalized to ISO 8601 UTC at both the write boundary (when the row is inserted) and the as_of boundary (when the projection query runs), eliminating timezone drift that caused join misses between harvest and projection stages.

## [0.22.0] - 2026-07-02

### Added

- **extensions:** Versioned extension seam with `daydream_ext` discovery, flow engine, and `daydream ext validate` CLI ([#241](https://github.com/existential-birds/daydream/pull/241))

  Daydream now has a first-class, versioned extension API. An installed `daydream_ext` package is auto-discovered with a version gate and exposed through a `Registry` on a `ContextVar`. The registry routes skill slots (stack, structural, pr-feedback, phase-bound), named prompts (with wholesale override), and stack rules through a single seam, replacing scattered hardcoded lookups. All four flows (deep, shallow, review, pr-feedback) now run through a `run_flow()` engine with enabled gating, `Stop`/`BreakLoop` control, and loop groups. New `daydream ext validate` CLI resolve-checks the entire extension registry.

- **deep:** `--findings-out` drives the deep pipeline and stops before post/fix ([#239](https://github.com/existential-birds/daydream/pull/239))

  The single-file review-bot workflow now points at the default deep pipeline so the bot consumes the validated, arbiter-merged review. When `--findings-out` is set, the orchestrator writes the artifact from merged-items.json and returns before the PR-post block and apply-fixes gate. Also removes the vestigial `--plan`/ENVISION advisory pass and fixes `--review` to stop after findings instead of writing a stray plan file.

- **review:** Structural evidence gate drops speculative/no-evidence findings before merge ([#236](https://github.com/existential-birds/daydream/pull/236))

  Adds a first-class `evidence` field to all finding schemas. A structural gate in the merge path drops any finding without a grounded citation (path:line) before it reaches merged-items.json, review-output.md, the fix stage, PR posting, or the benchmark. Dropped items are logged to a `dropped-speculative.json` audit sidecar. Applies to both the cross-stack merge and the tiny-diff single-stack bypass. The confidence enum collapses to HIGH/MEDIUM (LOW/no-evidence removed).

- **prompts:** Eliminate speculative and breadth-padding generation in review prompts ([#238](https://github.com/existential-birds/daydream/pull/238))

  Removes language that invites evidence-free guesses and scope creep: drops the LOW/no-evidence confidence tier, replaces "Prefer LOW over MEDIUM" with a grounding directive, removes the "Would you have done this differently?" breadth invitation from alternative review, and requires concrete recommendations per issue rather than just the problem.

- **review:** Wire review-verification-protocol into structural and generic-fallback reviewers ([#235](https://github.com/existential-birds/daydream/pull/235))

  The structural and generic-fallback review prompts now load the review-verification-protocol skill (anchor/evidence/severity gates). The verification prompt adds a gate-0 anti-confabulation echo requirement. Product default is unchanged: verdicts stay advisory, zero findings dropped.

- **templates:** Optional single-file review-bot workflow (drops `actions: write`) ([#237](https://github.com/existential-birds/daydream/pull/237))

  Adds `daydream/templates/workflows/single/daydream.yml` as an optional manual-copy alternative to the three-file split. It chains gate, analyze, and post as `needs:`-ordered jobs in one workflow run, replacing the cross-workflow `workflow_dispatch` that required `actions: write`. The privilege split is preserved at the job level: gate holds the App key but no code, analyze holds PR code but no App key, post holds the App key but no PR code. Every action is pinned to a full commit SHA.

- **training:** Eval-on-by-default and recommended-change patch capture ([#234](https://github.com/existential-birds/daydream/pull/234))

  Eval is now on by default (`--eval` becomes `--no-eval` opt-out); `analyze_session` runs on every archive unless explicitly skipped, populating all four eval metrics (grounding_rate, total_findings, coverage_ratio, cost_per_finding_usd). A separate `recommended.patch` (daydream's proposed diff) is captured distinct from the PR-under-review `diff.patch`, with backward-compat fallback for legacy archives. Untracked files created during the fix phase are included in the capture.

## [0.21.0] - 2026-06-30

### Added

- **backends:** Add pi coding-agent backend with ATIF trajectory parity ([#195](https://github.com/existential-birds/daydream/pull/195))

  Daydream now supports z.ai GLM models through a new `PiBackend` that spawns the `pi` CLI as a subprocess and parses its JSONL event stream into unified `AgentEvent` types. Implements the same subprocess+JSONL pattern proven by `CodexBackend`, with full ATIF v1.6 trajectory parity including tool-use events, cost reporting, and structured-output emulation. Per-phase model defaults for z.ai models are configured in `config.py`.

- **bench:** Review-bot comparison harness (daydream vs other SaaS review bots) ([#208](https://github.com/existential-birds/daydream/pull/208))

  Adds `bench/review-bot-compare/` with a replay-driven harness that runs daydream and other SaaS review bots against the same held-out PRs, harvests their findings, and judges them on a level playing field. Produces per-PR precision/recall metrics so review quality can be compared head-to-head.

- **bench:** Offline benchmark report — daydream vs the SaaS field ([#224](https://github.com/existential-birds/daydream/pull/224))

  Generates a self-contained HTML benchmark report from comparison-harness results, with per-reviewer scorecards and per-PR breakdowns. Renders entirely offline from cached data — no live API calls needed to produce the report.

- **bench:** Select any reviewer backend (incl. GLM via OpenRouter) with evidence-grade submission parity ([#223](https://github.com/existential-birds/daydream/pull/223))

  The benchmark harness now lets you run any backend as the reviewer — including GLM via OpenRouter — with submission parity guarantees so results are comparable across providers regardless of their native output format.

- **deep:** Parallelize the deep fix loop ([#178](https://github.com/existential-birds/daydream/pull/178))

  Same-file findings are now fixed in parallel via `anyio.CapacityLimiter(4)` fan-out instead of sequentially, significantly cutting wall-clock time for fix phases with multiple independent findings.

- **deep:** Ground review intent in the PR description ([#182](https://github.com/existential-birds/daydream/pull/182))

  The deep orchestrator's intent phase now reads the PR description so review focus aligns with what the author set out to do, rather than reviewing the diff in a vacuum.

- **trajectory:** Record phase timing events ([#205](https://github.com/existential-birds/daydream/pull/205))

  Each phase now emits structured timing events into the ATIF trajectory, enabling per-phase wall-clock analysis from the trajectory file without inferring gaps.

- **trajectory:** Register subtrajectory entries for parallel fix-phase forks ([#220](https://github.com/existential-birds/daydream/pull/220))

  Parallel fix-phase fan-outs now register their sibling trajectories in the parent, so the root trajectory records all forks explicitly rather than leaving them as orphaned files.

- **phases:** Batch same-file findings into single run_agent() call ([#216](https://github.com/existential-birds/daydream/pull/216))

  When multiple findings target the same file, they are now passed to a single agent invocation instead of one per finding, reducing redundant context loading and redundant tool calls.

- **backends/pi:** Retry transient stream-drop errors and mark aborted trajectories partial ([#219](https://github.com/existential-birds/daydream/pull/219))

- **backends/pi:** Tighten fix-phase prompts with concise_fix_prompts flag ([#217](https://github.com/existential-birds/daydream/pull/217))

### Changed

- **agent:** Cap runaway run_agent turns with wall-clock and tool-call budgets ([#185](https://github.com/existential-birds/daydream/pull/185))

  Every `run_agent()` call is now bounded by configurable wall-clock and tool-call limits, preventing a single stuck agent from burning through an entire review budget. Limits are tiered by phase.

- **deep:** Short-circuit tiny-diff fan-out and inline diff hunks in per-stack prompts ([#199](https://github.com/existential-birds/daydream/pull/199))

  Small diffs skip the multi-stack fan-out entirely and inline the raw diff hunks into per-stack review prompts, eliminating unnecessary subagent spawns for trivial PRs.

- **deep:** Make verify conditional, demote intent to Sonnet, gate alternatives by diff size ([#197](https://github.com/existential-birds/daydream/pull/197))

  The verification pass now runs conditionally (skipped when no findings need it), the intent phase moves from Opus to Sonnet, and the alternatives phase is gated by diff size — reducing cost and latency on typical PRs without sacrificing quality on complex ones.

- **backends/codex:** Event-layer cost synthesis for provider parity ([#196](https://github.com/existential-birds/daydream/pull/196))

- **backends/codex:** Surface reasoning_output_tokens for cost attribution ([#193](https://github.com/existential-birds/daydream/pull/193))

- **ui:** Split `ui.py` into a `ui/` package ([#183](https://github.com/existential-birds/daydream/pull/183))

  The 3,500-line `ui.py` monolith is now a proper package with separate modules for console, panels, messages, tools, agent text, theme, colorize, and summary rendering.

### Fixed

- **prompts:** Ground review/exploration agents to cwd in linked worktrees ([#222](https://github.com/existential-birds/daydream/pull/222))

- **agent:** Fix `detect_test_success` false-negative on deselected/skipped pytest output ([#204](https://github.com/existential-birds/daydream/pull/204))

  The test-success detector now handles pytest output containing deselected/skipped counts — previously a clean pass with `N deselected` was classified as a failure, aborting the fix loop.

- **backends/claude:** Eliminate cancel-scope RuntimeError on generator cleanup ([#206](https://github.com/existential-birds/daydream/pull/206))

- **backends/pi:** Retry transient 429 and OOM failures ([#215](https://github.com/existential-birds/daydream/pull/215))

- **backends/pi:** Invoke deep review skills natively ([#213](https://github.com/existential-birds/daydream/pull/213))

- **training:** Drop redundant `--since` filter from `log_shas_since`, raise timeout, surface errors ([#218](https://github.com/existential-birds/daydream/pull/218))

- **backends/codex:** Deterministic tool-id pairing and observable parse failures ([#187](https://github.com/existential-birds/daydream/pull/187))

- **backends/codex:** Real-CLI golden contract test, trajectory parity, and cost-synthesis pinning ([#188](https://github.com/existential-birds/daydream/pull/188), [#189](https://github.com/existential-birds/daydream/pull/189), [#190](https://github.com/existential-birds/daydream/pull/190), [#191](https://github.com/existential-birds/daydream/pull/191))

## [0.20.0] - 2026-06-18

### Added

- **github_app:** Run under operator GitHub App identity with scoped token injection ([#159](https://github.com/existential-birds/daydream/pull/159))

  Daydream can now act as a self-hosted review bot using the operator's own GitHub App. Reviews are authored under the App's identity with a short-lived, repo-scoped installation token injected at runtime, so the maintainer never exposes a personal access token.

- **bot:** Actions trigger surface — @-mention / auto-on-PR review via privilege split ([#160](https://github.com/existential-birds/daydream/pull/160))

  Adds GitHub Actions trigger wiring so a review runs either when the bot is @-mentioned on a PR or automatically on PR open/update. A privilege split keeps the untrusted PR-triggered job read-only while a separate trusted job posts results.

- **bot_setup:** One-command self-hosted review-bot setup and distribution ([#161](https://github.com/existential-birds/daydream/pull/161))

  Bundles the workflow templates and a guided setup flow so an operator can stand up a white-label PR review bot in their own repository with a single command.

- **pricing:** User-overridable model price table ([#165](https://github.com/existential-birds/daydream/pull/165))

  Per-model token prices can now be overridden via config so cost metrics stay accurate as provider pricing changes, without waiting for a daydream release.

### Changed

- **cli:** Verb-first redesign with config-file phase control ([#141](https://github.com/existential-birds/daydream/pull/141))

  **Breaking.** The CLI is now verb-first (`daydream review`, `daydream corpus …`), with a default review shim so `daydream /path` still works. Per-phase `--model`/`--backend` flags are removed in favor of `[tool.daydream]` / `[tool.daydream.phases.<phase>]` config in `pyproject.toml` or `.daydream.toml` (precedence: CLI global `--model`/`--backend` > config file > built-in default). The data pipeline verbs are namespaced under `corpus` (`daydream corpus harvest`/`build`/`label`), `--max-iterations` folds into `--loop [N]`, advanced flags hide behind `--help-all`, and non-interactive mode auto-detects from a non-TTY/CI environment.

- **deep:** Sonnet-first per-stack review with a scoped Opus arbiter ([#175](https://github.com/existential-birds/daydream/pull/175))

  Per-stack reviews now run on Sonnet by default with a scoped Opus arbiter pass, cutting review cost and latency while preserving finding quality.

### Fixed

- **git_ops:** Retry transient git timeouts and distinguish them from genuine errors ([#142](https://github.com/existential-birds/daydream/pull/142))

- **training:** Correct run-level label attribution — footer-not-bot and archive-time PR linkage ([#149](https://github.com/existential-birds/daydream/pull/149))

- **ui:** Render Task-family tools with resolved labels in both render paths ([#150](https://github.com/existential-birds/daydream/pull/150))

- **codex:** Real-path harness infrastructure and Codex backend fixes ([#158](https://github.com/existential-birds/daydream/pull/158))

- **training:** Harden harvest PR-signal labeling; de-cruft and parallelize the test suite ([#174](https://github.com/existential-birds/daydream/pull/174))

### Security

- **deps:** Bump `cryptography`, `python-multipart`, and `starlette` in the uv group ([#162](https://github.com/existential-birds/daydream/pull/162))

## [0.19.0] - 2026-06-04

### Added

- **benchmark:** Add held-out PR replay benchmark harness via `daydream bench` ([#137](https://github.com/existential-birds/daydream/pull/137))

  Replays a corpus of held-out, already-merged PRs through the review pipeline and scores each run's findings against the human reviewers' acted-upon comments, producing precision/recall metrics for the review agent. Lets daydream measure regressions in review quality across changes to skills, prompts, and backends.

- **cli:** Add harness-safe non-interactive mode across all daydream flows ([#132](https://github.com/existential-birds/daydream/pull/132))

  `--non-interactive` makes every flow (deep loop, shallow loop, comment, review, PR feedback) take safe defaults instead of prompting, so daydream can run unattended inside CI or an orchestration harness without blocking on a TTY gate.

- **archive:** Add human-override label precedence, idempotent harvest, and rate-limit handling ([#119](https://github.com/existential-birds/daydream/pull/119))

  Harvest now treats human-applied labels as authoritative over inferred ones, re-running a harvest no longer duplicates entries, and GitHub rate-limit responses are backed off and retried instead of aborting the run.

- **training:** Add a posterior reject-penalty axis to the reward signal ([#115](https://github.com/existential-birds/daydream/pull/115))

  The reward model now penalizes findings that were posted but later rejected by a human reviewer, sharpening the signal that distinguishes useful review comments from noise.

- **pr-comment:** Add per-phase wall-clock latency to metrics ([#109](https://github.com/existential-birds/daydream/pull/109))

### Fixed

- **phases:** Ground the failure handoff in evidence with an enforced read-only summarizer ([#136](https://github.com/existential-birds/daydream/pull/136))

  When a run hands off after a failure, the summary is now produced by a read-only agent constrained to cite actual evidence, preventing the handoff from inventing diagnoses or mutating state.

- **cli:** Detect repo slug and PR number from the target checkout, not the current working directory ([#135](https://github.com/existential-birds/daydream/pull/135))

- **workspace:** Accept a commit-ish `--base` and guard against dash injection ([#134](https://github.com/existential-birds/daydream/pull/134))

- **archive:** Derive `wall_clock_seconds` on every run and unify ISO timestamp parsing ([#133](https://github.com/existential-birds/daydream/pull/133))

- **git_ops:** Diff against the remote default branch instead of the local one ([#113](https://github.com/existential-birds/daydream/pull/113))

- **exploration:** Prevent stuck subagents and unmatched tool results ([#112](https://github.com/existential-birds/daydream/pull/112))

- **runner:** Dispatch on `bot` instead of `pr_number` to prevent false feedback routing ([#111](https://github.com/existential-birds/daydream/pull/111))

### Security

- **deps:** Bump `starlette` from 0.52.1 to 1.0.1 in the uv group ([#138](https://github.com/existential-birds/daydream/pull/138))

## [0.18.0] - 2026-05-26

### Added

- **training:** Corpus pipeline architecture — harvest, reward, bitemporal projection ([#104](https://github.com/existential-birds/daydream/pull/104))

  Introduces the `daydream/training/` package with three pipeline stages: `harvest` collects ATIF trajectory runs from the archive into labeled training corpora, `reward` scores trajectory steps against configurable reward signals (cost efficiency, grounding accuracy, finding acceptance rate), and `bitemporal` projects reward labels back onto trajectory steps using both wall-clock and agent-logical timestamps. Designed for offline RL/RLHF fine-tuning loops over daydream's own review traces.

- **training:** JSONL exporter for ATIF trajectories ([#95](https://github.com/existential-birds/daydream/pull/95))

  Adds `daydream training export` subcommand to convert archived ATIF trajectory files into newline-delimited JSON suitable for ML training pipelines. Each trajectory step becomes one JSONL record with flattened token counts, cost, tool I/O, and phase labels.

- **deep:** Language-agnostic structural review meta-stack ([#101](https://github.com/existential-birds/daydream/pull/101))

  Adds a structural review pass that runs independently of per-language Beagle skills, analyzing cross-cutting concerns (API contract consistency, error propagation patterns, dependency direction violations) using tree-sitter parse trees. Activates automatically in deep mode when multiple stacks are detected.

- **archive:** Capture `source_path` in manifest and add harvest clone cache ([#106](https://github.com/existential-birds/daydream/pull/106))

  The archive manifest now records the absolute `source_path` of the reviewed repository, enabling corpus harvest to trace runs back to their origin repo. Adds a clone cache under `~/.daydream/harvest/clones/` so repeated harvests against the same repo skip redundant clones.

### Changed

- **docs:** Rewrite README for research/ML audience ([#107](https://github.com/existential-birds/daydream/pull/107))

### Fixed

- **tests:** Isolate `DAYDREAM_ARCHIVE_DIR` to stop polluting `~/.daydream/archive` ([#100](https://github.com/existential-birds/daydream/pull/100))

  Tests that exercise archive functionality now use a temporary directory instead of the user's real archive, preventing test runs from creating stale entries in the production archive index.

- **explore:** Remove third-party review-bot config files from pattern-scanner prompts ([#96](https://github.com/existential-birds/daydream/pull/96))

### Security

- **deps:** Bump `idna` in the uv group ([#97](https://github.com/existential-birds/daydream/pull/97))

## [0.17.0] - 2026-05-16

### Breaking

- **cli:** Remove the single `--model` flag in favor of per-phase model overrides ([#82](https://github.com/existential-birds/daydream/pull/82)). Replace `--model <name>` with the per-phase flag(s) you actually want — `--review-model`, `--parse-model`, `--fix-model`, `--test-model`, or `--exploration-model`. Passing `--model` now exits early with a curated error pointing at the new flags (both `--model X` and `--model=X` shapes are caught before argparse runs). Each phase resolves its model in this order: explicit per-phase flag → per-backend phase default → backend default, so phases without an override knob (WONDER, ENVISION, MERGE, INTENT, PR_FEEDBACK) still get phase-appropriate models out of the box. Per-backend defaults are documented in the README's *Per-phase model defaults* section.

### Added

- **deep:** Add a read-only `phase_verify_recommendations` pass between cross-stack merge and the fix gate ([#84](https://github.com/existential-birds/daydream/pull/84)). The verifier audits each merged finding's *recommendation* (not just the finding) against trait/interface contracts and sibling implementations, emits structured `consistent` / `contradicts` / `uncertain` verdicts plus `unverified_assumptions` to `.daydream/deep/recommendation-verdicts.json`, and feeds those verdicts back into `phase_fix` so the fix agent has full verifier context when applying changes. Closes the gap where prior passes only validated *whether findings were real* — never whether the recommended fix itself was correct. Runs unconditionally in stage 5 so `--start-at fix` resumes still produce verdicts. UI prints a one-line summary: `Recommendation verification: N findings · M flagged (X contradicts, Y uncertain)`.

- **cli:** Add per-phase model override flags `--review-model`, `--parse-model`, `--fix-model`, `--test-model` ([#82](https://github.com/existential-birds/daydream/pull/82)). Pairs with the existing `--exploration-model` so callers can tune cost vs. quality per phase — PARSE on haiku, FIX/TEST/EXPLORATION on sonnet, REVIEW/WONDER/ENVISION/MERGE/INTENT/PR_FEEDBACK on opus — without a single-knob compromise.

- **config:** Add `PHASE_DEFAULT_MODELS` table mapping backend → phase → model id ([#82](https://github.com/existential-birds/daydream/pull/82)). `_resolve_backend(config, phase)` consults this table when no explicit per-phase flag is set, and the deep orchestrator resolves per-phase backends for intent / wonder / review / parse / merge / verify / fix / test. UI now prints a dim `Model: <name>` line after every phase hero so the effective per-phase model is visible at a glance.

## [0.16.0] - 2026-05-15

### Added

- **scripts:** Add `scripts/review-historic-pr <PR>` helper for benchmarking daydream against already-merged PRs ([#79](https://github.com/existential-birds/daydream/pull/79))

  Pins the review to the exact code state the PR introduced (PR head against the merge-base on the original target branch) so output is apples-to-apples with whatever was reviewed at PR time. Honors `DAYDREAM_ARGS`, `KEEP_BRANCHES`, and optional `ZIP` / `ZIP_OUT` env vars for bundling `.review-output.md` plus the ATIF trajectory directory. Requires `gh`, `git`, `jq`, and `daydream` on `$PATH`.

### Changed

- **trajectory:** Read the daydream version from `daydream.__version__` instead of `importlib.metadata.version("daydream")` when stamping `agent.version` into ATIF trajectories ([#81](https://github.com/existential-birds/daydream/pull/81))

  Brings the trajectory recorder in line with every other version-stamping surface (PR comment renderer, PR review wizard, `Daydream-Version:` git trailer). Eliminates the silent `"0.0.0"` fallback that fired on `PackageNotFoundError` — a broken or partial install will now surface the failure loudly. Also eliminates editable-install lag: `importlib.metadata` reads from the installed package record (which only refreshes on `uv sync`), so trajectories used to stamp the *previous* version after a `__version__` bump until the next sync. Reading the module attribute is always current.

## [0.15.0] - 2026-05-11

### Breaking

- **trajectory:** Change default trajectory path from `<target>/.daydream/trajectory-<ts>-<id>.json` to `<target>/.daydream/runs/<session_id>/trajectory.json` ([#70](https://github.com/existential-birds/daydream/pull/70)). Scripts that glob for `trajectory-*.json` directly under `.daydream/` must update to `runs/*/trajectory.json`. The `--trajectory <path>` flag continues to work for custom locations.

- **cli:** Remove deprecated CLI flags ([#75](https://github.com/existential-birds/daydream/pull/75)). The aliases introduced in #44 alongside the new consolidated surface are gone:

  | Removed | Replacement |
  |---|---|
  | `--ttt`, `--trust-the-technology` | `--comment` |
  | `--review-only` | `--review` |
  | `--deep` | (removed; deep is the default — pass `--shallow` to opt out) |
  | `--pr <n>` (top-level), top-level `--bot` | `daydream feedback <n> --bot <name>` subcommand |
  | `--python`, `--typescript`, `--elixir`, `--go`, `--rust`, `--ios` | `-s <skill>` (or auto-detect from changed files) |

  Removes the `_warn_deprecated` helper and its 5 deprecation warnings from `daydream/cli.py`. Drops the now-dead `RunConfig.review_only`, `trust_the_technology`, `deep`, and `forced_skill` fields and their downstream branches in `runner.py` and `ui.py`. Archive manifest still emits `review_only` / `deep` keys (derived from `output_mode` / `shallow`) so the index schema is unchanged.

### Added

- **workspace:** Unify git operations and add worktree isolation ([#57](https://github.com/existential-birds/daydream/pull/57))

  Every scattered `subprocess.run(["git", ...])` and `gh` callsite is replaced by a single typed `daydream/git_ops.py` wrapper, and a new `daydream/workspace.py` introduces a `WorkContext` + `open_workspace` abstraction so runs can execute against an ephemeral git worktree (or in-place). The headline UX bug from #44 — running daydream from an org/container directory produced four parallel `fatal: not a git repository` errors and the agent confabulated explanations — is now a typed `NotAWorktreeError` raised at the boundary with actionable guidance. The companion silent-failure case (`git diff main...HEAD` while sitting on `main` quietly producing an empty diff) now raises `WrongBranchError` with three recovery paths (check out a feature branch, pass `--branch`, or pass `--worktree`). Adds `--worktree`, `--branch`, `--base`, and repeatable `--copy <path>` CLI flags; `RunConfig` gains 7 fields including `output_mode`. A pure-integer TARGET is now rejected with `did you mean: daydream feedback <pr#>?`.

- **cli:** Add `daydream summarize <path>` subcommand to render the run-info markdown (rollup + per-phase breakdown table + version footer) for a trajectory file or run directory ([#70](https://github.com/existential-birds/daydream/pull/70))

  Pure read + render + print — no GitHub posting. The same call also unifies live and archive trajectory layouts: both now use `<root>/runs/<session_id>/trajectory.json` plus `<root>/runs/<session_id>/trajectories/<descriptor>.json` siblings. The `- **Mode:** <label>` rollup line is removed from `render_run_info_block` and the live PR comment everywhere; the renderer now owns the `<sub>Generated by daydream vX.Y.Z</sub>` footer (previously added by the PR-comment shell).

- **cli:** Skip the ENVISION (plan generation) phase by default in `--comment` mode and add a `--plan` opt-in flag ([#71](https://github.com/existential-birds/daydream/pull/71))

  Eliminates unnecessary token spend and interactive prompts when only posting PR review comments. Pass `--plan` to opt back in: auto-selects all issues, generates a structured implementation plan, and embeds per-issue change instructions (file, action, description, references) in the consolidated agent prompt on the PR comment. `phase_generate_plan` now returns `tuple[Path | None, dict | None]` to surface the raw plan data for downstream consumers.

- **phases:** Add a setup-investigator and a failure-summarizer/handoff for smarter test failure recovery ([#77](https://github.com/existential-birds/daydream/pull/77))

  Option 1 in `phase_test_and_heal`'s recovery menu now runs a read-only setup-investigator subagent (inspects `Makefile`, `pyproject.toml` / `package.json`, CI config, `CLAUDE.md`, `README`) before retrying — if it suggests a different test command, the user confirms before the retry switches. Option 4 ("exit and hand off") now spawns a failure-summarizer subagent that writes `handoff.md` to the archived run directory referencing artifacts by absolute path (no embedded diffs), and explicitly instructs the downstream agent to refuse inline hacks. Adds a soft clipboard wrapper (`daydream/clipboard.py`) using `pbcopy` / `xclip` / `xsel` / `clip.exe` — no new top-level deps. Newly created untracked files now surface in the handoff prompt via `git_ops.changed_files()`. Sub-trajectories are recorded via `TrajectoryRecorder.fork()`.

- **phases:** Tag every daydream commit with `Daydream-Run: <run_id>` and `Daydream-Version: <version>` git trailers ([#73](https://github.com/existential-birds/daydream/pull/73))

  Both `phase_commit_push` and `phase_commit_iteration` inject the trailers into the commit agent prompt and verify them post-commit, amending if the agent omitted them. A new `git_ops.amend_trailers()` helper uses `git interpret-trailers` to append missing trailers, and `git_ops.daydream_commits()` queries the log for commits carrying the `Daydream-Run` trailer.

- **pr-comment:** Enrich the PR summary comment with run metrics, daydream version, and Codex cached tokens ([#66](https://github.com/existential-birds/daydream/pull/66))

  Replaces the single "Mode" line with a structured rollup (model, cost, tokens, cache hit %, steps, tool calls) plus a collapsed per-phase breakdown table and a daydream version footer. Introduces `daydream/pricing.py` with a static `ModelPrice` dataclass and `MODEL_PRICES` table covering `gpt-5.5`, `gpt-5.5-pro`, `gpt-5-codex`, and `gpt-5.3-codex`, so Codex-backed runs can synthesize cost when the backend doesn't report it. `daydream/pr_comment_renderer.py` is a pure renderer — same trajectory in, same markdown out — that aggregates per-phase metrics across one or more sibling trajectories (deep-mode). Also fixes `CodexBackend` to extract `cached_input_tokens` from `turn.completed.usage` (previously hardcoded to `None`).

### Changed

- **agent:** Revert default Claude model from `claude-opus-4-7` to `claude-opus-4-6` ([#68](https://github.com/existential-birds/daydream/pull/68))

  4.7 escalates the SDK's default malware-analysis `<system-reminder>` (injected on every `Read` tool result) into hard refusals on benign user code, citing the reminder verbatim and declining requested edits — a regression vs. 4.6 / 4.5, which treat it as a soft nudge. Trajectory data across three recent deep runs showed 15 reminder-tied refusals out of 135 reads (~11%) and ~2,537 wasted output tokens on "this is benign code, proceeding…" preambles. Reverting to 4.6 until the underlying behavior is addressed.

- **agent:** Make `model` a required `str` end-to-end ([#68](https://github.com/existential-birds/daydream/pull/68)); default lives only in `daydream.config.DEFAULT_CLAUDE_MODEL` / `DEFAULT_CODEX_MODEL`, resolved exactly once in `create_backend`. Removed five duplicated literal fallbacks (`ClaudeBackend.__init__`, `CodexBackend.__init__`, `AgentState.model`, `runner.set_model(... or "...")`, banner display) so a future model bump is one constant change, not a five-file shotgun edit. `set_model` / `get_model` deleted (`AgentState.model` was unused).

- **pr-comment:** Slim the per-phase breakdown columns in the PR summary comment table ([#69](https://github.com/existential-birds/daydream/pull/69))

### Fixed

- **phases:** Guard `_do_commit` trailer amendment against amending non-daydream commits when the pre-commit SHA could not be read ([#73](https://github.com/existential-birds/daydream/pull/73)). When `head_sha()` raised `GitError` before the agent ran, `sha_before` was `None`, so the `sha_after == sha_before` check always passed through, potentially amending a pre-existing user commit with daydream trailers. Now also checks for `sha_before is None` and skips trailer verification in that case.

- **archive:** Migrate the SQLite schema on connect by adding missing `review_backend` / `fix_backend` / `test_backend` columns via `ALTER TABLE` ([#71](https://github.com/existential-birds/daydream/pull/71)), fixing "Run archive failed (non-fatal)" on DBs created before these columns existed.

### Security

- **deps:** Bump `python-multipart` from 0.0.26 to 0.0.27 ([#74](https://github.com/existential-birds/daydream/pull/74)) — adds multipart header limits and safer parse-offset constructors upstream.

## [0.14.0] - 2026-04-29

### Breaking

- **cli:** Remove `--debug` flag; use `--trajectory <path>` to control trajectory output location. Daydream no longer produces `.review-debug-{timestamp}.log` files.

### Added

- **trajectory:** Every run now produces an [ATIF v1.6](https://www.harborframework.com/docs/agents/trajectory-format) trajectory file at `<target>/.daydream/trajectory-<ts>-<id>.json` capturing the full agent interaction history, tool I/O, and per-step token/cost metrics.
- **cli:** Add `--trajectory <path>` flag to write trajectories to a custom location. Trajectories are always written; the flag only controls the output path.
- **redaction:** Automatic secret redaction applied to all trajectory content — API keys, JWT tokens, file paths with usernames, and `.env`-style secret values are replaced with `[REDACTED_*]` tokens before writing.
- **trajectory:** Parallel fan-out flows (fix-parallel, deep-mode per-stack, exploration specialists) produce sibling trajectory files linked from the root via `subagent_trajectory_ref`.
- **trajectory:** SIGINT/SIGTERM mid-run flushes a partial trajectory to `<path>.partial`.

### Archive & Evaluation

- **archive:** Every run is automatically archived to `~/.daydream/archive/runs/{session_id}/` with `manifest.json` metadata, trajectory copy, and review artifacts. SQLite index at `~/.daydream/archive/index.db` enables cross-project querying.
- **cli:** Add `--no-archive` flag to disable automatic archival.
- **eval:** Add `--eval` flag to run deterministic trajectory analysis (cost efficiency, grounding rate, file coverage, finding quality) and store results in the archive.
- **cli:** Add `daydream label <session_id> --accepted|--rejected|--mixed` subcommand to set outcome labels on archived runs.

### Removed

- **agent:** Remove `_log_debug()` debug logging system and all prefix-tagged log lines (`[TEXT]`, `[TOOL_USE]`, `[COST]`, etc.). Trajectory recording replaces all debug observability.
- **agent:** Remove `AgentState.debug_log` field and `set_debug_log()`/`get_debug_log()` accessors.
- **runner:** Remove `.review-debug-{timestamp}.log` file initialization.

## [0.13.1] - 2026-04-26

### Changed

- **pr-review:** Restyle inline GitHub PR reviews with severity emoji prefixes, per-file collapsible `<details>` sections, and 🔮 AI agent prompts under a "Code Review Summary" header ([#52](https://github.com/existential-birds/daydream/pull/52))

  Aligns the posted review's formatting so findings are easier to skim and the consolidated agent prompt is more actionable.

- **pr-review:** Replace the static "here are all findings" AI agent prompt with a fetch-and-fix workflow ([#52](https://github.com/existential-birds/daydream/pull/52))

  The consolidated prompt now instructs the PR author's agent to fetch the latest review comments via `/beagle-core:fetch-pr-feedback` (or `gh api`), verify each against the current code, and only fix valid ones — narrowing to the most recent review instead of all historical comments.

- **deep:** Cap deep-review exploration specialists at 15 turns ([#50](https://github.com/existential-birds/daydream/pull/50))

  Threads a new `max_turns` parameter through the `Backend` protocol, `ClaudeBackend`, `CodexBackend`, and `run_agent()` so callers can bound agent turn count. Prevents context blowup on large repos during the pre-scan stage.

### Fixed

- **deep:** Stop target-repo `.claude/settings.json` from blocking agent file writes ([#52](https://github.com/existential-birds/daydream/pull/52))

  Daydream agents no longer inherit `setting_sources=["project", "local"]` from the target repo, so restrictive permission rules in the project under review can't deny `Write`/`Edit` calls. An explicit `allowed_tools` whitelist is added as a belt-and-suspenders measure. `CLAUDE.md` is still loaded from cwd, so reviews retain project context.

- **deep:** Write the merge report to `.daydream/deep/` to dodge sandbox dotfile blocks ([#51](https://github.com/existential-birds/daydream/pull/51))

  The merge agent now writes `.daydream/deep/review-output.md` (the same directory where per-stack agents already write successfully), and Python copies the result to the canonical `cwd/.review-output.md`. Fix-gate recovery and `--start-at fix` resume both honor the new path. Stale outputs at both locations are cleared before invoking the merge agent, and the run fails with `FileNotFoundError` if the expected report is missing.

- **pr-review:** Snap out-of-hunk inline comment lines to the nearest diff boundary ([#50](https://github.com/existential-birds/daydream/pull/50))

  GitHub was rejecting reviews with `422 "line could not be resolved"` when a finding sat 1–3 lines outside any diff hunk. `classify()` now calls `snap_to_hunk()` (with a centralized `HUNK_TOLERANCE = 3` constant) which returns the original line when inside a hunk, snaps to the nearest boundary when within tolerance, or demotes the comment to the review body. Removes dead `within_hunk` helper.

- **pr-review:** Tolerate bold-wrapped heads and multi-path brackets in the merge agent's review output ([#48](https://github.com/existential-birds/daydream/pull/48))

  When the merge agent drifted to `N. **[FILE:LINE] TITLE**` or stuffed multiple paths into one bracket (`[a.ts:1, b.go:41, c.py:48]`), the parser matched zero issues and the deep run silently skipped the PR post. The head regex now accepts an optional `**`/`__` wrapper via a conditional backref, and multi-path brackets are split on `,` and emitted as one `ParsedIssue` per file. The merge prompt was also tightened to require plain heads and one path per bracket.

- **deep:** Reduce duplicate findings and overconfident refactor recommendations ([#52](https://github.com/existential-birds/daydream/pull/52))

  Adds a record↔record dedup pre-filter so the merge agent consolidates near-identical findings across files into a single entry instead of repeating them per file. Caps refactor/extract-shared-code recommendations at MEDIUM confidence unless the reviewer verified no shared module already exists in the directory. Driven by author feedback on a recent multi-stack review where 12/14 findings were accepted but one was a verbatim duplicate and one an overconfident refactor.

- **deep:** Carry source-stack with cross-stack record dedup pairs ([#52](https://github.com/existential-birds/daydream/pull/52))

  `RecordDuplicatePair` now tracks `source_stack` so per-stack records with the same integer id (assigned independently per stack) don't collide ambiguously when combined. `build_record_dedup_candidates()` requires the `sources` list and validates its length against `records`, raising `ValueError` up front instead of crashing later with `IndexError`.

- **deep:** Stop merge citations from auto-linking to repo issues on GitHub ([#52](https://github.com/existential-birds/daydream/pull/52))

  Source-record citations like `#6` were being parsed by GitHub as links to repo issues/PRs. The merge prompt now instructs the agent to use `item N` notation instead.

- **redrive:** Use composite `(file, id)` keys when tracking consumed records in the redrive script ([#51](https://github.com/existential-birds/daydream/pull/51))

  Per-stack ids are assigned independently, so two stacks can share the same integer id. The previous bare-id key let one finding silently suppress an unrelated finding from a different stack.

### Added

- **scripts:** Add `scripts/redrive_post.py` for re-driving PR comment posts from existing `.daydream/deep/` artifacts ([#51](https://github.com/existential-birds/daydream/pull/51))

  Lets you reattempt the inline-PR-review post step against a prior deep run's artifacts when the original post failed (e.g. transient GitHub API error) without re-running the full pipeline.

## [0.13.0] - 2026-04-19

### Added

- **cli:** Add `--deep` mode for multi-stack code review with inline PR comments ([#45](https://github.com/existential-birds/daydream/pull/45))

  A 5-stage pipeline (exploration → TTT intent → TTT alternatives → per-stack fan-out → cross-stack merge) with an optional fix gate that auto-detects the stacks touched by the diff, fans out per-stack reviews in parallel via the matching Beagle skills, merges findings with dedup, and posts the result as a single atomic inline GitHub PR review. Handles mixed-stack PRs (e.g. Python + React) that existing single-stack modes can't review cleanly. Falls back to generic review when a per-stack skill is unavailable.

- **cli:** Add `--start-at {ttt,per-stack,merge,fix}` for stage-granular resume of `--deep` runs ([#45](https://github.com/existential-birds/daydream/pull/45))

  `.daydream/deep/` artifacts are preserved across runs so an interrupted pipeline can resume from a later stage without re-running earlier work. Each resume target enforces an artifact precondition and fails with an actionable error naming the missing file.

- **pr-review:** Post inline GitHub PR comments from `--ttt` and `--deep` ([#45](https://github.com/existential-birds/daydream/pull/45))

  Anchor-greps each finding to a real head-SHA line, classifies against diff hunks, and posts a single atomic review via the GitHub API. Cross-stack and off-hunk findings fold into the review body with severity (high/medium/low) and confidence (HIGH/MEDIUM/LOW) breakdowns. y/n gated; non-fatal on failure; payload preserved for retry.

### Changed

- **phases:** `phase_parse_feedback` accepts a keyword-only `input_path: Path | None` parameter ([#45](https://github.com/existential-birds/daydream/pull/45))

  Default `None` preserves the existing cwd/`REVIEW_OUTPUT_FILE` behavior for all existing callers. Explicit paths let the per-stack deep-review fan-out parse multiple review files in parallel without colliding.

- **runner:** Derive skill availability from the Claude Code plugin registry at runtime ([#45](https://github.com/existential-birds/daydream/pull/45))

  Reads `$CLAUDE_CONFIG_DIR/plugins/installed_plugins.json` to check whether a `beagle-<stack>` plugin is installed. When absent, deep mode routes that stack to the generic fallback review instead of letting the call silently fail with a swallowed `MissingSkillError`.

## [0.12.0] - 2026-04-17

### Added

- **cli:** Add repeatable `--ignore-path PATH` flag to exclude directories from review ([#42](https://github.com/existential-birds/daydream/pull/42))

  Injects git `:(exclude)` pathspecs into diff collection and instructs review-phase agents to apply the same filter. Useful for excluding `.planning/`, `vendor/`, or generated directories in monorepos so diff noise doesn't drown out real review signal.

### Fixed

- **exploration:** Stop embedding full diff text in specialist subagent prompts ([#42](https://github.com/existential-birds/daydream/pull/42))

  Pattern-scanner, dependency-tracer, and test-mapper subagents now receive affected file paths plus a diff ref and fetch per-file diffs on demand via their existing tools. Fixes "Prompt is too long" failures on monorepo-sized diffs (15k+ lines) by dropping token cost from O(total_diff) to O(per-file lookups).
- **agent:** Correct `detect_test_success()` false negatives on clean-pass outputs ([#42](https://github.com/existential-birds/daydream/pull/42))

  The matcher now extracts structured counts first and falls through to sentinel phrases, handling cases the previous regex missed: "N tests passed" / "0 tests failed" on separate lines, the word "tests" appearing between the count and "failed", and Cargo's native `test result: ok. N passed; 0 failed;` summary. Stops the heal loop from retrying already-passing test runs.

### Security

- **deps:** Bump pyjwt 2.11.0 → 2.12.1 for CVE fix (accepts unknown `crit` header extensions — high) ([#42](https://github.com/existential-birds/daydream/pull/42))
- **deps:** Bump python-multipart 0.0.22 → 0.0.26 for DoS-via-large-preamble CVE fix ([#41](https://github.com/existential-birds/daydream/pull/41), [#42](https://github.com/existential-birds/daydream/pull/42))
- **deps:** Bump pygments 2.19.2 → 2.20.0 for ReDoS CVE in GUID regex ([#42](https://github.com/existential-birds/daydream/pull/42))

## [0.11.1] - 2026-04-13

### Fixed

- **prompts:** Add QUAL-04 error handling semantics guardrail to reduce false positives on intentional log-and-continue patterns ([#38](https://github.com/existential-birds/daydream/pull/38))

  The reviewer now distinguishes critical-path errors (which should be flagged) from best-effort/diagnostic operations (telemetry, debug traces, analytics) that intentionally log a warning and continue. Fix prompts also prevent agents from changing error handling semantics unless the issue specifically explains why the current strategy is wrong.

## [0.11.0] - 2026-04-12

### Added

- **exploration:** Add pre-scan codebase exploration for grounded reviews ([#36](https://github.com/existential-birds/daydream/pull/36))

  Before invoking the review skill, daydream now runs a tiered exploration phase that analyzes the diff, traces dependencies, scans for project conventions, and maps test coverage. The exploration context is injected into the review prompt so findings are grounded in actual codebase structure rather than the diff alone. Trivial diffs skip exploration automatically; multi-file diffs fan out to parallel specialist subagents.

### Security

- **deps:** Update cryptography from 46.0.5 to 46.0.7 ([#34](https://github.com/existential-birds/daydream/pull/34), [#35](https://github.com/existential-birds/daydream/pull/35))

## [0.10.0] - 2026-03-14

### Added

- **cli:** Add `--ios` flag and `-s ios` option for iOS/SwiftUI code review using `beagle-ios:review-ios` ([#32](https://github.com/existential-birds/daydream/pull/32))

## [0.9.0] - 2026-03-14

### Added

- **cli:** Add `--rust` flag and `-s rust` option for Rust code review using `beagle-rust:review-rust` ([#30](https://github.com/existential-birds/daydream/pull/30))
- **cli:** Add Go and Rust entries to the interactive skill selection menu ([#30](https://github.com/existential-birds/daydream/pull/30))

## [0.8.0] - 2026-03-03

### Added

- **cli:** Add `--trust-the-technology` / `--ttt` flag for alternative review mode ([#26](https://github.com/existential-birds/daydream/pull/26))

  Analyzes the git diff of the current branch, presents discovered issues in an interactive table for user selection, then generates a targeted improvement plan. Runs three phases: understand intent, alternative review, and generate plan. Designed for reviewing your own work before opening a PR.

### Fixed

- **ttt:** Distinguish base-branch detection failure from empty diff ([#26](https://github.com/existential-birds/daydream/pull/26))

  `_git_diff` now returns `None` on base-branch detection failure vs empty string for no changes, preventing false "no changes" messages when the base branch cannot be determined.

## [0.7.0] - 2026-02-21

### Added

- **cli:** Add `--go` flag for Go backend code review using `beagle-go:review-go` ([#23](https://github.com/existential-birds/daydream/pull/23))

## [0.6.3] - 2026-02-14

### Fixed

- **loop:** Capture diff base before commit so next iteration sees the diff ([#21](https://github.com/existential-birds/daydream/pull/21))

  `diff_base` was recorded after `phase_commit_iteration()`, making it equal to HEAD. The next iteration's incremental diff was empty, causing the reviewer to see no changes. The base is now captured before the commit, producing a meaningful pre-fix → post-fix diff.

## [0.6.2] - 2026-02-10

### Fixed

- **loop:** Use conventional commit messages for iteration commits ([#19](https://github.com/existential-birds/daydream/pull/19))

  Iteration commits now describe what was actually changed (e.g., `fix(auth): remove unused import`) instead of the generic `daydream: iteration N fixes` message, making git history self-documenting.

### Security

- **deps:** Update cryptography from 46.0.4 to 46.0.5 ([#18](https://github.com/existential-birds/daydream/pull/18))

## [0.6.1] - 2026-02-10

### Fixed

- **loop:** Use incremental diff after first iteration to enable convergence ([#16](https://github.com/existential-birds/daydream/pull/16))

  After the first loop iteration, subsequent reviews now diff only against the last iteration's commit instead of the full branch diff. This prevents the reviewer from re-flagging already-fixed issues, allowing the loop to converge to zero findings.

## [0.6.0] - 2026-02-09

### Added

- **cli:** Add `--loop` flag for continuous review-fix-test loop mode ([#14](https://github.com/existential-birds/daydream/pull/14))

  Repeats the full review → parse → fix → test cycle until zero issues are found or the iteration cap is reached. Each successful iteration auto-commits changes; failed iterations revert to the last known-good state.

- **cli:** Add `--max-iterations` flag to cap loop iterations (default: 5) ([#14](https://github.com/existential-birds/daydream/pull/14))

- **runner:** Add dirty working tree preflight check in loop mode to prevent data loss ([#14](https://github.com/existential-birds/daydream/pull/14))

- **ui:** Add iteration divider banner between loop cycles ([#14](https://github.com/existential-birds/daydream/pull/14))

### Fixed

- **agent:** Include tool result output in test pass/fail detection ([#14](https://github.com/existential-birds/daydream/pull/14))

  `detect_test_success` now receives actual pytest output from tool results instead of only agent prose, making pass/fail detection reliable.

- **phases:** Enrich test-and-heal fix prompt with truncated test output and changed file list ([#14](https://github.com/existential-birds/daydream/pull/14))

- **runner:** Clean up stale `.review-output.md` between loop iterations to prevent review contamination ([#14](https://github.com/existential-birds/daydream/pull/14))

- **runner:** Exit with code 1 when max iterations reached with unresolved issues ([#14](https://github.com/existential-birds/daydream/pull/14))

- **runner:** Exclude reverted fixes from summary fix count ([#14](https://github.com/existential-birds/daydream/pull/14))

## [0.5.0] - 2026-02-09

### Added

- **backends:** Add backend abstraction layer with `Backend` protocol and unified `AgentEvent` stream ([#12](https://github.com/existential-birds/daydream/pull/12))

  Introduces `daydream/backends/` package with `create_backend()` factory, enabling multiple AI backends behind a common interface. Phase functions now accept a `Backend` parameter and consume unified events instead of SDK-specific message types.

- **backends:** Add `CodexBackend` for OpenAI Codex CLI integration ([#12](https://github.com/existential-birds/daydream/pull/12))

  Spawns `codex exec --experimental-json` as a subprocess and parses the JSONL event stream into unified `AgentEvent` types. Supports structured output, tool use, and continuation tokens for thread resumption.

- **cli:** Add `--backend` / `-b` flag to select AI backend (`claude` or `codex`) ([#12](https://github.com/existential-birds/daydream/pull/12))

- **cli:** Add per-phase backend overrides via `--review-backend`, `--fix-backend`, and `--test-backend` flags ([#12](https://github.com/existential-birds/daydream/pull/12))

### Changed

- **cli:** Change `--model` to accept any string instead of a fixed choice list ([#12](https://github.com/existential-birds/daydream/pull/12))

  Previously restricted to `sonnet`, `opus`, `haiku`. Now accepts arbitrary model identifiers so Codex models (e.g., `gpt-5.3-codex`) work as well.

- **agent:** Simplify `agent.py` to consume unified `AgentEvent` stream, removing all Claude SDK imports ([#12](https://github.com/existential-birds/daydream/pull/12))

- **phases:** Wire continuation tokens through the test-and-heal retry loop for Codex thread resumption ([#12](https://github.com/existential-birds/daydream/pull/12))

## [0.4.0] - 2026-02-07

### Added

- **cli:** Add `--pr` flag for PR feedback mode that fetches and fixes bot review comments ([#9](https://github.com/existential-birds/daydream/pull/9))

  Run `daydream /path --pr 42 --bot "reviewbot[bot]"` to fetch bot comments from a PR, apply fixes in parallel, commit, push, and respond. Omit the PR number to auto-detect from the current branch.

- **cli:** Add `--bot` flag to specify which bot's comments to process ([#9](https://github.com/existential-birds/daydream/pull/9))

- **phases:** Add parallel fix execution with up to 4 concurrent agents ([#9](https://github.com/existential-birds/daydream/pull/9))

  Feedback items are fixed concurrently using `anyio` task groups with a capacity limiter, with a live-updating panel showing progress per item.

- **phases:** Add `phase_fetch_pr_feedback()` to pull bot comments via `fetch-pr-feedback` skill ([#9](https://github.com/existential-birds/daydream/pull/9))

- **phases:** Add `phase_respond_pr_feedback()` to post fix results back on the PR ([#9](https://github.com/existential-birds/daydream/pull/9))

- **ui:** Add `ParallelFixPanel` component for tracking concurrent fix progress ([#9](https://github.com/existential-birds/daydream/pull/9))

### Changed

- **runner:** Refactor debug log handling to use `contextlib.ExitStack` for reliable cleanup ([#9](https://github.com/existential-birds/daydream/pull/9))

- **agent:** Update signal handler to support multiple concurrent clients ([#9](https://github.com/existential-birds/daydream/pull/9))

## [0.3.0] - 2026-02-07

### Added

- **cli:** Add `--elixir` flag and `-s elixir` option for Elixir/Phoenix code reviews ([#7](https://github.com/existential-birds/daydream/pull/7))

  Wires the `beagle-elixir:review-elixir` skill into daydream, covering OTP patterns, LiveView, ExUnit, security, and performance reviews.

### Changed

- **Breaking:** Rename `-s frontend` to `-s react` for the React/TypeScript review skill ([#7](https://github.com/existential-birds/daydream/pull/7))

  **Migration:** Replace `-s frontend` with `-s react` in any scripts or CI configurations. The `--typescript` flag continues to work unchanged.

## [0.2.0] - 2026-02-06

### Added

- **prompts:** Add structured review system prompt module for RLM-based code review ([#5](https://github.com/existential-birds/daydream/pull/5))

  New `daydream.prompts` package with `build_review_system_prompt()`, `build_pr_review_prompt()`, and `get_review_prompt()` for generating context-aware review prompts with codebase metadata, sub-LLM orchestration patterns, and batched analysis strategies.

### Fixed

- **config:** Update Beagle skill names from monolithic format to v2.0 per-plugin format ([#5](https://github.com/existential-birds/daydream/pull/5))

  Skill references now use the correct `beagle-python:review-python`, `beagle-react:review-frontend`, and `beagle-core:commit-push` names. The previous `beagle:review-python` format stopped working after the Beagle v2.0 plugin split.

- **runner:** Fix missing skill detection for new Beagle plugin name format ([#5](https://github.com/existential-birds/daydream/pull/5))

## [0.1.0] - 2026-02-01

Initial release of Daydream - an automated code review and fix loop using the Claude Agent SDK.

### Added

#### Core Package
- Package structure with `pyproject.toml` and `daydream` entry point
- Four-phase workflow: review → parse feedback → fix → test-and-heal
- Claude Agent SDK integration with streaming response support
- Structured output support for feedback parsing

#### CLI
- `daydream` command with target directory argument
- `--python` flag for Python/FastAPI code reviews
- `--typescript` flag for React/TypeScript code reviews
- `--review-only` flag to skip fix and test phases
- `--start-at` option to resume from a specific phase (review, parse, fix, test)
- `--model` option to select Claude model (sonnet, opus, haiku)
- `--no-cleanup` flag for non-interactive runs
- `--debug` flag to enable debug logging
- `--quiet` flag to suppress non-essential output
- Signal handling for graceful shutdown (SIGINT/SIGTERM)

#### UI
- Rich-based terminal UI with Dracula theme
- Live-updating panels with animated throbbers during tool execution
- Formatted tool displays for Glob, Grep, Read, Edit, and TodoWrite
- ASCII art phase hero banners with neon gradient styling
- Quiet mode for minimal output

#### Configuration
- Skill mappings for `beagle:review-python` and `beagle:review-frontend`
- Review output written to `.review-output.md`

#### Development
- GitHub Actions CI workflow with lint, typecheck, and test jobs
- Pre-push hook matching CI checks
- Makefile with `install`, `hooks`, `lint`, `typecheck`, `test`, and `check` targets
- Integration test for full review-fix-test flow
- Demo script for Python/FastAPI reviewer testing

### Fixed

- Force truecolor in Rich Console for consistent CI behavior

### Dependencies

- `claude-agent-sdk` - Claude Code SDK for agent interactions
- `anyio` - Async I/O abstraction
- `rich` - Terminal UI components
- `pyfiglet` - ASCII art header generation

[unreleased]: https://github.com/existential-birds/daydream/compare/v0.66.1...HEAD
[0.66.1]: https://github.com/existential-birds/daydream/compare/v0.66.0...v0.66.1
[0.66.0]: https://github.com/existential-birds/daydream/compare/v0.65.0...v0.66.0
[0.65.0]: https://github.com/existential-birds/daydream/compare/v0.64.0...v0.65.0
[0.64.0]: https://github.com/existential-birds/daydream/compare/v0.63.0...v0.64.0
[0.63.0]: https://github.com/existential-birds/daydream/compare/v0.62.0...v0.63.0
[0.62.0]: https://github.com/existential-birds/daydream/compare/v0.61.2...v0.62.0
[0.61.2]: https://github.com/existential-birds/daydream/compare/v0.61.1...v0.61.2
[0.61.1]: https://github.com/existential-birds/daydream/compare/v0.61.0...v0.61.1
[0.61.0]: https://github.com/existential-birds/daydream/compare/v0.60.0...v0.61.0
[0.60.0]: https://github.com/existential-birds/daydream/compare/v0.59.0...v0.60.0
[0.59.0]: https://github.com/existential-birds/daydream/compare/v0.58.0...v0.59.0
[0.58.0]: https://github.com/existential-birds/daydream/compare/v0.57.0...v0.58.0
[0.57.0]: https://github.com/existential-birds/daydream/compare/v0.56.0...v0.57.0
[0.56.0]: https://github.com/existential-birds/daydream/compare/v0.55.2...v0.56.0
[0.55.2]: https://github.com/existential-birds/daydream/compare/v0.55.1...v0.55.2
[0.55.1]: https://github.com/existential-birds/daydream/compare/v0.55.0...v0.55.1
[0.55.0]: https://github.com/existential-birds/daydream/compare/v0.54.0...v0.55.0
[0.54.0]: https://github.com/existential-birds/daydream/compare/v0.53.0...v0.54.0
[0.53.0]: https://github.com/existential-birds/daydream/compare/v0.52.0...v0.53.0
[0.52.0]: https://github.com/existential-birds/daydream/compare/v0.51.0...v0.52.0
[0.51.0]: https://github.com/existential-birds/daydream/compare/v0.50.1...v0.51.0
[0.50.1]: https://github.com/existential-birds/daydream/compare/v0.50.0...v0.50.1
[0.50.0]: https://github.com/existential-birds/daydream/compare/v0.49.0...v0.50.0
[0.49.0]: https://github.com/existential-birds/daydream/compare/v0.48.0...v0.49.0
[0.48.0]: https://github.com/existential-birds/daydream/compare/v0.47.0...v0.48.0
[0.47.0]: https://github.com/existential-birds/daydream/compare/v0.46.0...v0.47.0
[0.46.0]: https://github.com/existential-birds/daydream/compare/v0.45.0...v0.46.0
[0.45.0]: https://github.com/existential-birds/daydream/compare/v0.44.0...v0.45.0
[0.44.0]: https://github.com/existential-birds/daydream/compare/v0.43.0...v0.44.0
[0.43.0]: https://github.com/existential-birds/daydream/compare/v0.42.0...v0.43.0
[0.42.0]: https://github.com/existential-birds/daydream/compare/v0.41.0...v0.42.0
[0.41.0]: https://github.com/existential-birds/daydream/compare/v0.40.0...v0.41.0
[0.40.0]: https://github.com/existential-birds/daydream/compare/v0.39.1...v0.40.0
[0.39.1]: https://github.com/existential-birds/daydream/compare/v0.39.0...v0.39.1
[0.39.0]: https://github.com/existential-birds/daydream/compare/v0.38.1...v0.39.0
[0.38.1]: https://github.com/existential-birds/daydream/compare/v0.38.0...v0.38.1
[0.38.0]: https://github.com/existential-birds/daydream/compare/v0.37.0...v0.38.0
[0.37.0]: https://github.com/existential-birds/daydream/compare/v0.36.0...v0.37.0
[0.36.0]: https://github.com/existential-birds/daydream/compare/v0.35.2...v0.36.0
[0.35.2]: https://github.com/existential-birds/daydream/compare/v0.35.1...v0.35.2
[0.35.1]: https://github.com/existential-birds/daydream/compare/v0.35.0...v0.35.1
[0.35.0]: https://github.com/existential-birds/daydream/compare/v0.34.0...v0.35.0
[0.34.0]: https://github.com/existential-birds/daydream/compare/v0.33.0...v0.34.0
[0.33.0]: https://github.com/existential-birds/daydream/compare/v0.32.0...v0.33.0
[0.32.0]: https://github.com/existential-birds/daydream/compare/v0.31.0...v0.32.0
[0.31.0]: https://github.com/existential-birds/daydream/compare/v0.30.0...v0.31.0
[0.30.0]: https://github.com/existential-birds/daydream/compare/v0.29.0...v0.30.0
[0.29.0]: https://github.com/existential-birds/daydream/compare/v0.28.0...v0.29.0
[0.28.0]: https://github.com/existential-birds/daydream/compare/v0.27.0...v0.28.0
[0.27.0]: https://github.com/existential-birds/daydream/compare/v0.26.0...v0.27.0
[0.26.0]: https://github.com/existential-birds/daydream/compare/v0.25.0...v0.26.0
[0.25.0]: https://github.com/existential-birds/daydream/compare/v0.24.0...v0.25.0
[0.24.0]: https://github.com/existential-birds/daydream/compare/v0.23.1...v0.24.0
[0.23.1]: https://github.com/existential-birds/daydream/compare/v0.23.0...v0.23.1
[0.23.0]: https://github.com/existential-birds/daydream/compare/v0.22.0...v0.23.0
[0.22.0]: https://github.com/existential-birds/daydream/compare/v0.21.0...v0.22.0
[0.21.0]: https://github.com/existential-birds/daydream/compare/v0.20.0...v0.21.0
[0.20.0]: https://github.com/existential-birds/daydream/compare/v0.19.0...v0.20.0
[0.19.0]: https://github.com/existential-birds/daydream/compare/v0.18.0...v0.19.0
[0.18.0]: https://github.com/existential-birds/daydream/compare/v0.17.0...v0.18.0
[0.17.0]: https://github.com/existential-birds/daydream/compare/v0.16.0...v0.17.0
[0.16.0]: https://github.com/existential-birds/daydream/compare/v0.15.0...v0.16.0
[0.15.0]: https://github.com/existential-birds/daydream/compare/v0.14.0...v0.15.0
[0.14.0]: https://github.com/existential-birds/daydream/compare/v0.13.1...v0.14.0
[0.13.1]: https://github.com/existential-birds/daydream/compare/v0.13.0...v0.13.1
[0.13.0]: https://github.com/existential-birds/daydream/compare/v0.12.0...v0.13.0
[0.12.0]: https://github.com/existential-birds/daydream/compare/v0.11.1...v0.12.0
[0.11.1]: https://github.com/existential-birds/daydream/compare/v0.11.0...v0.11.1
[0.11.0]: https://github.com/existential-birds/daydream/compare/v0.10.0...v0.11.0
[0.10.0]: https://github.com/existential-birds/daydream/compare/v0.9.0...v0.10.0
[0.9.0]: https://github.com/existential-birds/daydream/compare/v0.8.0...v0.9.0
[0.8.0]: https://github.com/existential-birds/daydream/compare/v0.7.0...v0.8.0
[0.7.0]: https://github.com/existential-birds/daydream/compare/v0.6.3...v0.7.0
[0.6.3]: https://github.com/existential-birds/daydream/compare/v0.6.2...v0.6.3
[0.6.2]: https://github.com/existential-birds/daydream/compare/v0.6.1...v0.6.2
[0.6.1]: https://github.com/existential-birds/daydream/compare/v0.6.0...v0.6.1
[0.6.0]: https://github.com/existential-birds/daydream/compare/v0.5.0...v0.6.0
[0.5.0]: https://github.com/existential-birds/daydream/compare/v0.4.0...v0.5.0
[0.4.0]: https://github.com/existential-birds/daydream/compare/v0.3.0...v0.4.0
[0.3.0]: https://github.com/existential-birds/daydream/compare/v0.2.0...v0.3.0
[0.2.0]: https://github.com/existential-birds/daydream/compare/v0.1.0...v0.2.0
[0.1.0]: https://github.com/existential-birds/daydream/releases/tag/v0.1.0

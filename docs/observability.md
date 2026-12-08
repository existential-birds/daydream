# Observability

Read before changing tracing, timing, billing, or backend lifecycle evidence.
Tracing is operator-controlled and off by default. Repository config cannot
activate it or choose credentials/endpoints. CLI `--trace-to` replaces
`DAYDREAM_TRACE_TO`; `--no-tracing` overrides both. Full content is the default;
`--trace-content metadata` omits conversation/tool payloads and exception text.
Selecting the built-in `local` destination records a [private file](#ownership-and-evidence)
with no network or credentials, alone or with remote destinations
(`--trace-to local --trace-to otlp` or `DAYDREAM_TRACE_TO=local,otlp`).

```bash
export LANGSMITH_PROJECT=daydream
# Set LANGSMITH_API_KEY in the launching environment.
daydream --review /path/to/project --trace-to langsmith --trace-content metadata
```

HoneyHive needs `HH_API_KEY` and the deployment's `HH_API_URL`. Generic `otlp`
uses standard `OTEL_EXPORTER_OTLP_*` settings; Python exporter timeouts are
seconds. Preset endpoints do not inherit generic OTLP credentials or redirects.
Read [config](../daydream/observability/config.py) and
[exporters](../daydream/observability/exporters.py) for transport mappings.

## Ownership and evidence

Use a per-run provider and task-local context, never the global provider or
`Traceloop.init()`. Flow steps contain logical invocations, attempts and tools. Parallel invocations are siblings. Join observers and cleanup before
freezing evidence. Export errors emit sanitized diagnostics without changing review
outcomes. Flush success and HTTP acknowledgement do not establish vendor ingestion;
verify native trees using [readback tooling](../scripts/verify_observability_readback.py).
The [replay manifest](../tests/fixtures/observability_contract/replay-manifest.json)
pins sanitized replay inputs; replay is distinct from real-provider acceptance.

## Local evidence

Every recorded run keeps complete local OpenTelemetry evidence, with no tracing
destination, network access or credentials, independently of `--trace-to`. Each
document (the run's root and one per fork) is an append-only file of OTLP/JSON log
lines: `runs/<session_id>/evidence.otlp.jsonl` and
`runs/<session_id>/forks/<descriptor>.otlp.jsonl`. Each line is a complete
`ExportLogsServiceRequest` holding one `LogRecord` of the `daydream.evidence` scope
with a `daydream.evidence.seq` attribute and, while tracing is active, the current span's
trace and span ids. [The journal](../daydream/trajectory/journal.py) owns encoding;
[the document view](../daydream/trajectory/view.py) owns record names and reduction.

- **Records.** `daydream.evidence.open` (run, document and backend identity, including
  `DaydreamRunFlow.COMMITTED_REVIEW` = `"committed-review"`, populated `agent_model_name`
  when configured/known — with configured aliases and `"pi-native"` upgrading to the first
  native `daydream.agent.model` snapshot ID — and optional `RunTelemetryIdentity` fields
  `attempt_id`, `job_id`, `trace_id`, plus root-only `producer` overrides and OTLP resource
  `daydream.attempt.id` / `daydream.job.id`; when no OTel span is active, `JournalWriter`
  stamps `traceId` on each `LogRecord` from the supplied `trace_id`; when an immutable input
  is present, the root carries the full `extra.immutable_input` envelope once and forks
  record a compact digest reference `{"ref": "root", "envelope_sha256", "schema_version"}`),
  `daydream.transcript.step` (one finished, redacted transcript step: messages,
  reasoning, tool calls with their results — carrying per-tool `duration_ns`, `started_at`,
  and `completed_at` in `observation.results[].extra` — usage with `metrics.extra` carrying
  `reasoning_tokens` and `cache_write_tokens` when observed, diagnostics, `extra.turn_boundary`,
  `extra.generation_duration_ms`, and redacted per-turn `extra.generation` carrying
  `duration_ns`, `ttft_ns`, `finish_reason`, `response_id`, `provider_name`, `upstream_provider`,
  `response_status`, `response_headers`, `sampling`, and optional RL rollout `prompt_token_ids`,
  `token_ids`, `logprobs` without raw `bytes`;
  diagnostic-only agent steps with no model text, reasoning, tool calls, or usage emit
  `llm_call_count: 0`),
  `daydream.agent.model`, `daydream.phase_event` (including host planner/scheduler
  `review_plan`, `work_round`, `work_dispatch` with `queue_wait_ns`, and first-class
  `compaction` events), `daydream.subtrajectory`
  (invocation and fork summaries, including request controls and backend lifecycle),
  `daydream.profile`, `daydream.evidence.snapshot` (a signal flush's in-flight work) and
  `daydream.evidence.seal`. GenAI attributes (`gen_ai.response.model`,
  `gen_ai.usage.*`) name usage where a convention covers it; the record body keeps
  everything else.
- **Acceptance and completeness.** A record is accepted once its whole line is written
  with no in-memory queue; the seal fsyncs. Only a seal whose record count and SHA-256
  match the bytes before it makes a document complete. A write, encoding or fsync
  failure warns once, stops that document and leaves it unsealed; a failed fork also
  marks the root seal `capture_complete: false`, and the run snapshot is `partial`.
  Readers report a truncated line, a broken sequence or a mismatched seal as
  incomplete evidence, never as complete.
- **Bounded memory.** Steps are appended as each invocation finishes; no whole-run
  transcript stays in memory. References name a document's accepted prefix (size and
  SHA-256), so a signal snapshot stays valid while the document grows.
- **Privacy.** Local evidence uses the same redaction as before (credentials, keys and
  user paths), not the remote export scrubbing, which stays for remote destinations and
  the opt-in `local` trace file below; [operator instructions](runtime.md#operator-instructions)
  are recorded only as their size-and-digest marker.
- **Consumers.** The `--dump-artifacts` bundle, `daydream summarize`, PR run info and dataset
  capture read documents through one checked read that reduces them to a view.
  Dataset run records (`daydream.run.v5`) embed each document's exact lines with their
  source SHA-256, carry validated `RunTelemetryIdentity` fields (`provenance.producer`
  with overrides, `attempt_id`, `job_id`, `external_trace_id`, and fallback top-level
  `trace_id`), and for hosted committed reviews project `findings.value.candidate_claims`
  (every proposed claim with originating `trajectory_id`/`invocation_id`, `challenge_verdicts`,
  `survived`, `subsumed_by`), `confidence`, and `risk` (enriched with System 1 metadata when
  present), staying backward-compatible with v0.44/v0.45 shards that omit them. Hosted committed
  reviews also stream a multi-line `daydream.run.v5`
  file to `hosted.output_dir / "run-record.jsonl"` (or `run-record.jsonl.partial` when
  interrupted, cancelled, or partial) with the envelope on line 1 and the root plus
  every `forks/` document on subsequent lines; `daydream evidence unpack RUN_RECORD OUT_DIR`
  materializes and verifies that run directory, and
  [`tools/harbor_export/harbor.py`](../tools/harbor_export/harbor.py), outside the package,
  accepts either a run directory or a `run-record.jsonl` / `.partial` file directly when
  exporting Harbor-compatible ATIF for benchmarks.

`local` writes `otel-trace.jsonl` (mode 0600) in the run's private directory,
`~/.daydream/workspaces/<workspace>/runs/<session_id>/`, once the artifact session opens.
Each line is one OTLP/JSON `ExportTraceServiceRequest` written as its span ends; the run
span ends last, so a complete file ends with the root span. The first open, encoding or
write failure logs one warning naming only the exception type and stops local recording,
leaving the file without its root span while the review and remote export continue. The
file is never frozen, published, bundled or captured.

Backends report usage as one `UsageEvent` type: `scope: "turn"` for one turn's usage and
`scope: "total"` for the invocation's authoritative total, with `cost_source` telling
provider-reported cost from a host price-table estimate. Each attempt charges usage once;
parent aggregation must not charge it again. Cache tokens are within input; reasoning
tokens within output. Missing values stay absent; observed zero stays zero. Usage repeated
under one message id counts once, and a total can raise but never lower summed turn usage
(a per-dimension residual), so evidence steps and attempt spans report the same totals
(except two Codex turns in one invocation,
[#1796](https://github.com/existential-birds/daydream/issues/1796)). Daydream records no
provider request spans: a `TurnEndEvent`'s host-observed `duration_ms` is kept on its step
as `extra.generation_duration_ms` and on the attempt span as `daydream.turn_duration_ms`.
Each `RequestEvent` records its `RequestControls` (read-only, session persistence, resume,
tool count, native schema, host tools, isolation) as `daydream.request.config.*`; absent
controls stay absent.
Use interval unions for overlapping wall time. Host-rendered request sizes measure exact attempt inputs, not provider tokenization or
provider-hidden context. Each attempt span records them as attributes before backend
startup, so a startup failure keeps them; when a backend reports its effective wire
system prompt (such as Pi's assembled system prompt via `pi_extension.ts`), its
`RequestEvent` records that prompt as `daydream.request.context` and
`host_dispatch.system_utf8_bytes` reconciles to the wire prompt byte length (preserving operator-instruction redaction in recorded prompt text). Each
attempt span records each backend diagnostic as an event in observed order: the code
always, the message and metadata only with full content. The run span carries the run's GitHub
repository and, when known, its pull request number as `daydream.pr_repo` and
`daydream.pr_number`, and spans inside a forked recorder carry that fork's evidence document
id as `daydream.trajectory.id`. Each phase scope adds `daydream.phase.start` and
`daydream.phase.end` events to the active span with `daydream.phase` and the evidence
`scope_id` as `daydream.phase_scope.id`; the end event adds `daydream.phase_scope.status`
and, when set, `daydream.phase_scope.reason_code`. Each fan-out adds
`daydream.dispatch.start` and `daydream.dispatch.end` events with the evidence `dispatch_id` as
`daydream.dispatch.id`. The evidence recorder assigns both ids, so a run without one
records neither event.

[Span construction](../daydream/observability/spans.py),
[evidence and billing](../daydream/trajectory/), and
[wire contract tests](../tests/test_observability_otlp_wire.py) own exact fields.
[Semantic convention fixtures](../tests/fixtures/observability_contract/) pin
external compatibility. Vendor attributes are added to copies of shared spans.
Transport activity, model progress, tool execution, and semantic coverage remain
distinct. Never infer provider root causes or missing tools from absent telemetry.

## Pi host-tool lifecycle evidence

Pi records scalar wire sampling parameters (`before_provider_request` → `daydream_provider_request`,
including `max_output_tokens`, emitted on every attempt so retries reset stale wire state),
HTTP response status and case-insensitively allowlisted safe request/retry/routing/rate-limit/timing
headers (`after_provider_response`, never auth/cookie/credential headers), passive stream metadata
(`provider_stream_event` + `message_end` → `daydream_provider_stream_meta` bounded under 4 MiB only
when `upstream_provider`, `prompt_token_ids`, `token_ids`, or `logprobs` without raw `bytes` appear),
first-token latency (`ttft_ns` from monotonic `message_start` to first non-empty `message_update`
delta, omitted without streaming deltas), Pi 1.6.0 `usage.reasoning` (with fallbacks) and
`cacheWrite`, and assembled wire system prompts via the `agent_start` hook (`daydream_system_prompt`).
Pi tool observations unwrap `AgentToolResult.content` to the exact model-visible text blocks
(newline-joined, or serialized `content` for non-text blocks), forward validated native `durationMs`
on `tool_execution_end`, and retain compact redacted non-redundant
`details` metadata under `observation.results[].extra.details` (omitting empty
`details`, `structuredContent`, accepted `structured_output` payloads, and duplicated
`truncation.content` bodies).
Missing responses remain unknown: the hook need not run for rejected requests or a
connection failure before headers arrive. These observations do not establish a
provider outage or change retry decisions.

Native `compaction_start`/`compaction_end` events become both `pi_compaction` diagnostics
on the active step and first-class `compaction` `daydream.phase_event` records on the
recorder: phase, reason, abort/retry flags, and token estimates (never the summary text),
with the summary call's usage billed in the invocation's terminal totals rather than as a
reviewer generation. Readiness also records the model's declared `contextWindow`/`maxTokens`
and compaction settings as a `pi_native_capacity` diagnostic.

On ordinary invocation errors, retain a redacted diagnostic tail (20 lines, up to
1,024 characters each) from the merged native stream, including bounded cleanup output.
Pi routes extension events through stderr, so that stream stays merged to preserve
protocol ordering. Cleanup stops at 1,024 additional lines, a 64 KiB threshold,
or its time bound, and accepts no late model/tool results. Process exit, EOF and
teardown times are host observations; the failure diagnostic states whether the
child was still running when host cleanup began.
An exit or EOF after that boundary cannot establish an independent native crash.
Underlying exception causes discarded inside Pi remain unavailable.

Host requests/rejections retain native IDs and roles; admission creates no synthetic
tool events or billing. Domain acceptance, native settlement and cleanup completion are
host-tool binding state, recorded on committed-review execution entries (`accepted`,
`settled`, `cleanup_complete`), not attempt lifecycle evidence; authority closure is the
binding's own transition and is not one of these fields. Domain
acceptance retains canonical findings independently of later native failure;
rejected selector payloads remain raw evidence without entering semantic handoffs.
A terminal host-admission diagnostic retains the typed failure code, mutation
certainty, safe condition/input context and available native call correlation. The binding's failure and underlying cause remain host evidence;
native details alone cannot establish acceptance, safe rejection or retryability.
Observed usage remains billable even when the host failure stops the invocation.
A successful callback cannot establish native settlement; suppressing a late
result cannot prove cleanup. See
[the lifetime contract](runtime.md#pi-host-tool-lifetime-and-limits).

## Claude host-tool lifecycle evidence

Claude host-tool attempts record the common attempt lifecycle with `backend: claude`;
binding outcomes appear on the committed-review execution entries. Host calls keep their native `mcp__daydream__<tool>` names in the trajectory, and the
assignment instructions are recorded as supplied system instructions. A
`claude_native_capacity` diagnostic records the context window and output limit from
terminal model usage with `preflight: unavailable`; absent values stay absent. See
[Claude host tools](runtime.md#claude-host-tools).

## Codex host-tool lifecycle evidence

Codex host-tool attempts record the common attempt lifecycle; binding outcomes appear on
the committed-review execution entries. Host calls keep
their bare tool names in the trajectory, as Codex reports them; a rejected call is a
failed tool result, and the request event carries the assignment instructions as its
system prompt. Every Codex MCP tool result, from the loopback server or any other, is
recorded as its text blocks joined with newlines, or as JSON for any other content,
including a result that carries only structured content (earlier releases recorded a
Python repr). No native capacity diagnostic exists. See
[Codex host tools](runtime.md#codex-host-tools).

## Committed-review evidence

`run_committed_review` owns one tracing run with `daydream.flow` `committed-review`, from
`spec.evidence.observability` or, when that is unset, the operator's environment. Destinations
resolve through the bound context's [`Hooks.trace_exporters`](extensions.md#trace-exporters), else the
built-in exporters. Its run span fails, as the `deep` flow's exit does, when analysis fails or the output
is not installed. A call made inside another run records into its own session, never the
enclosing one; the `deep` flow's review step stays inside that flow's run.

[Committed reviews](runtime.md#committed-review-requestresult) record each
[work item](runtime.md#assignment-policy-and-work) as a separate native invocation;
concurrent local work uses forked sibling trajectories. Challenge work records under the
`challenge` phase (earlier releases recorded it under `verify`) and all other work under `review`;
`verify` belongs to the fix flow's verification. Claim UID/revision, verdict
`work_id` and captured source identify challenge evidence. Execution entries carry
`work_id` and `allocation`, the dispatch's tool-call allocation; superseded attempts remain
evidence. `settings.native_contexts` holds opaque native
configuration identities and phase associations; actual generation settings remain
separate trajectory observations. Credentials stay private and refreshable.

Each document's usage ledger also keeps a share per evidence phase, charged at the same
sites as its total and folded with a fork under the same rule, so the shares sum to the
total. A retried attempt's invocation summary records `retry_failure_class`, the bounded
`FailureClass` that admitted the retry. The [review summary](runtime.md#committed-review-summary)
reads them.

## Stops

Every [stop record](runtime.md#budget-ledger) appears on the trace once as `daydream.stop.*`
attributes, nested facts flattened one level (`daydream.stop.error.status`) and absent facts
omitted. The stop that ends an agent invocation is recorded on its agent span, including one
that ends in an exception; a dispatch the host refuses before any agent runs is a
`daydream.stop` event with the same attributes on the active span.
A span a stop ended carries its code as status. Local evidence writes each invocation's
record once, as a `stop` phase event.

## Codex lifecycle evidence

Success requires the latest public turn's completion, stdout EOF, and an
independently observed zero child exit. Repeated terminal events cannot renew
absolute drain deadlines or double-charge usage. After terminal expiry, prohibit
retry of possibly completed mutations. Preserve bounded drain, reap, and cleanup
in [the adapter](../daydream/backends/codex.py) and
[lifecycle tests](../tests/test_codex_stream_lifecycle.py).
Codex's stderr is not part of the public stream. It is drained separately, so it adds
nothing to parser coverage or raw-line counts. A redacted excerpt of the last 20 stderr
lines, without backtrace frames, is kept only for the exception raised on a non-zero exit.
The host tears the process down before it formats that exception, so the excerpt includes
stderr that a descendant kept open.

Every attempt's lifecycle (`AttemptLifecycle` in
[the lifecycle module](../daydream/backends/lifecycle.py)) is a closed, content-free
record: attempt number, backend, elapsed seconds, stdout line count, last progress time,
active tools, terminal time, stdout EOF, child return code and the first expired stage
(`preterminal_stream`, `terminal_drain`, `process_reap` or `cleanup`). Times are
host-observed monotonic seconds since dispatch; absent observations stay null. It is
exported as `daydream.backend_lifecycle.*` attributes and in the invocation summary.
Pull-driven read absence does not prove empty OS buffers, and child exit is independent
of pipe EOF. Supported native shutdown can
contain sequential fallback waits; the host drain allowance is policy, not proof
that all native awaits terminate. The historical stall's upstream cause remains
unresolved; public milestones support diagnosis without inventing private events.

# Customization and flow contract

Read before changing run modes, step order or the customization seam. Run requests
are typed in [run_spec.py](../daydream/run_spec.py), repository policy in
[repo_config.py](../daydream/repo_config.py), and the seam in
[hooks.py](../daydream/hooks.py); consult them instead of maintaining another inventory.
There is no flow registry, extension package or custom flow: forks and embedders call
`runner.run(spec, hooks=Hooks(...))`.

## Hooks

`Hooks` is a frozen value bound to the run context for the whole run, so agent turns,
comment rendering and tracing read it without a registry. Every field is synchronous and
defaults to Daydream's own behavior:

| Field | Contract |
|---|---|
| `tool_supervisor` | `(name, tool_input, phase) -> ToolDecision`, see [tool supervision](#tool-supervision) |
| `filter_findings` | `(items) -> items` over the canonical findings after review, before publication and fixing; preserve [finding identity](#finding-identity) |
| `comment_renderer` | `ReviewRenderers`, see [renderers](#renderers) |
| `precompiled_analyzers` | `tuple[(targets, resolver) -> Sequence[PrecompiledContextBlock], ...]` opt-in host analyzers run before model work (e.g. `daydream.review_sql_locks.migration_lock_context`); diagnostic counts are recorded under `settings.host_analyzer_diagnostics` |
| `trace_exporters` | Named `--trace-to` destinations, see [trace exporters](#trace-exporters) |

`filter_findings` runs in the `review` step, including when the review ends early, and
its result replaces `merged-items.json`. An exception fails the step. If the returned
items are unusable, finalization rejects them: the review ends as failed, its report says
the findings could not be read, and any posted comment says so and posts no findings.

### Tool supervision

The supervisor observes each `ToolStartEvent` of every agent turn. A veto needs a
nonblank reason, closes only the current invocation, retains its partial trajectory and
returns a stop with code `policy_veto`. A supervisor exception propagates, scrubbed, from
that invocation and is never a retryable backend failure. Backend dispatch timing remains host-owned, and Claude's
always-on guards still apply. `[fix.supervisor] mode = "rules"` builds the built-in
`RuleBasedToolSupervisor` from `deny_globs` and `bash_deny`; combining it with a
`Hooks.tool_supervisor` is a configuration error before any work.

### Renderers

`finding(finding, ctx)` receives a frozen `ReviewFinding` and returns inner finding
Markdown; `summary(ctx)` returns inner summary Markdown. `ctx.findings` includes every `low` advisory
finding, whose `blocks_approval` is false. Preserve summary finding `body_block` dedup markers
verbatim. The host adds comment count, incomplete warnings, reviewed
commit, footer, and review event. Empty/invalid output or exceptions fall back to
the built-in renderer.

### Trace exporters

Factories are synchronous `(ObservabilityConfig) -> SpanExporter` and return fresh
exporters with finite timeouts/shutdown. Naming a destination never contacts providers
or requires credentials; the factory runs only when a selected run starts. Operator
environment owns credentials; runtime owns flush/shutdown, spans, redaction, and content
policy. Vendor compatibility mutates copies only. See [observability](observability.md).
A hook entry with a built-in name replaces that exporter.

## Built-in flows and steps

Each `RunMode` names one CLI verb and selects one orchestrator, which calls its steps in
order. A step returns `None`, or `Stop(exit_code)` (an exit code inside the fix loop) to end
the run; step exceptions propagate unchanged. Every step runs in its own observability span
after the runner has resolved the workspace, identity, diff and recorder. Review state is
typed in [review_state.py](../daydream/deep/review_state.py) (`ReviewInput`, `ReviewState`,
`DeepRun`); the fix loop's state is [`FixRun`](../daydream/fix/loop.py), which `deep` builds
from the sealed items and hands to [`daydream.fix`](../daydream/fix/), which never imports `deep`.

[`run_review`](../daydream/deep/orchestrator.py) serves `LocalReviewMode`,
`PRCommentMode`, `FindingsExportMode` and `FixLoopMode`:

1. `review` runs the planned [committed-review program](#committed-review-program) and
   writes the canonical items.
2. A findings export stops here with its artifact; it never posts or fixes.
3. `post-review` writes or posts the report.
4. `FixLoopMode` only ([loop](../daydream/fix/loop.py), [finalize](../daydream/fix/finalize.py)):
   `fix-gate`, `verify`, up to three `fix` / `fix-verify` rounds, `test`, `commit`, then
   `remote-ci` after a push.

Review and comment runs stop before fixes: fixing runs only when
[selected](runtime.md#validation-and-repair). Fix verification preserves retained fixes,
stops regressions, records unresolved outcomes, and repeats after tests alter the tree.
Models cannot authorize commits through completion prose.

### Improve

Improve ships as the `daydream-improve` workspace plugin
([package](../packages/daydream-improve/src/daydream_improve/)). It registers `improve` under
the `daydream.commands` entry-point group, and its `ImproveAuditMode` and `ImprovePlanMode`
subclass the core `FlowMode` seam in [run_spec.py](../daydream/run_spec.py); core never imports
it. `daydream --help` lists each installed `daydream.commands` verb with its package summary;
without the plugin, core still reserves `improve` and prints an install hint instead of reviewing
a directory of that name.
Steps: recon → audit → vet → select-plans → write-plans → publish-improve-issues →
improve-report; a plan run skips audit, vet and select-plans. Read
[service discovery](../packages/daydream-improve/src/daydream_improve/services.py). All model phases require Claude's independent
snapshot-root guard. Model output schemas are generated from the plugin's Pydantic models.
Primary manifests define assignment ownership, not reads. Gitlinks carry path/commit
references, not captured nested content; retain explicit unavailable coverage. Plans land in
`daydream_plans/`, each stamped with the `planned_at` commit; `daydream_plans/.index.json` is the
single source of truth for numbers, statuses and vet rejections, and `README.md` is a generated
view of it. Issue publication requires `[improve.github] publish_issues = true` and reconciles
existing issues before creation.

### Repair turns (`test` step)

[`Healer`](../daydream/fix/heal.py) runs the canonical suite and, after a failure, at most
the repair turns the operator allows (`--yes` allows one). Every turn is classified in memory
as one `RepairTurn` whose `kind` is `done`, `budget_cut` or `aborted`; a host
[stop](runtime.md#budget-ledger) outranks model claims. Every outcome is confined before
anything reruns. A completed turn reruns the suite; a budget cut earns exactly one bounded rerun
of its confined partial work; an aborted turn, a second cut, or a red suite with no repair left
writes a deterministic `handoff.md` of verified facts (printed instead if it cannot be written).
Only a passing suite proceeds, except an operator's explicit ignore when no repair touched the
tree, including a final no-heal rerun. Scope
widening requires the turn's own structured path request and evidence, applied after
confinement and never from test output alone. Read [models](../daydream/fix/models.py) and
[testing](../daydream/fix/testing.py) before changing this step.

### Committed-review program

The [committed-review API](runtime.md#committed-review-requestresult) owns review.
Captured local and committed subjects follow the
[captured-source contract](runtime.md#captured-local-source). Its
[assignments](runtime.md#assignment-policy-and-work) and attempt records are host-owned; profile
strategy text cannot change work authority or drop host-appended assignment context. The same
section defines how the profile's `[pipeline]` time and tool-call keys grow with the change.
It is the only reviewer and has no prompt seam: the `review` step runs it for the CLI,
embedded and bot routes ([replaced options](runtime.md#replaced-reviewer-options)), and the
review profile configures its behavior.

## Invocation-scoped host tools

Review work binds `HostToolBinding(budget=ledger, accept=...)` through
`run_agent(budget=ledger, host_tools=..., output_schema=...)`; a bare
`HostToolBinding(deadline=...)` builds its own ledger, which `run_agent` then uses. The synchronous
callback prepares and atomically admits one complete canonical submission or raises
`HostToolRejected` for a correctable preacceptance submission fault. It raises
`HostToolFatal` for a confirmed host/input/lifecycle failure, preserving its cause;
unexpected callback exceptions have an indeterminate mutation outcome and cannot
authorize replay. `output_schema` describes model selectors; the accepted canonical
submission is the `Completed` output. The callback, counters and
deadline belong to the live assignment, including preacceptance retries. Each
attempt owns its endpoint and credentials. `close_attempt()` revokes that endpoint;
`close_authority()` permanently prevents another session. Consumers must close
assignment authority when cancelling or finishing its work. Neither
method discards an accepted result. The binding charges the invocation's
[budget ledger](runtime.md#budget-ledger) at admission.
`protected_submission=True` reserves the last start for the terminal submission
([limits](runtime.md#pi-host-tool-lifetime-and-limits)).

| Backend | Verified versions | Transport | Readiness before provider work | Terminal submission | Capacity preflight |
|---|---|---|---|---|---|
| Pi | 1.10.0 | Packaged extension, authenticated loopback HTTP | `/ready` exact schemas and model limits | Sole call in a completed generation | `contextWindow`, `maxTokens`, compaction |
| Claude | SDK 0.2.174, bundled CLI 2.1.310 | In-process SDK MCP server, PreToolUse admission | This server's `tools/list` served; `get_mcp_status()` connected with the exact tool names | Acceptance closes authority; later starts are denied, never charged | Unavailable; terminal limits recorded |
| Codex | CLI 0.163.0, 0.169.0, 0.171.0 | Invocation-local MCP server on authenticated loopback HTTP | Codex's required-server startup; this server's `tools/list` served before the first turn | Acceptance closes authority; later host calls are denied, never charged, and Codex-owned starts stay charged | Unavailable |
| Antigravity | `agy` 1.5.15 | Per-run MCP configuration, invocation-local server on authenticated loopback HTTP | This server's `tools/list` served and `init.agent` naming the Daydream agent, before the first model step | `call_mcp_tool` to `structured_output`; acceptance closes authority and `agy`-owned starts stay charged | Unavailable |

An unsupported required guarantee rejects the workflow; it never switches harness.
Pi's packaged native extensions require the listed version for the verified completion/tool
APIs and confirm the active terminal tool/schema and intended endpoint before
provider work. [Claude host tools](runtime.md#claude-host-tools),
[Codex host tools](runtime.md#codex-host-tools) and
[Antigravity host tools](runtime.md#antigravity-host-tools) describe their native
differences. Missing/overridden tools, tools-disabled or incompatible
modes fail explicitly. There is no filesystem reader or filesystem grant protocol. Bindings may declare charged
nonterminal host tools; committed review uses `review_source` and `review_admit`
(see [committed review](runtime.md#committed-review-requestresult)).
Stock Pi reads/searches retain their native behavior and read-only restrictions.
Ordinary unbound calls retain their supported version/configuration behavior.
Improve still requires Claude's independent snapshot-root guard.

Assigned `source_options` accompany all supplied targets for every backend. Models copy compact `source:N` handles in
`{source_id, basis, source_range}`, with null retaining the offered range,
or select supporting `{path, side, source_range, basis}`. Handles are numbered once
per review across its planned targets, and admission accepts only handles of that
frozen inventory (a reviewed target's decision only its own).
Abbreviated prompt examples do not narrow authority. The host supplies paths, sides,
rename paths and roles, validating original canonical inputs again before acceptance.
See [source/admission lifetime and limits](runtime.md#pi-host-tool-lifetime-and-limits).

Successful host acceptance returns the canonical result and terminates normally.
Correctable errors identify the rejected field/selector and a concrete correction
within the original allowance. Terminal outcomes explain why changing the
submission cannot resolve the failure, close authority, and stop native generation
and submission recovery. Binding-local fatal state remains authoritative; native
details cannot grant acceptance or permission to retry. Rejected calls remain
native history and trajectory evidence while contributing no admitted semantic
state. Accepted work survives later native execution failure, which still marks
execution incomplete. No possibly accepted mutation is replayed.
Native provider/model/authentication, genuine conversation roles, ordinary tools,
and sibling ownership remain with their existing owners.

Callers must use `HostToolRejected` to certify a correctable preacceptance fault;
arbitrary `ValueError` does not certify that no mutation occurred. Sanctioned inputs
and real `diff_path` semantics retain their contracts.

## Working artifact paths

Steps use the run's `RunSession.artifacts` session and the paths on `ReviewInput`
(`diff_path`, `dd`) throughout a run; join writers before finalization. Pass
that session and `allow_standalone=False` to artifact helpers. Run outputs belong under
`runs/<session_id>/`; map live and durable paths with session methods instead of
reconstructing public paths. Generated model inputs require `prepare_sanctioned_inputs`,
bound to exact files, backend/cwd/mode and unchanged bytes. Read
[runtime contracts](runtime.md#artifacts-and-recovery) and
[input transport](../daydream/prompt_budget.py) for limits. A `RunSession` without an
artifact session is a deliberately constructed standalone run that may write the public
checkout. Live-code consumers use `session.artifacts.code_workspace.run` for guarded
operations; no separate path/identity or validation callback is needed.

The run context is bound for every step, so agents and built-in phases inherit it.
Use `resolve_run_context().confirm`/`choice` with safe defaults for unattended runs.
GitHub helpers receive `RunSession.github.auth` explicitly; keep that capability outside
data, logs, and serializers. Only the nonsecret login may appear in ordinary identity metadata.

### Finding identity

A canonical item is one confirmed finding of the review: `id`, `uid`, `item_uid`,
`source_uids`, `file`, `line`, `description`, `rationale` and `severity`. It carries no
confidence, lens or `related_files`. Preserve `item_uid` (the durable item), `uid` and
`source_uids` through filtering/rewriting, and keep explicit empty provenance empty.
`id` is a renumberable integer display position, never a boolean; review finalization
and the fix gate refuse any other value. `line` is a head-side line or null; `file` is
a confined repository path ([terminal check](runtime.md#terminal-review-findings-contract)). Mint
identities only at host birth/validation, never from content. Accessors live in
[review_result.py](../daydream/review_result.py).

## Boundaries

Backends, prompts and the host parse/test/commit/control-loop steps are not
customization seams. Host dispatch, workspace and diff capture, validation, identities,
and publication remain authoritative under hooks.

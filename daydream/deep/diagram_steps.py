"""Grounded diagram authoring, repair, report application, and publication."""

from __future__ import annotations

import os
from dataclasses import asdict, dataclass
from typing import TYPE_CHECKING, Any

import anyio

from daydream import clock
from daydream.agent import console, run_agent
from daydream.artifact_visibility import artifact_dir_for
from daydream.backends import effective_fanout_concurrency
from daydream.config import (
    DEFAULT_DIAGRAM_MIN_BRANCH_POINTS,
    DEFAULT_DIAGRAM_MIN_CODE_FILES,
    DEFAULT_DIAGRAM_MIN_MODULES,
    DEFAULT_WALL_BUDGET_S,
    DIAGRAM_KINDS,
    DIAGRAM_MODES,
)
from daydream.deep.artifacts import DeepArtifact
from daydream.deep.detection import detect_stacks
from daydream.deep.diagram_grounding import RepoSymbols, ground_flowchart, ground_sequence
from daydream.deep.diagram_prompts import build_diagram_repair_prompt
from daydream.deep.diagram_render import render_diagram_blocks, render_flowchart_mermaid, render_sequence_mermaid
from daydream.deep.diagram_schema import (
    FLOWCHART_SPEC_SCHEMA,
    SEQUENCE_SPEC_SCHEMA,
    coerce_flowchart_spec,
    coerce_sequence_spec,
)
from daydream.deep.diagram_trigger import Eligibility, decide_eligibility
from daydream.deep.diagram_types import DiagramResult, DiagramThresholds
from daydream.deep.diff import _ttt_diff_text
from daydream.deep.settings import _resolve_config_value
from daydream.deep.state import DeepState
from daydream.extensions import get_registry
from daydream.extensions.api import Stop
from daydream.flows.engine import FlowContext
from daydream.git_ops import ls_tree_files
from daydream.json_utils import atomic_write_bytes, atomic_write_json
from daydream.prompt_budget import (
    AdvisoryCandidate,
    PreparedSanctionedInputs,
    SanctionedInputTransport,
    SanctionedInputUnavailable,
    fits_inline_diff_budget,
    prepare_sanctioned_inputs,
    sanctioned_transport_for,
    select_advisory_inputs,
)
from daydream.review_budget import BudgetLedger, StopRecord, review_deadline
from daydream.trajectory import (
    DaydreamPhase,
    LifecycleReasonCode,
    LifecycleStatus,
    dispatch_scope,
    get_current_recorder,
    maybe_fork,
    partial_or_failed_terminal,
    phase_scope,
)
from daydream.ui import print_error, print_info, print_warning

if TYPE_CHECKING:
    from pathlib import Path

    from daydream.run_config import RunConfig
    from daydream.trajectory import DispatchHandle, EvidenceRecorder, PhaseScopeHandle


@dataclass(frozen=True)
class DiagramSettings:
    """Resolved mode, eligibility thresholds, and service-root globs.

    Empty service roots fall back to Improve's list, then layout inference.
    """

    mode: str
    thresholds: DiagramThresholds
    service_roots: list[str]


@dataclass(frozen=True)
class DiagramInputs:
    """Deterministic drawing inputs, prepared once before provider admission."""

    eligibility: Eligibility
    hunk_ranges: dict[str, list[tuple[int, int]]]


def _diagram_mode_for(config: RunConfig, mode: str) -> str:
    """Resolve CLI > file > off; diagram-only explicitly overrides a file off switch."""
    if config.diagram in DIAGRAM_MODES:
        return str(config.diagram)
    if mode == "diagram":
        return "auto"
    file_config = config.file_config
    file_mode = file_config.diagram_mode if file_config is not None else None
    return file_mode if file_mode in DIAGRAM_MODES else "off"


def _resolved_diagram_mode(ctx: FlowContext) -> str:
    """Resolve the active mode from the flow state."""
    deep_state = DeepState(ctx.data)
    return _diagram_mode_for(ctx.config, deep_state.mode)


def _diagram_settings(ctx: FlowContext) -> DiagramSettings:
    """Resolve mode, threshold overrides, and service roots once for this step."""
    file_config = ctx.config.file_config
    return DiagramSettings(
        mode=_resolved_diagram_mode(ctx),
        thresholds=DiagramThresholds(
            min_code_files=_resolve_config_value(
                ctx.config, "diagram_min_code_files", DEFAULT_DIAGRAM_MIN_CODE_FILES
            ),
            min_modules=_resolve_config_value(
                ctx.config, "diagram_min_modules", DEFAULT_DIAGRAM_MIN_MODULES
            ),
            min_branch_points=_resolve_config_value(
                ctx.config, "diagram_min_branch_points", DEFAULT_DIAGRAM_MIN_BRANCH_POINTS
            ),
        ),
        service_roots=list(file_config.diagram_service_roots) if file_config is not None else [],
    )


# Models propose evidence-bearing JSON, with at most one repair per kind.
# Only deterministically grounded elements reach the mermaid renderer.


def _diagram_result(
    status: str, reason: str | None, *, advisory: dict[str, Any] | None = None
) -> DiagramResult:
    """Build a no-spec skipped/failed result, retaining its reason and advisory omission."""
    return {
        "status": status,
        "reason": reason,
        "spec_final": None,
        "omit_reasons": [],
        "mermaid": None,
        "advisory": advisory,
    }


def _failed_kind_result(exc: BaseException, advisory: dict[str, Any] | None = None) -> DiagramResult:
    """Project an unexpected kind failure into the shared no-spec failure result."""
    return _diagram_result(
        "failed",
        f"{type(exc).__name__}: {exc}",
        advisory=advisory if advisory and advisory["omitted"] else None,
    )


def _files_by_module(eligibility: Eligibility) -> dict[str, list[str]]:
    """Group the changed code files by module for the sequence prompt."""
    grouped: dict[str, list[str]] = {}
    for path, module in sorted(eligibility.modules.items()):
        grouped.setdefault(module, []).append(path)
    return grouped


_PRIVATE_ARTIFACT_PLACEHOLDER = "sanctioned artifact storage"


def _redact_private_artifacts(prompt: str, diff_path: Path) -> str:
    """Remove known host-private paths emitted by INLINE extension builders.

    Replace full paths before their parent root. Repository paths are untouched.
    """
    for private in (diff_path, diff_path.parent / "hunk-index.json", diff_path.parent):
        prompt = prompt.replace(str(private), _PRIVATE_ARTIFACT_PLACEHOLDER)
    return prompt


def _diagram_author_prompt(
    ctx: FlowContext,
    kind: str,
    eligibility: Eligibility,
    transport: SanctionedInputTransport,
) -> str:
    """Build a registry prompt using the resolved sanctioned-input transport.

    INLINE prompts carry the diff and suppress private artifact pointers; EXACT_PATHS
    keeps pointers. Current extension builders accept the inline context arguments;
    known private paths are redacted before INLINE dispatch.
    """
    deep_state = DeepState(ctx.data)
    diff_path: Path = deep_state.diff_path
    inline_diff = _ttt_diff_text(ctx)
    inline = transport is SanctionedInputTransport.INLINE
    builder = get_registry().prompt(
        "diagram_sequence" if kind == "sequence" else "diagram_flowchart"
    )
    kind_kwargs = (
        {"files_by_module": _files_by_module(eligibility), "schema": SEQUENCE_SPEC_SCHEMA}
        if kind == "sequence"
        else {
            "candidate_roots": [asdict(root) for root in eligibility.candidate_roots],
            "forced": eligibility.flowchart.rule == "forced",
            "schema": FLOWCHART_SPEC_SCHEMA,
        }
    )
    prompt = str(builder(
        diff_path=diff_path,
        inline_diff=inline_diff,
        cwd=ctx.work.repo,
        clone_mode=inline,
        **kind_kwargs,
    ))
    return _redact_private_artifacts(prompt, diff_path) if inline else prompt


async def _diagram_turn(
    ctx: FlowContext,
    *,
    descriptor: str,
    prompt: str,
    schema: dict[str, Any],
    recorder: "EvidenceRecorder | None",
    backend: Any,
    dispatch: "DispatchHandle | None",
    continuation: Any = None,
    sanctioned_inputs: PreparedSanctionedInputs | None = None,
    advisory: dict[str, Any] | None = None,
    deadline: float | None = None,
) -> tuple[Any, Any, StopRecord | None] | DiagramResult:
    """Run an author/repair turn and return output, continuation, and budget reason.

    SanctionedInputUnavailable propagates to the caller's failure path. Other errors
    fail this kind, retaining any real advisory omission diagnostic.
    """
    try:
        async with maybe_fork(recorder, descriptor, dispatch=dispatch):
            output, token, budget_reason = await run_agent(
                backend,
                ctx.work.repo,
                prompt,
                phase=DaydreamPhase.DIAGRAM,
                output_schema=schema,
                continuation=continuation,
                read_only=True,
                budget=BudgetLedger("diagram", wall_s=DEFAULT_WALL_BUDGET_S, deadline=deadline),
                sanctioned_inputs=sanctioned_inputs,
            )
    except SanctionedInputUnavailable:
        raise
    except Exception as exc:  # noqa: BLE001 -- the kind still fails, keep both facts
        return _failed_kind_result(exc, advisory)
    return output, token, budget_reason


async def _run_diagram_kind(
    ctx: FlowContext,
    *,
    kind: str,
    eligibility: Eligibility,
    hunk_ranges: dict[str, list[tuple[int, int]]],
    symbols: RepoSymbols,
    recorder: "EvidenceRecorder | None",
    backend: Any,
    dispatch: "DispatchHandle | None" = None,
    deadline: float | None = None,
) -> DiagramResult:
    """Author, ground, optionally repair once, then prune and render a kind.

    Author and repair forks run sequentially so recorder ContextVars reset LIFO.
    """
    deep_state = DeepState(ctx.data)
    schema = SEQUENCE_SPEC_SCHEMA if kind == "sequence" else FLOWCHART_SPEC_SCHEMA
    # Paths of the captured change (its hunk index) and the checked-out tree, as Git spells them.
    observed_paths = {*hunk_ranges, *ls_tree_files(ctx.work.repo, "HEAD")}

    def _ground(spec: dict[str, Any]) -> Any:
        if kind == "sequence":
            report = ground_sequence(
                spec,
                repo_root=ctx.work.repo,
                hunk_ranges=hunk_ranges,
                symbols=symbols,
                observed_paths=observed_paths,
            )
        else:
            report = ground_flowchart(
                spec,
                repo_root=ctx.work.repo,
                hunk_ranges=hunk_ranges,
                candidate_roots=eligibility.candidate_roots,
                symbols=symbols,
                observed_paths=observed_paths,
            )
        return report

    coerce = coerce_sequence_spec if kind == "sequence" else coerce_flowchart_spec

    diff_path: Path = deep_state.diff_path
    diagram_diff = _ttt_diff_text(ctx)
    # Bound before the guard: the repair turn and every failure path read both.
    advisory: dict[str, Any] | None = None
    sanctioned_inputs: PreparedSanctionedInputs | None = None

    try:
        # Resolve transport inside the guard: a strict audit-root mismatch must propagate
        # as SanctionedInputUnavailable, not an advisory authoring failure.
        transport = sanctioned_transport_for(backend, ctx.work.repo, read_only=True)
        # Only pointer transports can carry the host-private diff index.
        candidates: list[AdvisoryCandidate] = []
        # A disposable clone can read neither host artifact; the prompt inlines the
        # diff itself when it fits the budget, so neither is a candidate on INLINE.
        if transport is SanctionedInputTransport.EXACT_PATHS:
            candidates.append(AdvisoryCandidate("hunk-index", diff_path.parent / "hunk-index.json"))
            if not diagram_diff or not fits_inline_diff_budget(diagram_diff):
                candidates.append(AdvisoryCandidate("diff", diff_path))
        selection = (
            select_advisory_inputs(backend, ctx.work.repo, candidates, read_only=True)
            if ctx.artifacts is not None
            else None
        )
        sanctioned_inputs = (
            prepare_sanctioned_inputs(
                backend,
                ctx.work.repo,
                {
                    label: path
                    for label, path in selection.selected_paths().items()
                    if path.is_file()
                },
                read_only=True,
            )
            if selection is not None
            else None
        )
        # The prompt is shaped and rendered to its final, private-path-free form
        # here, so the bytes this call site decides on are the bytes the backend
        # receives; run_agent re-applies the renderer idempotently for revalidation.
        prompt = _diagram_author_prompt(ctx, kind, eligibility, transport)
        if sanctioned_inputs is not None:
            prompt = sanctioned_inputs.render_prompt(prompt)
        advisory = selection.to_dict() if selection is not None else None

        turn = await _diagram_turn(
            ctx,
            descriptor=f"diagram-{kind}",
            prompt=prompt,
            schema=schema,
            recorder=recorder,
            backend=backend,
            dispatch=dispatch,
            sanctioned_inputs=sanctioned_inputs,
            advisory=advisory,
            deadline=deadline,
        )
        if not isinstance(turn, tuple):
            return turn
        structured, continuation, budget_reason = turn
    except SanctionedInputUnavailable:
        # A capture/revalidation failure is not an authoring outcome: it must
        # reach the caller's failure path unchanged, without being relabelled
        # as an advisory degradation.
        raise
    except Exception as exc:  # noqa: BLE001 -- the kind still fails, keep both facts
        # Only a real omission is worth carrying on a failure: a kind whose
        # advisory inputs all fit has nothing to report beyond its reason, and
        # ``None`` is the documented "no omission diagnostic" value.
        return _failed_kind_result(exc, advisory)
    if budget_reason:
        # A truncated author turn did not really answer: recording it as an
        # omission would claim the model looked and found nothing to draw.
        return _diagram_result("failed", f"budget exhausted: {budget_reason.code}", advisory=advisory)
    if not isinstance(structured, dict):
        return _diagram_result("failed", "no structured output produced", advisory=advisory)

    spec = coerce(structured)
    report = _ground(spec)

    # Exactly one repair turn, and only when the session can be resumed: a
    # fresh session would have to re-derive the whole spec from scratch, which
    # is a new proposal, not a repair.
    if report.ungrounded() and continuation is not None:
        repair_prompt = build_diagram_repair_prompt(
            kind=kind,
            failures=[check.to_dict() for check in report.ungrounded()],
            candidate_roots=(
                [asdict(root) for root in eligibility.candidate_roots]
                if kind == "flowchart"
                else None
            ),
            schema=schema,
        )
        turn = await _diagram_turn(
            ctx,
            descriptor=f"diagram-{kind}-repair",
            prompt=repair_prompt,
            schema=schema,
            recorder=recorder,
            backend=backend,
            dispatch=dispatch,
            continuation=continuation,
            sanctioned_inputs=sanctioned_inputs,
            advisory=advisory,
            deadline=deadline,
        )
        if not isinstance(turn, tuple):
            return turn
        repaired_output, _, repair_budget = turn
        if not repair_budget and isinstance(repaired_output, dict):
            spec = coerce(repaired_output)
            report = _ground(spec)

    omit_reasons = list(report.omit_reasons)
    mermaid: str | None = None
    if omit_reasons:
        status = "omitted"
    else:
        status = "rendered"
        mermaid = (
            render_sequence_mermaid(report.spec_final)
            if kind == "sequence"
            else render_flowchart_mermaid(report.spec_final)
        )
    return {
        "status": status,
        "reason": report.rejected,
        "spec_final": report.spec_final,
        "omit_reasons": omit_reasons,
        "mermaid": mermaid,
        "advisory": advisory,
    }


def _diagram_payload_without_mermaid(payload: dict[str, Any]) -> dict[str, Any]:
    """Drop rendered mermaid from Phase A payloads; the privileged poster re-renders specs."""
    results = payload.get("results")
    stripped: dict[str, Any] = {}
    if isinstance(results, dict):
        for kind, result in results.items():
            stripped[kind] = (
                {key: value for key, value in result.items() if key != "mermaid"}
                if isinstance(result, dict)
                else result
            )
    return {"eligibility": payload.get("eligibility"), "results": stripped}


async def _step_diagram(ctx: FlowContext) -> Stop | None:
    """Persist eligibility and results even when no kind qualifies.

    Kind failures warn and leave reviews running. Diagram-only failures return 1
    after writing the artifact.
    """
    return await _generate_diagrams(ctx)


async def _generate_diagrams(
    ctx: FlowContext, *, concurrency: int | None = None, inputs: DiagramInputs | None = None,
) -> Stop | None:
    """Generate only private diagram artifacts; report writers remain serial."""
    async with phase_scope(DaydreamPhase.DIAGRAM, stage="diagram") as phase:
        return await _run_diagram_step(ctx, phase=phase, concurrency=concurrency, inputs=inputs)


def _prepare_diagram_inputs(ctx: FlowContext) -> DiagramInputs:
    """Decide eligibility without constructing any model backend."""
    deep_state = DeepState(ctx.data)
    settings = _diagram_settings(ctx)
    target_dir = ctx.work.repo

    from daydream.hunk_index import head_side_ranges_by_file, load_hunk_index
    from daydream.run_config import _file_config_or_empty
    from daydream.services import enumerate_services

    changed_files = sorted(str(path) for path in deep_state.changed_files)
    hunk_ranges = head_side_ranges_by_file(
        load_hunk_index(
            artifact_dir_for(
                target_dir,
                session=ctx.artifacts,
                allow_standalone=ctx.allow_standalone_artifacts,
            )
        )
    )
    file_config = _file_config_or_empty(ctx.config)
    eligibility = decide_eligibility(
        repo_root=target_dir,
        changed_files=changed_files,
        hunk_ranges=hunk_ranges,
        stacks=detect_stacks(changed_files, target_dir=target_dir),
        services=enumerate_services(
            target_dir, file_config, service_roots=settings.service_roots or None
        ),
        import_graph=deep_state.import_graph or {},
        thresholds=settings.thresholds,
        force=settings.mode,
    )
    return DiagramInputs(eligibility, hunk_ranges)


async def _run_diagram_step(
    ctx: FlowContext, *, phase: "PhaseScopeHandle", concurrency: int | None = None,
    inputs: DiagramInputs | None = None,
) -> Stop | None:
    """Run the durable diagram step inside its identified phase scope."""
    deep_state = DeepState(ctx.data)
    prepared = inputs if inputs is not None else _prepare_diagram_inputs(ctx)
    eligibility, hunk_ranges = prepared.eligibility, prepared.hunk_ranges
    mode = deep_state.mode
    target_dir = ctx.work.repo

    from daydream.run_config import resolve_system1_client

    if eligibility.force == "auto" and eligibility.eligible_kinds() and (s1_client := resolve_system1_client()):
        from daydream.review_system1 import apply_system1_diagram_gate

        eligibility = await apply_system1_diagram_gate(
            eligibility,
            client=s1_client,
            diff_text=_ttt_diff_text(ctx) or "",
            import_graph=deep_state.import_graph or {},
            session_id=ctx.work.run_id,
        )

    kinds = eligibility.eligible_kinds()

    results: dict[str, DiagramResult | None] = {}
    for kind in DIAGRAM_KINDS:
        if kind in kinds:
            continue
        decision = eligibility.sequence if kind == "sequence" else eligibility.flowchart
        results[kind] = _diagram_result("skipped", decision.reason)

    failures: dict[str, str] = {}
    if kinds:
        print_info(console, f"Grounded diagrams: authoring {', '.join(kinds)}")
        backend = ctx.backend_for("diagram")
        recorder = get_current_recorder()
        # One shared definition index: both kinds cite the same handful of
        # files, and every method on it is synchronous, so the two sibling
        # tasks cannot interleave inside one lookup.
        symbols = RepoSymbols(target_dir)
        limiter = anyio.CapacityLimiter(concurrency or effective_fanout_concurrency(2, backend))
        deadline = review_deadline(discovery=False)
        profile = ctx.review_profile
        if deadline is not None and profile is not None and profile.source_kind == "default":
            from daydream.committed_review import _FINALIZATION_S

            pipeline = profile.profile.pipeline
            # A scaled review's window can reach this deadline; diagrams keep what an unscaled review leaves them.
            deadline = max(deadline, clock.monotonic() + pipeline.review_wall_budget_s
                           - pipeline.reviewer_investigation_budget_s - _FINALIZATION_S)
        descriptors = tuple(f"diagram-{kind}" for kind in kinds)
        async with dispatch_scope(
            recorder, phase=DaydreamPhase.DIAGRAM, descriptors=descriptors
        ) as dispatch:
            async with anyio.create_task_group() as tg:
                for kind in kinds:
                # Default-arg capture -- prevents the late-binding closure bug.
                    async def _task(kind_name: str = kind) -> None:
                        async with limiter:
                            try:
                                results[kind_name] = await _run_diagram_kind(
                                    ctx,
                                    kind=kind_name,
                                    eligibility=eligibility,
                                    hunk_ranges=hunk_ranges,
                                    symbols=symbols,
                                    recorder=recorder,
                                    backend=backend,
                                    dispatch=dispatch,
                                    deadline=deadline,
                                )
                            except Exception as exc:  # noqa: BLE001 -- parallel isolation
                                detail = f"{type(exc).__name__}: {exc}"
                                failures[kind_name] = detail
                                results[kind_name] = _failed_kind_result(exc)

                    tg.start_soon(_task)
            returned_failures = sum(
                result is not None and result.get("status") == "failed"
                for result in results.values()
            )
            if returned_failures and dispatch is not None:
                dispatch.finish(*partial_or_failed_terminal(returned_failures < len(kinds)))

    for kind, result in results.items():
        if result is not None and result.get("status") == "failed":
            failures.setdefault(kind, str(result.get("reason") or "unknown failure"))


    ordered: dict[str, DiagramResult | None] = {kind: results.get(kind) for kind in DIAGRAM_KINDS}
    payload: dict[str, Any] = {"eligibility": eligibility.to_dict(), "results": ordered}
    _persist_diagrams(ctx, payload)

    if not kinds:
        phase.finish(LifecycleStatus.SKIPPED, LifecycleReasonCode.NO_ELIGIBLE_WORK)
    elif failures:
        phase.finish(*partial_or_failed_terminal(len(failures) < len(kinds)))

    consequence = "the run fails" if mode == "diagram" else "the review continues"
    for kind, detail in sorted(failures.items()):
        print_warning(console, f"Diagram kind {kind} failed ({consequence}): {detail}")
    if failures and mode == "diagram":
        return Stop(1)
    return None


def _persist_diagrams(ctx: FlowContext, payload: dict[str, Any]) -> None:
    """Write generation's private artifacts and state, never either shared report."""
    state = DeepState(ctx.data)
    ordered = payload["results"]
    blocks = render_diagram_blocks(ordered)
    atomic_write_json(DeepArtifact.DIAGRAM.at(state.dd), payload)
    atomic_write_bytes(DeepArtifact.DIAGRAM_MARKDOWN.at(state.dd), (f"{blocks}\n" if blocks else "").encode())
    state.diagrams = {"blocks": blocks, "payload": _diagram_payload_without_mermaid(payload), "results": ordered}


async def _step_post_diagram(ctx: FlowContext) -> Stop:
    """Emit diagram-only findings for Phase B or post the standalone comment here.

    An unresolved PR or failed POST returns 1 because the comment is the deliverable.
    """
    deep_state = DeepState(ctx.data)
    from daydream.git_ops import GitError
    from daydream.pr_review import PRInfo, _resolve_pr, post_diagram_artifact
    from daydream.runner import _write_findings_for_parsed

    diagrams: dict[str, Any] = deep_state.diagrams or {}
    payload: dict[str, Any] = diagrams.get("payload") or {}

    if ctx.config.findings_out is not None:
        from daydream.pr_review import resolve_review_renderers
        from daydream.pr_run_info import LiveRunInfoSource, render_live_run_info

        run_info = render_live_run_info(LiveRunInfoSource(get_current_recorder(), ctx.artifacts))
        if run_info.diagnostic is not None:
            print_warning(console, run_info.diagnostic)
        # The artifact declares the commit this run analysed, so its identity is
        # the one captured at run start -- never a fresh lookup, which would
        # relabel an analysis of one checkout with a later PR head.
        pr = ctx.data.get("analyzed_pr")
        if not isinstance(pr, PRInfo):
            print_error(
                console,
                "Findings Artifact",
                "no captured PR identity for --findings-out — the artifact must "
                "declare the commit it analysed; re-run the diagram flow so the "
                "PR is captured at run start",
            )
            return Stop(1)
        # No findings or mermaid here: Phase B re-renders mermaid from the grounded specs.
        return Stop(
            _write_findings_for_parsed(
                ctx.work.repo, ctx.config, [], kind="diagram", diagrams=payload,
                auth=ctx.github_execution.auth, run_info=run_info.markdown,
                renderers=resolve_review_renderers(ctx.registry), captured_pr=pr,
            )
        )

    try:
        pr = _resolve_pr(
            ctx.work.repo, console, ctx.config.pr_number, auth=ctx.github_execution.auth
        )
    except GitError as exc:
        print_error(console, "Diagram PR Lookup Failed", str(exc))
        return Stop(1)
    if pr is None:
        print_error(
            console,
            "Diagram Comment",
            "no PR resolvable for --diagram-only (pass --pr-number or open a PR "
            "for this branch)",
        )
        return Stop(1)
    return Stop(post_diagram_artifact(
        payload, pr, ctx.work.repo, console=console,
        bot_login=os.environ.get("DAYDREAM_BOT_HANDLE") or None, auth=ctx.github_execution.auth,
    ))

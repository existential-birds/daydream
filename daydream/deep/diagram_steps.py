"""Grounded diagram authoring, repair, report application, and publication."""

from __future__ import annotations

import os
from dataclasses import asdict
from typing import TYPE_CHECKING, Any

import anyio

from daydream import clock
from daydream.agent import console, run_agent, stop_of
from daydream.artifacts.session import artifact_dir_for
from daydream.backends import effective_fanout_concurrency
from daydream.config import DEFAULT_WALL_BUDGET_S, DIAGRAM_KINDS
from daydream.deep.artifacts import DeepArtifact
from daydream.deep.detection import detect_stacks
from daydream.deep.diagram_grounding import RepoSymbols, ground_flowchart, ground_sequence
from daydream.deep.diagram_prompts import (
    build_diagram_repair_prompt,
    build_flowchart_prompt,
    build_sequence_diagram_prompt,
)
from daydream.deep.diagram_render import render_diagram_blocks, render_flowchart_mermaid, render_sequence_mermaid
from daydream.deep.diagram_schema import (
    FLOWCHART_SPEC_SCHEMA,
    SEQUENCE_SPEC_SCHEMA,
    coerce_flowchart_spec,
    coerce_sequence_spec,
)
from daydream.deep.diagram_trigger import Eligibility, decide_eligibility
from daydream.deep.diagram_types import DiagramResult, DiagramThresholds
from daydream.deep.review_state import DeepRun
from daydream.evidence.lifecycle import dispatch_scope, maybe_fork, partial_or_failed_terminal, phase_scope
from daydream.evidence.models import DaydreamPhase, LifecycleReasonCode, LifecycleStatus
from daydream.evidence.recorder import get_current_recorder
from daydream.git.models import GitError
from daydream.git.repo import GitRepo
from daydream.json_utils import atomic_write_bytes, atomic_write_json
from daydream.prompt_budget import (
    SANCTIONED_EXACT_INPUT_AGGREGATE_MAX_BYTES,
    SANCTIONED_EXACT_INPUT_FILE_MAX_BYTES,
    SANCTIONED_INLINE_INPUT_AGGREGATE_MAX_BYTES,
    PreparedSanctionedInputs,
    SanctionedInputTransport,
    SanctionedInputUnavailable,
    fits_inline_diff_budget,
    prepare_sanctioned_inputs,
    sanctioned_transport_for,
)
from daydream.review_budget import BudgetLedger, StopRecord, review_deadline
from daydream.run_session import Stop
from daydream.run_spec import DiagramOnlyMode
from daydream.ui import print_error, print_info, print_warning

if TYPE_CHECKING:
    from pathlib import Path

    from daydream.evidence.lifecycle import DispatchHandle, PhaseScopeHandle
    from daydream.evidence.recorder import EvidenceRecorder


def _head_paths(repo: Path) -> list[str]:
    """Paths in HEAD as Git spells them; an unreadable tree contributes none."""
    try:
        return GitRepo(repo).tree_paths("HEAD")
    except GitError:
        return []


def _resolved_diagram_mode(ctx: DeepRun) -> str:
    """Resolve CLI > file > off; diagram-only selects its kind (``auto`` by default) over a file off switch."""
    mode = ctx.session.spec.mode
    if isinstance(mode, DiagramOnlyMode):
        return mode.kind
    cli = ctx.session.spec.review.diagram
    return cli if cli is not None else ctx.session.repo.diagram.mode or "off"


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


def _diagram_author_prompt(
    ctx: DeepRun,
    kind: str,
    eligibility: Eligibility,
    transport: SanctionedInputTransport,
) -> str:
    """Build a diagram prompt using the resolved sanctioned-input transport.

    INLINE prompts carry the diff and emit no private artifact pointers; EXACT_PATHS
    keeps pointers.
    """
    builder = build_sequence_diagram_prompt if kind == "sequence" else build_flowchart_prompt
    kind_kwargs = (
        {"files_by_module": _files_by_module(eligibility), "schema": SEQUENCE_SPEC_SCHEMA}
        if kind == "sequence"
        else {
            "candidate_roots": [asdict(root) for root in eligibility.candidate_roots],
            "forced": eligibility.flowchart.rule == "forced",
            "schema": FLOWCHART_SPEC_SCHEMA,
        }
    )
    return str(builder(
        diff_path=ctx.input.diff_path,
        inline_diff=ctx.input.snapshot_diff,
        cwd=ctx.session.work.repo,
        clone_mode=transport is SanctionedInputTransport.INLINE,
        **kind_kwargs,
    ))


def _select_advisory_inputs(
    ctx: DeepRun, transport: SanctionedInputTransport,
) -> tuple[dict[str, Path], dict[str, Any]]:
    """Admit the private diagram inputs whole, omitting missing or over-limit files, with the omission evidence.

    Only pointer transports can carry the host-private hunk index. A disposable clone can
    read neither host artifact; the prompt inlines the diff itself when it fits the budget,
    so neither is a candidate on INLINE.
    """
    diff_path, diff = ctx.input.diff_path, ctx.input.snapshot_diff
    candidates: dict[str, Path] = {}
    if transport is SanctionedInputTransport.EXACT_PATHS:
        candidates["hunk-index"] = diff_path.parent / "hunk-index.json"
        if not diff or not fits_inline_diff_budget(diff):
            candidates["diff"] = diff_path
    admitted: dict[str, tuple[Path, int]] = {}
    omitted: list[dict[str, Any]] = []
    for label, path in candidates.items():
        try:
            size = path.lstat().st_size
        except OSError:
            omitted.append({"label": label, "bytes": 0, "reason": "unavailable"})
            continue
        if size > SANCTIONED_EXACT_INPUT_FILE_MAX_BYTES:
            omitted.append({"label": label, "bytes": size, "reason": "exceeds-file-limit"})
        else:
            admitted[label] = (path, size)
    inline = transport is SanctionedInputTransport.INLINE
    return {label: path for label, (path, _) in admitted.items()}, {
        "transport": transport.value,
        "allowance_bytes": SANCTIONED_INLINE_INPUT_AGGREGATE_MAX_BYTES if inline
        else SANCTIONED_EXACT_INPUT_AGGREGATE_MAX_BYTES,
        "admitted_bytes": sum(size for _, size in admitted.values()),
        "admitted": [{"label": label, "bytes": size} for label, (_, size) in admitted.items()],
        "omitted": omitted,
    }


async def _diagram_turn(
    ctx: DeepRun,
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
            outcome = await run_agent(
                backend, ctx.session.work.repo, prompt,
                phase=DaydreamPhase.DIAGRAM,
                output_schema=schema,
                continuation=continuation,
                read_only=True,
                budget=BudgetLedger("diagram", wall_s=DEFAULT_WALL_BUDGET_S, deadline=deadline),
                sanctioned_inputs=sanctioned_inputs,
            )
            output, token, budget_reason = outcome.output, outcome.continuation, stop_of(outcome)
    except SanctionedInputUnavailable:
        raise
    except Exception as exc:  # noqa: BLE001 -- the kind still fails, keep both facts
        return _failed_kind_result(exc, advisory)
    return output, token, budget_reason


async def _run_diagram_kind(
    ctx: DeepRun,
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
    schema = SEQUENCE_SPEC_SCHEMA if kind == "sequence" else FLOWCHART_SPEC_SCHEMA
    # Paths of the captured change (its hunk index) and the checked-out tree, as Git spells them.
    observed_paths = {*hunk_ranges, *_head_paths(ctx.session.work.repo)}

    def _ground(spec: dict[str, Any]) -> Any:
        if kind == "sequence":
            report = ground_sequence(
                spec,
                repo_root=ctx.session.work.repo,
                hunk_ranges=hunk_ranges,
                symbols=symbols,
                observed_paths=observed_paths,
            )
        else:
            report = ground_flowchart(
                spec,
                repo_root=ctx.session.work.repo,
                hunk_ranges=hunk_ranges,
                candidate_roots=eligibility.candidate_roots,
                symbols=symbols,
                observed_paths=observed_paths,
            )
        return report

    coerce = coerce_sequence_spec if kind == "sequence" else coerce_flowchart_spec

    # Bound before the guard: the repair turn and every failure path read both.
    advisory: dict[str, Any] | None = None
    sanctioned_inputs: PreparedSanctionedInputs | None = None

    try:
        transport = sanctioned_transport_for(backend, read_only=True)
        if ctx.session.artifacts is not None:
            admitted, advisory = _select_advisory_inputs(ctx, transport)
            sanctioned_inputs = prepare_sanctioned_inputs(
                backend, ctx.session.work.repo, {label: path for label, path in admitted.items() if path.is_file()},
                read_only=True,
            )
        # The prompt is shaped and rendered to its final, private-path-free form
        # here, so the bytes this call site decides on are the bytes the backend
        # receives; run_agent re-applies the renderer idempotently for revalidation.
        prompt = _diagram_author_prompt(ctx, kind, eligibility, transport)
        if sanctioned_inputs is not None:
            prompt = sanctioned_inputs.render_prompt(prompt)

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


async def _step_diagram(ctx: DeepRun) -> Stop | None:
    """Persist eligibility and results even when no kind qualifies.

    Kind failures warn and leave reviews running. Diagram-only failures return 1
    after writing the artifact. Only private diagram artifacts are generated here.
    """
    async with phase_scope(DaydreamPhase.DIAGRAM, stage="diagram") as phase:
        return await _run_diagram_step(ctx, phase=phase)


def _prepare_diagram_inputs(ctx: DeepRun) -> tuple[Eligibility, dict[str, list[tuple[int, int]]]]:
    """Decide eligibility and the head-side hunk ranges without constructing any model backend.

    Empty diagram service roots fall back to Improve's list, then layout inference.
    """
    config = ctx.session.repo.diagram
    target_dir = ctx.session.work.repo

    from daydream.diff_parser import load_hunk_ranges
    from daydream.services import enumerate_services

    changed_files = sorted(str(path) for path in ctx.input.changed_files)
    hunk_ranges = load_hunk_ranges(artifact_dir_for(
        target_dir, session=ctx.session.artifacts, allow_standalone=ctx.session.allow_standalone_artifacts))
    eligibility = decide_eligibility(
        repo_root=target_dir,
        changed_files=changed_files,
        hunk_ranges=hunk_ranges,
        stacks=detect_stacks(changed_files, target_dir=target_dir),
        services=enumerate_services(target_dir, config.service_roots or ctx.session.repo.improve.service_roots),
        import_graph=ctx.input.graph.edges,
        thresholds=DiagramThresholds(min_code_files=config.min_code_files, min_modules=config.min_modules,
                                     min_branch_points=config.min_branch_points),
        force=_resolved_diagram_mode(ctx),
    )
    return eligibility, hunk_ranges


async def _run_diagram_step(ctx: DeepRun, *, phase: "PhaseScopeHandle") -> Stop | None:
    """Run the durable diagram step inside its identified phase scope."""
    eligibility, hunk_ranges = _prepare_diagram_inputs(ctx)
    mode = ctx.input.mode
    target_dir = ctx.session.work.repo

    from daydream.system1_clients import resolve_system1_client

    if eligibility.force == "auto" and eligibility.eligible_kinds() and (s1_client := resolve_system1_client()):
        from daydream.review_system1 import apply_system1_diagram_gate

        eligibility = await apply_system1_diagram_gate(
            eligibility,
            client=s1_client,
            diff_text=ctx.input.snapshot_diff,
            import_graph=ctx.input.graph.edges,
            session_id=ctx.session.work.run_id,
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
        backend = ctx.session.backend_for("diagram")
        recorder = get_current_recorder()
        # One shared definition index: both kinds cite the same handful of
        # files, and every method on it is synchronous, so the two sibling
        # tasks cannot interleave inside one lookup.
        symbols = RepoSymbols(target_dir)
        limiter = anyio.CapacityLimiter(effective_fanout_concurrency(2, backend))
        deadline = review_deadline(discovery=False)
        profile = ctx.session.profile
        if deadline is not None and profile.source_kind == "default":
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


def _persist_diagrams(ctx: DeepRun, payload: dict[str, Any]) -> None:
    """Write generation's private artifacts and state, never either shared report."""
    ordered = payload["results"]
    blocks = render_diagram_blocks(ordered)
    atomic_write_json(DeepArtifact.DIAGRAM.at(ctx.input.dd), payload)
    atomic_write_bytes(DeepArtifact.DIAGRAM_MARKDOWN.at(ctx.input.dd), (f"{blocks}\n" if blocks else "").encode())
    ctx.review.diagrams = {"blocks": blocks, "payload": _diagram_payload_without_mermaid(payload)}


async def _step_post_diagram(ctx: DeepRun) -> Stop:
    """Emit diagram-only findings for Phase B or post the standalone comment here.

    An unresolved PR or failed POST returns 1 because the comment is the deliverable.
    """
    from daydream.deep.review_terminal import review_git, write_findings_for
    from daydream.git.github import GitHubClient
    from daydream.review_publish.models import live_usage, render_run_info
    from daydream.review_publish.placement import find_open_pr, find_pr_by_number
    from daydream.reviews.diagrams import post_diagram_artifact

    diagrams: dict[str, Any] = ctx.review.diagrams or {}
    payload: dict[str, Any] = diagrams.get("payload") or {}

    out = ctx.input.findings_out
    if out is not None:
        # The artifact declares the commit this run analysed, so its identity is
        # the one captured at run start -- never a fresh lookup, which would
        # relabel an analysis of one checkout with a later PR head.
        pr = ctx.input.analyzed_pr
        if pr is None:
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
            write_findings_for(review_git(ctx.session.work), out, [], kind="diagram", diagrams=payload,
                               run_info=render_run_info(live_usage()), captured_pr=pr)
        )

    client, number = GitHubClient(ctx.session.github.auth), ctx.session.target.pr_number
    try:
        pr = (find_pr_by_number(ctx.session.work.repo, number, client=client) if number is not None
              else find_open_pr(ctx.session.work.repo, client=client))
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
        payload, pr, ctx.session.work.repo, console=console,
        bot_login=os.environ.get("DAYDREAM_BOT_HANDLE") or None, auth=ctx.session.github.auth,
    ))

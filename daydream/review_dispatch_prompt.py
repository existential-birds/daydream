"""Committed-review first-message prompt assembly for multi-turn and one-shot dispatches."""

from __future__ import annotations

import time
from typing import TYPE_CHECKING

import anyio

from daydream.committed_review_model import AssignedRef, AttemptRecord, Claim, Settings, section
from daydream.committed_review_prompts import (
    HISTORICAL_PREVIEW_LABEL,
    DispatchPromptOptions,
    OperatorInstructions,
    build_dispatch_instructions,
    instruction_json,
)
from daydream.evidence.recorder import get_current_recorder
from daydream.first_message_context import historical_context_preview, preinlined_claim_blocks, supplied_target_context
from daydream.observability.spans import record_stop
from daydream.review_budget import BudgetLedger, ReasonCode, StopRecord
from daydream.review_capacity import (
    MIN_WORK_CALLS,
    capacity_stopped,
    emit_schedule_event,
    remaining_calls,
    round_seconds,
)
from daydream.review_precompiled import PRECOMPILED_CONTEXT_LABEL, VerifiedPrecompiledContext, render_precompiled_blocks
from daydream.review_telemetry import pre_agent_stop
from daydream.target_context import CALLER_SCAN_WALL_BUDGET_S

if TYPE_CHECKING:
    from collections.abc import Callable, Mapping, Sequence

    from pydantic import JsonValue

    from daydream.backends.openai_compat import OneShotConfig
    from daydream.host_tool_state import JsonObject
    from daydream.host_tools import HostToolBinding
    from daydream.review_admission import Attempt
    from daydream.review_capacity import DispatchSpec, PriorityBatch
    from daydream.review_engine import Review
    from daydream.review_system1_hooks import System1Hooks
    from daydream.system1_triage import CoupledBatchPair

VIRTUAL_WORKSPACE_ROOT = "/workspace"

_ASSIGNMENT_PROFILE_KEYS = (
    "profile_name", "profile_digest", "profile_source", "permissions", "limits",
    "navigation", "assignment_policy", "historical_context", "operator_instructions", "repository_rules",
)


def is_incremental(attempt: Attempt, *, supply: bool) -> bool:
    """Whether an attempt exposes incremental ``review_admit`` rather than a single final submission."""
    return not supply or len(attempt.claims if attempt.kind == "challenge" else attempt.targets) > 16


def supports_one_shot(cfg: OneShotConfig, attempt: Attempt, *, supply: bool) -> bool:
    """Cheap pre-check before pre-inlining whether *attempt* can enter one-shot dispatch."""
    return (not is_incremental(attempt, supply=supply)
            and ((attempt.kind == "discovery" and cfg.discovery)
                 or (attempt.kind == "challenge" and cfg.challenge and bool(attempt.claims))))


def host_stop(review: Review, kind: str, stop: StopRecord) -> None:
    """Record a host-level refusal stop on the trace and review log."""
    record_stop(stop)
    review.host_stop(kind, stop)


def cross_exhausted(review: Review, inv: BudgetLedger, *, overlap: bool) -> bool:
    """Refuse fallback cross assignment and return True when *inv* cannot fund cross work."""
    if (code := exhausted_code(inv)) is None:
        return False
    if not overlap:
        host_stop(review, "cross_assignment", inv.carve("committed:cross_assignment").stop(code))
    return True


def inputs_diff_by_file(review: Review) -> dict[str, str]:
    """Concatenate captured diffs per file for *review*'s planned targets."""
    by_file: dict[str, str] = {}
    for target in review.inputs.targets:
        by_file[target.file] = by_file.get(target.file, "") + review.inputs.diffs[target.target_id]
    return by_file


def recovery_groups(review: Review, system1: System1Hooks, unsupplied: set[str]) -> list[tuple[list[str], bool]]:
    """Build ``(targets, supply)`` overlap-recovery batches for undecided targets."""
    latest = {t: a for a in review.attempts.values() if a.attempt_id in review.closed_attempts
              and a.kind in {"discovery", "follow_up"} for t in a.targets}
    cap_solo = {t for t, a in latest.items() if len(a.targets) == 1 and capacity_stopped(review, a.attempt_id)}
    left = [t for t in review.undecided() if not (t in unsupplied and t in cap_solo)]
    sup = system1.order_batches(review.inputs.batches([t for t in left if t not in cap_solo], system1.import_graph),
                                review)
    return [*((batch, True) for batch in sup),
            *(([t], False) for t in system1.order([t for t in left if t in cap_solo], review))]


def exhausted_code(ledger: BudgetLedger, *, limit: int | None = None) -> ReasonCode | None:
    """Return wall or tool-budget exhaustion when *ledger* cannot fund another attempt."""
    return ledger.refusal_code(ledger.remaining_tool_calls, limit=limit)


def exhausted_stop(budget: BudgetLedger) -> StopRecord | None:
    """Record and return a stop when *budget* cannot fund another attempt, else None."""
    if (code := exhausted_code(budget)) is None:
        return None
    record_stop(stop := budget.stop(code))
    return stop


def refuse_unstarted(review: Review, attempt_id: str, budget: BudgetLedger, code: ReasonCode,
                     *, route: str | None = None) -> None:
    """Record an unstarted refusal stop on the active trace and close/finish *attempt_id*."""
    record_stop(stop := budget.stop(code))
    review.close(attempt_id)
    review.finish(attempt_id, stop, settled=False, allocation=budget.limit, route=route)


def skip_batch_slot(batch: PriorityBatch) -> None:
    """Release one skipped pre-reserved lane slot on *batch* so lower priority lanes never block."""
    if batch._unentered > 0:  # noqa: SLF001 -- release one skipped pre-reserved lane slot
        batch._unentered -= 1  # noqa: SLF001
        batch._gate._release_waiting(batch._priority, 1)  # noqa: SLF001


def finish_unlogged(review: Review, attempt_id: str, dispatch: DispatchSpec, exc: BaseException,
                    *, route: str | None = None) -> None:
    """Record a pre-agent stop on *attempt_id* if *exc* escaped before any ``AttemptRecord`` was logged."""
    if not any(isinstance(e, AttemptRecord) and e.attempt_id == attempt_id for e in review.log):
        attempt = review.attempts[attempt_id]
        budget = dispatch.budget or dispatch.parent.carve(f"committed:{attempt.kind}", limit=dispatch.allocation)
        stop = pre_agent_stop(budget, exc, entered=budget.stopped is not None)
        review.close(attempt_id)
        review.finish(attempt_id, stop, settled=False, allocation=budget.limit, route=route)


def refuse_if_expired(review: Review, attempt_id: str, dispatch: DispatchSpec,
                      *, route: str | None = None, on_skip: Callable[[], None] | None = None) -> bool:
    """Refuse *attempt_id* without starting work if its ledger is wall- or tool-exhausted."""
    limit = None if dispatch.budget is not None else dispatch.allocation
    if (code := exhausted_code(dispatch.budget or dispatch.parent, limit=limit)) is None:
        return False
    attempt = review.attempts[attempt_id]
    budget = dispatch.budget or dispatch.parent.carve(f"committed:{attempt.kind}", limit=dispatch.allocation)
    refuse_unstarted(review, attempt_id, budget, code, route=route)
    if on_skip is not None:
        on_skip()
    return True


def multi_budget(attempt: Attempt, route: str, dispatch: DispatchSpec, system1: System1Hooks) -> BudgetLedger:
    """Return or carve the dispatch ledger for a multi-turn attempt."""
    if (budget := dispatch.budget) is not None:
        if route == "challenge_fast":
            budget.cap_remaining(system1.fast_challenge_allocation(remaining_calls(budget), MIN_WORK_CALLS))
        return budget
    base_alloc = remaining_calls(dispatch.parent) if dispatch.allocation is None else dispatch.allocation
    limit = system1.fast_challenge_allocation(base_alloc, MIN_WORK_CALLS) if route == "challenge_fast" else (
        dispatch.allocation)
    return dispatch.parent.carve(f"committed:{attempt.kind}", limit=limit)


def announce_dispatch(attempt: Attempt, route: str, budget: BudgetLedger, dispatch: DispatchSpec,
                      *, queue_wait_ns: int) -> bool:
    """Emit ``work_dispatch``; ``review_admit`` is exposed when one batch may not hold the work."""
    incremental, recorder = is_incremental(attempt, supply=dispatch.supply), get_current_recorder()
    if recorder is not None:
        # Host callbacks run outside the attempt's task context, so they read this captured recorder.
        attempt.origin = lambda: (recorder.trajectory_id, recorder.active_invocation_id)
    emit_schedule_event(recorder, attempt.kind, "work_dispatch", {
        "attempt_id": attempt.attempt_id, "kind": attempt.kind, "route": route,
        "trajectory_id": None if recorder is None else recorder.trajectory_id, "allocation": budget.limit,
        "wall_remaining_s": round_seconds(budget.remaining_s()), "queue_wait_ns": queue_wait_ns,
        "incremental_admission": incremental,
        **({} if dispatch.assignment_id is None else {"assignment_id": dispatch.assignment_id})})
    return incremental


def phase_stop(stop: StopRecord | None, budget: BudgetLedger, *, accepted: bool, ok: bool) -> StopRecord | None:
    """Resolve the stop record for a completed phase invocation."""
    if stop is not None or (accepted and ok):
        return stop
    return budget.stop(ReasonCode.MISSING_OUTPUT if not accepted else ReasonCode.BACKEND_FAILURE)


def open_multi_binding(
    review: Review, attempt_id: str, budget: BudgetLedger, dispatch: DispatchSpec, token: str, *, incremental: bool,
) -> tuple[HostToolBinding, JsonObject]:
    """Open *attempt_id* with *budget* and wire its ``retry_context`` token prompt."""
    binding, schema = review.open(attempt_id, budget=budget, reserves=dispatch.reserves, incremental=incremental)
    binding.retry_context = lambda: (f"\n{token} Admitted by earlier attempts of this work: "
                                     f"{instruction_json(review.admitted(attempt_id))}\n")
    return binding, schema


def settle_attempt(review: Review, attempt_id: str, budget: BudgetLedger, stop: StopRecord | None,
                   *, settled: bool, route: str | None) -> None:
    """Close authority before recording; unsettled or uncleaned native work is a backend failure."""
    review.close(attempt_id)
    binding = review.attempts[attempt_id].binding
    cleaned = binding is not None and binding.cleanup_complete
    if stop is None and not (settled and cleaned):
        stop = budget.stop(ReasonCode.BACKEND_FAILURE)
    review.finish(attempt_id, stop, settled=settled, allocation=budget.limit, route=route)


def _append_precompiled_blocks(
    blocks: list[tuple[str, JsonValue, str]],
    verified: VerifiedPrecompiledContext | None,
    targets: Sequence[str],
    supplied: Sequence[tuple[JsonObject, str]],
) -> None:
    """Append deduplicated, byte-budgeted precompiled blocks beside supplied target or claim context."""
    if verified is None or not verified.blocks:
        return
    already_supplied: set[tuple[str, str, int, int]] = set()
    for meta, _ in supplied:
        sr, path, side = meta.get("source_range"), meta.get("path"), meta.get("side")
        if (isinstance(sr, dict) and isinstance(path, str) and isinstance(side, str)
                and isinstance(start := sr.get("start"), int) and isinstance(end := sr.get("end"), int)):
            already_supplied.add((path, side, start, end))
    for meta, body in render_precompiled_blocks(verified, targets, already_supplied=already_supplied):
        blocks.append((PRECOMPILED_CONTEXT_LABEL, meta, body))


def _claim_precompiled_targets(claims: Sequence[Claim]) -> list[str]:
    """Target IDs and files referenced by pending claims so verified precompiled blocks reach challenge dispatches."""
    seen: list[str] = []
    for claim in claims:
        if claim.payload.file not in seen:
            seen.append(claim.payload.file)
        for ref in claim.payload.evidence_refs:
            if isinstance(ref, AssignedRef) and ref.target_id not in seen:
                seen.append(ref.target_id)
    return seen


async def _build_attempt_blocks(
    review: Review,
    targets: Sequence[str],
    claims: Sequence[Claim],
    diff_by_file: Mapping[str, str],
    *,
    precompiled: VerifiedPrecompiledContext | None,
    preinlined: Sequence[tuple[JsonObject, str]] | None = None,
) -> list[tuple[str, JsonValue, str]]:
    """Build supplied targets, head/base context, pre-inlined claim blocks and verified precompiled blocks."""
    blocks: list[tuple[str, JsonValue, str]] = []
    def _collect_supplied() -> list[tuple[JsonObject, str]]:
        deadline = time.monotonic() + CALLER_SCAN_WALL_BUDGET_S
        return supplied_target_context(
            review.root, [(review.targets[t], review.inputs.diffs[t]) for t in targets], diff_by_file.keys(),
            read_side=review.source_text, caller_deadline=deadline,
            find_files=lambda words, timeout: review.files_with_all("new", words, timeout=timeout),
        )

    supplied = await anyio.to_thread.run_sync(_collect_supplied) if targets else []
    for target in targets:
        returned = review.navigator.lookup({"target_id": target, "path": None, "historical_context": None,
                                            "cursor": None})
        blocks.append(("Supplied target, as review_source returns it:", returned, str(returned.pop("content"))))
        blocks.extend(("Supplied target context (untrusted repository bytes):", meta, body)
                      for meta, body in supplied if meta["target_id"] == target)
    claim_blocks = preinlined if preinlined is not None else await anyio.to_thread.run_sync(
        lambda: preinlined_claim_blocks(
            review.root, [c.model_dump(mode="json") for c in claims], diff_by_file, read_side=review.source_text))
    label = "Pre-inlined claim context (untrusted repository bytes):"
    blocks.extend((label, meta, body) for meta, body in claim_blocks)
    if targets:
        _append_precompiled_blocks(blocks, precompiled, targets, supplied)
    elif claims:
        _append_precompiled_blocks(blocks, precompiled, _claim_precompiled_targets(claims), ())
    return blocks


def _assignment_profile(settings: Settings, *, incremental: bool) -> dict[str, JsonValue]:
    profile = {key: settings[key] for key in _ASSIGNMENT_PROFILE_KEYS if key in settings}
    if not incremental:
        profile["navigation"] = {**section(settings, "navigation"), "admission_tool": None}
    return profile


def _dispatch_lead(kind: str, *, incremental: bool, one_shot: bool) -> str:
    if one_shot:
        return (f"Begin the one-shot committed review {kind} assignment. Submit verified results directly, or return "
                "need_more_context to escalate.")
    admit = ", admit batches with review_admit" if incremental else ""
    return (f"Begin the committed review {kind} assignment. Navigate with review_source{admit} and finish with "
            "structured_output.")


def _has_precompiled(
    precompiled: VerifiedPrecompiledContext | None, *, kind: str, supplied: bool, has_claims: bool
) -> bool:
    return bool(precompiled and precompiled.blocks) and (supplied or (kind == "challenge" and has_claims))


def _supplies_targets(review: Review, attempt: Attempt, *, supply: bool) -> bool:
    if not supply:
        return False
    if attempt.kind in {"discovery", "follow_up"}:
        return True
    return (attempt.kind == "cross_assignment" and bool(attempt.targets)
            and review.inputs.fits_inline_batch(attempt.targets, by_id=review.targets))


async def compose_first_message(  # noqa: PLR0913 -- carries immutable dispatch inputs once
    review: Review, settings: Settings, system1: System1Hooks, attempt: Attempt, token: str,
    diff_by_file: Mapping[str, str], *, supply: bool, incremental: bool, one_shot: bool = False,
    precompiled: VerifiedPrecompiledContext | None = None, operator: OperatorInstructions | None = None,
    preinlined: Sequence[tuple[JsonObject, str]] | None = None, captured_root: str = VIRTUAL_WORKSPACE_ROOT,
    cross_pairs: Sequence[CoupledBatchPair] = (),
) -> tuple[str, str]:
    """Compose constant standing instructions and the token-framed first user message for one dispatch."""
    kind, supplied = attempt.kind, _supplies_targets(review, attempt, supply=supply)
    context = review.context(attempt.attempt_id)
    hints, pairs = system1.advisory(attempt)
    if kind == "cross_assignment" and not pairs and cross_pairs:
        pairs = cross_pairs
        hints = {**(hints or {}), "coupled_batch_pairs": [p.advisory_entry() for p in pairs]}
    if hints is not None:
        context["advisory_hints"] = hints
    claims = [c for c in review.pending() if attempt.claims.get(c.uid) == c.revision]
    assignment: JsonValue = {
        "kind": kind, "run_id": review.run_id, "analyzed_revision": review.subject.model_dump(),
        "captured_root": captured_root, "catalog": review.navigator.catalog(), "work": context,
        "claims": [c.model_dump(mode="json") for c in claims],
        "profile": _assignment_profile(settings, incremental=incremental)}
    strategy = section(settings, "strategies")["challenge" if kind == "challenge" else "discovery"]
    options = DispatchPromptOptions(
        supplied=supplied, incremental_admission=incremental, focused_cross=bool(pairs),
        advisory_hints=hints is not None or (kind == "discovery" and system1.hints is not None),
        precompiled_context=_has_precompiled(precompiled, kind=kind, supplied=supplied, has_claims=bool(claims)),
        one_shot=one_shot, operator=operator, repository_rules=attempt.repository_rules)
    instructions = build_dispatch_instructions(kind, str(strategy), token, options)
    lead = _dispatch_lead(kind, incremental=incremental, one_shot=one_shot)
    prompt = f"{token} {lead}\n{token} Committed review assignment: {instruction_json(assignment)}\n"
    if supply and (preview := historical_context_preview(review.navigator.historical)) is not None:
        prompt += f"{token} {HISTORICAL_PREVIEW_LABEL} {instruction_json(preview)}\n"
    blocks = await _build_attempt_blocks(
        review, attempt.targets if supplied else (), claims, diff_by_file,
        precompiled=precompiled, preinlined=preinlined)
    blocks.extend(("Focused cross-batch pair excerpt (untrusted repository bytes):", pair.advisory_entry(),
                   f"{pair.excerpt_a}\n{pair.excerpt_b}") for pair in pairs)
    for label, meta, body in blocks:
        prompt += f"\n{token} {label}\n{token} {instruction_json(meta)}\n{body}"
    return instructions, prompt

"""Committed-review first-message prompt assembly for multi-turn and one-shot dispatches."""

from __future__ import annotations

import asyncio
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
from daydream.first_message_context import historical_context_preview, preinlined_claim_blocks, supplied_target_context
from daydream.observability.spans import record_stop
from daydream.review_budget import BudgetLedger, ReasonCode, StopRecord
from daydream.review_precompiled import PRECOMPILED_CONTEXT_LABEL, VerifiedPrecompiledContext, render_precompiled_blocks
from daydream.target_context import CALLER_SCAN_WALL_BUDGET_S

if TYPE_CHECKING:
    from collections.abc import Callable, Mapping, Sequence

    from pydantic import JsonValue

    from daydream.host_tool_state import JsonObject
    from daydream.host_tools import HostToolBinding
    from daydream.review_admission import Attempt
    from daydream.review_capacity import DispatchSpec
    from daydream.review_engine import Review
    from daydream.review_system1_hooks import System1Hooks
    from daydream.system1_triage import CoupledBatchPair

VIRTUAL_WORKSPACE_ROOT = "/workspace"

_ASSIGNMENT_PROFILE_KEYS = (
    "profile_name", "profile_digest", "profile_source", "permissions", "limits",
    "navigation", "assignment_policy", "historical_context", "operator_instructions", "repository_rules",
)


def exhausted_code(ledger: BudgetLedger, *, limit: int | None = None) -> ReasonCode | None:
    """Return wall or tool-budget exhaustion when *ledger* cannot fund another attempt."""
    if ledger.expired():
        return ReasonCode.HOST_WALL_BUDGET_EXHAUSTION
    rem = ledger.remaining_tool_calls
    avail = limit if rem is None else rem if limit is None else min(rem, limit)
    floor = max(1, ledger.start_floor)
    return ReasonCode.HOST_TOOL_BUDGET_EXHAUSTION if avail is not None and avail < floor else None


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


def open_multi_binding(
    review: Review, attempt_id: str, budget: BudgetLedger, dispatch: DispatchSpec, token: str, *, incremental: bool,
) -> tuple[HostToolBinding, JsonObject]:
    """Open *attempt_id* with *budget* and wire its retry_context token prompt."""
    binding, schema = review.open(attempt_id, budget=budget, reserves=dispatch.reserves, incremental=incremental)
    binding.retry_context = lambda: (f"\n{token} Admitted by earlier attempts of this work: "
                                     f"{instruction_json(review.admitted(attempt_id))}\n")
    return binding, schema


def cancel_unlogged(review: Review, attempt_id: str, dispatch: DispatchSpec, *, route: str | None = None) -> None:
    """Record an interruption stop on *attempt_id* if cancellation hit before logging."""
    if not any(isinstance(e, AttemptRecord) and e.attempt_id == attempt_id for e in review.log):
        attempt = review.attempts[attempt_id]
        budget = dispatch.budget or dispatch.parent.carve(f"committed:{attempt.kind}", limit=dispatch.allocation)
        refuse_unstarted(review, attempt_id, budget, ReasonCode.INTERRUPTION, route=route)


def pre_agent_stop(budget: BudgetLedger, exc: BaseException, *, entered: bool) -> StopRecord:
    """Record a stop for *exc* on *budget* and emit ``daydream.stop`` when *entered* is False."""
    stop = budget.stopped or (
        budget.stop(ReasonCode.INTERRUPTION) if isinstance(exc, asyncio.CancelledError) else budget.fail(exc))
    if not entered:
        record_stop(stop)
    return stop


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

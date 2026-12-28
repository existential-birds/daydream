"""Committed-review first-message prompt assembly for multi-turn and one-shot dispatches."""

from __future__ import annotations

import time
from typing import TYPE_CHECKING

import anyio

from daydream.committed_review_model import AssignedRef, Claim, Settings, section
from daydream.committed_review_prompts import (
    AGENTS_FILE_LABEL,
    AGENTS_FILE_MAX_CHARS,
    ANSWERED_FINDINGS_LABEL,
    HISTORICAL_PREVIEW_LABEL,
    DispatchPromptOptions,
    OperatorInstructions,
    build_dispatch_instructions,
    instruction_json,
)
from daydream.first_message_context import historical_context_preview, preinlined_claim_blocks, supplied_target_context
from daydream.review_oneshot import is_one_shot_eligible, preinlined_for_attempt, prompt_within_limit
from daydream.review_precompiled import PRECOMPILED_CONTEXT_LABEL, VerifiedPrecompiledContext, render_precompiled_blocks
from daydream.target_context import CALLER_SCAN_WALL_BUDGET_S

if TYPE_CHECKING:
    from collections.abc import Awaitable, Callable, Mapping, Sequence

    from pydantic import JsonValue

    from daydream.backends.openai_compat import OneShotConfig
    from daydream.host_tool_state import JsonObject
    from daydream.review_admission import Attempt
    from daydream.review_engine import Review
    from daydream.review_prior import AnsweredFindings
    from daydream.review_system1_hooks import System1Hooks
    from daydream.system1_triage import CoupledBatchPair

VIRTUAL_WORKSPACE_ROOT = "/workspace"

_ASSIGNMENT_PROFILE_KEYS = (
    "profile_name", "profile_digest", "profile_source", "permissions", "limits",
    "navigation", "assignment_policy", "historical_context", "operator_instructions", "repository_rules",
)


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


async def collect_supplied_context(
    review: Review, targets: Sequence[str], diff_by_file: Mapping[str, str],
) -> list[tuple[JsonObject, str]]:
    """Collect bounded target context off-loop once for reuse across one-shot gating and multi-turn fallback."""
    if not targets:
        return []
    return await anyio.to_thread.run_sync(lambda: supplied_target_context(
        review.root, [(review.targets[t], review.inputs.diffs[t]) for t in targets], diff_by_file.keys(),
        read_side=review.source_text, caller_deadline=time.monotonic() + CALLER_SCAN_WALL_BUDGET_S,
        find_files=lambda words, timeout: review.files_with_all("new", words, timeout=timeout)))


async def _build_attempt_blocks(  # noqa: PLR0913 -- carries immutable dispatch inputs once
    review: Review, targets: Sequence[str], claims: Sequence[Claim], diff_by_file: Mapping[str, str], *,
    precompiled: VerifiedPrecompiledContext | None, preinlined: Sequence[tuple[JsonObject, str]] | None = None,
    supplied: Sequence[tuple[JsonObject, str]] | None = None,
) -> list[tuple[str, JsonValue, str]]:
    """Build supplied targets, head/base context, pre-inlined claim blocks and verified precompiled blocks."""
    blocks: list[tuple[str, JsonValue, str]] = []
    target_context: Sequence[tuple[JsonObject, str]] = (
        () if not targets else supplied if supplied is not None
        else await collect_supplied_context(review, targets, diff_by_file))
    for target in targets:
        returned = review.navigator.lookup({"target_id": target, "path": None, "historical_context": None,
                                            "cursor": None})
        blocks.append(("Supplied target, as review_source returns it:", returned, str(returned.pop("content"))))
        blocks.extend(("Supplied target context (untrusted repository bytes):", meta, body)
                      for meta, body in target_context if meta["target_id"] == target)
    claim_blocks = preinlined if preinlined is not None else () if not claims else await anyio.to_thread.run_sync(
        lambda: preinlined_claim_blocks(
            review.root, [c.model_dump(mode="json") for c in claims], diff_by_file, read_side=review.source_text))
    label = "Pre-inlined claim context (untrusted repository bytes):"
    blocks.extend((label, meta, body) for meta, body in claim_blocks)
    if targets:
        _append_precompiled_blocks(blocks, precompiled, targets, target_context)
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
    if incremental and kind != "challenge":
        return (f"Begin the committed review {kind} assignment. Navigate with review_source. Do not wait until all "
                "targets are checked before admitting claims: the moment you verify one concrete defect while other "
                "targets or checks remain, call review_admit immediately (targets=[], claims=[...]) alongside your "
                "next read/grep calls so independent challenge overlaps your remaining work; for large assignments "
                "(over 128 targets or 32 KiB of decisions), admit finished target batches with review_admit, and "
                "finish with structured_output for the final target decisions and any final claim.")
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


def _advisory(
    system1: System1Hooks, attempt: Attempt, cross_pairs: Sequence[CoupledBatchPair], scope: Sequence[str],
) -> tuple[dict[str, JsonValue] | None, Sequence[CoupledBatchPair]]:
    """Advisory hints and focused pairs; one of several cross-assignment shares keeps the pairs touching its files."""
    hints, pairs = system1.advisory(attempt)
    if attempt.kind != "cross_assignment" or not (pairs := pairs or cross_pairs):
        return hints, pairs
    kept = [pair for pair in pairs if not scope or not {*pair.files_a, *pair.files_b}.isdisjoint(scope)]
    # Every sibling of a focused round carries the key, so their standing instructions stay identical.
    return {**(hints or {}), "coupled_batch_pairs": [pair.advisory_entry() for pair in kept]}, kept


async def _agents_file_line(review: Review, token: str) -> str:
    text = await anyio.to_thread.run_sync(review.source_text, "old", "AGENTS.md")
    return f"{token} {AGENTS_FILE_LABEL} {instruction_json(text[:AGENTS_FILE_MAX_CHARS])}\n" if text else ""


async def compose_first_message(  # noqa: PLR0913 -- carries immutable dispatch inputs once
    review: Review, settings: Settings, system1: System1Hooks, attempt: Attempt, token: str,
    diff_by_file: Mapping[str, str], *, supply: bool, incremental: bool, one_shot: bool = False,
    precompiled: VerifiedPrecompiledContext | None = None, operator: OperatorInstructions | None = None,
    answered: AnsweredFindings | None = None,
    preinlined: Sequence[tuple[JsonObject, str]] | None = None,
    supplied: Sequence[tuple[JsonObject, str]] | None = None,
    captured_root: str = VIRTUAL_WORKSPACE_ROOT, cross_pairs: Sequence[CoupledBatchPair] = (),
    cross_scope: Sequence[str] = (),
) -> tuple[str, str]:
    """Compose constant standing instructions and the token-framed first user message for one dispatch."""
    kind, supplies = attempt.kind, _supplies_targets(review, attempt, supply=supply)
    context = review.context(attempt.attempt_id)
    hints, pairs = _advisory(system1, attempt, cross_pairs, cross_scope)
    if hints is not None:
        context["advisory_hints"] = hints
    if cross_scope:
        context["cross_scope"] = list(cross_scope)
    claims = [c for c in review.pending() if attempt.claims.get(c.uid) == c.revision]
    assignment: JsonValue = {
        "kind": kind, "run_id": review.run_id, "analyzed_revision": review.subject.model_dump(),
        "captured_root": captured_root, **({} if one_shot else {"catalog": review.navigator.catalog()}),
        "work": context, "claims": [c.model_dump(mode="json") for c in claims],
        "profile": _assignment_profile(settings, incremental=incremental)}
    strategy = section(settings, "strategies")["challenge" if kind == "challenge" else "discovery"]
    options = DispatchPromptOptions(
        supplied=supplies, incremental_admission=incremental, focused_cross="coupled_batch_pairs" in (hints or {}),
        advisory_hints=hints is not None or (kind == "discovery" and system1.hints is not None),
        precompiled_context=_has_precompiled(precompiled, kind=kind, supplied=supplies, has_claims=bool(claims)),
        one_shot=one_shot, operator=operator, repository_rules=attempt.repository_rules,
        answered_findings=answered is not None)
    instructions = build_dispatch_instructions(kind, str(strategy), token, options)
    lead = _dispatch_lead(kind, incremental=incremental, one_shot=one_shot)
    prompt = f"{token} {lead}\n{token} Committed review assignment: {instruction_json(assignment)}\n"
    if supply and (preview := historical_context_preview(review.navigator.historical)) is not None:
        prompt += f"{token} {HISTORICAL_PREVIEW_LABEL} {instruction_json(preview)}\n"
    prompt += await _agents_file_line(review, token)
    if answered is not None:
        prompt += f"{token} {ANSWERED_FINDINGS_LABEL} {answered.json_text}\n"
    blocks = await _build_attempt_blocks(review, attempt.targets if supplies else (), claims, diff_by_file,
                                         precompiled=precompiled, preinlined=preinlined, supplied=supplied)
    blocks.extend(("Focused cross-batch pair excerpt (untrusted repository bytes):", pair.advisory_entry(),
                   f"{pair.excerpt_a}\n{pair.excerpt_b}") for pair in pairs)
    for label, meta, body in blocks:
        prompt += f"\n{token} {label}\n{token} {instruction_json(meta)}\n{body}"
    return instructions, prompt


async def prepare_one_shot_attempt(  # noqa: PLR0913 -- gates one-shot eligibility, size cap, and fallback cache
    config: OneShotConfig, review: Review, attempt: Attempt, diff_by_file: Mapping[str, str], *, supply: bool,
    compose: Callable[[list[tuple[JsonObject, str]] | None, list[tuple[JsonObject, str]] | None],
                      Awaitable[tuple[str, str]]],
    budget_preview: tuple[int | None, bool] = (None, False),
) -> tuple[str, str] | None:
    """Gate one-shot eligibility and composed prompt size, caching pre-computed blocks on fallback."""
    if not is_one_shot_eligible(config, attempt, review, supply=supply, incremental=False, has_omitted_claims=False):
        return None
    preinlined, has_omitted = await preinlined_for_attempt(review, attempt, diff_by_file)
    supplied = (await collect_supplied_context(review, attempt.targets, diff_by_file)
                if not has_omitted and attempt.kind == "discovery" else None)
    if not has_omitted:
        instructions, prompt = await compose(preinlined, supplied)
        if prompt_within_limit(config, instructions, prompt,
                               remaining_calls=budget_preview[0], pooled=budget_preview[1]):
            return instructions, prompt
    if preinlined is not None or supplied is not None:
        attempt.dispatch.cached_blocks = (preinlined, supplied)
    return None

"""Opt-in stateless 1-2 turn one-shot fast path for committed-review discovery and challenge (#2114).

Eligible single-batch discovery and fully pre-inlined challenge dispatches send one stateless
structured-output request first. If Turn 1 returns ``need_more_context(paths, symbols)``, the host
resolves those exact frozen-blob excerpts locally and runs one stateless Turn 2 on the same prefix
before escalating. Any unresolvable or Turn-2 ``need_more_context`` signal, transport/schema failure,
host-tool rejection, or partial submission fails open to ``escalate=True`` with ``stop=None`` and
releases undecided work for multi-turn completion. Budget exhaustion, interruption,
captured-source integrity, and consecutive-rejection failures fail closed.
"""

from __future__ import annotations

import asyncio
import time
from collections import deque
from dataclasses import dataclass, field
from typing import TYPE_CHECKING

import anyio

from daydream.committed_review_model import HostCachedUnchangedDecision, Settings, section
from daydream.context_fulfillment import FULFILL_WALL_BUDGET_S, fulfill_context_need
from daydream.diff_parser import diff_old_paths
from daydream.first_message_context import preinlined_claim_blocks
from daydream.host_tools import HostToolBinding, HostToolFatal
from daydream.repository_paths import path_is_hard_denied
from daydream.review_budget import BudgetLedger, ReasonCode, StopRecord
from daydream.review_precompiled import (
    PrecompiledContextBlock,
    VerifiedPrecompiledContext,
    prepare_precompiled_context,
    validate_precompiled_blocks,
)
from daydream.review_prior import (
    AnsweredFindings,
    PriorReviewDecisions,
    validate_answered_findings,
    validate_prior_decisions,
    verify_prior_decisions,
)
from daydream.review_telemetry import bounded_escalation_reason

if TYPE_CHECKING:
    from collections.abc import Callable, Collection, Mapping, Sequence
    from pathlib import Path

    from daydream.backends.openai_compat import ContextNeed, OneShotConfig, OneShotHttpBackend
    from daydream.host_tool_state import JsonObject
    from daydream.review_admission import Attempt
    from daydream.review_engine import Review
    from daydream.review_result import AnalyzedSubject
    from daydream.review_stage_inputs import StageInputs

__all__ = [
    "OneShotOutcome", "OneShotPool", "PreparedAcceleration", "ReviewAcceleration", "build_context_resolver",
    "claims_all_preinlined", "create_one_shot_backend", "is_one_shot_eligible", "plan_one_shot_fallback",
    "preinlined_for_attempt", "prepare_review_acceleration", "prompt_within_limit", "record_one_shot_settings",
    "remaining_work", "run_one_shot_attempt", "validate_acceleration", "validate_one_shot_config",
]

_HARD_STOP_CODES = frozenset({
    ReasonCode.INTERRUPTION,
    ReasonCode.HOST_WALL_BUDGET_EXHAUSTION,
    ReasonCode.HOST_TOOL_BUDGET_EXHAUSTION,
})
_HARD_FATAL_CODES = frozenset({"deadline_expired", "input_unavailable", "authority_closed", "evidence_incomplete"})


@dataclass(frozen=True)
class ReviewAcceleration:
    """Validated opt-in acceleration inputs and earlier rounds' answered findings (#2114)."""

    precompiled: tuple[PrecompiledContextBlock, ...] = ()
    prior: PriorReviewDecisions | None = None
    one_shot: OneShotConfig | None = None
    answered: AnsweredFindings | None = None


@dataclass(frozen=True)
class PreparedAcceleration:
    """Post-capture verified precompiled context and opt-in one-shot configuration."""

    precompiled: VerifiedPrecompiledContext | None = None
    one_shot: OneShotConfig | None = None


def validate_acceleration(
    precompiled: Sequence[PrecompiledContextBlock] | None, prior: object, one_shot: object, answered: object,
) -> ReviewAcceleration:
    """Validate all opt-in acceleration inputs before source preparation."""
    return ReviewAcceleration(precompiled=validate_precompiled_blocks(precompiled),
                              prior=validate_prior_decisions(prior), one_shot=validate_one_shot_config(one_shot),
                              answered=validate_answered_findings(answered))


def prepare_review_acceleration(  # noqa: PLR0913 -- coordinates frozen precompiled + prior verification once
    acceleration: ReviewAcceleration,
    *,
    inputs: StageInputs,
    profile_digest: str,
    operator_sha256: str | None,
    repository_rules_sha256: str | None = None,
    root: Path,
    subject: AnalyzedSubject,
    worktree_snapshot: str | None,
    already_decided: Collection[str],
    settings: Settings,
    host_blocks: Sequence[PrecompiledContextBlock] = (),
) -> tuple[dict[str, HostCachedUnchangedDecision], PreparedAcceleration]:
    """Verify opt-in prior decisions and precompiled context (host blocks first) against frozen captured blobs."""
    cached: dict[str, HostCachedUnchangedDecision] = {}
    if acceleration.prior is not None:
        verified_prior = verify_prior_decisions(
            acceleration.prior, inputs, profile_digest=profile_digest, operator_sha256=operator_sha256,
            repository_rules_sha256=repository_rules_sha256, root=root,
            subject=subject, worktree_snapshot=worktree_snapshot, already_decided=already_decided,
        )
        cached = verified_prior.admitted
        settings["prior_decisions"] = verified_prior.descriptor
    if acceleration.answered is not None:
        settings["answered_findings"] = acceleration.answered.descriptor
    verified_precompiled: VerifiedPrecompiledContext | None = None
    if host_blocks:
        settings["host_analyzer_diagnostics"] = sum(block.kind == "diagnostic" for block in host_blocks)
    if blocks := (*host_blocks, *acceleration.precompiled):
        verified_precompiled = prepare_precompiled_context(
            blocks, root=root, subject=subject, captured=inputs.captured,
            worktree_snapshot=worktree_snapshot, valid_targets={target.target_id for target in inputs.targets},
        )
        settings["precompiled_context"] = verified_precompiled.descriptor
    return cached, PreparedAcceleration(precompiled=verified_precompiled, one_shot=acceleration.one_shot)


def _extract_claim_pair(entry: object) -> tuple[str, int] | None:
    if isinstance(entry, dict) and isinstance(entry.get("uid"), str) and type(entry.get("revision")) is int:
        return str(entry["uid"]), int(entry["revision"])
    return None


async def preinlined_for_attempt(
    review: Review, attempt: Attempt, diff_by_file: Mapping[str, str],
) -> tuple[list[tuple[JsonObject, str]] | None, bool]:
    """Compute pre-inlined challenge blocks off-loop and report whether any assigned claim was omitted."""
    if attempt.kind != "challenge":
        return None, False
    claims = [c.model_dump(mode="json") for c in review.pending() if attempt.claims.get(c.uid) == c.revision]
    preinlined = await anyio.to_thread.run_sync(
        lambda: preinlined_claim_blocks(review.root, claims, diff_by_file, read_side=review.source_text))
    return preinlined, not claims_all_preinlined(attempt.claims, preinlined)


def claims_all_preinlined(claims: Mapping[str, int], preinlined: Sequence[tuple[JsonObject, str]]) -> bool:
    """True iff every assigned ``(uid, revision)`` has a pre-inlined context block and no omission marker."""
    if not claims:
        return False
    covered: set[tuple[str, int]] = set()
    for meta, _ in preinlined:
        if "omitted_claims" in meta:
            return False
        if (pair := _extract_claim_pair(meta)) is not None:
            covered.add(pair)
        if isinstance(shared := meta.get("shared_with"), list):
            covered.update(pair for item in shared if (pair := _extract_claim_pair(item)) is not None)
    return set(claims.items()) <= covered


@dataclass(frozen=True)
class OneShotOutcome:
    """Result of one stateless one-shot review attempt.

    ``reason`` is ``None`` when settled, the host stop code for a hard stop, or a bounded
    escalation cause (``partial_submission``, a backend-classified reason, or ``other``).
    """

    settled: bool
    escalate: bool
    reason: str | None
    stop: StopRecord | None
    remaining_targets: tuple[str, ...] = ()
    remaining_claims: dict[str, int] = field(default_factory=dict)


def validate_one_shot_config(config: object) -> OneShotConfig | None:
    """Validate an optional one-shot config without loading the HTTP backend when disabled."""
    if config is None:
        return None
    from daydream.backends.openai_compat import OneShotConfig as _OneShotConfig  # noqa: PLC0415

    if not isinstance(config, _OneShotConfig):
        raise ValueError("one_shot config must be a OneShotConfig")  # noqa: TRY004 -- public contract
    return config


def _target_hard_denied(review: Review, target_id: str) -> bool:
    return path_is_hard_denied(review.targets[target_id].file) or any(
        path_is_hard_denied(old_path) for old_path in diff_old_paths(review.inputs.diffs[target_id])
    )


def _discovery_eligible(config: OneShotConfig, attempt: Attempt, review: Review, *, supply: bool) -> bool:
    if not (config.discovery and supply) or not 0 < len(attempt.targets) <= config.max_discovery_targets:
        return False
    total_bytes = sum(len(review.inputs.diffs[target_id].encode()) for target_id in attempt.targets)
    if total_bytes > config.max_discovery_bytes:
        return False
    return not any(_target_hard_denied(review, target_id) for target_id in attempt.targets)


def is_one_shot_eligible(
    config: OneShotConfig | None, attempt: Attempt, review: Review, *,
    supply: bool, incremental: bool, has_omitted_claims: bool,
) -> bool:
    """Whether *attempt* satisfies every deterministic eligibility gate for stateless one-shot execution."""
    if config is None or incremental:
        return False
    if attempt.kind == "discovery":
        return _discovery_eligible(config, attempt, review, supply=supply)
    if attempt.kind == "challenge":
        return config.challenge and bool(attempt.claims) and not has_omitted_claims
    return False


def prompt_within_limit(config: OneShotConfig, instructions: str, prompt: str, *,
                        remaining_calls: int | None = None, pooled: bool = False) -> bool:
    """Whether ``agent._compose()`` output fits ``config.max_prompt_bytes``."""
    if config.max_prompt_bytes is None:
        return True
    from daydream.agent import composed_prompt_bytes  # noqa: PLC0415 -- keep agent/httpx lazy until needed
    from daydream.backends.openai_compat import ONE_SHOT_SEARCH_GUIDANCE  # noqa: PLC0415

    return composed_prompt_bytes(prompt, instructions, remaining_calls=remaining_calls, pooled=pooled,
                                 guidance=ONE_SHOT_SEARCH_GUIDANCE) <= config.max_prompt_bytes


def _hard_stop(stop: StopRecord | None, binding: HostToolBinding, budget: BudgetLedger) -> StopRecord | None:
    fatal = binding.fatal_error
    if stop is not None and stop.code in _HARD_STOP_CODES:
        return stop
    if fatal is not None and (fatal.code in _HARD_FATAL_CODES or not fatal.preacceptance):
        return stop or budget.stopped or budget.fail(fatal)
    if binding.accepted and not (binding.native_settled and binding.cleanup_complete):
        return stop or budget.stop(ReasonCode.BACKEND_FAILURE)
    return None


def remaining_work(review: Review, attempt: Attempt) -> tuple[tuple[str, ...], dict[str, int]]:
    """Return undecided targets and still-unresolved assigned claim revisions for *attempt*."""
    targets = tuple(target_id for target_id in attempt.targets if target_id not in review.decisions)
    claims = {uid: revision for uid, revision in attempt.claims.items()
              if review.claims[uid].revision == revision and review.claims[uid].disposition == "unresolved"}
    return targets, claims


def _finalize_attempt(  # noqa: PLR0913 -- one-shot finalization carries ledger, binding and escalation cause
    review: Review, attempt: Attempt, budget: BudgetLedger, binding: HostToolBinding, stop: StopRecord | None, *,
    escalation_reason: str | None = None, keep_ownership: bool = False,
) -> OneShotOutcome:
    accepted, native_settled = binding.accepted, binding.native_settled
    if (hard := _hard_stop(stop, binding, budget)) is not None:
        review.close(attempt.attempt_id)
        review.finish(attempt.attempt_id, hard, settled=native_settled, allocation=budget.limit, route="one_shot")
        return OneShotOutcome(settled=False, escalate=False, reason=str(hard.code), stop=hard)
    remaining_targets, remaining_claims = remaining_work(review, attempt)
    if accepted and not remaining_targets and not remaining_claims:
        review.close(attempt.attempt_id)
        review.finish(attempt.attempt_id, None, settled=True, allocation=budget.limit, route="one_shot")
        return OneShotOutcome(settled=True, escalate=False, reason=None, stop=None)
    if keep_ownership:
        binding.close_authority()
    else:
        review.close(attempt.attempt_id)
    review.finish(attempt.attempt_id, None, settled=False, allocation=budget.limit, route="one_shot_escalated")
    reason = "partial_submission" if accepted else bounded_escalation_reason(escalation_reason)
    return OneShotOutcome(
        settled=False, escalate=True, reason=reason, stop=None,
        remaining_targets=remaining_targets, remaining_claims=remaining_claims,
    )


def build_context_resolver(review: Review) -> Callable[[ContextNeed, str, float | None], str | None]:
    """Build a frozen-repo 2-shot context resolver for ``need_more_context(paths, symbols)``."""
    changed = tuple(sorted(review.files))
    old_files = tuple(sorted({p for diff in review.inputs.diffs.values() for p in diff_old_paths(diff)}))

    def _resolve(need: ContextNeed, token: str, wall_budget_s: float | None = None) -> str | None:
        budget_s = FULFILL_WALL_BUDGET_S if wall_budget_s is None else min(FULFILL_WALL_BUDGET_S, wall_budget_s)
        if budget_s <= 0:
            return None
        deadline = time.monotonic() + budget_s
        return fulfill_context_need(
            review.root, need.paths, need.symbols,
            read_side=review.source_text,
            find_files=lambda words: review.files_with_all("new", words, timeout=max(0.0, deadline - time.monotonic())),
            changed_files=changed, old_files=old_files, token=token, wall_budget_s=budget_s,
        )

    return _resolve


def create_one_shot_backend(
    config: OneShotConfig, review: Review, *, env: Mapping[str, str] | None = None,
) -> OneShotHttpBackend:
    """Create one pooled 1-2 turn HTTP backend bound to *review*'s frozen context resolver."""
    from daydream.backends.openai_compat import OneShotHttpBackend  # noqa: PLC0415

    return OneShotHttpBackend(config, env=env, context_resolver=build_context_resolver(review))


async def _check_one_shot_inputs(review: Review, binding: HostToolBinding) -> None:
    from daydream.prompt_budget import SanctionedInputUnavailable  # noqa: PLC0415

    try:
        await anyio.to_thread.run_sync(review.check)
    except SanctionedInputUnavailable as exc:
        raise binding.fail(HostToolFatal(
            "Captured review input is unavailable", code="input_unavailable", preacceptance=True)) from exc


async def run_one_shot_attempt(  # noqa: PLR0913 -- mirrors committed-review dispatch boundary
    config: OneShotConfig, review: Review, attempt: Attempt, *, instructions: str, prompt: str,
    budget: BudgetLedger, reserves: Mapping[str, float],
    recorded_system_prompt: Callable[[str], str] | None = None, env: Mapping[str, str] | None = None,
    keep_ownership: bool = False, backend: OneShotHttpBackend | None = None,
) -> OneShotOutcome:
    """Execute one planned attempt through the stateless 1-2 turn HTTP backend."""
    from daydream import agent  # noqa: PLC0415 -- keep agent/httpx lazy until one-shot runs
    from daydream.backends.openai_compat import ONE_SHOT_RULE_SCHEMAS, ONE_SHOT_SCHEMAS  # noqa: PLC0415
    from daydream.evidence.lifecycle import finish_phase_for_stop, phase_scope  # noqa: PLC0415
    from daydream.evidence.models import DaydreamPhase  # noqa: PLC0415
    from daydream.evidence.recorder import get_current_recorder  # noqa: PLC0415

    owned = backend is None
    active_backend = create_one_shot_backend(config, review, env=env) if backend is None else backend
    schemas = ONE_SHOT_RULE_SCHEMAS if attempt.repository_rules is not None else ONE_SHOT_SCHEMAS
    schema = schemas["challenge" if attempt.kind == "challenge" else "discovery"]
    if (recorder := get_current_recorder()) is not None:
        attempt.origin = lambda: (recorder.trajectory_id, recorder.active_invocation_id)
    binding, _ = review.open(attempt.attempt_id, budget=budget, reserves=reserves, incremental=False)
    binding.configure_schema(schema)
    phase = DaydreamPhase.CHALLENGE if attempt.kind == "challenge" else DaydreamPhase.REVIEW
    stage = f"committed-{attempt.kind.replace('_', '-')}-oneshot"
    stop: StopRecord | None = None
    try:
        await _check_one_shot_inputs(review, binding)
        async with phase_scope(phase, stage=stage) as scope:
            stop = agent.stop_of(await agent.run_agent(
                active_backend, review.root, prompt, phase=phase, output_schema=schema, read_only=True,
                persist_session=False, budget=budget, review_system_instructions=instructions,
                review_stage_scope_id=attempt.attempt_id, host_tools=binding,
                recorded_system_prompt=recorded_system_prompt))
            finish_phase_for_stop(
                scope, stop, ok=(binding.accepted and binding.native_settled
                                 and binding.cleanup_complete and binding.fatal_error is None))
    except asyncio.CancelledError:
        stop = budget.stopped or budget.stop(ReasonCode.INTERRUPTION)
        review.close(attempt.attempt_id)
        review.finish(attempt.attempt_id, stop, settled=False, allocation=budget.limit, route="one_shot")
        raise
    except Exception as exc:  # noqa: BLE001 -- preserve fatal host stops or fail open to escalation
        stop = budget.stopped or budget.fail(exc)
    finally:
        escalation_reason = active_backend.take_escalation_reason(binding)
        if owned:
            with anyio.CancelScope(shield=True):
                await active_backend.cancel()
    return _finalize_attempt(review, attempt, budget, binding, stop,
                             escalation_reason=escalation_reason, keep_ownership=keep_ownership)


def plan_one_shot_fallback(review: Review, attempt: Attempt, outcome: OneShotOutcome) -> str | None:
    """Transfer or replan any undecided work from *attempt* into an inline multi-turn continuation."""
    if not outcome.escalate:
        return None
    if attempt.kind == "discovery" and outcome.remaining_targets:
        held = any(review.owners.get(t) == attempt.attempt_id for t in outcome.remaining_targets)
        fallback_id = (review.continue_attempt(attempt.attempt_id, targets=outcome.remaining_targets)
                       if held else review.plan("discovery", [outcome.remaining_targets])[0])
    elif attempt.kind == "challenge" and outcome.remaining_claims:
        held = any(
            review.owners.get(f"{uid}@{rev}") == attempt.attempt_id for uid, rev in outcome.remaining_claims.items())
        fallback_id = (review.continue_attempt(attempt.attempt_id, claims=outcome.remaining_claims)
                       if held else review.plan("challenge", claims=[outcome.remaining_claims])[0])
    else:
        return None
    attempt.superseded_by = fallback_id
    return fallback_id


def _counter(mapping: JsonObject, key: str) -> int:
    value = mapping.get(key)
    return value if type(value) is int else 0


def record_one_shot_settings(
    settings: Settings, config: OneShotConfig, outcome: OneShotOutcome, kind: str
) -> None:
    """Record non-secret one-shot routing identity and outcome counters in ``settings['one_shot']``."""
    entry = section(settings, "one_shot")
    identity = config.bind_identity()
    entry["endpoint_url"] = str(identity["endpoint_url"])
    entry["provider"] = str(identity["provider"])
    entry["model"] = str(identity["model"])
    if "reasoning_effort" in identity:
        entry["reasoning_effort"] = str(identity["reasoning_effort"])
    raw_by_kind = entry.get("by_kind")
    by_kind: JsonObject = raw_by_kind if isinstance(raw_by_kind, dict) else {}
    entry["by_kind"] = by_kind
    raw_bucket = by_kind.get(kind)
    bucket: JsonObject = raw_bucket if isinstance(raw_bucket, dict) else {}
    by_kind[kind] = bucket
    for target in (entry, bucket):
        target["attempts"] = _counter(target, "attempts") + 1
        target["settled"] = _counter(target, "settled") + int(outcome.settled)
        target["escalations"] = _counter(target, "escalations") + int(outcome.escalate)
        if outcome.escalate:
            reason = bounded_escalation_reason(outcome.reason)
            raw_reasons = target.get("by_reason")
            reasons: JsonObject = raw_reasons if isinstance(raw_reasons, dict) else {}
            target["by_reason"] = reasons
            reasons[reason] = _counter(reasons, reason) + 1


class OneShotPool:
    """Lazily owns one shared ``OneShotHttpBackend`` and per-kind timeout breaker across a review."""

    def __init__(self, config: OneShotConfig | None, review: Review, env: Mapping[str, str] | None = None) -> None:
        self._config, self._review, self._env = config, review, env
        self._backend: OneShotHttpBackend | None = None
        self._closed = False
        self._windows, self._open_circuits = dict[str, deque[bool]](), set[str]()

    def allow_attempt(self, kind: str) -> bool:
        return not self._closed and kind not in self._open_circuits

    def record_outcome(self, kind: str, outcome: OneShotOutcome) -> bool:
        if kind in self._open_circuits:
            return False
        window = self._windows.setdefault(kind, deque(maxlen=6))
        window.append(outcome.escalate and outcome.reason == "timeout")
        if tripped := sum(window) >= 3:
            self._open_circuits.add(kind)
        return tripped

    def record_attempt(self, settings: Settings, config: OneShotConfig, outcome: OneShotOutcome, kind: str) -> bool:
        record_one_shot_settings(settings, config, outcome, kind)
        return self.record_outcome(kind, outcome)

    def get(self) -> OneShotHttpBackend | None:
        if self._closed or self._config is None:
            return None
        if self._backend is None:
            self._backend = create_one_shot_backend(self._config, self._review, env=self._env)
        return self._backend

    async def aclose(self) -> None:
        backend, self._backend, self._closed = self._backend, None, True
        if backend is not None:
            with anyio.CancelScope(shield=True):
                await backend.cancel()

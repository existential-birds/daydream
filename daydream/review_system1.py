"""Committed-review System 1 target triage, prefetch hints, fast-tier routing and review scorers (#2043, #2050).

All hints are strictly advisory, confined to repository paths, and fail open to existing deterministic
order when System 1 is disabled, unavailable, or times out. Rubric wording is calibrated: change it only
with a fresh shadow calibration (``daydream-research calibrate-system1``).
"""

from __future__ import annotations

import logging
import math
import time
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Literal

import anyio
from pydantic import JsonValue

from daydream.committed_review_prompts import REVIEW_CONFIDENCE_CRITERIA, REVIEW_RISK_CRITERIA, REVIEW_RISK_INSTRUCTION
from daydream.evidence.models import DaydreamPhase, WarningCode
from daydream.evidence.recorder import get_current_recorder
from daydream.first_message_context import conventional_test_paths, read_confined_utf8
from daydream.prompt_budget import truncate_utf8_to_budget
from daydream.repo_config import PhaseSettings
from daydream.repository_paths import path_is_hard_denied
from daydream.system1 import (
    INJECTION_QUESTION_KEY,
    ChoiceAnswer,
    ChoiceQuestion,
    DecisionItem,
    DecisionOutcome,
    DecisionQuestion,
    DecisionUsage,
    FallbackError,
    FallbackReason,
    NoulQuestion,
    ScoreAnswer,
    ScoreQuestion,
    System1Client,
    System1Config,
    TargetDiffs,
    emit_diagnostic_warning,
    usable,
    with_injection_guard,
)
from daydream.system1_triage import Escalate, FastPath, triage_decision
from daydream.tree_sitter_index import direct_import_paths

if TYPE_CHECKING:
    from collections.abc import Iterator, Mapping, Sequence
    from pathlib import Path

    from daydream.run_spec import ModelPolicy
    from daydream.system1 import FastPhase, GateThresholds

logger = logging.getLogger(__name__)
TARGET_TRIAGE_QUESTIONS: dict[str, DecisionQuestion] = with_injection_guard({
    "non_behavioral": NoulQuestion(
        "Is this file diff strictly non-behavioral (comments, documentation, formatting, lockfiles, snapshots, or "
        "pure import/identifier reordering) with no plausible runtime, security, or contract defect?",
        "Only comments, markdown/docs, whitespace/formatting, lockfile/snapshot churn, or mechanical edits that "
        "cannot alter runtime logic, contracts, or security.",
        "Modifies executable code, control flow, data handling, types/schemas, configuration, queries, permissions, "
        "tests asserting behavior, or anything that could introduce a defect.",
    ),
    "cross_file_contract": NoulQuestion(
        "Does this diff modify an exported symbol signature, shared schema, public API, configuration key, or "
        "cross-file invariant?",
        "Changes a contract, signature, schema, or shared state consumed by other files.",
        "Changes remain purely internal to this file with no external contract change.",
    ),
    "risk_tier": ChoiceQuestion({
        "mechanical": "Formatting, comments, docs, snapshots, or trivial renames.",
        "low": "Small isolated helper, simple test update, or straightforward plumbing.",
        "medium": "Meaningful business logic, error handling, state updates, or API changes.",
        "high_critical": "Auth, security, concurrency, data integrity, persistence, or subtle invariants.",
    }, "Classify the defect-review risk tier of this changed file."),
    "defect_risk": ScoreQuestion([
        "No plausible defect risk (purely mechanical/docs)", "Very low risk (trivial isolated change)",
        "Moderate risk (standard behavioral change)", "Elevated risk (complex state, edge cases, or boundary changes)",
        "High risk (security, concurrency, data loss, or subtle cross-cutting invariants)",
    ], "Rate how likely this diff is to harbor a real correctness, security, or contract defect."),
})
HISTORICAL_CONTEXT_QUESTIONS: dict[str, DecisionQuestion] = with_injection_guard({
    "substantive_intent": NoulQuestion(
        "Does this PR title, body, or author description state non-obvious behavioral requirements, edge-case "
        "constraints, invariants, compatibility guarantees, or intentional design tradeoffs that matter when judging "
        "whether code changes are correct?",
        "Explains specific requirements, constraints, invariants, backwards-compatibility rules, or non-obvious "
        "tradeoffs that affect defect evaluation.",
        "Empty, boilerplate PR template/checklist, generic title/summary restating file names, or prose containing "
        "no correctness-relevant constraints.",
    ),
})
SUPPORTING_FILE_QUESTIONS: dict[str, DecisionQuestion] = with_injection_guard({
    "relevant_to_diff": NoulQuestion(
        "Is inspecting this supporting repository file likely necessary to verify the correctness, invariants, or "
        "contracts of the changed diff?",
        "Directly defines, consumes, configures, or tests interfaces, types, state, or invariants modified by the "
        "diff.",
        "Unrelated or generic utility whose contents are unlikely to affect whether the diff has a bug.",
    ),
    "relevance_score": ScoreQuestion([
        "Not relevant to verifying the diff", "Tangentially related background only",
        "Useful context on conventions or sibling behavior",
        "Directly defines, calls, or tests modified interfaces or invariants",
    ], "Rate how useful reading this supporting file is for verifying the changed diff."),
})
REVIEW_CONFIDENCE_QUESTIONS: dict[str, DecisionQuestion] = with_injection_guard({"merge_readiness": ScoreQuestion(
    REVIEW_CONFIDENCE_CRITERIA, "Rate how ready this reviewed change is to merge, given the review's confirmed "
    "findings.",
)})
REVIEW_RISK_QUESTIONS: dict[str, DecisionQuestion] = with_injection_guard({
    "change_risk": ChoiceQuestion(REVIEW_RISK_CRITERIA, REVIEW_RISK_INSTRUCTION),
})
MAX_SUPPORTING_CANDIDATES, MAX_SUPPORTING_HINTS, SUPPORTING_PREVIEW_MAX_BYTES = 12, 3, 2048
GROUP_DIFF_EXCERPT_MAX_BYTES, HISTORICAL_EXCERPT_MAX_BYTES = 8192, 16384
SUPPORTING_RELEVANCE_THRESHOLD, HISTORICAL_SUBSTANTIVE_THRESHOLD = 0.40, 0.35
# Hard-denied or injection-flagged targets outrank 0..4 defect_risk; an unscored target keeps neutral-high priority.
PRIORITY_MAX_RISK, UNSCORED_NEUTRAL_RISK = 5.0, 3.0
FAST_TIER_CROSS_FILE_MAX, FAST_TIER_RISK_SCORE_MAX, SKIP_TIER_RISK_SCORE_MAX = 0.25, 2.0, 1.0
_CANDIDATE_SCAN_WALL_BUDGET_S = 2.0
type RiskTier = Literal["mechanical", "low", "medium", "high_critical"]
_RISK_TIERS: Mapping[str, RiskTier] = {
    "mechanical": "mechanical", "low": "low", "medium": "medium", "high_critical": "high_critical",
}
_RISK_TIER_RANK: Mapping[RiskTier, int] = {
    "high_critical": 0, "medium": 1, "low": 2, "mechanical": 3,
}


@dataclass(frozen=True)
class TargetTriage:
    """Calibrated System 1 triage of one changed review target."""

    risk_score: float
    risk_tier: RiskTier
    p_non_behavioral: float | None = None
    p_cross_file: float | None = None
    hard_denied: bool = False
    injection_flagged: bool = False
    fallback: bool = False
    model: str | None = None

    def qualifies_for_fast_tier(self) -> bool:
        if self.hard_denied or self.injection_flagged or self.fallback or self.risk_tier not in ("mechanical", "low"):
            return False
        return self.risk_score < FAST_TIER_RISK_SCORE_MAX and (self.p_cross_file or 0.0) <= FAST_TIER_CROSS_FILE_MAX

    def skip_decision(self, gates: GateThresholds) -> FastPath | Escalate:
        """The strict opt-in non-behavioral fast path (skip System 2 review of this target)."""
        p, cross = self.p_non_behavioral, self.p_cross_file
        return triage_decision({
            "gate_disabled": not gates.skip_non_behavioral, "hard_denied": self.hard_denied,
            "injection_flagged": self.injection_flagged, "fallback": self.fallback,
            "p_missing": p is None or cross is None, "below_threshold": p is not None and p < gates.skip_threshold,
            "cross_file_above_max": cross is not None and cross > gates.cross_file_max,
            "risk_tier": self.risk_tier != "mechanical" or self.risk_score > SKIP_TIER_RISK_SCORE_MAX,
        }, model=self.model, probability=p, secondary=cross, threshold=gates.skip_threshold)


def _merge_fast(override: FastPhase, file_fast: PhaseSettings) -> tuple[str | None, str | None, str | None]:
    return (override.backend or file_fast.backend, override.model or file_fast.model,
            override.effort or file_fast.reasoning_effort)


def resolve_fast_phase_spec(models: ModelPolicy, system1_config: System1Config, phase: Literal["review", "arbiter"],
                            *, hosted: bool) -> tuple[str, str | None, str | None] | None:
    """Optional fast ``(backend, model, effort)``: host environment over ``[phases.<phase>_fast]``."""
    override = system1_config.fast.review if phase == "review" else system1_config.fast.arbiter
    backend, model, effort = _merge_fast(override, PhaseSettings() if hosted else models.repo.phases.get(
        f"{phase}_fast", PhaseSettings()))
    if not (system1_config.client.enabled and (backend or model or effort)):
        return None
    base_backend = models.backend(phase)
    backend = backend or base_backend
    if hosted and backend != "pi":
        from daydream.backends.pi_hosted import UnsupportedHostedPolicy  # noqa: PLC0415 -- hosted-only refusal

        raise UnsupportedHostedPolicy(
            "Hosted review supports only Pi; select the supported operator policy without switching harnesses.")
    model = model or (models.model(phase) if backend == base_backend else None)
    return backend, model, effort or models.reasoning_effort(phase)


type Relation = Literal["import", "test"]


@dataclass(frozen=True)
class SupportingCandidate:
    path: str
    relation: Relation
    preview: str


def _related_paths(repo: Path, changed_files: Sequence[str]) -> Iterator[tuple[str, Relation]]:
    deadline = time.monotonic() + _CANDIDATE_SCAN_WALL_BUDGET_S
    for changed_file in changed_files:
        if time.monotonic() > deadline:
            return
        yield from ((path, "import") for path in direct_import_paths(repo, changed_file))
        yield from ((path, "test") for path in conventional_test_paths(changed_file))


def collect_supporting_candidates(
    repo: Path, changed_files: Sequence[str], *, max_candidates: int = MAX_SUPPORTING_CANDIDATES,
    preview_bytes: int = SUPPORTING_PREVIEW_MAX_BYTES,
) -> list[SupportingCandidate]:
    """Bounded, confined unchanged neighbor files (direct imports and conventional tests)."""
    seen, results = set(changed_files), list[SupportingCandidate]()
    for path, relation in _related_paths(repo, changed_files):
        preview = None if path in seen else read_confined_utf8(repo, path, max_bytes=preview_bytes)
        seen.add(path)
        if preview is not None:
            results.append(SupportingCandidate(path, relation, preview))
            if len(results) >= max_candidates:
                break
    return results


@dataclass(frozen=True)
class ReviewPrefetchHints:
    """Advisory pre-dispatch hints and the target triages that order and route discovery."""

    historical_context: dict[str, JsonValue] | None = None
    supporting_files_by_group: Mapping[frozenset[str], tuple[dict[str, JsonValue], ...]] = field(default_factory=dict)
    target_triages: Mapping[str, TargetTriage] = field(default_factory=dict)

    def _risk(self, target: str) -> float:
        triage = self.target_triages.get(target)
        return UNSCORED_NEUTRAL_RISK if triage is None else triage.risk_score

    def _tier_rank(self, target: str) -> int:
        triage = self.target_triages.get(target)
        if triage is None:
            return _RISK_TIER_RANK["medium"]
        if triage.hard_denied or triage.injection_flagged:
            return 0
        return _RISK_TIER_RANK[triage.risk_tier]

    def order_targets(self, targets: Sequence[str], inventory_index: Mapping[str, int]) -> tuple[str, ...]:
        """Highest risk first; inventory order on ties or when unscored."""
        if not self.target_triages:
            return tuple(targets)
        return tuple(sorted(targets, key=lambda target: (-self._risk(target), inventory_index.get(target, 0))))

    def group_priority(
        self, targets: Sequence[str], fallback_index: int, *, diff_bytes: int = 0, is_test: bool = False,
    ) -> tuple[int, bool, int, float, int]:
        """Hybrid ``(risk_tier_rank, is_test, -diff_bytes, -max_risk, fallback_index)`` (production first, then LPT)."""
        if not self.target_triages:
            return (0, is_test, -diff_bytes, 0.0, fallback_index)
        tier = min((self._tier_rank(target) for target in targets), default=_RISK_TIER_RANK["medium"])
        return (tier, is_test, -diff_bytes, -max(map(self._risk, targets), default=0.0), fallback_index)

    def is_fast_tier_group(self, targets: Sequence[str]) -> bool:
        return bool(targets) and all((t := self.target_triages.get(target)) is not None and t.qualifies_for_fast_tier()
                                     for target in targets)

    def work_advisory_hints(self, targets: Sequence[str]) -> dict[str, JsonValue] | None:
        target_set = frozenset(targets)
        # Follow-up work holds a subset of its parent group's targets; reuse matching parent hints.
        supporting = next((hints for group, hints in self.supporting_files_by_group.items()
                           if target_set and target_set <= group), ())
        hints: dict[str, JsonValue] = {"historical_context": self.historical_context,
                                       "supporting_files": list[JsonValue](supporting)}
        return {key: value for key, value in hints.items() if value} or None


def _target_triage(outcome: DecisionOutcome) -> TargetTriage:
    if isinstance(outcome, FallbackError):
        return TargetTriage(UNSCORED_NEUTRAL_RISK, "medium", fallback=True)
    model = outcome.response.model
    if (decided := usable(outcome)) is None:
        return TargetTriage(PRIORITY_MAX_RISK, "high_critical", injection_flagged=True, model=model)
    p_non_behavioral, risk = decided.noul("non_behavioral"), decided.score("defect_risk")
    if risk is None and p_non_behavioral is None:
        return TargetTriage(UNSCORED_NEUTRAL_RISK, "medium", fallback=True, model=model)
    tier = decided.choice("risk_tier")
    return TargetTriage(risk.score if risk is not None else (1.0 - (p_non_behavioral or 0.0)) * 4.0,
                        "medium" if tier is None else _RISK_TIERS[tier.choice], p_non_behavioral,
                        decided.noul("cross_file_contract"), model=model)


_FALLBACK_WARNING_CODES: Mapping[FallbackReason, WarningCode] = {
    "disabled": "system1_disabled", "missing_api_key": "system1_missing_api_key",
    "context_limit": "system1_context_limit", "timeout": "system1_timeout", "http_error": "system1_http_error",
    "transport_error": "system1_transport_error", "malformed_response": "system1_malformed_response",
}


def _outcome_warning_code(outcome: DecisionOutcome) -> WarningCode:
    return _FALLBACK_WARNING_CODES[outcome.reason] if isinstance(outcome, FallbackError) else "no_usable_answer"


async def triage_targets(
    *, client: System1Client, target_diffs: TargetDiffs, session_id: str | None = None,
) -> tuple[dict[str, TargetTriage], tuple[DecisionUsage, ...]]:
    """Triage every target in one pass (hard-denied ones without a call).

    Returns the triages (empty when none scored) and the usage left unbilled when no recorder is active.
    """
    triages = {tid: TargetTriage(PRIORITY_MAX_RISK, "high_critical", hard_denied=True)
               for tid, (path, _) in target_diffs.items() if path_is_hard_denied(path)}
    scored = {tid: ({"path": path, "diff": diff}, TARGET_TRIAGE_QUESTIONS)
              for tid, (path, diff) in target_diffs.items() if tid not in triages}
    has_recorder = get_current_recorder() is not None
    outcomes = await client.evaluate_many(list(scored.values()), session_id=session_id, purpose="triage",
                                          record_usage=has_recorder)
    triages |= {tid: _target_triage(outcome) for tid, outcome in zip(scored, outcomes, strict=True)}
    for tid, outcome in zip(scored, outcomes, strict=True):
        if triages[tid].fallback or triages[tid].injection_flagged:
            emit_diagnostic_warning(DaydreamPhase.REVIEW, "system1", _outcome_warning_code(outcome))
    pending = () if has_recorder else tuple(o.response.usage for o in outcomes if not isinstance(o, FallbackError))
    return (triages if any(not t.fallback for t in triages.values()) else {}), pending


def _historical_hint(outcomes: Mapping[str, DecisionOutcome]) -> dict[str, JsonValue] | None:
    scores = {name: p for name, outcome in outcomes.items()
              if (decided := usable(outcome)) is not None and (p := decided.noul("substantive_intent")) is not None}
    if not scores:
        return None
    advisory = "fetch_recommended" if max(scores.values()) >= HISTORICAL_SUBSTANTIVE_THRESHOLD else "likely_boilerplate"
    return {"advisory": advisory, "fields": {
        name: {"substantive": p >= HISTORICAL_SUBSTANTIVE_THRESHOLD, "probability": round(p, 4)}
        for name, p in scores.items()}}


def _emit_prefetch_warning(outcome: DecisionOutcome, answer_key: str) -> None:
    if isinstance(outcome, FallbackError) or (decided := usable(outcome)) is None or decided.noul(answer_key) is None:
        emit_diagnostic_warning(DaydreamPhase.REVIEW, "system1", _outcome_warning_code(outcome))


async def prepare_review_prefetch_hints(
    *, client: System1Client, repo: Path, groups: Sequence[TargetDiffs], historical_fields: Mapping[str, bytes],
    session_id: str | None = None, target_triages: Mapping[str, TargetTriage] | None = None,
) -> ReviewPrefetchHints:
    """Score historical context and supporting files of budget-clamped groups in one parallel pass."""
    excerpts = [(list(dict.fromkeys(path for path, _ in group.values())),
                 truncate_utf8_to_budget("\n".join(diff for _, diff in group.values()), GROUP_DIFF_EXCERPT_MAX_BYTES))
                for group in groups]
    # Discover confined candidates off the event loop so timers and host tools stay responsive.
    candidates = await anyio.to_thread.run_sync(
        lambda: [collect_supporting_candidates(repo, files) for files, _ in excerpts])
    slots = [(idx, candidate) for idx, group_candidates in enumerate(candidates) for candidate in group_candidates]
    # Author text stays host-side; only advisory scores surface.
    historical = {name: truncate_utf8_to_budget(raw.decode("utf-8", errors="replace"), HISTORICAL_EXCERPT_MAX_BYTES)
                  for name, raw in sorted(historical_fields.items()) if raw}
    items: list[DecisionItem] = [({"field": name, "text": text}, HISTORICAL_CONTEXT_QUESTIONS)
                                 for name, text in historical.items()]
    items += [({"changed_files": excerpts[idx][0], "diff_excerpt": excerpts[idx][1], "supporting_file": candidate.path,
                "relation": candidate.relation, "supporting_preview": candidate.preview}, SUPPORTING_FILE_QUESTIONS)
              for idx, candidate in slots]
    outcomes = iter(await client.evaluate_many(items, session_id=session_id, purpose="prefetch"))
    historical_outcomes = {name: next(outcomes) for name in historical}
    for outcome in historical_outcomes.values():
        _emit_prefetch_warning(outcome, "substantive_intent")
    historical_hint = _historical_hint(historical_outcomes)
    ranked: dict[int, list[tuple[float, float, SupportingCandidate]]] = {}
    for (idx, candidate), outcome in zip(slots, outcomes, strict=True):
        _emit_prefetch_warning(outcome, "relevant_to_diff")
        decided = usable(outcome)
        if decided and (p := decided.noul("relevant_to_diff")) is not None and p >= SUPPORTING_RELEVANCE_THRESHOLD:
            score = decided.score("relevance_score")
            ranked.setdefault(idx, []).append((p * 3.0 if score is None else score.score, p, candidate))
    supporting: dict[frozenset[str], tuple[dict[str, JsonValue], ...]] = {frozenset(groups[idx]): tuple(
        {"path": c.path, "relation": c.relation, "relevance": round(p, 4)}
        for _, p, c in sorted(entries, key=lambda e: (-e[0], -e[1], e[2].path))[:MAX_SUPPORTING_HINTS])
        for idx, entries in ranked.items()}
    return ReviewPrefetchHints(historical_hint, supporting, target_triages or {})


def _score_skip_warning(client: System1Client) -> tuple[WarningCode, str]:
    """The diagnostic warning code and log reason when a scorer client is unavailable."""
    config = client.config.client
    if not config.enabled:
        return "system1_disabled", "disabled"
    if not config.api_key:
        return "system1_missing_api_key", "missing API key"
    return "budget_exhausted", "remaining budget exhausted"


async def _score_review(client: System1Client, packet: Mapping[str, object], questions: Mapping[str, DecisionQuestion],
                        *, session_id: str | None, remaining_s: float | None) -> tuple[
                            ScoreAnswer | ChoiceAnswer, dict[str, JsonValue]] | None:
    """One standalone review-level scorer: ``(answer, sealed_meta)`` or ``None`` when skipped or unusable."""
    label = next(iter(questions))
    if (ready := client.with_remaining_budget(remaining_s)) is None:
        code, reason = _score_skip_warning(client)
        logger.warning("daydream system1: %s skipped (%s)", label, reason)
        emit_diagnostic_warning(DaydreamPhase.CHALLENGE, "system1", code)
        return None
    outcome = await ready.evaluate(packet, questions, phase=DaydreamPhase.CHALLENGE, session_id=session_id,
                                   purpose="score")
    decided = usable(outcome)
    answer = None if decided is None else decided.choice(label) or decided.score(label)
    if decided is None or answer is None:
        log_reason = outcome.reason if isinstance(outcome, FallbackError) else "refused, injection-flagged or missing"
        logger.warning("daydream system1: %s unusable (%s)", label, log_reason)
        emit_diagnostic_warning(DaydreamPhase.CHALLENGE, "system1", _outcome_warning_code(outcome))
        return None
    meta: dict[str, JsonValue] = {"model": decided.response.model,
                                  "injection_probability": decided.noul(INJECTION_QUESTION_KEY),
                                  "usage": {**decided.response.usage.to_usage_dict()}}
    if answer.probabilities:
        meta["probabilities"] = dict[str, JsonValue](answer.probabilities)
    return answer, meta


async def score_review_confidence(*, client: System1Client, packet: Mapping[str, object],
                                  session_id: str | None = None,
                                  remaining_s: float | None = None) -> tuple[int, dict[str, JsonValue]] | None:
    """Merge readiness (0-4, half-up) and its calibration metadata, or ``None``."""
    scored = await _score_review(client, packet, REVIEW_CONFIDENCE_QUESTIONS, session_id=session_id,
                                 remaining_s=remaining_s)
    if scored is None or not isinstance(answer := scored[0], ScoreAnswer):
        return None
    return max(0, min(4, math.floor(answer.score + 0.5))), {**scored[1], "score": answer.score}


async def score_review_risk(*, client: System1Client, packet: Mapping[str, object], session_id: str | None = None,
                            remaining_s: float | None = None) -> tuple[str, dict[str, JsonValue]] | None:
    """Inherent change risk level and its calibration metadata, or ``None``."""
    scored = await _score_review(client, packet, REVIEW_RISK_QUESTIONS, session_id=session_id, remaining_s=remaining_s)
    if scored is None or not isinstance(answer := scored[0], ChoiceAnswer):
        return None
    return answer.choice, {**scored[1], "choice": answer.choice}

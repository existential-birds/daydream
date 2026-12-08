"""Committed-review System 1 target triage, pre-dispatch prefetch hints and fast-tier routing.

All hints are strictly advisory, confined to repository paths, and fail open to existing
deterministic order when System 1 is disabled, unavailable, or times out. Claim triage and
review scorers live in :mod:`daydream.system1_triage`, cross-assignment gating in
:mod:`daydream.system1_cross`, and rubrics in :mod:`daydream.system1_questions`.
"""

from __future__ import annotations

import logging
import time
from dataclasses import dataclass, field, replace
from typing import TYPE_CHECKING, Any, Literal, assert_never

import anyio

from daydream.evidence.recorder import get_current_recorder
from daydream.first_message_context import conventional_test_paths, read_confined_utf8
from daydream.import_graph import direct_import_paths
from daydream.prompt_budget import truncate_utf8_to_budget
from daydream.repo_config import PhaseSettings
from daydream.system1 import (
    Abstained,
    Decided,
    DecisionOutcome,
    DecisionQuestion,
    DecisionUsage,
    FallbackError,
    System1Client,
    System1Config,
    injection_detected,
    path_is_hard_denied,
    usable,
)
from daydream.system1_cross import CrossAssignmentPlan, prepare_cross_assignment_plan
from daydream.system1_questions import (
    HISTORICAL_CONTEXT_QUESTIONS,
    SUPPORTING_FILE_QUESTIONS,
    TARGET_TRIAGE_QUESTIONS,
)
from daydream.system1_triage import (
    FAST_CHALLENGE_CALL_CAP,
    ChallengeTriagePlan,
    TriageDecision,
    prepare_challenge_triage,
    score_review_confidence,
    score_review_risk,
    triage_decision,
)

if TYPE_CHECKING:
    from collections.abc import Mapping, Sequence
    from pathlib import Path

    from daydream.run_spec import ModelPolicy
    from daydream.system1 import GateThresholds

# Claim triage, cross-assignment gating, and scorers are re-exported for the committed-review engine.
__all__ = [
    "FAST_CHALLENGE_CALL_CAP",
    "ChallengeTriagePlan",
    "CrossAssignmentPlan",
    "prepare_challenge_triage",
    "prepare_cross_assignment_plan",
    "score_review_confidence",
    "score_review_risk",
]

logger = logging.getLogger(__name__)

MAX_SUPPORTING_CANDIDATES = 12
MAX_SUPPORTING_HINTS = 3
SUPPORTING_PREVIEW_MAX_BYTES = 2048
GROUP_DIFF_EXCERPT_MAX_BYTES = 8192
HISTORICAL_EXCERPT_MAX_BYTES = 16384
SUPPORTING_RELEVANCE_THRESHOLD = 0.40
HISTORICAL_SUBSTANTIVE_THRESHOLD = 0.35
# Hard-denied or injection-flagged targets outrank normal 0..4 defect_risk scores.
PRIORITY_MAX_RISK = 5.0
# Neutral-high priority for an unscored target when siblings succeeded, so a transient error never demotes it.
UNSCORED_NEUTRAL_RISK = 3.0
_CANDIDATE_SCAN_WALL_BUDGET_S = 2.0

RiskTier = Literal["mechanical", "low", "medium", "high_critical"]
RISK_TIER_WEIGHTS: Mapping[RiskTier, float] = {"mechanical": 1.0, "low": 1.5, "medium": 3.0, "high_critical": 5.0}
_RISK_TIERS: Mapping[str, RiskTier] = {str(tier): tier for tier in RISK_TIER_WEIGHTS}
FAST_TIER_CROSS_FILE_MAX = 0.25
FAST_TIER_RISK_SCORE_MAX = 2.0
SKIP_TIER_RISK_SCORE_MAX = 1.0


@dataclass(frozen=True)
class TargetTriage:
    """Calibrated System 1 triage outcome for one changed review target."""

    target_id: str
    file_path: str
    risk_score: float
    risk_tier: RiskTier
    p_non_behavioral: float | None = None
    p_cross_file: float | None = None
    hard_denied: bool = False
    injection_flagged: bool = False
    fallback: bool = False
    model: str | None = None

    def qualifies_for_fast_tier(self) -> bool:
        """Whether this target may safely use a fast/low-effort System 2 discovery tier."""
        if self.hard_denied or self.injection_flagged or self.fallback or self.risk_tier not in ("mechanical", "low"):
            return False
        cross_ok = self.p_cross_file is None or self.p_cross_file <= FAST_TIER_CROSS_FILE_MAX
        return self.risk_score < FAST_TIER_RISK_SCORE_MAX and cross_ok

    def skip_decision(self, gates: GateThresholds) -> TriageDecision:
        """The strict opt-in non-behavioral fast path (skip System 2 review of this target)."""
        p, cross = self.p_non_behavioral, self.p_cross_file
        return triage_decision({
            "gate_disabled": not gates.skip_non_behavioral,
            "hard_denied": self.hard_denied or path_is_hard_denied(self.file_path),
            "injection_flagged": self.injection_flagged,
            "fallback": self.fallback,
            "p_missing": p is None or cross is None,
            "below_threshold": p is not None and p < gates.skip_threshold,
            "cross_file_above_max": cross is not None and cross > gates.cross_file_max,
            "risk_tier": self.risk_tier != "mechanical" or self.risk_score > SKIP_TIER_RISK_SCORE_MAX,
        }, model=self.model, probability=p, secondary=cross, threshold=gates.skip_threshold)


def allocate_weighted_calls(total: int, weights: Sequence[float], *, floor: int = 2) -> list[int]:
    """Allocate *total* tool calls proportionally to *weights* with Hamilton's largest-remainder method.

    Guarantees exact sum == *total*, respects *floor* per slot whenever ``total >= floor * len(weights)``,
    and falls back cleanly to uniform division when weights are uniform, invalid, or budget is tight.
    """
    count = len(weights)
    if count <= 1:
        return [total] * count
    cleaned = [float(w) for w in weights]
    if floor < 0 or total <= floor * count or any(w <= 0 for w in cleaned) or len(set(cleaned)) == 1:
        base, extra = divmod(total, count)
        return [base + (index < extra) for index in range(count)]
    exact = [(total - floor * count) * (w / sum(cleaned)) for w in cleaned]
    shares = [floor + int(value) for value in exact]
    order = sorted(range(count), key=lambda idx: (-(exact[idx] - int(exact[idx])), -cleaned[idx], idx))
    for idx in order[: total - sum(shares)]:
        shares[idx] += 1
    return shares


def resolve_fast_phase_spec(
    models: ModelPolicy,
    system1_config: System1Config,
    phase: Literal["review", "arbiter"],
    *,
    hosted: bool,
) -> tuple[str, str | None, str | None] | None:
    """Resolve optional fast ``(backend, model, effort)`` for discovery or arbiter System 1 tier routing."""
    if not system1_config.enabled:
        return None
    override = system1_config.fast.review if phase == "review" else system1_config.fast.arbiter
    file_fast = PhaseSettings() if hosted else models.repo.phases.get(f"{phase}_fast", PhaseSettings())
    eff_backend = override.backend or file_fast.backend
    eff_model = override.model or file_fast.model
    eff_effort = override.effort or file_fast.reasoning_effort
    if not any((eff_backend, eff_model, eff_effort)):
        return None
    base_backend = models.backend(phase)
    backend_name = eff_backend or base_backend
    if hosted and backend_name != "pi":
        from daydream.hosted_review import UnsupportedHostedPolicy

        raise UnsupportedHostedPolicy(
            "Hosted review supports only Pi; select the supported operator policy without switching harnesses."
        )
    model = eff_model or (models.model(phase) if backend_name == base_backend else None)
    return backend_name, model, eff_effort or models.reasoning_effort(phase)


@dataclass(frozen=True)
class SupportingCandidate:
    """One confined unchanged repository file candidate for System 1 relevance scoring."""

    path: str
    relation: Literal["import", "test"]
    preview: str


def collect_supporting_candidates(
    repo: Path,
    changed_files: Sequence[str],
    *,
    max_candidates: int = MAX_SUPPORTING_CANDIDATES,
    preview_bytes: int = SUPPORTING_PREVIEW_MAX_BYTES,
) -> list[SupportingCandidate]:
    """Collect bounded, confined unchanged neighbor files (direct imports and conventional tests)."""
    changed_set = set(changed_files)
    seen: set[str] = set()
    results: list[SupportingCandidate] = []
    deadline = time.monotonic() + _CANDIDATE_SCAN_WALL_BUDGET_S

    def _try_add(path: str, relation: Literal["import", "test"]) -> bool:
        if path in changed_set or path in seen:
            return False
        seen.add(path)
        preview = read_confined_utf8(repo, path, max_bytes=preview_bytes)
        if preview is None:
            return False
        results.append(SupportingCandidate(path=path, relation=relation, preview=preview))
        return len(results) >= max_candidates

    for changed_file in changed_files:
        if time.monotonic() > deadline:
            break
        for imported in direct_import_paths(repo, changed_file):
            if _try_add(imported, "import"):
                return results
        for test_path in conventional_test_paths(changed_file):
            if _try_add(test_path, "test"):
                return results
    return results


@dataclass(frozen=True)
class ReviewPrefetchHints:
    """Advisory System 1 pre-dispatch hints, target triage classifications, and risk priority scores."""

    historical_context: dict[str, Any] | None = None
    supporting_files_by_group: Mapping[frozenset[str], tuple[dict[str, Any], ...]] = field(default_factory=dict)
    target_triages: Mapping[str, TargetTriage] = field(default_factory=dict)

    def _risk_score(self, target_id: str) -> float:
        triage = self.target_triages.get(target_id)
        return UNSCORED_NEUTRAL_RISK if triage is None or triage.fallback else triage.risk_score

    def order_targets(self, targets: Sequence[str], inventory_index: Mapping[str, int]) -> tuple[str, ...]:
        """Sort *targets* highest risk first; preserve inventory order on ties or when unscored."""
        if not self.target_triages:
            return tuple(targets)
        return tuple(sorted(targets, key=lambda target: (-self._risk_score(target), inventory_index.get(target, 0))))

    def group_priority(self, targets: Sequence[str], fallback_index: int) -> tuple[float, int]:
        """Priority key for ordering batches (highest max target risk first)."""
        if not self.target_triages or not targets:
            return (0.0, fallback_index)
        return (-max(map(self._risk_score, targets)), fallback_index)

    def group_weight(self, targets: Sequence[str]) -> float:
        """Risk-weighted tool-call budget weight for one batch (neutral medium weight when unscored)."""
        tiers = [
            "medium" if (triage := self.target_triages.get(target)) is None or triage.fallback else triage.risk_tier
            for target in targets
        ]
        return max((RISK_TIER_WEIGHTS[tier] for tier in tiers), default=RISK_TIER_WEIGHTS["medium"])

    def is_fast_tier_group(self, targets: Sequence[str]) -> bool:
        """Whether every target in *targets* safely qualifies for a fast/low-effort discovery tier."""
        return bool(targets) and all(
            (triage := self.target_triages.get(target)) is not None and triage.qualifies_for_fast_tier()
            for target in targets
        )

    def work_advisory_hints(self, targets: Sequence[str]) -> dict[str, Any] | None:
        """Build the bounded advisory hints payload for one investigation dispatch, or None."""
        target_set = frozenset(targets)
        # Follow-up work holds a subset of its parent group's targets; reuse matching parent hints.
        supporting = self.supporting_files_by_group.get(target_set) or next(
            (hints for group, hints in self.supporting_files_by_group.items() if target_set and target_set <= group),
            (),
        )
        hints = {"historical_context": self.historical_context, "supporting_files": list(supporting)}
        return {key: value for key, value in hints.items() if value} or None


def _partition_targets(
    target_diffs: Mapping[str, tuple[str, str]], precomputed: Mapping[str, TargetTriage] | None = None,
) -> tuple[dict[str, TargetTriage], list[tuple[str, str]], list[tuple[object, Mapping[str, DecisionQuestion]]]]:
    """Separate precomputed/hard-denied targets from targets queued for System 1 triage."""
    triages: dict[str, TargetTriage] = {}
    scored: list[tuple[str, str]] = []
    for target_id, (file_path, _diff) in target_diffs.items():
        if precomputed is not None and target_id in precomputed:
            triages[target_id] = precomputed[target_id]
        elif path_is_hard_denied(file_path):
            triages[target_id] = TargetTriage(
                target_id, file_path, PRIORITY_MAX_RISK, "high_critical", hard_denied=True,
            )
        else:
            scored.append((target_id, file_path))
    items: list[tuple[object, Mapping[str, DecisionQuestion]]] = [
        ({"path": path, "diff": target_diffs[tid][1]}, TARGET_TRIAGE_QUESTIONS) for tid, path in scored
    ]
    return triages, scored, items


def _triage_from_outcome(target_id: str, file_path: str, outcome: DecisionOutcome) -> TargetTriage:
    neutral = TargetTriage(target_id, file_path, UNSCORED_NEUTRAL_RISK, "medium", fallback=True)
    flagged = TargetTriage(target_id, file_path, PRIORITY_MAX_RISK, "high_critical", injection_flagged=True)
    match outcome:
        case FallbackError():
            return neutral
        case Abstained():
            return replace(flagged, model=outcome.response.model)
        case Decided() if injection_detected(outcome):
            return replace(flagged, model=outcome.response.model)
        case Decided():
            p_non_behavioral = outcome.noul("non_behavioral")
            risk, tier = outcome.score("defect_risk"), outcome.choice("risk_tier")
            if risk is None and p_non_behavioral is None:
                return replace(neutral, model=outcome.response.model)
            return TargetTriage(
                target_id, file_path, risk.score if risk is not None else (1.0 - (p_non_behavioral or 0.0)) * 4.0,
                _RISK_TIERS.get(tier.choice, "medium") if tier is not None else "medium",
                p_non_behavioral, outcome.noul("cross_file_contract"), model=outcome.response.model,
            )
        case _:
            assert_never(outcome)


async def triage_targets(
    *,
    client: System1Client,
    target_diffs: Mapping[str, tuple[str, str]],
    session_id: str | None = None,
    remaining_s: float | None = None,
) -> tuple[dict[str, TargetTriage], tuple[DecisionUsage, ...]]:
    """Score non-hard-denied targets in one parallel pass; return triages plus any unbilled usage."""
    ready = client.with_remaining_budget(remaining_s)
    if ready is None:
        return {}, ()
    triages, scored, items = _partition_targets(target_diffs)
    has_recorder = get_current_recorder() is not None
    outcomes = await ready.evaluate_many(items, session_id=session_id, record_usage=has_recorder)
    for (target_id, file_path), outcome in zip(scored, outcomes, strict=True):
        triages[target_id] = _triage_from_outcome(target_id, file_path, outcome)
    pending = () if has_recorder else tuple(o.response.usage for o in outcomes if isinstance(o, Decided | Abstained))
    return triages, pending


def _historical_hint(outcomes: Mapping[str, DecisionOutcome]) -> dict[str, Any] | None:
    fields = {
        name: {"substantive": p >= HISTORICAL_SUBSTANTIVE_THRESHOLD, "probability": round(p, 4)}
        for name, outcome in outcomes.items()
        if (decided := usable(outcome)) is not None and (p := decided.noul("substantive_intent")) is not None
    }
    if not fields:
        return None
    substantive = any(entry["substantive"] for entry in fields.values())
    return {"advisory": "fetch_recommended" if substantive else "likely_boilerplate", "fields": fields}


def _rank_supporting(
    groups: Sequence[tuple[str, ...]], scored: Sequence[tuple[int, SupportingCandidate, DecisionOutcome]],
) -> dict[frozenset[str], tuple[dict[str, Any], ...]]:
    ranked: dict[int, list[tuple[float, float, SupportingCandidate]]] = {}
    for group_idx, candidate, outcome in scored:
        decided = usable(outcome)
        p = None if decided is None else decided.noul("relevant_to_diff")
        if decided is None or p is None or p < SUPPORTING_RELEVANCE_THRESHOLD:
            continue
        score = decided.score("relevance_score")
        ranked.setdefault(group_idx, []).append((p * 3.0 if score is None else score.score, p, candidate))
    return {
        frozenset(groups[idx]): tuple(
            {"path": candidate.path, "relation": candidate.relation, "relevance": round(p, 4)}
            for _score, p, candidate in sorted(entries, key=lambda e: (-e[0], -e[1], e[2].path))[:MAX_SUPPORTING_HINTS]
        )
        for idx, entries in ranked.items()
    }


async def prepare_review_prefetch_hints(
    *,
    client: System1Client,
    repo: Path,
    target_diffs: Mapping[str, tuple[str, str]],
    groups: Sequence[tuple[str, ...]],
    historical_fields: Mapping[str, bytes],
    session_id: str | None = None,
    remaining_s: float | None = None,
    precomputed_triages: Mapping[str, TargetTriage] | None = None,
) -> ReviewPrefetchHints:
    """Evaluate targets, historical context, and supporting files in one parallel System 1 pass."""
    ready = client.with_remaining_budget(remaining_s)
    if ready is None:
        return ReviewPrefetchHints()
    excerpts = [(
        list(dict.fromkeys(target_diffs[t][0] for t in group if t in target_diffs)),
        truncate_utf8_to_budget("\n".join(target_diffs[t][1] for t in group if t in target_diffs),
                                GROUP_DIFF_EXCERPT_MAX_BYTES),
    ) for group in groups]
    # Discover confined supporting candidates off the event loop so timers/host tools stay responsive.
    candidates = await anyio.to_thread.run_sync(
        lambda: [collect_supporting_candidates(repo, files) for files, _ in excerpts],
    )
    slots = [(idx, candidate) for idx, group_candidates in enumerate(candidates) for candidate in group_candidates]
    triages, scored, items = _partition_targets(target_diffs, precomputed_triages)
    # Author text stays host-side; only advisory scores surface.
    historical = {
        name: truncate_utf8_to_budget(raw.decode("utf-8", errors="replace"), HISTORICAL_EXCERPT_MAX_BYTES)
        for name, raw in sorted(historical_fields.items()) if raw
    }
    items += [({"field": name, "text": text}, HISTORICAL_CONTEXT_QUESTIONS) for name, text in historical.items()]
    items += [({
        "changed_files": excerpts[idx][0], "diff_excerpt": excerpts[idx][1], "supporting_file": candidate.path,
        "relation": candidate.relation, "supporting_preview": candidate.preview,
    }, SUPPORTING_FILE_QUESTIONS) for idx, candidate in slots]
    outcomes = iter(await ready.evaluate_many(items, session_id=session_id))
    for target_id, file_path in scored:
        triages[target_id] = _triage_from_outcome(target_id, file_path, next(outcomes))
    historical_hint = _historical_hint({name: next(outcomes) for name in historical})
    supporting = _rank_supporting(groups, [(idx, candidate, next(outcomes)) for idx, candidate in slots])
    has_scored = any(not triage.fallback for triage in triages.values())
    return ReviewPrefetchHints(historical_hint, supporting, triages if has_scored else {})



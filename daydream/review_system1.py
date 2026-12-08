"""Committed-review System 1 rubrics and passes: target triage, prefetch hints, claim triage, cross-assignment.

Also the fast-tier spec and the review confidence/risk scorers (#1970-#1973, #2043, #2050). Every hint is
advisory and confined to repository paths; every pass fails open to deterministic order. Only an opt-in gate
may act on a calibrated fast path. Rubric wording is calibrated: change it only with a fresh shadow
calibration (``daydream-research calibrate-system1``).
"""

from __future__ import annotations

import logging
import math
import time
from dataclasses import asdict, dataclass, field
from itertools import combinations, islice
from typing import TYPE_CHECKING, Annotated, Literal

import anyio
from pydantic import BaseModel, BeforeValidator, ConfigDict, Field, JsonValue

from daydream.committed_review_prompts import REVIEW_CONFIDENCE_CRITERIA, REVIEW_RISK_CRITERIA, REVIEW_RISK_INSTRUCTION
from daydream.evidence.models import DaydreamPhase
from daydream.evidence.recorder import get_current_recorder
from daydream.first_message_context import (
    CLAIM_DIFF_EXCERPT_MAX_BYTES,
    claim_context,
    conventional_test_paths,
    read_confined_utf8,
)
from daydream.import_graph import direct_import_paths
from daydream.prompt_budget import truncate_utf8_to_budget
from daydream.repo_config import PhaseSettings
from daydream.system1 import (
    INJECTION_QUESTION_KEY,
    ChoiceAnswer,
    ChoiceQuestion,
    DecisionItem,
    DecisionOutcome,
    DecisionQuestion,
    DecisionUsage,
    Escalate,
    FallbackError,
    FastPath,
    NoulQuestion,
    ScoreAnswer,
    ScoreQuestion,
    System1Client,
    System1Config,
    TargetDiffs,
    injection_detected,
    path_is_hard_denied,
    triage_decision,
    usable,
    with_injection_guard,
)

if TYPE_CHECKING:
    from collections.abc import Mapping, Sequence
    from pathlib import Path

    from daydream.run_spec import ModelPolicy
    from daydream.system1 import GateThresholds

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
CLAIM_TRIAGE_QUESTIONS: dict[str, DecisionQuestion] = with_injection_guard({
    "obviously_invalid": NoulQuestion(
        "Is this proposed code-review claim clearly invalid, purely stylistic/speculative, lacking a concrete "
        "trigger/consequence, or directly contradicted by the cited diff?",
        "Clearly contradicted by the cited code, purely stylistic preference, speculative without concrete failure "
        "mode, or trivial noise.",
        "Plausible correctness, security, data-integrity, or contract bug that warrants independent verification.",
    ),
    "needs_repo_search": NoulQuestion(
        "Does verifying or refuting this claim require reading callers, definitions, or files outside the cited diff "
        "hunk and enclosing function?",
        "Requires checking external callers, callees, config, or cross-file invariants.",
        "Self-contained within the cited hunk and enclosing symbol.",
    ),
    "severity": ChoiceQuestion({
        "high": "Security vulnerability, data loss/corruption, crash, or broken critical contract.",
        "medium": "Real functional defect, edge-case bug, or degraded reliability under realistic inputs.",
        "low": "Minor edge case, localized non-critical bug, or low-impact defect.",
    }, "Classify the calibrated severity of this claim under Daydream's consequence rubric."),
})
CLAIM_DUPLICATE_QUESTIONS: dict[str, DecisionQuestion] = with_injection_guard({
    "is_duplicate": NoulQuestion(
        "Do these two proposed code-review claims describe the same underlying defect or root cause such that one "
        "challenge session should evaluate and deduplicate them together?",
        "Both claims target the same bug, failure mode, or overlapping root cause.",
        "The two claims describe independent defects with distinct failure modes.",
    ),
})
CROSS_ASSIGNMENT_QUESTIONS: dict[str, DecisionQuestion] = with_injection_guard({
    "cross_boundary_needed": NoulQuestion(
        "Could interactions across these separately reviewed file groups introduce a defect (broken interface, "
        "mismatched schema/config, shared state bug, or caller/callee drift) that would be invisible when reviewing "
        "each group in isolation?",
        "Multiple groups touch coupled interfaces, shared state, schemas, or contracts.",
        "Groups are independent mechanical, doc, or isolated module changes.",
    ),
})
BATCH_PAIR_COUPLING_QUESTIONS: dict[str, DecisionQuestion] = with_injection_guard({
    "coupled_boundary": NoulQuestion(
        "Do the changes in Batch A and Batch B share an interface, invariant, schema, configuration contract, or "
        "shared state boundary that should be cross-checked together?",
        "Batch A and Batch B modify interacting APIs, types, callers/callees, or shared state.",
        "Batch A and Batch B are independent changes with no meaningful cross-batch interaction.",
    ),
})
MAX_SUPPORTING_CANDIDATES, MAX_SUPPORTING_HINTS, SUPPORTING_PREVIEW_MAX_BYTES = 12, 3, 2048
GROUP_DIFF_EXCERPT_MAX_BYTES, HISTORICAL_EXCERPT_MAX_BYTES, CROSS_SUMMARY_DIFF_PER_BATCH_BYTES = 8192, 16384, 2048
SUPPORTING_RELEVANCE_THRESHOLD, HISTORICAL_SUBSTANTIVE_THRESHOLD = 0.40, 0.35
# Hard-denied or injection-flagged targets outrank 0..4 defect_risk; an unscored target keeps neutral-high priority.
PRIORITY_MAX_RISK, UNSCORED_NEUTRAL_RISK = 5.0, 3.0
FAST_TIER_CROSS_FILE_MAX, FAST_TIER_RISK_SCORE_MAX, SKIP_TIER_RISK_SCORE_MAX = 0.25, 2.0, 1.0
CLAIM_DUPLICATE_THRESHOLD, MAX_DUPLICATE_PAIRS = 0.80, 16
MAX_BATCH_PAIR_CHECKS, MAX_FOCUSED_CROSS_PAIRS, CROSS_PAIR_COUPLING_THRESHOLD = 12, 4, 0.25
_CANDIDATE_SCAN_WALL_BUDGET_S = 2.0
type RiskTier = Literal["mechanical", "low", "medium", "high_critical"]
type SeverityLevel = Literal["high", "medium", "low"]
RISK_TIER_WEIGHTS: Mapping[RiskTier, float] = {"mechanical": 1.0, "low": 1.5, "medium": 3.0, "high_critical": 5.0}
_RISK_TIERS: Mapping[str, RiskTier] = {str(tier): tier for tier in RISK_TIER_WEIGHTS}
_SEVERITIES: Mapping[str, SeverityLevel] = {"high": "high", "medium": "medium", "low": "low"}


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
        cross = self.p_cross_file
        return not (self.hard_denied or self.injection_flagged or self.fallback) and self.risk_tier in (
            "mechanical", "low") and self.risk_score < FAST_TIER_RISK_SCORE_MAX and (
            cross is None or cross <= FAST_TIER_CROSS_FILE_MAX)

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


def resolve_fast_phase_spec(models: ModelPolicy, system1_config: System1Config, phase: Literal["review", "arbiter"],
                            *, hosted: bool) -> tuple[str, str | None, str | None] | None:
    """Optional fast ``(backend, model, effort)``: host environment over ``[phases.<phase>_fast]``."""
    override = system1_config.fast.review if phase == "review" else system1_config.fast.arbiter
    file_fast = PhaseSettings() if hosted else models.repo.phases.get(f"{phase}_fast", PhaseSettings())
    backend = override.backend or file_fast.backend
    model, effort = override.model or file_fast.model, override.effort or file_fast.reasoning_effort
    if not (system1_config.client.enabled and (backend or model or effort)):
        return None
    base_backend = models.backend(phase)
    backend = backend or base_backend
    if hosted and backend != "pi":
        from daydream.hosted_review import UnsupportedHostedPolicy  # noqa: PLC0415 -- hosted-only refusal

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


def collect_supporting_candidates(
    repo: Path, changed_files: Sequence[str], *, max_candidates: int = MAX_SUPPORTING_CANDIDATES,
    preview_bytes: int = SUPPORTING_PREVIEW_MAX_BYTES,
) -> list[SupportingCandidate]:
    """Bounded, confined unchanged neighbor files (direct imports and conventional tests)."""
    seen, results = set(changed_files), list[SupportingCandidate]()
    deadline = time.monotonic() + _CANDIDATE_SCAN_WALL_BUDGET_S
    for changed_file in changed_files:
        if time.monotonic() > deadline:
            break
        related: list[tuple[str, Relation]] = [*((p, "import") for p in direct_import_paths(repo, changed_file)),
                                               *((p, "test") for p in conventional_test_paths(changed_file))]
        for path, relation in related:
            preview = None if path in seen else read_confined_utf8(repo, path, max_bytes=preview_bytes)
            seen.add(path)
            if preview is not None:
                results.append(SupportingCandidate(path, relation, preview))
                if len(results) >= max_candidates:
                    return results
    return results


@dataclass(frozen=True)
class ReviewPrefetchHints:
    """Advisory pre-dispatch hints and the target triages that order, weight and route discovery."""

    historical_context: dict[str, JsonValue] | None = None
    supporting_files_by_group: Mapping[frozenset[str], tuple[dict[str, JsonValue], ...]] = field(default_factory=dict)
    target_triages: Mapping[str, TargetTriage] = field(default_factory=dict)

    def _risk(self, target: str) -> float:
        triage = self.target_triages.get(target)
        return UNSCORED_NEUTRAL_RISK if triage is None else triage.risk_score

    def order_targets(self, targets: Sequence[str], inventory_index: Mapping[str, int]) -> tuple[str, ...]:
        """Highest risk first; inventory order on ties or when unscored."""
        if not self.target_triages:
            return tuple(targets)
        return tuple(sorted(targets, key=lambda target: (-self._risk(target), inventory_index.get(target, 0))))

    def group_priority(self, targets: Sequence[str], fallback_index: int) -> tuple[float, int]:
        return (-max(map(self._risk, targets), default=0.0) if self.target_triages else 0.0, fallback_index)

    def group_weight(self, targets: Sequence[str]) -> float:
        tiers = [t.risk_tier if (t := self.target_triages.get(target)) else "medium" for target in targets]
        return max(map(RISK_TIER_WEIGHTS.__getitem__, tiers), default=RISK_TIER_WEIGHTS["medium"])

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
    outcomes = await client.evaluate_many(list(scored.values()), session_id=session_id, record_usage=has_recorder)
    triages |= {tid: _target_triage(outcome) for tid, outcome in zip(scored, outcomes, strict=True)}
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
    outcomes = iter(await client.evaluate_many(items, session_id=session_id))
    historical_hint = _historical_hint({name: next(outcomes) for name in historical})
    ranked: dict[int, list[tuple[float, float, SupportingCandidate]]] = {}
    for (idx, candidate), outcome in zip(slots, outcomes, strict=True):
        decided = usable(outcome)
        if decided and (p := decided.noul("relevant_to_diff")) is not None and p >= SUPPORTING_RELEVANCE_THRESHOLD:
            score = decided.score("relevance_score")
            ranked.setdefault(idx, []).append((p * 3.0 if score is None else score.score, p, candidate))
    supporting: dict[frozenset[str], tuple[dict[str, JsonValue], ...]] = {frozenset(groups[idx]): tuple(
        {"path": c.path, "relation": c.relation, "relevance": round(p, 4)}
        for _, p, c in sorted(entries, key=lambda e: (-e[0], -e[1], e[2].path))[:MAX_SUPPORTING_HINTS])
        for idx, entries in ranked.items()}
    return ReviewPrefetchHints(historical_hint, supporting, target_triages or {})


async def _score_review(client: System1Client, packet: Mapping[str, object], questions: Mapping[str, DecisionQuestion],
                        *, session_id: str | None, remaining_s: float | None) -> tuple[
                            ScoreAnswer | ChoiceAnswer, dict[str, JsonValue]] | None:
    """One standalone review-level scorer: ``(answer, sealed_meta)`` or ``None`` when skipped or unusable."""
    label = next(iter(questions))
    if (ready := client.with_remaining_budget(remaining_s)) is None:
        logger.warning("daydream system1: %s skipped (remaining budget exhausted)", label)
        return None
    outcome = await ready.evaluate(packet, questions, phase=DaydreamPhase.CHALLENGE, session_id=session_id)
    decided = usable(outcome)
    answer = None if decided is None else decided.choice(label) or decided.score(label)
    if decided is None or answer is None:
        reason = outcome.reason if isinstance(outcome, FallbackError) else "refused, injection-flagged or missing"
        logger.warning("daydream system1: %s unusable (%s)", label, reason)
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


# --- Pre-challenge claim triage (#1972) ---

type _Text = Annotated[str, BeforeValidator(lambda value: value or "")]


class _View(BaseModel):
    model_config = ConfigDict(frozen=True, extra="ignore")


class ClaimPayloadView(_View):
    file: _Text = ""
    line: int | None = None
    severity: str | None = None
    claim: _Text = ""
    trigger: _Text = ""
    consequence: _Text = ""
    grounds: _Text = ""


class ClaimView(_View):
    """The claim fields System 1 reads; live claims and archived sealed claims both validate."""

    uid: str = ""
    revision: int = 0
    title: _Text = ""
    payload: ClaimPayloadView = Field(default_factory=ClaimPayloadView)


def build_claim_triage_state(
    claim: Mapping[str, object], *, cited_diff: str, enclosing_source: str = "",
) -> dict[str, JsonValue]:
    """The claim-triage state shared by live triage and shadow calibration."""
    view = ClaimView.model_validate(claim)
    return {"title": view.title, **view.payload.model_dump(),
            "cited_diff": truncate_utf8_to_budget(cited_diff, CLAIM_DIFF_EXCERPT_MAX_BYTES),
            "enclosing_source": enclosing_source}


@dataclass(frozen=True)
class ClaimTriage:
    """Calibrated pre-challenge triage of one pending claim revision."""

    revision: int
    p_invalid: float | None = None
    p_needs_repo_search: float | None = None
    calibrated_severity: SeverityLevel | None = None
    injection_flagged: bool = False
    fallback: bool = False
    model: str | None = None

    def qualifies_for_fast_challenge(self, *, search_max: float) -> bool:
        search = self.p_needs_repo_search
        return not (self.injection_flagged or self.fallback) and search is not None and search <= search_max

    def reject_decision(self, gates: GateThresholds) -> FastPath | Escalate:
        """Opt-in asymmetric host fast-rejection (never confirmation) of a clearly invalid local claim."""
        invalid, search = self.p_invalid, self.p_needs_repo_search
        return triage_decision({
            "gate_disabled": not gates.fast_reject_claims, "injection_flagged": self.injection_flagged,
            "fallback": self.fallback, "p_missing": invalid is None or search is None,
            "below_threshold": invalid is not None and invalid < gates.claim_reject_threshold,
            "needs_repo_search_above_max": search is not None and search > gates.local_challenge_search_max,
        }, model=self.model, probability=invalid, secondary=search, threshold=gates.claim_reject_threshold)


@dataclass(frozen=True)
class ChallengeTriagePlan:
    """Claim triages, duplicate clusters, and the 2-tier challenge routing they imply."""

    triages: Mapping[str, ClaimTriage] = field(default_factory=dict)
    duplicate_clusters: tuple[tuple[str, ...], ...] = ()
    search_max: float = 0.15

    def matching(self, uid: str, revision: int) -> ClaimTriage | None:
        """The triage of *uid* when it scored exactly this claim revision."""
        triage = self.triages.get(uid)
        return triage if triage is not None and triage.revision == revision else None

    def is_fast_challenge_group(self, claim_revisions: Mapping[str, int]) -> bool:
        return bool(claim_revisions) and all(
            (triage := self.matching(uid, rev)) is not None
            and triage.qualifies_for_fast_challenge(search_max=self.search_max) for uid, rev in claim_revisions.items())

    def plan_challenge_groups(self, available: Mapping[str, int], allowance_by_uid: Mapping[str, int],
                              size_by_uid: Mapping[str, int], *, max_bytes: int,
                              has_fast_backend: bool) -> list[dict[str, int]]:
        """Partition pending claims, keeping fitting duplicate clusters together and fast groups apart."""
        cluster_of: dict[str, tuple[str, ...]] = {}
        for cluster in self.duplicate_clusters:
            present = tuple(uid for uid in cluster if uid in available and self.matching(uid, available[uid]))
            cluster_of |= dict.fromkeys(present, present) if len(present) >= 2 else {}
        chunks: dict[tuple[bool, int], list[dict[str, int]]] = {}
        sizes: dict[tuple[bool, int], int] = {}
        for unit in dict.fromkeys(cluster_of.get(uid, (uid,)) for uid in available):
            revisions = {uid: available[uid] for uid in unit}
            bucket = (has_fast_backend and self.is_fast_challenge_group(revisions),
                      min(allowance_by_uid.get(uid, 0) for uid in unit))
            oversized = 1 + sum(size_by_uid[uid] for uid in unit) > max_bytes
            for sub in [(uid,) for uid in unit] if oversized else [unit]:
                sub_size = sum(size_by_uid[uid] for uid in sub)
                if bucket not in chunks or (chunks[bucket][-1] and sizes[bucket] + sub_size > max_bytes):
                    chunks.setdefault(bucket, []).append({})
                    sizes[bucket] = 1
                chunks[bucket][-1].update({uid: available[uid] for uid in sub})
                sizes[bucket] += sub_size
        return [group for bucket_groups in chunks.values() for group in bucket_groups]

    def work_advisory_hints(self, claim_revisions: Mapping[str, int]) -> dict[str, JsonValue] | None:
        matching = {uid: t for uid, rev in claim_revisions.items() if (t := self.matching(uid, rev)) is not None}
        severities = {uid: t.calibrated_severity for uid, t in matching.items() if t.calibrated_severity is not None}
        clusters: list[JsonValue] = [[*kept] for c in self.duplicate_clusters
                                     if len(kept := [uid for uid in c if uid in matching]) >= 2]
        hints: dict[str, JsonValue] = {"calibrated_severity": {**severities}, "possible_duplicate_clusters": clusters}
        return {key: value for key, value in hints.items() if value} or None

    def evidence(self, gates: GateThresholds) -> list[JsonValue]:
        """One JSON-safe fast-reject decision row per triaged claim (#2004)."""
        rows: list[JsonValue] = []
        for uid, triage in self.triages.items():
            decision = triage.reject_decision(gates)
            reasons: list[JsonValue] = list(decision.reasons) if isinstance(decision, Escalate) else []
            rows.append({"uid": uid, **{key: value for key, value in asdict(triage).items() if key != "model"},
                         "decision": "escalate" if reasons else "fast_reject", "reasons": reasons})
        return rows


def _claim_triage(revision: int, outcome: DecisionOutcome) -> ClaimTriage:
    if isinstance(outcome, FallbackError):
        return ClaimTriage(revision, fallback=True)
    if (decided := usable(outcome)) is None:
        return ClaimTriage(revision, injection_flagged=True, model=outcome.response.model)
    severity = decided.choice("severity")
    return ClaimTriage(revision, decided.noul("obviously_invalid"), decided.noul("needs_repo_search"),
                       None if severity is None else _SEVERITIES[severity.choice], model=decided.response.model)


def _connected_clusters(pairs: Sequence[tuple[str, str]]) -> tuple[tuple[str, ...], ...]:
    parent: dict[str, str] = {}

    def root(node: str) -> str:
        while parent.setdefault(node, node) != node:
            node = parent[node]
        return node

    for left, right in pairs:
        parent[root(left)] = root(right)
    members: dict[str, list[str]] = {}
    for node in list(parent):
        members.setdefault(root(node), []).append(node)
    return tuple(sorted(tuple(sorted(group)) for group in members.values() if len(group) >= 2))


def _claim_brief(claim: ClaimView) -> dict[str, JsonValue]:
    return {"title": claim.title, **claim.payload.model_dump(include={"line", "claim", "trigger"})}


async def prepare_challenge_triage(
    *, client: System1Client, repo: Path, pending_claims: Sequence[Mapping[str, object]],
    diff_by_file: Mapping[str, str], session_id: str | None = None,
) -> ChallengeTriagePlan:
    """Evaluate pending claims and bounded same-file duplicate pairs in one parallel pass."""
    claims = [ClaimView.model_validate(claim) for claim in pending_claims]
    contexts = await anyio.to_thread.run_sync(
        lambda: [claim_context(repo, claim.payload.model_dump(), diff_by_file) for claim in claims])
    by_file: dict[str, list[ClaimView]] = {}
    for claim in claims:
        by_file.setdefault(claim.payload.file, []).append(claim)
    pairs = list(islice((pair for group in by_file.values() for pair in combinations(group, 2)), MAX_DUPLICATE_PAIRS))
    items: list[DecisionItem] = [
        *((build_claim_triage_state(raw, cited_diff=diff, enclosing_source=enclosing), CLAIM_TRIAGE_QUESTIONS)
          for raw, (diff, enclosing) in zip(pending_claims, contexts, strict=True)),
        *(({"file": left.payload.file, "claim_a": _claim_brief(left), "claim_b": _claim_brief(right)},
           CLAIM_DUPLICATE_QUESTIONS) for left, right in pairs),
    ]
    outcomes = iter(await client.evaluate_many(items, phase=DaydreamPhase.CHALLENGE, session_id=session_id))
    triages = {claim.uid: _claim_triage(claim.revision, next(outcomes)) for claim in claims}
    matched = [(left.uid, right.uid) for (left, right), outcome in zip(pairs, outcomes, strict=True)
               if (decided := usable(outcome)) is not None
               and (decided.noul("is_duplicate") or 0.0) >= CLAIM_DUPLICATE_THRESHOLD]
    return ChallengeTriagePlan(triages, _connected_clusters(matched), client.config.gates.local_challenge_search_max)


# --- Cross-assignment gating (#1973): the host noop fails closed on any doubt ---


def build_cross_assignment_state(
    batch_files: Sequence[Sequence[str]], batch_excerpts: Sequence[str],
    edges_by_pair: Mapping[tuple[int, int], Sequence[tuple[str, str]]], admitted_claims: Sequence[Mapping[str, object]],
) -> dict[str, JsonValue]:
    """The PR-level cross-assignment state shared by live gating and shadow calibration."""
    claims = [ClaimView.model_validate(claim) for claim in admitted_claims[:24]]
    return {
        "batches": [{"batch": idx, "files": list(files), "diff_excerpt": batch_excerpts[idx]}
                    for idx, files in enumerate(batch_files)],
        "cross_batch_import_edges": [{"batch_a": a, "batch_b": b, "edges": [list(edge) for edge in edges]}
                                     for (a, b), edges in sorted(edges_by_pair.items())],
        "admitted_local_claims": [{"title": c.title, **c.payload.model_dump(include={"file", "severity"})}
                                  for c in claims],
    }


@dataclass(frozen=True)
class CoupledBatchPair:
    """One ranked cross-batch boundary candidate for focused cross_assignment review."""

    batch_a: int
    batch_b: int
    files_a: tuple[str, ...]
    files_b: tuple[str, ...]
    import_edges: tuple[tuple[str, str], ...]
    p_coupled: float
    excerpt_a: str
    excerpt_b: str

    def advisory_entry(self) -> dict[str, JsonValue]:
        return {"batch_a": self.batch_a, "batch_b": self.batch_b, "files_a": list(self.files_a),
                "files_b": list(self.files_b), "import_edges": [list(edge) for edge in self.import_edges],
                "coupling_probability": round(self.p_coupled, 4)}


@dataclass(frozen=True)
class CrossAssignmentPlan:
    """PR-level cross-batch defect risk and the focused boundary pairs."""

    p_cross_needed: float | None = None
    cross_batch_edge_count: int = 0
    import_graph_complete: bool = False
    focused_pairs: tuple[CoupledBatchPair, ...] = ()
    injection_flagged: bool = False
    model: str | None = None

    def qualifies_for_noop(self, *, gate_enabled: bool, threshold: float, unfinished_targets: int) -> bool:
        blocked = unfinished_targets > 0 or self.cross_batch_edge_count > 0 or self.injection_flagged
        return (gate_enabled and self.import_graph_complete and not blocked
                and self.p_cross_needed is not None and self.p_cross_needed < threshold)


def find_cross_batch_edges(
    batch_files: Sequence[Sequence[str]], import_graph: Mapping[str, set[str]],
) -> dict[tuple[int, int], list[tuple[str, str]]]:
    """Directed import edges crossing between distinct batches, keyed by ``(min_idx, max_idx)``."""
    batch_of = {path: idx for idx, files in reversed(list(enumerate(batch_files))) for path in files}
    edges_by_pair: dict[tuple[int, int], list[tuple[str, str]]] = {}
    for src, dst in sorted((src, dst) for src, dsts in import_graph.items() for dst in dsts):
        a, b = batch_of.get(src, -1), batch_of.get(dst, -1)
        if min(a, b) >= 0 and a != b:
            edges_by_pair.setdefault((min(a, b), max(a, b)), []).append((src, dst))
    return edges_by_pair


async def prepare_cross_assignment_plan(
    *, client: System1Client, batches: Sequence[TargetDiffs], import_graph: Mapping[str, set[str]],
    import_graph_complete: bool = False, admitted_claims: Sequence[Mapping[str, object]],
    session_id: str | None = None,
) -> CrossAssignmentPlan:
    """Score PR-level cross-batch risk and rank coupled batch pairs in one pass."""
    files = [tuple(dict.fromkeys(path for path, _ in batch.values())) for batch in batches]
    edges_by_pair = find_cross_batch_edges(files, import_graph)
    empty = CrossAssignmentPlan(cross_batch_edge_count=sum(map(len, edges_by_pair.values())),
                                import_graph_complete=import_graph_complete)
    if len(batches) < 2:
        return empty
    excerpts = [truncate_utf8_to_budget("\n".join(diff for _, diff in batch.values()),
                                        CROSS_SUMMARY_DIFF_PER_BATCH_BYTES) for batch in batches]
    ranked_edges = sorted(edges_by_pair, key=lambda pair: (-len(edges_by_pair[pair]), pair))
    rest = (pair for pair in combinations(range(len(batches)), 2) if pair not in edges_by_pair)
    pairs = list(islice([*ranked_edges, *rest], MAX_BATCH_PAIR_CHECKS))
    items: list[DecisionItem] = [
        (build_cross_assignment_state(files, excerpts, edges_by_pair, admitted_claims), CROSS_ASSIGNMENT_QUESTIONS),
        *(({"batch_a": {"index": a, "files": list(files[a]), "diff_excerpt": excerpts[a]},
            "batch_b": {"index": b, "files": list(files[b]), "diff_excerpt": excerpts[b]},
            "import_edges": [list(edge) for edge in edges_by_pair.get((a, b), ())]}, BATCH_PAIR_COUPLING_QUESTIONS)
          for a, b in pairs),
    ]
    pr_outcome, *pair_outcomes = await client.evaluate_many(items, phase=DaydreamPhase.REVIEW, session_id=session_id)
    if isinstance(pr_outcome, FallbackError):
        return empty
    ranked: list[CoupledBatchPair] = []
    for (a, b), outcome in zip(pairs, pair_outcomes, strict=True):
        edges = tuple(edges_by_pair.get((a, b), ()))
        # Deterministic import edges stay visible even if a pair call failed open.
        p = (1.0 if edges else None) if (decided := usable(outcome)) is None else decided.noul("coupled_boundary")
        if p is not None and (edges or p >= CROSS_PAIR_COUPLING_THRESHOLD):
            ranked.append(CoupledBatchPair(a, b, files[a], files[b], edges, p, excerpts[a], excerpts[b]))
    ranked.sort(key=lambda pair: (not pair.import_edges, -pair.p_coupled, pair.batch_a, pair.batch_b))
    return CrossAssignmentPlan(pr_outcome.noul("cross_boundary_needed"), empty.cross_batch_edge_count,
                               import_graph_complete, tuple(ranked[:MAX_FOCUSED_CROSS_PAIRS]),
                               injection_detected(pr_outcome), pr_outcome.response.model)

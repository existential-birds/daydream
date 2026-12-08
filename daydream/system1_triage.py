"""System 1 triage decisions, pre-challenge claim triage (#1972), and review-level scorers (#2043, #2050).

Claim triage scores pending claims and bounded same-file duplicate pairs; only an
opt-in, self-contained, clearly invalid claim may be host-rejected (never confirmed).
Every gate fails closed toward System 2 on errors, refusals, or injection flags.
"""

from __future__ import annotations

import logging
import math
from collections.abc import Callable, Mapping, Sequence
from dataclasses import asdict, dataclass, field
from itertools import combinations, islice
from typing import TYPE_CHECKING, Any, Literal, assert_never

import anyio

from daydream.evidence.models import DaydreamPhase
from daydream.first_message_context import CLAIM_DIFF_EXCERPT_MAX_BYTES, claim_context
from daydream.prompt_budget import truncate_utf8_to_budget
from daydream.system1 import (
    INJECTION_QUESTION_KEY,
    Abstained,
    ChoiceAnswer,
    Decided,
    DecisionOutcome,
    DecisionQuestion,
    FallbackError,
    ScoreAnswer,
    System1Client,
    injection_detected,
    usable,
)
from daydream.system1_questions import (
    CLAIM_DUPLICATE_QUESTIONS,
    CLAIM_TRIAGE_QUESTIONS,
    REVIEW_CONFIDENCE_QUESTIONS,
    REVIEW_RISK_QUESTIONS,
)

if TYPE_CHECKING:
    from pathlib import Path

    from daydream.system1 import GateThresholds

logger = logging.getLogger(__name__)

@dataclass(frozen=True)
class FastPath:
    """A gate's fast path is safe: the calibrated probability cleared its threshold."""

    model: str
    probability: float
    secondary: float
    threshold: float


@dataclass(frozen=True)
class Escalate:
    """System 2 handles the item; ``reasons`` names every failed gate condition."""

    reasons: tuple[str, ...]


type TriageDecision = FastPath | Escalate


def triage_decision(
    failed: Mapping[str, bool], *, model: str | None, probability: float | None, secondary: float | None,
    threshold: float,
) -> TriageDecision:
    """FastPath only when no named condition failed and every probability is present."""
    reasons = tuple(reason for reason, hit in failed.items() if hit)
    if reasons or model is None or probability is None or secondary is None:
        return Escalate(reasons or ("p_missing",))
    return FastPath(model, probability, secondary, threshold)


# --- Pre-challenge claim triage, duplicate clustering, and 2-tier arbiter routing ---

SeverityLevel = Literal["high", "medium", "low"]
_SEVERITY_LEVELS: Mapping[str, SeverityLevel] = {"high": "high", "medium": "medium", "low": "low"}
CLAIM_DUPLICATE_THRESHOLD = 0.80
MAX_DUPLICATE_PAIRS = 16
FAST_CHALLENGE_CALL_CAP = 6


@dataclass(frozen=True)
class ClaimTriage:
    """Calibrated System 1 pre-challenge triage for one pending claim revision."""

    revision: int
    p_invalid: float | None = None
    p_needs_repo_search: float | None = None
    calibrated_severity: SeverityLevel | None = None
    injection_flagged: bool = False
    fallback: bool = False
    model: str | None = None

    def qualifies_for_fast_challenge(self, *, search_max: float) -> bool:
        """Whether this self-contained local claim can use the fast/low-effort arbiter tier."""
        search = self.p_needs_repo_search
        return not (self.injection_flagged or self.fallback) and search is not None and search <= search_max

    def reject_decision(self, gates: GateThresholds) -> TriageDecision:
        """Opt-in asymmetric host fast-rejection (never confirmation) of a clearly invalid local claim."""
        invalid, search = self.p_invalid, self.p_needs_repo_search
        return triage_decision({
            "gate_disabled": not gates.fast_reject_claims,
            "injection_flagged": self.injection_flagged,
            "fallback": self.fallback,
            "p_missing": invalid is None or search is None,
            "below_threshold": invalid is not None and invalid < gates.claim_reject_threshold,
            "needs_repo_search_above_max": search is not None and search > gates.local_challenge_search_max,
        }, model=self.model, probability=invalid, secondary=search, threshold=gates.claim_reject_threshold)


@dataclass(frozen=True)
class ChallengeTriagePlan:
    """Host System 1 pre-challenge triage, duplicate clusters, and 2-tier routing plan."""

    triages: Mapping[str, ClaimTriage] = field(default_factory=dict)
    duplicate_clusters: tuple[tuple[str, ...], ...] = ()

    def _matching(self, uid: str, revision: int) -> ClaimTriage | None:
        triage = self.triages.get(uid)
        return triage if triage is not None and triage.revision == revision else None

    def calibrated_severities_by_revision(self) -> dict[tuple[str, int], str]:
        return {
            (uid, triage.revision): triage.calibrated_severity
            for uid, triage in self.triages.items()
            if triage.calibrated_severity is not None
        }

    def is_fast_challenge_group(self, claim_revisions: Mapping[str, int], *, search_max: float) -> bool:
        return bool(claim_revisions) and all(
            (triage := self._matching(uid, rev)) is not None
            and triage.qualifies_for_fast_challenge(search_max=search_max)
            for uid, rev in claim_revisions.items()
        )

    def _units(self, available: Mapping[str, int]) -> list[tuple[str, ...]]:
        """Atomic routing units: each matching-revision duplicate cluster stays together; others are singletons."""
        cluster_of: dict[str, tuple[str, ...]] = {}
        for cluster in self.duplicate_clusters:
            present = tuple(uid for uid in cluster if uid in available and self._matching(uid, available[uid]))
            if len(present) >= 2:
                cluster_of.update(dict.fromkeys(present, present))
        units: list[tuple[str, ...]] = []
        for uid in available:
            if not any(uid in unit for unit in units):
                units.append(cluster_of.get(uid, (uid,)))
        return units

    def plan_challenge_groups(
        self,
        available: Mapping[str, int],
        *,
        allowance_by_uid: Mapping[str, int],
        size_by_uid: Mapping[str, int],
        max_bytes: int,
        has_fast_backend: bool,
        search_max: float,
    ) -> list[dict[str, int]]:
        """Partition pending claims keeping duplicate clusters together and separating fast groups."""
        chunks: dict[tuple[bool, int], list[dict[str, int]]] = {}
        sizes: dict[tuple[bool, int], int] = {}
        for unit in self._units(available):
            revisions = {uid: available[uid] for uid in unit}
            fast = has_fast_backend and self.is_fast_challenge_group(revisions, search_max=search_max)
            bucket = (fast, min(allowance_by_uid.get(uid, 0) for uid in unit))
            oversized = len(unit) > 1 and 1 + sum(size_by_uid[uid] for uid in unit) > max_bytes
            for sub in [(uid,) for uid in unit] if oversized else [unit]:
                sub_size = sum(size_by_uid[uid] for uid in sub)
                if bucket not in chunks or (chunks[bucket][-1] and sizes[bucket] + sub_size > max_bytes):
                    chunks.setdefault(bucket, []).append({})
                    sizes[bucket] = 1
                chunks[bucket][-1].update({uid: available[uid] for uid in sub})
                sizes[bucket] += sub_size
        return [group for bucket_groups in chunks.values() for group in bucket_groups]

    def work_advisory_hints(self, claim_revisions: Mapping[str, int]) -> dict[str, Any] | None:
        matching = {uid: t for uid, rev in claim_revisions.items() if (t := self._matching(uid, rev)) is not None}
        severities = {uid: t.calibrated_severity for uid, t in matching.items() if t.calibrated_severity is not None}
        clusters = [kept for c in self.duplicate_clusters if len(kept := [uid for uid in c if uid in matching]) >= 2]
        hints = {"calibrated_severity": severities, "possible_duplicate_clusters": clusters}
        return {key: value for key, value in hints.items() if value} or None

    def evidence(self, gates: GateThresholds) -> list[dict[str, Any]]:
        """One JSON-safe fast-reject decision row per triaged claim (#2004)."""
        rows: list[dict[str, Any]] = []
        for uid, triage in self.triages.items():
            row = {"uid": uid, **{key: value for key, value in asdict(triage).items() if key != "model"}}
            match triage.reject_decision(gates):
                case FastPath():
                    rows.append({**row, "decision": "fast_reject", "reasons": []})
                case Escalate(reasons=reasons):
                    rows.append({**row, "decision": "escalate", "reasons": list(reasons)})
                case unreachable:
                    assert_never(unreachable)
        return rows


def _claim_triage(revision: int, outcome: DecisionOutcome) -> ClaimTriage:
    match outcome:
        case FallbackError():
            return ClaimTriage(revision, fallback=True)
        case Abstained():
            return ClaimTriage(revision, injection_flagged=True, model=outcome.response.model)
        case Decided() if injection_detected(outcome):
            return ClaimTriage(revision, injection_flagged=True, model=outcome.response.model)
        case Decided():
            severity = outcome.choice("severity")
            return ClaimTriage(
                revision, outcome.noul("obviously_invalid"), outcome.noul("needs_repo_search"),
                _SEVERITY_LEVELS.get(severity.choice) if severity is not None else None, model=outcome.response.model,
            )
        case _:
            assert_never(outcome)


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


def build_claim_triage_state(
    claim: Mapping[str, Any], *, cited_diff: str, enclosing_source: str = "",
) -> dict[str, Any]:
    """Build the canonical System 1 claim-triage state shared by live triage and shadow calibration."""
    raw_payload = claim.get("payload")
    payload: Mapping[str, Any] = raw_payload if isinstance(raw_payload, Mapping) else claim
    return {
        "title": claim.get("title") or "",
        "file": payload.get("file") or "",
        "line": payload.get("line"),
        "severity": payload.get("severity"),
        **{key: payload.get(key) or "" for key in ("claim", "trigger", "consequence", "grounds")},
        "cited_diff": truncate_utf8_to_budget(cited_diff, CLAIM_DIFF_EXCERPT_MAX_BYTES),
        "enclosing_source": enclosing_source,
    }


def _claim_brief(claim: Mapping[str, Any]) -> dict[str, Any]:
    payload = claim["payload"]
    return {"title": claim.get("title", ""), "line": payload.get("line"), "claim": payload.get("claim", ""),
            "trigger": payload.get("trigger", "")}


async def prepare_challenge_triage(
    *,
    client: System1Client,
    repo: Path,
    pending_claims: Sequence[Mapping[str, Any]],
    diff_by_file: Mapping[str, str],
    session_id: str | None = None,
    remaining_s: float | None = None,
) -> ChallengeTriagePlan:
    """Evaluate pending claims + bounded same-file duplicate pairs in one parallel System 1 pass."""
    ready = client.with_remaining_budget(remaining_s)
    if not pending_claims or ready is None:
        return ChallengeTriagePlan()
    contexts = await anyio.to_thread.run_sync(
        lambda: [claim_context(repo, claim["payload"], diff_by_file) for claim in pending_claims],
    )
    by_file: dict[str, list[Mapping[str, Any]]] = {}
    for claim in pending_claims:
        by_file.setdefault(str(claim["payload"]["file"]), []).append(claim)
    same_file_pairs = (pair for claims in by_file.values() for pair in combinations(claims, 2))
    pairs = list(islice(same_file_pairs, MAX_DUPLICATE_PAIRS))
    items: list[tuple[object, Mapping[str, DecisionQuestion]]] = [
        *((build_claim_triage_state(claim, cited_diff=diff, enclosing_source=enclosing), CLAIM_TRIAGE_QUESTIONS)
          for claim, (diff, enclosing) in zip(pending_claims, contexts, strict=True)),
        *(({"file": left["payload"]["file"], "claim_a": _claim_brief(left), "claim_b": _claim_brief(right)},
           CLAIM_DUPLICATE_QUESTIONS) for left, right in pairs),
    ]
    outcomes = iter(await ready.evaluate_many(items, phase=DaydreamPhase.CHALLENGE, session_id=session_id))
    triages = {str(claim["uid"]): _claim_triage(int(claim["revision"]), next(outcomes)) for claim in pending_claims}
    matched = [
        (str(left["uid"]), str(right["uid"]))
        for (left, right), outcome in zip(pairs, outcomes, strict=True)
        if (decided := usable(outcome)) is not None
        and (p := decided.noul("is_duplicate")) is not None and p >= CLAIM_DUPLICATE_THRESHOLD
    ]
    return ChallengeTriagePlan(triages=triages, duplicate_clusters=_connected_clusters(matched))


# --- Review-level confidence (#2043) and risk (#2050) scoring ---


async def _score_review[A: (ScoreAnswer, ChoiceAnswer)](
    client: System1Client, packet: Mapping[str, Any], questions: Mapping[str, DecisionQuestion],
    extract: Callable[[Decided], A | None], *, session_id: str | None, remaining_s: float | None,
) -> tuple[A, dict[str, Any]] | None:
    """Evaluate one standalone review-level scorer and return ``(answer, sealed_meta)`` or ``None``."""
    label = next(iter(questions))
    ready = client.with_remaining_budget(remaining_s)
    if ready is None:
        logger.warning("daydream system1: %s skipped (remaining budget exhausted)", label)
        return None
    outcome = await ready.evaluate(packet, questions, phase=DaydreamPhase.CHALLENGE, session_id=session_id)
    decided = usable(outcome)
    answer = None if decided is None else extract(decided)
    if decided is None or answer is None:
        reason = outcome.reason if isinstance(outcome, FallbackError) else "refused, injection-flagged or missing"
        logger.warning("daydream system1: %s unusable (%s)", label, reason)
        return None
    return answer, {
        "model": decided.response.model,
        "injection_probability": decided.noul(INJECTION_QUESTION_KEY),
        "usage": decided.response.usage.to_usage_dict(),
        **({"probabilities": dict(answer.probabilities)} if answer.probabilities else {}),
    }


async def score_review_confidence(
    *, client: System1Client, packet: Mapping[str, Any], session_id: str | None = None,
    remaining_s: float | None = None,
) -> tuple[int, dict[str, Any]] | None:
    """Score merge readiness (0-4) with System 1 and return ``(score, calibration_meta)`` or ``None``."""
    scored = await _score_review(
        client, packet, REVIEW_CONFIDENCE_QUESTIONS, lambda d: d.score("merge_readiness"),
        session_id=session_id, remaining_s=remaining_s,
    )
    if scored is None:
        return None
    answer, meta = scored
    return max(0, min(4, math.floor(answer.score + 0.5))), {**meta, "score": answer.score}


async def score_review_risk(
    *, client: System1Client, packet: Mapping[str, Any], session_id: str | None = None,
    remaining_s: float | None = None,
) -> tuple[str, dict[str, Any]] | None:
    """Rate inherent change risk with System 1 and return ``(level, calibration_meta)`` or ``None``."""
    scored = await _score_review(
        client, packet, REVIEW_RISK_QUESTIONS, lambda d: d.choice("change_risk"),
        session_id=session_id, remaining_s=remaining_s,
    )
    if scored is None:
        return None
    answer, meta = scored
    return answer.choice, {**meta, "choice": answer.choice}

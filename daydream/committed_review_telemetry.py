"""Committed-review telemetry projection, claim provenance tracking, and scheduler phase events."""

from __future__ import annotations

from collections.abc import Mapping
from copy import deepcopy
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

from daydream.evidence.models import DaydreamPhase

if TYPE_CHECKING:
    from collections.abc import Callable, Sequence

    from daydream.evidence.recorder import EvidenceRecorder
    from daydream.producer_provenance import RunTelemetryIdentity

type EvidenceContext = tuple[str | None, str | None]


def resolve_telemetry(
    hosted_telemetry: RunTelemetryIdentity | None,
    spec_telemetry: RunTelemetryIdentity | None,
) -> RunTelemetryIdentity | None:
    """Resolve effective telemetry from hosted policy and RunSpec, refusing non-equal conflicts."""
    if hosted_telemetry is not None and spec_telemetry is not None and hosted_telemetry != spec_telemetry:
        raise ValueError("conflicting telemetry identities on hosted_policy and spec.evidence")
    return hosted_telemetry if hosted_telemetry is not None else spec_telemetry


def _root_recorder(recorder: EvidenceRecorder | None) -> EvidenceRecorder | None:
    """Walk parent pointers to the run's root evidence recorder."""
    current = recorder
    while current is not None and current.parent is not None:
        current = current.parent
    return current


def capture_evidence_context(recorder: EvidenceRecorder | None) -> Callable[[], EvidenceContext]:
    """Capture a work item's live recorder reference for callbacks running outside its task ContextVar."""
    if recorder is None:
        return lambda: (None, None)
    return lambda: (recorder.trajectory_id, recorder.active_invocation_id)


def resolve_admit_origin(
    evidence_context: Callable[[], EvidenceContext] | None,
    origin: EvidenceContext | None,
    *,
    salvage: bool,
) -> EvidenceContext:
    """Resolve originating ``(trajectory_id, invocation_id)`` for live admission or salvage."""
    if salvage and origin is not None:
        return origin
    return evidence_context() if evidence_context is not None else (None, None)


class ClaimProvenanceTracker:
    """Track originating ``(trajectory_id, invocation_id)`` for claims, revisions, and verdicts."""

    def __init__(self) -> None:
        self._created: dict[str, EvidenceContext] = {}
        self._revised: dict[str, EvidenceContext] = {}
        self._verdicts: dict[tuple[str, int, str], EvidenceContext] = {}

    def record_admission(
        self,
        origin: EvidenceContext,
        *,
        work_id: str,
        verdicts: Mapping[str, Mapping[str, Any]],
        claims: Mapping[str, Mapping[str, Any]],
        revised: Sequence[str],
    ) -> None:
        """Record provenance after atomic installation succeeds."""
        for uid, verdict in verdicts.items():
            self._verdicts[(uid, int(verdict["revision"]), work_id)] = origin
        for uid in revised:
            if claims[uid]["revision"] == 1:
                self._created[uid] = origin
            self._revised[uid] = origin

    def created(self, uid: str) -> EvidenceContext:
        """Originating ``(trajectory_id, invocation_id)`` when revision 1 was proposed."""
        return self._created.get(uid, (None, None))

    def revised(self, uid: str) -> EvidenceContext:
        """Originating ``(trajectory_id, invocation_id)`` of the latest semantic revision."""
        return self._revised.get(uid, (None, None))

    def verdict(self, uid: str, revision: int, work_id: str) -> EvidenceContext:
        """Originating ``(trajectory_id, invocation_id)`` of one challenge verdict."""
        return self._verdicts.get((uid, revision, work_id), (None, None))


def _project_verdict(
    uid: str,
    verdict: Mapping[str, Any],
    claim_provenance: ClaimProvenanceTracker | None,
) -> dict[str, Any]:
    revision = int(verdict["revision"])
    work_id = str(verdict["work_id"])
    traj_id, inv_id = claim_provenance.verdict(uid, revision, work_id) if claim_provenance is not None else (None, None)
    return {
        "revision": revision,
        "verdict": verdict["verdict"],
        "grounds": verdict["grounds"],
        "evidence_refs": deepcopy(verdict["evidence_refs"]),
        "work_id": work_id,
        "trajectory_id": traj_id,
        "invocation_id": inv_id,
    }


def _project_one_claim(
    claim: Mapping[str, Any],
    *,
    delivered_uids: frozenset[str],
    subsumed_by_map: Mapping[str, list[str]],
    claim_provenance: ClaimProvenanceTracker | None,
) -> dict[str, Any]:
    uid = str(claim["uid"])
    body = claim["payload"]
    traj_id, inv_id = claim_provenance.created(uid) if claim_provenance is not None else (None, None)
    rev_traj_id, rev_inv_id = claim_provenance.revised(uid) if claim_provenance is not None else (None, None)
    return {
        "uid": uid,
        "item_uid": claim["item_uid"],
        "id": claim["id"],
        "revision": claim["revision"],
        "source_uids": list(claim["source_uids"]),
        "title": claim["title"],
        "file": body["file"],
        "line": body["line"],
        "severity": body["severity"],
        "claim": body["claim"],
        "trigger": body["trigger"],
        "consequence": body["consequence"],
        "grounds": body["grounds"],
        "evidence_refs": deepcopy(body["evidence_refs"]),
        "disposition": claim["disposition"],
        "survived": uid in delivered_uids,
        "subsumed_by": list(subsumed_by_map.get(uid, ())),
        "work_id": claim["work_id"],
        "revised_by": claim["revised_by"],
        "trajectory_id": traj_id,
        "invocation_id": inv_id,
        "revised_trajectory_id": rev_traj_id,
        "revised_invocation_id": rev_inv_id,
        "challenge_verdicts": [
            _project_verdict(uid, verdict, claim_provenance) for verdict in claim.get("challenge_evidence", ())
        ],
    }


def _project_candidate_claims(
    payload: Mapping[str, Any],
    *,
    claim_provenance: ClaimProvenanceTracker | None = None,
) -> list[dict[str, Any]]:
    """Project every proposed claim in ``payload['claims']`` for line-1 run-envelope RL/calibration mining."""
    claims = payload.get("claims")
    if not isinstance(claims, list) or not claims:
        return []
    delivered_uids = frozenset(
        str(finding["uid"]) for finding in payload.get("findings", ()) if isinstance(finding, Mapping)
    )
    subsumed_by_map: dict[str, list[str]] = {}
    for claim in claims:
        if isinstance(claim, Mapping) and claim.get("disposition") == "confirmed":
            for source_uid in claim.get("source_uids", ()):
                subsumed_by_map.setdefault(str(source_uid), []).append(str(claim["uid"]))
    return [
        _project_one_claim(
            claim,
            delivered_uids=delivered_uids,
            subsumed_by_map=subsumed_by_map,
            claim_provenance=claim_provenance,
        )
        for claim in claims
        if isinstance(claim, Mapping)
    ]


def _project_sealed_scorer(
    payload: Mapping[str, Any], *, field_name: str, system1_key: str,
) -> dict[str, Any] | None:
    raw = payload.get(field_name)
    if not isinstance(raw, Mapping):
        return None
    projected = deepcopy(dict(raw))
    settings = payload.get("settings")
    if isinstance(settings, Mapping):
        s1_meta = settings.get(system1_key)
        if isinstance(s1_meta, Mapping):
            projected["system1"] = deepcopy(dict(s1_meta))
    return projected


def build_hosted_findings_payload(
    canonical_items: list[dict[str, Any]],
    payload: Mapping[str, Any],
    *,
    claim_provenance: ClaimProvenanceTracker | None = None,
) -> dict[str, Any]:
    """Assemble line-1 run-envelope ``findings.value`` with candidate claim ledger and sealed confidence/risk."""
    value: dict[str, Any] = {
        "items": canonical_items,
        "terminal_coverage": payload["terminal_result"],
        "candidate_claims": _project_candidate_claims(payload, claim_provenance=claim_provenance),
    }
    confidence = _project_sealed_scorer(payload, field_name="confidence", system1_key="system1_confidence")
    if confidence is not None:
        value["confidence"] = confidence
    risk = _project_sealed_scorer(payload, field_name="risk", system1_key="system1_risk")
    if risk is not None:
        value["risk"] = risk
    return value


@dataclass(frozen=True)
class ReviewPlanTelemetry:
    """Compact planner snapshot emitted once when ``_Schedule.run`` starts."""

    shards: Sequence[Sequence[Mapping[str, Any]]]
    batches: Sequence[tuple[str, ...]]
    total_targets: int
    decomposed: bool
    concurrency_limit: int
    budgets: Mapping[str, int | float | None]


@dataclass(frozen=True)
class WorkDispatchTelemetry:
    """Compact per-work dispatch snapshot including limiter queue wait and trajectory linkage."""

    work_id: str
    kind: str
    route: str
    trajectory_id: str | None
    allocation: int | None
    wall_remaining_s: float | None
    queue_wait_ns: int
    incremental_admission: bool


def emit_review_plan(recorder: EvidenceRecorder | None, plan: ReviewPlanTelemetry) -> None:
    """Emit a ``review_plan`` phase event on the root evidence document."""
    target = _root_recorder(recorder)
    if target is None:
        return
    planned_scopes = [
        {
            "scope_id": f"committed:{index:05d}",
            "shard": index,
            "file_count": len({str(part["file"]) for part in shard}),
            "target_count": len(shard),
        }
        for index, shard in enumerate(plan.shards)
    ]
    work_items = [
        {"batch_index": index, "target_count": len(batch), "targets": list(batch)}
        for index, batch in enumerate(plan.batches)
    ]
    target.emit_phase_event(
        DaydreamPhase.REVIEW,
        "review_plan",
        metadata={
            "planned_scopes": planned_scopes,
            "decomposed": plan.decomposed,
            "batch_count": len(plan.batches),
            "total_targets": plan.total_targets,
            "concurrency_limit": plan.concurrency_limit,
            "budgets": dict(plan.budgets),
            "work_items": work_items,
        },
    )


def emit_work_round(
    recorder: EvidenceRecorder | None,
    *,
    kind: str,
    work_ids: Sequence[str],
    allocations: Sequence[int],
    concurrency_limit: int,
    wall_remaining_s: float | None,
) -> None:
    """Emit a ``work_round`` phase event when scheduling a multi-worker round."""
    target = _root_recorder(recorder)
    if target is None:
        return
    phase = DaydreamPhase.CHALLENGE if kind == "challenge" else DaydreamPhase.REVIEW
    target.emit_phase_event(
        phase,
        "work_round",
        metadata={
            "kind": kind,
            "work_ids": list(work_ids),
            "allocations": list(allocations),
            "concurrency_limit": concurrency_limit,
            "wall_remaining_s": None if wall_remaining_s is None else round(wall_remaining_s, 3),
        },
    )


def emit_work_dispatch(recorder: EvidenceRecorder | None, info: WorkDispatchTelemetry) -> None:
    """Emit a ``work_dispatch`` phase event linking ``work_id`` to its trajectory and queue wait."""
    target = _root_recorder(recorder)
    if target is None:
        return
    phase = DaydreamPhase.CHALLENGE if info.kind == "challenge" else DaydreamPhase.REVIEW
    target.emit_phase_event(
        phase,
        "work_dispatch",
        metadata={
            "work_id": info.work_id,
            "kind": info.kind,
            "route": info.route,
            "trajectory_id": info.trajectory_id,
            "allocation": info.allocation,
            "wall_remaining_s": None if info.wall_remaining_s is None else round(info.wall_remaining_s, 3),
            "queue_wait_ns": info.queue_wait_ns,
            "incremental_admission": info.incremental_admission,
        },
    )

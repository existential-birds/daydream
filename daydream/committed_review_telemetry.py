"""Committed-review telemetry: resolved identity, claim provenance and planner/scheduler phase events."""

from __future__ import annotations

from typing import TYPE_CHECKING

from daydream.committed_review_model import DuplicateVerdict
from daydream.evidence.models import DaydreamPhase

if TYPE_CHECKING:
    from collections.abc import Callable, Iterable, Mapping, Sequence

    from pydantic import JsonValue

    from daydream.committed_review_model import ChallengeVerdict, Claim, SealedReview
    from daydream.evidence.recorder import EvidenceRecorder
    from daydream.producer_provenance import RunTelemetryIdentity
    from daydream.review_result import JsonObject

type EvidenceContext = tuple[str | None, str | None]
_NO_CONTEXT: EvidenceContext = (None, None)


def resolve_telemetry(hosted: RunTelemetryIdentity | None,
                      spec: RunTelemetryIdentity | None) -> RunTelemetryIdentity | None:
    """Effective telemetry from hosted policy and RunSpec, refusing non-equal conflicts."""
    if hosted is not None and spec is not None and hosted != spec:
        raise ValueError("conflicting telemetry identities on hosted_policy and spec.evidence")
    return hosted or spec


def evidence_context(recorder: EvidenceRecorder | None) -> Callable[[], EvidenceContext]:
    """Capture an attempt's live recorder for host callbacks that run outside its task context."""
    if recorder is None:
        return lambda: _NO_CONTEXT
    return lambda: (recorder.trajectory_id, recorder.active_invocation_id)


class ClaimProvenance:
    """The originating ``(trajectory_id, invocation_id)`` of each claim, latest revision and verdict."""

    def __init__(self) -> None:
        self.created: dict[str, EvidenceContext] = {}
        self.revised: dict[str, EvidenceContext] = {}
        self.verdicts: dict[tuple[str, int, str], EvidenceContext] = {}

    def record(self, origin: EvidenceContext, attempt_id: str, verdicts: Mapping[str, ChallengeVerdict],
               claims: Mapping[str, Claim], revised: Iterable[str]) -> None:
        """Called once an admission is installed."""
        for uid, verdict in verdicts.items():
            self.verdicts[uid, verdict.revision, attempt_id] = origin
        for uid in revised:
            if claims[uid].revision == 1:
                self.created[uid] = origin
            self.revised[uid] = origin

    def candidate(self, claim: Claim, *, survived: bool) -> JsonObject:
        """One ``candidate_claims`` entry: the claim, its disposition, its verdicts and where each originated."""
        created, revised = self.created.get(claim.uid, _NO_CONTEXT), self.revised.get(claim.uid, _NO_CONTEXT)
        latest = claim.verdicts[-1] if claim.verdicts else None
        verdicts: list[JsonValue] = []
        for verdict in claim.verdicts:
            origin = self.verdicts.get((claim.uid, verdict.revision, verdict.attempt_id), _NO_CONTEXT)
            verdicts.append({**verdict.model_dump(mode="json", exclude={"uid"}),
                             "trajectory_id": origin[0], "invocation_id": origin[1]})
        return {**claim.model_dump(mode="json", include={"uid", "item_uid", "id", "revision", "title"}),
                **claim.payload.model_dump(mode="json"), "disposition": claim.disposition, "survived": survived,
                "subsumed_by": [latest.duplicate_of] if isinstance(latest, DuplicateVerdict) else [],
                "attempt_id": claim.attempt_id, "revised_by": claim.revised_by,
                "trajectory_id": created[0], "invocation_id": created[1],
                "revised_trajectory_id": revised[0], "revised_invocation_id": revised[1],
                "challenge_verdicts": verdicts}


def hosted_findings_value(items: Sequence[JsonObject], sealed: SealedReview,
                          provenance: ClaimProvenance | None) -> JsonObject:
    """Line-1 run-envelope ``findings.value``: canonical items, coverage, every candidate claim and scorers."""
    known, delivered = provenance or ClaimProvenance(), {claim.uid for claim in sealed.findings}
    value: JsonObject = {
        "items": list(items), "terminal_coverage": sealed.terminal_result.model_dump(mode="json"),
        "candidate_claims": [known.candidate(claim, survived=claim.uid in delivered) for claim in sealed.claims]}
    for name, scorer in (("confidence", sealed.confidence), ("risk", sealed.risk)):
        dumped: JsonObject = scorer.model_dump(mode="json")
        if isinstance(system1 := sealed.settings.get(f"system1_{name}"), dict):
            dumped["system1"] = dict(system1)
        value[name] = dumped
    return value


def emit_schedule_event(recorder: EvidenceRecorder | None, kind: str, name: str, metadata: JsonObject) -> None:
    """Emit one planner/scheduler event (``review_plan``, ``work_round``, ``work_dispatch``) on the root document."""
    while recorder is not None and recorder.parent is not None:
        recorder = recorder.parent
    if recorder is not None:
        recorder.emit_phase_event(DaydreamPhase.CHALLENGE if kind == "challenge" else DaydreamPhase.REVIEW, name,
                                  metadata=metadata)

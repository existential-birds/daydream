"""Seal a review once: every target's decision, phase outcomes, the terminal result and the enrichments."""
from __future__ import annotations

from typing import TYPE_CHECKING, Literal

from daydream.committed_review_model import (
    COVERED_STATUSES,
    HOST_STATUSES,
    AttemptRecord,
    ChangeSummaryResult,
    ConfidenceResult,
    HostStop,
    NotReviewedDecision,
    RiskResult,
    SealedReview,
    UnavailableChangeSummary,
    UnratedRisk,
    UnscoredConfidence,
)
from daydream.review_budget import ReasonCode, StopRecord
from daydream.review_result import PhaseOutcome, TerminalResult

if TYPE_CHECKING:
    from daydream.committed_review_model import Settings
    from daydream.review_engine import Review
    from daydream.review_result import JsonObject

UNDECIDED_REASON = "unsubmitted: no admitted decision before this review ended; unfinished"
_PHASE_KINDS = {"discovery": ("discovery", "follow_up", "cross_assignment"), "cross_assignment": ("cross_assignment",),
                "challenge": ("challenge",)}


def _outcome(*, complete: bool, stops: list[StopRecord]) -> PhaseOutcome:
    if complete:
        return PhaseOutcome(status="complete")
    codes = {ReasonCode(stop.code) for stop in stops} or {ReasonCode.EVIDENCE_INCOMPLETE}
    return PhaseOutcome(status="incomplete", reason_codes=sorted(codes))


def _phases(review: Review, *, decomposed: bool, global_stops: list[StopRecord]) -> dict[str, PhaseOutcome]:
    if not review.targets:
        return {"no_diff": PhaseOutcome(status="complete", noop=True)}
    covered = all(review.decisions[t].status in COVERED_STATUSES for t in review.targets)
    phases = {"discovery": _outcome(complete=covered and not global_stops,
                                    stops=[*review.phase_stops(_PHASE_KINDS["discovery"]), *global_stops])}
    if decomposed and review.cross_noop is None:
        accepted = any(isinstance(e, AttemptRecord) and e.kind == "cross_assignment" and e.accepted and e.stop is None
                       for e in review.log)
        phases["cross_assignment"] = _outcome(complete=accepted and not global_stops,
                                              stops=[*review.phase_stops(("cross_assignment",)), *global_stops])
    else:
        phases["cross_assignment"] = PhaseOutcome(status="complete", noop=True)
    upstream = [stop for name, outcome in phases.items() if outcome.status != "complete"
                for stop in review.phase_stops(_PHASE_KINDS[name])]
    settled = all(claim.judged_fresh() or claim.host_judged()
                  for claim in review.claims.values() if claim.disposition != "unresolved")
    challenged = "challenge" in review.executed() or all(claim.host_judged() for claim in review.claims.values())
    upstream_complete = all(outcome.status == "complete" for outcome in phases.values())
    phases["challenge"] = _outcome(
        complete=upstream_complete and not review.pending() and settled and challenged and not global_stops,
        stops=[*review.phase_stops(("challenge",)), *upstream, *global_stops])
    return phases


def _close(review: Review) -> list[StopRecord]:
    """Close every attempt's authority for good, record undecided targets, and return the run-wide stops."""
    if review.sealed:
        raise ValueError("Review is already sealed")
    for attempt in review.attempts.values():
        if attempt.binding is not None:
            attempt.binding.close_authority()
    review.sealed = True
    for target_id in review.undecided():
        review.decisions[target_id] = NotReviewedDecision(reason=UNDECIDED_REASON)
    global_stops = [entry.stop for entry in review.log if isinstance(entry, HostStop) and entry.kind not in
                    {"discovery", "follow_up", "cross_assignment", "challenge"}]
    if review.targets and not review.investigated() and not global_stops and any(
            d.status not in HOST_STATUSES for d in review.decisions.values()):
        global_stops.append(StopRecord(code=ReasonCode.EVIDENCE_INCOMPLETE, owner="investigation"))
    return global_stops


def seal(review: Review, settings: Settings, *, projection_valid: bool, requested: frozenset[str],
         immutable_input: JsonObject | None) -> SealedReview:
    """Called after native contexts and host callbacks have quiesced; current evidence decides completion."""
    global_stops = _close(review)
    policy = settings.get("assignment_policy")
    phases = _phases(review, decomposed=isinstance(policy, dict) and policy.get("decomposed") is True,
                     global_stops=global_stops)
    unfinished = any(outcome.status != "complete" for outcome in phases.values())
    stops = [entry.stop for entry in review.log if entry.stop is not None]
    interrupted = any(stop.code == ReasonCode.INTERRUPTION for stop in stops)
    pipeline: Literal["completed", "failed", "cancelled"] = (
        "cancelled" if interrupted else "failed" if unfinished or global_stops else "completed")
    terminal = _terminal(review, phases, pipeline, projection_valid=projection_valid,
                         cause=next(iter(stops), None) if pipeline != "completed" else None)
    return SealedReview(
        run_id=review.run_id, subject=review.subject, planned_work_id=review.planned_work_id(),
        targets=list(review.inputs.targets), decisions=dict(review.decisions), claims=list(review.claims.values()),
        findings=review.findings(), attempts=[e for e in review.log if isinstance(e, AttemptRecord)],
        host_stops=[e for e in review.log if isinstance(e, HostStop)], terminal_result=terminal,
        confidence=_confidence(review, terminal), risk=_risk(review, terminal, requested),
        change_summary=_summary(review, terminal, requested), settings=settings, immutable_input=immutable_input)


def _terminal(review: Review, phases: dict[str, PhaseOutcome], pipeline: Literal["completed", "failed", "cancelled"],
              *, projection_valid: bool, cause: StopRecord | None) -> TerminalResult:
    """Aggregate state and reasons; failed when the projection is invalid or no validated evidence was retained."""
    decisions = review.decisions.values()
    usable = not review.targets or bool(review.claims) or any(d.status != "not_reviewed" for d in decisions)
    reasons = {reason for outcome in phases.values() for reason in outcome.reason_codes}
    reasons |= {code for code, hit in ((ReasonCode.MALFORMED_ARTIFACT, not projection_valid),
                                       (ReasonCode.INTERRUPTION, pipeline == "cancelled"),
                                       (ReasonCode.COVERAGE_UNKNOWN, not usable)) if hit}
    if cause is not None:
        reasons.add(ReasonCode(cause.code))
    if pipeline == "failed" and not reasons:
        reasons.add(ReasonCode.UNEXPECTED_ANALYSIS_FAILURE)
    complete = pipeline == "completed" and not reasons and all(o.status == "complete" for o in phases.values())
    return TerminalResult(
        run_id=review.run_id, analyzed_revision=review.subject, pipeline_state=pipeline, reason_codes=sorted(reasons),
        analysis_state="failed" if not projection_valid or not usable else "complete" if complete else "incomplete",
        projection_valid=projection_valid, cause=cause, phases=phases,
        targets={status: sum(d.status == status for d in decisions)
                 for status in ("reviewed", "not_reviewed", *HOST_STATUSES)})


def _confidence(review: Review, terminal: TerminalResult) -> ConfidenceResult:
    if terminal.analysis_state != "complete":
        return UnscoredConfidence(reason="incomplete_coverage")
    if not review.investigated():
        return UnscoredConfidence(reason="nothing_reviewed")
    return review.confidence or UnscoredConfidence(reason="scorer_unavailable")


def _risk(review: Review, terminal: TerminalResult, requested: frozenset[str]) -> RiskResult:
    if "risk" not in requested:
        return UnratedRisk(reason="not_requested")
    if terminal.analysis_state != "complete":
        return UnratedRisk(reason="incomplete_coverage")
    if not review.investigated():
        return UnratedRisk(reason="nothing_reviewed")
    return review.risk or UnratedRisk(reason="scorer_unavailable")


def _summary(review: Review, terminal: TerminalResult, requested: frozenset[str]) -> ChangeSummaryResult:
    if "change_summary" not in requested:
        return UnavailableChangeSummary(reason="not_requested")
    if terminal.pipeline_state == "cancelled" or any(
            isinstance(e, HostStop) and e.kind == "source_integrity" for e in review.log):
        return UnavailableChangeSummary(reason="incomplete_review")
    if not review.targets:
        return UnavailableChangeSummary(reason="no_changes")
    return review.change_summary or UnavailableChangeSummary(reason="generation_failed")

"""Seal a completed, failed, or cancelled committed review from its typed runtime evidence."""

from __future__ import annotations

from typing import TYPE_CHECKING, Literal

from daydream import committed_review_model as crm, review_enrichment_models as em
from daydream.review_budget import BUDGET_REASON_CODES, ReasonCode, StopRecord
from daydream.review_diagram import UnavailableDiagram
from daydream.review_engine import Review, unrecovered_challenge_attempt, unrecovered_discovery_attempt
from daydream.review_result import PhaseOutcome, TerminalResult

if TYPE_CHECKING:
    from daydream.review_diagram import DiagramResult
    from daydream.review_result import JsonObject

UNDECIDED_REASON = "unsubmitted: no admitted decision before this review ended; unfinished"
type Pipeline = Literal["completed", "failed", "cancelled"]


def _claim_settled(claim: crm.Claim) -> bool:
    return claim.disposition != "unresolved" and (claim.judged_fresh() or claim.host_judged())


def _discovery_attempt_unrecovered(review: Review, entry: crm.AttemptRecord) -> bool:
    return (
        not entry.targets
        or any((d := review.decisions.get(t)) is None or d.status not in crm.COVERED_STATUSES for t in entry.targets)
        or unrecovered_discovery_attempt(review, entry)
    )


def _cross_discovery_unrecovered(review: Review, entry: crm.AttemptRecord) -> bool:
    return bool(entry.targets) and any(
        (d := review.decisions.get(t)) is None or d.status not in crm.COVERED_STATUSES for t in entry.targets
    )


def _challenge_attempt_unrecovered(review: Review, entry: crm.AttemptRecord) -> bool:
    return (
        any((claim := review.claims.get(uid)) is not None and claim.revision == rev and not _claim_settled(claim)
            for uid, rev in entry.claims.items())
        or any(claim.revised_by == entry.attempt_id and not _claim_settled(claim)
               for claim in review.claims.values())
        or unrecovered_challenge_attempt(review, entry)
    )


def _host_stop_phases(
    entry: crm.HostStop, *, discovery_complete: bool, cross_accepted: bool, challenge_complete: bool,
) -> tuple[str, ...]:
    mapped = "discovery" if entry.kind == "follow_up" else entry.kind
    incomplete = {"discovery": not discovery_complete, "cross_assignment": not cross_accepted,
                  "challenge": not challenge_complete}
    return (mapped,) if incomplete.get(mapped, False) else ()


def _unrecovered_phases_for_entry(
    review: Review, entry: crm.AttemptRecord | crm.HostStop,
    *, discovery_complete: bool, cross_accepted: bool, challenge_complete: bool,
) -> tuple[str, ...]:
    if isinstance(entry, crm.HostStop):
        return _host_stop_phases(
            entry, discovery_complete=discovery_complete, cross_accepted=cross_accepted,
            challenge_complete=challenge_complete)
    if entry.kind in {"discovery", "follow_up"}:
        return ("discovery",) if not discovery_complete and _discovery_attempt_unrecovered(review, entry) else ()
    if entry.kind == "cross_assignment":
        phases: list[str] = []
        if not cross_accepted:
            phases.append("cross_assignment")
        if _cross_discovery_unrecovered(review, entry):
            phases.append("discovery")
        return tuple(phases)
    return ("challenge",) if not challenge_complete and _challenge_attempt_unrecovered(review, entry) else ()


def _unrecovered_phase_stops(
    review: Review, *, discovery_complete: bool, cross_accepted: bool, challenge_complete: bool,
) -> tuple[dict[str, list[StopRecord]], list[StopRecord]]:
    by_phase: dict[str, list[StopRecord]] = {"discovery": [], "cross_assignment": [], "challenge": []}
    ordered: list[StopRecord] = []
    for entry in review.log:
        if entry.stop is None:
            continue
        phases = _unrecovered_phases_for_entry(
            review, entry, discovery_complete=discovery_complete, cross_accepted=cross_accepted,
            challenge_complete=challenge_complete)
        if phases:
            for phase in phases:
                by_phase[phase].append(entry.stop)
            ordered.append(entry.stop)
    return by_phase, ordered


def _outcome(*, complete: bool, stops: list[StopRecord]) -> PhaseOutcome:
    return (PhaseOutcome(status="complete") if complete else PhaseOutcome(
        status="incomplete",
        reason_codes=sorted({ReasonCode(stop.code) for stop in stops} or {ReasonCode.EVIDENCE_INCOMPLETE})))


def _phases(
    review: Review, *, decomposed: bool, global_stops: list[StopRecord],
) -> tuple[dict[str, PhaseOutcome], list[StopRecord]]:
    if not review.targets:
        return {"no_diff": PhaseOutcome(status="complete", noop=True)}, []
    covered = review.unfinished_target_count() == 0
    discovery_complete = covered and not unrecovered_discovery_attempt(review)
    cross_needed = decomposed and review.cross_noop is None
    cross_accepted = not cross_needed or any(
        isinstance(e, crm.AttemptRecord) and e.kind == "cross_assignment" and e.accepted and e.stop is None
        for e in review.log)
    settled = all(_claim_settled(claim) for claim in review.claims.values())
    challenged = "challenge" in review.executed() or all(claim.host_judged() for claim in review.claims.values())
    challenge_own_complete = not unrecovered_challenge_attempt(review) and settled and challenged
    by_phase, ordered = _unrecovered_phase_stops(
        review, discovery_complete=discovery_complete, cross_accepted=cross_accepted,
        challenge_complete=challenge_own_complete)
    phases = {
        "discovery": _outcome(complete=discovery_complete and not global_stops,
                              stops=[*by_phase["discovery"], *global_stops]),
        "cross_assignment": (
            _outcome(complete=cross_accepted and not global_stops,
                     stops=[*by_phase["cross_assignment"], *global_stops])
            if cross_needed else PhaseOutcome(status="complete", noop=True)),
    }
    upstream = [stop for name, outcome in phases.items() if outcome.status != "complete" for stop in by_phase[name]]
    phases["challenge"] = _outcome(
        complete=all(o.status == "complete" for o in phases.values()) and challenge_own_complete and not global_stops,
        stops=[*by_phase["challenge"], *upstream, *global_stops])
    return phases, ordered


def _close(review: Review) -> list[StopRecord]:
    """Close every attempt's authority for good, record undecided targets, and return the run-wide stops."""
    if review.sealed:
        raise ValueError("Review is already sealed")
    for attempt in review.attempts.values():
        if attempt.binding is not None:
            attempt.binding.close_authority()
    review.sealed = True
    for target_id in review.undecided():
        review.decisions[target_id] = crm.NotReviewedDecision(reason=UNDECIDED_REASON)
    global_stops = [entry.stop for entry in review.log if isinstance(entry, crm.HostStop) and entry.kind not in
                    {"discovery", "follow_up", "cross_assignment", "challenge"}]
    if review.targets and not review.investigated() and not global_stops and any(
            d.status not in crm.HOST_STATUSES for d in review.decisions.values()):
        global_stops.append(StopRecord(code=ReasonCode.EVIDENCE_INCOMPLETE, owner="investigation"))
    return global_stops


def _is_unsupported_policy(stop: StopRecord) -> bool:
    return stop.error is not None and stop.error.get("type") == "UnsupportedHostedPolicy"


def _cancelled_cause(
    review: Review, global_stops: list[StopRecord], unrecovered_phase_stops: list[StopRecord],
) -> StopRecord | None:
    host = [e.stop for e in review.log if isinstance(e, crm.HostStop) and e.stop.code == ReasonCode.INTERRUPTION]
    if host:
        return host[-1]
    if unsupported := [s for s in (*global_stops, *unrecovered_phase_stops) if _is_unsupported_policy(s)]:
        return unsupported[-1]
    attempt = [e.stop for e in review.log if isinstance(e, crm.AttemptRecord)
               and e.stop is not None and e.stop.code == ReasonCode.INTERRUPTION]
    return attempt[-1] if attempt else None


def _global_cause(review: Review, global_stops: list[StopRecord], *, cleanup: bool) -> StopRecord | None:
    recorded_ids = {id(e.stop) for e in review.log if isinstance(e, crm.HostStop)}
    cleanup_ids = {id(e.stop) for e in review.log if isinstance(e, crm.HostStop) and e.kind == "cleanup"}
    matched = [s for s in global_stops
               if id(s) in recorded_ids and (id(s) in cleanup_ids or s.owner == "cleanup") is cleanup]
    if cleanup or not matched:
        return matched[-1] if matched else None
    integrity_ids = {id(e.stop) for e in review.log if isinstance(e, crm.HostStop) and e.kind == "source_integrity"}
    integrity = [s for s in matched if id(s) in integrity_ids or s.owner == "source_integrity"]
    return integrity[-1] if integrity else matched[-1]


def _phase_cause(review: Review, unrecovered_phase_stops: list[StopRecord]) -> StopRecord:
    if budget := [s for s in unrecovered_phase_stops if s.code in BUDGET_REASON_CODES]:
        host_ids = {id(e.stop) for e in review.log if isinstance(e, crm.HostStop)}
        attempt_budget = [s for s in budget if id(s) not in host_ids]
        return attempt_budget[-1] if attempt_budget else budget[-1]
    return unrecovered_phase_stops[-1]


def _select_cause(
    review: Review, pipeline: Pipeline, global_stops: list[StopRecord], unrecovered_phase_stops: list[StopRecord],
) -> StopRecord | None:
    if pipeline == "completed":
        return None
    if pipeline == "cancelled" and (
        interrupt := _cancelled_cause(review, global_stops, unrecovered_phase_stops)
    ) is not None:
        return interrupt
    if global_cause := _global_cause(review, global_stops, cleanup=False):
        return global_cause
    if unrecovered_phase_stops:
        return _phase_cause(review, unrecovered_phase_stops)
    return _global_cause(review, global_stops, cleanup=True)


def seal(review: Review, settings: crm.Settings, *, projection_valid: bool, requested: frozenset[str],
         immutable_input: JsonObject | None) -> crm.SealedReview:
    """Called after native contexts and host callbacks have quiesced; current evidence decides completion."""
    global_stops = _close(review)
    policy = settings.get("assignment_policy")
    phases, unrecovered_stops = _phases(
        review, decomposed=isinstance(policy, dict) and policy.get("decomposed") is True,
        global_stops=global_stops)
    stops = [entry.stop for entry in review.log if entry.stop is not None]
    pipeline: Pipeline = ("cancelled" if any(stop.code == ReasonCode.INTERRUPTION for stop in stops)
                          else "failed" if global_stops or any(o.status != "complete" for o in phases.values())
                          else "completed")
    cause = _select_cause(review, pipeline, global_stops, unrecovered_stops)
    terminal = _terminal(review, phases, pipeline, global_stops=global_stops,
                         projection_valid=projection_valid, cause=cause)
    confidence, risk, summary = _enrichments(review, terminal, requested)
    return crm.SealedReview(
        run_id=review.run_id, subject=review.subject, planned_work_id=review.planned_work_id(),
        targets=list(review.inputs.targets), decisions=dict(review.decisions), claims=list(review.claims.values()),
        findings=review.findings(), attempts=[e for e in review.log if isinstance(e, crm.AttemptRecord)],
        host_stops=[e for e in review.log if isinstance(e, crm.HostStop)], terminal_result=terminal,
        confidence=confidence, risk=risk, change_summary=summary, diagram=_diagram(review, terminal, requested),
        settings=settings, immutable_input=immutable_input)


def _terminal(review: Review, phases: dict[str, PhaseOutcome], pipeline: Pipeline, *,
              global_stops: list[StopRecord], projection_valid: bool, cause: StopRecord | None) -> TerminalResult:
    """Aggregate state and reasons; failed when the projection is invalid or no validated evidence was retained."""
    decisions = review.decisions.values()
    usable = (not review.targets or bool(review.claims)
              or any(d.status == "reviewed" for d in decisions)
              or all(d.status in crm.HOST_STATUSES for d in decisions))
    reasons = {reason for outcome in phases.values() for reason in outcome.reason_codes}
    reasons |= {ReasonCode(stop.code) for stop in global_stops}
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
                 for status in ("reviewed", "not_reviewed", *crm.HOST_STATUSES)})


def _enrichments(review: Review, terminal: TerminalResult,
                 requested: frozenset[str]) -> tuple[em.ConfidenceResult, em.RiskResult, em.ChangeSummaryResult]:
    """Scorers stand only on complete reviewed coverage; the summary only on an uninterrupted review of changes."""
    gate: Literal["incomplete_coverage", "nothing_reviewed"] | None = (
        "incomplete_coverage" if terminal.analysis_state != "complete"
        else None if review.investigated() else "nothing_reviewed")
    confidence = (em.UnscoredConfidence(reason=gate) if gate is not None else
                  review.confidence or em.UnscoredConfidence(reason="scorer_unavailable"))
    risk = (em.UnratedRisk(reason="not_requested") if "risk" not in requested else em.UnratedRisk(reason=gate)
            if gate is not None else review.risk or em.UnratedRisk(reason="scorer_unavailable"))
    return confidence, risk, _summary(review, terminal, requested)


def _interrupted(review: Review, terminal: TerminalResult) -> bool:
    """Cancelled, or its reviewed source failed integrity: no requested generation stands on it."""
    return terminal.pipeline_state == "cancelled" or any(
        isinstance(e, crm.HostStop) and e.kind == "source_integrity" for e in review.log)


def _summary(review: Review, terminal: TerminalResult, requested: frozenset[str]) -> em.ChangeSummaryResult:
    if "change_summary" not in requested or _interrupted(review, terminal) or not review.targets:
        return em.UnavailableChangeSummary(
            reason="not_requested" if "change_summary" not in requested
            else "incomplete_review" if _interrupted(review, terminal) else "no_changes")
    return review.change_summary or em.UnavailableChangeSummary(reason="generation_failed")


def _diagram(review: Review, terminal: TerminalResult, requested: frozenset[str]) -> DiagramResult:
    if "diagram" not in requested or _interrupted(review, terminal):
        return UnavailableDiagram(reason="not_requested" if "diagram" not in requested else "incomplete_review")
    return review.diagram or UnavailableDiagram(reason="generation_failed" if review.targets else "not_eligible")

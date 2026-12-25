"""Seal a completed, failed, or cancelled committed review from its typed runtime evidence."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Literal, assert_never

from daydream import committed_review_model as crm, review_enrichment_models as em
from daydream.review_budget import BUDGET_REASON_CODES, ReasonCode, StopRecord
from daydream.review_diagram import UnavailableDiagram
from daydream.review_engine import Review, unrecovered_challenge_attempt, unrecovered_discovery_attempt
from daydream.review_result import PhaseOutcome, TerminalResult

if TYPE_CHECKING:
    from collections.abc import Sequence

    from daydream.review_diagram import DiagramResult
    from daydream.review_result import JsonObject

UNDECIDED_REASON = "unsubmitted: no admitted decision before this review ended; unfinished"
type Pipeline = Literal["completed", "failed", "cancelled"]
type _PhaseName = Literal["discovery", "cross_assignment", "challenge"]

_PHASE_HOST_MAP: dict[str, _PhaseName] = {
    "discovery": "discovery", "follow_up": "discovery",
    "cross_assignment": "cross_assignment", "challenge": "challenge",
}


@dataclass(frozen=True)
class AttemptStop:
    entry: crm.AttemptRecord
    stop: StopRecord
    origin: Literal["attempt"] = "attempt"


@dataclass(frozen=True)
class PhaseHostStop:
    entry: crm.HostStop
    phase: _PhaseName
    stop: StopRecord
    origin: Literal["phase_host"] = "phase_host"


@dataclass(frozen=True)
class IntegrityStop:
    entry: crm.HostStop
    stop: StopRecord
    origin: Literal["source_integrity"] = "source_integrity"


@dataclass(frozen=True)
class CleanupStop:
    entry: crm.HostStop
    stop: StopRecord
    origin: Literal["cleanup"] = "cleanup"


@dataclass(frozen=True)
class GlobalHostStop:
    entry: crm.HostStop
    stop: StopRecord
    origin: Literal["global_host"] = "global_host"


type PhaseStopEntry = AttemptStop | PhaseHostStop
type GlobalStopEntry = IntegrityStop | CleanupStop | GlobalHostStop
type StopEntry = PhaseStopEntry | GlobalStopEntry


@dataclass
class _SealedLog:
    """Single-pass projection of ``review.log`` into typed stop buckets and latest causes."""

    attempts: list[crm.AttemptRecord] = field(default_factory=list)
    host_stops: list[crm.HostStop] = field(default_factory=list)
    phase_stops: list[PhaseStopEntry] = field(default_factory=list)
    global_stops: list[GlobalStopEntry] = field(default_factory=list)
    latest_host_interrupt: StopRecord | None = None
    latest_attempt_interrupt: StopRecord | None = None
    latest_integrity: StopRecord | None = None
    latest_global: StopRecord | None = None
    latest_cleanup: StopRecord | None = None
    has_source_integrity: bool = False

    @property
    def has_interruption(self) -> bool:
        return self.latest_host_interrupt is not None or self.latest_attempt_interrupt is not None

    @property
    def non_cleanup_global_cause(self) -> StopRecord | None:
        return self.latest_integrity or self.latest_global


def _classify_host_stop(entry: crm.HostStop, stop: StopRecord) -> GlobalStopEntry | PhaseHostStop:
    if (phase := _PHASE_HOST_MAP.get(entry.kind)) is not None:
        return PhaseHostStop(entry=entry, phase=phase, stop=stop)
    if entry.kind == "cleanup" or stop.owner == "cleanup":
        return CleanupStop(entry=entry, stop=stop)
    if entry.kind == "source_integrity" or stop.owner == "source_integrity":
        return IntegrityStop(entry=entry, stop=stop)
    return GlobalHostStop(entry=entry, stop=stop)


def _classify_stop(entry: crm.AttemptRecord | crm.HostStop) -> StopEntry | None:
    if entry.stop is None:
        return None
    if isinstance(entry, crm.AttemptRecord):
        return AttemptStop(entry=entry, stop=entry.stop)
    return _classify_host_stop(entry, entry.stop)


def _record_stop(log: _SealedLog, stop_entry: StopEntry) -> None:
    if isinstance(stop_entry, (AttemptStop, PhaseHostStop)):
        log.phase_stops.append(stop_entry)
        if stop_entry.stop.code == ReasonCode.INTERRUPTION:
            if isinstance(stop_entry, PhaseHostStop):
                log.latest_host_interrupt = stop_entry.stop
            else:
                log.latest_attempt_interrupt = stop_entry.stop
        return
    log.global_stops.append(stop_entry)
    if stop_entry.stop.code == ReasonCode.INTERRUPTION:
        log.latest_host_interrupt = stop_entry.stop
    if isinstance(stop_entry, CleanupStop):
        log.latest_cleanup = stop_entry.stop
    elif isinstance(stop_entry, IntegrityStop):
        log.latest_integrity = stop_entry.stop
    else:
        log.latest_global = stop_entry.stop


def _fold_log(entries: Sequence[crm.AttemptRecord | crm.HostStop]) -> _SealedLog:
    log = _SealedLog()
    for entry in entries:
        if isinstance(entry, crm.AttemptRecord):
            log.attempts.append(entry)
        else:
            log.host_stops.append(entry)
            if entry.kind == "source_integrity":
                log.has_source_integrity = True
        if (stop_entry := _classify_stop(entry)) is not None:
            _record_stop(log, stop_entry)
    return log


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


def _attempt_unrecovered_phases(
    review: Review, entry: crm.AttemptRecord,
    *, discovery_complete: bool, cross_accepted: bool, challenge_complete: bool,
) -> tuple[str, ...]:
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


def _unrecovered_phases_for_entry(
    review: Review, stop_entry: PhaseStopEntry,
    *, discovery_complete: bool, cross_accepted: bool, challenge_complete: bool,
) -> tuple[str, ...]:
    match stop_entry:
        case PhaseHostStop(phase=phase):
            incomplete = {"discovery": not discovery_complete, "cross_assignment": not cross_accepted,
                          "challenge": not challenge_complete}
            return (phase,) if incomplete[phase] else ()
        case AttemptStop(entry=entry):
            return _attempt_unrecovered_phases(
                review, entry, discovery_complete=discovery_complete, cross_accepted=cross_accepted,
                challenge_complete=challenge_complete)
        case _:
            assert_never(stop_entry)


def _unrecovered_phase_stops(
    review: Review, log: _SealedLog, *, discovery_complete: bool, cross_accepted: bool, challenge_complete: bool,
) -> tuple[dict[str, list[StopRecord]], list[PhaseStopEntry]]:
    by_phase: dict[str, list[StopRecord]] = {"discovery": [], "cross_assignment": [], "challenge": []}
    ordered: list[PhaseStopEntry] = []
    for stop_entry in log.phase_stops:
        phases = _unrecovered_phases_for_entry(
            review, stop_entry, discovery_complete=discovery_complete, cross_accepted=cross_accepted,
            challenge_complete=challenge_complete)
        if phases:
            for phase in phases:
                by_phase[phase].append(stop_entry.stop)
            ordered.append(stop_entry)
    return by_phase, ordered


def _outcome(*, complete: bool, stops: list[StopRecord]) -> PhaseOutcome:
    return (PhaseOutcome(status="complete") if complete else PhaseOutcome(
        status="incomplete",
        reason_codes=sorted({ReasonCode(stop.code) for stop in stops} or {ReasonCode.EVIDENCE_INCOMPLETE})))


def _phases(
    review: Review, log: _SealedLog, *, decomposed: bool,
) -> tuple[dict[str, PhaseOutcome], list[PhaseStopEntry]]:
    if not review.targets:
        return {"no_diff": PhaseOutcome(status="complete", noop=True)}, []
    covered = review.unfinished_target_count() == 0
    investigated = review.investigated() or all(d.status in crm.HOST_STATUSES for d in review.decisions.values())
    discovery_complete = covered and investigated and not unrecovered_discovery_attempt(review)
    cross_needed = decomposed and review.cross_noop is None
    cross_accepted = not cross_needed or review.cross_accepted() is True
    settled = all(_claim_settled(claim) for claim in review.claims.values())
    challenged = "challenge" in review.executed() or all(claim.host_judged() for claim in review.claims.values())
    challenge_own_complete = not unrecovered_challenge_attempt(review) and settled and challenged
    by_phase, ordered = _unrecovered_phase_stops(
        review, log, discovery_complete=discovery_complete, cross_accepted=cross_accepted,
        challenge_complete=challenge_own_complete)
    global_stop_records = [entry.stop for entry in log.global_stops]
    phases = {
        "discovery": _outcome(complete=discovery_complete and not log.global_stops,
                              stops=[*by_phase["discovery"], *global_stop_records]),
        "cross_assignment": (
            _outcome(complete=cross_accepted and not log.global_stops,
                     stops=[*by_phase["cross_assignment"], *global_stop_records])
            if cross_needed else PhaseOutcome(status="complete", noop=True)),
    }
    upstream = [stop for name, outcome in phases.items() if outcome.status != "complete" for stop in by_phase[name]]
    phases["challenge"] = _outcome(
        complete=(all(o.status == "complete" for o in phases.values())
                  and challenge_own_complete and not log.global_stops),
        stops=[*by_phase["challenge"], *upstream, *global_stop_records])
    return phases, ordered


def _close(review: Review) -> None:
    """Close every attempt's authority for good and record undecided targets."""
    if review.sealed:
        raise ValueError("Review is already sealed")
    for attempt in review.attempts.values():
        if attempt.binding is not None:
            attempt.binding.close_authority()
    review.sealed = True
    for target_id in review.undecided():
        review.decisions[target_id] = crm.NotReviewedDecision(reason=UNDECIDED_REASON)


def _cancelled_cause(log: _SealedLog, unrecovered_phase_entries: list[PhaseStopEntry]) -> StopRecord | None:
    if log.latest_host_interrupt is not None:
        return log.latest_host_interrupt
    if unsupported := [e.stop for e in (*log.global_stops, *unrecovered_phase_entries)
                       if e.stop.error is not None and e.stop.error.get("type") == "UnsupportedHostedPolicy"]:
        return unsupported[-1]
    return log.latest_attempt_interrupt


def _phase_cause(unrecovered_phase_entries: list[PhaseStopEntry]) -> StopRecord:
    if budget := [e for e in unrecovered_phase_entries if e.stop.code in BUDGET_REASON_CODES]:
        attempt_budget = [e.stop for e in budget if isinstance(e, AttemptStop)]
        return attempt_budget[-1] if attempt_budget else budget[-1].stop
    return unrecovered_phase_entries[-1].stop


def _select_cause(
    log: _SealedLog, pipeline: Pipeline, unrecovered_phase_entries: list[PhaseStopEntry],
) -> StopRecord | None:
    if pipeline == "completed":
        return None
    if pipeline == "cancelled" and (interrupt := _cancelled_cause(log, unrecovered_phase_entries)) is not None:
        return interrupt
    if log.non_cleanup_global_cause is not None:
        return log.non_cleanup_global_cause
    if unrecovered_phase_entries:
        return _phase_cause(unrecovered_phase_entries)
    return log.latest_cleanup


def seal(review: Review, settings: crm.Settings, *, projection_valid: bool, requested: frozenset[str],
         immutable_input: JsonObject | None) -> crm.SealedReview:
    """Called after native contexts and host callbacks have quiesced; current evidence decides completion."""
    _close(review)
    log = _fold_log(review.log)
    policy = settings.get("assignment_policy")
    phases, unrecovered_entries = _phases(
        review, log, decomposed=isinstance(policy, dict) and policy.get("decomposed") is True)
    pipeline: Pipeline = ("cancelled" if log.has_interruption
                          else "failed" if log.global_stops or any(o.status != "complete" for o in phases.values())
                          else "completed")
    cause = _select_cause(log, pipeline, unrecovered_entries)
    terminal = _terminal(review, phases, pipeline, log=log, projection_valid=projection_valid, cause=cause)
    confidence, risk, summary = _enrichments(review, log, terminal, requested)
    return crm.SealedReview(
        run_id=review.run_id, subject=review.subject, planned_work_id=review.planned_work_id(),
        targets=list(review.inputs.targets), decisions=dict(review.decisions), claims=list(review.claims.values()),
        findings=review.findings(), attempts=log.attempts, host_stops=log.host_stops, terminal_result=terminal,
        confidence=confidence, risk=risk, change_summary=summary, diagram=_diagram(review, log, terminal, requested),
        settings=settings, immutable_input=immutable_input)


def _terminal(review: Review, phases: dict[str, PhaseOutcome], pipeline: Pipeline, *,
              log: _SealedLog, projection_valid: bool, cause: StopRecord | None) -> TerminalResult:
    """Aggregate state and reasons; failed when the projection is invalid or no validated evidence was retained."""
    decisions = review.decisions.values()
    usable = (not review.targets or bool(review.claims)
              or any(d.status == "reviewed" for d in decisions)
              or all(d.status in crm.HOST_STATUSES for d in decisions))
    reasons = {reason for outcome in phases.values() for reason in outcome.reason_codes}
    reasons |= {ReasonCode(entry.stop.code) for entry in log.global_stops}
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


def _enrichments(review: Review, log: _SealedLog, terminal: TerminalResult,
                 requested: frozenset[str]) -> tuple[em.ConfidenceResult, em.RiskResult, em.ChangeSummaryResult]:
    """Scorers stand only on complete reviewed coverage; the summary only on an uninterrupted review of changes."""
    gate: Literal["incomplete_coverage", "nothing_reviewed"] | None = (
        "incomplete_coverage" if terminal.analysis_state != "complete"
        else None if review.investigated() else "nothing_reviewed")
    confidence = (em.UnscoredConfidence(reason=gate) if gate is not None else
                  review.confidence or em.UnscoredConfidence(reason="scorer_unavailable"))
    risk = (em.UnratedRisk(reason="not_requested") if "risk" not in requested else em.UnratedRisk(reason=gate)
            if gate is not None else review.risk or em.UnratedRisk(reason="scorer_unavailable"))
    return confidence, risk, _summary(review, log, terminal, requested)


def _interrupted(log: _SealedLog, terminal: TerminalResult) -> bool:
    """Cancelled, or its reviewed source failed integrity: no requested generation stands on it."""
    return terminal.pipeline_state == "cancelled" or log.has_source_integrity


def _summary(review: Review, log: _SealedLog, terminal: TerminalResult,
             requested: frozenset[str]) -> em.ChangeSummaryResult:
    if "change_summary" not in requested or _interrupted(log, terminal) or not review.targets:
        return em.UnavailableChangeSummary(
            reason="not_requested" if "change_summary" not in requested
            else "incomplete_review" if _interrupted(log, terminal) else "no_changes")
    return review.change_summary or em.UnavailableChangeSummary(reason="generation_failed")


def _diagram(review: Review, log: _SealedLog, terminal: TerminalResult, requested: frozenset[str]) -> DiagramResult:
    if "diagram" not in requested or _interrupted(log, terminal):
        return UnavailableDiagram(reason="not_requested" if "diagram" not in requested else "incomplete_review")
    return review.diagram or UnavailableDiagram(reason="generation_failed" if review.targets else "not_eligible")

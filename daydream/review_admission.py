"""Atomic admission of one model submission into a review: validate every item, then install them together.

A rejected batch changes nothing and names each distinct violation; an installed batch is final.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import TYPE_CHECKING, assert_never

from pydantic import TypeAdapter

from daydream.committed_review_model import (
    MAX_REFS,
    AssignedSelector,
    ChallengeSubmission,
    ChallengeVerdict,
    Claim,
    ClaimPayload,
    ClaimSubmission,
    ConfirmedVerdict,
    DiscoverySubmission,
    DuplicateVerdict,
    NotReviewedDecision,
    ReviewedDecision,
    TargetDecision,
    TargetSubmission,
    VerdictSubmission,
)
from daydream.host_tools import _MAX_REJECTION_BYTES, HostToolRejected
from daydream.redaction import redact_text

if TYPE_CHECKING:
    from collections.abc import Callable

    from daydream.committed_review_model import AttemptKind, ReviewTarget
    from daydream.committed_review_telemetry import EvidenceContext
    from daydream.host_tools import HostToolBinding
    from daydream.review_source_refs import SourceResolver
    from daydream.review_stage_inputs import StageInputs


_VERDICT: TypeAdapter[ChallengeVerdict] = TypeAdapter(ChallengeVerdict)


@dataclass
class Attempt:
    """One live dispatch: the targets and claim revisions it holds, and what it has admitted so far."""

    attempt_id: str
    kind: AttemptKind
    targets: tuple[str, ...]
    claims: dict[str, int]
    binding: HostToolBinding | None = None
    judged: set[str] = field(default_factory=set)
    admitted_claims: list[str] = field(default_factory=list)
    progress: int = 0
    origin: Callable[[], EvidenceContext] | None = None


class ReviewTables:
    """The review state that admission and navigation read; ``review_engine.Review`` is its one writer."""

    run_id: str
    inputs: StageInputs
    targets: dict[str, ReviewTarget]
    files: set[str]
    decisions: dict[str, TargetDecision]
    claims: dict[str, Claim]
    owners: dict[str, str]
    calibrated: dict[tuple[str, int], str]


@dataclass
class Batch:
    """One validated submission, ready to install, and the violations that refuse it."""

    decisions: dict[str, TargetDecision] = field(default_factory=dict)
    verdicts: dict[str, ChallengeVerdict] = field(default_factory=dict)
    claims: list[tuple[ClaimSubmission, ClaimPayload]] = field(default_factory=list)
    refused: dict[str, list[str]] = field(default_factory=dict)

    def check(self, label: str, run: object) -> None:
        """Run one item's check; a rejection is counted under its message, never stopping the others."""
        try:
            run()  # type: ignore[operator]
        except HostToolRejected as exc:
            self.refused.setdefault(str(exc), []).append(repr(redact_text(label)[:160]))

    def raise_refused(self) -> None:
        if not self.refused:
            return

        def text(ids: int) -> str:
            return "; ".join(f"{message} ({len(items)} item{'s' * (len(items) > 1)}"
                             f"{': ' + ', '.join(items[:ids]) if ids else ''})"
                             for message, items in self.refused.items())

        message = text(3)
        raise HostToolRejected(message if len(message.encode()) <= _MAX_REJECTION_BYTES else text(0))


def validate(review: ReviewTables, attempt: Attempt, submission: DiscoverySubmission | ChallengeSubmission,
             sources: SourceResolver) -> Batch:
    """Check every item of a submission against current review state and the frozen sources."""
    batch = Batch()
    match submission:
        case DiscoverySubmission(targets=targets):
            for target in targets:
                batch.check(target.target_id, lambda t=target: _decide(review, attempt, t, sources, batch))
        case ChallengeSubmission(verdicts=verdicts):
            for verdict in verdicts:
                batch.check(verdict.uid, lambda v=verdict: _judge(review, attempt, v, sources, batch))
        case _:
            assert_never(submission)
    updated: set[str] = set()
    for index, claim in enumerate(submission.claims):
        batch.check(claim.uid or f"claims[{index}]",
                    lambda c=claim: _claim(review, attempt, c, sources, batch, updated))
    batch.raise_refused()
    return batch


def _decide(review: ReviewTables, attempt: Attempt, submitted: TargetSubmission, sources: SourceResolver,
            batch: Batch) -> None:
    target_id = submitted.target_id
    if target_id not in attempt.targets:
        raise HostToolRejected("targets.target_id: decide only this assignment's targets; a file split into hunks "
                               "is decided by its part ids")
    if target_id in batch.decisions or target_id in review.decisions:
        raise HostToolRejected("targets.target_id: already decided; each target is decided once and earlier "
                               "decisions are final")
    if submitted.status == "not_reviewed":
        if not submitted.reason.strip():
            raise HostToolRejected("targets.reason: explain unfinished work")
        batch.decisions[target_id] = NotReviewedDecision(reason=submitted.reason, attempt_id=attempt.attempt_id)
        return
    options = review.targets[target_id].source_options
    selectors = submitted.evidence_refs or [AssignedSelector(source_id=ref.source_id, basis="supplied_diff",
                                                             source_range=None) for ref in options[:MAX_REFS]]
    refs = sources.resolve(selectors, own=frozenset(ref.source_id for ref in options))
    batch.decisions[target_id] = ReviewedDecision(reason=submitted.reason, evidence_refs=refs,
                                                  attempt_id=attempt.attempt_id)


def _judge(review: ReviewTables, attempt: Attempt, submitted: VerdictSubmission, sources: SourceResolver,
           batch: Batch) -> None:
    uid = submitted.uid
    claim = review.claims.get(uid)
    if (claim is None or uid in batch.verdicts or uid in attempt.judged
            or attempt.claims.get(uid) != submitted.revision or claim.revision != submitted.revision):
        raise HostToolRejected("verdicts: judge each assigned uid at its current revision at most once")
    if not submitted.grounds.strip():
        raise HostToolRejected("verdicts.grounds: retain substantive counterevidence or uncertainty")
    if (submitted.verdict == "duplicate") != (submitted.duplicate_of is not None):
        raise HostToolRejected("verdicts.duplicate_of: name the retained claim a duplicate restates, and only then")
    if submitted.duplicate_of is not None and (submitted.duplicate_of not in review.claims
                                               or uid in _duplicate_chain(review, batch, submitted.duplicate_of)):
        raise HostToolRejected("verdicts.duplicate_of: name another retained claim that is not itself its duplicate")
    refs = sources.resolve(submitted.evidence_refs) if submitted.evidence_refs else claim.payload.evidence_refs
    batch.verdicts[uid] = _VERDICT.validate_python({
        "verdict": submitted.verdict, "uid": uid, "revision": submitted.revision, "grounds": submitted.grounds,
        "evidence_refs": refs, "attempt_id": attempt.attempt_id,
        **({"duplicate_of": submitted.duplicate_of} if submitted.duplicate_of is not None else {})})


def _duplicate_chain(review: ReviewTables, batch: Batch, uid: str) -> set[str]:
    """*uid* and every claim its duplicate verdicts lead to, counting this batch's verdicts as recorded."""
    chain: set[str] = set()
    current: str | None = uid
    while current is not None and current not in chain:
        chain.add(current)
        claim = review.claims[current]
        latest = batch.verdicts.get(current) or (claim.verdicts[-1] if claim.disposition == "duplicate" else None)
        current = latest.duplicate_of if isinstance(latest, DuplicateVerdict) else None
    return chain


def _claim(review: ReviewTables, attempt: Attempt, submitted: ClaimSubmission, sources: SourceResolver, batch: Batch,
           updated: set[str]) -> None:
    proposed = submitted.payload
    if proposed.file not in review.files:
        raise HostToolRejected("claim.payload.file: choose a file from the changed-target inventory")
    refs = sources.resolve(proposed.evidence_refs)
    payload = ClaimPayload(**{**proposed.model_dump(exclude={"evidence_refs"}), "evidence_refs": refs})
    line = payload.line
    if line is not None and not any(ref.path == payload.file and ref.source_range is not None
                                    and ref.source_range.start <= line <= ref.source_range.end for ref in refs):
        raise HostToolRejected("claim.payload.line: choose a line inside a cited source_range of the claim's file")
    if not submitted.uid:
        if submitted.revision != 0:
            raise HostToolRejected('claims: a new claim uses uid="" and revision=0')
        if any(retained.payload == payload for retained in review.claims.values()) or any(
                pending == payload for _, pending in batch.claims):
            raise HostToolRejected("claim.payload: a retained claim already states exactly this claim; omit it")
    else:
        existing = review.claims.get(submitted.uid)
        if (submitted.uid in updated or existing is None or attempt.claims.get(submitted.uid) != submitted.revision
                or existing.revision != submitted.revision):
            raise HostToolRejected("claim.uid/revision: revise a claim assigned to this work at its current "
                                   "revision, at most once per submission")
        updated.add(submitted.uid)
    batch.claims.append((submitted, payload))


def apply_verdicts(review: ReviewTables, batch: Batch) -> dict[str, Claim]:
    """A copy of the retained claims with this batch's verdicts recorded on unchanged revisions."""
    claims = dict(review.claims)
    for uid, verdict in batch.verdicts.items():
        claim = claims[uid]
        if claim.revision != verdict.revision:
            raise HostToolRejected(f"verdicts: claim {uid} changed before installation; judge its current revision")
        claims[uid] = claim.model_copy(update={"disposition": verdict.verdict, "verdicts": [*claim.verdicts, verdict]})
    return claims


def apply_claims(review: ReviewTables, attempt: Attempt, batch: Batch, claims: dict[str, Claim]) -> list[str]:
    """Record new claims and revisions in *claims*; return the UIDs whose revision this attempt authored.

    A semantic change resets the claim to a fresh, unresolved revision. A confirming challenge that only
    normalizes severity to the host System 1 calibrated severity keeps its revision and verdict.
    """
    revised: list[str] = []
    for submitted, payload in batch.claims:
        if not submitted.uid:
            ordinal = len(claims) + 1
            uid = f"{review.run_id}:claim:{ordinal}"
            claims[uid] = Claim(uid=uid, item_uid=f"{review.run_id}:item:{ordinal}", id=ordinal, revision=1,
                                title=submitted.title, payload=payload, attempt_id=attempt.attempt_id,
                                revised_by=attempt.attempt_id)
            revised.append(uid)
            continue
        uid, existing = submitted.uid, claims[submitted.uid]
        if existing.revision != submitted.revision:
            raise HostToolRejected(f"claims: claim {uid} changed before installation; revise its current revision")
        verdict = batch.verdicts.get(uid)
        normalized = (isinstance(verdict, ConfirmedVerdict)
                      and payload.model_copy(update={"severity": existing.payload.severity}) == existing.payload
                      and review.calibrated.get((uid, existing.revision)) == payload.severity)
        if payload == existing.payload or normalized:
            claims[uid] = existing.model_copy(update={"title": submitted.title, "payload": payload})
            continue
        claims[uid] = existing.model_copy(update={
            "revision": existing.revision + 1, "payload": payload, "title": submitted.title,
            "disposition": "unresolved", "revised_by": attempt.attempt_id})
        revised.append(uid)
    return revised

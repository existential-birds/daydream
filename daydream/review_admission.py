"""Atomic admission of one model submission into a review: validate every item, then install them together.

A rejected batch changes nothing and names each distinct violation; an installed batch is final.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from functools import partial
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
    RuleChallengeSubmission,
    RuleClaimSubmission,
    RuleDiscoverySubmission,
    RulePayloadSubmission,
    TargetDecision,
    TargetSubmission,
    VerdictSubmission,
)
from daydream.findings import (
    committed_export_envelope_bytes,
    committed_finding_export_bytes,
    committed_findings_array_overhead,
)
from daydream.host_tool_state import MAX_REJECTION_BYTES, HostToolRejected
from daydream.redaction import redact_text

if TYPE_CHECKING:
    from collections.abc import Callable, Iterable, Mapping, Sequence

    from pydantic import JsonValue

    from daydream.committed_review_model import AttemptKind, ReviewTarget, SealedReview
    from daydream.host_tools import HostToolBinding
    from daydream.repository_rules import RepositoryRules
    from daydream.review_result import AnalyzedSubject, JsonObject
    from daydream.review_stage_inputs import SourceResolver, StageInputs


_VERDICT: TypeAdapter[ChallengeVerdict] = TypeAdapter(ChallengeVerdict)
# The ``(trajectory_id, invocation_id)`` of the evidence document an admission came from.
type EvidenceContext = tuple[str | None, str | None]
NO_CONTEXT: EvidenceContext = (None, None)


@dataclass
class Attempt:
    """One live dispatch: the targets and claim revisions it holds, and what it has admitted so far."""

    attempt_id: str
    kind: AttemptKind
    targets: tuple[str, ...]
    claims: dict[str, int]
    repository_rules: RepositoryRules | None = None
    binding: HostToolBinding | None = None
    judged: set[str] = field(default_factory=set)
    admitted_claims: list[str] = field(default_factory=list)
    progress: int = 0
    origin: Callable[[], EvidenceContext] = lambda: NO_CONTEXT

    def bound(self) -> HostToolBinding:
        assert self.binding is not None
        return self.binding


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
    allowed_rule_ids: frozenset[str]


type AnyClaimSubmission = ClaimSubmission | RuleClaimSubmission
type AnyReviewSubmission = (
    DiscoverySubmission | RuleDiscoverySubmission | ChallengeSubmission | RuleChallengeSubmission
)


@dataclass
class Batch:
    """One validated submission, ready to install, and the violations that refuse it."""

    decisions: dict[str, TargetDecision] = field(default_factory=dict)
    verdicts: dict[str, ChallengeVerdict] = field(default_factory=dict)
    claims: list[tuple[AnyClaimSubmission, ClaimPayload]] = field(default_factory=list)
    refused: dict[str, list[str]] = field(default_factory=dict)

    def check(self, label: str, run: Callable[[], None]) -> None:
        """Run one item's check; a rejection is counted under its message, never stopping the others."""
        try:
            run()
        except HostToolRejected as exc:
            self.refused.setdefault(str(exc), []).append(repr(redact_text(label)[:160]))

    def raise_refused(self) -> None:
        def text(ids: int) -> str:
            return "; ".join(f"{message} ({len(items)} item{'s' * (len(items) > 1)}"
                             f"{': ' + ', '.join(items[:ids]) if ids else ''})"
                             for message, items in self.refused.items())

        if self.refused:
            message = text(3)
            raise HostToolRejected(message if len(message.encode()) <= MAX_REJECTION_BYTES else text(0))


@dataclass
class _Validation:
    review: ReviewTables
    attempt: Attempt
    sources: SourceResolver
    batch: Batch = field(default_factory=Batch)
    updated: set[str] = field(default_factory=set)

    def decide(self, submitted: TargetSubmission) -> None:
        target_id, attempt_id = submitted.target_id, self.attempt.attempt_id
        if target_id not in self.attempt.targets:
            raise HostToolRejected("targets.target_id: decide only this assignment's targets; a file split into "
                                   "hunks is decided by its part ids")
        if target_id in self.batch.decisions or target_id in self.review.decisions:
            raise HostToolRejected("targets.target_id: already decided; each target is decided once and earlier "
                                   "decisions are final")
        if submitted.status == "not_reviewed":
            if not submitted.reason.strip():
                raise HostToolRejected("targets.reason: explain unfinished work")
            self.batch.decisions[target_id] = NotReviewedDecision(reason=submitted.reason, attempt_id=attempt_id)
            return
        options = self.review.targets[target_id].source_options
        selectors = submitted.evidence_refs or [AssignedSelector(source_id=ref.source_id, basis="supplied_diff",
                                                                 source_range=None) for ref in options[:MAX_REFS]]
        refs = self.sources.resolve(selectors, own=frozenset(ref.source_id for ref in options))
        self.batch.decisions[target_id] = ReviewedDecision(reason=submitted.reason, evidence_refs=refs,
                                                           attempt_id=attempt_id)

    def judge(self, submitted: VerdictSubmission) -> None:
        uid, duplicate_of = submitted.uid, submitted.duplicate_of
        claim = self.review.claims.get(uid)
        if claim is not None and claim.disposition != "unresolved":
            raise HostToolRejected(f"verdicts: claim {uid} is already {claim.disposition} and no longer unresolved")
        if (claim is None or uid in self.batch.verdicts or uid in self.attempt.judged
                or self.attempt.claims.get(uid) != submitted.revision or claim.revision != submitted.revision):
            raise HostToolRejected("verdicts: judge each assigned uid at its current revision at most once")
        if not submitted.grounds.strip():
            raise HostToolRejected("verdicts.grounds: retain substantive counterevidence or uncertainty")
        if (submitted.verdict == "duplicate") != (duplicate_of is not None):
            raise HostToolRejected("verdicts.duplicate_of: name the retained claim a duplicate restates, and only then")
        if duplicate_of is not None and (duplicate_of not in self.review.claims or uid in self._chain(duplicate_of)):
            raise HostToolRejected("verdicts.duplicate_of: name another retained claim that is not itself its "
                                   "duplicate")
        refs = self.sources.resolve(submitted.evidence_refs) if submitted.evidence_refs else claim.payload.evidence_refs
        self.batch.verdicts[uid] = _VERDICT.validate_python({
            "verdict": submitted.verdict, "uid": uid, "revision": submitted.revision, "grounds": submitted.grounds,
            "evidence_refs": refs, "attempt_id": self.attempt.attempt_id,
            **({} if duplicate_of is None else {"duplicate_of": duplicate_of})})

    def _chain(self, uid: str) -> set[str]:
        """*uid* and every claim its duplicate verdicts lead to, counting this batch's verdicts as recorded."""
        chain: set[str] = set()
        current: str | None = uid
        while current is not None and current not in chain:
            chain.add(current)
            claim = self.review.claims[current]
            latest = self.batch.verdicts.get(current) or (claim.verdicts[-1] if claim.disposition == "duplicate"
                                                          else None)
            current = latest.duplicate_of if isinstance(latest, DuplicateVerdict) else None
        return chain

    def claim(self, submitted: AnyClaimSubmission) -> None:
        proposed = submitted.payload
        if not proposed.grounds.strip():
            raise HostToolRejected("claim.payload.grounds: retain concrete supporting grounds")
        if proposed.file not in self.review.files:
            raise HostToolRejected("claim.payload.file: choose a file from the changed-target inventory")
        rule_id = proposed.rule_id if isinstance(proposed, RulePayloadSubmission) else None
        if rule_id is not None and rule_id not in self.review.allowed_rule_ids:
            raise HostToolRejected("claim.payload.rule_id: cite only an id from the supplied repository rules, or null")
        refs = self.sources.resolve(proposed.evidence_refs)
        payload = ClaimPayload(**{**proposed.model_dump(exclude={"evidence_refs"}), "evidence_refs": refs})
        if payload.line is not None and not any(ref.path == payload.file and ref.source_range is not None
                                                and ref.source_range.covers(payload.line) for ref in refs):
            raise HostToolRejected("claim.payload.line: choose a line inside a cited source_range of the claim's file")
        if submitted.uid:
            payload = self._revision(submitted, payload)
        elif submitted.revision != 0:
            raise HostToolRejected('claims: a new claim uses uid="" and revision=0')
        elif any(retained.payload == payload for retained in self.review.claims.values()) or any(
                pending == payload for _, pending in self.batch.claims):
            raise HostToolRejected("claim.payload: a retained claim already states exactly this claim; omit it")
        self.batch.claims.append((submitted, payload))

    def _revision(self, submitted: AnyClaimSubmission, payload: ClaimPayload) -> ClaimPayload:
        existing = self.review.claims.get(submitted.uid)
        if (submitted.uid in self.updated or existing is None or existing.revision != submitted.revision
                or self.attempt.claims.get(submitted.uid) != submitted.revision):
            raise HostToolRejected("claim.uid/revision: revise a claim assigned to this work at its current "
                                   "revision, at most once per submission")
        self.updated.add(submitted.uid)
        if isinstance(submitted.payload, RulePayloadSubmission) or existing.payload.rule_id is None:
            return payload
        return payload.model_copy(update={"rule_id": existing.payload.rule_id})


def validate(review: ReviewTables, attempt: Attempt, submission: AnyReviewSubmission,
             sources: SourceResolver) -> Batch:
    """Check every item of a submission against current review state and the frozen sources."""
    run = _Validation(review, attempt, sources)
    batch = run.batch
    match submission:
        case DiscoverySubmission() | RuleDiscoverySubmission():
            for target in submission.targets:
                batch.check(target.target_id, partial(run.decide, target))
        case ChallengeSubmission() | RuleChallengeSubmission():
            for verdict in submission.verdicts:
                batch.check(verdict.uid, partial(run.judge, verdict))
        case _:
            assert_never(submission)
    claims: Sequence[AnyClaimSubmission] = submission.claims
    for index, claim in enumerate(claims):
        batch.check(claim.uid or f"claims[{index}]", partial(run.claim, claim))
    batch.raise_refused()
    return batch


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

    A semantic change resets to a fresh unresolved revision, except a confirming challenge that only
    normalizes severity to the host System 1 calibrated severity.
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
        normalized = (isinstance(batch.verdicts.get(uid), ConfirmedVerdict)
                      and payload.model_copy(update={"severity": existing.payload.severity}) == existing.payload
                      and review.calibrated.get((uid, existing.revision)) == payload.severity)
        update: dict[str, object] = {"title": submitted.title, "payload": payload}
        if payload != existing.payload and not normalized:
            update |= {"revision": existing.revision + 1, "disposition": "unresolved", "revised_by": attempt.attempt_id}
            revised.append(uid)
        claims[uid] = existing.model_copy(update=update)
    return revised


ACTIVE_DISPOSITIONS = frozenset({"unresolved", "confirmed"})


def _export_delta(
    batch: Batch, claims: Mapping[str, Claim], revised: Sequence[str], existing_bytes: Mapping[str, int],
    *, include_rule_id: bool,
) -> tuple[dict[str, int | None], int, int]:
    claimed = set(revised) | {sub.uid for sub, _ in batch.claims if sub.uid}
    updates: dict[str, int | None] = {}
    delta_bytes = delta_count = 0
    for uid in set(batch.verdicts) | claimed:
        old, claim = existing_bytes.get(uid), claims[uid]
        new = (None if claim.disposition not in ACTIVE_DISPOSITIONS else
               committed_finding_export_bytes(claim, include_rule_id=include_rule_id)
               if uid in claimed or old is None else old)
        if new != old:
            updates[uid] = new
            delta_bytes += (new or 0) - (old or 0)
            delta_count += int(new is not None) - int(old is not None)
    return updates, delta_bytes, delta_count


def _offending_claim(
    batch: Batch, claims: Mapping[str, Claim], revised: Sequence[str],
    existing_bytes: Mapping[str, int], updates: Mapping[str, int | None], *, remaining: int,
) -> tuple[str, int]:
    new_uids = iter(uid for uid in revised if claims[uid].revision == 1)
    running_over, best_growth, fallback = 0, -1, ("claims[0]", 0)
    seen = {u: s for u, s in existing_bytes.items() if u not in updates or updates[u] is not None}
    count = len(seen)
    entries = [(redact_text(sub.uid or f"claims[{index}]")[:160], sub.uid or next(new_uids))
               for index, (sub, _) in enumerate(batch.claims)]
    for label, uid in entries:
        if (size := updates.get(uid, existing_bytes.get(uid))) is None:
            continue
        prev_size, new_entry = seen.get(uid, 0), uid not in seen
        seen[uid] = size
        new_count = count + int(new_entry)
        growth = (size - prev_size) + (
            committed_findings_array_overhead(new_count) - committed_findings_array_overhead(count))
        count = new_count
        if growth > best_growth:
            best_growth, fallback = growth, (label, size)
        running_over += growth
        if remaining >= 0 and running_over > remaining:
            return label, size
    return fallback


class ClaimExportTracker:
    """Incremental O(1) active-claim ``findings.json`` byte tracker."""

    def __init__(self, run_id: str, subject: AnalyzedSubject, *, immutable_input: JsonObject | None,
                 include_rule_id: bool, target_count: int) -> None:
        self._envelope = committed_export_envelope_bytes(
            run_id, subject, immutable_input=immutable_input, include_rule_id=include_rule_id,
            target_count=target_count)
        self._include_rule_id, self._claims, self._active_bytes = include_rule_id, dict[str, int](), 0

    def release(self, uid: str) -> None:
        self._active_bytes -= self._claims.pop(uid, 0)

    def admit(self, kind: AttemptKind, batch: Batch, claims: Mapping[str, Claim], revised: Sequence[str],
              *, limit: int) -> None:
        updates, delta_bytes, delta_count = _export_delta(
            batch, claims, revised, self._claims, include_rule_id=self._include_rule_id)
        before_count, after_active = len(self._claims), self._active_bytes + delta_bytes
        before_bytes = self._envelope + committed_findings_array_overhead(before_count) + self._active_bytes
        after_bytes = self._envelope + committed_findings_array_overhead(before_count + delta_count) + after_active
        if batch.claims and after_bytes > before_bytes and after_bytes > limit:
            freed = {uid: self._claims[uid] for uid, size in updates.items() if size is None and uid in self._claims}
            base_count = before_count - len(freed)
            base_bytes = self._envelope + committed_findings_array_overhead(base_count) + (
                self._active_bytes - sum(freed.values()))
            oid, obytes = _offending_claim(batch, claims, revised, self._claims, updates, remaining=limit - base_bytes)
            guidance = ("submit verdicts with claims=[]" if kind == "challenge" else
                        "shorten optional prose so the claim fits, or mark affected targets not_reviewed "
                        "(never drop a finding to mark a target reviewed)")
            raise HostToolRejected(
                f"claims: active findings export size would exceed shared byte capacity (used={before_bytes}, "
                f"limit={limit}, remaining={max(0, limit - before_bytes)}, over_by={after_bytes - limit}; "
                f"offending={oid} ({obytes} bytes)); {guidance}",
                code="claims_capacity_exceeded")
        for uid, size in updates.items():
            self._claims.pop(uid, None) if size is None else self._claims.__setitem__(uid, size)
        self._active_bytes = after_active


class ClaimProvenance:
    """The originating ``(trajectory_id, invocation_id)`` of each claim, latest revision and verdict."""

    def __init__(self) -> None:
        self.created: dict[str, EvidenceContext] = {}
        self.revised: dict[str, EvidenceContext] = {}
        self.verdicts: dict[tuple[str, int, str], EvidenceContext] = {}

    def record(self, origin: EvidenceContext, attempt_id: str, verdicts: Mapping[str, ChallengeVerdict],
               claims: Mapping[str, Claim], revised: Iterable[str]) -> None:
        for uid, verdict in verdicts.items():
            self.verdicts[uid, verdict.revision, attempt_id] = origin
        for uid in revised:
            if claims[uid].revision == 1:
                self.created[uid] = origin
            self.revised[uid] = origin

    def candidate(self, claim: Claim, *, survived: bool) -> JsonObject:
        """One ``candidate_claims`` entry: the claim, its disposition, its verdicts and where each originated."""
        created, revised = self.created.get(claim.uid, NO_CONTEXT), self.revised.get(claim.uid, NO_CONTEXT)
        latest = claim.verdicts[-1] if claim.verdicts else None
        verdicts: list[JsonValue] = []
        for verdict in claim.verdicts:
            origin = self.verdicts.get((claim.uid, verdict.revision, verdict.attempt_id), NO_CONTEXT)
            verdicts.append({**verdict.model_dump(mode="json", exclude={"uid"}),
                             "trajectory_id": origin[0], "invocation_id": origin[1]})
        subsumed = ([latest.duplicate_of] if claim.disposition == "duplicate"
                    and isinstance(latest, DuplicateVerdict) and latest.revision == claim.revision else [])
        return {**claim.model_dump(mode="json", include={"uid", "item_uid", "id", "revision", "title"}),
                **claim.payload.model_dump(mode="json"), "disposition": claim.disposition, "survived": survived,
                "subsumed_by": subsumed,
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
    for key in ("system1_triage", "system1_cross_assignment", "system1_challenge_triage"):
        if isinstance(rows := sealed.settings.get(key), dict):
            value[key] = rows
    for name, scorer in (("confidence", sealed.confidence), ("risk", sealed.risk)):
        dumped: JsonObject = scorer.model_dump(mode="json")
        if isinstance(system1 := sealed.settings.get(f"system1_{name}"), dict):
            dumped["system1"] = dict(system1)
        value[name] = dumped
    return value

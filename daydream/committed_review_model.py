"""Typed committed-review records: model submissions, host decisions, claims, attempts and the sealed result.

Every union is discriminated by one literal field; model-facing schemas are generated from these
models (``strict_model_schema``), never hand-written.
"""

from __future__ import annotations

import json
import re
from collections import Counter
from dataclasses import dataclass
from typing import Annotated, Any, Literal

from pydantic import Field

from daydream.committed_review_prompts import (
    EVIDENCE_REFS_CLAIM_DESC,
    EVIDENCE_REFS_TARGET_DESC,
    EVIDENCE_REFS_VERDICT_DESC,
)
from daydream.diagnostics import has_unicode_controls
from daydream.repo_config import StrictModel
from daydream.repository_paths import REPOSITORY_FILE_PATH_MAX_LENGTH
from daydream.review_budget import StopRecord
from daydream.review_result import AnalyzedSubject, TerminalResult
from daydream.severity import Severity

type Text = Annotated[str, Field(min_length=1, max_length=4096)]
type Identifier = Annotated[str, Field(max_length=512)]
type RepoPath = Annotated[str, Field(min_length=1, max_length=REPOSITORY_FILE_PATH_MAX_LENGTH)]
type Reason = Annotated[str, Field(max_length=1024)]
type Probability = Annotated[float, Field(ge=0.0, le=1.0, allow_inf_nan=False)]
type Basis = Literal["supplied_diff", "source_inspection", "executed_check"]
type InspectedBasis = Literal["source_inspection", "executed_check"]
type Side = Literal["old", "new"]
type SeverityLevel = Literal["high", "medium", "low"]
MAX_REFS = 4
MAX_BATCH_ITEMS = 128
ADMIT_TOOL = "review_admit"
LOOKUP_TOOL = "review_source"
HOST_SYSTEM1_ATTEMPT = "host:system1"
INVESTIGATION_KINDS = frozenset({"discovery", "follow_up", "cross_assignment"})
type AttemptKind = Literal["discovery", "follow_up", "cross_assignment", "challenge"]


class LineRange(StrictModel):
    start: Annotated[int, Field(ge=1)]
    end: Annotated[int, Field(ge=1)]

    def contains(self, other: LineRange) -> bool:
        return self.start <= other.start <= other.end <= self.end


# Model-facing selectors ------------------------------------------------------------------------


class AssignedSelector(StrictModel):
    """Assigned selector with exact source_id from source_options (required in non-empty refs)."""

    source_id: Annotated[str, Field(pattern=r"^source:[1-9][0-9]{0,8}$")]
    basis: Basis
    source_range: LineRange | None


class SupportingSelector(StrictModel):
    """Optional supporting file selector; may accompany an assigned source_id, never replace it."""

    path: RepoPath
    side: Side
    source_range: LineRange
    basis: InspectedBasis


type Selectors = Annotated[list[AssignedSelector | SupportingSelector], Field(max_length=MAX_REFS)]

# Canonical references --------------------------------------------------------------------------


class AssignedRef(StrictModel):
    """One planned source of a target: a diff side's line range, or the diff metadata of a range-less change."""

    role: Literal["assigned"] = "assigned"
    source_id: str
    target_id: str
    path: str
    side: Literal["old", "new", "diff"]
    source_range: LineRange | None
    basis: Basis = "supplied_diff"


class SupportingRef(StrictModel):
    """A captured unchanged-or-changed file's line range, validated once against the pinned revision."""

    role: Literal["supporting"] = "supporting"
    path: RepoPath
    side: Side
    source_range: LineRange
    basis: InspectedBasis


type SourceRef = Annotated[AssignedRef | SupportingRef, Field(discriminator="role")]
type Refs = Annotated[list[SourceRef], Field(max_length=MAX_REFS)]

# Targets and decisions -------------------------------------------------------------------------


class _Target(StrictModel):
    target_id: str
    file: str
    source_options: list[AssignedRef]
    binary: bool = False


class FileTarget(_Target):
    kind: Literal["file"] = "file"


class HunkTarget(_Target):
    """One hunk of a file too large for one assignment; a large hunk is paged by review_source."""

    kind: Literal["hunk"] = "hunk"
    hunk_index: int
    old_start: int
    old_count: int
    new_start: int
    new_count: int


type ReviewTarget = Annotated[FileTarget | HunkTarget, Field(discriminator="kind")]


class ReviewedDecision(StrictModel):
    status: Literal["reviewed"] = "reviewed"
    reason: Reason
    evidence_refs: Refs
    attempt_id: str


class NotReviewedDecision(StrictModel):
    """A model's explicit unfinished decision, or (``attempt_id=None``) a target no admission decided."""

    status: Literal["not_reviewed"] = "not_reviewed"
    reason: Reason
    attempt_id: str | None = None


class HostBinaryDecision(StrictModel):
    status: Literal["host_binary"] = "host_binary"
    evidence_refs: Refs


class System1SkippedDecision(StrictModel):
    """Opt-in System 1 non-behavioral fast path; carries at most four of the target's sources (#2005)."""

    status: Literal["system1_skipped"] = "system1_skipped"
    model: Annotated[str, Field(min_length=1, max_length=256)]
    p_non_behavioral: Probability
    p_cross_file: Probability
    threshold: Probability
    evidence_refs: Refs


type TargetDecision = Annotated[
    ReviewedDecision | NotReviewedDecision | HostBinaryDecision | System1SkippedDecision,
    Field(discriminator="status"),
]
COVERED_STATUSES = frozenset({"reviewed", "host_binary", "system1_skipped"})
HOST_STATUSES = frozenset({"host_binary", "system1_skipped"})


class TargetSubmission(StrictModel):
    target_id: RepoPath
    status: Literal["reviewed", "not_reviewed"]
    reason: Reason
    evidence_refs: Annotated[Selectors, Field(description=EVIDENCE_REFS_TARGET_DESC)]


# Claims and verdicts ---------------------------------------------------------------------------


class _Payload(StrictModel):
    claim: Text
    trigger: Text
    consequence: Text
    grounds: Text
    file: Text
    line: Annotated[int, Field(ge=1)] | None
    severity: SeverityLevel


class PayloadSubmission(_Payload):
    evidence_refs: Annotated[Selectors, Field(min_length=1, description=EVIDENCE_REFS_CLAIM_DESC)]


class ClaimPayload(_Payload):
    evidence_refs: Annotated[Refs, Field(min_length=1)]


class ClaimSubmission(StrictModel):
    """A new claim (``uid=""``, ``revision=0``) or an update of a retained claim's current revision."""

    uid: Identifier
    revision: Annotated[int, Field(ge=0)]
    title: Text
    payload: PayloadSubmission


class VerdictSubmission(StrictModel):
    uid: Identifier
    revision: Annotated[int, Field(ge=1)]
    verdict: Literal["confirmed", "rejected", "duplicate", "unresolved"]
    duplicate_of: Identifier | None
    grounds: Text
    evidence_refs: Annotated[Selectors, Field(description=EVIDENCE_REFS_VERDICT_DESC)]


class _Verdict(StrictModel):
    uid: str
    revision: int
    grounds: Text
    evidence_refs: Refs
    attempt_id: str


class ConfirmedVerdict(_Verdict):
    verdict: Literal["confirmed"] = "confirmed"


class RejectedVerdict(_Verdict):
    verdict: Literal["rejected"] = "rejected"


class DuplicateVerdict(_Verdict):
    """The claim restates ``duplicate_of``'s defect: it is settled without being delivered."""

    verdict: Literal["duplicate"] = "duplicate"
    duplicate_of: str


class UnresolvedVerdict(_Verdict):
    verdict: Literal["unresolved"] = "unresolved"


type ChallengeVerdict = Annotated[
    ConfirmedVerdict | RejectedVerdict | DuplicateVerdict | UnresolvedVerdict, Field(discriminator="verdict"),
]
type Disposition = Literal["confirmed", "rejected", "duplicate", "unresolved"]


class Claim(StrictModel):
    """A retained claim revision; ``attempt_id`` proposed it and ``revised_by`` authored its current revision."""

    uid: str
    item_uid: str
    id: int
    revision: int
    title: Text
    payload: ClaimPayload
    disposition: Disposition = "unresolved"
    attempt_id: str
    revised_by: str
    verdicts: list[ChallengeVerdict] = Field(default_factory=list)

    def judged_fresh(self) -> bool:
        """A current-revision verdict matching the disposition, from a context that did not author it."""
        return any(v.revision == self.revision and v.verdict == self.disposition and v.attempt_id != self.revised_by
                   for v in self.verdicts)


class DiscoverySubmission(StrictModel):
    targets: Annotated[list[TargetSubmission], Field(max_length=MAX_BATCH_ITEMS)]
    claims: Annotated[list[ClaimSubmission], Field(max_length=MAX_BATCH_ITEMS)]


class ChallengeSubmission(StrictModel):
    verdicts: Annotated[list[VerdictSubmission], Field(max_length=MAX_BATCH_ITEMS)]
    claims: Annotated[list[ClaimSubmission], Field(max_length=MAX_BATCH_ITEMS)]


class LookupRequest(StrictModel):
    target_id: Annotated[str, Field(max_length=4096)] | None
    path: Annotated[str, Field(max_length=4096)] | None
    historical_context: Literal["title", "body", "context"] | None
    cursor: Annotated[str, Field(max_length=256)] | None


# Attempts --------------------------------------------------------------------------------------


class AttemptRecord(StrictModel):
    """One dispatch of planned work: what it held, whether it was accepted, and the stop that ended it."""

    attempt_id: str
    kind: AttemptKind
    targets: list[str]
    claims: dict[str, int]
    accepted: bool
    settled: bool
    cleanup_complete: bool
    stop: StopRecord | None
    allocation: int | None
    route: str | None = None


class HostStop(StrictModel):
    """A stop no attempt owns: a refused dispatch of ``kind`` or a run-wide host failure."""

    kind: str
    stop: StopRecord
    cleanup_complete: bool = True


# Sealed enrichments ----------------------------------------------------------------------------


class Scorer(StrictModel):
    id: Literal["system1", "model"]
    version: Literal[1] = 1
    model: str | None


class ScoredConfidence(StrictModel):
    kind: Literal["scored"] = "scored"
    score: Annotated[int, Field(ge=0, le=5)]
    rationale: Annotated[str, Field(min_length=1, max_length=240)]
    scorer: Scorer


class UnscoredConfidence(StrictModel):
    kind: Literal["unscored"] = "unscored"
    reason: Literal["incomplete_coverage", "nothing_reviewed", "scorer_unavailable", "scorer_failed"]


class RatedRisk(StrictModel):
    kind: Literal["rated"] = "rated"
    level: Literal["low", "medium", "high", "critical"]
    rationale: Annotated[str, Field(min_length=1, max_length=240)]
    scorer: Scorer


class UnratedRisk(StrictModel):
    kind: Literal["unrated"] = "unrated"
    reason: Literal["not_requested", "incomplete_coverage", "nothing_reviewed", "scorer_unavailable",
                    "scorer_failed"]


CHANGE_SUMMARY_MAX_FILES = 25
_SUMMARY_MARKUP = re.compile(r"--!?>|```|~~~|!\[|\][(:]|<[A-Za-z/!?]")


def summary_text_error(value: str, max_chars: int) -> str | None:
    """Why *value* is not single-line plain text within *max_chars*, or ``None``."""
    if not value.strip():
        return "must not be blank"
    if len(value) > max_chars:
        return f"exceeds {max_chars} characters"
    if has_unicode_controls(value):
        return "must be single-line plain text without control or bidi characters"
    if _SUMMARY_MARKUP.search(value):
        return "must be plain text without HTML tags/comments, code fences, or Markdown links/images"
    return None


class SummaryFile(StrictModel):
    path: RepoPath
    added_lines: Annotated[int, Field(ge=0)]
    removed_lines: Annotated[int, Field(ge=0)]
    binary: bool
    description: Annotated[str, Field(min_length=1, max_length=200)]


class BuiltChangeSummary(StrictModel):
    kind: Literal["built"] = "built"
    overview: Annotated[str, Field(min_length=1, max_length=600)]
    key_changes: Annotated[list[Annotated[str, Field(min_length=1, max_length=240)]],
                           Field(min_length=1, max_length=8)]
    files: Annotated[list[SummaryFile], Field(min_length=1, max_length=CHANGE_SUMMARY_MAX_FILES)]
    total_files: Annotated[int, Field(ge=1)]
    generator: Scorer

    @property
    def more_files(self) -> int:
        return self.total_files - len(self.files)


class UnavailableChangeSummary(StrictModel):
    kind: Literal["unavailable"] = "unavailable"
    reason: Literal["not_requested", "no_changes", "incomplete_review", "generation_failed"]


type ConfidenceResult = Annotated[ScoredConfidence | UnscoredConfidence, Field(discriminator="kind")]
type RiskResult = Annotated[RatedRisk | UnratedRisk, Field(discriminator="kind")]
type ChangeSummaryResult = Annotated[BuiltChangeSummary | UnavailableChangeSummary, Field(discriminator="kind")]

REVIEW_CONFIDENCE_CRITERIA: tuple[str, ...] = (
    "Critical problems: the change is broken or unsafe on a main path "
    "(data loss, a security hole, or a crash) and needs rework before merge.",
    "Critical problems: at least one confirmed finding is a severe defect that must be fixed before merge.",
    "Significant bugs: the confirmed findings are real bugs in behaviour that users or callers depend on.",
    "Implementation issues: the confirmed findings are real but contained problems with limited impact.",
    "Minor polish: the confirmed findings are small, low-risk improvements.",
)
REVIEW_RISK_INSTRUCTION = (
    "Classify the inherent operational and security risk level of this code change "
    "based strictly on what the changed code does, not on file names or paths."
)
REVIEW_RISK_CRITERIA: dict[str, str] = {
    "low": "Low risk: isolated, easily reversible change with narrow behavioral impact (docs, comments, formatting, "
           "tests, local refactoring, or non-critical logging/UI tweaks that cannot corrupt data, weaken security, "
           "or disrupt core paths).",
    "medium": "Medium risk: routine behavioral change with contained blast radius (application logic, APIs, state "
              "handling, or configuration where a defect affects a feature or subset of users and recovery is "
              "straightforward).",
    "high": "High risk: complex or wide-blast-radius change to core workflows (concurrency, external contracts, "
            "persistence/caching, error recovery, build/deploy automation, or shared libraries where a mistake "
            "could cause outage, silent corruption, or broad regressions).",
    "critical": "Critical risk: change to security, auth, billing, or irreversible data boundaries (authentication, "
                "authorization, cryptography, secrets/credentials, financial flows, irreversible schema/data "
                "migrations, or access controls where a mistake could cause a breach, data loss, or severe "
                "irreversible harm).",
}


def scored_confidence(score: int, findings: list[Claim], scorer: Scorer) -> ScoredConfidence:
    """A score with its host-composed rationale."""
    if score == 5:
        return ScoredConfidence(score=5, rationale="Complete review with no findings.", scorer=scorer)
    counts = Counter[str](finding.payload.severity for finding in findings)
    breakdown = ", ".join(f"{counts[level]} {level}" for level in Severity if counts[level])
    label = REVIEW_CONFIDENCE_CRITERIA[score].split(":", 1)[0]
    total = len(findings)
    return ScoredConfidence(score=score, scorer=scorer,
                            rationale=f"{label}: {total} finding{'' if total == 1 else 's'} to resolve ({breakdown}).")


def rated_risk(level: Literal["low", "medium", "high", "critical"], stats: tuple[int, int, int],
               scorer: Scorer) -> RatedRisk:
    """A risk level with its host-composed rationale from ``(files, added, removed)``."""
    files, added, removed = stats
    summary = REVIEW_RISK_CRITERIA[level].split(" (", 1)[0]
    return RatedRisk(level=level, scorer=scorer,
                     rationale=f"{summary} ({files} file{'' if files == 1 else 's'}, +{added}/-{removed} lines).")


# The sealed result -----------------------------------------------------------------------------


class SealedReview(StrictModel):
    """The one sealed committed-review record; ``subject.kind`` names what was reviewed."""

    schema_version: Literal[1] = 1
    run_id: str
    subject: AnalyzedSubject
    planned_work_id: Annotated[str, Field(pattern=r"^[0-9a-f]{64}$")]
    targets: list[ReviewTarget]
    decisions: dict[str, TargetDecision]
    claims: list[Claim]
    findings: list[Claim]
    attempts: list[AttemptRecord]
    host_stops: list[HostStop]
    terminal_result: TerminalResult
    confidence: ConfidenceResult
    risk: RiskResult
    change_summary: ChangeSummaryResult
    settings: dict[str, Any]
    immutable_input: dict[str, Any] | None = None

    def to_dict(self) -> dict[str, Any]:
        value: dict[str, Any] = self.model_dump(mode="json")
        return value


def delivered(claims: list[Claim]) -> list[Claim]:
    """Confirmed claims: a duplicate, rejected or unresolved claim is never delivered."""
    return [claim for claim in claims if claim.disposition == "confirmed"]


@dataclass(frozen=True)
class CommittedReviewResult:
    """Sealed JSON bytes plus independent installation, capture and delivery facts.

    ``summary`` is the validated review summary staged beside the sealed result, or ``None``
    when output staging failed before it was staged (``output_error`` says why).
    """

    json_text: str
    output_installed: bool
    capture_state: str
    delivery_state: str = "not_requested"
    output_error: str | None = None
    summary: dict[str, Any] | None = None

    def to_dict(self) -> dict[str, Any]:
        value: dict[str, Any] = json.loads(self.json_text)
        return value

    @property
    def complete(self) -> bool:
        return self.output_installed and self.to_dict()["terminal_result"]["analysis_state"] == "complete"


def head_line(claim: Claim) -> int | None:
    """The claim's line as a head line: only when a new-side reference of its file covers it."""
    line = claim.payload.line
    if line is None:
        return None
    covered = any(ref.side == "new" and ref.path == claim.payload.file and ref.source_range is not None
                  and ref.source_range.start <= line <= ref.source_range.end for ref in claim.payload.evidence_refs)
    return line if covered else None

"""Typed committed-review records: model submissions, host decisions, claims, attempts and the sealed result.

Every union is discriminated by one literal field; model-facing schemas are generated from these
models (``strict_model_schema``), never hand-written.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from typing import Annotated, Literal

from pydantic import Field, JsonValue

from daydream.repo_config import StrictModel
from daydream.repository_paths import REPOSITORY_FILE_PATH_MAX_LENGTH
from daydream.review_budget import StopRecord
from daydream.review_result import AnalyzedSubject, JsonObject, TerminalResult

type Text = Annotated[str, Field(min_length=1, max_length=4096)]
type Identifier = Annotated[str, Field(max_length=512)]
type RepoPath = Annotated[str, Field(min_length=1, max_length=REPOSITORY_FILE_PATH_MAX_LENGTH)]
type Reason = Annotated[str, Field(max_length=1024)]
type Probability = Annotated[float, Field(ge=0.0, le=1.0, allow_inf_nan=False)]
type Basis = Literal["supplied_diff", "source_inspection", "executed_check"]
type InspectedBasis = Literal["source_inspection", "executed_check"]
type Side = Literal["old", "new"]
type Settings = dict[str, JsonValue]
MAX_REFS = 4
MAX_BATCH_ITEMS = 128
ADMIT_TOOL = "review_admit"
LOOKUP_TOOL = "review_source"
HOST_SYSTEM1_ATTEMPT = "host:system1"
INVESTIGATION_KINDS = frozenset({"discovery", "follow_up", "cross_assignment"})
type AttemptKind = Literal["discovery", "follow_up", "cross_assignment", "challenge"]



def section(settings: Settings, key: str) -> JsonObject:
    """One nested object of the recorded settings, created empty when absent."""
    value = settings.setdefault(key, {})
    assert isinstance(value, dict), key
    return value


_REFS_RULE = ("MUST include at least one assigned source_id copied verbatim from source_options (via review_source); "
              "supporting path selectors alone are rejected.")


class LineRange(StrictModel):
    start: Annotated[int, Field(ge=1)]
    end: Annotated[int, Field(ge=1)]

    def contains(self, other: LineRange) -> bool:
        return self.start <= other.start <= other.end <= self.end

    def covers(self, line: int) -> bool:
        return self.start <= line <= self.end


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
HOST_STATUSES = ("host_binary", "system1_skipped")


class TargetSubmission(StrictModel):
    target_id: RepoPath
    status: Literal["reviewed", "not_reviewed"]
    reason: Reason
    evidence_refs: Annotated[Selectors, Field(description=(
        "Use [] on a reviewed target to record up to four of its assigned sources, or [] on not_reviewed. "
        "Whenever non-empty on a reviewed target, MUST include at least one of that target's own assigned "
        "source_ids copied verbatim from source_options; supporting path selectors alone are rejected."))]


class _Payload(StrictModel):
    claim: Text
    trigger: Text
    consequence: Text
    grounds: Text
    file: Text
    line: Annotated[int, Field(ge=1)] | None
    severity: Literal["high", "medium", "low"]


class PayloadSubmission(_Payload):
    evidence_refs: Annotated[Selectors, Field(min_length=1, description=(
        f"Required non-empty (1 to 4 selectors): {_REFS_RULE}"))]


class ClaimPayload(_Payload):
    evidence_refs: Annotated[Refs, Field(min_length=1)]


class ClaimSubmission(StrictModel):
    """A new claim (``uid=""``, ``revision=0``) or an update of a retained claim's current revision."""

    uid: Identifier
    revision: Annotated[int, Field(ge=0)]
    title: Text
    payload: PayloadSubmission


type Verdict = Literal["confirmed", "rejected", "duplicate", "unresolved"]


class VerdictSubmission(StrictModel):
    uid: Identifier
    revision: Annotated[int, Field(ge=1)]
    verdict: Verdict
    duplicate_of: Identifier | None
    grounds: Text
    evidence_refs: Annotated[Selectors, Field(description=(
        f"Use [] to inherit the judged claim's evidence. Whenever non-empty (1 to 4 selectors), {_REFS_RULE}"))]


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


class Claim(StrictModel):
    """A retained claim revision; ``attempt_id`` proposed it and ``revised_by`` authored its current revision."""

    uid: str
    item_uid: str
    id: int
    revision: int
    title: Text
    payload: ClaimPayload
    disposition: Verdict = "unresolved"
    attempt_id: str
    revised_by: str
    verdicts: list[ChallengeVerdict] = Field(default_factory=list)

    def judged_fresh(self) -> bool:
        """A current-revision verdict matching the disposition, from a context that did not author it."""
        return any(v.revision == self.revision and v.verdict == self.disposition and v.attempt_id != self.revised_by
                   for v in self.verdicts)

    def host_judged(self) -> bool:
        return any(v.attempt_id == HOST_SYSTEM1_ATTEMPT for v in self.verdicts)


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


type RiskLevel = Literal["low", "medium", "high", "critical"]


class RatedRisk(StrictModel):
    kind: Literal["rated"] = "rated"
    level: RiskLevel
    rationale: Annotated[str, Field(min_length=1, max_length=240)]
    scorer: Scorer


class UnratedRisk(StrictModel):
    kind: Literal["unrated"] = "unrated"
    reason: Literal["not_requested", "incomplete_coverage", "nothing_reviewed", "scorer_unavailable",
                    "scorer_failed"]


CHANGE_SUMMARY_MAX_FILES = 25
type Description = Annotated[str, Field(min_length=1, max_length=200)]
type Bullet = Annotated[str, Field(min_length=1, max_length=240)]
type Overview = Annotated[str, Field(min_length=1, max_length=600)]


class SummaryFile(StrictModel):
    path: RepoPath
    added_lines: Annotated[int, Field(ge=0)]
    removed_lines: Annotated[int, Field(ge=0)]
    binary: bool
    description: Description


class BuiltChangeSummary(StrictModel):
    kind: Literal["built"] = "built"
    overview: Overview
    key_changes: Annotated[list[Bullet], Field(min_length=1, max_length=8)]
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
    settings: Settings
    immutable_input: JsonObject | None = None

    def to_dict(self) -> JsonObject:
        return self.model_dump(mode="json")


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
    summary: JsonObject | None = None

    def to_dict(self) -> JsonObject:
        value: JsonObject = json.loads(self.json_text)
        return value

    @property
    def sealed(self) -> SealedReview:
        return SealedReview.model_validate_json(self.json_text, strict=False)

    @property
    def complete(self) -> bool:
        return self.output_installed and self.sealed.terminal_result.analysis_state == "complete"


def head_line(claim: Claim) -> int | None:
    """The claim's line as a head line: only when a new-side reference of its file covers it."""
    line = claim.payload.line
    covered = line is not None and any(
        ref.side == "new" and ref.path == claim.payload.file and ref.source_range is not None
        and ref.source_range.covers(line) for ref in claim.payload.evidence_refs)
    return line if covered else None

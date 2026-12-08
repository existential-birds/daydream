"""The reviewed subject and the terminal coverage result of one review.

Findings count and pipeline exit status never establish analysis completeness: only the
typed phase outcomes a review seals do.
"""
from __future__ import annotations

from dataclasses import dataclass, field as dataclass_field
from typing import TYPE_CHECKING, Annotated, Literal

from pydantic import Field, JsonValue, TypeAdapter

from daydream.repo_config import StrictModel
from daydream.review_budget import ReasonCode, StopRecord

if TYPE_CHECKING:
    from collections.abc import Mapping

type Sha256 = Annotated[str, Field(pattern=r"^[0-9a-f]{64}$")]
type Identity = Annotated[str, Field(min_length=1, max_length=512)]
type JsonObject = dict[str, JsonValue]


@dataclass(frozen=True)
class FinalizedReview:
    """Callback-owned copies of terminal evidence, findings, usage and the review summary.

    Missing delivery is unavailable analysis. ``summary`` is the validated committed-review
    summary written beside the sealed review (``deep/review-summary.json``) when Daydream
    delivers it, and ``{}`` when a direct caller supplies none.
    """

    terminal_result: JsonObject
    items: list[JsonObject]
    usage: JsonObject = dataclass_field(default_factory=dict)
    summary: JsonObject = dataclass_field(default_factory=dict)


class _Subject(StrictModel):
    head_sha: Identity
    merge_base_sha: Identity
    diff_key: Identity
    pr_base_sha: Identity | None = None


class CommittedSubject(_Subject):
    """Commits only: exactly ``merge_base_sha...head_sha``."""

    kind: Literal["committed"] = "committed"


class ImmutableSubject(_Subject):
    """A trusted immutable envelope's materialized commits."""

    kind: Literal["immutable"] = "immutable"


class LocalSubject(_Subject):
    """A captured working source; its new side is ``source_id``, not ``head_sha``."""

    kind: Literal["local"] = "local"
    source_id: Sha256


class WorktreeSubject(_Subject):
    """Commits plus the checkout's tracked uncommitted edits, frozen when the diff was taken."""

    kind: Literal["worktree"] = "worktree"


type AnalyzedSubject = Annotated[CommittedSubject | ImmutableSubject | LocalSubject | WorktreeSubject,
                                 Field(discriminator="kind")]


_SUBJECT: TypeAdapter[AnalyzedSubject] = TypeAdapter(AnalyzedSubject)


def analyzed_subject(kind: Literal["committed", "immutable", "local", "worktree"], head_sha: str, merge_base_sha: str,
                     diff_key: str, *, pr_base_sha: str | None = None, source_id: str | None = None) -> AnalyzedSubject:
    """The one subject a review analyzed; only a local subject carries a captured ``source_id``."""
    return _SUBJECT.validate_python({"kind": kind, "head_sha": head_sha, "merge_base_sha": merge_base_sha,
                                     "diff_key": diff_key, "pr_base_sha": pr_base_sha,
                                     **({"source_id": source_id} if kind == "local" else {})})


def capture_revision(subject: _Subject) -> JsonObject:
    """The dataset's ``analyzed_revision`` record of a subject: its identities without the subject kind."""
    return subject.model_dump(mode="json", exclude={"kind"}, exclude_none=True)


def source_revision(subject: _Subject, side: str) -> str:
    """Keep actual HEAD provenance separate from captured working-content identity."""
    if side == "old":
        return subject.merge_base_sha
    return subject.source_id if isinstance(subject, LocalSubject) else subject.head_sha


class PhaseOutcome(StrictModel):
    status: Literal["complete", "incomplete"]
    reason_codes: list[ReasonCode] = Field(default_factory=list)
    noop: bool = False


class TerminalResult(StrictModel):
    """Aggregate coverage derived once from typed phase outcomes; see ``terminal_result``."""

    schema_version: Literal[1] = 1
    run_id: Identity
    analyzed_revision: AnalyzedSubject
    analysis_state: Literal["complete", "incomplete", "failed"]
    pipeline_state: Literal["completed", "failed", "cancelled"]
    reason_codes: list[ReasonCode]
    projection_valid: bool
    cause: StopRecord | None
    phases: dict[str, PhaseOutcome]
    targets: dict[str, int]


def validate_terminal_result(data: object, *, expected_head_sha: str | None = None) -> TerminalResult:
    """Parse a stored terminal result; a head differing from the outer artifact's is refused."""
    result = TerminalResult.model_validate(data, strict=False)
    if expected_head_sha is not None and result.analyzed_revision.head_sha != expected_head_sha:
        raise ValueError("terminal result head does not match outer artifact head")
    return result


def review_warnings(terminal: TerminalResult | Mapping[str, object] | None) -> tuple[str, ...]:
    """Name each unfinished phase of a sealed terminal result by its reason codes."""
    if terminal is None:
        return ()
    result = terminal if isinstance(terminal, TerminalResult) else validate_terminal_result(terminal)
    return tuple(f"{name}: {', '.join(outcome.reason_codes)}"
                 for name, outcome in sorted(result.phases.items()) if outcome.status != "complete")


def render_review_warnings(warnings: tuple[str, ...]) -> str:
    """An incomplete review must never look like a clean bill of health."""
    if not warnings:
        return ""
    return ("⚠️ **Review incomplete.** Findings from completed reviewers are included; "
            "additional issues may remain in the unfinished review.\n\n"
            + "\n".join(f"- {warning}" for warning in warnings))

"""Review inputs and results: the analyzed subject, trusted immutable envelopes, item identities and coverage.

Findings count and pipeline exit status never establish analysis completeness: only the typed phase
outcomes a review seals do.
"""
from __future__ import annotations

import json
from dataclasses import dataclass, field as dataclass_field
from typing import TYPE_CHECKING, Annotated, Literal, TypedDict, cast

from pydantic import ConfigDict, Field, JsonValue, TypeAdapter, ValidationError, with_config

from daydream.json_utils import canonical_json
from daydream.repo_config import StrictModel
from daydream.review_budget import ReasonCode, StopRecord

if TYPE_CHECKING:
    from collections.abc import Mapping, MutableMapping, Sequence

type Sha256 = Annotated[str, Field(pattern=r"^[0-9a-f]{64}$")]
type Identity = Annotated[str, Field(min_length=1, max_length=512)]
type JsonObject = dict[str, JsonValue]
# Captured author text is bounded before any of it reaches a model assignment: a pull request's title and
# body by GitHub's own limits in characters, so every pull request GitHub accepts parses, and other captured
# context by UTF-8 bytes.
HISTORICAL_CONTEXT_MAX_BYTES = 65536
_STRICT = ConfigDict(extra="forbid", strict=True)
_Sha = Annotated[str, Field(pattern=r"^(?:[0-9a-f]{40}|[0-9a-f]{64})$")]


@dataclass(frozen=True)
class FinalizedReview:
    """Callback-owned copies of terminal evidence, findings, usage and the review summary.

    Missing delivery is unavailable analysis. ``summary`` is the validated committed-review summary written
    beside the sealed review (``deep/review-summary.json``), and ``{}`` when a direct caller supplies none.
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
    kind: Literal["committed"] = "committed"


class ImmutableSubject(_Subject):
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


@with_config(_STRICT)
class Provenance(TypedDict):
    repository: Annotated[str, Field(pattern=r"^[A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+$", max_length=256)]
    pr_number: Annotated[int, Field(ge=1)]
    head_sha: _Sha
    requested_base_sha: _Sha
    comparison_base_sha: _Sha
    title: Annotated[str, Field(max_length=256)]
    body: Annotated[str, Field(max_length=65536)]
    context: Annotated[str, Field(max_length=HISTORICAL_CONTEXT_MAX_BYTES)]


@with_config(_STRICT)
class Materialization(TypedDict):
    kind: Literal["exact", "synthetic"]
    head_sha: _Sha
    requested_base_sha: _Sha
    comparison_base_sha: _Sha
    head_tree_sha: _Sha
    comparison_tree_sha: _Sha
    review_diff_key: Sha256
    bundle_sha256: Sha256 | None


@with_config(_STRICT)
class ImmutableInput(TypedDict):
    schema_version: Annotated[int, Field(ge=1, le=1)]
    provenance: Provenance
    materialization: Materialization


_IMMUTABLE = TypeAdapter(ImmutableInput)


def validate_immutable_input(value: object) -> ImmutableInput:
    """Reject unknown fields/versions and contradictory original/local identities of a trusted envelope."""
    try:
        valid = _IMMUTABLE.validate_python(value)
    except ValidationError as exc:
        location = "".join(f"[{part}]" if isinstance(part, int) else f".{part}" for part in exc.errors()[0]["loc"])
        raise ValueError(f"invalid immutable review input at ${location}") from None
    original, local = valid["provenance"], valid["materialization"]
    if any(part in {".", ".."} for part in original["repository"].split("/")):
        raise ValueError("immutable repository identity is malformed")
    # Strict strings already refuse text that is not well-formed Unicode; only context has a byte bound.
    if len(original["context"].encode()) > HISTORICAL_CONTEXT_MAX_BYTES:
        raise ValueError("immutable historical context exceeds its UTF-8 bound")
    if local["kind"] == "exact" and (original["head_sha"], original["requested_base_sha"],
                                     original["comparison_base_sha"]) != (
            local["head_sha"], local["requested_base_sha"], local["comparison_base_sha"]):
        raise ValueError("exact immutable objects differ from captured original identity")
    if local["kind"] == "synthetic" and (
            local["requested_base_sha"] != local["comparison_base_sha"] or local["bundle_sha256"] is None):
        raise ValueError("synthetic immutable input requires a two-commit base and frozen bundle evidence")
    return valid


@dataclass(frozen=True, init=False)
class ImmutableReviewInput:
    """A validated offline envelope frozen as canonical bytes: evidence, never publication authority."""

    json_text: str

    def __init__(self, value: object) -> None:
        object.__setattr__(self, "json_text", canonical_json(validate_immutable_input(value)))

    def to_dict(self) -> ImmutableInput:
        return cast("ImmutableInput", json.loads(self.json_text))


def _uid(item: Mapping[str, object], key: str) -> str:
    value = item.get(key)
    return value if isinstance(value, str) else ""


def stamp_item_uids(items: Sequence[MutableMapping[str, JsonValue]]) -> None:
    """Stamp missing ``item:<n>`` identities in place, preserving existing ones and skipping collisions.

    Item UIDs survive display renumbering; content fingerprints identify similar defects, not items.
    """
    taken = {_uid(item, "item_uid") for item in items}
    ordinal = 0
    for item in items:
        if _uid(item, "item_uid"):
            continue
        ordinal += 1
        while f"item:{ordinal}" in taken:
            ordinal += 1
        taken.add(uid := f"item:{ordinal}")
        item["item_uid"] = uid


def item_source_uids(item: Mapping[str, object]) -> list[str]:
    """Nonempty ``source_uids`` in first-seen order, else the item's own pre-merge ``uid``.

    Several items may derive from one record, so source UIDs never identify an item.
    """
    raw = item.get("source_uids")
    merged = dict.fromkeys(uid for uid in raw if isinstance(uid, str) and uid) if isinstance(raw, list) else {}
    own = _uid(item, "uid")
    return list(merged) or ([own] if own else [])


class PhaseOutcome(StrictModel):
    status: Literal["complete", "incomplete"]
    reason_codes: list[ReasonCode] = Field(default_factory=list)
    noop: bool = False


class TerminalResult(StrictModel):
    """Aggregate coverage derived once from typed phase outcomes."""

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

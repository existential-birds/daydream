"""The typed ``daydream.run.v6`` record: Pydantic sections, value-free errors and trajectory checks.

A run record is one canonical JSON object; its stored bytes stay the producer's canonical JSON,
validated here without rewriting.
"""

from __future__ import annotations

import hashlib
import json
from contextlib import contextmanager
from datetime import datetime
from typing import TYPE_CHECKING, Annotated, Literal, Self

from pydantic import (
    BaseModel,
    BeforeValidator,
    Field,
    JsonValue,
    StrictInt,
    StringConstraints,
    TypeAdapter,
    model_validator,
)

from daydream.evidence.journal import read_document_view
from daydream.json_utils import canonical_json
from daydream.repo_config import StrictModel

if TYPE_CHECKING:
    from collections.abc import Iterator, Mapping

RUN_SCHEMA_VERSION = "daydream.run.v6"
JsonObject = dict[str, JsonValue]
Outcome = Literal["success", "failed", "interrupted"]


class StoreError(ValueError):
    """Value-free, actionable failure at the public record-store boundary."""

    def __init__(self, code: str) -> None:
        self.code = code
        super().__init__(f"local record store: {code}")


class InvalidRecord(ValueError):
    """A record failed current-format validation; the message stays value-free."""


REJECTED = (InvalidRecord, RecursionError, OverflowError)
JSON: TypeAdapter[JsonValue] = TypeAdapter(JsonValue, config={"strict": True, "allow_inf_nan": False})


@contextmanager
def invalid(name: str) -> Iterator[None]:
    """Map any decoding or validation failure to the value-free ``invalid <name>`` error."""
    try:
        yield
    except StoreError:
        raise
    except (ValueError, TypeError, KeyError, UnicodeError, AttributeError) as error:
        field = "schema_version" if str(error) == "schema_version" else "record"
        raise InvalidRecord(f"invalid {name}: {field}") from None


def timestamp(value: str) -> datetime:
    try:
        result = datetime.fromisoformat(value)
    except TypeError, ValueError:
        raise StoreError("invalid_temporal_cutoff") from None
    if result.tzinfo is None:
        raise StoreError("invalid_temporal_cutoff")
    return result


def _present(value: object) -> object:
    if value is None:
        raise ValueError("an omittable field cannot be null")
    return value


type Omittable[T] = Annotated[T | None, BeforeValidator(_present)]
"""A field that may be absent but, when present, is never null."""
Sha256 = Annotated[str, StringConstraints(pattern=r"^[a-f0-9]{64}$")]
Identity = Annotated[str, StringConstraints(min_length=1)]


def _digest(text: str) -> str:
    return hashlib.sha256(text.encode()).hexdigest()


class AvailableEvidence[T](StrictModel):
    status: Literal["available"]
    value: T
    reason: str | None = None

    @model_validator(mode="after")
    def _value_present(self) -> Self:
        if self.value is None:
            raise ValueError("available evidence needs a value")
        return self


class AbsentEvidence(StrictModel):
    status: Literal["unavailable", "unproduced", "withheld", "failed"]
    value: None = None
    reason: str | None = None


type EvidenceSection[T] = Annotated[AvailableEvidence[T] | AbsentEvidence, Field(discriminator="status")]


class AnalyzedRevision(StrictModel):
    head_sha: Identity
    merge_base_sha: Identity
    diff_key: Identity
    pr_base_sha: str | None = None
    source_id: Omittable[Sha256] = None


class RepositoryRef(StrictModel):
    repo_slug: str | None
    remote_url: str | None
    host: str | None


class PrRef(StrictModel):
    number: Annotated[int, Field(ge=1)] | None
    repo: str | None


class OriginalTask(StrictModel):
    analyzed_revision: AnalyzedRevision
    diff: str
    diff_sha256: Sha256
    source_diff_sha256: Sha256 | None = None
    redaction: JsonObject | None = None
    repository: RepositoryRef
    pr: PrRef
    changed_files: list[str]
    input_scope: Literal["committed", "committed_and_tracked_worktree", "captured_working"]
    dirty_tracked: bool | None
    untracked_files_included: bool

    @model_validator(mode="after")
    def _consistent(self) -> Self:
        local = self.analyzed_revision.source_id is not None
        if local != (self.input_scope == "captured_working") or local != self.untracked_files_included:
            raise ValueError("captured source identity differs from input population policy")
        if self.diff_sha256 != _digest(self.diff):
            raise ValueError("original_task digest does not match captured content")
        return self


class FinalState(StrictModel):
    head_sha: str | None
    source_id: Omittable[Sha256] = None


class RecommendedPatch(StrictModel):
    patch: str
    sha256: Sha256
    source_sha256: Sha256 | None = None
    capture: JsonObject | None

    @model_validator(mode="after")
    def _digest(self) -> Self:
        if self.sha256 != _digest(self.patch):
            raise ValueError("recommended_patch digest does not match captured content")
        return self


class Trajectories(StrictModel):
    documents: Annotated[list[JsonObject], Field(min_length=1)]
    root_trajectory_id: Identity
    status: Literal["complete", "partial"]
    cutoff_at: str

    @model_validator(mode="after")
    def _cutoff(self) -> Self:
        timestamp(self.cutoff_at)
        return self


class FindingItem(StrictModel, extra="allow"):
    item_uid: Identity
    source_uids: list[Identity]
    fingerprint: Sha256


class Findings(StrictModel):
    items: list[FindingItem]
    terminal_coverage: JsonObject | None
    candidate_claims: Omittable[list[JsonObject]] = None
    confidence: JsonObject | None = None
    risk: JsonObject | None = None

    @model_validator(mode="after")
    def _unique(self) -> Self:
        if len({item.item_uid for item in self.items}) != len(self.items):
            raise ValueError("findings contain duplicate identities")
        if any(len(set(item.source_uids)) != len(item.source_uids) for item in self.items):
            raise ValueError("finding source_uids contain duplicate identities")
        return self


class RunRecord(StrictModel):
    """The validated ``daydream.run.v6`` record; stored bytes remain the producer's canonical JSON."""

    schema_version: Literal["daydream.run.v6"]
    run_id: Identity
    captured_at: str
    outcome: Outcome
    provenance: JsonObject
    completeness: JsonObject
    trace_id: str | None
    original_task: EvidenceSection[OriginalTask]
    final_state: EvidenceSection[FinalState]
    recommended_patch: EvidenceSection[RecommendedPatch]
    trajectories: EvidenceSection[Trajectories]
    findings: EvidenceSection[Findings]
    verification: EvidenceSection[Annotated[JsonObject, Field(min_length=1)]]

    @model_validator(mode="after")
    def _final_matches_task(self) -> Self:
        task, final = self.original_task, self.final_state
        if isinstance(task, AvailableEvidence) and isinstance(final, AvailableEvidence):
            source, head = task.value.analyzed_revision.source_id, task.value.analyzed_revision.head_sha
            if final.value.source_id != source or (source is not None and final.value.head_sha != head):
                raise ValueError("captured final state differs from reviewed source identity")
        timestamp(self.captured_at)
        return self


_SECTIONS = ("original_task", "final_state", "recommended_patch", "trajectories", "findings", "verification")
_UNPRODUCED: JsonObject = {"status": "unproduced", "value": None, "reason": None}


def validate_run(value: Mapping[str, JsonValue]) -> JsonObject:
    """Fill absent optional sections, validate the typed record and return its canonical value."""
    with invalid("RunRecord"):
        if value.get("schema_version") != RUN_SCHEMA_VERSION:
            raise ValueError("schema_version")
        JSON.validate_python(value)
        filled: JsonObject = {"provenance": {}, "completeness": {}, "trace_id": None, **value}
        for name in _SECTIONS:
            section = filled.get(name, {})
            if not isinstance(section, dict):
                raise TypeError("record")
            filled[name] = {**_UNPRODUCED, **section}
        RunRecord.model_validate(filled)
        result: JsonObject = json.loads(canonical_json(filled))
        return result


def portable_evidence_document(raw: bytes, *, trajectory_id: str, session_id: str) -> JsonObject:
    """Embed one evidence document's exact typed JSONL records with their source digest."""
    return {"trajectory_id": trajectory_id, "session_id": session_id,
            "sha256": hashlib.sha256(raw).hexdigest(), "evidence_jsonl": raw.decode("ascii")}


class PortableDocument(StrictModel):
    trajectory_id: str
    session_id: str
    sha256: str
    evidence_jsonl: str


def evidence_document_view(document: Mapping[str, JsonValue]) -> JsonObject:
    """Verify an embedded evidence document against its digest and identity, then reduce it."""
    try:
        portable = PortableDocument.model_validate(document)
    except ValueError:
        raise ValueError("evidence document fields are malformed") from None
    raw = portable.evidence_jsonl.encode("ascii")
    if hashlib.sha256(raw).hexdigest() != portable.sha256:
        raise ValueError("evidence document bytes differ from their digest")
    view = read_document_view(raw)
    if view["trajectory_id"] != portable.trajectory_id or view["session_id"] != portable.session_id:
        raise ValueError("evidence document identity differs from its records")
    return view


class _StepRef(BaseModel):
    step_id: StrictInt


class _Invocation(BaseModel, extra="allow"):
    """One invocation summary: identity, owning document and the steps it produced."""

    invocation_id: Identity
    trajectory_id: str = ""
    step_ids: list[StrictInt]


class _ForkSummary(BaseModel, extra="allow"):
    """A fork wrapper; a failed fork keeps its identity without a document."""

    trajectory_id: str
    invocations: list[dict[str, JsonValue]] = []


class _Extra(BaseModel):
    subtrajectories: list[dict[str, JsonValue]] = []


class _DocumentFacts(BaseModel):
    trajectory_id: Identity
    session_id: str
    steps: list[_StepRef]
    extra: _Extra = _Extra()


def _compatible(existing: tuple[JsonObject, bool] | None, incoming: tuple[JsonObject, bool]) -> bool:
    """Whether two summaries of one invocation agree; a fork wrapper may omit ``generation_lifecycle``."""
    if existing is None or existing[0] == incoming[0]:
        return True
    (left, left_nested), (right, right_nested) = existing, incoming
    if left_nested == right_nested:
        return False
    direct, nested = (right, left) if left_nested else (left, right)
    trimmed = {key: value for key, value in direct.items() if key != "generation_lifecycle"}
    return "generation_lifecycle" not in nested and trimmed == nested


class TrajectoryChecks:
    """Per-document trajectory checks that retain only the facts the run-level checks need."""

    def __init__(self, run_id: str, root_trajectory_id: str) -> None:
        self.run_id, self.root_trajectory_id = run_id, root_trajectory_id
        self.step_ids: dict[str, set[int]] = {}
        self.summaries: list[list[JsonObject]] = []
        self._known: dict[str, tuple[JsonObject, bool]] = {}

    def admit(self, document: JsonValue) -> str:
        """Check one document and return its canonical text."""
        with invalid("RunRecord"):
            if not isinstance(document, dict):
                raise TypeError("record")
            JSON.validate_python(document)
            facts = _DocumentFacts.model_validate(evidence_document_view(document))
            if facts.trajectory_id in self.step_ids:
                raise ValueError("trajectory documents need unique identities")
            if facts.session_id != self.run_id:
                raise ValueError("trajectory session_id differs from run_id")
            self.step_ids[facts.trajectory_id] = {step.step_id for step in facts.steps}
            self.summaries.append(facts.extra.subtrajectories)
            return canonical_json(document)

    def finish(self) -> None:
        with invalid("RunRecord"):
            if self.root_trajectory_id != self.run_id or self.run_id not in self.step_ids:
                raise ValueError("trajectory root identity differs from run_id")
            for summary in (summary for summaries in self.summaries for summary in summaries):
                if "invocation_id" in summary:
                    self._invocation(summary, nested=False)
                elif "trajectory_id" in summary:
                    for invocation in _ForkSummary.model_validate(summary).invocations:
                        self._invocation(invocation, nested=True)

    def _invocation(self, summary: JsonObject, *, nested: bool) -> None:
        invocation = _Invocation.model_validate(summary)
        actual = self.step_ids.get(invocation.trajectory_id)
        if actual is None:
            raise ValueError("invocation requires identity and an existing document")
        if not _compatible(self._known.get(invocation.invocation_id), (summary, nested)):
            raise ValueError("invocation identity has conflicting summaries")
        if len(set(invocation.step_ids)) != len(invocation.step_ids) or not set(invocation.step_ids) <= actual:
            raise ValueError("invocation step membership references absent or duplicate steps")
        if not nested or invocation.invocation_id not in self._known:
            self._known[invocation.invocation_id] = (summary, nested)

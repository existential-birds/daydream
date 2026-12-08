"""The typed ``daydream.run.v6`` record: Pydantic sections, value-free errors and trajectory checks.

A run record is one canonical JSON object; its stored bytes stay the producer's canonical JSON,
validated here without rewriting.
"""

from __future__ import annotations

import hashlib
import json
from contextlib import contextmanager
from datetime import datetime
from typing import TYPE_CHECKING, Annotated, Any, Literal, Self

from pydantic import BeforeValidator, Field, JsonValue, StringConstraints, TypeAdapter, model_validator

from daydream.evidence.journal import compatible_invocation_summary, read_document_view
from daydream.json_utils import canonical_json
from daydream.repo_config import StrictModel

if TYPE_CHECKING:
    from collections.abc import Iterator, Mapping

    pass


RUN_SCHEMA_VERSION = "daydream.run.v6"


Record = dict[str, Any]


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


JsonObject = dict[str, JsonValue]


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
        if self.diff_sha256 != hashlib.sha256(self.diff.encode()).hexdigest():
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
        if self.sha256 != hashlib.sha256(self.patch.encode()).hexdigest():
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
            source = task.value.analyzed_revision.source_id
            if (source is None) != (final.value.source_id is None) or (
                source is not None
                and (final.value.source_id != source or final.value.head_sha != task.value.analyzed_revision.head_sha)
            ):
                raise ValueError("captured final state differs from reviewed source identity")
        timestamp(self.captured_at)
        return self


_SECTIONS = ("original_task", "final_state", "recommended_patch", "trajectories", "findings", "verification")


def validate_run(value: Mapping[str, Any]) -> Record:
    """Fill absent optional sections, validate the typed record and return its canonical value."""
    with invalid("RunRecord"):
        if value.get("schema_version") != RUN_SCHEMA_VERSION:
            raise ValueError("schema_version")
        JSON.validate_python(value)
        filled = {"provenance": {}, "completeness": {}, "trace_id": None, **value}
        for name in _SECTIONS:
            filled[name] = {"status": "unproduced", "value": None, "reason": None, **filled.get(name, {})}
        RunRecord.model_validate(filled)
        return dict(json.loads(canonical_json(filled)))


def portable_evidence_document(raw: bytes, *, trajectory_id: str, session_id: str) -> dict[str, Any]:
    """Embed one evidence document's exact typed JSONL records with their source digest."""
    return {
        "trajectory_id": trajectory_id,
        "session_id": session_id,
        "sha256": hashlib.sha256(raw).hexdigest(),
        "evidence_jsonl": raw.decode("ascii"),
    }


def evidence_document_view(document: Mapping[str, Any]) -> dict[str, Any]:
    """Verify an embedded evidence document against its digest and identity, then reduce it."""
    if set(document) != {"trajectory_id", "session_id", "sha256", "evidence_jsonl"}:
        raise ValueError("evidence document fields are malformed")
    raw = document["evidence_jsonl"].encode("ascii")
    if hashlib.sha256(raw).hexdigest() != document["sha256"]:
        raise ValueError("evidence document bytes differ from their digest")
    view = read_document_view(raw)
    if view["trajectory_id"] != document["trajectory_id"] or view["session_id"] != document["session_id"]:
        raise ValueError("evidence document identity differs from its records")
    return view


class TrajectoryChecks:
    """Per-document trajectory checks that retain only the facts the run-level checks need."""

    def __init__(self, envelope: Record) -> None:
        self.run_id, self.root_trajectory_id = (
            envelope["run_id"],
            envelope["trajectories"]["value"]["root_trajectory_id"],
        )
        self.step_ids: dict[str, set[Any]] = {}
        self.summaries: list[Any] = []
        self._known: dict[str, tuple[dict[str, Any], bool]] = {}

    def admit(self, document: object) -> str:
        """Check one document and return its canonical text."""
        with invalid("RunRecord"):
            if not isinstance(document, dict):
                raise TypeError("record")
            JSON.validate_python(document)
            view = evidence_document_view(document)
            identity = view.get("trajectory_id")
            if not isinstance(identity, str) or not identity or identity in self.step_ids:
                raise ValueError("trajectory documents need unique identities")
            if view.get("session_id") != self.run_id:
                raise ValueError("trajectory session_id differs from run_id")
            self.step_ids[identity] = {step["step_id"] for step in view["steps"]}
            self.summaries.append((view.get("extra") or {}).get("subtrajectories", []))
            return canonical_json(document)

    def finish(self) -> None:
        with invalid("RunRecord"):
            if self.root_trajectory_id != self.run_id or self.run_id not in self.step_ids:
                raise ValueError("trajectory root identity differs from run_id")
            for summaries in self.summaries:
                if not isinstance(summaries, list) or not all(isinstance(summary, dict) for summary in summaries):
                    raise ValueError("trajectory invocation summaries must be an ordered array of mappings")
                for summary in summaries:
                    if "invocation_id" in summary:
                        self._invocation(summary, nested=False)
                    elif "trajectory_id" in summary:  # a failed fork keeps its identity without a document
                        for invocation in summary.get("invocations", []):
                            self._invocation(invocation, nested=True)

    def _invocation(self, invocation: dict[str, Any], *, nested: bool) -> None:
        invocation_id = invocation.get("invocation_id")
        actual = self.step_ids.get(invocation.get("trajectory_id", ""))
        if not isinstance(invocation_id, str) or not invocation_id or actual is None:
            raise ValueError("invocation requires identity and an existing document")
        if not compatible_invocation_summary(self._known.get(invocation_id), (invocation, nested)):
            raise ValueError("invocation identity has conflicting summaries")
        step_ids = invocation.get("step_ids")
        if (
            not isinstance(step_ids, list)
            or any(type(step_id) is not int for step_id in step_ids)
            or len(set(step_ids)) != len(step_ids)
            or not set(step_ids) <= actual
        ):
            raise ValueError("invocation step membership references absent or duplicate steps")
        if not nested or invocation_id not in self._known:
            self._known[invocation_id] = (invocation, nested)

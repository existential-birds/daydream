"""Read a run's evidence documents from their documented format, without importing Daydream.

A run directory holds the root document ``evidence.jsonl`` and one ``forks/*.jsonl`` document per fork;
a ``daydream.run.v6`` run record embeds the same documents. Each document is a journal of
``daydream.evidence.v1`` records, reduced here to one :class:`DocumentView`. The format is
specified in Daydream's docs/observability.md (Local evidence) and versioned by docs/headless.md
(Versioning): readers ignore fields they do not know, and an unsealed document reads as partial.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Annotated, Literal

from pydantic import BaseModel, ConfigDict, Field, JsonValue, TypeAdapter, ValidationError

if TYPE_CHECKING:
    from pathlib import Path

type JsonObject = dict[str, JsonValue]

ROOT_DOCUMENT = "evidence.jsonl"
FORKS_DIRECTORY = "forks"
RUN_RECORD_SCHEMA = "daydream.run.v6"
#: Backend labels that a document's ``model`` record replaces on its agent steps.
GENERIC_MODEL_LABELS = frozenset({"antigravity", "claude", "codex", "osprey", "pi-native", "unknown", ""})
_FRAMING = frozenset({"kind", "seq", "time_unix_nano", "trace_id", "span_id"})
_REDACTION_FLAGS = ("redacted", "redaction_failed")
_SURFACE_ORDER = {"system_prompt": 0, "tools": 1}


class EvidenceError(ValueError):
    """The input is not readable Daydream evidence."""


class _Record(BaseModel):
    model_config = ConfigDict(extra="ignore", frozen=True)

    seq: int


class _Open(_Record):
    kind: Literal["open"]
    schema_version: Literal["daydream.evidence.v1"] = "daydream.evidence.v1"
    session_id: str
    trajectory_id: str
    parent_trajectory_id: str | None = None
    run_flow: str
    agent_version: str
    agent_model_name: str
    extra: JsonObject = {}


class _Step(_Record):
    kind: Literal["step"]
    step: JsonObject


class _Model(_Record):
    kind: Literal["model"]
    model_name: str


class _Phase(_Record):
    model_config = ConfigDict(extra="allow", frozen=True)

    kind: Literal["phase_event"]

    def view(self) -> JsonObject:
        return {key: value for key, value in self.model_dump(mode="json", exclude_none=True).items()
                if key not in _FRAMING}


class _Summary(_Record):
    kind: Literal["subtrajectory"]
    summary: JsonObject


class _RequestContext(_Record):
    kind: Literal["request_context"]
    context_sha256: str
    system_prompt_sha256: str | None = None
    tools_sha256: str | None = None
    system_prompt: str | None = None
    tools: list[JsonValue] | None = None
    extra: JsonObject | None = None


class _Profile(_Record):
    kind: Literal["profile"]
    profile_schema_version: int
    profile_name: str
    profile_source_kind: str
    profile_digest: str


class _Snapshot(_Record):
    kind: Literal["snapshot"]
    snapshot_at: str
    active_invocations: list[JsonObject] = []
    active_dispatches: list[JsonObject] = []
    active_forks: list[JsonObject] = []
    final_metrics: JsonObject


class _Seal(_Record):
    kind: Literal["seal"]
    run_ended_at: str
    aborted: bool = False
    capture_complete: bool = True
    final_metrics: JsonObject
    record_count: int
    sha256: str


type _AnyRecord = Annotated[
    _Open | _Step | _Model | _Phase | _Summary | _RequestContext | _Profile | _Snapshot | _Seal,
    Field(discriminator="kind"),
]
_RECORD: TypeAdapter[_AnyRecord] = TypeAdapter(_AnyRecord)


@dataclass(frozen=True)
class DocumentView:
    """One document reduced to what an ATIF trajectory carries."""

    session_id: str
    trajectory_id: str
    parent_trajectory_id: str | None
    run_flow: str
    agent: JsonObject
    steps: list[JsonObject]
    final_metrics: JsonObject
    extra: JsonObject


def _journal(raw: bytes) -> tuple[list[_AnyRecord], _Seal | None]:
    """The records before the first problem, and the seal only when the document ends with it intact."""
    records: list[_AnyRecord] = []
    digest = hashlib.sha256()
    for line in raw.splitlines(keepends=True):
        try:
            record = _RECORD.validate_json(line)
        except ValidationError:
            return records, None
        if not line.endswith(b"\n") or not _follows(record, records, digest.hexdigest()):
            return records, None
        records.append(record)
        digest.update(line)
    return records, records[-1] if records and isinstance(records[-1], _Seal) else None


def _follows(record: _AnyRecord, records: list[_AnyRecord], digest: str) -> bool:
    """Whether *record* continues the journal: the next sequence number, nothing after a seal, and a seal
    whose record count and SHA-256 match the bytes before it."""
    if record.seq != len(records) or (records and isinstance(records[-1], _Seal)):
        return False
    return not isinstance(record, _Seal) or (record.record_count == record.seq and record.sha256 == digest)


def _step_id(step: JsonObject) -> int:
    value = step.get("step_id")
    if not isinstance(value, int):
        raise EvidenceError("evidence step has no integer step_id")
    return value


def _merge_flags(existing: JsonObject, incoming: JsonObject) -> JsonObject:
    """Redaction provenance of a content-addressed request context: any failure or redacted surface sticks."""
    merged: JsonObject = {**existing, **{key: value for key, value in incoming.items()
                                         if key not in (*_REDACTION_FLAGS, "redacted_surfaces")}}
    merged.update({flag: True for flag in _REDACTION_FLAGS if True in (existing.get(flag), incoming.get(flag))})
    if "redacted_surfaces" in existing or "redacted_surfaces" in incoming:
        surfaces = [item for source in (existing.get("redacted_surfaces"), incoming.get("redacted_surfaces"))
                    if isinstance(source, list) for item in source if isinstance(item, str)]
        ordered: list[JsonValue] = [*sorted(dict.fromkeys(surfaces), key=lambda item: _SURFACE_ORDER.get(item, 2))]
        merged["redacted_surfaces"] = ordered
    return merged


@dataclass
class _Reduction:
    model_name: str
    steps: dict[int, JsonObject] = field(default_factory=dict)
    phase_events: list[JsonValue] = field(default_factory=list)
    summaries: list[JsonValue] = field(default_factory=list)
    contexts: JsonObject = field(default_factory=dict)
    profile: JsonObject = field(default_factory=dict)
    snapshot: _Snapshot | None = None
    finished_after_snapshot: set[str] = field(default_factory=set)

    def reduce(self, record: _AnyRecord) -> None:
        match record:
            case _Step(step=step):
                self.steps[_step_id(step)] = step
            case _Model(model_name=name):
                self.model_name = name
                self.steps = {key: {**step, "model_name": name} if step.get("source") == "agent"
                              and str(step.get("model_name") or "") in GENERIC_MODEL_LABELS else step
                              for key, step in self.steps.items()}
            case _Phase():
                self.phase_events.append(record.view())
            case _Summary(summary=summary):
                self.summaries.append(summary)
                if self.snapshot is not None and isinstance(invocation := summary.get("invocation_id"), str):
                    self.finished_after_snapshot.add(invocation)
            case _:
                self._reduce_state(record)

    def _reduce_state(self, record: _AnyRecord) -> None:
        match record:
            case _RequestContext():
                context = record.model_dump(include={"context_sha256", "system_prompt_sha256", "tools_sha256",
                                                     "system_prompt", "tools"}, exclude_none=True)
                existing = self.contexts.setdefault(record.context_sha256, context)
                if record.extra and isinstance(existing, dict):
                    prior = existing.get("extra")
                    existing["extra"] = _merge_flags(prior if isinstance(prior, dict) else {}, record.extra)
            case _Profile():
                self.profile = record.model_dump(exclude={"kind", "seq"})
            case _Snapshot():
                self.snapshot, self.finished_after_snapshot = record, set()
            case _Open():
                raise EvidenceError("evidence document opens twice")
            case _:
                pass

    def _resume(self, snapshot: _Snapshot) -> None:
        """Fold in-flight invocations that never finished after the snapshot, then its live forks."""
        for invocation in snapshot.active_invocations:
            summary, steps = invocation.get("summary"), invocation.get("steps")
            if not isinstance(summary, dict) or summary.get("invocation_id") in self.finished_after_snapshot:
                continue
            for step in steps if isinstance(steps, list) else []:
                if isinstance(step, dict):
                    self.steps.setdefault(_step_id(step), step)
            self.summaries.append(summary)
        self.summaries.extend(snapshot.active_forks)

    def end(self, seal: _Seal | None, extra: JsonObject) -> JsonObject:
        """Sealed totals, a snapshot's in-flight work, or neither; never an invented end time or total."""
        if seal is not None:
            extra["run_ended_at"] = seal.run_ended_at
            if not seal.capture_complete:
                extra["snapshot_at"] = seal.run_ended_at
            return dict(seal.final_metrics)
        if (snapshot := self.snapshot) is None:
            return {"total_steps": len(self.steps)}
        extra["snapshot_at"] = snapshot.snapshot_at
        self._resume(snapshot)
        if snapshot.active_dispatches:
            extra["active_dispatches"] = list(snapshot.active_dispatches)
        return {**snapshot.final_metrics, "total_steps": len(self.steps)}


def read_document(raw: bytes) -> DocumentView:
    """Verify and reduce one evidence document; an unsealed, aborted or incompletely captured one reads as partial."""
    records, seal = _journal(raw)
    if not records or not isinstance(opened := records[0], _Open):
        raise EvidenceError("evidence document has no open record")
    reduction = _Reduction(opened.agent_model_name)
    for record in records[1:]:
        reduction.reduce(record)
    extra = dict(opened.extra)
    final_metrics = reduction.end(seal, extra)
    extra.update(reduction.profile)
    extra.update({key: value for key, value in (("phase_events", reduction.phase_events),
                  ("subtrajectories", reduction.summaries), ("request_contexts", reduction.contexts)) if value})
    if seal is None or seal.aborted or not seal.capture_complete:
        extra["partial"] = True
    return DocumentView(opened.session_id, opened.trajectory_id, opened.parent_trajectory_id, opened.run_flow,
                        {"name": "daydream", "version": opened.agent_version, "model_name": reduction.model_name},
                        [reduction.steps[key] for key in sorted(reduction.steps)], final_metrics, extra)


def run_directory_documents(run_dir: Path) -> list[bytes]:
    """The root document of a run directory, then its fork documents in name order."""
    root = run_dir / ROOT_DOCUMENT
    if not root.is_file():
        raise EvidenceError(f"run directory has no {ROOT_DOCUMENT}: {run_dir}")
    forks = run_dir / FORKS_DIRECTORY
    paths = sorted(forks.glob("*.jsonl")) if forks.is_dir() else []
    return [path.read_bytes() for path in (root, *paths)]


def _documents(raw: bytes) -> list[JsonValue]:
    """A run record's documents: embedded, or one per line after a streamed envelope."""
    first, _, rest = raw.partition(b"\n")
    try:
        envelope = json.loads(first)
    except ValueError:
        envelope, rest = json.loads(raw), b""
    if not isinstance(envelope, dict) or envelope.get("schema_version") != RUN_RECORD_SCHEMA:
        raise EvidenceError(f"not a {RUN_RECORD_SCHEMA} run record")
    section = envelope.get("trajectories")
    value = section.get("value") if isinstance(section, dict) else None
    if not isinstance(section, dict) or section.get("status") != "available" or not isinstance(value, dict):
        raise EvidenceError("run record has no trajectory documents")
    embedded = value.get("documents")
    if isinstance(embedded, list):
        if rest.strip():
            raise EvidenceError("run record continues after its embedded documents")
        return embedded
    return [json.loads(line) for line in rest.splitlines() if line.strip()]


def run_record_views(raw: bytes) -> list[DocumentView]:
    """Each embedded document, checked against the digest and identity the record carries, then reduced."""
    try:
        documents = _documents(raw)
    except ValueError as exc:
        raise EvidenceError(f"cannot read run record: {exc}") from exc
    if not documents:
        raise EvidenceError("run record has no trajectory documents")
    return [_embedded_view(document) for document in documents]


def _embedded_view(document: JsonValue) -> DocumentView:
    if not isinstance(document, dict) or not isinstance(text := document.get("evidence_jsonl"), str) \
            or not text.isascii():
        raise EvidenceError("run record document has no ASCII evidence_jsonl")
    data = text.encode("ascii")
    if hashlib.sha256(data).hexdigest() != document.get("sha256"):
        raise EvidenceError("run record document differs from its digest")
    view = read_document(data)
    if (view.trajectory_id, view.session_id) != (document.get("trajectory_id"), document.get("session_id")):
        raise EvidenceError("run record document identity differs from its records")
    return view

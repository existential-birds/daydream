"""Durable local evidence: append-only canonical typed JSONL journals, their verification and views.

Each line is one :data:`~daydream.evidence.models.EvidenceRecord` as compact ASCII JSON, accepted once
written whole to the private (0600, no-follow) file. Only a verified :class:`SealRecord` naming the
preceding count and digest makes a document complete; anything else reads back as truthful partial evidence.
"""

from __future__ import annotations

import copy
import hashlib
import json
import os
import re
import stat
import threading
import time
from contextlib import suppress
from dataclasses import dataclass
from pathlib import Path  # noqa: TC003 - runtime dataclass field
from typing import Literal, TypedDict

from opentelemetry import trace
from pydantic import JsonValue, ValidationError

from daydream import ui
from daydream.evidence.models import (
    DOCUMENT_SUFFIX,
    GENERIC_MODEL_LABELS,
    RECORD,
    EvidenceRecord,
    JournalRecord,
    JsonObject,
    LegacyPhaseEvent,
    ModelRecord,
    OpenRecord,
    PhaseRecordBase,
    ProfileRecord,
    RequestContextRecord,
    SealRecord,
    SnapshotRecord,
    StepRecord,
    SummaryRecord,
    run_document_path,
    siblings_directory,
    step_id,
)

_console = ui.create_console()
_SNAPSHOT_STATUSES: frozenset[str] = frozenset({"complete", "partial"})


class EvidenceEncodingError(ValueError):
    """A record has no canonical JSON representation."""


def encode(record: EvidenceRecord) -> bytes:
    """One canonical line: ``kind`` first, absent trace ids omitted, ASCII and finite.

    Dumping in Python mode keeps a non-finite or non-JSON value an encoding failure, never a silent null."""
    if isinstance(record, PhaseRecordBase) and not record.timestamp:
        raise EvidenceEncodingError("phase_event requires a non-empty timestamp")
    body = record.model_dump()
    try:
        line = json.dumps({"kind": body.pop("kind"), **{key: value for key, value in body.items()
                                                         if value is not None or key not in ("trace_id", "span_id")}},
                          ensure_ascii=True, separators=(",", ":"), allow_nan=False)
    except Exception as exc:  # an unencodable value is an encoding failure
        raise EvidenceEncodingError(type(exc).__name__) from exc
    return line.encode("ascii") + b"\n"


class JournalWriter:
    """Append-only writer for one document, replacing an earlier file; the first failure stops it and no
    seal follows. Without an active span, each record carries the caller-supplied ``external_trace_id``."""

    def __init__(self, path: Path, *, external_trace_id: str | None = None) -> None:
        self.path = path
        self._external = {} if external_trace_id is None else {"trace_id": external_trace_id}
        self.failure: str | None = None
        self.sealed = False
        self.records = self._size = 0
        self._hash = hashlib.sha256()
        self._lock = threading.Lock()
        self._fd: int | None = None
        try:
            path.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
            path.unlink(missing_ok=True)
            self._fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_APPEND | os.O_NOFOLLOW, 0o600)
        except OSError as exc:
            self._fail(exc)

    def reference(self) -> tuple[int, str]:
        """Size and SHA-256 of every byte accepted so far, without I/O."""
        with self._lock:
            return self._size, self._hash.hexdigest()

    def append(self, record: EvidenceRecord, *, blocking: bool = True) -> bool:
        """Accept one record, or return ``False``; ``blocking=False`` never interleaves a signal-time write."""
        if not self._lock.acquire(blocking=blocking):
            return False
        try:
            return self._append_locked(record)
        finally:
            self._lock.release()

    def _append_locked(self, record: EvidenceRecord) -> bool:
        if self._fd is None or self.sealed:
            return False
        context = trace.get_current_span().get_span_context()
        ids = {"trace_id": format(context.trace_id, "032x"),
               "span_id": format(context.span_id, "016x")} if context.is_valid else self._external
        try:
            line = encode(record.model_copy(update={"seq": self.records, "time_unix_nano": time.time_ns(), **ids}))
            view = memoryview(line)
            while view:
                view = view[os.write(self._fd, view):]
        except (OSError, EvidenceEncodingError) as exc:
            self._fail(exc)
            return False
        self._hash.update(line)
        self._size += len(line)
        self.records += 1
        return True

    def sync(self) -> None:
        """Flush accepted records to stable storage; a failure marks the document incomplete."""
        with self._lock:
            try:
                if self._fd is not None:
                    os.fsync(self._fd)
            except OSError as exc:
                self._fail(exc)

    def seal(self, seal: SealRecord) -> bool:
        """Append the seal naming the preceding count and digest, fsync and close."""
        with self._lock:
            if self.sealed:
                return True
            unsealed = self.records, self._size, self._hash.copy()
            if not self._append_locked(seal.model_copy(update={"record_count": self.records,
                                                               "sha256": self._hash.hexdigest()})):
                return False
            assert self._fd is not None
            try:
                os.fsync(self._fd)
            except OSError as exc:
                # A seal that may not be durable never counts: drop it so readers see the referenced prefix.
                self.records, self._size, self._hash = unsealed
                with suppress(OSError):
                    os.ftruncate(self._fd, self._size)
                self._fail(exc)
                return False
            self.sealed = True
            self.close()
            return True

    def close(self) -> None:
        fd, self._fd = self._fd, None
        if fd is not None:
            with suppress(OSError):
                os.close(fd)

    def _fail(self, exc: BaseException) -> None:
        if self.failure is None:
            self.failure = type(exc).__name__
            ui.print_warning(_console, f"Evidence write failed ({self.failure}); the review continues "
                                       f"and {self.path.name} is recorded as incomplete")
        self.close()


@dataclass(frozen=True)
class JournalContents:
    """The decoded records of one document; ``problem`` is ``None`` only for a verified seal."""

    records: tuple[JournalRecord, ...]
    problem: str | None = None

    @property
    def complete(self) -> bool:
        return self.problem is None

    @property
    def seal(self) -> SealRecord | None:
        last = self.records[-1] if self.records and self.problem is None else None
        return last if isinstance(last, SealRecord) else None


def _require_phase_timestamp(payload: object) -> None:
    if isinstance(payload, dict) and payload.get("kind") == "phase_event":
        ts = payload.get("timestamp")
        if not isinstance(ts, str) or not ts:
            raise ValueError("malformed record")


def _decode(line: bytes, records: list[JournalRecord], digest: str) -> JournalRecord:
    if not line.endswith(b"\n"):
        raise ValueError("journal ends with a truncated record")
    payload: object = json.loads(line)
    _require_phase_timestamp(payload)
    try:
        record: JournalRecord = RECORD.validate_python(payload)
    except ValidationError:
        if not isinstance(payload, dict) or payload.get("kind") != "phase_event":
            raise
        record = LegacyPhaseEvent.model_validate(payload)
    if record.seq != len(records):
        raise ValueError("journal record sequence is broken")
    if records and isinstance(records[-1], SealRecord):
        raise ValueError("journal continues after its seal")
    if isinstance(record, SealRecord) and (record.record_count != record.seq or record.sha256 != digest):
        records.append(record)
        raise ValueError("journal seal does not match its records")
    return record


def read_journal(raw: bytes) -> JournalContents:
    """Decode and verify one document, keeping records before the first problem.

    A seal verifies only as the last record whose count and digest match the bytes before it;
    a mismatched seal is kept as the last record of unsealed contents."""
    records: list[JournalRecord] = []
    digest = hashlib.sha256()
    for line in raw.splitlines(keepends=True):
        try:
            records.append(_decode(line, records, digest.hexdigest()))
        except ValidationError:
            return JournalContents(tuple(records), "malformed record")
        except ValueError as exc:
            return JournalContents(tuple(records), str(exc))
        digest.update(line)
    sealed = bool(records) and isinstance(records[-1], SealRecord)
    return JournalContents(tuple(records), None if sealed else "journal is not sealed")


def _merge_context_flags(existing: JsonValue, incoming: JsonObject) -> JsonObject:
    """Merge redaction provenance onto a content-addressed request context; any failure or surface sticks."""
    merged = copy.deepcopy(existing) if isinstance(existing, dict) else {}
    flags = {flag: True for flag in ("redacted", "redaction_failed")
             if merged.get(flag) is True or incoming.get(flag) is True}
    merged.update({key: copy.deepcopy(value) for key, value in incoming.items()
                   if key not in ("redacted", "redacted_surfaces", "redaction_failed")}, **flags)
    if "redacted_surfaces" in merged or "redacted_surfaces" in incoming:
        sources = (merged.get("redacted_surfaces"), incoming.get("redacted_surfaces"))
        seen = list(dict.fromkeys(item for source in sources if isinstance(source, list)
                                  for item in source if isinstance(item, str)))
        surfaces = sorted(seen, key=lambda item: {"system_prompt": 0, "tools": 1}.get(item, 2))
        merged["redacted_surfaces"] = [*surfaces]
    return merged


class _View:
    """One pass over a document's records; each record kind has one reducer."""

    def __init__(self, opened: OpenRecord) -> None:
        self.model_name = opened.agent_model_name
        self.steps: dict[int, JsonObject] = {}
        self.phase_events: list[JsonValue] = []
        self.summaries: list[JsonValue] = []
        self.contexts: JsonObject = {}
        self.profile: JsonObject = {}
        self.snapshot: SnapshotRecord | None = None
        self.finished_after_snapshot: set[str] = set()

    def reduce(self, record: JournalRecord) -> None:
        match record:
            case StepRecord(step=step):
                self.steps[step_id(step)] = step
            case ModelRecord(model_name=name):
                self.model_name = name
                self.steps = {key: {**step, "model_name": name} if step.get("source") == "agent"
                              and (step.get("model_name") or "") in GENERIC_MODEL_LABELS else step
                              for key, step in self.steps.items()}
            case PhaseRecordBase():
                self.phase_events.append(record.view())
            case SummaryRecord(summary=summary):
                self.summaries.append(summary)
                if self.snapshot is not None and isinstance(invocation := summary.get("invocation_id"), str):
                    self.finished_after_snapshot.add(invocation)
            case _:
                self._reduce_state(record)

    def _reduce_state(self, record: JournalRecord) -> None:
        match record:
            case RequestContextRecord():
                context = record.model_dump(include={"context_sha256", "system_prompt_sha256", "tools_sha256",
                                                     "system_prompt", "tools"})
                existing = self.contexts.setdefault(record.context_sha256, context)
                if record.extra and isinstance(existing, dict):
                    existing["extra"] = _merge_context_flags(existing.get("extra"), record.extra)
            case ProfileRecord():
                self.profile = record.model_dump(include={"profile_schema_version", "profile_name",
                                                          "profile_source_kind", "profile_digest"})
            case SnapshotRecord():
                self.snapshot, self.finished_after_snapshot = record, set()
            case OpenRecord():
                raise ValueError("evidence document opens twice")
            case _:
                pass

    def _resume(self, snapshot: SnapshotRecord) -> None:
        """Fold in-flight invocations that never finished after the snapshot, then its live forks."""
        for invocation in snapshot.active_invocations:
            summary, steps = invocation.get("summary"), invocation.get("steps")
            if not isinstance(summary, dict) or summary.get("invocation_id") in self.finished_after_snapshot:
                continue
            for step in steps if isinstance(steps, list) else []:
                if isinstance(step, dict):
                    self.steps.setdefault(step_id(step), step)
            self.summaries.append(summary)
        self.summaries.extend(snapshot.active_forks)

    def end(self, seal: SealRecord | None, extra: JsonObject) -> JsonObject:
        """Final metrics and end-state evidence: sealed totals, a snapshot's in-flight work, or neither."""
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


def read_document_view(raw: bytes) -> JsonObject:
    """Decode, verify and reduce one document to the view consumers share::

        {"session_id", "trajectory_id", "parent_trajectory_id", "run_flow",
         "agent": {"name", "version", "model_name"}, "steps", "final_metrics", "extra"}

    ``extra`` carries run identity and lifecycle evidence. An unsealed or incompletely captured
    document reads as ``extra.partial``; the view never invents an end time or totals."""
    contents = read_journal(raw)
    if not contents.records or not isinstance(opened := contents.records[0], OpenRecord):
        raise ValueError("evidence document has no open record")
    view = _View(opened)
    for record in contents.records[1:]:
        view.reduce(record)
    seal, extra = contents.seal, dict(opened.extra)
    final_metrics = view.end(seal, extra)
    extra.update(view.profile)
    extra.update({key: value for key, value in (("phase_events", view.phase_events),
                  ("subtrajectories", view.summaries), ("request_contexts", view.contexts)) if value})
    if seal is None or seal.aborted or not seal.capture_complete:
        extra["partial"] = True
    steps: list[JsonValue] = [view.steps[key] for key in sorted(view.steps)]
    return {"session_id": opened.session_id, "trajectory_id": opened.trajectory_id,
            "parent_trajectory_id": opened.parent_trajectory_id, "run_flow": opened.run_flow,
            "agent": {"name": "daydream", "version": opened.agent_version, "model_name": view.model_name},
            "steps": steps, "final_metrics": final_metrics, "extra": extra}


class TrajectoryDocumentIntegrityError(ValueError):
    """A referenced evidence file is missing or no longer starts with its written bytes."""


@dataclass(frozen=True)
class TrajectoryDocumentReference:
    """The first ``size`` bytes of an append-only evidence file, named by SHA-256.

    ``path`` is the logical document path (it names bundle entries); ``private_path`` is the file
    written. A reference taken while a document grows stays valid; a changed prefix is an integrity error."""

    trajectory_id: str
    path: Path
    private_path: Path
    size: int
    sha256: str

    def read_bytes(self) -> bytes:
        """Re-read the referenced prefix of the regular file and verify its SHA-256."""
        try:
            fd = os.open(self.private_path, os.O_RDONLY | os.O_NONBLOCK | os.O_NOFOLLOW)
            with os.fdopen(fd, "rb") as stream:
                metadata = os.fstat(stream.fileno())
                raw = stream.read(self.size) if stat.S_ISREG(metadata.st_mode) else b""
        except OSError as exc:
            raise TrajectoryDocumentIntegrityError("referenced document is unavailable") from exc
        if len(raw) != self.size or hashlib.sha256(raw).hexdigest() != self.sha256:
            raise TrajectoryDocumentIntegrityError("referenced document changed")
        return raw

    def validated(self, session_id: str) -> tuple[bytes, JsonObject]:
        """Return the exact evidence bytes and their reduced, identity-checked document view."""
        raw = self.read_bytes()
        try:
            payload = read_document_view(raw)
        except (KeyError, TypeError) as exc:
            raise ValueError("evidence is malformed") from exc
        if payload["trajectory_id"] != self.trajectory_id or payload["session_id"] != session_id:
            raise ValueError("identity is malformed")
        return raw, payload


@dataclass(frozen=True)
class RunWriteSnapshot:
    """Immutable run-wide write cutoff handed to the write callback."""

    status: Literal["complete", "partial"]
    cutoff_at: str
    root_trajectory_id: str
    documents: tuple[TrajectoryDocumentReference, ...]

    def validate(self, session_id: str) -> None:
        """Check snapshot metadata and each reference without filesystem I/O."""
        identities = [document.trajectory_id for document in self.documents]
        if self.root_trajectory_id != session_id:
            raise ValueError("root identity does not match the run")
        if self.status not in _SNAPSHOT_STATUSES or not self.cutoff_at:
            raise ValueError("metadata is malformed")
        if not all(document.trajectory_id and document.size >= 0 and re.fullmatch(r"[0-9a-f]{64}", document.sha256)
                   for document in self.documents):
            raise ValueError("document reference is malformed")
        if len(set(identities)) != len(identities):
            raise ValueError("contains duplicate document identity")
        if session_id not in identities:
            raise ValueError("is missing its root document")


class DocumentCheck(TypedDict):
    """One evidence file's verification: identity, record count, size, digest and completeness."""

    file: str
    trajectory_id: str | None
    records: int
    size: int
    sha256: str
    complete: bool
    problem: str | None


class RunCheck(TypedDict):
    """A run directory's verification report."""

    complete: bool
    capture_complete: bool | None
    documents: list[DocumentCheck]


def verify_run_evidence(run_dir: Path) -> RunCheck:
    """Verify the root document and its siblings without trusting any reference or index.

    The run is complete only when every document's seal verifies and the root reports complete capture."""
    siblings = siblings_directory(run_dir)
    documents: list[DocumentCheck] = []
    capture_complete: bool | None = None
    for path in [run_document_path(run_dir), *(sorted(siblings.glob(f"*{DOCUMENT_SUFFIX}"))
                                               if siblings.is_dir() else [])]:
        try:
            raw = path.read_bytes()
        except OSError as exc:
            documents.append({"file": path.name, "trajectory_id": None, "records": 0, "size": 0, "sha256": "",
                              "complete": False, "problem": f"unreadable ({type(exc).__name__})"})
            continue
        contents = read_journal(raw)
        opened = contents.records[0] if contents.records else None
        documents.append({
            "file": path.name, "trajectory_id": opened.trajectory_id if isinstance(opened, OpenRecord) else None,
            "records": len(contents.records), "size": len(raw), "sha256": hashlib.sha256(raw).hexdigest(),
            "complete": contents.problem is None, "problem": contents.problem})
        if len(documents) == 1 and contents.seal is not None:
            capture_complete = contents.seal.capture_complete
    complete = capture_complete is True and all(entry["complete"] for entry in documents)
    return {"complete": complete, "capture_complete": capture_complete, "documents": documents}

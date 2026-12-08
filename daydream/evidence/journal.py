"""Durable local evidence: one append-only canonical typed JSONL journal per document.

Each line is one :data:`~daydream.evidence.models.EvidenceRecord` as compact ASCII JSON.
A record is accepted once its whole line is written to the private (0600, no-follow) file by
one ``os.write`` loop; there is no queue to overflow. The writer keeps a running SHA-256
and size, so a reference to the bytes written so far needs no re-read. Closing appends a
:class:`SealRecord` naming the preceding count and digest, then fsyncs. Only a verified seal
makes a document complete; a failed write, truncated line or missing seal reads back as
truthful incomplete evidence. This module also owns the document view consumers share.
"""

from __future__ import annotations

import copy
import hashlib
import json
import os
import threading
import time
from contextlib import suppress
from dataclasses import dataclass
from pathlib import Path  # noqa: TC003 - runtime parameter

from opentelemetry import trace
from pydantic import JsonValue, ValidationError

from daydream import ui
from daydream.evidence.models import (
    GENERIC_MODEL_LABELS,
    RECORD,
    EvidenceRecord,
    JsonObject,
    ModelRecord,
    OpenRecord,
    PhaseRecord,
    ProfileRecord,
    RequestContextRecord,
    SealRecord,
    SnapshotRecord,
    StepRecord,
    SummaryRecord,
)


class EvidenceEncodingError(ValueError):
    """A record has no canonical JSON representation."""


def _current_trace_ids() -> dict[str, str]:
    """Correlate a record with the active span when one is recording; tracing stays optional."""
    context = trace.get_current_span().get_span_context()
    if not context.is_valid:
        return {}
    return {"trace_id": format(context.trace_id, "032x"), "span_id": format(context.span_id, "016x")}


def encode(record: EvidenceRecord) -> bytes:
    """One canonical line: ``kind`` first, absent trace ids omitted, ASCII and finite.

    Dumping in Python mode keeps a non-finite or non-JSON value an encoding failure, never a silent null."""
    try:
        body = record.model_dump()
        line = json.dumps({"kind": body.pop("kind"), **{key: value for key, value in body.items()
                                                         if value is not None or key not in ("trace_id", "span_id")}},
                          ensure_ascii=True, separators=(",", ":"), allow_nan=False)
    except Exception as exc:  # an unencodable value is an encoding failure
        raise EvidenceEncodingError(type(exc).__name__) from exc
    return line.encode("ascii") + b"\n"


class JournalWriter:
    """Append-only writer for one document; the first failure stops it and no seal follows.

    The file is created privately when the writer opens, replacing an earlier file at the path.
    Without an active span, each record carries the caller-supplied ``external_trace_id``."""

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
        if self._fd is None or self.failure is not None or self.sealed:
            return False
        try:
            line = encode(record.model_copy(update={"seq": self.records, "time_unix_nano": time.time_ns(),
                                                    **(_current_trace_ids() or self._external)}))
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
            if self._fd is not None and self.failure is None:
                try:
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
            self._close()
            return True

    def close(self) -> None:
        with self._lock:
            self._close()

    def _close(self) -> None:
        fd, self._fd = self._fd, None
        if fd is not None:
            with suppress(OSError):
                os.close(fd)

    def _fail(self, exc: BaseException) -> None:
        if self.failure is None:
            self.failure = type(exc).__name__
            ui.print_warning(ui.create_console(), f"Evidence write failed ({self.failure}); the review continues "
                                                  f"and {self.path.name} is recorded as incomplete")
        self._close()


@dataclass(frozen=True)
class JournalContents:
    """The decoded records of one document and whether its seal verified."""

    records: tuple[EvidenceRecord, ...]
    sealed: bool
    problem: str | None = None

    @property
    def complete(self) -> bool:
        return self.sealed and self.problem is None

    @property
    def seal(self) -> SealRecord | None:
        last = self.records[-1] if self.sealed else None
        return last if isinstance(last, SealRecord) else None


def _decode(line: bytes, records: list[EvidenceRecord], digest: str) -> EvidenceRecord:
    if not line.endswith(b"\n"):
        raise ValueError("journal ends with a truncated record")
    record = RECORD.validate_python(json.loads(line))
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
    records: list[EvidenceRecord] = []
    digest = hashlib.sha256()
    for line in raw.splitlines(keepends=True):
        try:
            records.append(_decode(line, records, digest.hexdigest()))
        except ValidationError:
            return JournalContents(tuple(records), sealed=False, problem="malformed record")
        except ValueError as exc:
            return JournalContents(tuple(records), sealed=False, problem=str(exc))
        digest.update(line)
    sealed = bool(records) and isinstance(records[-1], SealRecord)
    return JournalContents(tuple(records), sealed=sealed, problem=None if sealed else "journal is not sealed")


def _merge_context_flags(existing: JsonValue, incoming: JsonObject) -> JsonObject:
    """Merge redaction provenance onto a content-addressed request context; any failure or surface sticks."""
    merged = copy.deepcopy(existing) if isinstance(existing, dict) else {}
    merged.update({key: copy.deepcopy(value) for key, value in incoming.items()
                   if key not in ("redacted", "redacted_surfaces", "redaction_failed")})
    for flag in ("redacted", "redaction_failed"):
        if merged.get(flag) is True or incoming.get(flag) is True:
            merged[flag] = True
    if "redacted_surfaces" in merged or "redacted_surfaces" in incoming:
        sources = (merged.get("redacted_surfaces"), incoming.get("redacted_surfaces"))
        seen = list(dict.fromkeys(item for source in sources if isinstance(source, list)
                                  for item in source if isinstance(item, str)))
        order = ["system_prompt", "tools"]
        merged["redacted_surfaces"] = [*(item for item in order if item in seen),
                                       *(item for item in seen if item not in order)]
    return merged


def step_id(step: JsonObject) -> int:
    """A transcript step's integer identity."""
    value = step.get("step_id")
    if not isinstance(value, int):
        raise TypeError("evidence step has no integer identity")
    return value


class _View:
    """One pass over a document's records; each record kind has one reducer."""

    def __init__(self, opened: OpenRecord) -> None:
        self.opened, self.model_name = opened, opened.agent_model_name
        self.steps: dict[int, JsonObject] = {}
        self.phase_events: list[JsonValue] = []
        self.summaries: list[JsonValue] = []
        self.contexts: JsonObject = {}
        self.profile: JsonObject = {}
        self.snapshot: SnapshotRecord | None = None
        self.finished_after_snapshot: set[str] = set()

    def _step(self, record: StepRecord) -> None:
        self.steps[step_id(record.step)] = record.step

    def _model(self, record: ModelRecord) -> None:
        self.model_name = record.model_name
        self.steps = {key: {**step, "model_name": record.model_name} if step.get("source") == "agent"
                      and (step.get("model_name") or "") in GENERIC_MODEL_LABELS else step
                      for key, step in self.steps.items()}

    def _phase_event(self, record: PhaseRecord) -> None:
        self.phase_events.append(record.view())

    def _subtrajectory(self, record: SummaryRecord) -> None:
        self.summaries.append(record.summary)
        if self.snapshot is not None and isinstance(invocation := record.summary.get("invocation_id"), str):
            self.finished_after_snapshot.add(invocation)

    def _request_context(self, record: RequestContextRecord) -> None:
        context = record.model_dump(include={"context_sha256", "system_prompt_sha256", "tools_sha256",
                                             "system_prompt", "tools"})
        existing = self.contexts.setdefault(record.context_sha256, context)
        if record.extra and isinstance(existing, dict):
            existing["extra"] = _merge_context_flags(existing.get("extra"), record.extra)

    def _profile(self, record: ProfileRecord) -> None:
        self.profile = record.model_dump(include={"profile_schema_version", "profile_name", "profile_source_kind",
                                                  "profile_digest"})

    def _snapshot(self, record: SnapshotRecord) -> None:
        self.snapshot, self.finished_after_snapshot = record, set()

    def reduce(self, record: EvidenceRecord) -> None:
        match record:
            case StepRecord():
                self._step(record)
            case ModelRecord():
                self._model(record)
            case PhaseRecord():
                self._phase_event(record)
            case SummaryRecord():
                self._subtrajectory(record)
            case _:
                self._reduce_state(record)

    def _reduce_state(self, record: EvidenceRecord) -> None:
        match record:
            case RequestContextRecord():
                self._request_context(record)
            case ProfileRecord():
                self._profile(record)
            case SnapshotRecord():
                self._snapshot(record)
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


def reduce_journal(contents: JournalContents) -> JsonObject:
    """Reduce decoded, verified records to the document view consumers share::

        {"session_id", "trajectory_id", "parent_trajectory_id", "run_flow",
         "agent": {"name", "version", "model_name"}, "steps", "final_metrics", "extra"}

    ``extra`` carries run identity and lifecycle evidence. An unsealed or incompletely captured
    document reads as ``extra.partial``; the view never invents an end time or totals. The seal
    is read from the verified contents, never from an unverified record."""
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
    if seal is None or not contents.complete or seal.aborted or not seal.capture_complete:
        extra["partial"] = True
    steps: list[JsonValue] = [view.steps[key] for key in sorted(view.steps)]
    return {
        "session_id": opened.session_id, "trajectory_id": opened.trajectory_id,
        "parent_trajectory_id": opened.parent_trajectory_id, "run_flow": opened.run_flow,
        "agent": {"name": "daydream", "version": opened.agent_version, "model_name": view.model_name},
        "steps": steps, "final_metrics": final_metrics, "extra": extra,
    }


def read_document_view(raw: bytes) -> JsonObject:
    """Decode, verify and reduce one evidence document's bytes."""
    return reduce_journal(read_journal(raw))

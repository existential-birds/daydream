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
from typing import TYPE_CHECKING, Any, ClassVar

from opentelemetry import trace
from pydantic import ValidationError

from daydream import ui
from daydream.evidence.models import (
    GENERIC_MODEL_LABELS,
    RECORD,
    EvidenceRecord,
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

if TYPE_CHECKING:
    from collections.abc import Callable


class EvidenceEncodingError(ValueError):
    """A record has no canonical JSON representation."""


def _current_trace_ids() -> dict[str, str]:
    """Correlate a record with the active span when one is recording; tracing stays optional."""
    try:
        context = trace.get_current_span().get_span_context()
        if context.is_valid:
            return {"trace_id": format(context.trace_id, "032x"), "span_id": format(context.span_id, "016x")}
    except Exception:  # noqa: BLE001 - correlation never blocks evidence
        pass
    return {}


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
        self.records = 0
        self._size = 0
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
    record = RECORD.validate_python(json.loads(line))
    if record.seq != len(records):
        raise ValueError("journal record sequence is broken")
    if records and isinstance(records[-1], SealRecord):
        raise ValueError("journal continues after its seal")
    if isinstance(record, SealRecord) and (record.record_count != record.seq or record.sha256 != digest):
        raise _SealMismatchError(record)
    return record


class _SealMismatchError(ValueError):
    def __init__(self, record: SealRecord) -> None:
        super().__init__("journal seal does not match its records")
        self.record = record


def read_journal(raw: bytes) -> JournalContents:
    """Decode and verify one document, keeping records before the first problem.

    A seal verifies only as the last record whose count and digest match the bytes before it."""
    records: list[EvidenceRecord] = []
    digest = hashlib.sha256()
    for line in raw.splitlines(keepends=True):
        try:
            if not line.endswith(b"\n"):
                raise ValueError("journal ends with a truncated record")  # noqa: TRY301 - one problem surface
            records.append(_decode(line, records, digest.hexdigest()))
        except _SealMismatchError as exc:
            return JournalContents((*records, exc.record), sealed=False, problem=str(exc))
        except ValidationError:
            return JournalContents(tuple(records), sealed=False, problem="malformed record")
        except ValueError as exc:
            return JournalContents(tuple(records), sealed=False, problem=str(exc))
        digest.update(line)
    sealed = bool(records) and isinstance(records[-1], SealRecord)
    return JournalContents(tuple(records), sealed=sealed, problem=None if sealed else "journal is not sealed")


def _merge_context_flags(existing: dict[str, Any] | None, incoming: dict[str, Any]) -> dict[str, Any]:
    """Merge redaction provenance onto a content-addressed request context; any failure or surface sticks."""
    merged = copy.deepcopy(existing or {})
    merged.update({key: copy.deepcopy(value) for key, value in incoming.items()
                   if key not in ("redacted", "redacted_surfaces", "redaction_failed")})
    for flag in ("redacted", "redaction_failed"):
        if merged.get(flag) is True or incoming.get(flag) is True:
            merged[flag] = True
    if "redacted_surfaces" in merged or "redacted_surfaces" in incoming:
        sources = (merged.get("redacted_surfaces"), incoming.get("redacted_surfaces"))
        seen = dict.fromkeys(item for source in sources if isinstance(source, list)
                             for item in source if isinstance(item, str))
        merged["redacted_surfaces"] = sorted(seen, key=lambda item: {"system_prompt": 0, "tools": 1}.get(item, 2))
    return merged


class _View:
    """One pass over a document's records; each kind has one reducer."""

    def __init__(self, opened: OpenRecord) -> None:
        self.opened, self.model_name = opened, opened.agent_model_name
        self.steps: dict[int, dict[str, Any]] = {}
        self.phase_events: list[dict[str, Any]] = []
        self.summaries: list[dict[str, Any]] = []
        self.contexts: dict[str, dict[str, Any]] = {}
        self.profile: dict[str, Any] = {}
        self.snapshot: SnapshotRecord | None = None
        self.finished_after_snapshot: set[str] = set()

    def on_step(self, record: StepRecord) -> None:
        self.steps[record.step["step_id"]] = record.step

    def on_model(self, record: ModelRecord) -> None:
        self.model_name = record.model_name
        self.steps = {key: {**step, "model_name": record.model_name}
                      if step.get("source") == "agent" and (step.get("model_name") or "") in GENERIC_MODEL_LABELS
                      else step for key, step in self.steps.items()}

    def on_phase_event(self, record: PhaseRecord) -> None:
        self.phase_events.append(record.view())

    def on_subtrajectory(self, record: SummaryRecord) -> None:
        self.summaries.append(record.summary)
        if self.snapshot is not None and isinstance(record.summary.get("invocation_id"), str):
            self.finished_after_snapshot.add(record.summary["invocation_id"])

    def on_request_context(self, record: RequestContextRecord) -> None:
        sha = record.context_sha256
        if sha not in self.contexts:
            self.contexts[sha] = record.model_dump(include={"context_sha256", "system_prompt_sha256", "tools_sha256",
                                                            "system_prompt", "tools"})
        if record.extra:
            self.contexts[sha]["extra"] = _merge_context_flags(self.contexts[sha].get("extra"), record.extra)

    def on_profile(self, record: ProfileRecord) -> None:
        self.profile = record.model_dump(include={"profile_schema_version", "profile_name", "profile_source_kind",
                                                  "profile_digest"})

    def on_snapshot(self, record: SnapshotRecord) -> None:
        self.snapshot, self.finished_after_snapshot = record, set()

    def on_open(self, _record: OpenRecord) -> None:
        raise ValueError("evidence document opens twice")

    # The seal is read from the verified contents, never from an unverified record.
    REDUCERS: ClassVar[dict[str, Callable[[Any, Any], None]]] = {
        "open": on_open, "step": on_step, "model": on_model, "phase_event": on_phase_event,
        "subtrajectory": on_subtrajectory, "request_context": on_request_context, "profile": on_profile,
        "snapshot": on_snapshot}

    def end(self, seal: SealRecord | None, extra: dict[str, Any]) -> dict[str, Any]:
        """Final metrics and end-state evidence: sealed totals, a snapshot's in-flight work, or neither."""
        if seal is not None:
            extra["run_ended_at"] = seal.run_ended_at
            if not seal.capture_complete:
                extra["snapshot_at"] = seal.run_ended_at
            return dict(seal.final_metrics)
        if self.snapshot is None:
            return {"total_steps": len(self.steps)}
        extra["snapshot_at"] = self.snapshot.snapshot_at
        for invocation in self.snapshot.active_invocations:
            if invocation["summary"].get("invocation_id") not in self.finished_after_snapshot:
                for step in invocation["steps"]:
                    self.steps.setdefault(step["step_id"], step)
                self.summaries.append(invocation["summary"])
        self.summaries.extend(self.snapshot.active_forks)
        if self.snapshot.active_dispatches:
            extra["active_dispatches"] = self.snapshot.active_dispatches
        return {**self.snapshot.final_metrics, "total_steps": len(self.steps)}


def reduce_journal(contents: JournalContents) -> dict[str, Any]:
    """Reduce decoded, verified records to the document view consumers share::

        {"session_id", "trajectory_id", "parent_trajectory_id", "run_flow",
         "agent": {"name", "version", "model_name"}, "steps", "final_metrics", "extra"}

    ``extra`` carries run identity and lifecycle evidence. An unsealed or incompletely captured
    document reads as ``extra.partial``; the view never invents an end time or totals."""
    if not contents.records or not isinstance(opened := contents.records[0], OpenRecord):
        raise ValueError("evidence document has no open record")
    view = _View(opened)
    for record in contents.records[1:]:
        if (reducer := view.REDUCERS.get(record.kind)) is not None:
            reducer(view, record)
    seal, extra = contents.seal, dict(opened.extra)
    final_metrics = view.end(seal, extra)
    extra.update(view.profile)
    extra.update({key: value for key, value in (("phase_events", view.phase_events),
                  ("subtrajectories", view.summaries), ("request_contexts", view.contexts)) if value})
    if seal is None or not contents.complete or seal.aborted or not seal.capture_complete:
        extra["partial"] = True
    return {
        "session_id": opened.session_id, "trajectory_id": opened.trajectory_id,
        "parent_trajectory_id": opened.parent_trajectory_id, "run_flow": opened.run_flow,
        "agent": {"name": "daydream", "version": opened.agent_version, "model_name": view.model_name},
        "steps": [view.steps[step_id] for step_id in sorted(view.steps)], "final_metrics": final_metrics,
        "extra": extra,
    }


def read_document_view(raw: bytes) -> dict[str, Any]:
    """Decode, verify and reduce one evidence document's bytes."""
    return reduce_journal(read_journal(raw))


def compatible_invocation_summary(existing: tuple[dict[str, Any], bool] | None,
                                  incoming: tuple[dict[str, Any], bool]) -> bool:
    """Whether two summaries of one invocation agree across direct and fork-wrapper views.

    Parent fork wrappers may omit ``generation_lifecycle`` that the owning document retains."""
    if existing is None or existing[0] == incoming[0]:
        return True
    (left, left_nested), (right, right_nested) = existing, incoming
    if left_nested == right_nested:
        return False
    direct, nested = (right, left) if left_nested else (left, right)
    return "generation_lifecycle" not in nested and {
        key: value for key, value in direct.items() if key != "generation_lifecycle"} == nested

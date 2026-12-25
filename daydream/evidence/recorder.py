"""Run evidence recorder: one append-only typed journal per document, attempts and signal snapshots.

The runner binds one recorder through a ContextVar. Steps, lifecycle, summaries and profile identity
are appended as they happen, so no whole-run transcript stays in memory; forks own child documents.
"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Callable, Mapping, Sequence
from contextlib import AbstractAsyncContextManager, suppress
from contextvars import ContextVar, Token
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Literal

import daydream
from daydream import clock, ui
from daydream.evidence.accumulator import AttemptAccumulator, accumulate
from daydream.evidence.journal import JournalWriter, RunWriteSnapshot, TrajectoryDocumentReference
from daydream.evidence.models import (
    DAYDREAM_DIRNAME,
    GENERIC_MODEL_LABELS,
    RUNS_DIRNAME,
    Compaction,
    DaydreamPhase,
    DaydreamRunFlow,
    EvidenceRecord,
    HostEvent,
    JsonObject,
    ModelRecord,
    OpenRecord,
    PhaseBoundary,
    PhaseRecord,
    PhaseRecordBase,
    ProfileRecord,
    RequestContextRecord,
    RetryBackoff,
    ScheduleEvent,
    SealRecord,
    SnapshotRecord,
    StepRecord,
    SummaryRecord,
    TraceSink,
    UsageLedger,
    parse_phase_record,
    plain_json,
    step_id,
)
from daydream.redaction import redact, redact_structured_text

if TYPE_CHECKING:
    from pydantic import JsonValue

    from daydream.evidence.lifecycle import DispatchHandle

_console = ui.create_console()
CURRENT_RECORDER: ContextVar[EvidenceRecorder | None] = ContextVar("daydream_evidence_recorder", default=None)
TrajectoryWriteCallback = Callable[["EvidenceRecorder", RunWriteSnapshot], None]
TrajectoryDocumentWriter = Callable[[TrajectoryDocumentReference, Literal["complete", "partial"]], None]


def get_current_recorder() -> EvidenceRecorder | None:
    """The active async-context recorder, or None outside a recorded run."""
    return CURRENT_RECORDER.get()


def current_session_id() -> str | None:
    recorder = CURRENT_RECORDER.get()
    return None if recorder is None else recorder.session_id


def root_usage() -> UsageLedger | None:
    """The active run's root ledger (whole run, completed forks folded once), or None."""
    recorder = CURRENT_RECORDER.get()
    while recorder is not None and recorder.parent is not None:
        recorder = recorder.parent
    return None if recorder is None else recorder.usage


class _EvidenceIncompleteError(OSError):
    """A document could not be sealed; its accepted prefix remains truthful partial evidence."""


class SignalFlushRegistry:
    """Every active recorder of one run, and its completed children's sealed references."""

    def __init__(self, root: EvidenceRecorder) -> None:
        self.active: dict[int, EvidenceRecorder] = {id(root): root}
        self.completed: dict[str, TrajectoryDocumentReference] = {}
        self.failed_documents: list[str] = []
        # The last partial snapshot and the state it covered; an unchanged flush republishes it.
        self._last_partial: tuple[str, RunWriteSnapshot] | None = None

    def register(self, recorder: EvidenceRecorder) -> None:
        self.active[id(recorder)] = recorder

    def unregister(self, recorder: EvidenceRecorder) -> None:
        if self.active.get(id(recorder)) is recorder:
            del self.active[id(recorder)]

    def publish(self, root: EvidenceRecorder, status: Literal["complete", "partial"], cutoff_at: str,
                live: Sequence[TrajectoryDocumentReference]) -> RunWriteSnapshot:
        documents = {**self.completed, **{document.trajectory_id: document for document in live}}
        snapshot = RunWriteSnapshot(status, cutoff_at, root.trajectory_id, tuple(sorted(
            documents.values(), key=lambda document: (document.trajectory_id != root.trajectory_id,
                                                      document.trajectory_id))))
        if root.document_writer is not None:
            try:
                root.document_writer(documents[root.trajectory_id], status)
            except Exception as exc:  # a partial explicit copy never interrupts recording
                if status == "complete":
                    raise
                ui.print_warning(_console, f"Partial evidence output failed: {type(exc).__name__}")
        if root.on_write is not None:
            with suppress(Exception):  # a callback failure never affects recording
                root.on_write(root, snapshot)
        return snapshot

    def flush_active(self) -> None:
        """Append one common-cutoff snapshot to every live document, then publish their prefixes.

        A root that cannot take its snapshot publishes nothing, so no snapshot is disconnected from
        its root; a child that cannot keeps its last accepted prefix, if any. A repeated flush with no
        new evidence republishes the previous snapshot with its cutoff."""
        root = next((recorder for recorder in self.active.values() if recorder.parent is None), None)
        if root is None or (root_body := root.snapshot_body()) is None:
            return
        bodies = [(root, root_body), *((recorder, recorder.snapshot_body())
                                       for recorder in tuple(self.active.values()) if recorder is not root)]
        state = hashlib.sha256(json.dumps([
            *((recorder.trajectory_id, recorder.recorded, body) for recorder, body in bodies),
            *sorted((reference.trajectory_id, reference.size) for reference in self.completed.values()),
        ], sort_keys=True, default=str).encode()).hexdigest()
        if self._last_partial is not None and self._last_partial[0] == state:
            self.publish(root, "partial", self._last_partial[1].cutoff_at, self._last_partial[1].documents)
            return
        cutoff = clock.now_iso()
        if (live := self._snapshot(bodies, cutoff)) is not None:
            self._last_partial = (state, self.publish(root, "partial", cutoff, live))

    @staticmethod
    def _snapshot(bodies: list[tuple[EvidenceRecorder, JsonObject | None]], cutoff: str,
                  ) -> list[TrajectoryDocumentReference] | None:
        """Append the cutoff snapshot to each document; ``None`` when the root (first) cannot take it."""
        live = []
        for index, (recorder, body) in enumerate(bodies):
            appended = body is not None and recorder.journal.append(
                SnapshotRecord.model_validate({"snapshot_at": cutoff, **body}), blocking=False)
            if not appended and index == 0:
                return None
            if appended:
                recorder.journal.sync()
            if (reference := recorder.reference()).size:  # a child that accepted nothing has no document yet
                live.append(reference)
        return live


# Independently nested roots select their own run registry; signal flushes use the innermost.
ACTIVE_SIGNAL_RUNS: list[SignalFlushRegistry] = []


def flush_active_signal_recorders() -> None:
    """Synchronously flush every active recorder in the selected run."""
    if ACTIVE_SIGNAL_RUNS:
        ACTIVE_SIGNAL_RUNS[-1].flush_active()


def _redact_json_map(raw: Mapping[str, object]) -> JsonObject | None:
    try:
        safe = plain_json(redact(dict(raw)).value)
    except (TypeError, ValueError, RecursionError):
        return None
    return safe if isinstance(safe, dict) else None


@dataclass
class EvidenceRecorder:
    """Own one evidence document, its child recorders and its run's snapshots.

    ``identity`` is the run identity on the open record (backends, pull request, immutable input,
    attempt, job and trace telemetry); without an active span each record carries its ``trace_id``."""

    path: Path
    run_flow: DaydreamRunFlow
    target_dir: Path
    session_id: str
    agent_model_name: str = ""
    artifact_run_dir: Path | None = None
    document_writer: TrajectoryDocumentWriter | None = None
    explicit_path: bool = False
    on_write: TrajectoryWriteCallback | None = None
    identity: Mapping[str, object] = field(default_factory=dict)

    def __post_init__(self) -> None:
        self.parent: EvidenceRecorder | None = None
        #: Whether a configured (non-generic) model label upgrades once to the first observed native model.
        self.allow_configured_model_upgrade = False
        self.descriptor = self.fork_id = ""
        self.usage = UsageLedger()
        self.aborted = False
        self.registry: SignalFlushRegistry | None = None
        self.writer: JournalWriter | None = None
        self.recorded = self.step_count = self._step_ids = 0
        self.first_phase: tuple[int, str] | None = None
        self.run_started_at = self.run_ended_at = ""
        self.active_attempts: list[AttemptAccumulator] = []
        self.active_dispatches: list[DispatchHandle] = []
        self.phase_events: list[PhaseRecord] = []
        self.summaries: list[JsonObject] = []
        self._counters: dict[str, int] = {}
        self._contexts: set[tuple[str, str]] = set()
        self._pending: list[EvidenceRecord] = []
        self._token: Token[EvidenceRecorder | None] | None = None

    async def __aenter__(self) -> EvidenceRecorder:
        self.run_started_at, self.run_ended_at = clock.now_iso(), ""
        self.registry = SignalFlushRegistry(self)
        ACTIVE_SIGNAL_RUNS.append(self.registry)
        self.bind()
        return self

    async def __aexit__(self, exc_type: object, exc_val: BaseException | None, _exc_tb: object) -> None:
        try:
            self.aborted = self.aborted or exc_type is not None
            self.run_ended_at = clock.now_iso()
            self.write_final()
        except Exception as exc:
            if self.explicit_path:  # an explicit output was requested: deliver or fail loud
                ui.print_error(_console, "Evidence write failed", f"{type(exc).__name__}: {exc}")
                if exc_val is None:
                    raise SystemExit(2) from exc
                exc_val.add_note(f"evidence finalization also failed ({type(exc).__name__})")
            elif not isinstance(exc, _EvidenceIncompleteError):  # the journal already warned
                ui.print_warning(_console, f"Evidence write failed: {type(exc).__name__}: {exc}")
        finally:
            if (registry := self.registry) is not None:
                registry.unregister(self)
                self.registry = None
                with suppress(ValueError):
                    del ACTIVE_SIGNAL_RUNS[len(ACTIVE_SIGNAL_RUNS) - 1 - ACTIVE_SIGNAL_RUNS[::-1].index(registry)]
            self.unbind()

    def bind(self) -> None:
        """Open this document's journal with its identity record and make it the context's recorder."""
        trace_id = self.identity.get("trace_id")
        writer = self.writer = JournalWriter(self.path, external_trace_id=trace_id if isinstance(trace_id, str)
                                             else None)
        try:
            identity = plain_json({key: value for key, value in self.identity.items() if value not in (None, "")})
        except (TypeError, ValueError):
            identity = {}  # an identity without a JSON form is omitted rather than failing the document
        writer.append(OpenRecord(
            session_id=self.session_id, trajectory_id=self.trajectory_id, descriptor=self.descriptor,
            parent_trajectory_id=None if self.parent is None else self.parent.trajectory_id,
            run_flow=self.run_flow.value, agent_version=daydream.__version__, agent_model_name=self.agent_model_name,
            extra={"target_dir": str(self.target_dir), "run_started_at": self.run_started_at,
                   **(identity if isinstance(identity, dict) else {})}))
        pending, self._pending = self._pending, []
        for record in pending:
            writer.append(record)
        self._token = CURRENT_RECORDER.set(self)

    def unbind(self) -> None:
        if self._token is not None:
            CURRENT_RECORDER.reset(self._token)
            self._token = None

    @property
    def trajectory_id(self) -> str:
        if self.fork_id:
            return self.fork_id
        return f"{self.session_id}:{self.descriptor}" if self.descriptor else self.session_id

    @property
    def active_invocation_id(self) -> str | None:
        return self.active_attempts[-1].invocation_id if self.active_attempts else None

    def invocation(self, *, phase: DaydreamPhase, sink: TraceSink | None = None,
                   ) -> AbstractAsyncContextManager[AttemptAccumulator]:
        return accumulate(self, phase, sink)

    def record(self, record: EvidenceRecord, *, blocking: bool = True) -> bool:
        if isinstance(record, PhaseRecordBase) and not record.timestamp:
            raise ValueError("phase_event requires a non-empty timestamp")
        if self.writer is None:
            self._pending.append(record)
        elif not self.writer.append(record, blocking=blocking):
            return False
        self.recorded += 1
        return True

    @property
    def journal(self) -> JournalWriter:
        if self.writer is None:
            raise RuntimeError("evidence document is not open")
        return self.writer

    def reference(self) -> TrajectoryDocumentReference:
        size, sha256 = self.journal.reference()
        return TrajectoryDocumentReference(self.trajectory_id, self.path, self.path, size, sha256)

    @staticmethod
    def _redact_event_metadata(event: PhaseRecord) -> object:
        if isinstance(event, (PhaseBoundary, ScheduleEvent, HostEvent)):
            return (_redact_json_map(event.metadata or {}) or None)
        extra = event.metadata.model_extra or {}
        if isinstance(event, Compaction):
            keys = ("phase", "reason", "invocation_id", "aborted", "willRetry")
            updates = {k: redact_structured_text(v) for k in keys
                       if isinstance(v := getattr(event.metadata, k), str)}
        elif isinstance(event, RetryBackoff) and event.metadata.failure_class is not None:
            updates = {"failure_class": redact_structured_text(event.metadata.failure_class)}
        else:
            updates = {}
        if not updates and not extra:
            return event.metadata
        base = {k: v for k, v in event.metadata.model_dump(mode="python").items() if k not in extra}
        safe_extra = _redact_json_map(extra) if extra else None
        return type(event.metadata).model_validate({**base, **(safe_extra or {}), **updates})

    def emit_phase_event(self, event: PhaseRecord) -> None:
        """Append one typed phase event; free-form metadata is redacted and omitted when it cannot be kept safely.

        An identified scope's events also carry the run's session identity."""
        record = event.model_copy(update={
            "timestamp": clock.now_iso(),
            "session_id": None if event.scope_id is None else self.session_id,
            "metadata": self._redact_event_metadata(event),
        })
        if record.scope_id is not None:
            self.phase_events.append(record)
        self.record(record)

    def record_profile(self, *, schema_version: int, name: str, source_kind: str, digest: str) -> None:
        """Record the resolved policy name, source and canonical digest for attribution."""
        self.record(ProfileRecord(profile_schema_version=schema_version, profile_name=name,
                                  profile_source_kind=source_kind, profile_digest=digest))

    def append_summary(self, summary: JsonObject) -> None:
        safe = redact(summary).value
        if not isinstance(safe, dict):
            raise TypeError("summary redaction returned a non-object")
        self.summaries.append(safe)
        self.record(SummaryRecord(summary=safe))

    def invocation_summaries(self) -> list[JsonObject]:
        """Document-qualified invocation evidence, flattened through nested forks."""
        flat: list[JsonObject] = []
        for summary in self.summaries:
            nested = summary.get("invocations")
            if isinstance(summary.get("invocation_id"), str):
                flat.append(dict(summary))
            flat.extend(dict(item) for item in (nested if isinstance(nested, list) else []) if isinstance(item, dict))
        return flat

    def phase_event_summaries(self) -> list[JsonObject]:
        """Identified phase evidence, flattened through nested forks with document identity."""
        nested = [events for summary in self.summaries if isinstance(events := summary.get("phase_events"), list)]
        return [*({**event.view(), "trajectory_id": self.trajectory_id} for event in self.phase_events),
                *(dict(item) for events in nested for item in events if isinstance(item, dict))]

    def typed_phase_events(self) -> list[PhaseRecord]:
        """Identified phase evidence on this recorder and its nested forks as typed records."""
        nested = [parsed for summary in self.summaries if isinstance(events := summary.get("phase_events"), list)
                  for raw in events if (parsed := parse_phase_record(raw)) is not None]
        return [*self.phase_events, *nested]

    def next_step_id(self) -> int:
        self._step_ids += 1
        return self._step_ids

    def next_id(self, kind: str) -> str:
        """The next document-qualified ``phase``, ``dispatch`` or ``invocation`` identity."""
        self._counters[kind] = self._counters.get(kind, 0) + 1
        return f"{self.trajectory_id}:{kind}:{self._counters[kind]}"

    def extend_steps(self, steps: list[JsonObject]) -> None:
        """Append finished steps in id order; readers order concurrent invocations by id."""
        for step in sorted(steps, key=step_id):
            self.record(StepRecord(step=step))
            self.step_count += 1
            extra = step.get("extra")
            phase = extra.get("daydream_phase") if isinstance(extra, dict) else None
            if isinstance(phase, str) and (self.first_phase is None or step_id(step) < self.first_phase[0]):
                self.first_phase = (step_id(step), phase)

    def upgrade_model_name(self, candidate: str) -> str | None:
        """Replace a generic or configured label with the first native model name; return the replaced label."""
        if not candidate or (self.agent_model_name not in GENERIC_MODEL_LABELS
                             and not self.allow_configured_model_upgrade):
            return None
        self.allow_configured_model_upgrade = False
        if candidate == self.agent_model_name:
            return None
        previous, self.agent_model_name = self.agent_model_name, candidate
        self.record(ModelRecord(model_name=candidate))
        return previous

    def record_request_context(self, context: RequestContextRecord, *, blocking: bool = True) -> bool:
        """Record each distinct redacted context once per document."""
        key = (context.context_sha256, json.dumps(context.extra, sort_keys=True))
        if key not in self._contexts:
            if not self.record(context, blocking=blocking):
                return False
            self._contexts.add(key)
        return True

    def logical_ref(self, child_path: Path) -> str:
        """A child path relative to the stable public ``.daydream`` root."""
        if self.artifact_run_dir is not None:
            return (Path(RUNS_DIRNAME) / self.session_id / child_path.relative_to(self.artifact_run_dir)).as_posix()
        return child_path.relative_to(self.target_dir / DAYDREAM_DIRNAME).as_posix()

    def snapshot_body(self) -> JsonObject | None:
        """In-flight attempts, dispatches and child forks; ``None`` when they cannot be captured."""
        try:
            next_id, active = self._step_ids + 1, list[JsonObject]()
            for attempt in self.active_attempts:
                if not attempt.flush_request_contexts(blocking=False):
                    return None
                active.append({"summary": attempt.summary(partial=True), "steps": attempt.snapshot_steps(next_id)})
                next_id += attempt.open_turns
            children = [] if self.registry is None else self.registry.active.values()
            raw: JsonObject = {
                "active_invocations": [*active], "final_metrics": self.usage.final_metrics(self.step_count),
                "active_forks": [child.fork_summary(None, None) for child in children if child.parent is self],
                "active_dispatches": [dispatch.partial_summary() for dispatch in self.active_dispatches]}
            body: JsonValue = redact(raw).value
        except Exception as exc:  # noqa: BLE001 - a signal snapshot is best effort, never a crash
            ui.print_warning(_console, f"Partial evidence snapshot failed: {type(exc).__name__}")
            return None
        return body if isinstance(body, dict) else None

    def fork_summary(self, phase: str | None, ended_at: str | None) -> JsonObject:
        """This fork's summary on its parent; a live fork has no phase, end or invocations yet."""
        assert self.parent is not None
        summary: JsonObject = {"trajectory_id": self.trajectory_id, "descriptor": self.descriptor,
                               "started_at": self.run_started_at, "ended_at": ended_at,
                               "sibling_trajectory_ref": self.parent.logical_ref(self.path), "invocations": []}
        if phase is not None:
            summary.update(phase=phase, phase_events=[*self.phase_event_summaries()],
                           invocations=[*self.invocation_summaries()])
        if self.fork_id:
            summary.update(fork_id=self.fork_id, dispatch_id=self.fork_id.rsplit(":fork:", 1)[0])
        return summary

    def write_final(self) -> None:
        """Seal with end time, totals and capture completeness; the root then publishes the run snapshot."""
        registry = self.registry
        failed = [] if self.parent is not None or registry is None else list(registry.failed_documents)
        sealed = self.journal.seal(SealRecord(
            run_ended_at=self.run_ended_at or clock.now_iso(), aborted=self.aborted, capture_complete=not failed,
            failed_documents=failed, final_metrics=self.usage.final_metrics(self.step_count)))
        if self.parent is None and registry is not None:
            registry.publish(self, "partial" if failed or not sealed else "complete", self.run_ended_at,
                             [self.reference()])
        if not sealed:
            raise _EvidenceIncompleteError(f"evidence document is incomplete ({self.journal.failure or 'not sealed'})")

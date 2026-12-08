"""Run evidence recorder: one append-only typed journal per document, forks, attempts and snapshots.

The runner binds one recorder through a ContextVar. Each attempt reduces its events in an
:class:`AttemptAccumulator`; finished steps, phase and dispatch lifecycle, invocation and fork
summaries and profile identity are appended as they happen, so no whole-run transcript stays
in memory. Forks own child documents. Closing a document seals it; a signal flush appends a
snapshot and publishes a partial run snapshot of prefix references.
"""

from __future__ import annotations

import hashlib
import json
import re
from collections.abc import AsyncIterator, Callable, Mapping
from contextlib import AbstractAsyncContextManager, asynccontextmanager, suppress
from contextvars import ContextVar, Token
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Literal

import anyio

import daydream
from daydream import clock, ui
from daydream.evidence.accumulator import AttemptAccumulator
from daydream.evidence.documents import (
    ACTIVE_SIGNAL_RUNS,
    RunWriteSnapshot,
    SignalFlushRegistry,
    TrajectoryDocumentReference,
)
from daydream.evidence.journal import JournalWriter, step_id
from daydream.evidence.models import (
    DAYDREAM_DIRNAME,
    DOCUMENT_SUFFIX,
    GENERIC_MODEL_LABELS,
    RUNS_DIRNAME,
    DaydreamPhase,
    DaydreamRunFlow,
    EvidenceRecord,
    JsonObject,
    LifecycleReasonCode,
    LifecycleStatus,
    ModelRecord,
    OpenRecord,
    PhaseRecord,
    ProfileRecord,
    RequestContextRecord,
    SealRecord,
    StepRecord,
    SummaryRecord,
    TraceSink,
    UsageLedger,
    plain_json,
    run_directory,
    sibling_document_path,
)
from daydream.redaction import redact, redact_structured_text

if TYPE_CHECKING:
    from pydantic import JsonValue

    from daydream.evidence.lifecycle import DispatchHandle, ForkIdentity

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


def admitted_descriptor(raw: str) -> str:
    """Retain ordinary labels verbatim; admit private labels as distinct opaque identities."""
    if redact_structured_text(raw) == raw:
        return raw
    return "redacted-" + hashlib.sha256(raw.encode("utf-8", "surrogatepass")).hexdigest()


def _slug(raw: str) -> str:
    slug = re.sub(r"-{2,}", "-", re.sub(r"[^a-z0-9-]", "-", admitted_descriptor(raw).lower())).strip("-")
    if not slug:
        raise ValueError(f"Descriptor {raw!r} produces empty slug after sanitization")
    return slug


def _safe_json(value: object) -> JsonObject | None:
    """A redacted JSON object copy, or ``None`` when it cannot be kept safely."""
    try:
        safe: JsonValue = json.loads(json.dumps(redact(value).value, allow_nan=False))
    except (TypeError, ValueError, RecursionError):
        return None
    return safe if isinstance(safe, dict) else None


class _EvidenceIncompleteError(OSError):
    """A document could not be sealed; its accepted prefix remains truthful partial evidence."""


@dataclass
class EvidenceRecorder:
    """Own one evidence document, its child recorders and its run's snapshots.

    ``identity`` is the run identity recorded on the open record (backends, pull request,
    immutable input, and the caller's attempt, job and trace telemetry). Without an active span,
    each record carries its ``trace_id``. Sensitive values are redacted before they are written."""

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
        self.registry = SignalFlushRegistry()
        self.registry.register(self)
        ACTIVE_SIGNAL_RUNS.append(self.registry)
        self.bind()
        return self

    async def __aexit__(self, exc_type: object, exc_val: BaseException | None, _exc_tb: object) -> None:
        try:
            self.aborted = self.aborted or exc_type is not None
            self.run_ended_at = clock.now_iso()
            self.write_final()
        except Exception as exc:
            if self._finalization_failed(exc):
                if exc_val is None:
                    raise SystemExit(2) from exc  # an explicit output was requested: deliver or fail loud
                exc_val.add_note(f"evidence finalization also failed ({type(exc).__name__})")
        finally:
            if (registry := self.registry) is not None:
                registry.unregister(self)
                self.registry = None
                with suppress(ValueError):
                    del ACTIVE_SIGNAL_RUNS[len(ACTIVE_SIGNAL_RUNS) - 1 - ACTIVE_SIGNAL_RUNS[::-1].index(registry)]
            self.unbind()

    def _finalization_failed(self, exc: Exception) -> bool:
        """Report a finalization failure; ``True`` when an explicitly requested output must fail loud."""
        if not self.explicit_path:
            if not isinstance(exc, _EvidenceIncompleteError):  # the journal already warned
                ui.print_warning(_console, f"Evidence write failed: {type(exc).__name__}: {exc}")
            return False
        ui.print_error(_console, "Evidence write failed", f"{type(exc).__name__}: {exc}")
        return True

    def bind(self) -> None:
        """Open this document and make it the context's recorder."""
        self.open_document()
        self._token = CURRENT_RECORDER.set(self)

    def unbind(self) -> None:
        if self._token is not None:
            CURRENT_RECORDER.reset(self._token)
            self._token = None

    @property
    def trajectory_id(self) -> str:
        """This recorder's stable, document-qualified identity."""
        if self.fork_id:
            return self.fork_id
        return f"{self.session_id}:{self.descriptor}" if self.descriptor else self.session_id

    @property
    def active_invocation_id(self) -> str | None:
        """The innermost active invocation on this document, if any."""
        return self.active_attempts[-1].invocation_id if self.active_attempts else None

    def invocation(self, *, phase: DaydreamPhase, sink: TraceSink | None = None,
                   ) -> AbstractAsyncContextManager[AttemptAccumulator]:
        """One attempt reduced into this document."""
        return accumulate(self, phase, sink)

    # -- records -----------------------------------------------------------------

    def open_document(self) -> None:
        """Create this document's journal and append its identity record."""
        trace_id = self.identity.get("trace_id")
        writer = self.writer = JournalWriter(self.path, external_trace_id=trace_id if isinstance(trace_id, str)
                                             else None)
        try:
            identity = plain_json({key: value for key, value in self.identity.items() if value not in (None, "")})
        except (TypeError, ValueError):
            identity = {}  # an identity without a JSON form is omitted rather than failing the document
        extra: JsonObject = {"target_dir": str(self.target_dir), "run_started_at": self.run_started_at,
                             **(identity if isinstance(identity, dict) else {})}
        writer.append(OpenRecord(
            session_id=self.session_id, trajectory_id=self.trajectory_id, descriptor=self.descriptor,
            parent_trajectory_id=None if self.parent is None else self.parent.trajectory_id,
            run_flow=self.run_flow.value, agent_version=daydream.__version__,
            agent_model_name=self.agent_model_name, extra=extra))
        pending, self._pending = self._pending, []
        for record in pending:
            writer.append(record)

    def record(self, record: EvidenceRecord, *, blocking: bool = True) -> bool:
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

    def emit_phase_event(self, phase: DaydreamPhase, event: str, *, scope_id: str | None = None,
                         status: LifecycleStatus | None = None, reason_code: LifecycleReasonCode | None = None,
                         metadata: Mapping[str, object] | None = None) -> None:
        """Append one phase event; ``metadata`` is redacted and omitted when it cannot be kept safely.

        An identified scope's events also carry the run's session identity."""
        session_id = None if scope_id is None else self.session_id
        record = PhaseRecord(phase=phase, event=event, timestamp=clock.now_iso(), session_id=session_id,
                             scope_id=scope_id, status=status, reason_code=reason_code,
                             metadata=(_safe_json(dict(metadata)) or None) if metadata else None)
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
        if key in self._contexts:
            return True
        if not self.record(context, blocking=blocking) and not blocking:
            return False
        self._contexts.add(key)
        return True

    def sibling_path(self, descriptor: str, identity: ForkIdentity | None) -> Path:
        """Sibling documents live in the run directory; identified forks append a unique digest."""
        slug = _slug(descriptor)
        if identity is not None:
            slug = f"{slug[:80]}--{hashlib.sha256(identity.fork_id.encode('utf-8')).hexdigest()}"
        run_dir = self.artifact_run_dir or run_directory(self.target_dir / DAYDREAM_DIRNAME, self.session_id)
        return sibling_document_path(run_dir, f"{slug}{DOCUMENT_SUFFIX}")

    def logical_ref(self, child_path: Path) -> str:
        """A child path relative to the stable public ``.daydream`` root."""
        if self.artifact_run_dir is not None:
            return (Path(RUNS_DIRNAME) / self.session_id / child_path.relative_to(self.artifact_run_dir)).as_posix()
        return child_path.relative_to(self.target_dir / DAYDREAM_DIRNAME).as_posix()

    # -- snapshots and sealing -----------------------------------------------------

    def snapshot_body(self) -> JsonObject | None:
        """In-flight attempts, dispatches and child forks; ``None`` when they cannot be captured."""
        try:
            next_id = self._step_ids + 1
            active: list[JsonValue] = []
            for attempt in self.active_attempts:
                if not attempt.flush_request_contexts(blocking=False):
                    return None
                active.append({"summary": attempt.summary(partial=True), "steps": attempt.snapshot_steps(next_id)})
                next_id += attempt.open_turns
            forks: list[JsonValue] = [] if self.registry is None else [
                child.fork_summary(None, None) for child in self.registry.active.values() if child.parent is self]
            dispatches: list[JsonValue] = [dispatch.partial_summary() for dispatch in self.active_dispatches]
            raw: JsonObject = {"active_invocations": active, "active_forks": forks, "active_dispatches": dispatches,
                               "final_metrics": self.usage.final_metrics(self.step_count)}
            body = redact(raw)
        except Exception as exc:  # noqa: BLE001 - a signal snapshot is best effort, never a crash
            ui.print_warning(_console, f"Partial evidence snapshot failed: {type(exc).__name__}")
            return None
        value: JsonValue = body.value
        return value if isinstance(value, dict) else None

    def fork_summary(self, phase: str | None, ended_at: str | None) -> JsonObject:
        """This fork's summary on its parent; a live fork has no phase, end or invocations yet."""
        assert self.parent is not None
        summary: JsonObject = {"trajectory_id": self.trajectory_id, "descriptor": self.descriptor,
                               "started_at": self.run_started_at, "ended_at": ended_at,
                               "sibling_trajectory_ref": self.parent.logical_ref(self.path), "invocations": []}
        if phase is not None:
            events: list[JsonValue] = [*self.phase_event_summaries()]
            invocations: list[JsonValue] = [*self.invocation_summaries()]
            summary.update(phase=phase, phase_events=events, invocations=invocations)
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


def _mark_error(attempt: AttemptAccumulator, exc: BaseException) -> None:
    """Cancellation is a terminal attempt outcome; an earlier budget/veto reason stays authoritative."""
    if isinstance(exc, anyio.get_cancelled_exc_class()):
        if attempt.stop_reason is None:
            attempt.mark_aborted("cancelled")
    elif isinstance(exc, Exception):
        attempt.mark_errored(str(getattr(exc, "subtype", None) or type(exc).__name__))


@asynccontextmanager
async def accumulate(recorder: EvidenceRecorder | None, phase: DaydreamPhase,
                     sink: TraceSink | None = None) -> AsyncIterator[AttemptAccumulator]:
    """One attempt's accumulator; with a recorder, its steps and summary land in that document."""
    attempt = AttemptAccumulator(recorder, phase, sink or TraceSink(),
                                 "" if recorder is None else recorder.next_id("invocation"))
    attempts = [] if recorder is None else recorder.active_attempts
    attempts.append(attempt)
    error: BaseException | None = None
    try:
        yield attempt
    except BaseException as exc:
        error = exc
        _mark_error(attempt, exc)
        raise
    finally:
        try:
            attempt.finish(error)
            if recorder is not None:
                recorder.append_summary(attempt.summary())
        finally:
            with suppress(ValueError):
                attempts.remove(attempt)

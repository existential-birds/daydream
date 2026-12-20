"""Identified phase scopes and causal fork dispatch with terminal evidence.

Span events for these scopes go through :data:`TRACE_EVENT`, which an active tracing session
binds; evidence never imports the tracing layer.
"""

from __future__ import annotations

import hashlib
import re
import time
from collections.abc import Mapping
from contextlib import AbstractAsyncContextManager, asynccontextmanager, nullcontext, suppress
from contextvars import ContextVar
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, ClassVar

import anyio

from daydream import clock, ui
from daydream.evidence.models import (
    DAYDREAM_DIRNAME,
    DOCUMENT_SUFFIX,
    DaydreamPhase,
    JsonObject,
    LifecycleReasonCode,
    LifecycleStatus,
    run_directory,
    sibling_document_path,
)
from daydream.evidence.recorder import EvidenceRecorder, get_current_recorder
from daydream.json_utils import canonical_json
from daydream.redaction import redact, redact_structured_text
from daydream.review_budget import ReasonCode

if TYPE_CHECKING:
    from collections.abc import AsyncIterator, Callable, Sequence
    from pathlib import Path

    from pydantic import JsonValue

    from daydream.host_tools import HostToolBinding
    from daydream.review_budget import BudgetLedger, StopRecord

_console = ui.create_console()
#: Records a named event with attributes on the active span; bound by the tracing session.
TRACE_EVENT: ContextVar[Callable[[str, Mapping[str, object]], None] | None] = ContextVar(
    "daydream_trace_event", default=None)
_HOST_TERMINALS: dict[str, tuple[LifecycleStatus, LifecycleReasonCode | None]] = {
    "completed": (LifecycleStatus.SUCCEEDED, None), "passed": (LifecycleStatus.SUCCEEDED, None),
    "no_ci": (LifecycleStatus.SUCCEEDED, None),
    "timed_out": (LifecycleStatus.TIMED_OUT, LifecycleReasonCode.TIMED_OUT),
    "cancelled": (LifecycleStatus.CANCELLED, LifecycleReasonCode.CANCELLED),
    "interrupted": (LifecycleStatus.CANCELLED, LifecycleReasonCode.CANCELLED)}


def _trace_event(name: str, attributes: Mapping[str, object]) -> None:
    if (record := TRACE_EVENT.get()) is not None:
        record(name, attributes)


def _admitted(raw: str) -> str:
    """Retain ordinary labels verbatim; admit private labels as distinct opaque identities."""
    if redact_structured_text(raw) == raw:
        return raw
    return "redacted-" + hashlib.sha256(raw.encode("utf-8", "surrogatepass")).hexdigest()


def _exception_terminal(exc: BaseException) -> tuple[LifecycleStatus, LifecycleReasonCode]:
    """Classify an escaping body exception without retaining its text."""
    if isinstance(exc, anyio.get_cancelled_exc_class()):
        return LifecycleStatus.CANCELLED, LifecycleReasonCode.CANCELLED
    return LifecycleStatus.FAILED, LifecycleReasonCode.UNCAUGHT_EXCEPTION


def partial_or_failed_terminal(has_success: object) -> tuple[LifecycleStatus, LifecycleReasonCode]:
    """PARTIAL/SOME_CHILDREN_FAILED when some child succeeded, else FAILED/ALL_CHILDREN_FAILED."""
    if has_success:
        return LifecycleStatus.PARTIAL, LifecycleReasonCode.SOME_CHILDREN_FAILED
    return LifecycleStatus.FAILED, LifecycleReasonCode.ALL_CHILDREN_FAILED


@dataclass
class _Terminal:
    """One caller terminal decision per scope, made before it closes."""

    scope: ClassVar[str] = "phase"
    status: LifecycleStatus = LifecycleStatus.SUCCEEDED
    reason_code: LifecycleReasonCode | None = None
    decided: bool = field(default=False, init=False, repr=False)
    closed: bool = field(default=False, init=False, repr=False)

    def finish(self, status: LifecycleStatus, reason_code: LifecycleReasonCode | None = None) -> None:
        if self.closed or self.decided:
            raise RuntimeError(f"{self.scope} scope " + ("is closed" if self.closed else
                                                         "terminal decision already made"))
        self.status, self.reason_code, self.decided = status, reason_code, True


@dataclass
class PhaseScopeHandle(_Terminal):
    """One identified phase occurrence; a host scope also ends with its ``stop_reason``."""

    scope_id: str = ""
    stop_reason: str = "completed"


def finish_phase_for_stop(phase: PhaseScopeHandle, stop: StopRecord | None) -> None:
    """Record terminal phase status inside ``phase_scope`` when an unraised stop ended the attempt."""
    if stop is None:
        return
    if stop.code == ReasonCode.HOST_WALL_BUDGET_EXHAUSTION:
        phase.finish(LifecycleStatus.TIMED_OUT, LifecycleReasonCode.TIMED_OUT)
    else:
        phase.finish(LifecycleStatus.FAILED, LifecycleReasonCode.DOMAIN_FAILURE)


def settled_phase_stop(
    budget: BudgetLedger, binding: HostToolBinding, stop: StopRecord | None,
) -> tuple[StopRecord | None, bool]:
    """Resolve post-run stop and native-settlement state, treating any host fatal as unsettled."""
    if stop is None and binding.fatal_error is not None:
        stop = budget.stopped or budget.fail(binding.fatal_error)
    settled = stop is None and binding.native_settled
    if stop is None and not (binding.accepted and settled and binding.cleanup_complete):
        stop = budget.stop(ReasonCode.BACKEND_FAILURE if binding.accepted else ReasonCode.MISSING_OUTPUT)
    return stop, settled


@asynccontextmanager
async def phase_scope(phase: DaydreamPhase, *, stage: str | None = None,
                      host: bool = False) -> AsyncIterator[PhaseScopeHandle]:
    """Bracket a phase with identified ``phase_start``/``phase_end`` events; a no-op without a recorder.

    Only a short lowercase ``stage`` label is admitted as metadata. A ``host`` operation's closing
    event also carries ``duration_ms`` and ``stop_reason`` (``"failed"`` when its body raised), and
    an unraised stop reason decides its status."""
    recorder = get_current_recorder()
    metadata: JsonObject = {"stage": stage} if stage is not None and re.fullmatch(r"[a-z0-9-]{1,64}", stage) else {}
    handle = PhaseScopeHandle(scope_id="" if recorder is None else recorder.next_id("phase"))
    started = time.monotonic()
    if recorder is not None:
        recorder.emit_phase_event(phase, "phase_start", scope_id=handle.scope_id, metadata=metadata)
        _trace_event("daydream.phase.start", {"daydream.phase": phase, "daydream.phase_scope.id": handle.scope_id})
    try:
        yield handle
        if host and not handle.decided:
            handle.status, handle.reason_code = _HOST_TERMINALS.get(
                handle.stop_reason, (LifecycleStatus.FAILED, LifecycleReasonCode.DOMAIN_FAILURE))
    except BaseException as exc:
        handle.status, handle.reason_code = _exception_terminal(exc)
        handle.stop_reason = "failed"
        raise
    finally:
        handle.closed = True
        if host:
            metadata = {**metadata, "duration_ms": max(0, round((time.monotonic() - started) * 1000)),
                        "stop_reason": handle.stop_reason}
        if recorder is not None:
            _trace_event("daydream.phase.end", {
                "daydream.phase": phase, "daydream.phase_scope.id": handle.scope_id,
                "daydream.phase_scope.status": handle.status, "daydream.phase_scope.reason_code": handle.reason_code})
            try:
                recorder.emit_phase_event(phase, "phase_end", scope_id=handle.scope_id, status=handle.status,
                                          reason_code=handle.reason_code, metadata=metadata)
            except Exception as exc:  # noqa: BLE001 - recording never masks the body
                ui.print_warning(_console, f"Trajectory phase recording failed: {type(exc).__name__}")


@dataclass(frozen=True)
class ForkIdentity:
    """Unique identity for one attempted fork within one dispatch."""

    fork_id: str
    descriptor: str
    ordinal: int


@dataclass
class DispatchHandle(_Terminal):
    """Own fork attempts and terminal evidence for one causal fan-out."""

    scope: ClassVar[str] = "dispatch"
    dispatch_id: str = ""
    phase: DaydreamPhase = DaydreamPhase.FIX
    descriptors: tuple[str, ...] = ()
    recorder: EvidenceRecorder | None = field(default=None, repr=False)
    started_at: str = ""
    completed_at: str = ""
    forks: list[ForkIdentity] = field(default_factory=list, repr=False)
    primary_index: dict[str, int] = field(default_factory=dict, repr=False)
    completed: dict[str, EvidenceRecorder] = field(default_factory=dict, repr=False)
    write_failures: int = 0

    @property
    def planned_count(self) -> int:
        return len(self.descriptors) + len(self.forks) - len(self.primary_index)

    def register_fork(self, parent: EvidenceRecorder, descriptor: str) -> ForkIdentity:
        """Register one actual attempt and return its unique fork identity."""
        if parent is not self.recorder or self.closed:
            raise RuntimeError("dispatch belongs to a different recorder" if parent is not self.recorder
                               else "dispatch scope is closed")
        identity = ForkIdentity(f"{self.dispatch_id}:fork:{len(self.forks) + 1}", descriptor, len(self.forks) + 1)
        assigned = set(self.primary_index.values())
        index = next((index for index, planned in enumerate(self.descriptors)
                      if planned == descriptor and index not in assigned), None)
        if index is not None:
            self.primary_index[identity.fork_id] = index
        self.forks.append(identity)
        return identity

    def partial_summary(self) -> JsonObject:
        """Planned and queued work without a terminal decision, for a signal snapshot."""
        forks: list[JsonValue] = [{"fork_id": fork.fork_id, "descriptor": fork.descriptor, "ordinal": fork.ordinal}
                                  for fork in self.forks]
        queued: list[JsonValue] = [descriptor for index, descriptor in enumerate(self.descriptors)
                                   if index not in self.primary_index.values()]
        return {"dispatch_id": self.dispatch_id, "phase": self.phase.value, "started_at": self.started_at,
                "ended_at": None, "planned_descriptors": [*self.descriptors], "planned_count": self.planned_count,
                "attempted_count": len(self.forks), "completed_count": len(self.completed),
                "queued_descriptors": queued, "forks": forks, "completed_fork_ids": [*sorted(self.completed)]}

    def step(self, recorder: EvidenceRecorder) -> JsonObject:
        """The identified, start-stamped deterministic dispatch step: planned forks in plan order, then
        dynamic forks by descriptor and identity."""
        ordered = sorted(self.completed.items(), key=lambda item: (0, self.primary_index[item[0]], "", "")
                         if item[0] in self.primary_index else (1, 0, item[1].descriptor, item[0]))
        results: list[JsonValue] = [{
            "content": f"Dispatched to {child.descriptor}", "subagent_trajectory_ref": [{
                "trajectory_id": child.trajectory_id, "session_id": recorder.session_id,
                "trajectory_path": recorder.logical_ref(child.path)}]} for _fork_id, child in ordered]
        labels: JsonObject = {
            "daydream_phase": self.phase.value, "daydream_run_flow": recorder.run_flow.value,
            "dispatch_id": self.dispatch_id, "dispatch_started_at": self.started_at,
            "dispatch_completed_at": self.completed_at, "planned_count": self.planned_count,
            "attempted_count": len(self.forks), "completed_count": len(self.completed),
            "dispatch_status": self.status.value,
            **({} if self.reason_code is None else {"reason_code": self.reason_code.value})}
        extra: JsonValue = redact(labels).value
        return {"step_id": recorder.next_step_id(), "timestamp": self.started_at, "source": "agent",
                "model_name": recorder.agent_model_name,
                "message": f"Dispatching {len(self.forks)} parallel {self.phase.value} tasks",
                "observation": {"results": results}, "llm_call_count": 0, "extra": extra}


@asynccontextmanager
async def dispatch_scope(recorder: EvidenceRecorder | None, *, phase: DaydreamPhase,
                         descriptors: Sequence[str]) -> AsyncIterator[DispatchHandle | None]:
    """Bracket one explicit fan-out and materialize its deterministic step."""
    if recorder is None or not descriptors:
        yield None
        return
    handle = DispatchHandle(dispatch_id=recorder.next_id("dispatch"), phase=phase, recorder=recorder,
                            descriptors=tuple(map(_admitted, descriptors)), started_at=clock.now_iso())
    recorder.active_dispatches.append(handle)
    _trace_event("daydream.dispatch.start", {"daydream.dispatch.id": handle.dispatch_id})
    try:
        yield handle
    except BaseException as exc:
        # An escaping body's terminal is authoritative over any default.
        handle.status, handle.reason_code = _exception_terminal(exc)
        handle.decided = True
        raise
    finally:
        if not handle.decided and handle.write_failures:
            handle.status, handle.reason_code = partial_or_failed_terminal(handle.completed)
        handle.completed_at, handle.closed = clock.now_iso(), True
        _trace_event("daydream.dispatch.end", {"daydream.dispatch.id": handle.dispatch_id})
        try:
            recorder.extend_steps([handle.step(recorder)])
        except Exception as exc:  # noqa: BLE001 - recording never masks the body
            ui.print_warning(_console, f"Trajectory dispatch recording failed: {type(exc).__name__}")
        finally:
            with suppress(ValueError):
                recorder.active_dispatches.remove(handle)


def maybe_fork(recorder: EvidenceRecorder | None, descriptor: str, *,
               dispatch: DispatchHandle | None = None) -> AbstractAsyncContextManager[EvidenceRecorder | None]:
    """A fork context when *recorder* is set, otherwise a no-op context."""
    return nullcontext() if recorder is None else fork_scope(recorder, descriptor, dispatch)


def _sibling_path(parent: EvidenceRecorder, descriptor: str, identity: ForkIdentity | None) -> Path:
    """Sibling documents live in the run directory; identified forks append a unique digest."""
    slug = re.sub(r"-{2,}", "-", re.sub(r"[^a-z0-9-]", "-", descriptor.lower())).strip("-")
    if not slug:
        raise ValueError(f"Descriptor {descriptor!r} produces empty slug after sanitization")
    if identity is not None:
        slug = f"{slug[:80]}--{hashlib.sha256(identity.fork_id.encode('utf-8')).hexdigest()}"
    run_dir = parent.artifact_run_dir or run_directory(parent.target_dir / DAYDREAM_DIRNAME, parent.session_id)
    return sibling_document_path(run_dir, f"{slug}{DOCUMENT_SUFFIX}")


def _immutable_input_ref(immutable_input: object) -> JsonObject | None:
    """A compact root-digest reference for a fork's ``extra.immutable_input``."""
    if not isinstance(immutable_input, Mapping):
        return None
    if immutable_input.get("ref") == "root" and isinstance(immutable_input.get("envelope_sha256"), str):
        return dict(immutable_input)
    ref: JsonObject = {"ref": "root", "envelope_sha256": hashlib.sha256(
        canonical_json(immutable_input).encode("utf-8")).hexdigest()}
    if type(version := immutable_input.get("schema_version")) is int:
        ref["schema_version"] = version
    return ref


@asynccontextmanager
async def fork_scope(parent: EvidenceRecorder, descriptor: str,
                     dispatch: DispatchHandle | None = None) -> AsyncIterator[EvidenceRecorder]:
    """Bind a child recorder; fold only sealed, nonempty child evidence into the parent."""
    descriptor = _admitted(descriptor)
    identity = None if dispatch is None else dispatch.register_fork(parent, descriptor)
    if (registry := parent.registry) is None:
        raise RuntimeError("cannot enter a fork without an active parent recorder")
    # Producer provenance is root-only; forks inherit the rest of the run identity.
    child = EvidenceRecorder(path=_sibling_path(parent, descriptor, identity), run_flow=parent.run_flow,
                             target_dir=parent.target_dir, session_id=parent.session_id,
                             agent_model_name=parent.agent_model_name, artifact_run_dir=parent.artifact_run_dir,
                             identity={**{key: value for key, value in parent.identity.items() if key != "producer"},
                                       "immutable_input": _immutable_input_ref(parent.identity.get("immutable_input"))})
    child.parent, child.descriptor, child.registry = parent, descriptor, registry
    child.allow_configured_model_upgrade = parent.allow_configured_model_upgrade
    child.fork_id = "" if identity is None else identity.fork_id
    child.run_started_at = clock.now_iso()
    child.bind()
    registry.register(child)
    try:
        yield child
    except BaseException:
        child.aborted = True
        raise
    finally:
        try:
            child.run_ended_at = clock.now_iso()
            _close_fork(parent, child, dispatch)
        finally:
            registry.unregister(child)
            child.registry = None
            child.unbind()


def _close_fork(parent: EvidenceRecorder, child: EvidenceRecorder, dispatch: DispatchHandle | None) -> None:
    """A fork that failed to seal or produced no steps counts as a dispatch write failure and keeps no
    summary; the root ledger folds a completed fork's total once while the fork keeps its own share."""
    assert child.registry is not None
    try:
        child.write_final()
    except Exception as exc:  # noqa: BLE001 - recording must never crash a run
        child.registry.failed_documents.append(child.trajectory_id)
        ui.print_warning(_console, f"Sibling evidence write failed: {type(exc).__name__}: {exc}")
    else:
        if child.step_count:
            parent.usage.fold(child.usage)
            child.registry.completed[child.trajectory_id] = child.reference()
            parent.append_summary(child.fork_summary(DaydreamPhase.FIX.value if child.first_phase is None
                                                     else child.first_phase[1], child.run_ended_at))
            if dispatch is not None and child.fork_id:
                dispatch.completed[child.fork_id] = child
            return
        with suppress(OSError):  # a child that produced no steps keeps no document
            child.path.unlink()
    if dispatch is not None:
        dispatch.write_failures += 1

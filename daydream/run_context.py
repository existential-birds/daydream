"""Run-local interaction policy and active-backend lifecycle state."""

from __future__ import annotations

from contextlib import contextmanager, suppress
from contextvars import ContextVar
from dataclasses import dataclass
from threading import RLock
from typing import TYPE_CHECKING

from rich.text import Text

from daydream import config
from daydream.github_app import GitHubIdentity
from daydream.hooks import Hooks
from daydream.retry import OutageCircuit
from daydream.run_result import RunOutcome

if TYPE_CHECKING:
    from collections.abc import Callable, Iterable, Iterator

    from rich.console import Console

    from daydream.backends import Backend
    from daydream.evidence.models import DaydreamPhase
    from daydream.retry import CircuitEvent
    from daydream.review_result import FinalizedReview


@dataclass(frozen=True, kw_only=True)
class InteractionPolicy:
    assume: str | None = None
    interactive: bool = True
    quiet: bool = False
    log_mode: bool = False


# Signal handling needs a process-wide view across task-local run contexts: each
# registration maps an opaque token to its run token and backend, nothing else.
_registry_lock = RLock()
_active_registrations: dict[object, tuple[object, Backend]] = {}
_current_context: ContextVar[RunContext | None] = ContextVar("daydream_run_context", default=None)
_attempt_phase: ContextVar[DaydreamPhase | None] = ContextVar("daydream_attempt_phase", default=None)


class RunContext:
    """One run's immutable policy, hooks, active backends, shared retry-outage circuit and recorded outcome."""

    def __init__(
        self, policy: InteractionPolicy, *, github_identity: GitHubIdentity | None = None,
        review_result_handler: Callable[[FinalizedReview], None] | None = None,
        hooks: Hooks | None = None, outcome: RunOutcome | None = None,
    ) -> None:
        self.policy = policy
        self.hooks = hooks or Hooks()
        self.outcome = outcome or RunOutcome()
        self.github_identity = github_identity or GitHubIdentity("unknown")
        self.review_result_handler = review_result_handler
        self.outage_circuit = OutageCircuit(failure_threshold=config.RETRY_CIRCUIT_FAILURE_THRESHOLD,
                                            probe_interval_s=config.RETRY_CIRCUIT_PROBE_INTERVAL_S,
                                            observer=self._observe_circuit)
        self._run_token = object()
        self._used_backends: dict[int, Backend] = {}

    def confirm(self, question: str, *, safe_default: bool, console: Console, default: str = "n") -> bool:
        decision = resolve_gate(assume=self.policy.assume, interactive=self.policy.interactive,
                                safe_default=safe_default)
        if decision is not None:
            return decision
        with bind_run_context(self):
            return _prompt_user(console, question, default).strip().lower() in ("y", "yes")

    def choice(self, question: str, *, default: str, safe_default: str, console: Console) -> str:
        if not self.policy.interactive:
            return safe_default
        with bind_run_context(self):
            return _prompt_user(console, question, default)

    @contextmanager
    def backend_registration(self, backend: Backend) -> Iterator[None]:
        """Register one invocation and retain its backend for run-owned shutdown."""
        token = object()
        try:
            with _registry_lock:
                self._used_backends.setdefault(id(backend), backend)
                _active_registrations[token] = (self._run_token, backend)
            yield
        finally:
            with _registry_lock:
                _active_registrations.pop(token, None)

    def used_backends(self) -> tuple[Backend, ...]:
        """Run-owned backends, retained after attempt registrations unwind."""
        with _registry_lock:
            return tuple(self._used_backends.values())

    def active_backends(self) -> tuple[Backend, ...]:
        with _registry_lock:
            return _unique(backend for run, backend in _active_registrations.values() if run is self._run_token)

    def _observe_circuit(self, event: CircuitEvent) -> None:
        """Project a circuit transition onto local evidence and the active span; never affect retry decisions."""
        from daydream.evidence.lifecycle import TRACE_EVENT  # noqa: PLC0415 -- keep run startup light
        from daydream.evidence.models import DaydreamPhase  # noqa: PLC0415
        from daydream.evidence.recorder import get_current_recorder  # noqa: PLC0415
        metadata = event.metadata()
        phase = _attempt_phase.get()
        phase = phase if isinstance(phase, DaydreamPhase) else DaydreamPhase.REVIEW
        if (recorder := get_current_recorder()) is not None:
            with suppress(Exception):
                recorder.emit_phase_event(phase, "outage_circuit", scope_id=recorder.next_id("event"),
                                          metadata=metadata)
        if (record := TRACE_EVENT.get()) is not None:
            with suppress(Exception):
                record("daydream.outage_circuit",
                       {f"daydream.outage_circuit.{key}": value for key, value in metadata.items()})


def current_run_context() -> RunContext | None:
    return _current_context.get()


def resolve_run_context() -> RunContext:
    """The bound context, or a fresh standalone context when none is bound."""
    return current_run_context() or RunContext(InteractionPolicy())


@contextmanager
def bind_run_context(context: RunContext) -> Iterator[RunContext]:
    token = _current_context.set(context)
    try:
        yield context
    finally:
        _current_context.reset(token)


@contextmanager
def bind_attempt_phase(phase: DaydreamPhase) -> Iterator[None]:
    """Name the attempt phase for host events emitted while it runs."""
    token = _attempt_phase.set(phase)
    try:
        yield
    finally:
        _attempt_phase.reset(token)


def active_backends() -> tuple[Backend, ...]:
    """A process-wide snapshot of unique active backend identities."""
    with _registry_lock:
        return _unique(backend for _run, backend in _active_registrations.values())


def _unique(backends: Iterable[Backend]) -> tuple[Backend, ...]:
    """Deduplicate by identity in first-registration order (backends may be unhashable or compare equal)."""
    return tuple({id(backend): backend for backend in backends}.values())


def resolve_gate(*, assume: str | None, interactive: bool, safe_default: bool) -> bool | None:
    """Resolve a yes/no gate without I/O; ``None`` means ask."""
    return assume == "yes" if assume is not None else None if interactive else safe_default


def _prompt_user(console: Console, message: str, default: str) -> str:
    """Read stdin without policy lookup; use the default for empty input or EOF."""
    console.print(Text.assemble((f"▶ {message}", "cyan"), (f" [{default}]" if default else "", "dim"), (": ", "cyan")),
                  end="")
    try:
        return input() or default
    except EOFError:
        console.print(Text(f"[prompt] stdin closed (EOF) — using default: {default!r}", style="yellow"))
        return default

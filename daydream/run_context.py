"""Run-local interaction policy and active-backend lifecycle state."""

from __future__ import annotations

from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass
from threading import RLock
from typing import TYPE_CHECKING

from rich.text import Text

from daydream import config
from daydream.github_app import GitHubIdentity
from daydream.hooks import Hooks
from daydream.outage_circuit import OutageCircuit

if TYPE_CHECKING:
    from collections.abc import Callable, Iterable, Iterator

    from rich.console import Console

    from daydream.backends import Backend
    from daydream.review_result import FinalizedReview


@dataclass(frozen=True, kw_only=True)
class InteractionPolicy:
    """Immutable interaction and presentation choices for one run."""

    assume: str | None = None
    interactive: bool = True
    quiet: bool = False
    log_mode: bool = False


# Signal handling needs a process-wide view across task-local run contexts: each
# registration maps an opaque token to its run token and backend, nothing else.
_registry_lock = RLock()
_active_registrations: dict[object, tuple[object, Backend]] = {}
_current_context: ContextVar[RunContext | None] = ContextVar("daydream_run_context", default=None)


class RunContext:
    """Own the immutable policy, hooks, active backends, and outage circuit for one run.

    Concurrent invocations bound to one context share its retry-outage circuit.
    """

    def __init__(
        self, policy: InteractionPolicy, *, github_identity: GitHubIdentity | None = None,
        review_result_handler: Callable[[FinalizedReview], None] | None = None,
        hooks: Hooks | None = None,
    ) -> None:
        self.policy = policy
        self.hooks = hooks or Hooks()
        self.github_identity = github_identity or GitHubIdentity("unknown")
        self.review_result_handler = review_result_handler
        self.outage_circuit = OutageCircuit(failure_threshold=config.RETRY_CIRCUIT_FAILURE_THRESHOLD,
                                            probe_interval_s=config.RETRY_CIRCUIT_PROBE_INTERVAL_S)
        self._run_token = object()
        self._used_backends: dict[int, Backend] = {}

    def confirm(self, question: str, *, safe_default: bool, console: Console, default: str = "n") -> bool:
        """Resolve a yes/no gate and prompt only when policy permits it."""
        decision = resolve_gate(assume=self.policy.assume, interactive=self.policy.interactive,
                                safe_default=safe_default)
        if decision is not None:
            return decision
        with bind_run_context(self):
            return _prompt_user(console, question, default).strip().lower() in ("y", "yes")

    def choice(self, question: str, *, default: str, safe_default: str, console: Console) -> str:
        """Resolve a menu or free-form choice through this run's policy."""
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
        """Return run-owned backends after attempt registrations have unwound."""
        with _registry_lock:
            return tuple(self._used_backends.values())

    def active_backends(self) -> tuple[Backend, ...]:
        """Return the unique backend identities active in this run."""
        with _registry_lock:
            return _unique(backend for run, backend in _active_registrations.values() if run is self._run_token)


def current_run_context() -> RunContext | None:
    """Return the context bound to this task, if any."""
    return _current_context.get()


def resolve_run_context() -> RunContext:
    """Return the bound context, or a fresh standalone context when none is bound."""
    return current_run_context() or RunContext(InteractionPolicy())


@contextmanager
def bind_run_context(context: RunContext) -> Iterator[RunContext]:
    """Bind a context for the current task and restore the prior binding."""
    token = _current_context.set(context)
    try:
        yield context
    finally:
        _current_context.reset(token)


def active_backends() -> tuple[Backend, ...]:
    """Return a process-wide snapshot of unique active backend identities."""
    with _registry_lock:
        return _unique(backend for _run, backend in _active_registrations.values())


def _unique(backends: Iterable[Backend]) -> tuple[Backend, ...]:
    """Deduplicate by object identity, keeping first-registration order."""
    return tuple({id(backend): backend for backend in backends}.values())


def resolve_gate(*, assume: str | None, interactive: bool, safe_default: bool) -> bool | None:
    """Resolve a yes/no interaction gate without performing I/O."""
    if assume is not None:
        return assume == "yes"
    return None if interactive else safe_default


def _prompt_user(console: Console, message: str, default: str) -> str:
    """Read stdin without policy lookup; use the default for empty input or EOF."""
    prompt = Text(f"▶ {message}", style="cyan")
    if default:
        prompt.append(f" [{default}]", style="dim")
    prompt.append(": ", style="cyan")
    console.print(prompt, end="")
    try:
        return input() or default
    except EOFError:
        console.print(Text(f"[prompt] stdin closed (EOF) — using default: {default!r}", style="yellow"))
        return default

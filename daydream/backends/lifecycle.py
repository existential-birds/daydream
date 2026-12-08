"""Bounded host observations for one backend attempt, independent of streamed output.

The runner owns the absolute deadline and freezes the collector synchronously before
recorder/span finalization. Times are seconds since dispatch on Daydream's monotonic
clock; no native payload or identifier is accepted. Observing activity never changes
timeout or retry decisions.
"""

from __future__ import annotations

from contextvars import ContextVar, Token
from dataclasses import asdict, dataclass, replace
from typing import Literal, TypedDict

from daydream import clock

LifecycleStage = Literal["preterminal_stream", "terminal_drain", "process_reap", "cleanup"]


class ProgressFacts(TypedDict):
    idle_s: float | None
    active_tools: int


@dataclass(frozen=True)
class AttemptLifecycle:
    """Closed, content-free attempt evidence; absent observations remain None."""

    attempt: int
    backend: str = ""
    elapsed_s: float = 0.0
    lines: int = 0
    last_progress_s: float | None = None
    active_tools: int = 0
    terminal_s: float | None = None
    stdout_eof: bool = False
    returncode: int | None = None
    expired: LifecycleStage | None = None

    def progress_facts(self) -> ProgressFacts:
        """Whether native output was still arriving when the attempt stopped."""
        idle = None if self.last_progress_s is None else round(max(0.0, self.elapsed_s - self.last_progress_s), 3)
        return {"idle_s": idle, "active_tools": self.active_tools}

    def to_dict(self) -> dict[str, str | bool | int | float | None]:
        """Serialize this fixed schema, including missing observations."""
        return asdict(self)


class LifecycleCollector:
    """Accumulate one attempt's scalar evidence until an idempotent freeze."""

    def __init__(self, *, attempt: int, started_at: float) -> None:
        self._started_at = started_at
        self._snapshot = AttemptLifecycle(attempt=attempt)
        self._active = self._finalized = False

    def bind(self) -> Token[LifecycleCollector | None]:
        """Bind this attempt only; concurrent invocations inherit separate collectors."""
        return _CURRENT.set(self)

    @staticmethod
    def reset(token: Token[LifecycleCollector | None]) -> None:
        _CURRENT.reset(token)

    def _elapsed(self) -> float:
        return max(0.0, clock.monotonic() - self._started_at)

    def _update(self, **values: float | int | bool | str | None) -> None:
        if not self._finalized:
            self._snapshot = replace(self._snapshot, **values)  # type: ignore[arg-type]

    def activate(self, backend: str) -> None:
        self._active = True
        self._update(backend=backend)

    def line(self) -> None:
        self._update(lines=self._snapshot.lines + 1, last_progress_s=self._elapsed())

    def active_tools(self, count: int) -> None:
        self._update(active_tools=max(0, count), last_progress_s=self._elapsed())

    def terminal(self) -> None:
        if self._snapshot.terminal_s is None:
            self._update(terminal_s=self._elapsed())

    def eof(self) -> None:
        self._update(stdout_eof=True)

    def exited(self, returncode: int) -> None:
        if self._snapshot.returncode is None:
            self._update(returncode=returncode)

    def expiry(self, stage: LifecycleStage) -> None:
        self._update(expired=self._snapshot.expired or stage)

    def snapshot(self) -> AttemptLifecycle | None:
        """Current facts without freezing the attempt; None when no adapter activated it."""
        if not self._active:
            return None
        return self._snapshot if self._finalized else replace(self._snapshot, elapsed_s=self._elapsed())

    def finalize(self) -> AttemptLifecycle | None:
        """Freeze without awaiting or yielding, including on cancellation/GeneratorExit."""
        snapshot = self.snapshot()
        if snapshot is not None:
            self._snapshot, self._finalized = snapshot, True
        return snapshot


_CURRENT: ContextVar[LifecycleCollector | None] = ContextVar("backend_lifecycle", default=None)


def current_lifecycle() -> LifecycleCollector | None:
    """The runner-owned collector, if executing inside an attempt."""
    return _CURRENT.get()

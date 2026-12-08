"""Deterministic time doubles: a fake ``daydream.clock``, cancel scopes, timestamps and event waits."""

from __future__ import annotations

import contextlib
import itertools
from dataclasses import dataclass, field
from datetime import UTC, datetime, timedelta
from typing import TYPE_CHECKING

import anyio

from daydream import clock

if TYPE_CHECKING:
    from collections.abc import Callable, Iterator

    import pytest



@dataclass
class FakeClock:
    """A monotonic clock moved only by :meth:`advance`; never sleeps."""

    monotonic_value: float = 0.0

    def install(self, monkeypatch: pytest.MonkeyPatch) -> FakeClock:
        monkeypatch.setattr(clock, "monotonic", self.monotonic)
        return self

    def monotonic(self) -> float:
        return self.monotonic_value

    def advance(self, seconds: float) -> None:
        self.monotonic_value += seconds


@dataclass
class ControlledCancelScopes:
    """Controllable ``anyio.fail_after`` / ``anyio.move_on_after`` double with no wall timer."""

    delays: list[float | None] = field(default_factory=list)
    scopes: list[anyio.CancelScope] = field(default_factory=list)

    @contextlib.contextmanager
    def fail_after(self, delay: float | None, *, shield: bool = False) -> Iterator[anyio.CancelScope]:
        with self.move_on_after(delay, shield=shield) as scope:
            yield scope
        if scope.cancelled_caught:
            raise TimeoutError

    def move_on_after(self, delay: float | None, *, shield: bool = False) -> anyio.CancelScope:
        self.delays.append(delay)
        self.scopes.append(scope := anyio.CancelScope(shield=shield))
        return scope


def sequential_iso_clock() -> Callable[[], str]:
    """A strictly increasing ISO-8601 UTC timestamp generator."""
    base, ticks = datetime(2026, 1, 1, tzinfo=UTC), itertools.count(1)
    return lambda: (base + timedelta(seconds=next(ticks))).isoformat().replace("+00:00", "Z")


def patch_retry_sleep(monkeypatch: pytest.MonkeyPatch, clock: FakeClock) -> list[float]:
    """Make retry backoff record each delay and advance *clock* instead of sleeping."""
    delays: list[float] = []

    async def _sleeper(delay: float) -> None:
        delays.append(delay)
        clock.advance(delay)

    monkeypatch.setattr("daydream.agent_attempt.anyio.sleep", _sleeper)
    return delays

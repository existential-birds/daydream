"""Fake monotonic clock test double for the ``daydream.clock`` seam.

:class:`FakeClock` replaces ``daydream.clock.monotonic`` with a value the test
controls via :meth:`advance`, so deadline/budget tests observe expiry
deterministically without sleeping.
"""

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
    """A controllable monotonic clock; never sleeps."""

    monotonic_value: float = 0.0

    def install(self, monkeypatch: pytest.MonkeyPatch) -> FakeClock:
        """Patch ``daydream.clock.monotonic`` to this clock; return ``self``."""
        monkeypatch.setattr(clock, "monotonic", self.monotonic)
        return self

    def monotonic(self) -> float:
        """Current fake time in seconds."""
        return self.monotonic_value

    def advance(self, seconds: float) -> None:
        """Move the clock forward by ``seconds``."""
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
        scope = anyio.CancelScope(shield=shield)
        self.scopes.append(scope)
        return scope


def sequential_iso_clock() -> Callable[[], str]:
    """Return a deterministic strictly-increasing ISO-8601 UTC timestamp generator."""
    base = datetime(2026, 1, 1, tzinfo=UTC)
    ticks = itertools.count(1)
    return lambda: (base + timedelta(seconds=next(ticks))).isoformat().replace("+00:00", "Z")


def patch_retry_sleep(monkeypatch: pytest.MonkeyPatch, clock: FakeClock) -> list[float]:
    """Replace the retry backoff sleep with a recording, clock-advancing stub.

    Patches ``daydream.agent_attempt.anyio.sleep`` so a retry ladder consumes injected
    time instead of wall time: each call appends the delay to the returned list
    and advances *clock* by the same amount. The list is the assertion seam for
    deterministic backoff tests.
    """
    delays: list[float] = []

    async def _sleeper(delay: float) -> None:
        delays.append(delay)
        clock.advance(delay)

    monkeypatch.setattr("daydream.agent_attempt.anyio.sleep", _sleeper)
    return delays

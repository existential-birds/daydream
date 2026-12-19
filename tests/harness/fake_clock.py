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
class FakeClock:
    def __init__(self, monotonic_value: float = 0.0) -> None: self.monotonic_value = monotonic_value
    def install(self, monkeypatch: pytest.MonkeyPatch) -> FakeClock:
        monkeypatch.setattr(clock, "monotonic", self.monotonic)
        return self
    def monotonic(self) -> float: return self.monotonic_value
    def advance(self, seconds: float) -> None: self.monotonic_value += seconds
@dataclass
class ControlledCancelScopes:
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
    base, ticks = datetime(2026, 1, 1, tzinfo=UTC), itertools.count(1)
    return lambda: (base + timedelta(seconds=next(ticks))).isoformat().replace("+00:00", "Z")
def patch_retry_sleep(monkeypatch: pytest.MonkeyPatch, clock: FakeClock) -> list[float]:
    delays: list[float] = []
    async def _sleeper(delay: float) -> None:
        delays.append(delay)
        clock.advance(delay)
    monkeypatch.setattr("daydream.agent_attempt.anyio.sleep", _sleeper)
    return delays

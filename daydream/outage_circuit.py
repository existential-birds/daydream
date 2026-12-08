"""Coordinate retries across a run after consecutive retryable failures.

First attempts remain unrestricted. The circuit opens at its threshold and
later admits one half-open probe. Callers supply the clock; an RLock guards
shared state across concurrent invocations."""

from __future__ import annotations

from dataclasses import dataclass
from threading import RLock
from typing import assert_never


@dataclass(frozen=True)
class Closed:
    """Retries are admitted; ``failures`` counts consecutive retryable failures."""

    failures: int = 0


@dataclass(frozen=True)
class Open:
    """Retries wait until the probe interval after ``opened_at`` has elapsed."""

    opened_at: float


@dataclass(frozen=True)
class HalfOpen:
    """One probe retry is in flight; others are refused until it resolves."""


type CircuitState = Closed | Open | HalfOpen


@dataclass(frozen=True)
class CircuitAdmission:
    """The retry decision for one failure, plus the state it was made in."""

    allowed: bool
    state: CircuitState


class OutageCircuit:
    """Closed admits retries; open waits for the probe interval; half-open admits
    one probe. Only retries consult this circuit, so stale state cannot block
    a healthy first attempt."""

    def __init__(self, *, failure_threshold: int, probe_interval_s: float) -> None:
        self._failure_threshold = failure_threshold
        self._probe_interval_s = probe_interval_s
        self._lock = RLock()
        self._state: CircuitState = Closed()

    def record_failure(self, now: float) -> bool:
        """Count a retryable failure. Return True when it opens or reopens the circuit,
        allowing that caller's already-admitted retry to finish."""
        with self._lock:
            match self._state:
                case Closed(failures) if failures + 1 < self._failure_threshold:
                    self._state = Closed(failures + 1)
                    return False
                case Closed() | HalfOpen():
                    # A failed probe re-opens the circuit for a full interval.
                    self._state = Open(now)
                    return True
                case Open():
                    return False
                case unreachable:
                    assert_never(unreachable)

    def record_success(self) -> None:
        """Close the circuit and clear the consecutive-failure count."""
        with self._lock:
            self._state = Closed()

    def admit_retry(self, now: float) -> CircuitAdmission:
        """Decide whether a retry may dispatch, transitioning as needed."""
        with self._lock:
            match self._state:
                case Closed():
                    return CircuitAdmission(allowed=True, state=self._state)
                case Open(opened_at) if now >= opened_at + self._probe_interval_s:
                    self._state = HalfOpen()
                    return CircuitAdmission(allowed=True, state=self._state)
                case Open() | HalfOpen():
                    return CircuitAdmission(allowed=False, state=self._state)
                case unreachable:
                    assert_never(unreachable)

    def state(self) -> CircuitState:
        """Return the observed state without transitioning it."""
        with self._lock:
            return self._state

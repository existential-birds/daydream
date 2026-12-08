"""Coordinate retries across a run after consecutive retryable failures.

Only retries consult the circuit, so stale state never blocks a healthy first attempt.
It opens at its threshold and later admits one half-open probe; callers supply the
clock and an RLock guards state shared by concurrent invocations."""

from __future__ import annotations

from dataclasses import dataclass
from threading import RLock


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


class OutageCircuit:
    """The run's shared retry circuit."""

    def __init__(self, *, failure_threshold: int, probe_interval_s: float) -> None:
        self._failure_threshold = failure_threshold
        self._probe_interval_s = probe_interval_s
        self._lock = RLock()
        self._state: CircuitState = Closed()

    def record_failure(self, now: float) -> bool:
        """Count a retryable failure; True when it opens or reopens the circuit (that caller's retry proceeds)."""
        with self._lock:
            match self._state:
                case Closed(failures) if failures + 1 < self._failure_threshold:
                    self._state = Closed(failures + 1)
                case Open():
                    pass
                case _:  # a threshold failure, or a failed probe, opens the circuit for a full interval
                    self._state = Open(now)
                    return True
            return False

    def record_success(self) -> None:
        """Close the circuit and clear the consecutive-failure count."""
        with self._lock:
            self._state = Closed()

    def admit_retry(self, now: float) -> tuple[bool, CircuitState]:
        """Whether a retry may dispatch, and the state the decision was made in."""
        with self._lock:
            state = self._state
            if isinstance(state, Open) and now >= state.opened_at + self._probe_interval_s:
                self._state = state = HalfOpen()
                return True, state
            return isinstance(state, Closed), state

    def state(self) -> CircuitState:
        """Return the observed state without transitioning it."""
        with self._lock:
            return self._state

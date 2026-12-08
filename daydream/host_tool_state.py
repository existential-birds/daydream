"""The authority state of one host-tool binding and its pure transitions.

A binding is ``Closed`` between attempts, ``Open`` while an attempt serves it,
``Accepting`` while its one acceptance callback runs, then ``Accepted`` or ``Failed``
for good. A revocation that arrives during the callback is kept on ``Accepting``.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any


@dataclass(frozen=True)
class Open:
    """Authority is open for the current native attempt."""


@dataclass(frozen=True)
class Closed:
    """No authority: between attempts, or permanently revoked when ``final``."""

    final: bool = False


@dataclass(frozen=True)
class Accepting:
    """The acceptance callback is running; an unexpected failure prohibits replay."""

    revoked: Closed | None = None


@dataclass(frozen=True)
class Accepted:
    """One terminal submission was accepted; authority is closed for good."""

    result: dict[str, Any]
    identity: tuple[str, str]


@dataclass(frozen=True)
class Failed[E: Exception]:
    """The first terminal host condition; ``accepted`` is kept when it followed acceptance."""

    error: E
    accepting: bool = False
    accepted: Accepted | None = None


type BindingState[E: Exception] = Open | Accepting | Accepted | Failed[E] | Closed


def acceptance(state: BindingState[Any]) -> Accepted | None:
    return state if isinstance(state, Accepted) else state.accepted if isinstance(state, Failed) else None


def possibly_accepted(state: BindingState[Any]) -> bool:
    """Unexpected callback failures cannot authorize replay of a mutation."""
    return isinstance(state, Accepting | Accepted) or (isinstance(state, Failed) and (
        state.accepting or state.accepted is not None))


def authority_open(state: BindingState[Any]) -> bool:
    return isinstance(state, Open) or (isinstance(state, Accepting) and state.revoked is None)


def permanently_closed(state: BindingState[Any]) -> bool:
    return isinstance(state, Accepted | Failed) or (isinstance(state, Closed) and state.final)


def failed[E: Exception](state: BindingState[E], error: E) -> Failed[E]:
    """The first terminal condition wins."""
    if isinstance(state, Failed):
        return state
    return Failed(error, accepting=isinstance(state, Accepting), accepted=acceptance(state))


def revoked[E: Exception](state: BindingState[E], closed: Closed) -> BindingState[E]:
    """Close open authority; a final closure also makes an attempt's closure permanent."""
    if isinstance(state, Open) or (isinstance(state, Closed) and closed.final):
        return closed
    if isinstance(state, Accepting) and (state.revoked is None or closed.final):
        return Accepting(revoked=closed)
    return state


def refused[E: Exception](state: BindingState[E]) -> BindingState[E]:
    """A refused acceptance reopens authority unless the callback's run revoked it."""
    if isinstance(state, Accepting):
        return Open() if state.revoked is None else state.revoked
    return state

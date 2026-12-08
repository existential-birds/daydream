"""Run-owned native process settings parsed once from one complete environment."""

from __future__ import annotations

import logging
import math
from dataclasses import dataclass, field
from pathlib import Path
from types import MappingProxyType
from typing import TYPE_CHECKING

from daydream.retry import RetryPolicy, retry_policy_from_environment

if TYPE_CHECKING:
    from collections.abc import Mapping

logger = logging.getLogger(__name__)

# Idle windows reset on each complete stdout line; zero disables detection.
DEFAULT_STREAM_IDLE_TIMEOUT_S = 2700.0  # Pi's active-tool window and the generic CLI default
DEFAULT_CODEX_STREAM_IDLE_TIMEOUT_S = 600.0
DEFAULT_PI_RESPONSE_IDLE_TIMEOUT_S = 600.0
STREAM_IDLE_TIMEOUT_ENV = "DAYDREAM_STREAM_IDLE_TIMEOUT_S"


def _parsed_float(environment: Mapping[str, str], name: str, default: float) -> float:
    """A finite nonnegative value, or *default* with a warning; blank means absent."""
    raw = environment.get(name)
    if not raw:
        return default
    try:
        value = float(raw)
    except ValueError:
        value = -1.0
    if not math.isfinite(value) or value < 0:
        logger.warning("%s=%r is not a finite nonnegative number; using default %g", name, raw, default)
        return default
    return value


def fanout_concurrency_from_environment(environment: Mapping[str, str], default: int) -> int:
    """Read the positive endpoint concurrency hint; warn and use *default* if malformed."""
    raw = environment.get("DAYDREAM_FANOUT_CONCURRENCY")
    if raw is None or not raw.strip():  # blank means absent, as for the float settings
        return default
    if not raw.strip().isdigit() or int(raw) == 0:
        logger.warning("DAYDREAM_FANOUT_CONCURRENCY must be positive; using default %d", default)
        return default
    return int(raw)


def _idle(value: float) -> float | None:
    return None if value == 0 else value


@dataclass(frozen=True)
class CommonSettings:
    """Claude and plugin adapters take no adapter-specific settings."""


@dataclass(frozen=True)
class CodexSettings:
    """Codex lifecycle allowances after public completion; a policy, not a native bound.

    Codex 0.162.1 can await two sequential 45s native shutdown fallbacks after public
    completion, so the drain keeps 5s of host headroom (docs/observability.md).
    """

    terminal_drain_timeout_s: float = 95.0
    process_reap_timeout_s: float = 5.0
    cleanup_timeout_s: float = 10.0

    def __post_init__(self) -> None:
        for allowance in (self.terminal_drain_timeout_s, self.process_reap_timeout_s, self.cleanup_timeout_s):
            if type(allowance) not in {int, float} or not math.isfinite(allowance) or allowance <= 0:
                raise ValueError("Codex lifecycle allowances must be finite and positive")


@dataclass(frozen=True)
class PiSettings:
    """Pi's native provider selection, response idle window and hosted read-only policy."""

    provider: str | None = None
    thinking: str | None = None
    agent_dir: Path | None = None
    response_idle_timeout_s: float | None = DEFAULT_PI_RESPONSE_IDLE_TIMEOUT_S
    hosted_read_only: bool = False


type BackendSettings = CommonSettings | CodexSettings | PiSettings


@dataclass(frozen=True)
class BackendExecutionInput:
    """Run-owned native process settings for one backend kind.

    The complete environment is copied into an immutable private mapping; native
    transports receive a fresh mutable copy for each invocation.
    """

    _environment: Mapping[str, str] = field(repr=False, compare=False)
    retry_policy: RetryPolicy
    fanout_concurrency: int
    stream_idle_timeout_s: float | None
    settings: BackendSettings = CommonSettings()

    def __post_init__(self) -> None:
        object.__setattr__(self, "_environment", MappingProxyType(dict(self._environment)))

    @classmethod
    def from_environment(cls, environment: Mapping[str, str], *, backend: str) -> BackendExecutionInput:
        """Parse one complete environment without consulting process globals."""
        copied = dict(environment)
        idle = _parsed_float(copied, STREAM_IDLE_TIMEOUT_ENV, DEFAULT_CODEX_STREAM_IDLE_TIMEOUT_S
                             if backend == "codex" else DEFAULT_STREAM_IDLE_TIMEOUT_S)
        settings: BackendSettings = CommonSettings()
        if backend == "codex":
            settings = CodexSettings()
        elif backend == "pi":
            home, agent_dir = copied.get("HOME"), copied.get("PI_CODING_AGENT_DIR")
            settings = PiSettings(
                provider=copied.get("PI_PROVIDER") or None, thinking=copied.get("PI_THINKING") or None,
                agent_dir=Path(agent_dir) if agent_dir else Path(home) / ".pi" / "agent" if home else None,
                response_idle_timeout_s=_idle(_parsed_float(copied, STREAM_IDLE_TIMEOUT_ENV,
                                                            DEFAULT_PI_RESPONSE_IDLE_TIMEOUT_S)))
        # Subscription-quota adapters register their own lower hint through the same variable.
        default_fanout = {"pi": 10, "antigravity": 2}.get(backend, 8)
        return cls(copied, retry_policy_from_environment(copied, backend=backend),
                   fanout_concurrency_from_environment(copied, default_fanout), _idle(idle), settings)

    def child_environment(self) -> dict[str, str]:
        """Return a fresh complete environment for one native transport."""
        return dict(self._environment)

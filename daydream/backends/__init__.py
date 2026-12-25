"""Backend protocol, typed requests, normalized events, settings and construction.

Events carry host UTC timestamps at yield time. ``UsageEvent`` carries one turn's usage
or the invocation's authoritative total; ``TurnEndEvent`` closes a recorder step. A
terminal ``ResultEvent`` may precede an exception, so it does not imply success.

This package imports no native adapter. Runs load the adapters they can select through
``load_adapters``, so a broken SDK fails before any work; ``create_backend`` loads only
the selected adapter. Claude, Codex and Pi are built in; other adapters register a
``daydream.backends`` entry point. tests/test_backend_lifecycle.py proves the module graph.
"""

from __future__ import annotations

import importlib
import logging
import math
import os
from collections.abc import AsyncIterator, Iterable
from dataclasses import dataclass, field
from enum import StrEnum
from importlib.metadata import entry_points
from pathlib import Path
from types import MappingProxyType
from typing import TYPE_CHECKING, Literal, Protocol, TypedDict, Unpack

from daydream.clock import now_iso
from daydream.retry import RetryPolicy, retry_policy_from_environment

if TYPE_CHECKING:
    from collections.abc import Mapping

    from pydantic import JsonValue

    from daydream.host_tool_state import JsonObject
    from daydream.host_tools import HostToolBinding

_BUILTIN_ADAPTERS = MappingProxyType({
    "claude": "daydream.backends.claude:ClaudeBackend",
    "codex": "daydream.backends.codex:CodexBackend",
    "pi": "daydream.backends.pi:PiBackend",
})
ENTRY_POINT_GROUP = "daydream.backends"
_logger = logging.getLogger(__name__)
# Idle windows reset on each complete stdout line; zero disables detection.
STREAM_IDLE_TIMEOUT_ENV = "DAYDREAM_STREAM_IDLE_TIMEOUT_S"
_PI_RESPONSE_IDLE_S = 600.0


class InputTransport(StrEnum):
    """How sanctioned host-written phase inputs reach a backend's model (resolved in prompt_budget)."""
    EXACT_PATHS = "exact_paths"  # the model reads the named host files
    DIFF_REFERENCE = "diff_reference"  # exact paths; the durable diff stays a host path pointer
    INLINE_WHEN_READ_ONLY = "inline_when_read_only"  # read-only turns run in a disposable clone
    INLINE = "inline"  # strict audit-root confinement admits no host paths


AuditIsolationReason = Literal["unsupported_backend", "missing_capability", "wrong_root"]


class AuditIsolationError(RuntimeError):
    """A backend cannot satisfy the requested improve audit boundary."""

    def __init__(self, backend_name: str, reason: AuditIsolationReason, *, phase: str | None = None) -> None:
        super().__init__(f"{backend_name}: {reason}")
        self.backend_name, self.reason, self.phase = backend_name, reason, phase


def _env_float(environment: Mapping[str, str], name: str, default: float) -> float:
    """A finite nonnegative value, or *default* with a warning; blank means absent."""
    raw = environment.get(name)
    try:
        value = float(raw or default)
    except ValueError:
        value = -1.0
    if not math.isfinite(value) or value < 0:
        _logger.warning("%s=%r is not a finite nonnegative number; using default %g", name, raw, default)
        return default
    return value


def fanout_concurrency_override(environment: Mapping[str, str]) -> int | None:
    """Parse an explicit positive ``DAYDREAM_FANOUT_CONCURRENCY`` override, or None when unset/invalid."""
    raw = environment.get("DAYDREAM_FANOUT_CONCURRENCY", "").strip()
    if not raw:
        return None
    if not raw.isdigit() or int(raw) == 0:
        _logger.warning("DAYDREAM_FANOUT_CONCURRENCY must be positive; ignoring %r", raw)
        return None
    return int(raw)


@dataclass(frozen=True)
class CommonSettings:
    """Claude and plugin adapters take no adapter-specific settings."""


@dataclass(frozen=True)
class CodexSettings:
    """Codex lifecycle allowances after public completion; a policy, not a native bound.

    Codex 0.162.1 can await two sequential 45s native shutdown fallbacks after public completion,
    so the drain keeps 5s of host headroom (docs/observability.md)."""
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
    response_idle_timeout_s: float | None = _PI_RESPONSE_IDLE_S
    hosted_read_only: bool = False


type BackendSettings = CommonSettings | CodexSettings | PiSettings


def _pi_settings(environment: Mapping[str, str]) -> PiSettings:
    home, agent_dir = environment.get("HOME"), environment.get("PI_CODING_AGENT_DIR")
    idle = _env_float(environment, STREAM_IDLE_TIMEOUT_ENV, _PI_RESPONSE_IDLE_S)
    return PiSettings(provider=environment.get("PI_PROVIDER") or None, thinking=environment.get("PI_THINKING") or None,
                      agent_dir=Path(agent_dir) if agent_dir else Path(home) / ".pi" / "agent" if home else None,
                      response_idle_timeout_s=idle or None)


@dataclass(frozen=True)
class BackendExecutionInput:
    """Run-owned native process settings for one backend kind, parsed once from one complete environment.

    The environment is copied into an immutable private mapping; each transport gets a fresh copy."""
    _environment: Mapping[str, str] = field(repr=False, compare=False)
    retry_policy: RetryPolicy
    fanout_concurrency: int
    stream_idle_timeout_s: float | None
    settings: BackendSettings = CommonSettings()
    fanout_override: int | None = None

    def __post_init__(self) -> None:
        object.__setattr__(self, "_environment", MappingProxyType(dict(self._environment)))

    @classmethod
    def from_environment(cls, environment: Mapping[str, str], *, backend: str) -> BackendExecutionInput:
        """Parse one complete environment without consulting process globals."""
        copied = dict(environment)
        # 2700s is Pi's active-tool window and the generic CLI default.
        idle = _env_float(copied, STREAM_IDLE_TIMEOUT_ENV, 600.0 if backend == "codex" else 2700.0)
        settings: BackendSettings = (CodexSettings() if backend == "codex" else _pi_settings(copied)
                                     if backend == "pi" else CommonSettings())
        # Subscription-quota adapters register their own lower hint through the same variable.
        override = fanout_concurrency_override(copied)
        default_fanout = {"pi": 10, "antigravity": 2}.get(backend, 8)
        fanout = default_fanout if override is None else override
        return cls(copied, retry_policy_from_environment(copied, backend=backend), fanout, idle or None, settings,
                   override)

    def child_environment(self) -> dict[str, str]:
        return dict(self._environment)


_DEFAULT_RETRY = RetryPolicy(attempts=20, base_delay_s=2.0, max_delay_s=120.0)


@dataclass(frozen=True)
class BackendCapabilities:
    """What one constructed backend accepts beyond the common request.

    ``review_instructions``: system instructions without host tools. ``search_guidance``:
    read-only guidance for a profile without a shell (None uses the shared shell guidance).
    ``captured_source_reads``: stock tools read a captured review's original source.
    ``audit_root``: tool-layer confinement to one exact Improve snapshot, not an OS sandbox."""
    host_tools: bool = False
    review_instructions: bool = False
    search_guidance: str | None = None
    captured_source_reads: bool = False
    concise_fix_prompts: bool = False
    fanout_concurrency: int = 4
    retry: RetryPolicy = _DEFAULT_RETRY
    audit_root: Path | None = None


@dataclass(frozen=True)
class ContinuationToken:
    """Opaque token for multi-turn interactions."""
    backend: str
    data: JsonObject


@dataclass(frozen=True)
class TextOutput:
    """Free assistant text."""


@dataclass(frozen=True)
class JsonOutput:
    """One JSON result from native structured output or final text; ``validate=False`` validates downstream."""
    schema: JsonObject
    validate: bool = True


@dataclass(frozen=True)
class HostToolOutput:
    """The host-accepted ``structured_output`` submission is the only result; prose never becomes it."""
    schema: JsonObject
    binding: HostToolBinding


type OutputMode = TextOutput | JsonOutput | HostToolOutput


@dataclass(frozen=True)
class AgentRequest:
    """One backend invocation.

    ``read_only`` selects a non-mutating tool profile; ``persist_session=False`` requests no
    resumable session. ``instructions`` are system instructions, served only with host tools or
    by backends declaring ``review_instructions``. ``deadline`` (absolute monotonic) and
    ``tool_call_budget`` state allowances the host enforces anyway."""
    prompt: str
    output: OutputMode = TextOutput()
    continuation: ContinuationToken | None = None
    read_only: bool = False
    persist_session: bool = True
    instructions: str | None = None
    deadline: float | None = None
    tool_call_budget: int | None = None

    @property
    def schema(self) -> JsonObject | None:
        return None if isinstance(self.output, TextOutput) else self.output.schema

    @property
    def host_tools(self) -> HostToolBinding | None:
        return self.output.binding if isinstance(self.output, HostToolOutput) else None


@dataclass(frozen=True)
class RequestControls:
    """Effective request controls recorded as evidence; None means absent, never inferred."""
    backend: str
    read_only: bool | None = None
    persist_session: bool | None = None
    resumed: bool | None = None
    tool_count: int | None = None
    native_schema: bool | None = None
    host_tools: bool | None = None
    isolation: Literal["clone", "audit_root", "run_directory"] | None = None


@dataclass
class RequestEvent:
    """Effective request after adapter transformations. Tools are ordered, [] for none, None if unavailable."""
    prompt: str
    controls: RequestControls
    system_prompt: str | None = None
    model_name: str | None = None
    provider_name: str | None = None
    session_id: str | None = None
    reasoning_effort: str | None = None
    output_schema: JsonObject | None = None
    tools: list[JsonObject] | None = None
    timestamp: str = field(default_factory=now_iso)


@dataclass
class TextEvent:
    text: str
    timestamp: str = field(default_factory=now_iso)


@dataclass
class ThinkingEvent:
    text: str
    timestamp: str = field(default_factory=now_iso)


@dataclass
class ToolStartEvent:
    """Tool call with native or synthesized id and non-null arguments."""
    id: str
    name: str
    input: JsonObject
    timestamp: str = field(default_factory=now_iso)


@dataclass
class ToolResultEvent:
    """Tool completion correlated with ToolStartEvent.id; absent metadata stays None."""
    id: str
    output: str
    is_error: bool
    timestamp: str = field(default_factory=now_iso)
    exit_code: int | None = None
    status: str | None = None
    cancelled: bool = False
    truncated: bool = False
    details: JsonObject = field(default_factory=dict)
    duration_ms: float | None = None


@dataclass
class DiagnosticEvent:
    """Parser/transport evidence, normalized and redacted before persistence or trace export."""
    code: str
    message: str
    metadata: JsonObject = field(default_factory=dict)
    timestamp: str = field(default_factory=now_iso)


@dataclass(frozen=True)
class TokenUsage:
    """Token counts: cache reads/writes are subsets of input, reasoning a subset of output."""
    input_tokens: int | None = None
    output_tokens: int | None = None
    cached_tokens: int | None = None
    cache_creation_tokens: int | None = None
    reasoning_tokens: int | None = None


@dataclass
class UsageEvent:
    """One turn's usage or the invocation's authoritative total; None means unavailable.

    ``cost_source`` distinguishes provider totals from host price-table estimates.
    ``models`` attributes a total per native model; it is never extra billing."""
    scope: Literal["turn", "total"]
    usage: TokenUsage
    cost_usd: float | None = None
    cost_source: Literal["reported", "estimated"] | None = None
    model_name: str | None = None
    provider_name: str | None = None
    message_id: str = ""
    models: dict[str, TokenUsage] | None = None
    timestamp: str = field(default_factory=now_iso)


@dataclass
class TurnEndEvent:
    """Close one assistant step: ``duration_ms`` is its host-observed generation interval, ``error`` its failure."""
    message_id: str = ""
    timestamp: str = field(default_factory=now_iso)
    finish_reason: str | None = None
    model_name: str | None = None
    provider_name: str | None = None
    duration_ms: float | None = None
    generation: JsonObject | None = None
    error: Exception | None = None


@dataclass
class ResultEvent:
    """Terminal metadata; a failed backend may emit it before raising.

    structured_output carries only transport/native payloads, never JSON selected from assistant
    prose; the host resolves final text and validates output."""
    structured_output: JsonValue
    continuation: ContinuationToken | None
    timestamp: str = field(default_factory=now_iso)
    model_name: str | None = None
    provider_name: str | None = None
    session_id: str | None = None
    finish_reason: str | None = None
    duration_ms: float | None = None
    duration_api_ms: float | None = None


type AgentEvent = (RequestEvent | TextEvent | ThinkingEvent | ToolStartEvent | ToolResultEvent
                   | DiagnosticEvent | UsageEvent | TurnEndEvent | ResultEvent)


class AgentEventStream(AsyncIterator[AgentEvent], Protocol):
    """Closable event stream owned by one invocation; closing releases only its own resources."""

    async def aclose(self) -> None:
        ...


class Backend(Protocol):
    """Yield normalized events from execute; keep invocation resources independent.

    Instances are cached by kind, model, effort and audit root, so invocation state such as a
    host-tool binding never belongs to an instance."""
    model: str
    input_transport: InputTransport
    capabilities: BackendCapabilities

    def execute(self, cwd: Path, request: AgentRequest) -> AgentEventStream:
        ...

    def bind_review_context(self, original_source: Path) -> dict[str, object]:
        """Opaque identity of the native selection, without credentials or environment."""

    async def cancel(self) -> None:
        """Cancel every active invocation; reserved for process shutdown."""


def effective_fanout_concurrency(workflow_ceiling: int, backend: Backend) -> int:
    """Combine a positive workflow ceiling with a backend scheduling hint."""
    return min(workflow_ceiling, max(1, backend.capabilities.fanout_concurrency))


def _adapter_target(name: str) -> str:
    if name in _BUILTIN_ADAPTERS:
        return _BUILTIN_ADAPTERS[name]
    for entry in entry_points(group=ENTRY_POINT_GROUP, name=name):
        return entry.value
    known = ", ".join(sorted({*_BUILTIN_ADAPTERS, *entry_points(group=ENTRY_POINT_GROUP).names}))
    raise ValueError(f"Unknown backend: {name!r}. Expected one of: {known}.")


def load_adapters(names: Iterable[str]) -> None:
    """Import the named adapters now; unknown names are left to create_backend's diagnostics."""
    for name in sorted(set(names)):
        try:
            target = _adapter_target(name)
        except ValueError:
            continue
        importlib.import_module(target.partition(":")[0])


class AdapterOptions(TypedDict, total=False):
    """Explicit construction settings; only Claude takes an audit root, only Pi a configuration cwd."""
    cwd: Path | None
    reasoning_effort: str | None
    audit_root: Path | None
    audit_outward_symlinks: frozenset[Path]
    execution_input: BackendExecutionInput | None


def create_backend(name: str, model: str | None = None, **options: Unpack[AdapterOptions]) -> Backend:
    """Construct the named adapter; each applies its own default model. Unknown names raise ValueError.

    Only Claude supports an exact ``audit_root`` with lexical outward-symlink restrictions; Pi
    resolves its configured model from ``cwd``."""
    module, _, attribute = _adapter_target(name).partition(":")
    audit_root = options.get("audit_root")
    if audit_root is not None and name != "claude":
        raise AuditIsolationError(name, "unsupported_backend")
    adapter = getattr(importlib.import_module(module), attribute)
    execution = options.get("execution_input") or BackendExecutionInput.from_environment(os.environ, backend=name)
    settings: dict[str, object] = {"reasoning_effort": options.get("reasoning_effort"), "execution_input": execution}
    if name == "claude":
        settings.update(audit_root=audit_root,
                        audit_outward_symlinks=options.get("audit_outward_symlinks", frozenset()))
    elif name == "pi":
        settings["cwd"] = options.get("cwd")
    backend: Backend = adapter(model, **settings)
    return backend

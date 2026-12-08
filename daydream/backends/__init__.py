"""Backend protocol, typed requests, normalized events, settings and construction.

Events carry host UTC timestamps at yield time. ``UsageEvent`` carries either one
turn's usage or the invocation's authoritative total; ``TurnEndEvent`` closes a
recorder step. A terminal ``ResultEvent`` may precede an exception, so its presence
does not imply success.

This package imports no native adapter. Runs load the adapters they can select at
start through ``load_adapters``, so a broken SDK fails before any work;
``create_backend`` loads only the selected adapter. Claude, Codex and Pi are built in;
other adapters register a ``daydream.backends`` entry point naming their class.
tests/test_backend_lifecycle.py proves the module graph in a fresh interpreter.
"""

from __future__ import annotations

import importlib
import logging
import os
from collections.abc import AsyncIterator, Iterable
from dataclasses import dataclass, field
from enum import StrEnum
from importlib.metadata import entry_points
from types import MappingProxyType
from typing import TYPE_CHECKING, Any, Literal, Protocol

from daydream.backends.settings import (
    DEFAULT_CODEX_STREAM_IDLE_TIMEOUT_S as DEFAULT_CODEX_STREAM_IDLE_TIMEOUT_S,
    DEFAULT_PI_RESPONSE_IDLE_TIMEOUT_S as DEFAULT_PI_RESPONSE_IDLE_TIMEOUT_S,
    DEFAULT_STREAM_IDLE_TIMEOUT_S as DEFAULT_STREAM_IDLE_TIMEOUT_S,
    STREAM_IDLE_TIMEOUT_ENV as STREAM_IDLE_TIMEOUT_ENV,
    BackendExecutionInput as BackendExecutionInput,
    BackendSettings as BackendSettings,
    CodexSettings as CodexSettings,
    CommonSettings as CommonSettings,
    PiSettings as PiSettings,
    fanout_concurrency_from_environment as fanout_concurrency_from_environment,
)
from daydream.clock import now_iso
from daydream.retry import RetryPolicy

if TYPE_CHECKING:
    from pathlib import Path

    from daydream.host_tools import HostToolBinding

logger = logging.getLogger(__name__)

_BUILTIN_ADAPTERS = MappingProxyType({
    "claude": "daydream.backends.claude:ClaudeBackend",
    "codex": "daydream.backends.codex:CodexBackend",
    "pi": "daydream.backends.pi:PiBackend",
})
ENTRY_POINT_GROUP = "daydream.backends"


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
        self.backend_name = backend_name
        self.reason = reason
        self.phase = phase


_DEFAULT_RETRY = RetryPolicy(attempts=20, base_delay_s=2.0, max_delay_s=120.0)


@dataclass(frozen=True)
class BackendCapabilities:
    """What one constructed backend accepts beyond the common request.

    ``review_instructions``: system instructions without host tools. ``search_guidance``:
    the read-only search guidance for a profile without a shell (None uses the shared
    shell guidance). ``captured_source_reads``: bind a captured review's original source
    so stock tools read the capture. ``audit_root``: tool-layer confinement to one exact
    Improve snapshot, not an OS sandbox.
    """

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
    data: dict[str, Any]


@dataclass(frozen=True)
class TextOutput:
    """Free assistant text."""


@dataclass(frozen=True)
class JsonOutput:
    """One JSON result from native structured output or final text; ``validate=False`` validates downstream."""

    schema: dict[str, Any]
    validate: bool = True


@dataclass(frozen=True)
class HostToolOutput:
    """The host-accepted ``structured_output`` submission is the only result; prose never becomes it."""

    schema: dict[str, Any]
    binding: HostToolBinding


type OutputMode = TextOutput | JsonOutput | HostToolOutput


@dataclass(frozen=True)
class AgentRequest:
    """One backend invocation.

    ``read_only`` selects a non-mutating tool profile; ``persist_session=False`` requests
    no resumable session. ``instructions`` are system instructions, served only with host
    tools or by backends declaring ``review_instructions``. ``deadline`` (absolute
    monotonic) and ``tool_call_budget`` state allowances the host enforces anyway.
    """

    prompt: str
    output: OutputMode = TextOutput()
    continuation: ContinuationToken | None = None
    read_only: bool = False
    persist_session: bool = True
    instructions: str | None = None
    deadline: float | None = None
    tool_call_budget: int | None = None

    @property
    def schema(self) -> dict[str, Any] | None:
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
    """Effective request after adapter transformations; observers may see a recorded system prompt."""

    prompt: str
    controls: RequestControls
    system_prompt: str | None = None
    model_name: str | None = None
    provider_name: str | None = None
    session_id: str | None = None
    reasoning_effort: str | None = None
    output_schema: dict[str, Any] | None = None
    tools: list[dict[str, Any]] | None = None
    timestamp: str = field(default_factory=now_iso)


@dataclass
class TextEvent:
    """Agent text, timestamped at backend yield."""

    text: str
    timestamp: str = field(default_factory=now_iso)


@dataclass
class ThinkingEvent:
    """Reasoning text, timestamped at backend yield."""

    text: str
    timestamp: str = field(default_factory=now_iso)


@dataclass
class ToolStartEvent:
    """Tool call with native or synthesized id and non-null arguments."""

    id: str
    name: str
    input: dict[str, Any]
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
    details: dict[str, Any] = field(default_factory=dict)


@dataclass
class DiagnosticEvent:
    """Parser/transport evidence, normalized and redacted before persistence or trace export."""

    code: str
    message: str
    metadata: dict[str, Any] = field(default_factory=dict)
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
    ``models`` attributes a total per native model; it is never extra billing.
    """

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
    """Close one assistant step; message_id is empty when the backend exposes none.

    ``duration_ms`` is the host-observed generation interval when the backend exposes one.
    """

    message_id: str = ""
    timestamp: str = field(default_factory=now_iso)
    finish_reason: str | None = None
    model_name: str | None = None
    provider_name: str | None = None
    duration_ms: float | None = None


@dataclass
class ResultEvent:
    """Terminal metadata; a failed backend may emit it before raising.

    structured_output carries only transport/native payloads, never JSON selected from
    assistant prose; the host resolves final text and validates output.
    """

    structured_output: Any | None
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
        """Close this invocation and release its resources."""
        ...


class Backend(Protocol):
    """Yield normalized events from execute; keep invocation resources independent.

    Instances are cached by kind, model, effort and audit root, so invocation state
    such as a host-tool binding never belongs to an instance.
    """

    model: str
    input_transport: InputTransport
    capabilities: BackendCapabilities

    def execute(self, cwd: Path, request: AgentRequest) -> AgentEventStream:
        """Yield events while owning this invocation's stream resources."""
        ...

    def bind_review_context(self, original_source: Path) -> dict[str, object]:
        """Opaque identity of the native selection, without credentials or environment."""
        ...

    async def cancel(self) -> None:
        """Cancel every active invocation; reserved for process shutdown."""
        ...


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


def create_backend(
    name: str, model: str | None = None, *, cwd: Path | None = None, reasoning_effort: str | None = None,
    audit_root: Path | None = None, audit_outward_symlinks: frozenset[Path] = frozenset(),
    execution_input: BackendExecutionInput | None = None,
) -> Backend:
    """Construct the named adapter with explicit model, effort and execution settings.

    Each adapter applies its own default model. Only Claude supports an exact
    ``audit_root`` with lexical outward-symlink restrictions; Pi resolves its configured
    model from ``cwd``. Unknown names raise ValueError.
    """
    if audit_root is not None and name != "claude":
        raise AuditIsolationError(name, "unsupported_backend")
    module, _, attribute = _adapter_target(name).partition(":")
    adapter = getattr(importlib.import_module(module), attribute)
    execution = execution_input or BackendExecutionInput.from_environment(os.environ, backend=name)
    options: dict[str, Any] = {"reasoning_effort": reasoning_effort, "execution_input": execution}
    if name == "claude":
        options.update(audit_root=audit_root, audit_outward_symlinks=audit_outward_symlinks)
    elif name == "pi":
        options["cwd"] = cwd
    backend: Backend = adapter(model, **options)
    return backend

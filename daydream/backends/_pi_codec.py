"""Pure decoding of one ``pi --mode json`` invocation for the shared JSONL driver.

``PiStream`` turns native events into AgentEvents, admits bounded wire telemetry and
decides the outcome after the driver's teardown; it spawns nothing. The host-tool
binding, not native details, remains the authority for acceptance and retry decisions.
"""

from __future__ import annotations

import json
import re
import time
import uuid
from collections import deque
from dataclasses import asdict, dataclass, replace
from typing import TYPE_CHECKING, Annotated, Literal, Self

from pydantic import (
    AfterValidator,
    AliasChoices,
    BeforeValidator,
    Field,
    JsonValue,
    StringConstraints,
    TypeAdapter,
    ValidationError,
    model_validator,
)

from daydream import clock, host_tools as host_policy
from daydream.backends import (
    AgentEvent,
    AgentRequest,
    ContinuationToken,
    DiagnosticEvent,
    PiSettings,
    RequestEvent,
    ResultEvent,
    TextEvent,
    ThinkingEvent,
    TokenUsage,
    ToolResultEvent,
    ToolStartEvent,
    TurnEndEvent,
    UsageEvent,
)
from daydream.backends.driver import ExitStatus, SpawnSpec, StreamStalledError, process_exit_message
from daydream.backends.lifecycle import current_lifecycle
from daydream.backends.pi_hosted import UnsupportedHostedPolicy
from daydream.backends.wire import Soft, Wire
from daydream.clock import now_iso
from daydream.diagnostics import has_unicode_controls
from daydream.redaction import redact_structured_text, scrub_literals
from daydream.retry import decode_retry_seconds, message_category
from daydream.review_budget import BudgetExhausted

if TYPE_CHECKING:
    from collections.abc import Iterator
    from pathlib import Path

    from daydream.backends.host_endpoint import McpHostEndpoint

_MAX_PAYLOAD_BYTES = 128 * 1024
_PEM = re.compile(r"-----(BEGIN|END) [A-Z0-9 ]*PRIVATE KEY-----")
_INT64_MAX = 2**63 - 1
_HEADERS = frozenset({
    "x-request-id", "request-id", "x-amzn-requestid", "x-amz-request-id", "cf-ray", "retry-after", "retry-after-ms",
    "x-openrouter-provider", "x-provider", "x-upstream-provider", "x-served-by", "x-model",
    "x-ratelimit-remaining-requests", "x-ratelimit-remaining-tokens", "openai-processing-ms",
    "x-envoy-upstream-service-time",
})
_ROUTING_HEADERS = ("x-openrouter-provider", "x-upstream-provider", "x-provider", "x-served-by")
_ROLLOUT = ("prompt_token_ids", "token_ids", "logprobs", "truncated")
_STREAM_DELTAS = ("text_delta", "thinking_delta", "toolcall_delta")


def _plain(value: str) -> str:
    if has_unicode_controls(value):
        raise ValueError("control characters")
    return value


def _present[T](items: list[T | None]) -> list[T] | None:
    return [item for item in items if item is not None] or None


def _logprob_list(value: object) -> object:
    content = value.get("content") if isinstance(value, dict) else value
    return content[:4096] if isinstance(content, list) else content


U64 = Annotated[int, Field(ge=0, le=_INT64_MAX)]
Finite = Annotated[float, Field(allow_inf_nan=False)]
Label = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=128), AfterValidator(_plain)]
_LABEL = TypeAdapter(Soft[Label])
_DURATION = TypeAdapter(Soft[Annotated[float, Field(ge=0, le=_INT64_MAX / 1_000_000, allow_inf_nan=False)]])


class _Sampling(Wire):
    """Scalar sampling parameters from ``before_provider_request``; never prompts or tools."""

    temperature: Soft[Finite] = None
    top_p: Soft[Finite] = None
    max_tokens: Soft[U64] = None
    top_logprobs: Soft[U64] = None
    seed: Soft[Annotated[int, Field(ge=-_INT64_MAX, le=_INT64_MAX)]] = None
    logprobs: Soft[bool | Annotated[int, Field(ge=0, le=100)]] = None


class _TopLogprob(Wire):
    token: Annotated[str, AfterValidator(lambda token: token[:256])]
    logprob: Finite


class _Logprob(_TopLogprob):
    top_logprobs: Soft[Annotated[list[Soft[_TopLogprob]], BeforeValidator(lambda v: v[:10] if isinstance(
        v, list) else v), AfterValidator(_present)]] = None


class _StreamMeta(Wire):
    """Bounded upstream provider and optional RL rollout token_ids/logprobs metadata."""

    upstream_provider: Soft[Label] = Field(None, validation_alias=AliasChoices("upstream_provider", "upstreamProvider"))
    prompt_token_ids: Soft[Annotated[list[U64], Field(min_length=1, max_length=131_072)]] = None
    token_ids: Soft[Annotated[list[U64], Field(min_length=1, max_length=32_768)]] = None
    logprobs: Soft[Annotated[list[Soft[_Logprob]], BeforeValidator(_logprob_list), AfterValidator(_present)]] = None
    truncated: Soft[Literal[True]] = None

    @model_validator(mode="after")
    def _aligned(self) -> Self:
        if self.token_ids and self.logprobs and len(self.token_ids) != len(self.logprobs):
            return self.model_copy(update={"token_ids": None, "truncated": True})
        return self


class _Block(Wire):
    type: Soft[str] = None
    text: Soft[str] = None
    thinking: Soft[str] = None


class _Cost(Wire):
    total: Soft[float] = None


class _Details(Wire):
    reasoning_tokens: Soft[U64] = None


class _Usage(Wire):
    input: Soft[int] = None
    output: Soft[int] = None
    cacheRead: Soft[int] = None
    cacheWrite: Soft[int] = None
    reasoning: Soft[U64] = None
    reasoningTokens: Soft[U64] = None
    reasoning_tokens: Soft[U64] = None
    completion_tokens_details: Soft[_Details] = None
    cost: Soft[_Cost] = None

    def tokens(self) -> TokenUsage:
        """Pi 1.6.0 ``usage.reasoning`` or a common provider spelling; input includes cache reads and writes."""
        details = self.completion_tokens_details or _Details()
        spellings = (self.reasoning, self.reasoningTokens, self.reasoning_tokens, details.reasoning_tokens)
        total_input = None if self.input is None else self.input + (self.cacheRead or 0) + (self.cacheWrite or 0)
        return TokenUsage(total_input, self.output, self.cacheRead, self.cacheWrite,
                          next((count for count in spellings if count is not None), None))


class _Message(_StreamMeta):
    role: Soft[str] = None
    content: Soft[list[Soft[_Block]]] = None
    usage: Soft[_Usage] = None
    model: Soft[str] = None
    responseModel: Soft[str] = None
    provider: Soft[str] = None
    stopReason: Soft[str] = None
    responseId: Soft[str] = None
    errorMessage: Soft[str] = None


class _Update(Wire):
    type: Soft[str] = None
    delta: Soft[str] = None


class _Bare(Wire):
    type: Literal["daydream_host_tools_ready", "turn_start", "agent_settled"]


class _SystemPrompt(Wire):
    type: Literal["daydream_system_prompt"]
    system_prompt: Soft[str] = None


class _ProviderRequest(Wire):
    type: Literal["daydream_provider_request"]
    sampling: Soft[_Sampling] = None


class _ProviderResponse(Wire):
    type: Literal["daydream_provider_response"]
    status: Soft[Annotated[int, Field(ge=100, le=599)]] = None
    headers: Soft[dict[str, JsonValue]] = None


class _StreamMetaEvent(_StreamMeta):
    type: Literal["daydream_provider_stream_meta"]


class _HostEvent(Wire):
    type: Literal["daydream_host_tools_failed", "daydream_host_tool_fatal"]
    code: JsonValue = None
    error: JsonValue = None
    id: Soft[str] = None
    outcome: JsonValue = None


class _MessageEvent(Wire):
    type: Literal["message_start", "message_update", "message_end", "turn_end"]
    message: Soft[_Message] = None
    assistantMessageEvent: Soft[_Update] = None


class _ToolEvent(Wire):
    type: Literal["tool_execution_start", "tool_execution_end"]
    toolCallId: Soft[str] = None
    toolName: JsonValue = None
    parentToolCallId: JsonValue = None
    args: Soft[dict[str, JsonValue]] = None
    isError: JsonValue = None
    cancelled: JsonValue = None
    durationMs: JsonValue = None
    result: JsonValue = None


class _CompactionResult(Wire):
    tokensBefore: Soft[int] = None
    estimatedTokensAfter: Soft[int] = None
    usage: Soft[_Usage] = None


class _Compaction(Wire):
    type: Literal["compaction_start", "compaction_end"]
    reason: Soft[str | bool] = None
    aborted: Soft[str | bool] = None
    willRetry: Soft[str | bool] = None
    result: Soft[_CompactionResult] = None

    def metadata(self) -> dict[str, JsonValue]:
        """Compact, summary-free metadata for diagnostics and phase events."""
        counts = (self.result or _CompactionResult()).model_dump(exclude={"usage"}, exclude_none=True)
        flags = self.model_dump(include={"reason", "aborted", "willRetry"}, exclude_none=True)
        return {"phase": self.type.removeprefix("compaction_"), **counts, **flags}


_PiEvent = Annotated[_Bare | _SystemPrompt | _ProviderRequest | _ProviderResponse | _StreamMetaEvent | _HostEvent
                     | _MessageEvent | _ToolEvent | _Compaction, Field(discriminator="type")]
_EVENT: TypeAdapter[_PiEvent] = TypeAdapter(_PiEvent)


class _Text(Wire):
    text: str


_TEXT_BLOCKS = TypeAdapter(list[_Text])


class PiError(Exception):
    """A failed Pi turn; ``status``/``retry_after`` come from the attempt's last provider response.

    ``retryable`` is set only when the failure site knows it; otherwise retry classifies the category.
    """

    def __init__(self, message: str, *, category: str = "UNKNOWN", retryable: bool | None = None,
                 retry_after: float | None = None, status: int | None = None) -> None:
        super().__init__(message)
        self.category = category
        if retryable is not None:
            self.retryable = retryable
        self.retry_after, self.status = retry_after, status


def _tool_output(result: JsonValue) -> str:
    """Pi's model-visible tool text: text blocks joined by newlines, never ``details``."""
    content = result.get("content") if isinstance(result, dict) else result
    try:
        return "\n".join(block.text for block in _TEXT_BLOCKS.validate_python(content))
    except ValidationError:
        return content if isinstance(content, str) else "" if content is None else json.dumps(content,
                                                                                               ensure_ascii=False)


def _tool_details(result: JsonValue) -> dict[str, JsonValue]:
    details = result.get("details") if isinstance(result, dict) else None
    if not isinstance(details, dict):
        return {}
    truncation = details.get("truncation")
    if isinstance(truncation, dict):
        details = {**details, "truncation": {k: v for k, v in truncation.items() if k != "content"}}
    return details


def _tool_duration(event: _ToolEvent) -> float | None:
    """A validated finite non-negative native ``durationMs`` from the event, result or its details."""
    sources = [event.result, event.result.get("details")] if isinstance(event.result, dict) else []
    candidates = [event.durationMs, *(source.get("durationMs") for source in sources if isinstance(source, dict))]
    return next((value for raw in candidates if (value := _DURATION.validate_python(raw)) is not None), None)


@dataclass(frozen=True)
class _Response:
    """Independently admitted HTTP status and case-insensitive allowlisted, redacted response headers."""

    status: int
    headers: dict[str, str]
    truncated: bool

    @classmethod
    def admit(cls, event: _ProviderResponse) -> _Response | None:
        if event.status is None:
            return None
        headers = {name.lower(): redact_structured_text(value) for name, value in (event.headers or {}).items()
                   if isinstance(value, str) and name.lower() in _HEADERS}
        return cls(event.status, {name: value[:512] for name, value in headers.items()},
                   any(len(value) > 512 for value in headers.values()))

    def metadata(self) -> dict[str, JsonValue]:
        truncated: dict[str, JsonValue] = {"headers_truncated": True} if self.truncated else {}
        return {"status": self.status, "headers": dict(self.headers), **truncated}

    def upstream(self) -> str | None:
        return next((label for name in _ROUTING_HEADERS if (label := _LABEL.validate_python(
            self.headers.get(name))) is not None), None)


class _WireState:
    """Per-attempt sampling, response, TTFT and stream rollout state, safe across provider retries."""

    def __init__(self) -> None:
        self.started_ns: int | None = None
        self.first_token_ns: int | None = None
        self.sampling: tuple[_Sampling | None, _Sampling | None] = (None, None)  # (pending, active)
        self.response: tuple[_Response | None, _Response | None] = (None, None)  # (pending, active)
        self.last_response: _Response | None = None
        self.stream: _StreamMeta | None = None
        self.generation: dict[str, JsonValue] | None = None

    def request(self, event: _ProviderRequest) -> None:
        """A provider attempt resets pending response/stream state and admits sampling."""
        self.sampling = (event.sampling, self.sampling[1])
        self.response, self.stream, self.last_response = (None, self.response[1]), None, None

    def assistant_started(self) -> None:
        """Promote pending request/response state onto the active generation and clear stale stream meta."""
        self.started_ns, self.first_token_ns = time.monotonic_ns(), None
        self.sampling, self.response = (None, self.sampling[0]), (None, self.response[0])
        self.stream = self.generation = None

    def delta(self, update: _Update | None) -> None:
        """Record the first non-empty streaming delta for TTFT."""
        if self.started_ns is not None and self.first_token_ns is None and update and update.delta and (
                update.type in _STREAM_DELTAS):
            self.first_token_ns = time.monotonic_ns()

    def finish(self, message: _Message, *, duration_ms: float | None, provider: str | None) -> None:
        """Assemble per-turn generation metadata and unconditionally clear active/pending wire state."""
        ttft = None if self.started_ns is None or self.first_token_ns is None else max(
            0, self.first_token_ns - self.started_ns)
        sampling = self.sampling[1] or self.sampling[0]
        response = self.response[1] or self.response[0]
        stream = self.stream.model_dump(exclude_none=True) if self.stream else {}
        merged = _StreamMeta.model_validate({**message.model_dump(include={*_ROLLOUT, "upstream_provider"},
                                                                  exclude_none=True), **stream})
        values: dict[str, JsonValue] = {
            "duration_ns": None if duration_ms is None else round(duration_ms * 1_000_000), "ttft_ns": ttft,
            "finish_reason": message.stopReason or None, "response_id": message.responseId or None,
            "provider_name": provider or None,
            "upstream_provider": merged.upstream_provider or (response.upstream() if response else None),
            "response_status": response.status if response else None,
            "response_headers": dict(response.headers) or None if response else None,
            "sampling": sampling.model_dump(exclude_none=True) or None if sampling else None,
            **merged.model_dump(include=set(_ROLLOUT), exclude_none=True),
        }
        self.started_ns = self.first_token_ns = self.stream = None
        self.sampling, self.response = (None, None), (None, None)
        self.generation = {key: value for key, value in values.items() if value is not None} or None

    def take_generation(self) -> dict[str, JsonValue] | None:
        generation, self.generation = self.generation, None
        return generation


@dataclass
class PiPlan:
    """One invocation's prepared native request."""

    argv: list[str]
    env: dict[str, str]
    cwd: Path
    prompt: str
    system_prompt: str
    packet: dict[str, object]
    request: RequestEvent
    literals: frozenset[str]
    native_output: bool


class PiStream:
    """Pure per-invocation decoding of Pi's JSONL events into AgentEvents and an outcome."""

    def __init__(self, plan: PiPlan, request: AgentRequest, settings: PiSettings, *,
                 idle_s: float | None, endpoint: McpHostEndpoint | None) -> None:
        self.spec = SpawnSpec(plan.argv, plan.env, plan.cwd, merge_stderr=True)
        self.binding, self.endpoint, self.plan, self.request = request.host_tools, endpoint, plan, request
        hosted = self.binding is not None
        self.reap_timeout_s = self.cleanup_timeout_s = host_policy.CLEANUP_TIMEOUT_S if hosted else None
        self._windows = (settings.response_idle_timeout_s, idle_s)
        self._deadline = request.deadline if request.deadline is not None else (
            self.binding.deadline if self.binding is not None else None)
        self._setup_deadline = clock.monotonic() + host_policy.SETUP_TIMEOUT_S + 2 if hosted else None
        self._tail: deque[str] = deque(maxlen=20)
        self._in_pem = False
        self._usage: dict[str, int] = {}
        self._cost: float | None = None
        self._model, self._provider = plan.request.model_name, plan.request.provider_name
        self.session_id = plan.request.session_id
        self.finish_reason: str | None = None
        self._first, self._turns, self._settled, self._ready, self._native_fatal = True, 0, False, False, False
        self._active = 0
        self._generation_started: float | None = None
        self._duration_ms: float | None = None
        self._wire = _WireState()
        self._submission: dict[str, JsonValue] | None = None
        self.deadline_bound = self._totals_sent = False

    def line_timeout(self) -> float | None:
        """Idle and setup windows are liveness checks; the ledger deadline is a budget stop."""
        now = clock.monotonic()
        window = self._windows[1] if self._active > 0 else self._windows[0]
        if not self._ready and self._setup_deadline is not None:
            setup = max(0.0, self._setup_deadline - now)
            window = setup if window is None else min(window, setup)
        remaining = None if self._deadline is None else max(0.0, self._deadline - now)
        self.deadline_bound = remaining is not None and (window is None or remaining <= window)
        return remaining if self.deadline_bound else window

    def _note(self, line: str) -> None:
        """Keep one redacted non-JSON line; a private-key block is dropped whole, even unterminated."""
        if _PEM.search(line):
            self._in_pem = "BEGIN" in line
        elif line.strip() and not self._in_pem:
            self._tail.append(redact_structured_text(line)[:1024])

    def _parse(self, line: str) -> dict[str, JsonValue] | None:
        raw = scrub_literals(line, self.plan.literals)
        try:
            event: JsonValue = json.loads(raw) if raw else None
        except json.JSONDecodeError:
            if self.plan.native_output and raw.lstrip().startswith(("{", "[")):
                raise PiError("Malformed native event", category="STREAM_TRUNCATION", retryable=True) from None
            event = None
        if not isinstance(event, dict):
            self._note(raw)
            return None
        if self._first:
            self._first = False
            self.session_id = next((value for key in ("id", "sessionId", "session_id", "session")
                                    if isinstance(value := event.get(key), str) and value), self.session_id)
        return event

    def decode(self, line: str) -> Iterator[AgentEvent]:
        raw = self._parse(line)
        if raw is None:
            return
        if self.binding is not None and self.binding.fatal_error is not None:
            raise self.binding.fatal_error
        try:
            event = _EVENT.validate_python(raw)
        except ValidationError:
            return  # an event type this adapter does not consume
        yield from self._route(event)

    def _route(self, event: _PiEvent) -> Iterator[AgentEvent]:
        match event:
            case _MessageEvent():
                yield from self._on_message(event)
            case _ToolEvent():
                yield from self._on_tool(event)
            case _Compaction():
                if event.type == "compaction_end":  # billed, but not a reviewer generation; no summary is kept
                    self._count((event.result or _CompactionResult()).usage)
                yield DiagnosticEvent("pi_compaction", f"Pi native {event.type}", event.metadata())
            case _Bare():
                yield from self._on_bare(event)
            case _HostEvent():
                yield from self._on_host_failure(event)
            case _:
                yield from self._on_provider(event)

    def _on_provider(self, event: _SystemPrompt | _ProviderRequest | _ProviderResponse | _StreamMetaEvent,
                     ) -> Iterator[AgentEvent]:
        match event:
            case _SystemPrompt():
                if event.system_prompt:
                    yield replace(self.plan.request, system_prompt=event.system_prompt, timestamp=now_iso())
            case _ProviderRequest():
                self._wire.request(event)
            case _ProviderResponse():
                yield from self._on_response(event)
            case _StreamMetaEvent():
                self._wire.stream = event

    def _on_bare(self, event: _Bare) -> Iterator[AgentEvent]:
        match event.type:
            case "daydream_host_tools_ready":
                yield self._on_ready()
            case "turn_start":
                self._turns, self.finish_reason = self._turns + 1, None
            case "agent_settled":
                self._on_settled()

    def _on_response(self, event: _ProviderResponse) -> Iterator[AgentEvent]:
        response = _Response.admit(event)
        if response is not None:
            self._wire.response = (response, self._wire.response[1])
            self._wire.last_response = response
            yield DiagnosticEvent(code="pi_provider_response", message="Provider HTTP response",
                                  metadata={**response.metadata(), "observed_at_unix_ns": time.time_ns()})

    def _on_ready(self) -> DiagnosticEvent:
        if self.endpoint is None or not self.endpoint.ready or self.binding is None:
            raise PiError("Native host readiness was not established", category="HOST_TOOLS")
        self._ready = True
        return DiagnosticEvent(code="pi_native_capacity", message="Native model limits",
                               metadata=dict(self.binding.native_limits or {}))

    def _on_host_failure(self, event: _HostEvent) -> Iterator[AgentEvent]:
        if event.type == "daydream_host_tool_fatal":
            # Native details only explain the stop; the binding remains the acceptance authority.
            self._native_fatal = True
            outcome = event.outcome if event.outcome in {"fatal", "indeterminate"} else "unavailable"
            yield DiagnosticEvent(code="pi_host_tool_native_error",
                                  message=redact_structured_text(str(event.error or ""))[:1024],
                                  metadata={"call_id": event.id, "outcome": outcome})
            return
        fatal = self.binding.fatal_error if self.binding is not None else None
        if fatal is not None and fatal.code == "native_capacity":  # refused before provider work
            raise PiError(str(fatal), category="HOST_TOOLS", retryable=False)
        if self.plan.packet.get("hosted_read_only") and event.code == "hosted_model_selection":
            raise UnsupportedHostedPolicy(
                "Hosted Pi model selection must exactly match the operator's provider/model; configure the "
                f"native registry with {self._provider}/{self._model}. Fuzzy model fallback is unsupported.")
        if self.plan.packet.get("hosted_read_only"):
            raise UnsupportedHostedPolicy(
                "Hosted Pi native readiness failed; required stock tools and packaged helpers must be supported by "
                "official Pi 1.6.0 / Node 24.18.1")
        raise PiError("Required native binding is unavailable", category="HOST_TOOLS")

    def _on_message(self, event: _MessageEvent) -> Iterator[AgentEvent]:
        message = event.message or _Message()
        if event.type == "message_update":
            self._wire.delta(event.assistantMessageEvent)
        elif event.type == "turn_end":
            yield from self._on_turn_end(message)
        elif message.role == "assistant" and event.type == "message_start":
            self._generation_started = clock.monotonic()
            self._wire.assistant_started()
        elif message.role == "assistant":
            yield from self._on_assistant_end(message)

    def _observe(self, message: _Message) -> None:
        self._model = message.responseModel or message.model or self._model
        self._provider = message.provider or self._provider

    def _count(self, usage: _Usage | None) -> TokenUsage | None:
        """Add one native usage record to the invocation total; a turn needs both input and output counts."""
        if usage is None:
            return None
        tokens = usage.tokens()
        for name, count in asdict(tokens).items():
            if count is not None:
                self._usage[name] = self._usage.get(name, 0) + count
        if usage.cost is not None and usage.cost.total is not None:
            self._cost = (self._cost or 0.0) + usage.cost.total
        return tokens if tokens.input_tokens is not None and tokens.output_tokens is not None else None

    def _on_assistant_end(self, message: _Message) -> Iterator[AgentEvent]:
        self._observe(message)
        if self._generation_started is not None:
            self._duration_ms = (clock.monotonic() - self._generation_started) * 1000
            self._generation_started = None
        self._wire.finish(message, duration_ms=self._duration_ms, provider=self._provider)
        for block in message.content or []:
            if block is not None and block.type == "text" and block.text:
                yield TextEvent(text=block.text)
            elif block is not None and block.type == "thinking" and block.thinking:
                yield ThinkingEvent(text=block.thinking)
        usage = self._count(message.usage)
        if usage is not None:
            cost = message.usage.cost.total if message.usage and message.usage.cost else None
            yield UsageEvent(scope="turn", usage=usage, cost_usd=cost, model_name=self._model,
                             provider_name=self._provider)

    def _set_active(self, delta: int) -> None:
        self._active = max(0, self._active + delta)
        lifecycle = current_lifecycle()
        if lifecycle is not None:
            lifecycle.active_tools(self._active)

    def _on_tool(self, event: _ToolEvent) -> Iterator[AgentEvent]:
        call_id = event.toolCallId or str(uuid.uuid4())
        submission = event.toolName == "structured_output"
        if event.type == "tool_execution_start":
            self._set_active(1)
            if submission and event.parentToolCallId is not None:
                raise PiError("Nested output call", category="STREAM_TRUNCATION", retryable=False)
            name = event.toolName if isinstance(event.toolName, str) else "unknown"
            yield ToolStartEvent(id=call_id, name=name, input=event.args or {})
            return
        self._set_active(-1)
        is_error, native = event.isError is True, self.plan.native_output and submission
        if native and not is_error and self.binding is None:
            self._submit(event.result)
        structured = event.result.get("structuredContent") if isinstance(event.result, dict) else None
        exit_code = structured.get("exit_code") if isinstance(structured, dict) else None
        yield ToolResultEvent(id=call_id, output=_tool_output(event.result), is_error=is_error,
                              details=_tool_details(event.result) if is_error or not native else {},
                              exit_code=exit_code if type(exit_code) is int else None,
                              cancelled=event.cancelled is True, duration_ms=_tool_duration(event))

    def _submit(self, result: JsonValue) -> None:
        details = result.get("details") if isinstance(result, dict) else None
        if not isinstance(details, dict) or len(json.dumps(details, ensure_ascii=False).encode()) > _MAX_PAYLOAD_BYTES:
            raise PiError("Invalid output details", category="STREAM_TRUNCATION", retryable=False)
        self._submission = details

    def _on_turn_end(self, message: _Message) -> Iterator[AgentEvent]:
        self._observe(message)
        self.finish_reason = message.stopReason or self.finish_reason
        error = (message.errorMessage or "Unknown Pi error") if message.stopReason == "error" else None
        if error is not None:
            yield DiagnosticEvent(code="pi_terminal_error", message=redact_structured_text(error)[:4096],
                                  metadata={"category": message_category(error), "finish_reason": "error"})
        yield TurnEndEvent(finish_reason=self.finish_reason, model_name=self._model, provider_name=self._provider,
                           duration_ms=self._duration_ms, generation=self._wire.take_generation())
        self._duration_ms = None
        if error is not None and (self.binding is None or self.binding.fatal_error is None):
            yield from self._totals()
            yield self._result(None)
            response = self._wire.last_response
            raise PiError(error, category=message_category(error), status=response.status if response else None,
                          retry_after=decode_retry_seconds(response.headers.get("retry-after")) if response else None)

    def _on_settled(self) -> None:
        self._settled = True
        lifecycle = current_lifecycle()
        if lifecycle is not None:
            lifecycle.terminal()
        if self.binding is not None:
            self.binding.native_settled = True
            self.binding.close_attempt()

    def closing(self) -> None:
        if self.binding is not None:
            self.binding.close_attempt()

    def _totals(self) -> Iterator[AgentEvent]:
        if self._totals_sent:
            return
        self._totals_sent = True
        yield UsageEvent(scope="total", usage=TokenUsage(**self._usage), cost_usd=self._cost,
                         cost_source="reported" if self._cost is not None else None,
                         model_name=self._model, provider_name=self._provider)

    def unsettled(self) -> bool:
        """Whether native evidence of a complete, settled turn is missing for a submission."""
        if not (self.plan.native_output or self.binding is not None):
            return False
        return (self._active != 0 or self.finish_reason in {None, "aborted", "length", "error"} or not self._turns
                or not self._settled or (self.binding is not None and not self._ready))

    def _result(self, structured: object) -> ResultEvent:
        persist = self.request.persist_session and self.session_id and self.finish_reason != "error"
        return ResultEvent(structured_output=structured, model_name=self._model, provider_name=self._provider,
                           continuation=ContinuationToken("pi", {"session_id": self.session_id}) if persist else None,
                           session_id=self.session_id, finish_reason=self.finish_reason)

    def finalize(self, status: ExitStatus) -> Iterator[AgentEvent]:
        yield from self._totals()
        ok = status.returncode == 0 and not self.unsettled()
        yield self._result((self.binding.accepted_result if self.binding is not None else self._submission)
                           if ok else None)
        if self.binding is not None and self.binding.fatal_error is not None:
            raise self.binding.fatal_error
        if self._native_fatal:
            raise PiError("Native host admission did not receive a confirmed outcome", category="HOST_TOOLS",
                          retryable=False)
        if status.returncode != 0:
            raise PiError(process_exit_message("Pi", status.returncode or -1, list(self._tail)),
                          category="PROCESS_EXIT", retryable=status.returncode in {-9, 137})
        if self.unsettled() or (self._turns and self.finish_reason is None):
            raise PiError("Native stream did not settle", category="STREAM_TRUNCATION", retryable=True)

    def failed(self, error: Exception, status: ExitStatus) -> Iterator[AgentEvent]:
        yield from self._totals()
        yield DiagnosticEvent(code="pi_process_failure", message="Pi process failure context", metadata={
            "process_returncode": status.returncode, "diagnostic_tail": list(self._tail)})
        fatal = self.binding.fatal_error if self.binding is not None else None
        if fatal is not None:
            yield DiagnosticEvent(code="pi_host_tool_fatal", message=redact_structured_text(str(fatal))[:1024],
                                  metadata={"outcome": fatal.outcome, "code": fatal.code, "retryable": False})
            raise PiError(str(fatal), category="HOST_TOOLS", retryable=False) from fatal
        if self.deadline_bound and isinstance(error, StreamStalledError):
            raise BudgetExhausted("Budget ledger deadline reached") from error

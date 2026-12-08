"""Pydantic models and per-generation telemetry state for Pi's ``--mode json`` wire (#2080).

Every field admits independently: a malformed value becomes None rather than dropping
its event, and only bounded, allowlisted, redacted metadata is ever retained.
"""

from __future__ import annotations

import json
import time
from dataclasses import dataclass
from typing import Annotated, Literal, Self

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

from daydream.backends import TokenUsage
from daydream.backends.driver import Soft, Wire
from daydream.diagnostics import has_unicode_controls
from daydream.redaction import redact_structured_text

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


class Sampling(Wire):
    """Scalar sampling parameters from ``before_provider_request``; never prompts or tools."""

    temperature: Soft[Finite] = None
    top_p: Soft[Finite] = None
    max_tokens: Soft[U64] = None
    top_logprobs: Soft[U64] = None
    seed: Soft[Annotated[int, Field(ge=-_INT64_MAX, le=_INT64_MAX)]] = None
    logprobs: Soft[bool | Annotated[int, Field(ge=0, le=100)]] = None


class TopLogprob(Wire):
    token: Annotated[str, AfterValidator(lambda token: token[:256])]
    logprob: Finite


class Logprob(TopLogprob):
    top_logprobs: Soft[Annotated[list[Soft[TopLogprob]], BeforeValidator(lambda v: v[:10] if isinstance(
        v, list) else v), AfterValidator(_present)]] = None


class StreamMeta(Wire):
    """Bounded upstream provider and optional RL rollout token_ids/logprobs metadata."""

    upstream_provider: Soft[Label] = Field(None, validation_alias=AliasChoices("upstream_provider", "upstreamProvider"))
    prompt_token_ids: Soft[Annotated[list[U64], Field(min_length=1, max_length=131_072)]] = None
    token_ids: Soft[Annotated[list[U64], Field(min_length=1, max_length=32_768)]] = None
    logprobs: Soft[Annotated[list[Soft[Logprob]], BeforeValidator(_logprob_list), AfterValidator(_present)]] = None
    truncated: Soft[Literal[True]] = None

    @model_validator(mode="after")
    def _aligned(self) -> Self:
        if self.token_ids and self.logprobs and len(self.token_ids) != len(self.logprobs):
            return self.model_copy(update={"token_ids": None, "truncated": True})
        return self


class Block(Wire):
    type: Soft[str] = None
    text: Soft[str] = None
    thinking: Soft[str] = None


class Cost(Wire):
    total: Soft[float] = None


class Details(Wire):
    reasoning_tokens: Soft[U64] = None


class Usage(Wire):
    input: Soft[int] = None
    output: Soft[int] = None
    cacheRead: Soft[int] = None
    cacheWrite: Soft[int] = None
    reasoning: Soft[U64] = None
    reasoningTokens: Soft[U64] = None
    reasoning_tokens: Soft[U64] = None
    completion_tokens_details: Soft[Details] = None
    cost: Soft[Cost] = None

    def tokens(self) -> TokenUsage:
        """Pi 1.6.0 ``usage.reasoning`` or a common provider spelling; input includes cache reads and writes."""
        details = self.completion_tokens_details or Details()
        spellings = (self.reasoning, self.reasoningTokens, self.reasoning_tokens, details.reasoning_tokens)
        total_input = None if self.input is None else self.input + (self.cacheRead or 0) + (self.cacheWrite or 0)
        return TokenUsage(total_input, self.output, self.cacheRead, self.cacheWrite,
                          next((count for count in spellings if count is not None), None))


class Message(StreamMeta):
    role: Soft[str] = None
    content: Soft[list[Soft[Block]]] = None
    usage: Soft[Usage] = None
    model: Soft[str] = None
    responseModel: Soft[str] = None
    provider: Soft[str] = None
    stopReason: Soft[str] = None
    responseId: Soft[str] = None
    errorMessage: Soft[str] = None


class Update(Wire):
    type: Soft[str] = None
    delta: Soft[str] = None


class Bare(Wire):
    type: Literal["daydream_host_tools_ready", "turn_start", "agent_settled"]


class SystemPrompt(Wire):
    type: Literal["daydream_system_prompt"]
    system_prompt: Soft[str] = None


class ProviderRequest(Wire):
    type: Literal["daydream_provider_request"]
    sampling: Soft[Sampling] = None


class ProviderResponse(Wire):
    type: Literal["daydream_provider_response"]
    status: Soft[Annotated[int, Field(ge=100, le=599)]] = None
    headers: Soft[dict[str, JsonValue]] = None


class StreamMetaEvent(StreamMeta):
    type: Literal["daydream_provider_stream_meta"]


class HostEvent(Wire):
    type: Literal["daydream_host_tools_failed", "daydream_host_tool_fatal"]
    code: JsonValue = None
    error: JsonValue = None
    id: Soft[str] = None
    outcome: JsonValue = None


class MessageEvent(Wire):
    type: Literal["message_start", "message_update", "message_end", "turn_end"]
    message: Soft[Message] = None
    assistantMessageEvent: Soft[Update] = None


class ToolEvent(Wire):
    type: Literal["tool_execution_start", "tool_execution_end"]
    toolCallId: Soft[str] = None
    toolName: JsonValue = None
    parentToolCallId: JsonValue = None
    args: Soft[dict[str, JsonValue]] = None
    isError: JsonValue = None
    cancelled: JsonValue = None
    durationMs: JsonValue = None
    result: JsonValue = None


class CompactionResult(Wire):
    tokensBefore: Soft[int] = None
    estimatedTokensAfter: Soft[int] = None
    usage: Soft[Usage] = None


class Compaction(Wire):
    type: Literal["compaction_start", "compaction_end"]
    reason: Soft[str | bool] = None
    aborted: Soft[str | bool] = None
    willRetry: Soft[str | bool] = None
    result: Soft[CompactionResult] = None

    def metadata(self) -> dict[str, JsonValue]:
        """Compact, summary-free metadata for diagnostics and phase events."""
        counts = (self.result or CompactionResult()).model_dump(exclude={"usage"}, exclude_none=True)
        flags = self.model_dump(include={"reason", "aborted", "willRetry"}, exclude_none=True)
        return {"phase": self.type.removeprefix("compaction_"), **counts, **flags}


PiEvent = Annotated[Bare | SystemPrompt | ProviderRequest | ProviderResponse | StreamMetaEvent | HostEvent
                     | MessageEvent | ToolEvent | Compaction, Field(discriminator="type")]
EVENT: TypeAdapter[PiEvent] = TypeAdapter(PiEvent)


class Text(Wire):
    text: str


_TEXT_BLOCKS = TypeAdapter(list[Text])


def tool_output(result: JsonValue) -> str:
    """Pi's model-visible tool text: text blocks joined by newlines, never ``details``."""
    content = result.get("content") if isinstance(result, dict) else result
    try:
        return "\n".join(block.text for block in _TEXT_BLOCKS.validate_python(content))
    except ValidationError:
        return content if isinstance(content, str) else "" if content is None else json.dumps(content,
                                                                                               ensure_ascii=False)


def tool_exit_code(result: JsonValue) -> int | None:
    structured = result.get("structuredContent") if isinstance(result, dict) else None
    code = structured.get("exit_code") if isinstance(structured, dict) else None
    return code if type(code) is int else None


def tool_details(result: JsonValue) -> dict[str, JsonValue]:
    details = result.get("details") if isinstance(result, dict) else None
    if not isinstance(details, dict):
        return {}
    truncation = details.get("truncation")
    if isinstance(truncation, dict):
        details = {**details, "truncation": {k: v for k, v in truncation.items() if k != "content"}}
    return details


def tool_duration(event: ToolEvent) -> float | None:
    """A validated finite non-negative native ``durationMs`` from the event, result or its details."""
    sources = [event.result, event.result.get("details")] if isinstance(event.result, dict) else []
    candidates = [event.durationMs, *(source.get("durationMs") for source in sources if isinstance(source, dict))]
    return next((value for raw in candidates if (value := _DURATION.validate_python(raw)) is not None), None)


@dataclass(frozen=True)
class Response:
    """Independently admitted HTTP status and case-insensitive allowlisted, redacted response headers."""

    status: int
    headers: dict[str, str]
    truncated: bool

    @classmethod
    def admit(cls, event: ProviderResponse) -> Response | None:
        if event.status is None:
            return None
        headers = {name.lower(): redact_structured_text(value) for name, value in (event.headers or {}).items()
                   if isinstance(value, str) and name.lower() in _HEADERS}
        return cls(event.status, {name: value[:512] for name, value in headers.items()},
                   any(len(value) > 512 for value in headers.values()))

    def metadata(self) -> dict[str, JsonValue]:
        truncated: dict[str, JsonValue] = {"headers_truncated": True} if self.truncated else {}
        return {"status": self.status, "headers": dict(self.headers), **truncated}

    def generation(self, upstream: str | None) -> dict[str, JsonValue]:
        """Generation fields; a stream-reported upstream provider outranks the routing headers."""
        routed = next((label for name in _ROUTING_HEADERS if (label := _LABEL.validate_python(
            self.headers.get(name))) is not None), None)
        return {"upstream_provider": upstream or routed, "response_status": self.status,
                "response_headers": dict(self.headers) or None}


class WireState:
    """One generation's sampling, response, TTFT and stream rollout state; each provider attempt resets it."""

    def __init__(self) -> None:
        self.started_ns: int | None = None
        self.first_token_ns: int | None = None
        self.sampling: Sampling | None = None
        self.response: Response | None = None
        self.last_response: Response | None = None  # the attempt's retry hints survive message_end
        self.stream: StreamMeta | None = None
        self.generation: dict[str, JsonValue] | None = None

    def request(self, event: ProviderRequest) -> None:
        self.sampling, self.response, self.last_response, self.stream = event.sampling, None, None, None

    def assistant_started(self) -> None:
        self.started_ns, self.first_token_ns, self.stream, self.generation = time.monotonic_ns(), None, None, None

    def delta(self, update: Update | None) -> None:
        """Record the first non-empty streaming delta for TTFT."""
        if self.started_ns is not None and self.first_token_ns is None and update and update.delta and (
                update.type in _STREAM_DELTAS):
            self.first_token_ns = time.monotonic_ns()

    def finish(self, message: Message, *, duration_ms: float | None, provider: str | None) -> None:
        """Assemble per-turn generation metadata and unconditionally clear the attempt's wire state."""
        stream = self.stream.model_dump(exclude_none=True) if self.stream else {}
        merged = StreamMeta.model_validate({**message.model_dump(include={*_ROLLOUT, "upstream_provider"},
                                                                 exclude_none=True), **stream})
        upstream = merged.upstream_provider
        values: dict[str, JsonValue] = {
            "duration_ns": None if duration_ms is None else round(duration_ms * 1_000_000), "ttft_ns": self._ttft(),
            "finish_reason": message.stopReason or None, "response_id": message.responseId or None,
            "provider_name": provider or None,
            **(self.response.generation(upstream) if self.response else {"upstream_provider": upstream}),
            "sampling": self.sampling.model_dump(exclude_none=True) or None if self.sampling else None,
            **merged.model_dump(include=set(_ROLLOUT), exclude_none=True),
        }
        self.started_ns = self.first_token_ns = self.stream = self.sampling = self.response = None
        self.generation = {key: value for key, value in values.items() if value is not None} or None

    def _ttft(self) -> int | None:
        if self.started_ns is None or self.first_token_ns is None:
            return None
        return max(0, self.first_token_ns - self.started_ns)

    def take_generation(self) -> dict[str, JsonValue] | None:
        generation, self.generation = self.generation, None
        return generation

"""Pydantic models for Pi's ``--mode json`` wire and the extension's #2080 telemetry events.

Every field admits independently: a malformed value becomes None rather than dropping its event,
and only bounded, allowlisted metadata is ever retained.
"""

from __future__ import annotations

import json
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

_INT64_MAX = 2**63 - 1
HEADERS = frozenset({
    "x-request-id", "request-id", "x-amzn-requestid", "x-amz-request-id", "cf-ray", "retry-after", "retry-after-ms",
    "x-openrouter-provider", "x-provider", "x-upstream-provider", "x-served-by", "x-model",
    "x-ratelimit-remaining-requests", "x-ratelimit-remaining-tokens", "openai-processing-ms",
    "x-envoy-upstream-service-time",
})
ROUTING_HEADERS = ("x-openrouter-provider", "x-upstream-provider", "x-provider", "x-served-by")
_ROLLOUT = {"prompt_token_ids", "token_ids", "logprobs", "truncated"}


def _plain(value: str) -> str:
    if has_unicode_controls(value):
        raise ValueError("control characters")
    return value


def _present[T](items: list[T | None]) -> list[T] | None:
    return [item for item in items if item is not None] or None


def _object(value: object) -> object:
    return value if isinstance(value, dict) else {}


Obj = BeforeValidator(_object)  # a malformed nested record reads as an empty one


U64 = Annotated[int, Field(ge=0, le=_INT64_MAX)]
Finite = Annotated[float, Field(allow_inf_nan=False)]
Label = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=128), AfterValidator(_plain)]
LABEL = TypeAdapter(Soft[Label])
_DURATION = TypeAdapter(Soft[Annotated[float, Field(ge=0, le=_INT64_MAX / 1_000_000, allow_inf_nan=False)]])


class Sampling(Wire):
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
    logprobs: Soft[Annotated[list[Soft[Logprob]], BeforeValidator(lambda v: v[:4096] if isinstance(
        v, list) else v), AfterValidator(_present)]] = None
    truncated: Soft[Literal[True]] = None

    @model_validator(mode="after")
    def _aligned(self) -> Self:
        if self.token_ids and self.logprobs and len(self.token_ids) != len(self.logprobs):
            return self.model_copy(update={"token_ids": None, "truncated": True})
        return self

    def rollout(self) -> dict[str, JsonValue]:
        return self.model_dump(include={*_ROLLOUT, "upstream_provider"}, exclude_none=True)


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
    completion_tokens_details: Annotated[Details, Obj] = Details()
    cost: Annotated[Cost, Obj] = Cost()

    def tokens(self) -> TokenUsage:
        """Pi ``usage.reasoning``, else the first valid provider spelling; input includes cache reads/writes."""
        spellings = (self.reasoning, self.reasoningTokens, self.reasoning_tokens,
                     self.completion_tokens_details.reasoning_tokens)
        reasoning = next((count for count in spellings if count is not None), None)
        total_input = None if self.input is None else self.input + (self.cacheRead or 0) + (self.cacheWrite or 0)
        return TokenUsage(total_input, self.output, self.cacheRead, self.cacheWrite, reasoning)


class Message(StreamMeta):
    role: Soft[str] = None
    content: Soft[list[Annotated[Block, Obj]]] = None
    usage: Annotated[Usage, Obj] = Usage()
    model: Soft[str] = None
    responseModel: Soft[str] = None
    provider: Soft[str] = None
    stopReason: Soft[str] = None
    responseId: Soft[str] = None
    errorMessage: Soft[str] = None


class Text(Wire):
    text: str


_TEXT_BLOCKS = TypeAdapter(list[Text])


class Update(Wire):
    type: Soft[str] = None
    delta: Soft[str] = None


class Result(Wire):
    """A tool result or a compaction result."""

    content: JsonValue = None
    details: Soft[dict[str, JsonValue]] = None
    durationMs: JsonValue = None
    tokensBefore: Soft[int] = None
    estimatedTokensAfter: Soft[int] = None
    usage: Annotated[Usage, Obj] = Usage()

    def text(self) -> str:
        """Pi's model-visible tool text: text blocks joined by newlines, never ``details``."""
        try:
            return "\n".join(block.text for block in _TEXT_BLOCKS.validate_python(self.content))
        except ValidationError:
            content = self.content
            return content if isinstance(content, str) else "" if content is None else json.dumps(
                content, ensure_ascii=False)

    def shown_details(self) -> dict[str, JsonValue]:
        """Native details without a truncation notice's copied content."""
        details = self.details or {}
        truncation = details.get("truncation")
        if isinstance(truncation, dict):
            return {**details, "truncation": {k: v for k, v in truncation.items() if k != "content"}}
        return details


class Tool(Wire):
    """Just the declaration, excluding Pi's extension metadata and source paths."""
    name: str
    description: str
    parameters: dict[str, JsonValue]


class Event(StreamMeta):
    """One native or extension event; the type selects which of these independently admitted fields apply."""

    type: str
    message: Annotated[Message, Obj] = Message()
    assistantMessageEvent: Annotated[Update, Obj] = Update()
    system_prompt: Soft[str] = None
    tools: Soft[list[Tool]] = None
    sampling: Soft[Sampling] = None
    status: Soft[Annotated[int, Field(ge=100, le=599)]] = None
    headers: Soft[dict[str, JsonValue]] = None
    code: JsonValue = None
    error: JsonValue = None
    id: Soft[str] = None
    outcome: JsonValue = None
    toolCallId: Soft[str] = None
    toolName: JsonValue = None
    parentToolCallId: JsonValue = None
    args: Soft[dict[str, JsonValue]] = None
    isError: JsonValue = None
    cancelled: JsonValue = None
    durationMs: JsonValue = None
    result: Annotated[Result, Obj] = Result()
    reason: Soft[str | bool] = None
    aborted: Soft[str | bool] = None
    willRetry: Soft[str | bool] = None

    def duration(self) -> float | None:
        """A validated finite non-negative native ``durationMs`` from the event, result or its details."""
        candidates = (self.durationMs, self.result.durationMs, (self.result.details or {}).get("durationMs"))
        return next((value for raw in candidates if (value := _DURATION.validate_python(raw)) is not None), None)

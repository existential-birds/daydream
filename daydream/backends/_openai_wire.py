"""One-shot config, structured-output submission models, wire/response helpers, and strict schema decoding."""

from __future__ import annotations

import importlib.util
import json
import math
import os
from collections.abc import Iterable, Mapping
from contextlib import suppress
from dataclasses import dataclass, field
from types import MappingProxyType
from typing import TYPE_CHECKING, Annotated, Literal
from urllib.parse import urlsplit, urlunsplit

from pydantic import Field

from daydream import backends as core
from daydream.backends._pi_wire import HEADERS, LABEL, ROUTING_HEADERS
from daydream.committed_review_model import (
    ChallengeSubmission,
    DiscoverySubmission,
    Identifier,
    RuleChallengeSubmission,
    RuleDiscoverySubmission,
)
from daydream.output_schema import strict_model_schema
from daydream.pricing import compute_cost_from_totals, effective_prices
from daydream.redaction import is_sensitive_key, redact
from daydream.redaction_filters import HOST_TOKEN_FRAMING_PREFIX
from daydream.repo_config import StrictModel
from daydream.repository_paths import RepoPath

if TYPE_CHECKING:
    import httpx

    from daydream.host_tool_state import JsonObject

REASONING_EFFORTS: frozenset[str] = frozenset({"off", "minimal", "low", "medium", "high", "xhigh", "max"})
_REASONING_EFFORT_WIRE: dict[str, str] = {"off": "none", "max": "xhigh"}
_LOOPBACK_HOSTS = frozenset({"localhost", "127.0.0.1", "::1"})
_MAX_TOKEN_COUNT = 2**63 - 1


def require_nonblank(value: object, name: str) -> None:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"one-shot {name} must be a non-blank string")


def require_positive_int(value: object, name: str) -> None:
    if type(value) is not int or value <= 0:
        raise ValueError(f"one-shot {name} must be a positive int")


def require_bool(value: object, name: str) -> None:
    if type(value) is not bool:
        raise ValueError(f"one-shot {name} must be a boolean")


def _finite_number(value: int | float) -> bool:
    try:
        return math.isfinite(value)
    except OverflowError:
        return False


def validate_endpoint_url(endpoint_url: object) -> None:
    if (not isinstance(endpoint_url, str) or not endpoint_url or endpoint_url != endpoint_url.strip()
            or not endpoint_url.isprintable() or any(ch.isspace() for ch in endpoint_url)):
        raise ValueError("one-shot endpoint_url must be a clean https or loopback http URL")
    parsed = urlsplit(endpoint_url)
    _ = parsed.port  # validates port syntax when present
    if parsed.username is not None or parsed.password is not None or "@" in parsed.netloc:
        raise ValueError("one-shot endpoint_url must not embed credentials")
    if parsed.query or parsed.fragment or "?" in endpoint_url or "#" in endpoint_url:
        raise ValueError("one-shot endpoint_url must not include query or fragment")
    if not (host := parsed.hostname):
        raise ValueError("one-shot endpoint_url requires a non-empty hostname")
    if parsed.scheme != "https" and not (parsed.scheme == "http" and host.lower() in _LOOPBACK_HOSTS):
        raise ValueError("one-shot endpoint_url must use https or loopback http (localhost, 127.0.0.1, ::1)")


def validate_headers(headers: object) -> MappingProxyType[str, str]:
    if not isinstance(headers, Mapping):
        raise ValueError("one-shot headers must be a mapping")  # noqa: TRY004 -- public contract
    copied: dict[str, str] = {}
    for key, value in headers.items():
        if (not isinstance(key, str) or not key.strip() or not isinstance(value, str)
                or any(ord(ch) < 32 or ord(ch) == 127 for ch in key)
                or any(ch in "\r\n\x00" for ch in value)):
            raise ValueError("one-shot headers must map clean non-blank string names to single-line string values")
        copied[key] = value
    return MappingProxyType(copied)


def nonneg_int(value: object) -> int | None:
    return value if type(value) is int and 0 <= value <= _MAX_TOKEN_COUNT else None


def nested_int(mapping: dict[str, object], outer: str, inner: str) -> int | None:
    return nonneg_int(sub.get(inner)) if isinstance(sub := mapping.get(outer), dict) else None


def extract_choice(payload: dict[str, object]) -> tuple[str | None, str | None]:
    choices = payload.get("choices")
    if not isinstance(choices, list) or not choices or not isinstance(choices[0], dict):
        return None, None
    raw_finish, message = choices[0].get("finish_reason"), choices[0].get("message")
    content = message.get("content") if isinstance(message, dict) else None
    finish = raw_finish if isinstance(raw_finish, str) and raw_finish else None
    return (content if isinstance(content, str) else None), finish


class ContextNeed(StrictModel):
    """Structured escalation signal emitted when one-shot context is insufficient to decide safely."""

    reason: Annotated[str, Field(min_length=1, max_length=1024)]
    paths: Annotated[list[RepoPath], Field(max_length=16)] = Field(default_factory=list)
    symbols: Annotated[list[Identifier], Field(max_length=16)] = Field(default_factory=list)


class OneShotDiscoverySubmission(DiscoverySubmission):
    need_more_context: ContextNeed | None = None


class OneShotChallengeSubmission(ChallengeSubmission):
    need_more_context: ContextNeed | None = None


class OneShotRuleDiscoverySubmission(RuleDiscoverySubmission):
    need_more_context: ContextNeed | None = None


class OneShotRuleChallengeSubmission(RuleChallengeSubmission):
    need_more_context: ContextNeed | None = None


type OneShotSubmission = (OneShotDiscoverySubmission | OneShotChallengeSubmission
                          | OneShotRuleDiscoverySubmission | OneShotRuleChallengeSubmission)

ONE_SHOT_SCHEMAS: dict[Literal["discovery", "challenge"], JsonObject] = {
    "discovery": strict_model_schema(OneShotDiscoverySubmission),
    "challenge": strict_model_schema(OneShotChallengeSubmission),
}
ONE_SHOT_RULE_SCHEMAS: dict[Literal["discovery", "challenge"], JsonObject] = {
    "discovery": strict_model_schema(OneShotRuleDiscoverySubmission),
    "challenge": strict_model_schema(OneShotRuleChallengeSubmission),
}
_ONE_SHOT_SCHEMA_MODELS: tuple[tuple[JsonObject, type[OneShotSubmission]], ...] = (
    (ONE_SHOT_SCHEMAS["discovery"], OneShotDiscoverySubmission),
    (ONE_SHOT_SCHEMAS["challenge"], OneShotChallengeSubmission),
    (ONE_SHOT_RULE_SCHEMAS["discovery"], OneShotRuleDiscoverySubmission),
    (ONE_SHOT_RULE_SCHEMAS["challenge"], OneShotRuleChallengeSubmission),
)


def validate_reasoning_effort(value: object) -> str | None:
    """Validate optional reasoning effort string against Daydream's supported levels."""
    if value is None:
        return None
    if not isinstance(value, str) or value not in REASONING_EFFORTS:
        raise ValueError(f"one-shot reasoning_effort must be one of {', '.join(sorted(REASONING_EFFORTS))}")
    return value


@dataclass(frozen=True, kw_only=True)
class _OneShotTransport:
    """Optional HTTP transport override, extra headers, reasoning effort, and prompt cap."""
    transport: httpx.AsyncBaseTransport | None = field(default=None, repr=False, compare=False)
    headers: Mapping[str, str] = field(default_factory=dict, repr=False, compare=False)
    reasoning_effort: str | None = None
    max_prompt_bytes: int | None = 36 * 1024


@dataclass(frozen=True, kw_only=True)
class OneShotConfig(_OneShotTransport):
    """Operator configuration for opt-in stateless 1-2 turn discovery, challenge, and diagram attempts."""
    endpoint_url: str
    model: str
    provider: str = "openai-compatible"
    api_key: str | None = field(default=None, repr=False, compare=False)
    api_key_env: str | None = None
    discovery: bool = True
    challenge: bool = True
    max_discovery_targets: int = 8
    max_discovery_bytes: int = 32 * 1024
    timeout_s: float = 60.0

    def __post_init__(self) -> None:
        object.__setattr__(self, "headers", validate_headers(self.headers))
        validate_reasoning_effort(self.reasoning_effort)
        validate_endpoint_url(self.endpoint_url)
        require_nonblank(self.model, "model")
        require_nonblank(self.provider, "provider")
        if type(self.timeout_s) not in {int, float} or self.timeout_s <= 0 or not _finite_number(self.timeout_s):
            raise ValueError("one-shot timeout_s must be a finite positive number")
        require_positive_int(self.max_discovery_targets, "max_discovery_targets")
        require_positive_int(self.max_discovery_bytes, "max_discovery_bytes")
        if self.max_prompt_bytes is not None:
            require_positive_int(self.max_prompt_bytes, "max_prompt_bytes")
        require_bool(self.discovery, "discovery")
        require_bool(self.challenge, "challenge")
        if self.api_key is not None and not isinstance(self.api_key, str):
            raise ValueError("one-shot api_key must be a string when set")
        if self.api_key_env is not None:
            require_nonblank(self.api_key_env, "api_key_env")

    def resolve_api_key(self, env: Mapping[str, str] | None = None) -> str | None:
        """Return explicit ``api_key`` if non-empty, else ``env[api_key_env]`` when set, else ``None``."""
        if self.api_key:
            return self.api_key
        return ((os.environ if env is None else env).get(self.api_key_env) or None) if self.api_key_env else None

    def secret_literals(self, api_key: str | None = None) -> tuple[str, ...]:
        """Known credentials and sensitive request-header values/tokens to scrub from untrusted text."""
        literals = [key for key in (api_key, self.api_key) if key]
        for key, value in self.headers.items():
            if value and is_sensitive_key(key):
                _, sep, token = value.strip().partition(" ")
                literals.extend([value, *([token.strip()] if sep and token.strip() else [])])
        return tuple(dict.fromkeys(literals))

    def bind_identity(self) -> dict[str, object]:
        """Sanitized endpoint identity (scheme, host, port, path only), model and provider — never credentials."""
        parsed = urlsplit(self.endpoint_url)
        host = parsed.hostname or ""
        netloc = (f"[{host}]" if ":" in host else host) + ("" if parsed.port is None else f":{parsed.port}")
        return {"endpoint_url": urlunsplit((parsed.scheme, netloc, parsed.path, "", "")),
                "model": self.model, "provider": self.provider,
                **({} if self.reasoning_effort is None else {"reasoning_effort": self.reasoning_effort})}


_MAX_RESPONSE_HEADER_CHARS = 512


def reported_cost(value: object) -> float | None:
    """A finite non-negative provider-reported cost (numbers only, never bool)."""
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    try:
        cost = float(value)
    except OverflowError:
        return None
    return cost if math.isfinite(cost) and cost >= 0 else None


def http_status_reason(status: int | None) -> str:
    if status == 429:
        return "http_429"
    return "http_5xx" if status is not None and status >= 500 else "other"


def safe_response_headers(headers: Mapping[str, object],
                          *, literals: Iterable[str] = ()) -> tuple[dict[str, str], bool]:
    """Lowercased allowlisted, redacted headers, each bounded to 512 characters; reports truncation."""
    safe = {name.lower(): redact(value, literals=literals).value for name, value in headers.items()
            if isinstance(value, str) and name.lower() in HEADERS}
    truncated = any(len(value) > _MAX_RESPONSE_HEADER_CHARS for value in safe.values())
    return {name: value[:_MAX_RESPONSE_HEADER_CHARS] for name, value in safe.items()}, truncated


@dataclass(frozen=True)
class ResponseMeta:
    """Allowlisted, redacted, bounded HTTP response metadata observed for one completion."""

    status: int | None
    headers: dict[str, str] = field(default_factory=dict)
    headers_truncated: bool = False


@dataclass(frozen=True)
class CompletionResult:
    """One completion attempt: parsed payload or redacted error, duration and response metadata."""

    payload: dict[str, object] | None
    error: str | None
    duration_ms: float
    response: ResponseMeta | None = None


def estimate_cost(model: str, response_model: object, usage: core.TokenUsage,
                  env: Mapping[str, str] | None) -> float | None:
    if usage.input_tokens is None or usage.output_tokens is None:
        return None
    prices = effective_prices(env)
    candidates = (response_model, model) if isinstance(response_model, str) else (model,)
    return next((c for name in candidates if (c := compute_cost_from_totals(
        name, total_input_tokens=usage.input_tokens, cached_input_tokens=usage.cached_tokens or 0,
        output_tokens=usage.output_tokens, prices=prices)) is not None), None)


def usage_event_from_payload(payload: dict[str, object], *, model: str, provider: str, msg_id: str,
                             env: Mapping[str, str] | None) -> core.UsageEvent | None:
    if not isinstance(raw := payload.get("usage"), dict):
        return None
    in_t, out_t = nonneg_int(raw.get("prompt_tokens")), nonneg_int(raw.get("completion_tokens"))
    cached = nested_int(raw, "prompt_tokens_details", "cached_tokens")
    reason = nested_int(raw, "completion_tokens_details", "reasoning_tokens")
    reported = reported_cost(raw.get("cost"))
    if in_t is out_t is cached is reason is reported is None:
        return None
    usage = core.TokenUsage(input_tokens=in_t, output_tokens=out_t, cached_tokens=cached, reasoning_tokens=reason)
    cost: float | None = reported
    cost_source: Literal["reported", "estimated"] | None
    if reported is not None:
        cost_source = "reported"
    else:
        cost = estimate_cost(model, payload.get("model"), usage, env)
        cost_source = "estimated" if cost is not None else None
    return core.UsageEvent(scope="turn", usage=usage, cost_usd=cost, cost_source=cost_source,
                           model_name=model, provider_name=provider, message_id=msg_id)


def _safe_provider(value: object, literals: Iterable[str]) -> str | None:
    label = LABEL.validate_python(value)
    return None if label is None else LABEL.validate_python(redact(label, literals=literals).value)


def response_generation(response: ResponseMeta | None, payload: Mapping[str, object] | None = None,
                        *, literals: Iterable[str] = ()) -> JsonObject:
    """Per-turn response metadata: safe headers/status, upstream provider and requested sampling."""
    reported = next(filter(None, (_safe_provider(payload.get(key), literals)
                                  for key in ("upstream_provider", "upstreamProvider"))), None) if payload else None
    headers = {} if response is None else response.headers
    routed = next(filter(None, (_safe_provider(headers.get(name), literals) for name in ROUTING_HEADERS)), None)
    upstream = reported or routed
    generation: JsonObject = {"sampling": {"temperature": 0}}
    if response is not None and response.status is not None:
        generation["response_status"] = response.status
    if headers:
        generation["response_headers"] = dict(headers)
    if response is not None and response.headers_truncated:
        generation["headers_truncated"] = True
    if upstream is not None:
        generation["upstream_provider"] = upstream
    return generation


def unresolved_reason(diag: core.DiagnosticEvent | None, need: ContextNeed | None,
                      response: ResponseMeta | None) -> str | None:
    """Classify why a decoded turn did not resolve to a submission."""
    if diag is not None:
        status = None if response is None else response.status
        if status not in (None, 200):
            return http_status_reason(status)
        return "invalid_json" if diag.code == "one_shot_invalid_output" else "other"
    return "need_more_context" if need is not None else None


def apply_reasoning_effort(
    body: dict[str, object], *, provider: str, endpoint_url: str, effort: str | None,
) -> None:
    """Attach provider-appropriate reasoning effort field to a chat-completions request payload."""
    if effort is None:
        return
    mapped = _REASONING_EFFORT_WIRE.get(effort, effort)
    host = (urlsplit(endpoint_url).hostname or "").casefold()
    if provider.casefold() == "openrouter" or host == "openrouter.ai" or host.endswith(".openrouter.ai"):
        body["reasoning"] = {"effort": mapped}
    else:
        body["reasoning_effort"] = mapped


def extract_dispatch_token(instructions: str | None) -> str:
    """Extract the host anti-injection nonce from the trailing framing line, or ``''``."""
    if not instructions:
        return ""
    marker = f"\n{HOST_TOKEN_FRAMING_PREFIX}"
    _, sep, tail = instructions.rpartition(marker)
    if sep and "\n" not in tail.rstrip("\n"):
        return tail.strip()
    if instructions.startswith(HOST_TOKEN_FRAMING_PREFIX) and "\n" not in instructions.rstrip("\n"):
        return instructions.removeprefix(HOST_TOKEN_FRAMING_PREFIX).strip()
    return ""


def has_http2() -> bool:
    """Return True when the optional ``h2`` package is installed for HTTP/2 connection pooling."""
    return importlib.util.find_spec("h2") is not None


def borrow_transport(transport: httpx.AsyncBaseTransport) -> httpx.AsyncBaseTransport:
    """Wrap caller-supplied transport so closing the pooled client never closes it."""
    import httpx  # noqa: PLC0415 -- keep httpx lazy until one-shot execution

    class _BorrowedTransport(httpx.AsyncBaseTransport):
        async def handle_async_request(self, request: httpx.Request) -> httpx.Response:
            return await transport.handle_async_request(request)

        async def aclose(self) -> None:
            return None

    return _BorrowedTransport()


async def read_bounded_body(response: httpx.Response, max_bytes: int) -> bytes | str:
    """Read an HTTP 200 response body up to *max_bytes*, returning an error string on failure or overflow."""
    if response.status_code != 200:
        return f"HTTP {response.status_code}"
    too_large = f"Response exceeds {max_bytes} byte limit"
    if (raw_len := response.headers.get("content-length")) is not None:
        with suppress(ValueError):
            if int(raw_len) > max_bytes:
                return too_large
    buf = bytearray()
    async for chunk in response.aiter_bytes():
        buf.extend(chunk)
        if len(buf) > max_bytes:
            return too_large
    return bytes(buf)


def _reject_json_constant(token: str) -> object:
    raise ValueError(f"non-finite JSON constant: {token}")


def _committed_review_model(schema: JsonObject) -> type[OneShotSubmission] | None:
    return next((model for expected, model in _ONE_SHOT_SCHEMA_MODELS if schema == expected), None)


def _replace_last(text: str, old: str, new: str) -> str:
    head, sep, tail = text.rpartition(old)
    return f"{head}{new}{tail}" if sep else text


def prompts_for_schema(instructions: str | None, prompt: str, schema: JsonObject, guidance: str) -> tuple[str, str]:
    """Keep need_more_context guidance only for committed-review one-shot schemas."""
    sys_text = instructions or ""
    if _committed_review_model(schema) is not None:
        return sys_text, prompt
    plain = "One-shot mode: no shell or file-read tools are attached. Answer directly from the supplied packet."
    if instructions is None:
        return sys_text, _replace_last(prompt, guidance, plain)
    return _replace_last(sys_text, guidance, plain), prompt


def decode_one_shot_content(content: str, schema: JsonObject) -> tuple[JsonObject | None, ContextNeed | None]:
    """Decode one-shot JSON once: committed-review schemas validate via Pydantic; other schemas return raw dict."""
    raw = json.loads(content, parse_constant=_reject_json_constant)
    if not isinstance(raw, dict):
        raise TypeError("one-shot structured response must be a JSON object")
    if (model := _committed_review_model(schema)) is not None:
        parsed = model.model_validate(raw)
        if parsed.need_more_context is not None:
            return None, parsed.need_more_context
        return parsed.model_dump(mode="json", exclude={"need_more_context"}), None
    return raw, None

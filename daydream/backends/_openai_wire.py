"""One-shot structured-output submission models, reasoning wire helpers, and strict schema decoding."""

from __future__ import annotations

import importlib.util
import json
from collections.abc import Mapping
from contextlib import suppress
from types import MappingProxyType
from typing import TYPE_CHECKING, Annotated, Literal
from urllib.parse import urlsplit

from pydantic import Field

from daydream.committed_review_model import (
    ChallengeSubmission,
    DiscoverySubmission,
    Identifier,
    RuleChallengeSubmission,
    RuleDiscoverySubmission,
)
from daydream.output_schema import strict_model_schema
from daydream.redaction_filters import HOST_TOKEN_FRAMING_PREFIX
from daydream.repo_config import StrictModel
from daydream.repository_paths import RepoPath

if TYPE_CHECKING:
    import httpx

    from daydream.host_tool_state import JsonObject

REASONING_EFFORTS: frozenset[str] = frozenset({"off", "minimal", "low", "medium", "high", "xhigh", "max"})
_REASONING_EFFORT_WIRE: dict[str, str] = {"off": "none", "max": "xhigh"}
_LOOPBACK_HOSTS = frozenset({"localhost", "127.0.0.1", "::1"})


def require_nonblank(value: object, name: str) -> None:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"one-shot {name} must be a non-blank string")


def require_positive_int(value: object, name: str) -> None:
    if type(value) is not int or value <= 0:
        raise ValueError(f"one-shot {name} must be a positive int")


def require_bool(value: object, name: str) -> None:
    if type(value) is not bool:
        raise ValueError(f"one-shot {name} must be a boolean")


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
    return value if type(value) is int and value >= 0 else None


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


type OneShotSubmission = (
    OneShotDiscoverySubmission
    | OneShotChallengeSubmission
    | OneShotRuleDiscoverySubmission
    | OneShotRuleChallengeSubmission
)

ONE_SHOT_SCHEMAS: dict[Literal["discovery", "challenge"], JsonObject] = {
    "discovery": strict_model_schema(OneShotDiscoverySubmission),
    "challenge": strict_model_schema(OneShotChallengeSubmission),
}
ONE_SHOT_RULE_SCHEMAS: dict[Literal["discovery", "challenge"], JsonObject] = {
    "discovery": strict_model_schema(OneShotRuleDiscoverySubmission),
    "challenge": strict_model_schema(OneShotRuleChallengeSubmission),
}


def validate_reasoning_effort(value: object) -> str | None:
    """Validate optional reasoning effort string against Daydream's supported levels."""
    if value is None:
        return None
    if not isinstance(value, str) or value not in REASONING_EFFORTS:
        raise ValueError(f"one-shot reasoning_effort must be one of {', '.join(sorted(REASONING_EFFORTS))}")
    return value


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


def _schema_has_rule_id(props: object) -> bool:
    claims = props.get("claims") if isinstance(props, dict) else None
    items = claims.get("items") if isinstance(claims, dict) else None
    claim_props = items.get("properties") if isinstance(items, dict) else None
    payload = claim_props.get("payload") if isinstance(claim_props, dict) else None
    payload_props = payload.get("properties") if isinstance(payload, dict) else None
    return isinstance(payload_props, dict) and "rule_id" in payload_props


def _validate_one_shot_dict(raw: dict[str, object], schema: JsonObject) -> OneShotSubmission:
    props = schema.get("properties")
    is_challenge = isinstance(props, dict) and "verdicts" in props
    has_rules = _schema_has_rule_id(props)
    if is_challenge:
        return (OneShotRuleChallengeSubmission.model_validate(raw) if has_rules
                else OneShotChallengeSubmission.model_validate(raw))
    return (OneShotRuleDiscoverySubmission.model_validate(raw) if has_rules
            else OneShotDiscoverySubmission.model_validate(raw))


def system_instructions_for_schema(instructions: str | None, schema: JsonObject, guidance: str) -> str:
    """Keep need_more_context guidance only when *schema* declares need_more_context."""
    text = instructions or ""
    props = schema.get("properties")
    if isinstance(props, dict) and "need_more_context" in props:
        return text
    return text.replace(
        guidance,
        "One-shot mode: no shell or file-read tools are attached. Answer directly from the supplied packet.",
    )


def decode_one_shot_content(content: str, schema: JsonObject) -> tuple[JsonObject | None, ContextNeed | None]:
    """Decode one-shot JSON once: committed-review schemas validate via Pydantic; other schemas return raw dict."""
    raw = json.loads(content, parse_constant=_reject_json_constant)
    if not isinstance(raw, dict):
        raise TypeError("one-shot structured response must be a JSON object")
    props = schema.get("properties")
    if isinstance(props, dict) and "need_more_context" in props:
        parsed = _validate_one_shot_dict(raw, schema)
        if parsed.need_more_context is not None:
            return None, parsed.need_more_context
        return parsed.model_dump(mode="json", exclude={"need_more_context"}), None
    return raw, None

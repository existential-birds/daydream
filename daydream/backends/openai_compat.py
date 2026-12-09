"""Stateless one-shot OpenAI-compatible HTTP backend for single-turn committed review (#2114).

Sends one ``POST /chat/completions`` request with strict ``json_schema`` output and zero tools;
``need_more_context`` leaves host-tool admission unaccepted so the scheduler escalates cleanly.
Strictly lazy: ``daydream/backends/__init__.py`` never imports it and ``httpx`` loads on execute.
"""

from __future__ import annotations

import json
import math
import os
import time
import uuid
from collections.abc import Mapping
from contextlib import suppress
from dataclasses import dataclass, field
from types import MappingProxyType
from typing import TYPE_CHECKING, Annotated, Literal
from urllib.parse import urlsplit, urlunsplit

import anyio
from pydantic import Field, TypeAdapter, ValidationError

from daydream import backends as core, clock
from daydream.backends.driver import current_lifecycle
from daydream.committed_review_model import ChallengeSubmission, DiscoverySubmission, Identifier
from daydream.host_tools import NATIVE_SUBMIT, HostToolBinding, HostToolEndpoint, HostToolFatal, HostToolRejected
from daydream.json_utils import canonical_json
from daydream.output_schema import strict_model_schema
from daydream.pricing import compute_cost_from_totals, effective_prices
from daydream.redaction import is_sensitive_key, redact_text, scrub_literals
from daydream.repo_config import StrictModel
from daydream.repository_paths import RepoPath
from daydream.retry import RetryPolicy

if TYPE_CHECKING:
    from collections.abc import AsyncGenerator
    from pathlib import Path

    import httpx

    from daydream.host_tool_state import JsonObject

__all__ = [
    "ONE_SHOT_MAX_RESPONSE_BYTES", "ONE_SHOT_SCHEMAS", "ONE_SHOT_SEARCH_GUIDANCE", "ContextNeed",
    "OneShotChallengeSubmission", "OneShotConfig", "OneShotDiscoverySubmission", "OneShotHttpBackend",
]

_LOOPBACK_HOSTS = frozenset({"localhost", "127.0.0.1", "::1"})
_JSON_DICT: TypeAdapter[dict[str, object]] = TypeAdapter(dict[str, object])
ONE_SHOT_MAX_RESPONSE_BYTES = 512 * 1024
ONE_SHOT_SEARCH_GUIDANCE = (
    "One-shot review mode: no shell or file-read tools are attached. Use only the supplied diff and verified "
    "context blocks; if essential context is missing, return need_more_context instead of guessing."
)


def _require_nonblank(value: object, name: str) -> None:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"one-shot {name} must be a non-blank string")


def _require_positive_int(value: object, name: str) -> None:
    if type(value) is not int or value <= 0:
        raise ValueError(f"one-shot {name} must be a positive int")


def _require_bool(value: object, name: str) -> None:
    if type(value) is not bool:
        raise ValueError(f"one-shot {name} must be a boolean")


def _validate_endpoint_url(endpoint_url: object) -> None:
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


def _validate_headers(headers: object) -> MappingProxyType[str, str]:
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


@dataclass(frozen=True, kw_only=True)
class _OneShotTransport:
    """Optional HTTP transport override and extra request headers (kept out of repr and identity)."""
    transport: httpx.AsyncBaseTransport | None = field(default=None, repr=False, compare=False)
    headers: Mapping[str, str] = field(default_factory=dict, repr=False, compare=False)


@dataclass(frozen=True, kw_only=True)
class OneShotConfig(_OneShotTransport):
    """Operator configuration for opt-in stateless one-shot discovery and challenge attempts."""
    endpoint_url: str
    model: str
    provider: str = "openai-compatible"
    api_key: str | None = field(default=None, repr=False, compare=False)
    api_key_env: str | None = None
    discovery: bool = True
    challenge: bool = True
    max_discovery_targets: int = 8
    max_discovery_bytes: int = 24 * 1024
    timeout_s: float = 60.0

    def __post_init__(self) -> None:
        object.__setattr__(self, "headers", _validate_headers(self.headers))
        _validate_endpoint_url(self.endpoint_url)
        _require_nonblank(self.model, "model")
        _require_nonblank(self.provider, "provider")
        if type(self.timeout_s) not in {int, float} or not math.isfinite(self.timeout_s) or self.timeout_s <= 0:
            raise ValueError("one-shot timeout_s must be a finite positive number")
        _require_positive_int(self.max_discovery_targets, "max_discovery_targets")
        _require_positive_int(self.max_discovery_bytes, "max_discovery_bytes")
        _require_bool(self.discovery, "discovery")
        _require_bool(self.challenge, "challenge")
        if self.api_key is not None and not isinstance(self.api_key, str):
            raise ValueError("one-shot api_key must be a string when set")
        if self.api_key_env is not None:
            _require_nonblank(self.api_key_env, "api_key_env")

    def resolve_api_key(self, env: Mapping[str, str] | None = None) -> str | None:
        """Return explicit ``api_key`` if non-empty, else ``env[api_key_env]`` when set, else ``None``."""
        if self.api_key:
            return self.api_key
        return ((os.environ if env is None else env).get(self.api_key_env) or None) if self.api_key_env else None

    def bind_identity(self) -> dict[str, object]:
        """Sanitized endpoint identity (scheme, host, port, path only), model and provider — never credentials."""
        parsed = urlsplit(self.endpoint_url)
        host = parsed.hostname or ""
        netloc = (f"[{host}]" if ":" in host else host) + ("" if parsed.port is None else f":{parsed.port}")
        return {"endpoint_url": urlunsplit((parsed.scheme, netloc, parsed.path, "", "")),
                "model": self.model, "provider": self.provider}


class ContextNeed(StrictModel):
    """Structured escalation signal emitted when one-shot context is insufficient to decide safely."""
    reason: Annotated[str, Field(min_length=1, max_length=1024)]
    paths: Annotated[list[RepoPath], Field(max_length=16)] = Field(default_factory=list)
    symbols: Annotated[list[Identifier], Field(max_length=16)] = Field(default_factory=list)


class OneShotDiscoverySubmission(DiscoverySubmission):
    need_more_context: ContextNeed | None = None


class OneShotChallengeSubmission(ChallengeSubmission):
    need_more_context: ContextNeed | None = None


ONE_SHOT_SCHEMAS: dict[Literal["discovery", "challenge"], JsonObject] = {
    "discovery": strict_model_schema(OneShotDiscoverySubmission),
    "challenge": strict_model_schema(OneShotChallengeSubmission),
}


def _nonneg_int(value: object) -> int | None:
    return value if type(value) is int and value >= 0 else None


def _nested_int(mapping: dict[str, object], outer: str, inner: str) -> int | None:
    return _nonneg_int(sub.get(inner)) if isinstance(sub := mapping.get(outer), dict) else None


def _reject_json_constant(token: str) -> object:
    raise ValueError(f"non-finite JSON constant: {token}")


def _extract_choice(payload: dict[str, object]) -> tuple[str | None, str | None]:
    choices = payload.get("choices")
    if not isinstance(choices, list) or not choices or not isinstance(choices[0], dict):
        return None, None
    raw_finish, message = choices[0].get("finish_reason"), choices[0].get("message")
    content = message.get("content") if isinstance(message, dict) else None
    finish = raw_finish if isinstance(raw_finish, str) and raw_finish else None
    return (content if isinstance(content, str) else None), finish


def _parse_submission(content: str, schema: JsonObject) -> OneShotDiscoverySubmission | OneShotChallengeSubmission:
    if not isinstance(json.loads(content, parse_constant=_reject_json_constant), dict):
        raise TypeError("one-shot structured response must be a JSON object")
    props = schema.get("properties")
    cls = OneShotChallengeSubmission if isinstance(props, dict) and "verdicts" in props else OneShotDiscoverySubmission
    return cls.model_validate_json(content)


def _estimate_cost(model: str, response_model: object, usage: core.TokenUsage,
                   env: Mapping[str, str] | None) -> float | None:
    if usage.input_tokens is None or usage.output_tokens is None:
        return None
    prices = effective_prices(env)
    candidates = (model, response_model) if isinstance(response_model, str) else (model,)
    return next((c for name in candidates if (c := compute_cost_from_totals(
        name, total_input_tokens=usage.input_tokens, cached_input_tokens=usage.cached_tokens or 0,
        output_tokens=usage.output_tokens, prices=prices)) is not None), None)


def _borrow_transport(transport: httpx.AsyncBaseTransport) -> httpx.AsyncBaseTransport:
    import httpx  # noqa: PLC0415 -- keep httpx lazy until one-shot execution

    class _BorrowedTransport(httpx.AsyncBaseTransport):
        async def handle_async_request(self, request: httpx.Request) -> httpx.Response:
            return await transport.handle_async_request(request)
        async def aclose(self) -> None:
            return None
    return _BorrowedTransport()


async def _read_bounded_body(response: httpx.Response) -> bytes | str:
    if response.status_code != 200:
        return f"HTTP {response.status_code}"
    too_large = f"Response exceeds {ONE_SHOT_MAX_RESPONSE_BYTES} byte limit"
    if (raw_len := response.headers.get("content-length")) is not None:
        with suppress(ValueError):
            if int(raw_len) > ONE_SHOT_MAX_RESPONSE_BYTES:
                return too_large
    buf = bytearray()
    async for chunk in response.aiter_bytes():
        buf.extend(chunk)
        if len(buf) > ONE_SHOT_MAX_RESPONSE_BYTES:
            return too_large
    return bytes(buf)


class OneShotHttpBackend:
    """Single-request OpenAI-compatible HTTP adapter implementing ``daydream.backends.Backend``."""

    input_transport = core.InputTransport.DIFF_REFERENCE

    def __init__(self, config: OneShotConfig, *, env: Mapping[str, str] | None = None) -> None:
        self._config, self.model = config, config.model
        self._env = None if env is None else MappingProxyType(dict(env))
        self.capabilities = core.BackendCapabilities(
            host_tools=True, review_instructions=True, search_guidance=ONE_SHOT_SEARCH_GUIDANCE,
            retry=RetryPolicy(attempts=0, base_delay_s=0.0, max_delay_s=0.0),
        )
        self._active_clients: set[httpx.AsyncClient] = set()

    def bind_review_context(self, original_source: Path) -> dict[str, object]:
        del original_source  # stateless HTTP adapter reads only supplied prompts and verified context
        return {"backend": "one_shot_http", **self._config.bind_identity()}

    async def cancel(self) -> None:
        """Close every active HTTP client cleanly."""
        clients, self._active_clients = list(self._active_clients), set()
        for client in clients:
            with suppress(Exception):
                await client.aclose()

    def execute(self, cwd: Path, request: core.AgentRequest) -> core.AgentEventStream:
        """Validate host-tool/schema requirements synchronously and return the invocation event stream."""
        del cwd  # one-shot HTTP backend performs no local filesystem reads
        binding, schema = request.host_tools, request.schema
        if binding is None or not schema:
            raise ValueError("OneShotHttpBackend requires both host_tools binding and an output schema")
        return self._execute(request, binding, schema)

    def _endpoint_url(self) -> str:
        base = self._config.endpoint_url.rstrip("/")
        return base if base.endswith("/chat/completions") else f"{base}/chat/completions"

    def _safe_error(self, message: str, api_key: str | None) -> str:
        literals = [*([] if not api_key else [api_key])]
        for key, value in self._config.headers.items():
            if value and is_sensitive_key(key):
                _, sep, token = value.strip().partition(" ")
                literals.extend([value, *([token.strip()] if sep and token.strip() else [])])
        return redact_text(scrub_literals(message, literals))[:512]

    def _request_headers(self, api_key: str | None) -> dict[str, str]:
        headers = {"Content-Type": "application/json", **self._config.headers}
        if api_key is not None:
            headers = {key: value for key, value in headers.items() if key.casefold() != "authorization"}
            headers["Authorization"] = f"Bearer {api_key}"
        return headers

    def _usage_event(self, payload: dict[str, object], msg_id: str) -> core.UsageEvent | None:
        if not isinstance(raw := payload.get("usage"), dict):
            return None
        in_t, out_t = _nonneg_int(raw.get("prompt_tokens")), _nonneg_int(raw.get("completion_tokens"))
        cached = _nested_int(raw, "prompt_tokens_details", "cached_tokens")
        reason = _nested_int(raw, "completion_tokens_details", "reasoning_tokens")
        if in_t is out_t is cached is reason is None:
            return None
        usage = core.TokenUsage(input_tokens=in_t, output_tokens=out_t, cached_tokens=cached, reasoning_tokens=reason)
        cost = _estimate_cost(self.model, payload.get("model"), usage, self._env)
        return core.UsageEvent(scope="total", usage=usage, cost_usd=cost,
                               cost_source="estimated" if cost is not None else None,
                               model_name=self.model, provider_name=self._config.provider, message_id=msg_id)

    def _terminal_events(
        self, binding: HostToolBinding, *, msg_id: str, finish_reason: str | None, duration_ms: float | None,
        structured_output: JsonObject | None = None, diagnostic: core.DiagnosticEvent | None = None,
    ) -> list[core.AgentEvent]:
        binding.native_settled = True
        provider = self._config.provider
        return [*([] if diagnostic is None else [diagnostic]),
                core.TurnEndEvent(message_id=msg_id, finish_reason=finish_reason, model_name=self.model,
                                  provider_name=provider, duration_ms=duration_ms),
                core.ResultEvent(structured_output=structured_output, continuation=None, model_name=self.model,
                                 provider_name=provider, finish_reason=finish_reason,
                                 duration_ms=duration_ms, duration_api_ms=duration_ms)]

    async def _post_completion(
        self, request: core.AgentRequest, schema: JsonObject, binding: HostToolBinding, api_key: str | None
    ) -> tuple[dict[str, object] | str, float]:
        import httpx  # noqa: PLC0415 -- keep httpx lazy until one-shot execution

        remaining_s = binding.deadline - clock.monotonic()
        if remaining_s <= 0:
            raise binding.fail(HostToolFatal(
                "Host-tool absolute deadline expired", code="deadline_expired", preacceptance=True))
        body: dict[str, object] = {
            "model": self.model, "temperature": 0,
            "messages": [{"role": "system", "content": request.instructions or ""},
                         {"role": "user", "content": request.prompt}],
            "response_format": {"type": "json_schema",
                                "json_schema": {"name": "structured_output", "strict": True, "schema": schema}},
        }
        transport = None if self._config.transport is None else _borrow_transport(self._config.transport)
        client = httpx.AsyncClient(transport=transport, timeout=min(self._config.timeout_s, remaining_s))
        self._active_clients.add(client)
        started_ns = time.monotonic_ns()
        try:
            async with client.stream("POST", self._endpoint_url(), json=body,
                                     headers=self._request_headers(api_key)) as response:
                raw = await _read_bounded_body(response)
        except httpx.HTTPError as exc:
            if isinstance(exc, httpx.TimeoutException) and clock.monotonic() >= binding.deadline:
                raise binding.fail(HostToolFatal(
                    "Host-tool absolute deadline expired", code="deadline_expired", preacceptance=True)) from exc
            raw = f"{type(exc).__name__}: {exc}"
        finally:
            self._active_clients.discard(client)
            with anyio.CancelScope(shield=True), suppress(Exception):
                await client.aclose()
        elapsed = (time.monotonic_ns() - started_ns) / 1_000_000
        if isinstance(raw, str):
            return self._safe_error(raw, api_key), elapsed
        try:
            return _JSON_DICT.validate_json(raw), elapsed
        except ValidationError as exc:
            return self._safe_error(f"Invalid JSON response: {exc}", api_key), elapsed

    async def _admit_submission(
        self, binding: HostToolBinding, submission_payload: JsonObject, *, msg_id: str,
        finish_reason: str | None, duration_ms: float,
    ) -> AsyncGenerator[core.AgentEvent]:
        if binding.validate is not None:
            try:
                await anyio.to_thread.run_sync(binding.validate)
            except Exception as exc:
                fatal = exc if isinstance(exc, HostToolFatal) else HostToolFatal(
                    "Captured review input is unavailable", code="input_unavailable", preacceptance=True)
                raise binding.fail(fatal) from exc
            binding.validated = True
        call_id = f"oneshot:{uuid.uuid4().hex[:16]}"
        yield core.ToolStartEvent(id=call_id, name=NATIVE_SUBMIT, input=submission_payload)
        admitted: JsonObject | None = None
        diag: core.DiagnosticEvent | None = None
        try:
            binding.admit(call_id, NATIVE_SUBMIT, submission_payload, terminal=True)
            admitted = binding.submit(call_id, submission_payload)
        except (HostToolRejected, ValidationError) as exc:
            yield core.ToolResultEvent(id=call_id, output=str(exc), is_error=True)
            diag = core.DiagnosticEvent(code="one_shot_rejected", message=str(exc))
        else:
            yield core.ToolResultEvent(id=call_id, output=canonical_json(admitted), is_error=False)
        finally:
            binding.validated = False
        for ev in self._terminal_events(binding, msg_id=msg_id, finish_reason=finish_reason, duration_ms=duration_ms,
                                        structured_output=admitted, diagnostic=diag):
            yield ev

    def _decode_payload(self, payload: dict[str, object], schema: JsonObject, *, api_key: str | None
                        ) -> tuple[JsonObject | None, core.DiagnosticEvent | None, str | None]:
        content, finish_reason = _extract_choice(payload)
        if content is None:
            return None, core.DiagnosticEvent(code="one_shot_http_error",
                                              message="Missing choices[0].message.content"), "error"
        try:
            parsed = _parse_submission(content, schema)
        except (TypeError, ValueError, ValidationError) as exc:
            return None, core.DiagnosticEvent(code="one_shot_invalid_output",
                                              message=self._safe_error(str(exc), api_key)), finish_reason
        if (need := parsed.need_more_context) is not None:
            return None, core.DiagnosticEvent(
                code="one_shot_escalated", message=need.reason,
                metadata={"paths": list(need.paths), "symbols": list(need.symbols)}), finish_reason
        return parsed.model_dump(mode="json", exclude={"need_more_context"}), None, finish_reason

    async def _handle_payload(self, payload: dict[str, object], schema: JsonObject, binding: HostToolBinding, *,
                              api_key: str | None, duration_ms: float) -> AsyncGenerator[core.AgentEvent]:
        msg_id = raw_id if isinstance(raw_id := payload.get("id"), str) else ""
        if (usage_event := self._usage_event(payload, msg_id)) is not None:
            yield usage_event
        submission, diag, finish_reason = self._decode_payload(payload, schema, api_key=api_key)
        if submission is None:
            for ev in self._terminal_events(binding, msg_id=msg_id, finish_reason=finish_reason,
                                            duration_ms=duration_ms, diagnostic=diag):
                yield ev
            return
        async for ev in self._admit_submission(binding, submission, msg_id=msg_id, finish_reason=finish_reason,
                                               duration_ms=duration_ms):
            yield ev

    async def _execute(self, request: core.AgentRequest, binding: HostToolBinding, schema: JsonObject
                       ) -> AsyncGenerator[core.AgentEvent]:
        if (lifecycle := current_lifecycle()) is not None:
            lifecycle.activate("one_shot_http")
        binding.prompt_bytes = len(f"{request.instructions or ''}{request.prompt}".encode())
        yield core.RequestEvent(
            prompt=request.prompt, system_prompt=request.instructions, model_name=self.model,
            provider_name=self._config.provider, output_schema=schema,
            controls=core.RequestControls(backend="one_shot_http", read_only=True, persist_session=False,
                                          tool_count=0, native_schema=True, host_tools=True))
        api_key = self._config.resolve_api_key(self._env)
        async with binding.attempt(HostToolEndpoint) as endpoint:
            endpoint.ready = True
            result, duration_ms = await self._post_completion(request, schema, binding, api_key)
            if isinstance(result, str):
                for ev in self._terminal_events(
                    binding, msg_id="", finish_reason="error", duration_ms=duration_ms,
                    diagnostic=core.DiagnosticEvent(code="one_shot_http_error", message=result),
                ):
                    yield ev
                return
            async for ev in self._handle_payload(result, schema, binding, api_key=api_key, duration_ms=duration_ms):
                yield ev

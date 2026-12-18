"""Stateless 1-2 turn OpenAI-compatible HTTP backend for committed review (#2114).

Maintains a pooled HTTP/2 ``httpx.AsyncClient`` across attempts. Sends ``POST /chat/completions``
with strict ``json_schema`` output and zero tools; when turn 1 returns ``need_more_context`` with
bounded ``paths``/``symbols`` and a ``context_resolver`` is attached, resolves frozen context locally
and sends one turn-2 completion on the same message prefix before escalating to multi-turn.
Strictly lazy: ``daydream/backends/__init__.py`` never imports it and ``httpx`` loads on execute.
"""

from __future__ import annotations

import math
import os
import time
import uuid
from contextlib import suppress
from dataclasses import dataclass, field
from types import MappingProxyType
from typing import TYPE_CHECKING
from urllib.parse import urlsplit, urlunsplit

import anyio
from pydantic import TypeAdapter, ValidationError

from daydream import backends as core, clock
from daydream.backends._openai_wire import (
    ONE_SHOT_RULE_SCHEMAS,
    ONE_SHOT_SCHEMAS,
    REASONING_EFFORTS,
    ContextNeed,
    OneShotChallengeSubmission,
    OneShotDiscoverySubmission,
    apply_reasoning_effort,
    borrow_transport,
    decode_one_shot_content,
    extract_choice,
    extract_dispatch_token,
    has_http2,
    nested_int,
    nonneg_int,
    prompts_for_schema,
    read_bounded_body,
    require_bool,
    require_nonblank,
    require_positive_int,
    validate_endpoint_url,
    validate_headers,
    validate_reasoning_effort,
)
from daydream.backends.driver import current_lifecycle
from daydream.host_tools import NATIVE_SUBMIT, HostToolBinding, HostToolEndpoint, HostToolFatal, HostToolRejected
from daydream.json_utils import canonical_json
from daydream.pricing import compute_cost_from_totals, effective_prices
from daydream.redaction import is_sensitive_key, redact_text, scrub_literals
from daydream.retry import RetryPolicy

if TYPE_CHECKING:
    from collections.abc import AsyncGenerator, Callable, Mapping
    from pathlib import Path

    import httpx

    from daydream.host_tool_state import JsonObject

__all__ = [
    "ONE_SHOT_MAX_RESPONSE_BYTES", "ONE_SHOT_RULE_SCHEMAS", "ONE_SHOT_SCHEMAS", "ONE_SHOT_SEARCH_GUIDANCE",
    "REASONING_EFFORTS", "ContextNeed", "OneShotChallengeSubmission", "OneShotConfig",
    "OneShotDiscoverySubmission", "OneShotHttpBackend",
]

_JSON_DICT: TypeAdapter[dict[str, object]] = TypeAdapter(dict[str, object])
ONE_SHOT_MAX_RESPONSE_BYTES = 512 * 1024
ONE_SHOT_SEARCH_GUIDANCE = (
    "One-shot review mode: no shell or file-read tools are attached. Use only the supplied diff and verified "
    "context blocks; if essential context is missing, return need_more_context with exact paths/symbols instead "
    "of guessing."
)


@dataclass(frozen=True, kw_only=True)
class _OneShotTransport:
    """Optional HTTP transport override, extra headers, and reasoning effort."""
    transport: httpx.AsyncBaseTransport | None = field(default=None, repr=False, compare=False)
    headers: Mapping[str, str] = field(default_factory=dict, repr=False, compare=False)
    reasoning_effort: str | None = None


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
        if type(self.timeout_s) not in {int, float} or not math.isfinite(self.timeout_s) or self.timeout_s <= 0:
            raise ValueError("one-shot timeout_s must be a finite positive number")
        require_positive_int(self.max_discovery_targets, "max_discovery_targets")
        require_positive_int(self.max_discovery_bytes, "max_discovery_bytes")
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

    def bind_identity(self) -> dict[str, object]:
        """Sanitized endpoint identity (scheme, host, port, path only), model and provider — never credentials."""
        parsed = urlsplit(self.endpoint_url)
        host = parsed.hostname or ""
        netloc = (f"[{host}]" if ":" in host else host) + ("" if parsed.port is None else f":{parsed.port}")
        return {"endpoint_url": urlunsplit((parsed.scheme, netloc, parsed.path, "", "")),
                "model": self.model, "provider": self.provider,
                **({} if self.reasoning_effort is None else {"reasoning_effort": self.reasoning_effort})}


def _estimate_cost(model: str, response_model: object, usage: core.TokenUsage,
                   env: Mapping[str, str] | None) -> float | None:
    if usage.input_tokens is None or usage.output_tokens is None:
        return None
    prices = effective_prices(env)
    candidates = (model, response_model) if isinstance(response_model, str) else (model,)
    return next((c for name in candidates if (c := compute_cost_from_totals(
        name, total_input_tokens=usage.input_tokens, cached_input_tokens=usage.cached_tokens or 0,
        output_tokens=usage.output_tokens, prices=prices)) is not None), None)


def _escalated_diagnostic(need: ContextNeed) -> core.DiagnosticEvent:
    return core.DiagnosticEvent(code="one_shot_escalated", message=need.reason,
                                metadata={"paths": list(need.paths), "symbols": list(need.symbols)})


@dataclass
class _TurnState:
    request: core.AgentRequest
    binding: HostToolBinding
    schema: JsonObject
    api_key: str | None
    messages: list[dict[str, str]]
    total_ms: float = 0.0
    prev_id: str = ""
    continue_turn: bool = False


class OneShotHttpBackend:
    """Pooled 1-2 turn OpenAI-compatible HTTP adapter implementing ``daydream.backends.Backend``."""

    input_transport = core.InputTransport.DIFF_REFERENCE

    def __init__(
        self, config: OneShotConfig, *, env: Mapping[str, str] | None = None,
        context_resolver: Callable[[ContextNeed, str, float | None], str | None] | None = None,
    ) -> None:
        self._config, self.model, self._context_resolver = config, config.model, context_resolver
        self._env = None if env is None else MappingProxyType(dict(env))
        self.capabilities = core.BackendCapabilities(
            host_tools=True, review_instructions=True, search_guidance=ONE_SHOT_SEARCH_GUIDANCE,
            retry=RetryPolicy(attempts=0, base_delay_s=0.0, max_delay_s=0.0),
        )
        self._client: httpx.AsyncClient | None = None
        self._closed = False

    def bind_review_context(self, original_source: Path) -> dict[str, object]:
        del original_source  # stateless HTTP adapter reads only supplied prompts and verified context
        return {"backend": "one_shot_http", **self._config.bind_identity()}

    def _ensure_client(self) -> httpx.AsyncClient:
        import httpx  # noqa: PLC0415 -- keep httpx lazy until one-shot execution

        if self._client is None or self._client.is_closed:
            transport = None if self._config.transport is None else borrow_transport(self._config.transport)
            self._client = httpx.AsyncClient(
                transport=transport,
                http2=transport is None and has_http2(),
                limits=httpx.Limits(max_connections=20, max_keepalive_connections=10),
                follow_redirects=False,
            )
        return self._client

    async def cancel(self) -> None:
        """Close the pooled HTTP client cleanly."""
        self._closed = True
        client, self._client = self._client, None
        if client is not None:
            with anyio.CancelScope(shield=True), suppress(Exception):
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
        in_t, out_t = nonneg_int(raw.get("prompt_tokens")), nonneg_int(raw.get("completion_tokens"))
        cached = nested_int(raw, "prompt_tokens_details", "cached_tokens")
        reason = nested_int(raw, "completion_tokens_details", "reasoning_tokens")
        if in_t is out_t is cached is reason is None:
            return None
        usage = core.TokenUsage(input_tokens=in_t, output_tokens=out_t, cached_tokens=cached, reasoning_tokens=reason)
        cost = _estimate_cost(self.model, payload.get("model"), usage, self._env)
        return core.UsageEvent(scope="turn", usage=usage, cost_usd=cost,
                               cost_source="estimated" if cost is not None else None,
                               model_name=self.model, provider_name=self._config.provider, message_id=msg_id)

    def _terminal_events(  # noqa: PLR0913 -- bundles final turn + result fields once
        self, binding: HostToolBinding, *, msg_id: str, finish_reason: str | None, turn_ms: float | None,
        total_ms: float | None, structured_output: JsonObject | None = None,
        diagnostic: core.DiagnosticEvent | None = None, usage: core.UsageEvent | None = None,
    ) -> list[core.AgentEvent]:
        binding.native_settled = True
        provider = self._config.provider
        return [*([] if diagnostic is None else [diagnostic]),
                *([] if usage is None else [usage]),
                core.TurnEndEvent(message_id=msg_id, finish_reason=finish_reason, model_name=self.model,
                                  provider_name=provider, duration_ms=turn_ms),
                core.ResultEvent(structured_output=structured_output, continuation=None, model_name=self.model,
                                 provider_name=provider, finish_reason=finish_reason,
                                 duration_ms=total_ms, duration_api_ms=total_ms)]

    async def _post_completion(
        self, messages: list[dict[str, str]], schema: JsonObject, binding: HostToolBinding, api_key: str | None
    ) -> tuple[dict[str, object] | str, float]:
        import httpx  # noqa: PLC0415 -- keep httpx lazy until one-shot execution

        remaining_s = binding.deadline - clock.monotonic()
        if remaining_s <= 0:
            raise binding.fail(HostToolFatal(
                "Host-tool absolute deadline expired", code="deadline_expired", preacceptance=True))
        body: dict[str, object] = {
            "model": self.model, "temperature": 0, "messages": messages,
            "response_format": {"type": "json_schema",
                                "json_schema": {"name": "structured_output", "strict": True, "schema": schema}},
        }
        apply_reasoning_effort(body, provider=self._config.provider, endpoint_url=self._config.endpoint_url,
                               effort=self._config.reasoning_effort)
        if self._closed:
            return "One-shot HTTP client closed", 0.0
        client, wait_s = self._ensure_client(), min(self._config.timeout_s, remaining_s)
        hdrs, started_ns = self._request_headers(api_key), time.monotonic_ns()
        try:
            with anyio.fail_after(wait_s):
                async with client.stream("POST", self._endpoint_url(), json=body, headers=hdrs, timeout=wait_s) as resp:
                    raw = await read_bounded_body(resp, ONE_SHOT_MAX_RESPONSE_BYTES)
        except (httpx.HTTPError, TimeoutError) as exc:
            wall_expired = clock.monotonic() >= binding.deadline or (
                isinstance(exc, TimeoutError) and remaining_s <= self._config.timeout_s)
            if isinstance(exc, (httpx.TimeoutException, TimeoutError)) and wall_expired:
                raise binding.fail(HostToolFatal(
                    "Host-tool absolute deadline expired", code="deadline_expired", preacceptance=True)) from exc
            raw = f"{type(exc).__name__}: {exc}"
        elapsed = (time.monotonic_ns() - started_ns) / 1_000_000
        if isinstance(raw, str):
            return self._safe_error(raw, api_key), elapsed
        try:
            return _JSON_DICT.validate_json(raw), elapsed
        except ValidationError as exc:
            return self._safe_error(f"Invalid JSON response: {exc}", api_key), elapsed

    @staticmethod
    async def _validate_binding(binding: HostToolBinding) -> None:
        if binding.validate is None:
            return
        try:
            await anyio.to_thread.run_sync(binding.validate)
        except Exception as exc:
            raise binding.fail(exc if isinstance(exc, HostToolFatal) else HostToolFatal(
                "Captured review input is unavailable", code="input_unavailable", preacceptance=True)) from exc
        binding.validated = True

    async def _admit_submission(  # noqa: PLR0913 -- mirrors terminal event metadata
        self, binding: HostToolBinding, submission_payload: JsonObject, *, msg_id: str,
        finish_reason: str | None, turn_ms: float, total_ms: float, usage: core.UsageEvent | None = None,
    ) -> AsyncGenerator[core.AgentEvent]:
        admitted, diag = None, None
        try:
            await self._validate_binding(binding)
            call_id = f"oneshot:{uuid.uuid4().hex[:16]}"
            yield core.ToolStartEvent(id=call_id, name=NATIVE_SUBMIT, input=submission_payload)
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
        except Exception:
            if usage is not None:
                yield usage
            raise
        for ev in self._terminal_events(binding, msg_id=msg_id, finish_reason=finish_reason, turn_ms=turn_ms,
                                        total_ms=total_ms, structured_output=admitted, diagnostic=diag, usage=usage):
            yield ev

    def _decode_turn(
        self, payload: dict[str, object], schema: JsonObject, *, api_key: str | None
    ) -> tuple[JsonObject | None, ContextNeed | None, core.DiagnosticEvent | None, str | None, str | None]:
        content, finish_reason = extract_choice(payload)
        if content is None:
            return (None, None, core.DiagnosticEvent(code="one_shot_http_error",
                                                     message="Missing choices[0].message.content"), None, "error")
        try:
            submission, need = decode_one_shot_content(content, schema)
        except (TypeError, ValueError, ValidationError) as exc:
            return (None, None, core.DiagnosticEvent(code="one_shot_invalid_output",
                                                     message=self._safe_error(str(exc), api_key)),
                    content, finish_reason)
        return submission, need, None, content, finish_reason

    async def _resolve_followup(
        self, turn: int, need: ContextNeed | None, content: str | None, state: _TurnState,
    ) -> tuple[ContextNeed, str, str] | None:
        if (self._closed or turn != 1 or need is None or content is None or self._context_resolver is None
                or not (need.paths or need.symbols)
                or (remaining_s := state.binding.deadline - clock.monotonic()) <= 0):
            return None
        token = extract_dispatch_token(state.request.instructions)
        followup = await anyio.to_thread.run_sync(self._context_resolver, need, token, remaining_s)
        return (need, content, followup) if followup and not self._closed else None

    def _fulfill_events(
        self, need: ContextNeed, followup: str, *, msg_id: str, finish: str | None,
        duration_ms: float, usage: core.UsageEvent | None,
    ) -> list[core.AgentEvent]:
        return [
            core.DiagnosticEvent(
                code="one_shot_context_fulfilled", message=need.reason,
                metadata={"paths": list(need.paths), "symbols": list(need.symbols),
                          "followup_bytes": len(followup.encode())}),
            *([] if usage is None else [usage]),
            core.TurnEndEvent(message_id=msg_id, finish_reason=finish, model_name=self.model,
                              provider_name=self._config.provider, duration_ms=duration_ms),
        ]

    def _next_msg_id(self, payload: dict[str, object], turn: int, state: _TurnState) -> str:
        raw_id = raw if isinstance(raw := payload.get("id"), str) else ""
        msg_id = f"{raw_id}:2" if turn == 2 and raw_id and raw_id == state.prev_id else raw_id
        state.prev_id = raw_id
        return msg_id

    async def _step_payload(
        self, turn: int, state: _TurnState, payload: dict[str, object], duration_ms: float,
    ) -> AsyncGenerator[core.AgentEvent]:
        msg_id = self._next_msg_id(payload, turn, state)
        usage = self._usage_event(payload, msg_id)
        submission, need, diag, content, finish = self._decode_turn(payload, state.schema, api_key=state.api_key)
        if submission is not None:
            async for ev in self._admit_submission(
                state.binding, submission, msg_id=msg_id, finish_reason=finish,
                turn_ms=duration_ms, total_ms=state.total_ms, usage=usage,
            ):
                yield ev
            return
        if (resolved := await self._resolve_followup(turn, need, content, state)) is not None:
            for ev in self._fulfill_events(resolved[0], resolved[2], msg_id=msg_id, finish=finish,
                                           duration_ms=duration_ms, usage=usage):
                yield ev
            state.messages.extend([{"role": "assistant", "content": resolved[1]},
                                   {"role": "user", "content": resolved[2]}])
            state.continue_turn = True
            return
        final_diag = diag or (None if need is None else _escalated_diagnostic(need))
        for ev in self._terminal_events(state.binding, msg_id=msg_id, finish_reason=finish, turn_ms=duration_ms,
                                        total_ms=state.total_ms, diagnostic=final_diag, usage=usage):
            yield ev

    async def _run_turns(
        self, request: core.AgentRequest, binding: HostToolBinding, schema: JsonObject, api_key: str | None,
        *, prompts: tuple[str, str],
    ) -> AsyncGenerator[core.AgentEvent]:
        state = _TurnState(
            request=request, binding=binding, schema=schema, api_key=api_key,
            messages=[{"role": "system", "content": prompts[0]}, {"role": "user", "content": prompts[1]}])
        for turn in (1, 2):
            state.continue_turn = False
            result, duration_ms = await self._post_completion(state.messages, schema, binding, api_key)
            state.total_ms += duration_ms
            if isinstance(result, str):
                for ev in self._terminal_events(
                    binding, msg_id="", finish_reason="error", turn_ms=duration_ms, total_ms=state.total_ms,
                    diagnostic=core.DiagnosticEvent(code="one_shot_http_error", message=result),
                ):
                    yield ev
                return
            async for ev in self._step_payload(turn, state, result, duration_ms):
                yield ev
            if not state.continue_turn:
                return

    async def _execute(self, request: core.AgentRequest, binding: HostToolBinding, schema: JsonObject
                       ) -> AsyncGenerator[core.AgentEvent]:
        if (lifecycle := current_lifecycle()) is not None:
            lifecycle.activate("one_shot_http")
        prompts = prompts_for_schema(request.instructions, request.prompt, schema, ONE_SHOT_SEARCH_GUIDANCE)
        binding.prompt_bytes = len(f"{prompts[0]}{prompts[1]}".encode())
        yield core.RequestEvent(
            prompt=prompts[1], system_prompt=None if request.instructions is None else prompts[0],
            model_name=self.model, provider_name=self._config.provider,
            reasoning_effort=self._config.reasoning_effort, output_schema=schema, tools=[],
            controls=core.RequestControls(backend="one_shot_http", read_only=True, persist_session=False,
                                          tool_count=0, native_schema=True, host_tools=True))
        api_key = self._config.resolve_api_key(self._env)
        async with binding.attempt(HostToolEndpoint) as endpoint:
            endpoint.ready = True
            async for ev in self._run_turns(request, binding, schema, api_key, prompts=prompts):
                yield ev

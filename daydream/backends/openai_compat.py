"""Stateless 1-2 turn OpenAI-compatible HTTP backend for committed review (#2114).

Maintains a pooled HTTP/2 ``httpx.AsyncClient`` across attempts. Sends ``POST /chat/completions``
with strict ``json_schema`` output and zero tools; when turn 1 returns ``need_more_context`` with
bounded ``paths``/``symbols`` and a ``context_resolver`` is attached, resolves frozen context locally
and sends one turn-2 completion on the same message prefix before escalating to multi-turn.
Strictly lazy: ``daydream/backends/__init__.py`` never imports it and ``httpx`` loads on execute.
"""

from __future__ import annotations

import time
import uuid
import weakref
from contextlib import suppress
from dataclasses import dataclass
from types import MappingProxyType
from typing import TYPE_CHECKING

import anyio
from pydantic import TypeAdapter, ValidationError

from daydream import backends as core, clock
from daydream.backends._openai_wire import (
    ONE_SHOT_RULE_SCHEMAS,
    ONE_SHOT_SCHEMAS,
    REASONING_EFFORTS,
    CompletionResult,
    ContextNeed,
    OneShotChallengeSubmission,
    OneShotConfig,
    OneShotDiscoverySubmission,
    ResponseMeta,
    apply_reasoning_effort,
    borrow_transport,
    decode_one_shot_content,
    extract_choice,
    extract_dispatch_token,
    has_http2,
    http_status_reason,
    is_openrouter,
    prompts_for_schema,
    read_bounded_body,
    response_generation,
    safe_response_headers,
    unresolved_reason,
    usage_event_from_payload,
)
from daydream.backends.driver import current_lifecycle
from daydream.config import OPENROUTER_APP_HEADERS
from daydream.host_tools import NATIVE_SUBMIT, HostToolBinding, HostToolEndpoint, HostToolFatal, HostToolRejected
from daydream.json_utils import canonical_json
from daydream.redaction import redact_text, scrub_literals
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
        self._escalation_reasons: weakref.WeakKeyDictionary[HostToolBinding, str] = weakref.WeakKeyDictionary()

    def bind_review_context(self, original_source: Path) -> dict[str, object]:
        del original_source  # stateless HTTP adapter reads only supplied prompts and verified context
        return {"backend": "one_shot_http", **self._config.bind_identity()}

    def take_escalation_reason(self, binding: HostToolBinding) -> str | None:
        """Return and clear the last escalation cause classified for *binding*."""
        return self._escalation_reasons.pop(binding, None)

    def _record_escalation_reason(self, binding: HostToolBinding, reason: str) -> None:
        self._escalation_reasons[binding] = reason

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
        return redact_text(scrub_literals(message, self._config.secret_literals(api_key)))[:512]

    def _deadline_expired(self, binding: HostToolBinding) -> HostToolFatal:
        self._record_escalation_reason(binding, "timeout")
        return binding.fail(HostToolFatal(
            "Host-tool absolute deadline expired", code="deadline_expired", preacceptance=True))

    def _request_headers(self, api_key: str | None) -> httpx.Headers:
        import httpx  # noqa: PLC0415 -- keep httpx lazy until one-shot execution

        app = OPENROUTER_APP_HEADERS if is_openrouter(self._config.provider, self._config.endpoint_url) else {}
        headers = httpx.Headers({"Content-Type": "application/json", **app})
        headers.update(self._config.headers)
        if api_key is not None:
            headers["Authorization"] = f"Bearer {api_key}"
        return headers

    def _usage_event(self, payload: dict[str, object], msg_id: str) -> core.UsageEvent | None:
        return usage_event_from_payload(
            payload, model=self.model, provider=self._config.provider, msg_id=msg_id, env=self._env)

    def _terminal_events(  # noqa: PLR0913 -- bundles final turn + result fields once
        self, binding: HostToolBinding, *, msg_id: str, finish_reason: str | None, turn_ms: float | None,
        total_ms: float | None, structured_output: JsonObject | None = None,
        diagnostic: core.DiagnosticEvent | None = None, generation: JsonObject | None = None,
    ) -> list[core.AgentEvent]:
        binding.native_settled = True
        provider = self._config.provider
        return [*([] if diagnostic is None else [diagnostic]),
                core.TurnEndEvent(message_id=msg_id, finish_reason=finish_reason, model_name=self.model,
                                  provider_name=provider, duration_ms=turn_ms, generation=generation),
                core.ResultEvent(structured_output=structured_output, continuation=None, model_name=self.model,
                                 provider_name=provider, finish_reason=finish_reason,
                                 duration_ms=total_ms, duration_api_ms=total_ms)]

    async def _post_completion(
        self, messages: list[dict[str, str]], schema: JsonObject, binding: HostToolBinding, api_key: str | None
    ) -> CompletionResult:
        import httpx  # noqa: PLC0415 -- keep httpx lazy until one-shot execution

        remaining_s = binding.deadline - clock.monotonic()
        if remaining_s <= 0:
            raise self._deadline_expired(binding)
        body: dict[str, object] = {
            "model": self.model, "temperature": 0, "messages": messages,
            "response_format": {"type": "json_schema",
                                "json_schema": {"name": "structured_output", "strict": True, "schema": schema}},
        }
        apply_reasoning_effort(body, provider=self._config.provider, endpoint_url=self._config.endpoint_url,
                               effort=self._config.reasoning_effort)
        if self._closed:
            self._record_escalation_reason(binding, "other")
            return CompletionResult(None, "One-shot HTTP client closed", 0.0)
        client, wait_s = self._ensure_client(), min(self._config.timeout_s, remaining_s)
        hdrs, started_ns = self._request_headers(api_key), time.monotonic_ns()
        response: ResponseMeta | None = None
        raw: bytes | str = b""
        try:
            with anyio.fail_after(wait_s):
                async with client.stream("POST", self._endpoint_url(), json=body, headers=hdrs, timeout=wait_s) as resp:
                    literals = self._config.secret_literals(api_key)
                    headers, truncated = safe_response_headers(resp.headers, literals=literals)
                    response = ResponseMeta(resp.status_code, headers, truncated)
                    raw = await read_bounded_body(resp, ONE_SHOT_MAX_RESPONSE_BYTES)
        except (httpx.HTTPError, TimeoutError) as exc:
            return self._transport_failure(
                exc, binding=binding, api_key=api_key, started_ns=started_ns,
                remaining_s=remaining_s, response=response)
        return self._completion_result(
            raw, response, binding=binding, api_key=api_key, started_ns=started_ns)

    def _transport_failure(
        self, exc: httpx.HTTPError | TimeoutError, *, binding: HostToolBinding, api_key: str | None,
        started_ns: int, remaining_s: float, response: ResponseMeta | None,
    ) -> CompletionResult:
        import httpx  # noqa: PLC0415 -- keep httpx lazy until one-shot execution

        elapsed = (time.monotonic_ns() - started_ns) / 1_000_000
        wall_expired = clock.monotonic() >= binding.deadline or (
            isinstance(exc, TimeoutError) and remaining_s <= self._config.timeout_s)
        timed_out = isinstance(exc, (httpx.TimeoutException, TimeoutError))
        if timed_out and wall_expired:
            raise self._deadline_expired(binding) from exc
        self._record_escalation_reason(binding, "timeout" if timed_out else "other")
        return CompletionResult(
            None, self._safe_error(f"{type(exc).__name__}: {exc}", api_key), elapsed, response)

    def _completion_result(
        self, raw: bytes | str, response: ResponseMeta | None, *, binding: HostToolBinding,
        api_key: str | None, started_ns: int,
    ) -> CompletionResult:
        elapsed = (time.monotonic_ns() - started_ns) / 1_000_000
        assert response is not None
        if isinstance(raw, str):
            reason = http_status_reason(response.status) if response.status != 200 else "other"
            self._record_escalation_reason(binding, reason)
            return CompletionResult(None, self._safe_error(raw, api_key), elapsed, response)
        try:
            payload = _JSON_DICT.validate_json(raw)
        except ValidationError as exc:
            reason = http_status_reason(response.status) if response.status not in (None, 200) else "invalid_json"
            self._record_escalation_reason(binding, reason)
            return CompletionResult(
                None, self._safe_error(f"Invalid JSON response: {exc}", api_key), elapsed, response)
        return CompletionResult(payload, None, elapsed, response)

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

    async def _admit_submission(  # noqa: PLR0913 -- bundles final turn + submission fields once
        self, binding: HostToolBinding, submission_payload: JsonObject, *, msg_id: str,
        finish_reason: str | None, turn_ms: float, total_ms: float, generation: JsonObject | None = None,
    ) -> AsyncGenerator[core.AgentEvent]:
        admitted, diag = None, None
        try:
            await self._validate_binding(binding)
        except HostToolFatal as exc:
            self._record_escalation_reason(binding, "timeout" if exc.code == "deadline_expired" else "other")
            raise
        call_id = f"oneshot:{uuid.uuid4().hex[:16]}"
        yield core.ToolStartEvent(id=call_id, name=NATIVE_SUBMIT, input=submission_payload)
        try:
            binding.admit(call_id, NATIVE_SUBMIT, submission_payload, terminal=True)
            admitted = binding.submit(call_id, submission_payload)
        except HostToolFatal as exc:
            self._record_escalation_reason(binding, "timeout" if exc.code == "deadline_expired" else "other")
            raise
        except (HostToolRejected, ValidationError) as exc:
            self._record_escalation_reason(binding, "host_tool_rejected")
            yield core.ToolResultEvent(id=call_id, output=str(exc), is_error=True)
            diag = core.DiagnosticEvent(code="one_shot_rejected", message=str(exc))
        else:
            yield core.ToolResultEvent(id=call_id, output=canonical_json(admitted), is_error=False)
        finally:
            binding.validated = False
        for ev in self._terminal_events(binding, msg_id=msg_id, finish_reason=finish_reason, turn_ms=turn_ms,
                                        total_ms=total_ms, structured_output=admitted, diagnostic=diag,
                                        generation=generation):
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
                or not (need.paths or need.symbols)):
            return None
        if (remaining_s := state.binding.deadline - clock.monotonic()) <= 0:
            raise self._deadline_expired(state.binding)
        token = extract_dispatch_token(state.request.instructions)
        followup = await anyio.to_thread.run_sync(self._context_resolver, need, token, remaining_s)
        return (need, content, followup) if followup and not self._closed else None

    def _fulfill_events(
        self, need: ContextNeed, followup: str, *, msg_id: str, finish: str | None, duration_ms: float,
        generation: JsonObject | None = None,
    ) -> list[core.AgentEvent]:
        return [
            core.DiagnosticEvent(
                code="one_shot_context_fulfilled", message=need.reason,
                metadata={"paths": list(need.paths), "symbols": list(need.symbols),
                          "followup_bytes": len(followup.encode())}),
            core.TurnEndEvent(message_id=msg_id, finish_reason=finish, model_name=self.model,
                              provider_name=self._config.provider, duration_ms=duration_ms,
                              generation=generation),
        ]

    def _next_msg_id(self, payload: dict[str, object], turn: int, state: _TurnState) -> str:
        raw_id = raw if isinstance(raw := payload.get("id"), str) else ""
        msg_id = f"{raw_id}:2" if turn == 2 and raw_id and raw_id == state.prev_id else raw_id
        state.prev_id = raw_id
        return msg_id

    async def _step_payload(
        self, turn: int, state: _TurnState, completion: CompletionResult, duration_ms: float,
    ) -> AsyncGenerator[core.AgentEvent]:
        payload = completion.payload
        assert payload is not None
        generation = response_generation(completion.response, payload,
                                         literals=self._config.secret_literals(state.api_key))
        msg_id = self._next_msg_id(payload, turn, state)
        if (usage := self._usage_event(payload, msg_id)) is not None:
            yield usage
        submission, need, diag, content, finish = self._decode_turn(payload, state.schema, api_key=state.api_key)
        if submission is not None:
            async for ev in self._admit_submission(
                state.binding, submission, msg_id=msg_id, finish_reason=finish,
                turn_ms=duration_ms, total_ms=state.total_ms, generation=generation,
            ):
                yield ev
            return
        if (resolved := await self._resolve_followup(turn, need, content, state)) is not None:
            for ev in self._fulfill_events(resolved[0], resolved[2], msg_id=msg_id, finish=finish,
                                           duration_ms=duration_ms, generation=generation):
                yield ev
            state.messages.extend([{"role": "assistant", "content": resolved[1]},
                                   {"role": "user", "content": resolved[2]}])
            state.continue_turn = True
            return
        reason = unresolved_reason(diag, need, completion.response)
        if reason is not None:
            self._record_escalation_reason(state.binding, reason)
        final_diag = diag or (None if need is None else _escalated_diagnostic(need))
        for ev in self._terminal_events(state.binding, msg_id=msg_id, finish_reason=finish, turn_ms=duration_ms,
                                        total_ms=state.total_ms, diagnostic=final_diag, generation=generation):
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
            completion = await self._post_completion(state.messages, schema, binding, api_key)
            duration_ms = completion.duration_ms
            state.total_ms += duration_ms
            if completion.error is not None:
                generation = response_generation(
                    completion.response, literals=self._config.secret_literals(api_key))
                for ev in self._terminal_events(
                    binding, msg_id="", finish_reason="error", turn_ms=duration_ms, total_ms=state.total_ms,
                    diagnostic=core.DiagnosticEvent(code="one_shot_http_error", message=completion.error),
                    generation=generation,
                ):
                    yield ev
                return
            async for ev in self._step_payload(turn, state, completion, duration_ms):
                yield ev
            if not state.continue_turn:
                return

    async def _execute(self, request: core.AgentRequest, binding: HostToolBinding, schema: JsonObject
                       ) -> AsyncGenerator[core.AgentEvent]:
        self._escalation_reasons.pop(binding, None)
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
        try:
            async with binding.attempt(
                lambda b: HostToolEndpoint(b, on_ready=None if lifecycle is None else lifecycle.ready)
            ) as endpoint:
                endpoint.ready = True
                async for ev in self._run_turns(request, binding, schema, api_key, prompts=prompts):
                    yield ev
        except HostToolFatal as exc:
            self._record_escalation_reason(binding, "timeout" if exc.code == "deadline_expired" else "other")
            raise

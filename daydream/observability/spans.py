"""Portable workflow span scopes and the OTel projection of a reduced attempt.

:class:`OtelTraceSink` reduces no backend events: the evidence accumulator owns that, and this
sink only renders its tool pairing, usage and transcript as spans and attributes.
"""

from __future__ import annotations

import logging
import re
from contextlib import AbstractContextManager, asynccontextmanager
from contextvars import ContextVar, Token
from dataclasses import asdict
from importlib.metadata import version
from types import MappingProxyType
from typing import TYPE_CHECKING, cast

import anyio
from opentelemetry import trace
from opentelemetry.context import Context
from opentelemetry.trace import SpanKind, Status, StatusCode

from daydream.diagnostics import exception_text, has_unicode_controls
from daydream.evidence.lifecycle import TRACE_EVENT
from daydream.evidence.models import JsonObject, TraceSink
from daydream.evidence.recorder import get_current_recorder
from daydream.observability.config import ObservabilityConfig, ObservabilityError, TraceExporterFactory
from daydream.observability.runtime import Contained, TraceSession, bind_session, current_session
from daydream.redaction import redact_structured_text
from daydream.review_budget import ReasonCode

if TYPE_CHECKING:
    from collections.abc import AsyncIterator, Mapping
    from types import TracebackType

    from opentelemetry.util.types import AttributeValue
    from pydantic import JsonValue

    from daydream.backends import DiagnosticEvent, RequestEvent, ToolResultEvent, ToolStartEvent
    from daydream.evidence.accumulator import AttemptAccumulator
    from daydream.review_budget import StopRecord

_logger = logging.getLogger(__name__)
_NO_ATTRIBUTES: Mapping[str, object] = MappingProxyType({})
_scope_attributes: ContextVar[Mapping[str, object]] = ContextVar("daydream_trace_attributes", default=_NO_ATTRIBUTES)
# Only nested agent scopes create subagent attribution; retries and siblings do not.
_agent_depth: ContextVar[int] = ContextVar("daydream_agent_depth", default=0)
_PRIVATE_PATH = re.compile(r"^(?:/|\\\\|~|[A-Za-z]:[\\/]|home/|Users/)")
_INHERITED = frozenset({
    "daydream.run.id", "daydream.session.id", "daydream.trajectory.id", "daydream.trajectory.descriptor",
    "daydream.flow", "daydream.step", "daydream.phase", "daydream.iteration", "daydream.backend", "daydream.attempt",
    "daydream.agent.name", "traceloop.association.properties.daydream_run_id",
    "traceloop.association.properties.session_id"})
_USAGE = {"prompt": "gen_ai.usage.input_tokens", "completion": "gen_ai.usage.output_tokens",
          "cached": "gen_ai.usage.cache_read.input_tokens", "reasoning": "gen_ai.usage.reasoning.output_tokens",
          "cache_creation": "gen_ai.usage.cache_creation.input_tokens", "cost": "gen_ai.usage.cost"}
# Lifecycle evidence has a closed export surface independent of future snapshot additions.
_LIFECYCLE_FIELDS = frozenset({"attempt", "backend", "elapsed_s", "lines", "last_progress_s", "active_tools",
                               "terminal_s", "stdout_eof", "returncode", "expired"})


def admit_observed_identity_list(values: object, *, max_chars: int) -> tuple[tuple[str, ...] | None, str | None]:
    """Ordered distinct bounded labels without controls, credentials or private paths; never a partial list."""
    if values is None:
        return None, None
    if not isinstance(values, (list, tuple)) or not all(
            isinstance(value, str) and 0 < len(value) <= max_chars and not has_unicode_controls(value)
            and redact_structured_text(value) == value and _PRIVATE_PATH.match(value) is None for value in values):
        return None, "config_list_member_unsafe"
    distinct = tuple(dict.fromkeys(values))
    return (None, "config_list_overflow") if len(distinct) > 16 else (distinct, None)


def session_identity_attributes(session_id: str) -> dict[str, str]:
    """The run's root evidence identity, shared by the run span and every later scope."""
    return {"daydream.session.id": session_id, "daydream.trajectory.id": session_id,
            "traceloop.association.properties.session_id": session_id}


def _inherit(attributes: Mapping[str, object]) -> Token[Mapping[str, object]]:
    return _scope_attributes.set({key: value for key, value in attributes.items()
                                  if key in _INHERITED and value is not None})


def associate_trajectory_identity(session_id: str) -> None:
    """Seed inherited session identity for scopes opened after root evidence association."""
    _inherit({**_scope_attributes.get(), **session_identity_attributes(session_id)})


def _reason_code(reason: str | None) -> str:
    """A bounded status description: a stop's public code or a fixed outcome, never free text."""
    return reason if reason is not None and reason in {"error", "cancelled", "interrupted", *ReasonCode} else "error"


def _record_failure(span: trace.Span, session: TraceSession, reason: str, error_type: str,
                    message: str | None = None) -> None:
    """OTel's portable error surface, without implicit raw exception capture."""
    code = _reason_code(reason)
    span.set_status(Status(StatusCode.ERROR, description=code))
    safe_type = session.policy.text(error_type)
    span.set_attribute("error.type", safe_type)
    attributes = {"exception.type": safe_type}
    if session.policy.capture_content:
        attributes["exception.message"] = session.policy.text(message if message is not None else code)
    span.add_event("exception", attributes)


def _fail_open(what: str) -> Contained:
    return Contained(f"Trace {what} failed; execution continues")


class SpanScope:
    """Small fail-open scope; application exceptions are never implicitly recorded."""

    def __init__(self, session: TraceSession | None, name: str, kind: str,
                 attributes: Mapping[str, object] | None = None) -> None:
        self.session, self.name, self.kind, self.attributes = session, name, kind, attributes or {}
        self.span: trace.Span | None = None
        self._context: AbstractContextManager[object] | None = None
        self._inherited: Token[Mapping[str, object]] | None = None
        self._depth: Token[int] | None = None

    def __enter__(self) -> SpanScope:
        if self.session is not None:
            with _fail_open("span initialization"):
                self._start(self.session)
        return self

    def _start(self, session: TraceSession) -> None:
        common = {**({} if self.kind == "run" else _scope_attributes.get()), **self.attributes,
                  "daydream.run.id": session.run_id,
                  "traceloop.association.properties.daydream_run_id": session.run_id}
        if (recorder := get_current_recorder()) is not None:
            common.update(session_identity_attributes(recorder.session_id),
                          **{"daydream.trajectory.id": recorder.trajectory_id,
                             "daydream.trajectory.descriptor": recorder.descriptor or None})
        self._inherited = _inherit(common)
        self.span = session.tracer.start_span(session.policy.text(self.name), kind=SpanKind.INTERNAL,
                                              context=Context() if self.kind == "run" else None)
        self._context = trace.use_span(self.span, end_on_exit=False, record_exception=False,
                                       set_status_on_exception=False)
        self._context.__enter__()
        if self.kind == "agent":
            depth = _agent_depth.get() + 1
            self._depth = _agent_depth.set(depth)
            common["daydream.agent.role"] = "root" if depth == 1 else "subagent"
            phase = self.attributes.get("daydream.phase")
            common["traceloop.entity.path"] = session.policy.text(f"daydream.agent.{phase}" if phase else self.name)
        elif self.kind == "run":
            name = session.policy.text(self.name)
            common.update({"traceloop.workflow.name": name, "traceloop.entity.path": name,
                           "traceloop.entity.version": version("daydream")})
        kind = {"run": "workflow", "agent": "agent", "tool": "tool"}.get(self.kind, "task")
        self.attrs({**common, "daydream.span.kind": self.kind, "traceloop.entity.name": self.name,
                    "traceloop.span.kind": kind})

    def attrs(self, attributes: Mapping[str, object]) -> None:
        if self.span is None or self.session is None:
            return
        with _fail_open("attribute recording"):
            for key, value in attributes.items():
                if value is not None:
                    self.span.set_attribute(key, _attribute(self.session, value))

    def content(self, key: str, value: object) -> None:
        if self.session is not None and self.session.policy.capture_content:
            self.attrs({key: self.session.policy.json(value)})

    def output(self, value: object) -> None:
        self.content("traceloop.entity.output", value)

    def finish(self, exit_code: int = 0, *, reason: str | None = None, error_type: str = "DaydreamError",
               message: str | None = None) -> None:
        self.attrs({"daydream.exit_code": exit_code,
                    "daydream.outcome": reason or ("success" if not exit_code else "error")})
        if self.span is not None and self.session is not None:
            with _fail_open("status recording"):
                if exit_code:
                    _record_failure(self.span, self.session, _reason_code(reason), error_type, message)
                else:
                    self.span.set_status(Status(StatusCode.OK))

    def __exit__(self, _exc_type: type[BaseException] | None, exc: BaseException | None,
                 _tb: TracebackType | None) -> None:
        with _fail_open("span finalization"):
            if exc is not None:
                text = exception_text(exc)
                message = text if text is not None else "[UNSERIALIZABLE_ERROR]"
                self.finish(1, reason="cancelled" if not isinstance(exc, Exception) else "error",
                            error_type=type(exc).__name__, message=message)
                self.content("daydream.error.message", message)
            if self._context is not None:
                self._context.__exit__(None, None, None)
            if self.span is not None:
                self.span.end()
        if self._depth is not None:
            _agent_depth.reset(self._depth)
        if self._inherited is not None:
            _scope_attributes.reset(self._inherited)


def _attribute(session: TraceSession, value: object) -> AttributeValue:
    """A policy-safe OTel attribute: a scalar, a homogeneous scalar array, or JSON text."""
    safe = session.policy.value(value)
    if isinstance(safe, (str, int, float, bool)) or (isinstance(safe, list) and all(
            type(item) is type(safe[0]) and type(item) in (str, int, float, bool) for item in safe)):
        return cast("AttributeValue", safe)
    return session.policy.json(safe)


def step_scope(name: str, *, iteration: object = None, phase: str | None = None) -> SpanScope:
    return SpanScope(current_session(), f"daydream.step.{name}", "step",
                     {"daydream.step": name, "daydream.phase": phase or name, "daydream.iteration": iteration})


def agent_scope(phase: str, *, backend: str, model: str | None = None) -> SpanScope:
    return SpanScope(current_session(), f"invoke_agent {phase}", "agent", {
        "daydream.phase": phase, "daydream.backend": backend, "daydream.configured.model": model,
        "daydream.agent.name": phase, "gen_ai.agent.name": phase, "gen_ai.operation.name": "invoke_agent"})


def record_active_event(name: str, attributes: Mapping[str, object]) -> None:
    """Add an event to the active span of the current tracing session."""
    if (session := current_session()) is not None:
        with _fail_open(f"event {name}"):
            trace.get_current_span().add_event(name, {key: session.policy.value(value)
                                                      for key, value in attributes.items() if value is not None})


def record_stop(stop: StopRecord) -> None:
    """A stop no agent span carries (a dispatch refused before any agent runs) as an active-span event."""
    record_active_event("daydream.stop", stop.attributes())


class OtelTraceSink(TraceSink):
    """Render one reduced attempt as its span, tool child spans and attributes."""

    def __init__(self, scope: SpanScope, session: TraceSession) -> None:
        self.scope, self.session = scope, session
        self.reason: str | None = None

    def request(self, event: RequestEvent) -> None:
        self.scope.attrs({**{f"daydream.request.config.{key}": value for key, value in asdict(event.controls).items()
                             if key != "backend"},
                          "gen_ai.request.model": event.model_name,
                          "gen_ai.request.reasoning_effort": event.reasoning_effort,
                          "daydream.request.timestamp": event.timestamp})

    def diagnostic(self, event: DiagnosticEvent) -> None:
        policy = self.session.policy
        attributes = {"daydream.backend_diagnostic.code": policy.text(event.code)}
        if policy.capture_content:
            attributes["daydream.backend_diagnostic.message"] = policy.text(event.message)
            attributes["daydream.backend_diagnostic.metadata"] = policy.json(event.metadata)
        if self.scope.span is not None:
            self.scope.span.add_event("daydream.backend_diagnostic", attributes)

    def tool_started(self, event: ToolStartEvent) -> object:
        # Tool spans are direct attempt children even when executions overlap.
        policy = self.session.policy
        span = self.session.tracer.start_span(policy.text(event.name), context=trace.set_span_in_context(
            self.scope.span) if self.scope.span else None)
        attributes = {**_scope_attributes.get(), "daydream.span.kind": "tool", "traceloop.span.kind": "tool",
                      "traceloop.entity.name": event.name, "gen_ai.operation.name": "execute_tool",
                      "gen_ai.tool.name": event.name, "gen_ai.tool.call.id": event.id,
                      "daydream.tool.started_at": event.timestamp}
        if policy.capture_content:
            attributes["traceloop.entity.input"] = policy.json(event.input)
        span.set_attributes({key: policy.value(value) for key, value in attributes.items() if value is not None})
        return span

    def tool_finished(self, handle: object, event: ToolResultEvent | None, reason: str) -> None:
        if not isinstance(handle, trace.Span):
            return
        policy = self.session.policy
        if event is not None:
            values = {"daydream.tool.error": event.is_error, "daydream.tool.status": event.status,
                      "daydream.tool.exit_code": event.exit_code, "daydream.tool.cancelled": event.cancelled,
                      "daydream.tool.truncated": event.truncated, "daydream.tool.completed_at": event.timestamp}
            if policy.capture_content:
                values["traceloop.entity.output"] = policy.json(event.output)
            handle.set_attributes({key: policy.value(value) for key, value in values.items() if value is not None})
        handle.set_attribute("daydream.outcome", reason)
        if reason == "success":
            handle.set_status(Status(StatusCode.OK))
        else:
            _record_failure(handle, self.session, reason, "ToolError",
                            event.output if event is not None and event.is_error else None)
        handle.end()

    def attributes(self, prefix: str, values: Mapping[str, object]) -> None:
        self.scope.attrs({f"{prefix}.{key}": value for key, value in values.items() if value is not None
                          and (prefix != "daydream.backend_lifecycle" or key in _LIFECYCLE_FIELDS)})

    def abort(self, reason: str) -> None:
        self.reason = reason
        self.scope.finish(1, reason=reason)

    def finish(self, attempt: AttemptAccumulator, error: BaseException | None) -> None:
        with _fail_open("attempt finalization"):
            self._usage(attempt)
            self._identity(attempt)
            if self.session.policy.capture_content:
                self._content(attempt)
            if error is None and self.reason is None:
                self.scope.finish()

    def _usage(self, attempt: AttemptAccumulator) -> None:
        """Exactly the usage this attempt charged to its document, with per-turn metadata."""
        usage = {attribute: getattr(attempt.usage, name) for name, attribute in _USAGE.items()}
        if attempt.usage.prompt is not None and attempt.usage.completion is not None:
            usage["gen_ai.usage.total_tokens"] = attempt.usage.prompt + attempt.usage.completion
        total = attempt.total
        self.scope.attrs({**usage, "daydream.turn_duration_ms": list(attempt.turn_durations_ms) or None,
                          "daydream.model_usage": None if total is None or total.models is None else {
                              key: asdict(value) for key, value in total.models.items()},
                          "daydream.message_usage": [{
                              "message_id": event.message_id, "model": event.model_name,
                              "provider": event.provider_name, "timestamp": event.timestamp,
                              "usage": {**{key: value for key, value in asdict(event.usage).items()
                                           if value is not None},
                                        **({} if event.cost_usd is None else {"cost_usd": event.cost_usd})}}
                              for event in attempt.message_usage] or None})

    def _admitted(self, labels: object, max_chars: int) -> list[str] | None:
        """Admit observed identity labels, recording a rejected list's code as a backend diagnostic."""
        admitted, diagnostic = admit_observed_identity_list(labels, max_chars=max_chars)
        if diagnostic is not None and self.scope.span is not None:
            self.scope.span.add_event("daydream.backend_diagnostic", {"daydream.backend_diagnostic.code": diagnostic})
        return list(admitted) if admitted else None

    def _identity(self, attempt: AttemptAccumulator) -> None:
        models, providers = self._admitted(attempt.models, 256), self._admitted(attempt.providers, 128)
        result, request = attempt.result, attempt.request
        # The scalar identities come from the admitted lists, so an unsafe label never crosses the boundary.
        provider = providers and providers[-1]
        self.scope.attrs({
            "daydream.models": models, "daydream.providers": providers,
            "gen_ai.response.model": models and models[-1],
            "gen_ai.provider.name": provider, "gen_ai.system": provider,
            "gen_ai.conversation.id": (result and result.session_id) or (request and request.session_id),
            "gen_ai.response.finish_reasons": None if attempt.finish_reason is None else [attempt.finish_reason],
            "daydream.duration_ms": result and result.duration_ms,
            "daydream.duration_api_ms": result and result.duration_api_ms})

    def _content(self, attempt: AttemptAccumulator) -> None:
        request, result = attempt.request, attempt.result
        if request is not None:
            fields = {"prompt": request.prompt, "system_prompt": request.system_prompt,
                      "output_schema": request.output_schema}
            self.scope.content("traceloop.entity.input",
                               {key: value for key, value in fields.items() if value is not None})
            self.scope.content("gen_ai.input.messages", [
                *([] if request.system_prompt is None else [
                    {"role": "system", "parts": [{"type": "text", "content": request.system_prompt}]}]),
                {"role": "user", "parts": [{"type": "text", "content": request.prompt}]}])
        agent_steps = [step for step in attempt.steps if step["source"] == "agent"]
        self.scope.content("gen_ai.output.messages", [message for step in agent_steps for message in _messages(step)])
        reasoning = "".join(_text(step, "reasoning_content") for step in agent_steps)
        if reasoning:
            self.scope.content("daydream.reasoning", reasoning)
        structured = None if result is None else result.structured_output
        self.scope.output(structured if structured is not None else "".join(_text(step, "message")
                                                                             for step in agent_steps))


def _text(step: JsonObject, key: str) -> str:
    value = step.get(key)
    return value if isinstance(value, str) else ""


def _objects(value: JsonValue) -> list[JsonObject]:
    return [item for item in value if isinstance(item, dict)] if isinstance(value, list) else []


def _messages(step: JsonObject) -> list[JsonValue]:
    """One evidence step as GenAI output messages: assistant text and tool calls, then tool responses."""
    parts: list[JsonValue] = [{"type": "text", "content": _text(step, "message")}] if _text(step, "message") else []
    parts += [{"type": "tool_call", "id": call.get("tool_call_id"), "name": call.get("function_name"),
               "arguments": call.get("arguments")} for call in _objects(step.get("tool_calls"))]
    observation = step.get("observation")
    results = _objects(observation.get("results") if isinstance(observation, dict) else None)
    responses: list[JsonValue] = [{"role": "tool", "parts": [{
        "type": "tool_call_response", "id": result["source_call_id"], "response": result.get("content")}]}
        for result in results if "source_call_id" in result]
    assistant: list[JsonValue] = [{"role": "assistant", "parts": parts}] if parts else []
    return [*assistant, *responses]


@asynccontextmanager
async def attempt_scope(number: int) -> AsyncIterator[TraceSink]:
    """One attempt's aggregate span and its sink; the base sink when tracing is off."""
    inherited = _scope_attributes.get()
    session = current_session()
    with SpanScope(session, f"daydream.attempt.{number} ({inherited.get('daydream.backend', 'backend')} invocation "
                   "aggregate)", "attempt", {
                       "daydream.attempt": number, "daydream.invocation.aggregate": True,
                       "gen_ai.operation.name": "invoke_agent",
                       "gen_ai.agent.name": inherited.get("daydream.agent.name")}) as scope:
        yield TraceSink() if session is None else OtelTraceSink(scope, session)


def associate_run_trajectory(session_id: str, *, pr_repo: str | None = None, pr_number: int | None = None) -> None:
    """Link the early run span once its root evidence identity is available."""
    session = current_session()
    if session is not None and session.root_scope is not None:
        session.root_scope.attrs({**session_identity_attributes(session_id), "daydream.pr_repo": pr_repo,
                                  "daydream.pr_number": pr_number})
        # Seed descendants even without a recorder; root exit resets this context.
        associate_trajectory_identity(session_id)


@asynccontextmanager
async def trace_run(config: ObservabilityConfig, exporters: Mapping[str, TraceExporterFactory] | None = None, *,
                    flow: str, cleanup_timeout_s: float = 10) -> AsyncIterator[SpanScope]:
    """Own a run workflow and its export resources, or a zero-export off path.

    ``exporters`` adds or replaces named destinations over the built-in factories. Evidence
    lifecycle scopes add their span events through :data:`TRACE_EVENT` while the session is active."""
    if not config.destinations:
        # Explicit off also isolates nested runs from an enclosing active session.
        with bind_session(None):
            yield SpanScope(None, "daydream.run", "run")
        return
    session = TraceSession(config, cleanup_timeout_s=cleanup_timeout_s)
    try:
        try:
            await anyio.to_thread.run_sync(session.configure, config, exporters or {})
        except Exception as exc:  # noqa: BLE001 - setup failures are reported by type, never by their text
            detail = session.policy.text(str(exc)) if isinstance(exc, ValueError) else type(exc).__name__
            raise ObservabilityError(f"Cannot initialize tracing: {detail}") from None
        event_token = TRACE_EVENT.set(record_active_event)
        try:
            with bind_session(session), SpanScope(session, "daydream.run", "run", {"daydream.flow": flow}) as root:
                session.root_scope = root
                try:
                    yield root
                finally:
                    session.root_scope = None
        finally:
            TRACE_EVENT.reset(event_token)
    finally:
        await session.close()

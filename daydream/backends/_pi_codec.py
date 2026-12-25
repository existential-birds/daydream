"""Pure decoding of one ``pi --mode json`` invocation for the shared JSONL driver (#2080 wire telemetry).

Every wire field admits independently: a malformed value becomes None rather than dropping its event,
and only bounded, allowlisted, redacted metadata is retained. The host-tool binding, not native details,
remains the authority for acceptance and retry decisions.
"""

from __future__ import annotations

import json
import re
import time
import uuid
from collections import deque
from dataclasses import asdict, dataclass, replace
from typing import TYPE_CHECKING, ClassVar

from pydantic import JsonValue, ValidationError

from daydream import clock, host_tools as host_policy
from daydream.backends import (
    AgentEvent,
    AgentRequest,
    ContinuationToken,
    DiagnosticEvent,
    ResultEvent,
    TextEvent,
    ThinkingEvent,
    TokenUsage,
    ToolResultEvent,
    ToolStartEvent,
    TurnEndEvent,
    UsageEvent,
)
from daydream.backends._pi_wire import HEADERS, LABEL, ROUTING_HEADERS, Event, Message, StreamMeta, Usage
from daydream.backends.driver import (
    ExitStatus,
    SpawnSpec,
    StagedRequestEvent,
    StreamStalledError,
    current_lifecycle,
    process_exit_message,
)
from daydream.backends.pi_hosted import UnsupportedHostedPolicy
from daydream.host_tool_state import PI_VERSION
from daydream.redaction import redact_structured_text, scrub_literals
from daydream.retry import decode_retry_seconds, message_category
from daydream.review_budget import BudgetExhausted

if TYPE_CHECKING:
    from collections.abc import Callable, Iterable, Iterator

    from daydream.backends.driver import LifecycleCollector
    from daydream.backends.host_endpoint import McpHostEndpoint
    from daydream.review_budget import LifecycleStage

_PEM = re.compile(r"-----(BEGIN|END) [A-Z0-9 ]*PRIVATE KEY-----")
_MAX_PAYLOAD_BYTES = 128 * 1024


class PiError(Exception):
    """A failed Pi turn; ``status``/``retry_after`` come from that turn's last provider response.

    ``retryable`` is set only when the failure site knows it; otherwise retry classifies the category.
    """

    def __init__(self, message: str, *, category: str = "UNKNOWN", retryable: bool | None = None,
                 retry_after: float | None = None, status: int | None = None) -> None:
        super().__init__(message)
        self.category = category
        if retryable is not None:
            self.retryable = retryable
        self.retry_after, self.status = retry_after, status


@dataclass(frozen=True)
class PiPlan:
    """One invocation's prepared native request."""

    spec: SpawnSpec
    event: StagedRequestEvent
    literals: frozenset[str]
    native: bool
    hosted: bool
    windows: tuple[float | None, float | None]  # response idle, then idle while a tool runs


class PiStream:
    """Pure per-invocation decoding of Pi's JSONL events into AgentEvents and an outcome."""

    def __init__(self, plan: PiPlan, request: AgentRequest, endpoint: McpHostEndpoint | None) -> None:
        self.plan, self.spec, self.event, self.request, self.endpoint = plan, plan.spec, plan.event, request, endpoint
        self.binding = binding = request.host_tools
        self.reap_timeout_s = self.cleanup_timeout_s = host_policy.CLEANUP_TIMEOUT_S if binding else None
        self._setup_deadline = clock.monotonic() + host_policy.SETUP_TIMEOUT_S + 2 if binding else None
        self._deadline = request.deadline if request.deadline is not None else binding.deadline if binding else None
        self._model, self._provider, self.session_id = plan.event.model_name, plan.event.provider_name, (
            plan.event.session_id)
        self._tail: deque[str] = deque(maxlen=20)
        self._usage: dict[str, int] = {}
        self._cost: float | None = None
        self._first, self._saw_line, self._in_pem, self.deadline_bound, self._totals_sent = (
            True, False, False, False, False
        )
        self._turns = self._active = 0
        self._settled = self._ready = self._provider_started = self._native_fatal = False
        self._finish: str | None = None
        self._submission: dict[str, JsonValue] | None = None
        self._started: float | None = None
        self._duration_ms: float | None = None
        self._started_ns: int | None = None
        self._first_ns: int | None = None
        self._sampling: dict[str, JsonValue] | None = None
        self._response: tuple[int, dict[str, str]] | None = None
        self._hints: tuple[int, float | None] | None = None  # the turn's retry hints survive message_end
        self._turn_error: PiError | None = None
        self._stream: dict[str, JsonValue] = {}
        self._generation: dict[str, JsonValue] | None = None

    def line_timeout(self) -> float | None:
        """Idle and setup windows are liveness checks; the ledger deadline is a budget stop."""
        now = clock.monotonic()
        window = self.plan.windows[int(self._active > 0)]
        if not self._ready and self._setup_deadline is not None:
            window = min(window or float("inf"), max(0.0, self._setup_deadline - now))
        remaining = None if self._deadline is None else max(0.0, self._deadline - now)
        self.deadline_bound = remaining is not None and (window is None or remaining <= window)
        return remaining if self.deadline_bound else window

    def _parse(self, line: str) -> dict[str, JsonValue] | None:
        raw = scrub_literals(line, self.plan.literals)
        try:
            event: JsonValue = json.loads(raw) if raw else None
        except json.JSONDecodeError:
            if self.plan.native and raw.lstrip().startswith(("{", "[")):
                raise PiError("Malformed native event", category="STREAM_TRUNCATION", retryable=True) from None
            event = None
        if not isinstance(event, dict):  # a redacted diagnostic line; a private-key block is dropped whole
            if _PEM.search(raw):
                self._in_pem = "BEGIN" in raw
            elif raw.strip() and not self._in_pem:
                self._tail.append(redact_structured_text(raw)[:1024])
            return None
        if self._first:
            self._first = False
            self.session_id = next((value for key in ("id", "sessionId", "session_id", "session")
                                    if isinstance(value := event.get(key), str) and value), self.session_id)
        return event

    def decode(self, line: str) -> Iterable[AgentEvent]:
        self._saw_line = True
        raw = self._parse(line)
        if raw is None:
            return ()
        if self.binding and self.binding.fatal_error is not None:
            raise self.binding.fatal_error
        try:
            event = Event.model_validate(raw)
        except ValidationError:
            return ()
        handler = self._HANDLERS.get(event.type)
        return () if handler is None else handler(self, event)

    def _on_message_start(self, event: Event) -> Iterable[AgentEvent]:
        if event.message.role == "assistant":
            self._provider_started = True
            self._started, self._started_ns, self._first_ns = clock.monotonic(), time.monotonic_ns(), None
            self._stream, self._generation = {}, None
        return ()

    def _on_update(self, event: Event) -> Iterable[AgentEvent]:
        """Record the first non-empty streaming delta for TTFT."""
        update = event.assistantMessageEvent
        if self._started_ns is not None and self._first_ns is None and update.delta and update.type in {
                "text_delta", "thinking_delta", "toolcall_delta"}:
            self._first_ns = time.monotonic_ns()
        return ()

    def _on_turn_start(self, _event: Event) -> Iterable[AgentEvent]:
        self._provider_started = True
        self._turns, self._finish, self._hints = self._turns + 1, None, None
        return ()

    def _on_system_prompt(self, event: Event) -> Iterable[AgentEvent]:
        if not event.system_prompt:
            return ()
        tools = None if event.tools is None else [tool.model_dump() for tool in event.tools]
        controls = self.event.controls
        if tools is not None:
            controls = replace(controls, tool_count=len(tools))
        return [replace(self.event, provisional=False, system_prompt=event.system_prompt, tools=tools,
                        controls=controls, timestamp=clock.now_iso())]

    def _on_request(self, event: Event) -> Iterable[AgentEvent]:
        self._provider_started = True
        self._stream, self._response, self._hints = {}, None, None
        self._sampling = event.sampling.model_dump(exclude_none=True) if event.sampling else None
        return self._on_system_prompt(event)

    def _on_stream_meta(self, event: Event) -> Iterable[AgentEvent]:
        self._stream = event.rollout()
        return ()

    def _on_response(self, event: Event) -> Iterable[AgentEvent]:
        """Independently admitted status and case-insensitive allowlisted, redacted, bounded headers."""
        self._provider_started = True
        if event.status is None:
            return ()
        headers = {name.lower(): redact_structured_text(value) for name, value in (event.headers or {}).items()
                   if isinstance(value, str) and name.lower() in HEADERS}
        truncated: dict[str, JsonValue] = {"headers_truncated": True} if any(
            len(value) > 512 for value in headers.values()) else {}
        headers = {name: value[:512] for name, value in headers.items()}
        self._response = (event.status, headers)
        self._hints = (event.status, decode_retry_seconds(headers.get("retry-after")))
        return [DiagnosticEvent("pi_provider_response", "Provider HTTP response", {
            "status": event.status, "headers": dict(headers), **truncated, "observed_at_unix_ns": time.time_ns()})]

    def _on_compaction(self, event: Event) -> Iterable[AgentEvent]:
        """Billed, but not a reviewer generation; no summary is kept."""
        if event.type == "compaction_end":
            self._count(event.result.usage)
        flags = event.model_dump(include={"reason", "aborted", "willRetry"}, exclude_none=True)
        counts = event.result.model_dump(include={"tokensBefore", "estimatedTokensAfter"}, exclude_none=True)
        return [DiagnosticEvent("pi_compaction", f"Pi native {event.type}", {
            "phase": event.type.removeprefix("compaction_"), **counts, **flags})]

    def _on_ready(self, _event: Event) -> Iterable[AgentEvent]:
        if self.endpoint is None or not self.endpoint.ready or self.binding is None:
            raise PiError("Native host readiness was not established", category="HOST_TOOLS")
        self._ready = True
        if (lifecycle := current_lifecycle()) is not None:
            lifecycle.ready()
        return [DiagnosticEvent("pi_native_capacity", "Native model limits", dict(self.binding.native_limits or {}))]

    def _on_native_fatal(self, event: Event) -> Iterable[AgentEvent]:
        """Native details only explain the stop; the binding remains the acceptance authority."""
        self._native_fatal = True
        outcome = event.outcome if event.outcome in {"fatal", "indeterminate"} else "unavailable"
        return [DiagnosticEvent("pi_host_tool_native_error", redact_structured_text(str(event.error or ""))[:1024],
                                {"call_id": event.id, "outcome": outcome})]

    def _on_host_failed(self, event: Event) -> Iterable[AgentEvent]:
        fatal = self.binding.fatal_error if self.binding else None
        if fatal is not None and fatal.code == "native_capacity":  # refused before provider work
            raise PiError(str(fatal), category="HOST_TOOLS", retryable=False)
        if self.plan.hosted and event.code == "hosted_model_selection":
            raise UnsupportedHostedPolicy(
                "Hosted Pi model selection must exactly match the operator's provider/model; configure the "
                f"native registry with {self._provider}/{self._model}. Fuzzy model fallback is unsupported.")
        if self.plan.hosted:
            raise UnsupportedHostedPolicy(
                "Hosted Pi native readiness failed; required stock tools and packaged helpers must be supported by "
                f"official Pi {PI_VERSION} / Node 24.18.1")
        raise PiError("Required native binding is unavailable", category="HOST_TOOLS")

    def _observe(self, message: Message) -> None:
        self._model = message.responseModel or message.model or self._model
        self._provider = message.provider or self._provider

    def _count(self, usage: Usage) -> TokenUsage | None:
        """Add one native usage record to the total; a turn needs both input and output counts."""
        tokens = usage.tokens()
        for name, count in asdict(tokens).items():
            if count is not None:
                self._usage[name] = self._usage.get(name, 0) + count
        if usage.cost.total is not None:
            self._cost = (self._cost or 0.0) + usage.cost.total
        return tokens if tokens.input_tokens is not None and tokens.output_tokens is not None else None

    def _on_message_end(self, event: Event) -> Iterator[AgentEvent]:
        message = event.message
        if message.role != "assistant":
            return
        self._observe(message)
        if self._started is not None:
            self._duration_ms, self._started = (clock.monotonic() - self._started) * 1000, None
        self._finish_generation(message)
        for block in message.content or []:
            if block.type == "text" and block.text:
                yield TextEvent(text=block.text)
            elif block.type == "thinking" and block.thinking:
                yield ThinkingEvent(text=block.thinking)
        usage = self._count(message.usage)
        if usage is not None:
            yield UsageEvent(scope="turn", usage=usage, cost_usd=message.usage.cost.total, model_name=self._model,
                             provider_name=self._provider)

    def _finish_generation(self, message: Message) -> None:
        """Per-turn generation metadata; a stream-reported upstream outranks the routing headers."""
        merged = StreamMeta.model_validate({**message.rollout(), **self._stream}).rollout()
        status, headers = self._response or (None, {})
        routed = next(filter(None, (LABEL.validate_python(headers.get(name)) for name in ROUTING_HEADERS)), None)
        ttft = None if self._started_ns is None or self._first_ns is None else max(0, self._first_ns - self._started_ns)
        values: dict[str, JsonValue] = {
            "duration_ns": None if self._duration_ms is None else round(self._duration_ms * 1_000_000),
            "ttft_ns": ttft, "finish_reason": message.stopReason or None, "response_id": message.responseId or None,
            "provider_name": self._provider or None, "upstream_provider": merged.pop("upstream_provider", routed),
            "response_status": status, "response_headers": dict(headers) or None, "sampling": self._sampling or None,
            **merged}
        self._started_ns = self._first_ns = self._sampling = self._response = None
        self._stream, self._generation = {}, {key: value for key, value in values.items() if value is not None} or None

    def _tool_activity(self, delta: int) -> None:
        self._active = max(0, self._active + delta)
        lifecycle = current_lifecycle()
        if lifecycle is not None:
            lifecycle.active_tools(self._active)

    def _on_tool_start(self, event: Event) -> Iterable[AgentEvent]:
        self._tool_activity(1)
        if event.toolName == "structured_output" and event.parentToolCallId is not None:
            raise PiError("Nested output call", category="STREAM_TRUNCATION", retryable=False)
        name = event.toolName if isinstance(event.toolName, str) else "unknown"
        return [ToolStartEvent(id=event.toolCallId or str(uuid.uuid4()), name=name, input=event.args or {})]

    def _on_tool_end(self, event: Event) -> Iterable[AgentEvent]:
        self._tool_activity(-1)
        is_error, details = event.isError is True, event.result.details
        native = self.plan.native and event.toolName == "structured_output"
        if native and not is_error and self.binding is None:
            if details is None or len(json.dumps(details, ensure_ascii=False).encode()) > _MAX_PAYLOAD_BYTES:
                raise PiError("Invalid output details", category="STREAM_TRUNCATION", retryable=False)
            self._submission = details
        shown = event.result.shown_details() if is_error or not native else {}
        return [ToolResultEvent(id=event.toolCallId or str(uuid.uuid4()), output=event.result.text(),
                                is_error=is_error, details=shown, cancelled=event.cancelled is True,
                                duration_ms=event.duration())]

    def _on_turn_end(self, event: Event) -> Iterator[AgentEvent]:
        message = event.message
        self._observe(message)
        self._finish = message.stopReason or self._finish
        error = (message.errorMessage or "Unknown Pi error") if message.stopReason == "error" else None
        failure: PiError | None = None
        if error is not None:
            yield DiagnosticEvent("pi_terminal_error", redact_structured_text(error)[:4096],
                                  {"category": message_category(error), "finish_reason": "error"})
            if self.binding is None or self.binding.fatal_error is None:
                status, retry_after = self._hints or (None, None)
                failure = PiError(error, category=message_category(error), status=status, retry_after=retry_after)
        generation, self._generation = self._generation, None
        yield TurnEndEvent(finish_reason=self._finish, model_name=self._model, provider_name=self._provider,
                           duration_ms=self._duration_ms, generation=generation, error=failure)
        self._duration_ms, self._turn_error = None, failure

    def _unruled(self) -> PiError | None:
        """Take the failed turn Pi has not ruled on: until Pi rules, its error is why the invocation ends."""
        error, self._turn_error = self._turn_error, None
        return error

    def _on_agent_end(self, event: Event) -> Iterator[AgentEvent]:
        """Pi rules on a failed turn: it resends the request itself, or the turn's error ends the invocation."""
        error = self._unruled()
        if error is None:
            return
        if event.willRetry is True:
            self._finish = None  # the turn is open again until the resent request finishes it
            yield DiagnosticEvent("pi_request_retry", "Pi resends the failed request", {"category": error.category})
            return
        yield from self._totals()
        yield self._result(None)
        raise error

    def _on_settled(self, _event: Event) -> Iterable[AgentEvent]:
        self._settled = True
        lifecycle = current_lifecycle()
        if lifecycle is not None:
            lifecycle.terminal()
        if self.binding is not None:
            self.binding.native_settled = True
            self.binding.close_attempt()
        return ()

    _HANDLERS: ClassVar[dict[str, Callable[[PiStream, Event], Iterable[AgentEvent]]]] = {
        "message_start": _on_message_start, "message_update": _on_update, "message_end": _on_message_end,
        "turn_start": _on_turn_start, "turn_end": _on_turn_end, "agent_end": _on_agent_end,
        "agent_settled": _on_settled,
        "tool_execution_start": _on_tool_start, "tool_execution_end": _on_tool_end,
        "compaction_start": _on_compaction, "compaction_end": _on_compaction,
        "daydream_host_tools_ready": _on_ready, "daydream_host_tools_failed": _on_host_failed,
        "daydream_host_tool_fatal": _on_native_fatal, "daydream_system_prompt": _on_system_prompt,
        "daydream_provider_request": _on_request, "daydream_provider_response": _on_response,
        "daydream_provider_stream_meta": _on_stream_meta,
    }

    def closing(self) -> None:
        if self.binding is not None:
            self.binding.close_attempt()

    def _totals(self) -> Iterator[AgentEvent]:
        if not self._totals_sent:
            self._totals_sent = True
            yield UsageEvent(scope="total", usage=TokenUsage(**self._usage), cost_usd=self._cost,
                             cost_source="reported" if self._cost is not None else None,
                             model_name=self._model, provider_name=self._provider)

    def _unsettled(self) -> bool:
        """Whether native evidence of a complete, settled turn is missing for a submission."""
        return (self.plan.native or self.binding is not None) and (
            self._active != 0 or self._finish in {None, "aborted", "length", "error"} or not self._turns
            or not self._settled or (self.binding is not None and not self._ready))

    def _result(self, structured: JsonValue) -> ResultEvent:
        persist = self.request.persist_session and self.session_id and self._finish != "error"
        return ResultEvent(structured_output=structured, model_name=self._model, provider_name=self._provider,
                           continuation=ContinuationToken("pi", {"session_id": self.session_id}) if persist else None,
                           session_id=self.session_id, finish_reason=self._finish)

    def finalize(self, status: ExitStatus) -> Iterator[AgentEvent]:
        yield from self._totals()
        ok = status.returncode == 0 and not self._unsettled()
        accepted = self.binding.accepted_result if self.binding is not None else self._submission
        yield self._result(accepted if ok else None)
        if self.binding is not None and self.binding.fatal_error is not None:
            raise self.binding.fatal_error
        if self._native_fatal:
            raise PiError("Native host admission did not receive a confirmed outcome", category="HOST_TOOLS",
                          retryable=False)
        if (unruled := self._unruled()) is not None:
            raise unruled
        if status.returncode != 0:
            raise PiError(process_exit_message("Pi", status.returncode or -1, list(self._tail)),
                          category="PROCESS_EXIT", retryable=status.returncode in {-9, 137})
        if self._unsettled() or (self._turns and self._finish is None):
            raise PiError("Native stream did not settle", category="STREAM_TRUNCATION", retryable=True)

    def _pre_call_launch_stage(self, error: Exception) -> tuple[LifecycleCollector | None, LifecycleStage] | None:
        if (not isinstance(error, StreamStalledError) or self.deadline_bound
                or self._ready or self._provider_started or self._turn_error is not None):
            return None
        if error.stage == "launch_process_start":
            return current_lifecycle(), "launch_process_start"
        if not self._saw_line:
            return current_lifecycle(), "launch_first_line"
        return (current_lifecycle(), "launch_ready") if self.binding is not None else None

    def failed(self, error: Exception, status: ExitStatus) -> Iterator[AgentEvent]:
        fatal = self.binding.fatal_error if self.binding is not None else None
        launch = None if fatal is not None else self._pre_call_launch_stage(error)
        if launch is not None and launch[0] is not None:
            launch[0].expiry(launch[1])
        yield from self._totals()
        yield DiagnosticEvent("pi_process_failure", "Pi process failure context", {
            "process_returncode": status.returncode, "diagnostic_tail": list(self._tail)})
        if fatal is not None:
            yield DiagnosticEvent("pi_host_tool_fatal", redact_structured_text(str(fatal))[:1024],
                                  {"outcome": fatal.outcome, "code": fatal.code, "retryable": False})
            raise PiError(str(fatal), category="HOST_TOOLS", retryable=False) from fatal
        if self.deadline_bound and isinstance(error, StreamStalledError):
            raise BudgetExhausted("Budget ledger deadline reached") from error
        if (unruled := self._unruled()) is not None:
            raise unruled from error
        if launch is not None and isinstance(error, StreamStalledError):
            raise StreamStalledError(error.cli, error.timeout_s, stage=launch[1], pre_call=True) from error

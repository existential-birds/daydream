"""Pure decoding of one ``pi --mode json`` invocation for the shared JSONL driver.

``PiStream`` turns native events into AgentEvents and decides the outcome after the
driver's teardown; it spawns nothing. The host-tool binding, not native details,
remains the authority for acceptance and retry decisions.
"""

from __future__ import annotations

import json
import re
import time
import uuid
from collections import deque
from dataclasses import dataclass, replace
from typing import TYPE_CHECKING, Any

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
from daydream.backends._pi_wire import (
    PiWireTracker,
    compaction_metadata,
    extract_reasoning_tokens,
    validated_duration_ms,
)
from daydream.backends.driver import ExitStatus, SpawnSpec, StreamStalledError, process_exit_message
from daydream.backends.lifecycle import current_lifecycle
from daydream.clock import now_iso
from daydream.hosted_review import UnsupportedHostedPolicy
from daydream.redaction import redact_structured_text, scrub_literals
from daydream.retry import decode_retry_seconds, message_category
from daydream.review_budget import BudgetExhausted

if TYPE_CHECKING:
    from collections.abc import Callable, Iterable, Iterator
    from pathlib import Path

    from daydream.backends.host_endpoint import McpHostEndpoint

_MAX_PAYLOAD_BYTES = 128 * 1024
_PEM = re.compile(r"-----(BEGIN|END) [A-Z0-9 ]*PRIVATE KEY-----")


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


def _tool_output(result: object) -> str:
    """Pi's model-visible tool text: text blocks joined by newlines, never ``details``."""
    content = result.get("content") if isinstance(result, dict) else result
    if isinstance(content, list) and all(isinstance(block, dict) and isinstance(block.get("text"), str)
                                         for block in content):
        return "\n".join(block["text"] for block in content)
    return content if isinstance(content, str) else "" if content is None else json.dumps(content, ensure_ascii=False)


def _tool_details(result: object, *, keep: bool) -> dict[str, Any]:
    details = result.get("details") if isinstance(result, dict) and keep else None
    if not isinstance(details, dict):
        return {}
    truncation = details.get("truncation")
    if isinstance(truncation, dict):
        details = {**details, "truncation": {k: v for k, v in truncation.items() if k != "content"}}
    return details


@dataclass
class PiPlan:
    """One invocation's prepared native request."""

    argv: list[str]
    env: dict[str, str]
    cwd: Path
    prompt: str
    system_prompt: str
    packet: dict[str, Any]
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
        self._wire = PiWireTracker()
        self._submission: Any = None
        self._response: dict[str, Any] | None = None
        self.deadline_bound = self._totals_sent = False
        self._handlers: dict[str, Callable[[dict[str, Any]], Iterable[AgentEvent]]] = {
            "daydream_system_prompt": self._on_daydream_system_prompt,
            "daydream_provider_request": self._on_daydream_provider_request,
            "daydream_provider_response": self._on_daydream_provider_response,
            "daydream_provider_stream_meta": self._on_daydream_provider_stream_meta,
            "daydream_host_tools_ready": self._on_daydream_host_tools_ready,
            "daydream_host_tools_failed": self._on_daydream_host_tools_failed,
            "daydream_host_tool_fatal": self._on_daydream_host_tool_fatal,
            "turn_start": self._on_turn_start,
            "message_start": self._on_message_start,
            "message_update": self._on_message_update,
            "message_end": self._on_message_end,
            "tool_execution_start": self._on_tool_execution_start,
            "tool_execution_end": self._on_tool_execution_end,
            "turn_end": self._on_turn_end,
            "compaction_start": self._on_compaction_start,
            "compaction_end": self._on_compaction_end,
            "agent_settled": self._on_agent_settled,
        }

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

    def decode(self, line: str) -> Iterator[AgentEvent]:
        raw = scrub_literals(line, self.plan.literals)
        try:
            event = json.loads(raw) if raw else None
        except json.JSONDecodeError:
            if self.plan.native_output and raw.lstrip().startswith(("{", "[")):
                raise PiError("Malformed native event", category="STREAM_TRUNCATION", retryable=True) from None
            event = None
        if not isinstance(event, dict):
            self._note(raw)
            return
        if self._first:
            self._first = False
            self.session_id = next((value for key in ("id", "sessionId", "session_id", "session")
                                    if isinstance(value := event.get(key), str) and value), self.session_id)
        if self.binding is not None and self.binding.fatal_error is not None:
            raise self.binding.fatal_error
        handler = self._handlers.get(str(event.get("type")))
        if handler is not None:
            yield from handler(event)

    def _on_daydream_system_prompt(self, event: dict[str, Any]) -> Iterator[AgentEvent]:
        prompt = event.get("system_prompt")
        if isinstance(prompt, str) and prompt:
            yield replace(self.plan.request, system_prompt=prompt, timestamp=now_iso())

    def _on_daydream_provider_request(self, event: dict[str, Any]) -> Iterator[AgentEvent]:
        self._response = None
        self._wire.on_request(event)
        yield from ()

    def _on_daydream_provider_response(self, event: dict[str, Any]) -> Iterator[AgentEvent]:
        response = self._wire.on_response(event)
        if response is None:
            return
        self._response = response
        yield DiagnosticEvent(code="pi_provider_response", message="Provider HTTP response",
                              metadata={**response, "observed_at_unix_ns": time.time_ns()})

    def _on_daydream_provider_stream_meta(self, event: dict[str, Any]) -> Iterator[AgentEvent]:
        self._wire.on_stream_meta(event)
        yield from ()

    def _on_daydream_host_tools_ready(self, _event: dict[str, Any]) -> Iterator[AgentEvent]:
        if self.endpoint is None or not self.endpoint.ready or self.binding is None:
            raise PiError("Native host readiness was not established", category="HOST_TOOLS")
        self._ready = True
        yield DiagnosticEvent(code="pi_native_capacity", message="Native model limits",
                              metadata=dict(self.binding.native_limits or {}))

    def _on_daydream_host_tools_failed(self, event: dict[str, Any]) -> Iterator[AgentEvent]:
        fatal = self.binding.fatal_error if self.binding is not None else None
        if fatal is not None and fatal.code == "native_capacity":  # refused before provider work
            raise PiError(str(fatal), category="HOST_TOOLS", retryable=False)
        if self.plan.packet.get("hosted_read_only"):
            if event.get("code") == "hosted_model_selection":
                raise UnsupportedHostedPolicy(
                    "Hosted Pi model selection must exactly match the operator's provider/model; configure the "
                    f"native registry with {self._provider}/{self._model}. Fuzzy model fallback is unsupported.")
            raise UnsupportedHostedPolicy(
                "Hosted Pi native readiness failed; required stock tools and packaged helpers must be supported by "
                "official Pi 1.6.0 / Node 24.18.1")
        raise PiError("Required native binding is unavailable", category="HOST_TOOLS")

    def _on_daydream_host_tool_fatal(self, event: dict[str, Any]) -> Iterator[AgentEvent]:
        # Native details only explain the stop; the binding remains the acceptance authority.
        self._native_fatal = True
        outcome = event.get("outcome")
        yield DiagnosticEvent(code="pi_host_tool_native_error",
                              message=redact_structured_text(str(event.get("error", "")))[:1024],
                              metadata={"call_id": event.get("id") if isinstance(event.get("id"), str) else None,
                                        "outcome": outcome if outcome in {"fatal", "indeterminate"} else "unavailable"})

    def _on_turn_start(self, _event: dict[str, Any]) -> Iterator[AgentEvent]:
        self._turns += 1
        self.finish_reason = None
        yield from ()

    def _on_message_start(self, event: dict[str, Any]) -> Iterator[AgentEvent]:
        if (event.get("message") or {}).get("role") == "assistant":
            self._generation_started = clock.monotonic()
            self._wire.on_assistant_start()
        yield from ()

    def _on_message_update(self, event: dict[str, Any]) -> Iterator[AgentEvent]:
        self._wire.on_message_update(event)
        yield from ()

    def _observe(self, message: dict[str, Any]) -> None:
        self._model = message.get("responseModel") or message.get("model") or self._model
        self._provider = message.get("provider") or self._provider

    def _count(self, usage: object) -> TokenUsage | None:
        """Add one native usage record to the invocation total; input includes cache reads and writes."""
        usage = usage if isinstance(usage, dict) else {}
        counts = {key: usage[key] for key in ("input", "output", "cacheRead", "cacheWrite")
                  if type(usage.get(key)) is int}
        reasoning = extract_reasoning_tokens(usage)
        if reasoning is not None:
            counts["reasoning"] = reasoning
        if "input" in counts:
            counts["input"] += counts.get("cacheRead", 0) + counts.get("cacheWrite", 0)
        for key, value in counts.items():
            self._usage[key] = self._usage.get(key, 0) + value
        cost = (usage.get("cost") or {}).get("total") if isinstance(usage.get("cost"), dict) else None
        if isinstance(cost, int | float):
            self._cost = (self._cost or 0.0) + cost
        if "input" not in counts or "output" not in counts:
            return None
        return TokenUsage(
            counts["input"], counts["output"], counts.get("cacheRead"),
            counts.get("cacheWrite"), counts.get("reasoning"),
        )

    def _on_message_end(self, event: dict[str, Any]) -> Iterator[AgentEvent]:
        message = event.get("message") or {}
        if message.get("role") != "assistant":
            return
        self._observe(message)
        if self._generation_started is not None:
            self._duration_ms = (clock.monotonic() - self._generation_started) * 1000
            self._generation_started = None
        self._wire.finish_assistant(message, duration_ms=self._duration_ms, provider_name=self._provider)
        for block in message.get("content") or []:
            kind = block.get("type") if isinstance(block, dict) else None
            if kind == "text" and block.get("text"):
                yield TextEvent(text=block["text"])
            elif kind == "thinking" and block.get("thinking"):
                yield ThinkingEvent(text=block["thinking"])
        usage = self._count(message.get("usage"))
        if usage is not None:
            yield UsageEvent(scope="turn", usage=usage, cost_usd=((message.get("usage") or {}).get("cost") or {})
                             .get("total"), model_name=self._model, provider_name=self._provider)

    def _set_active(self, delta: int) -> None:
        self._active = max(0, self._active + delta)
        lifecycle = current_lifecycle()
        if lifecycle is not None:
            lifecycle.active_tools(self._active)

    def _on_tool_execution_start(self, event: dict[str, Any]) -> Iterator[AgentEvent]:
        self._set_active(1)
        if event.get("toolName") == "structured_output" and event.get("parentToolCallId") is not None:
            raise PiError("Nested output call", category="STREAM_TRUNCATION", retryable=False)
        args = event.get("args")
        yield ToolStartEvent(id=event.get("toolCallId") or str(uuid.uuid4()), name=event.get("toolName", "unknown"),
                             input=args if isinstance(args, dict) else {})

    def _on_tool_execution_end(self, event: dict[str, Any]) -> Iterator[AgentEvent]:
        self._set_active(-1)
        result, is_error = event.get("result"), event.get("isError") is True
        submission = self.plan.native_output and event.get("toolName") == "structured_output"
        if submission and not is_error and self.binding is None:
            details = result.get("details") if isinstance(result, dict) else None
            size = len(json.dumps(details, ensure_ascii=False, default=str).encode())
            if not isinstance(details, dict) or size > _MAX_PAYLOAD_BYTES:
                raise PiError("Invalid output details", category="STREAM_TRUNCATION", retryable=False)
            self._submission = details
        structured = result.get("structuredContent") if isinstance(result, dict) else None
        exit_code = (structured or {}).get("exit_code") if isinstance(structured, dict) else None
        yield ToolResultEvent(id=event.get("toolCallId") or str(uuid.uuid4()), output=_tool_output(result),
                              is_error=is_error, details=_tool_details(result, keep=is_error or not submission),
                              exit_code=exit_code if type(exit_code) is int else None,
                              cancelled=event.get("cancelled") is True,
                              duration_ms=validated_duration_ms(event, result))

    def _on_turn_end(self, event: dict[str, Any]) -> Iterator[AgentEvent]:
        message = event.get("message") or {}
        self._observe(message)
        stop = message.get("stopReason")
        self.finish_reason = stop if isinstance(stop, str) else self.finish_reason
        error = None
        if stop == "error":
            error = message.get("errorMessage") if isinstance(message.get("errorMessage"), str) else None
            error = error or "Unknown Pi error"
            yield DiagnosticEvent(code="pi_terminal_error", message=redact_structured_text(error)[:4096],
                                  metadata={"category": message_category(error), "finish_reason": "error"})
        yield TurnEndEvent(finish_reason=self.finish_reason, model_name=self._model, provider_name=self._provider,
                           duration_ms=self._duration_ms, generation=self._wire.take_turn_generation())
        self._duration_ms = None
        if error is not None and (self.binding is None or self.binding.fatal_error is None):
            yield from self._totals()
            yield self._result(None)
            response = self._response or {}
            raise PiError(error, category=message_category(error), status=response.get("status"),
                          retry_after=decode_retry_seconds((response.get("headers") or {}).get("retry-after")))

    def _on_compaction_start(self, event: dict[str, Any]) -> Iterator[AgentEvent]:
        yield DiagnosticEvent(code="pi_compaction", message="Pi native compaction_start",
                              metadata=compaction_metadata(event, phase="start"))

    def _on_compaction_end(self, event: dict[str, Any]) -> Iterator[AgentEvent]:
        """Native compaction is billed but is not a reviewer generation; its summary is never retained."""
        native = event.get("result")
        result: dict[str, Any] = native if isinstance(native, dict) else {}
        self._count(result.get("usage"))
        yield DiagnosticEvent(code="pi_compaction", message="Pi native compaction_end",
                              metadata=compaction_metadata(event, phase="end"))

    def _on_agent_settled(self, _event: dict[str, Any]) -> Iterator[AgentEvent]:
        self._settled = True
        lifecycle = current_lifecycle()
        if lifecycle is not None:
            lifecycle.terminal()
        if self.binding is not None:
            self.binding.native_settled = True
            self.binding.close_attempt()
        yield from ()

    def closing(self) -> None:
        if self.binding is not None:
            self.binding.close_attempt()

    def _totals(self) -> Iterator[AgentEvent]:
        if self._totals_sent:
            return
        self._totals_sent = True
        usage = self._usage
        yield UsageEvent(scope="total", usage=TokenUsage(usage.get("input"), usage.get("output"),
                                                         usage.get("cacheRead"), usage.get("cacheWrite"),
                                                         usage.get("reasoning")),
                         cost_usd=self._cost, cost_source="reported" if self._cost is not None else None,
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

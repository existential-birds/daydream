"""Decode one agy ``stream-json`` invocation into Daydream events and settle its outcome.

Only ``result.status == SUCCESS`` from Daydream's own agent, stdout EOF, a zero exit and
completed cleanup settle a turn. With host tools the result is the host-accepted
submission; a stall after the terminal result is never retried.
"""

from __future__ import annotations

import json
import logging
from collections import Counter
from dataclasses import dataclass, field
from typing import TYPE_CHECKING

from pydantic import JsonValue

from daydream.backends import (
    AgentEvent,
    ContinuationToken,
    DiagnosticEvent,
    ResultEvent,
    TextEvent,
    TokenUsage,
    ToolResultEvent,
    ToolStartEvent,
    TurnEndEvent,
    UsageEvent,
)
from daydream.backends.driver import (
    ExitStatus,
    SpawnSpec,
    StreamStalledError,
    current_lifecycle,
    pre_call_launch_stage,
    process_exit_message,
)
from daydream.backends.host_endpoint import HOST_SERVER, McpHostEndpoint
from daydream.host_tools import UnsubmittedTurn
from daydream.redaction import redact_structured_text
from daydream_backend_antigravity.run_directory import MCP_TOOL

if TYPE_CHECKING:
    from collections.abc import Iterator

    from daydream.review_budget import LifecycleStage

_STDERR_ERROR_PREFIX = "AGY_ERROR:"
_COMPLETED_TOOL_STATES = frozenset({"DONE", "ERROR"})
_REAP_TIMEOUT_S = 5.0
_CLEANUP_TIMEOUT_S = 10.0
_HOME_HINT = "the directory named by DAYDREAM_ANTIGRAVITY_HOME when it is set, otherwise your own home"
_logger = logging.getLogger(__name__)
type Json = dict[str, JsonValue]


class AntigravityError(Exception):
    """Antigravity failure with a retry category and, when known, a retryable flag."""

    def __init__(self, message: str, *, category: str | None = None, retryable: bool | None = None) -> None:
        super().__init__(message)
        self.category = category
        if retryable is not None:
            self.retryable = retryable


def _bounded(value: object) -> str:
    """Redact one native value before capping it for a message."""
    return redact_structured_text(str(value))[:256]


def _label(value: object) -> str:
    """A native type name safe to record, never free-form native text."""
    ok = isinstance(value, str) and 0 < len(value) <= 64 and value.replace("_", "").replace("-", "").isalnum()
    return str(value) if ok else "<unadmitted>"


def _count(value: object) -> int | None:
    return value if type(value) is int and value >= 0 else None


def _milliseconds(seconds: object) -> float | None:
    if isinstance(seconds, bool) or not isinstance(seconds, int | float) or seconds < 0:
        return None
    return round(float(seconds) * 1000.0, 3)  # agy gives seconds with six decimal places


def _tool_result(step_id: str, state: str, info: Json) -> ToolResultEvent:
    error, output = info.get("error"), info.get("output")
    if not isinstance(output, str):
        message = error.get("message") if isinstance(error, dict) else error
        output = message if isinstance(message, str) else ""
    return ToolResultEvent(id=step_id, output=output, is_error=state == "ERROR" or bool(error), status=state.lower())


def _parse_event(line: str) -> tuple[Json, str, Json] | str:
    """The event, its kind and its body, or the coverage reason it was not admitted."""
    try:
        event = json.loads(line)
    except json.JSONDecodeError:
        return "non_json_line"
    kind = event.get("event") if isinstance(event, dict) else None
    body = event.get(kind) if isinstance(event, dict) and isinstance(kind, str) else None
    if not isinstance(body, dict):
        return "malformed_event"
    return event, str(kind), body


def _expire(reason: LifecycleStage) -> None:
    if (lifecycle := current_lifecycle()) is not None:
        lifecycle.expiry(reason)


@dataclass
class _Turn:
    """The open assistant step: its usage waits for the step's first event so evidence pairs them."""

    message_id: str | None = None
    text: bool = False
    usage: UsageEvent | None = None
    duration_ms: float | None = None


@dataclass
class _Stream:
    """What the stream has shown so far: coverage gaps, identities, the terminal result and the open turn."""

    coverage: Counter[str] = field(default_factory=Counter)
    unrecognized: set[str] = field(default_factory=set)
    started: set[str] = field(default_factory=set)
    metered: set[int] = field(default_factory=set)
    stderr_error: Json = field(default_factory=dict)
    conversation_id: str | None = None
    native_model: str | None = None
    initialized: bool = False
    saw_line: bool = False
    ready: bool = False
    terminal: Json | None = None
    turn: _Turn = field(default_factory=_Turn)


@dataclass
class AgyCodec:
    """One agy invocation's protocol state, driven by ``SubprocessJsonlDriver``."""

    spec: SpawnSpec
    agent: str
    host: McpHostEndpoint | None
    model: str | None
    native_schema: bool
    persist_session: bool
    idle_timeout_s: float | None
    reap_timeout_s: float | None = _REAP_TIMEOUT_S
    cleanup_timeout_s: float | None = _CLEANUP_TIMEOUT_S
    seen: _Stream = field(default_factory=_Stream)

    def __post_init__(self) -> None:
        self.spec.stderr_sink = self._keep_stderr

    def _keep_stderr(self, line: str) -> None:
        """Keep agy's structured ``AGY_ERROR`` line for classification."""
        if line.startswith(_STDERR_ERROR_PREFIX):
            try:
                parsed = json.loads(line[len(_STDERR_ERROR_PREFIX):])
            except json.JSONDecodeError:
                return
            if isinstance(parsed, dict):
                self.seen.stderr_error = parsed

    def line_timeout(self) -> float | None:
        return self.idle_timeout_s

    def closing(self) -> None:
        if self.host is not None:
            # No callback is served while the process is torn down.
            self.host.binding.close_attempt()

    def _close_turn(self) -> Iterator[AgentEvent]:
        turn, self.seen.turn = self.seen.turn, _Turn()
        if turn.usage is not None:
            yield turn.usage
        if turn.message_id is not None:
            yield TurnEndEvent(message_id=turn.message_id, model_name=self.seen.native_model,
                               duration_ms=turn.duration_ms)

    def decode(self, line: str) -> Iterator[AgentEvent]:
        self.seen.saw_line = True
        if self.host is not None and self.host.binding.fatal_error is not None:
            # A terminal host failure stops this conversation; the driver tears the process down.
            raise self.host.binding.fatal_error
        if not line:
            return
        parsed = _parse_event(line)
        if isinstance(parsed, str):
            self.seen.coverage[parsed] += 1
            return
        event, kind, body = parsed
        if self.seen.terminal is not None:
            self.seen.coverage["event_after_result"] += 1  # nothing after the terminal result changes it
        elif kind == "init":
            self._init(event, body)
        elif kind == "step_update":
            yield from self._step(body)
        elif kind == "result":
            self._result(body)
        else:
            self.seen.coverage["unknown_event"] += 1
            self.seen.unrecognized.add(f"event:{_label(kind)}")

    def _init(self, event: Json, body: Json) -> None:
        if body.get("agent") != self.agent:
            raise AntigravityError(
                f"agy did not select Daydream's custom agent (init.agent was {_bounded(body.get('agent'))!r}); "
                "the invocation was stopped before any model step", category="TRANSPORT", retryable=False)
        self.seen.initialized = True
        model, conversation = body.get("model"), event.get("conversation_id")
        self.seen.native_model = model if isinstance(model, str) and model else None
        self.seen.conversation_id = conversation if isinstance(conversation, str) and conversation else None

    def _result(self, body: Json) -> None:
        self.seen.terminal = body
        if (lifecycle := current_lifecycle()) is not None:
            lifecycle.terminal()
        conversation = body.get("conversation_id")
        if isinstance(conversation, str) and conversation:
            self.seen.conversation_id = conversation

    def _step(self, body: Json) -> Iterator[AgentEvent]:
        if not self.seen.initialized:
            raise AntigravityError("agy emitted a step before naming its agent in init; the invocation was stopped",
                                   category="TRANSPORT", retryable=False)
        step_type, index = body.get("step_type"), body.get("step_index")
        if type(index) is not int:
            self.seen.coverage["malformed_step"] += 1
            return
        step_id = f"step-{index}"
        if step_type in ("agent_response", "tool") and self.host is not None:
            self._require_host_ready()
        if step_type == "agent_response":
            yield from self._response(body, index, step_id)
        elif step_type == "tool":
            yield from self._tool(body, step_id)
        elif step_type not in ("user_input", "finish"):
            self.seen.coverage["unknown_step_type"] += 1
            self.seen.unrecognized.add(f"step_type:{_label(step_type)}")

    def _usage(self, body: Json, index: int) -> UsageEvent | None:
        usage = body.get("usage")
        if not isinstance(usage, dict) or index in self.seen.metered:
            return None
        uncached, output = _count(usage.get("input_tokens")), _count(usage.get("output_tokens"))
        if uncached is None or output is None:
            self.seen.coverage["malformed_usage"] += 1
            return None
        # One charge per step; agy reports no cost. Its input_tokens exclude cache reads, so the prompt is their sum.
        self.seen.metered.add(index)
        cached = _count(usage.get("cache_read_tokens"))
        return UsageEvent(scope="turn", message_id=f"step-{index}", model_name=self.seen.native_model or self.model,
                          usage=TokenUsage(input_tokens=uncached + (cached or 0), output_tokens=output,
                                           cached_tokens=cached, reasoning_tokens=_count(usage.get("thinking_tokens"))))

    def _response(self, body: Json, index: int, step_id: str) -> Iterator[AgentEvent]:
        if self.seen.turn.message_id not in (None, step_id):
            # The previous response's tool steps are over: its turn closes with them inside.
            yield from self._close_turn()
        delta = body.get("text_delta")
        if isinstance(delta, str) and delta:
            self.seen.turn.text = True
            yield TextEvent(text=delta)
        if (usage := self._usage(body, index)) is not None:
            self.seen.turn.duration_ms = _milliseconds(body.get("duration_seconds"))
            if self.seen.turn.text:
                yield usage
            else:
                self.seen.turn.usage = usage  # the recorder folds usage without an open step into the previous turn
        if body.get("state") == "DONE":
            self.seen.turn.message_id = step_id

    def _tool(self, body: Json, step_id: str) -> Iterator[AgentEvent]:
        info = body.get("tool_info")
        info = info if isinstance(info, dict) else {}
        name, state = body.get("tool_name") or info.get("name"), body.get("state")
        if not isinstance(name, str) or not name:
            self.seen.coverage["malformed_step"] += 1
            return
        if state != "ACTIVE" and state not in _COMPLETED_TOOL_STATES:
            self.seen.coverage["unknown_tool_state"] += 1
            return
        if step_id not in self.seen.started:
            parameters = info.get("parameters")
            yield from self._tool_start(step_id, name, parameters if isinstance(parameters, dict) else {})
        if state in _COMPLETED_TOOL_STATES:
            yield _tool_result(step_id, str(state), info)

    def _tool_start(self, step_id: str, name: str, parameters: Json) -> Iterator[AgentEvent]:
        self.seen.started.add(step_id)
        if self.host is not None and not (name == MCP_TOOL and parameters.get("ServerName") == HOST_SERVER):
            # agy ran this start itself; the endpoint charges this attempt's own host calls.
            self.host.observe_native_start(step_id, name)
        yield ToolStartEvent(id=step_id, name=name, input=parameters)
        if self.seen.turn.usage is not None:
            yield self.seen.turn.usage
            self.seen.turn.usage = None

    def _coverage(self) -> Iterator[AgentEvent]:
        if self.seen.coverage:
            _logger.warning("antigravity parser coverage gaps: %s", dict(self.seen.coverage))
            yield DiagnosticEvent(
                code="antigravity_parser_coverage",
                message="The agy stream contained shapes outside the recorded contract; they were not interpreted.",
                metadata={"reasons": dict(self.seen.coverage),
                          "unrecognized": list[JsonValue](sorted(self.seen.unrecognized)[:16])})

    def _denied(self, terminal: Json) -> Iterator[AgentEvent]:
        denied = terminal.get("denied_actions")
        if not isinstance(denied, list) or not denied:
            return
        actions = Counter(_bounded(item.get("action") if isinstance(item, dict) else None)[:64]
                          for item in denied[:64])
        yield DiagnosticEvent(code="antigravity_denied_actions", message="agy denied actions itself during this turn.",
                              metadata={"actions": dict(actions), "total": len(denied)})
        if self.host is not None and "mcp" in actions and not self.host.binding.possibly_accepted:
            # The host never saw this call, and nothing the model resubmits changes a permission denial.
            raise AntigravityError("agy denied a host tool call itself before acceptance; the turn failed",
                                   category="TRANSPORT", retryable=False)

    def finalize(self, status: ExitStatus) -> Iterator[AgentEvent]:
        if self.host is not None and self.host.binding.fatal_error is not None:
            raise self.host.binding.fatal_error
        if status.cleanup_expired:
            raise AntigravityError(f"agy process cleanup did not complete within {self.cleanup_timeout_s or 0:g}s",
                                   category="TIMEOUT", retryable=False)
        yield from self._coverage()
        terminal = self.seen.terminal
        if terminal is None or terminal.get("status") != "SUCCESS" or not self.seen.initialized or status.returncode:
            raise self._failure(status)
        yield from self._denied(terminal)
        response = terminal.get("response")
        if isinstance(response, str) and response.strip() and not self.seen.turn.text:
            # The final message did not stream as deltas; the terminal response is its only copy.
            yield from self._close_turn()
            yield TextEvent(text=response)
            self.seen.turn.message_id = ""
        yield from self._close_turn()
        yield self._result_event(terminal)
        if self.host is not None and not self.host.binding.closed:
            raise UnsubmittedTurn("Antigravity completed its turn without an accepted structured_output submission")

    def _result_event(self, terminal: Json) -> ResultEvent:
        continuation = (ContinuationToken(backend="antigravity", data={"conversation_id": self.seen.conversation_id})
                        if self.persist_session and self.seen.conversation_id else None)
        structured = terminal.get("structured_output") if self.native_schema else None
        if self.host is not None:
            # Host acceptance is the only result; SUCCESS, EOF, zero exit and cleanup settle it.
            structured = self.host.binding.accepted_result
            self.host.binding.native_settled = self.host.binding.accepted
        return ResultEvent(structured_output=structured, continuation=continuation,
                           model_name=self.seen.native_model or self.model, session_id=self.seen.conversation_id,
                           duration_ms=_milliseconds(terminal.get("duration_seconds")))

    def _mark_ready(self) -> None:
        self.seen.ready = True
        if (lifecycle := current_lifecycle()) is not None:
            lifecycle.ready()

    def _require_host_ready(self) -> None:
        if self.host is None:
            return
        if not self.host.ready:
            raise self.host.fatal("Antigravity did not list the host tools before model work",
                                  code="native_readiness")
        self._mark_ready()

    def _expire_stall(self, error: StreamStalledError, *, done: bool) -> None:
        if self.host is not None and self.host.ready:
            self._mark_ready()
        if done:
            _expire("terminal_drain")
            return
        stage = pre_call_launch_stage(
            error, saw_line=self.seen.saw_line, ready=self.seen.ready, bound=self.host is not None)
        if stage is None:
            _expire("preterminal_stream")
            return
        _expire(stage)
        if stage != "launch_process_start":
            raise StreamStalledError(error.cli, error.timeout_s, stage=stage, pre_call=True) from error

    def failed(self, error: Exception, status: ExitStatus) -> Iterator[AgentEvent]:
        del status  # a stall or reap expiry is classified from protocol state alone
        if (self.host is not None and self.host.binding.fatal_error is not None
                and error is not self.host.binding.fatal_error):
            raise self.host.binding.fatal_error from error
        done = self.seen.terminal is not None
        if isinstance(error, StreamStalledError):
            self._expire_stall(error, done=done)
            if done:
                # The turn may have completed its work: a fresh attempt could repeat a mutation.
                raise AntigravityError("agy reported its result but did not close its output; the turn was not "
                                       "retried", category="TIMEOUT", retryable=False) from error
        elif isinstance(error, TimeoutError):  # only the reap allowance raises one here
            _expire("process_reap")
            raise AntigravityError(
                f"agy closed its output but its exit was not observed within {self.reap_timeout_s or 0:g}s",
                category="TIMEOUT", retryable=False if done else None) from error
        return iter(())

    def _failure(self, status: ExitStatus) -> AntigravityError:
        """Classify a turn that did not reach SUCCESS with an observed zero exit."""
        error = self.seen.terminal.get("error") if self.seen.terminal is not None else None
        error_text = error if isinstance(error, str) else ""
        if error_text == "interrupted":
            return AntigravityError("Antigravity turn was interrupted before it completed",
                                    category="CANCELLED", retryable=False)
        if "authentication failed or timed out" in error_text.casefold():
            return AntigravityError(
                "Antigravity authentication failed or timed out. Sign in by running `agy` interactively with the "
                f"agy home this run selects ({_HOME_HINT}), or provide API-key or Vertex credentials, then retry.",
                category="AUTH_CONFIG", retryable=False)
        stated = self.seen.stderr_error.get("retryable")
        retryable = stated if type(stated) is bool else None
        detail = self.seen.stderr_error.get("short_error") or error_text
        if status.returncode:
            message = process_exit_message("Antigravity", status.returncode, status.excerpt)
            message = f"Antigravity turn failed: {_bounded(detail)}\n{message}" if detail else message
            return AntigravityError(message, category="PROCESS_EXIT", retryable=bool(retryable))
        if self.seen.terminal is None:
            # Nothing completed: a truncated stream may be retried unless agy said otherwise.
            return AntigravityError("agy exited without a terminal result event", category="TRANSPORT",
                                    retryable=retryable)
        return AntigravityError(
            f"Antigravity turn did not succeed (status {_bounded(self.seen.terminal.get('status'))!r}): "
            f"{_bounded(detail) or 'no error text'}", category="TRANSPORT", retryable=bool(retryable))

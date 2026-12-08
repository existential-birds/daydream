"""Pure decoding of the Codex CLI's public JSONL stream for one invocation.

The codec turns public events into normalized events, keeps bounded parser coverage,
fixes the terminal-drain allowance at the first ``turn.completed`` and decides the
outcome after the driver's reap and cleanup. It spawns nothing and owns no process.
"""

from __future__ import annotations

import errno
import json
import logging
import uuid
from collections import Counter
from pathlib import Path
from typing import TYPE_CHECKING, Literal

from pydantic import JsonValue, TypeAdapter, ValidationError

from daydream import clock
from daydream.backends import (
    AgentEvent,
    CodexSettings,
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
from daydream.backends.driver import ExitStatus, SpawnSpec, StreamStalledError, process_exit_message
from daydream.backends.host_endpoint import HOST_SERVER, McpHostEndpoint
from daydream.backends.lifecycle import LifecycleStage, current_lifecycle
from daydream.backends.wire import Soft, Wire
from daydream.host_tools import UnsubmittedTurn
from daydream.pricing import compute_cost_from_totals, effective_prices
from daydream.redaction import redact_structured_text
from daydream.shell_display import unwrap_shell_command

if TYPE_CHECKING:
    from collections.abc import Callable, Iterable, Iterator, Mapping

# External contract: this literal identifies the Codex CLI release and wire mode.
_TRANSPORT_COVERAGE_CONTRACT = "codex-cli-0.171.0-json-code-mode"
_LABEL_CHARS, _LABEL_DISTINCT = 64, 32
_TOOL_ITEMS = ("command_execution", "mcp_tool_call")
_TEXT_ITEMS = ("agent_message", "reasoning")
_KNOWN_ITEMS = (*_TOOL_ITEMS, *_TEXT_ITEMS, "file_change", "error")
_logger = logging.getLogger("daydream.backends.codex")


class _Usage(Wire):
    input_tokens: Soft[int] = None
    output_tokens: Soft[int] = None
    cached_input_tokens: Soft[int] = None
    reasoning_output_tokens: Soft[int] = None


class _Block(Wire):
    type: Soft[str] = None
    text: Soft[str] = None


class _TextBlock(Wire):
    type: Literal["text"]
    text: str


_TEXT_BLOCKS = TypeAdapter(list[_TextBlock])


class _Item(Wire):
    """One public item; a None scalar here means the native value had the wrong shape."""

    id: Soft[str] = None
    text: Soft[str] = None
    content: Soft[list[Soft[_Block]]] = None
    command: Soft[str] = ""
    tool: Soft[str] = "unknown"
    arguments: Soft[dict[str, JsonValue]] = {}  # noqa: RUF012 - pydantic copies field defaults
    server: JsonValue = None
    result: JsonValue = None
    error: JsonValue = None
    status: JsonValue = None
    exit_code: Soft[int] = -1
    aggregated_output: Soft[str] = ""

    def message(self) -> str:
        """Prefer nonempty top-level text, otherwise join text/output_text content blocks."""
        blocks = self.content or []
        return self.text or "".join(b.text for b in blocks if b and b.type in ("text", "output_text") and b.text)


class CodexError(Exception):
    """Codex failure retaining public error facts and narrow overload normalization."""

    def __init__(self, message: str, *, category: str | None = None, retryable: bool | None = None,
                 error_metadata: Mapping[str, JsonValue] | None = None) -> None:
        super().__init__(message)
        self.error_metadata = dict(error_metadata or {})
        codes = [code for key in ("codex_error_info", "code") if (code := self.error_metadata.get(key)) is not None]
        # Only positively identified public overloads opt in; any other code vetoes the text fallback.
        overloaded = all(code == "server_overloaded" for code in codes) if codes else (
            message == "Selected model is at capacity. Please try a different model.")
        if category is None and overloaded:
            category = "SERVER_ERROR"
        if "authentication required. run codex login to authenticate" in message.casefold().replace("`", ""):
            category = category if category in {"AUTH_CONFIG", "SCHEMA"} else "AUTH_CONFIG"
        self.category = category
        if retryable is not None:
            self.retryable = retryable


class CodexLifecycleError(CodexError):
    """A host lifecycle allowance expired; only a preterminal reap may be retried."""

    def __init__(self, stage: LifecycleStage, allowance_s: float, *, terminal: bool, stdout_eof: bool,
                 returncode: int | None) -> None:
        unmet = {"terminal_drain": "stdout EOF was not observed", "process_reap": "actual child exit was not "
                 "observed", "cleanup": "process-group cleanup did not complete"}.get(stage, stage)
        milestones = ["turn.completed received" if terminal else "turn.completed not observed",
                      "stdout EOF observed" if stdout_eof else "stdout EOF not observed",
                      "child exit not observed" if returncode is None else f"child exit {returncode} observed"]
        text = f"Codex {stage} timeout after {allowance_s:g}s: {unmet}; {', '.join(milestones)}; review incomplete."
        super().__init__(text + (" Automatic retry disabled after completion." if terminal else ""),
                         category="TIMEOUT", retryable=not terminal if stage == "process_reap" else False)


class _Coverage:
    """Bounded parser coverage: each diagnostic code is emitted once early and again only when changed."""

    def __init__(self) -> None:
        self.unknown: dict[str, Counter[str]] = {"unknown_event_types": Counter(), "unknown_item_types": Counter()}
        self.overflow: Counter[str] = Counter()
        self.malformed: Counter[str] = Counter()
        self.warnings: Counter[str] = Counter()
        self.non_json = self.error_items = 0
        self._emitted: dict[str, str] = {}

    def record_unknown(self, kind: str, value: JsonValue) -> None:
        label = ("<non-scalar>" if isinstance(value, dict | list)
                 else redact_structured_text(str(value))[:_LABEL_CHARS])
        counter = self.unknown[kind]
        if label in counter or len(counter) < _LABEL_DISTINCT:
            counter[label] += 1
        else:
            self.overflow[kind] += 1

    def warn(self, reason: str) -> None:
        self.warnings[reason] += 1
        _logger.warning("codex parser warning: %s", reason.replace("_", " "))

    def _diagnostics(self) -> Iterator[DiagnosticEvent]:
        if self.error_items:
            yield DiagnosticEvent("codex_transport_coverage", "The current Codex public stream contains "
                                  "uncorrelated error items; tool coverage is incomplete.", {
                                      "coverage": "incomplete", "reason": "uncorrelated_public_error_item",
                                      "occurrences": self.error_items, "contract": _TRANSPORT_COVERAGE_CONTRACT})
        if any(self.unknown.values()) or self.overflow or self.malformed or self.non_json or self.warnings:
            yield DiagnosticEvent("codex_parser_coverage", "The Codex public stream contained parser coverage gaps.", {
                **{kind: {"total": sum(counter.values()) + self.overflow[kind], "labels": dict(counter),
                          "overflow": self.overflow[kind]} for kind, counter in self.unknown.items()},
                "malformed_shapes": dict(self.malformed), "non_json_lines": self.non_json,
                "warnings": {"total": sum(self.warnings.values()), "reasons": dict(self.warnings)}})

    def take(self, *, final: bool) -> list[DiagnosticEvent]:
        """Early: codes not yet emitted. Final: codes whose aggregate changed since emission."""
        fresh = []
        for event in self._diagnostics():
            signature = json.dumps([event.message, event.metadata], sort_keys=True)
            if (final and self._emitted.get(event.code) != signature) or event.code not in self._emitted:
                self._emitted[event.code] = signature
                fresh.append(event)
        return fresh


def _mcp_result_text(result: Mapping[str, JsonValue]) -> str:
    """Join text-only MCP content; other content becomes canonical JSON (structured content only without content)."""
    content = result.get("content")
    if not content and result.get("structured_content") is not None:
        content = result["structured_content"]
    if content is None or isinstance(content, str):
        return content or ""
    try:
        return "\n".join(block.text for block in _TEXT_BLOCKS.validate_python(content))
    except ValidationError:
        return json.dumps(content, sort_keys=True, separators=(",", ":"), ensure_ascii=False)


def _relative_change(path: str, root: Path) -> str:
    inside = Path(path).is_absolute() and Path(path).is_relative_to(root)
    return str(Path(path).relative_to(root)) if inside else path


def _change_map(changes: JsonValue) -> dict[str, JsonValue] | None:
    """Native file changes keyed by path (the map shape, or the list shape with ``path``/``file_path``)."""
    if isinstance(changes, list):
        entries = [entry for entry in changes if isinstance(entry, dict)]
        return {str(path): entry for entry in entries if (path := entry.get("path") or entry.get("file_path"))}
    return changes if isinstance(changes, dict) else None


def _file_change_events(item: dict[str, JsonValue], root: Path) -> tuple[ToolStartEvent, ToolResultEvent]:
    """A synthetic patch start/result pair (no native start); scalar ``file``/``action`` stay for supervisors.

    In-checkout absolute paths become relative; a missing status means success."""
    item_id, changes = str(item.get("id") or uuid.uuid4()), _change_map(item.get("changes"))
    if changes is None and "file_path" in item:  # the legacy scalar shape
        path, action = item.get("file_path", "unknown"), item.get("action", "modified")
        return (ToolStartEvent(item_id, "patch", {"file": path, "action": action}),
                ToolResultEvent(item_id, f"{action}: {path}", is_error=False))
    if changes is None:
        fields = {key: value for key, value in item.items() if key != "type" and value != "unknown"}
        output = f"unparseable file_change item: {json.dumps(fields)[:500]}"
        return (ToolStartEvent(item_id, "patch", {"file_change": fields}),
                ToolResultEvent(item_id, output, is_error=True, status=str(item.get("status") or "") or None))
    parsed: list[dict[str, JsonValue]] = [
        {"path": _relative_change(path, root),
         "kind": entry.get("type", "unknown") if isinstance(entry, dict) else "unknown"}
        for path, entry in changes.items()]
    status = str(item.get("status") or "completed")
    output = ("File change declined by sandbox: " if status == "declined" else "") + ", ".join(
        f"{change['kind']}: {change['path']}" for change in parsed)[:500]
    if status in ("failed", "declined"):
        output += "".join(f"\n{name}: {str(item[name])[:500]}" for name in ("stdout", "stderr") if item.get(name))
    single = {"file": parsed[0]["path"], "action": parsed[0]["kind"]} if len(parsed) == 1 else {}
    start = ToolStartEvent(item_id, "patch", {"changes": parsed, "file": "unknown", "action": "modified", **single})
    return start, ToolResultEvent(item_id, output, is_error=status != "completed", status=status)


class CodexCodec:
    """One invocation's public-stream decoding, terminal accounting and outcome."""

    def __init__(self, spec: SpawnSpec, settings: CodexSettings, *, idle_s: float | None,
                 host: McpHostEndpoint | None, result: Callable[[str | None], ResultEvent]) -> None:
        self.spec = spec
        self.reap_timeout_s: float | None = settings.process_reap_timeout_s
        self.cleanup_timeout_s: float | None = settings.cleanup_timeout_s
        self._settings, self._idle_s, self._host, self._result = settings, idle_s, host, result
        argv = spec.argv
        self._root, self._model = Path(argv[argv.index("--cd") + 1]), argv[argv.index("--model") + 1]
        self._lifecycle = current_lifecycle()
        self._coverage = _Coverage()
        self._terminal: float | None = None
        self._completed = False
        self._thread_id: str | None = None
        self._pending: ResultEvent | None = None
        self._fifo: dict[str, list[str]] = {}
        self._updated: dict[str, list[str]] = {}
        self._orphans = self._active = 0

    def line_timeout(self) -> float | None:
        return self._idle_s if self._terminal is None else max(0.0, self._terminal - clock.monotonic())

    def decode(self, line: str) -> Iterator[AgentEvent]:
        # A diagnostic precedes the event whose decoding revealed the gap.
        for event in self._dispatch(line):
            yield from self._coverage.take(final=False)
            yield event
        yield from self._coverage.take(final=False)
        if self._host is not None and self._host.binding.fatal_error is not None:
            raise self._host.binding.fatal_error  # a terminal host failure stops this conversation

    def _dispatch(self, line: str) -> Iterator[AgentEvent]:
        try:
            event: JsonValue = json.loads(line)
        except json.JSONDecodeError:
            self._coverage.non_json += 1  # only the count of non-JSON stdout lines is retained
            return
        if isinstance(event, dict):
            yield from self._route(event)
        else:
            self._coverage.malformed["event_not_object"] += 1

    def _route(self, event: dict[str, JsonValue]) -> Iterator[AgentEvent]:
        match kind := event.get("type", ""):
            case dict() | list():
                self._coverage.malformed["event_type_not_scalar"] += 1
            case "thread.started":
                thread_id = event.get("thread_id")
                self._thread_id = thread_id if isinstance(thread_id, str) else None
            case "turn.started":
                self._turn_started()
            case "turn.completed":
                yield from self._turn_completed(event.get("usage", {}))
            case "turn.failed":
                yield from self._turn_failed(event.get("error", {}))
            case "item.started" | "item.updated" | "item.completed":
                yield from self._item(kind, event.get("item", {}))
            case _:
                self._coverage.record_unknown("unknown_event_types", kind)

    def _turn_started(self) -> None:
        self._completed = False  # only an explicit public turn.started opens a new accounting boundary
        if self._host is not None and not self._host.ready:
            raise self._host.fatal("Codex did not list the host tools before model work", code="native_readiness")

    def _turn_completed(self, usage: JsonValue) -> Iterator[AgentEvent]:
        if self._completed:
            return  # a repeated completion never duplicates usage or replaces the captured result
        self._completed = True
        if self._terminal is None:  # fixed before yielding: downstream suspension cannot restart it
            self._terminal = clock.monotonic() + self._settings.terminal_drain_timeout_s
            if self._lifecycle is not None:
                self._lifecycle.terminal()
        if not isinstance(usage, dict):
            self._coverage.malformed["usage_not_object"] += 1
            usage = {}
        yield self._usage(_Usage.model_validate(usage))
        self._pending = self._result(self._thread_id)

    def _usage(self, usage: _Usage) -> UsageEvent:
        """Estimate cost from the price table: turn usage carries no id, model, finish reason or cost.

        Reasoning tokens are an output subset; unspecified cache_write_input_tokens are priced as input."""
        tokens = TokenUsage(input_tokens=usage.input_tokens, output_tokens=usage.output_tokens,
                            cached_tokens=usage.cached_input_tokens, reasoning_tokens=usage.reasoning_output_tokens)
        cost = compute_cost_from_totals(
            self._model, total_input_tokens=tokens.input_tokens or 0, cached_input_tokens=tokens.cached_tokens or 0,
            output_tokens=tokens.output_tokens or 0, prices=effective_prices(self.spec.env))
        return UsageEvent("turn", tokens, cost_usd=cost, cost_source="estimated", model_name=self._model)

    def _turn_failed(self, error: JsonValue) -> Iterator[AgentEvent]:
        metadata = error if isinstance(error, dict) else None
        message = (metadata or {}).get("message", "Unknown Codex error")
        yield from self._coverage.take(final=True)
        raise CodexError(str(message), error_metadata=metadata, retryable=False if self._terminal is not None else None)

    def _item(self, phase: str, raw: JsonValue) -> Iterator[AgentEvent]:
        if not isinstance(raw, dict):
            self._coverage.malformed["item_not_object"] += 1
            return
        kind = raw.get("type", "")
        if isinstance(kind, dict | list):
            self._coverage.malformed["item_type_not_scalar"] += 1
        elif kind not in _KNOWN_ITEMS:
            self._coverage.record_unknown("unknown_item_types", kind)
        elif phase == "item.started" and kind in _TOOL_ITEMS:
            yield self._tool_start(_Item.model_validate(raw), str(kind))
        elif phase == "item.updated" and kind in _TEXT_ITEMS:
            item = _Item.model_validate(raw)
            if (text := item.message()) and item.id:
                self._updated.setdefault(item.id, []).append(text)
        elif phase == "item.completed":
            yield from self._item_completed(raw, str(kind))

    def _tools(self, delta: int) -> None:
        self._active = max(0, self._active + delta)
        if self._lifecycle is not None:
            self._lifecycle.active_tools(self._active)

    def _tool_start(self, item: _Item, kind: str) -> ToolStartEvent:
        item_id = item.id
        if not item_id:  # idless starts and completions pair in FIFO order
            item_id = str(uuid.uuid4())
            self._fifo.setdefault(kind, []).append(item_id)
        self._tools(1)
        name, arguments = self._tool_call(item, kind)
        if self._host is not None and item.server != HOST_SERVER:
            self._host.observe_native_start(item_id, name)  # the endpoint charged its own host calls
        return ToolStartEvent(item_id, name, arguments)

    def _tool_call(self, item: _Item, kind: str) -> tuple[str, dict[str, JsonValue]]:
        if kind == "command_execution":
            if item.command is None:
                self._coverage.warn("command_not_string")
            return "shell", {"command": unwrap_shell_command(item.command or "")}
        if item.tool is None:
            self._coverage.warn("tool_not_string")
        if item.arguments is None:
            self._coverage.warn("tool_arguments_not_object")
        return item.tool or "unknown", item.arguments or {}

    def _claim(self, kind: str) -> str:
        """The oldest unconsumed idless start, or a deterministic orphan id with a warning."""
        fifo = self._fifo.get(kind, [])
        if fifo:
            return fifo.pop(0)
        self._coverage.warn("unmatched_tool_result")
        self._orphans += 1
        return f"codex-unmatched-{self._orphans - 1}"

    def _item_completed(self, raw: dict[str, JsonValue], kind: str) -> Iterator[AgentEvent]:
        item = _Item.model_validate(raw)
        match kind:
            case "agent_message" | "reasoning":
                text = item.message() or "".join(self._updated.pop(item.id or "", []))
                if text:
                    yield ThinkingEvent(text) if kind == "reasoning" else TextEvent(text)
                if kind == "agent_message":
                    yield TurnEndEvent()  # an empty completed message also delimits the final answer
            case "file_change":
                start, result = _file_change_events(raw, self._root)
                if self._host is not None:
                    self._host.observe_native_start(start.id, start.name)
                yield from (start, result)
            case "error":
                self._coverage.error_items += 1
            case _:
                self._tools(-1)
                item_id = item.id or self._claim(kind)
                yield self._command_result(item, item_id) if kind == "command_execution" else self._mcp_result(
                    item, item_id, has_result="result" in raw)

    @staticmethod
    def _command_result(item: _Item, item_id: str) -> ToolResultEvent:
        status = item.status if isinstance(item.status, str) else ""
        if status == "declined":
            return ToolResultEvent(item_id, "Command declined by sandbox", is_error=True, status="declined")
        return ToolResultEvent(item_id, item.aggregated_output or "", is_error=item.exit_code != 0,
                               exit_code=item.exit_code, status=status or None)

    def _mcp_result(self, item: _Item, item_id: str, *, has_result: bool) -> ToolResultEvent:
        result, error = item.result if isinstance(item.result, dict) else None, item.error
        if has_result and result is None:
            self._coverage.warn("tool_result_not_object")
        if (self._host is not None and error and item.server == HOST_SERVER
                and not self._host.binding.possibly_accepted):
            # The host never saw this call (often a refused approval); resubmission cannot fix it.
            detail = error.get("message") if isinstance(error, dict) else error
            raise CodexError("Codex failed a host tool call itself before acceptance and the invocation was "
                             f"stopped: {redact_structured_text(str(detail))[:256]}", category="TRANSPORT",
                             retryable=False)
        failed = result is not None and result.get("isError") is True
        # A result its MCP server marked as an error arrives only as a failed status.
        return ToolResultEvent(item_id, "" if result is None else _mcp_result_text(result),
                               is_error=bool(error) or failed or item.status == "failed",
                               status=item.status if isinstance(item.status, str) else None)

    def closing(self) -> None:
        if self._host is not None:
            self._host.binding.close_attempt()  # no callback is served while the process is torn down

    def _lifecycle_error(self, stage: LifecycleStage, allowance_s: float, status: ExitStatus, *,
                         stdout_eof: bool) -> CodexLifecycleError:
        if self._lifecycle is not None:
            self._lifecycle.expiry(stage)
        return CodexLifecycleError(stage, allowance_s, terminal=self._terminal is not None, stdout_eof=stdout_eof,
                                   returncode=status.returncode)

    def finalize(self, status: ExitStatus) -> Iterator[AgentEvent]:
        yield from self._coverage.take(final=True)
        if status.returncode:
            raise CodexError(process_exit_message("Codex", status.returncode, status.excerpt), category="PROCESS_EXIT")
        if self._pending is None or not self._completed:
            raise CodexError("Codex exited without valid public turn.completed or observed zero exit for its latest "
                             "turn", category="TRANSPORT", retryable=False if self._terminal is not None else None)
        if status.cleanup_expired:  # cleanup cannot manufacture a successful turn
            raise self._lifecycle_error("cleanup", self.cleanup_timeout_s or 0.0, status, stdout_eof=True)
        if self._host is not None:
            # Host acceptance is the only result; the completed turn, zero exit and cleanup settle it.
            self._pending.structured_output = self._host.binding.accepted_result
            self._host.binding.native_settled = self._host.binding.accepted
        yield self._pending
        if self._host is not None and not self._host.binding.closed:
            raise UnsubmittedTurn("Codex completed its turn without an accepted structured_output submission")

    def failed(self, error: Exception, status: ExitStatus) -> Iterable[AgentEvent]:
        stalled = isinstance(error, StreamStalledError)
        if stalled and self._terminal is not None:
            raise self._lifecycle_error("terminal_drain", self._settings.terminal_drain_timeout_s, status,
                                        stdout_eof=False) from error
        if stalled and self._lifecycle is not None:
            self._lifecycle.expiry("preterminal_stream")
        if type(error) is TimeoutError:  # the reap outlived its allowance
            raise self._lifecycle_error("process_reap", self.reap_timeout_s or 0.0, status, stdout_eof=True) from error
        if isinstance(error, OSError) and error.errno == errno.E2BIG and self._host is not None:
            # Developer instructions travel in one argument; only the platform knows its bound.
            raise CodexError("Codex could not start: the review instructions exceed this platform's single-argument "
                             "size", category="TRANSPORT", retryable=False) from error
        return ()

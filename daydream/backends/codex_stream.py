"""Pure decoding of one invocation's public Codex JSONL: events, bounded parser coverage, the
terminal-drain allowance fixed at the first ``turn.completed``, and the outcome after reap and cleanup."""

from __future__ import annotations

import errno
import json
import logging
import uuid
from collections import Counter
from pathlib import Path
from typing import TYPE_CHECKING, Literal

from pydantic import JsonValue, TypeAdapter, ValidationError

from daydream import backends as core, clock
from daydream.backends.driver import (
    Soft,
    StreamStalledError,
    Wire,
    attempt_lifecycle,
    pre_call_launch_stage,
    process_exit_message,
)
from daydream.backends.host_endpoint import HOST_SERVER, McpHostEndpoint
from daydream.backends.policy import unwrap_shell_command
from daydream.host_tools import UnsubmittedTurn
from daydream.pricing import compute_cost_from_totals, effective_prices
from daydream.redaction import redact_structured_text

if TYPE_CHECKING:
    from collections.abc import Iterable, Iterator, Mapping

    from daydream.backends.driver import ExitStatus, SpawnSpec
    from daydream.review_budget import LifecycleStage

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
    """One public item; a None scalar means the native value had the wrong shape."""
    id: Soft[str] = None
    text: Soft[str] = None
    content: Soft[list[Soft[_Block]]] = None
    command: Soft[str] = ""
    tool: Soft[str] = "unknown"
    arguments: Soft[dict[str, JsonValue]] = {}  # noqa: RUF012 - pydantic copies field defaults
    server: JsonValue = None
    result: JsonValue = None
    error: JsonValue = None
    status: Soft[str] = None
    exit_code: Soft[int] = -1
    aggregated_output: Soft[str] = ""

    def message(self) -> str:
        """Nonempty top-level text, otherwise the joined text/output_text content blocks."""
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
        self.overflow, self.malformed, self.warnings = Counter[str](), Counter[str](), Counter[str]()
        self.non_json = self.error_items = 0
        self._emitted: dict[str, str] = {}

    def record_unknown(self, kind: str, value: JsonValue) -> None:
        label = "<non-scalar>" if isinstance(value, dict | list) else redact_structured_text(str(value))[:_LABEL_CHARS]
        counter = self.unknown[kind]
        if label in counter or len(counter) < _LABEL_DISTINCT:
            counter[label] += 1
        else:
            self.overflow[kind] += 1

    def warn(self, reason: str) -> None:
        self.warnings[reason] += 1
        _logger.warning("codex parser warning: %s", reason.replace("_", " "))

    def _diagnostics(self) -> Iterator[core.DiagnosticEvent]:
        if self.error_items:
            yield core.DiagnosticEvent("codex_transport_coverage", "The current Codex public stream contains "
                                       "uncorrelated error items; tool coverage is incomplete.", {
                                           "coverage": "incomplete", "reason": "uncorrelated_public_error_item",
                                           "occurrences": self.error_items, "contract": _TRANSPORT_COVERAGE_CONTRACT})
        if any(self.unknown.values()) or self.overflow or self.malformed or self.non_json or self.warnings:
            yield core.DiagnosticEvent("codex_parser_coverage", "The Codex public stream contained parser coverage "
                                       "gaps.", {
                **{kind: {"total": sum(counter.values()) + self.overflow[kind], "labels": dict(counter),
                          "overflow": self.overflow[kind]} for kind, counter in self.unknown.items()},
                "malformed_shapes": dict(self.malformed), "non_json_lines": self.non_json,
                "warnings": {"total": sum(self.warnings.values()), "reasons": dict(self.warnings)}})

    def take(self, *, final: bool) -> list[core.DiagnosticEvent]:
        """Early: codes not yet emitted. Final: codes whose aggregate changed since emission."""
        fresh = []
        for event in self._diagnostics():
            signature = json.dumps([event.message, event.metadata], sort_keys=True)
            if self._emitted.get(event.code) != signature if final else event.code not in self._emitted:
                self._emitted[event.code] = signature
                fresh.append(event)
        return fresh


def _mcp_result_text(result: Mapping[str, JsonValue]) -> str:
    """Join text-only MCP content; other content becomes canonical JSON (structured content only without content)."""
    content = result.get("content") or result.get("structured_content") or ""
    if isinstance(content, str):
        return content
    try:
        return "\n".join(block.text for block in _TEXT_BLOCKS.validate_python(content))
    except ValidationError:
        return json.dumps(content, sort_keys=True, separators=(",", ":"), ensure_ascii=False)


def _changes(item: dict[str, JsonValue]) -> dict[str, JsonValue] | None:
    """Changes by path: a native list or mapping, or the legacy scalar shape as one change."""
    changes = item.get("changes")
    if isinstance(changes, list):
        entries = [entry for entry in changes if isinstance(entry, dict)]
        return {str(path): entry for entry in entries if (path := entry.get("path") or entry.get("file_path"))}
    if changes is None and "file_path" in item:
        return {str(item["file_path"]): {"type": item.get("action", "modified")}}
    return changes if isinstance(changes, dict) else None


def _file_change_events(item: dict[str, JsonValue], root: Path) -> tuple[core.ToolStartEvent, core.ToolResultEvent]:
    """A synthetic patch start/result pair; in-checkout absolute paths become relative, no status means success.

    Scalar ``file``/``action`` stay for supervisors; the legacy scalar shape is one change."""
    item_id, changes = str(item.get("id") or uuid.uuid4()), _changes(item)
    if changes is None:
        fields = {key: value for key, value in item.items() if key != "type" and value != "unknown"}
        return (core.ToolStartEvent(item_id, "patch", {"file_change": fields}),
                core.ToolResultEvent(item_id, f"unparseable file_change item: {json.dumps(fields)[:500]}",
                                     is_error=True, status=str(item.get("status") or "") or None))
    parsed: list[dict[str, JsonValue]] = [{
        "path": str(Path(path).relative_to(root)) if Path(path).is_absolute() and Path(path).is_relative_to(root)
        else path, "kind": entry.get("type", "unknown") if isinstance(entry, dict) else "unknown",
    } for path, entry in changes.items()]
    status = str(item.get("status") or "completed")
    output = ("File change declined by sandbox: " if status == "declined" else "") + ", ".join(
        f"{change['kind']}: {change['path']}" for change in parsed)[:500]
    if status in ("failed", "declined"):
        output += "".join(f"\n{name}: {str(item[name])[:500]}" for name in ("stdout", "stderr") if item.get(name))
    single = {"file": parsed[0]["path"], "action": parsed[0]["kind"]} if len(parsed) == 1 else {}
    listed: list[JsonValue] = [*parsed]
    start = core.ToolStartEvent(item_id, "patch", {"changes": listed, "file": "unknown", "action": "modified",
                                                   **single})
    return start, core.ToolResultEvent(item_id, output, is_error=status != "completed", status=status)


class CodexCodec:
    """One invocation's public-stream decoding, terminal accounting and outcome."""

    def __init__(self, spec: SpawnSpec, settings: core.CodexSettings, *, idle_s: float | None,
                 host: McpHostEndpoint | None, resumable: bool) -> None:
        self.spec = spec
        self.reap_timeout_s: float | None = settings.process_reap_timeout_s
        self.cleanup_timeout_s: float | None = settings.cleanup_timeout_s
        self._drain_s, self._idle_s, self._host, self._resumable = (
            settings.terminal_drain_timeout_s, idle_s, host, resumable)
        argv = spec.argv
        self._root, self._model = Path(argv[argv.index("--cd") + 1]), argv[argv.index("--model") + 1]
        self._lifecycle, self._coverage = attempt_lifecycle(), _Coverage()
        self._terminal: float | None = None
        self._completed = self._saw_line = self._ready = False
        self._thread_id: str | None = None
        self._pending: core.ResultEvent | None = None
        self._fifo: dict[str, list[str]] = {}
        self._updated: dict[str, list[str]] = {}
        self._orphans = self._active = 0

    def line_timeout(self) -> float | None:
        return self._idle_s if self._terminal is None else max(0.0, self._terminal - clock.monotonic())

    def decode(self, line: str) -> Iterator[core.AgentEvent]:
        self._saw_line = True
        # A diagnostic precedes the event whose decoding revealed the gap.
        for event in self._dispatch(parsed) if (parsed := self._parse(line)) is not None else ():
            yield from self._coverage.take(final=False)
            yield event
        yield from self._coverage.take(final=False)
        if self._host is not None and self._host.binding.fatal_error is not None:
            raise self._host.binding.fatal_error  # a terminal host failure stops this conversation

    def _parse(self, line: str) -> dict[str, JsonValue] | None:
        try:
            event: JsonValue = json.loads(line)
        except json.JSONDecodeError:
            self._coverage.non_json += 1  # only the count of non-JSON stdout lines is retained
            return None
        if not isinstance(event, dict):
            self._coverage.malformed["event_not_object"] += 1
            return None
        return event

    def _dispatch(self, event: dict[str, JsonValue]) -> Iterator[core.AgentEvent]:
        match kind := event.get("type", ""):
            case dict() | list():
                self._coverage.malformed["event_type_not_scalar"] += 1
            case "thread.started":
                self._thread_id = str(event.get("thread_id") or "") or None
            case "turn.started":
                self._start_turn()
            case "turn.failed":
                yield from self._coverage.take(final=True)
                error = event.get("error")
                metadata = error if isinstance(error, dict) else {}
                raise CodexError(str(metadata.get("message", "Unknown Codex error")), error_metadata=metadata,
                                 retryable=False if self._terminal is not None else None)
            case "turn.completed":
                yield from self._turn_completed(event.get("usage", {}))
            case "item.started" | "item.updated" | "item.completed":
                yield from self._item(kind, event.get("item", {}))
            case _:
                self._coverage.record_unknown("unknown_event_types", kind)

    def _mark_ready(self) -> None:
        self._ready = True
        self._lifecycle.ready()

    def _start_turn(self) -> None:
        self._completed = False  # only an explicit public turn.started opens a new accounting boundary
        if self._host is not None:
            if not self._host.ready:
                raise self._host.fatal("Codex did not list the host tools before model work", code="native_readiness")
            self._mark_ready()

    def _turn_completed(self, usage: JsonValue) -> Iterator[core.AgentEvent]:
        if self._completed:
            return  # a repeated completion never duplicates usage or replaces the captured result
        self._completed = True
        if self._terminal is None:  # fixed before yielding: downstream suspension cannot restart it
            self._terminal = clock.monotonic() + self._drain_s
            self._lifecycle.terminal()
        if not isinstance(usage, dict):
            self._coverage.malformed["usage_not_object"] += 1
        yield self._usage(_Usage.model_validate(usage if isinstance(usage, dict) else {}))
        token = core.ContinuationToken("codex", {"thread_id": self._thread_id})
        self._pending = core.ResultEvent(None, token if self._resumable and self._thread_id else None,
                                         model_name=self._model, session_id=self._thread_id)

    def _usage(self, usage: _Usage) -> core.UsageEvent:
        """Estimated cost (turn usage carries no cost); reasoning is an output subset, cache writes price as input."""
        tokens = core.TokenUsage(usage.input_tokens, usage.output_tokens, usage.cached_input_tokens,
                                 reasoning_tokens=usage.reasoning_output_tokens)
        cost = compute_cost_from_totals(
            self._model, total_input_tokens=tokens.input_tokens or 0, cached_input_tokens=tokens.cached_tokens or 0,
            output_tokens=tokens.output_tokens or 0, prices=effective_prices(self.spec.env))
        return core.UsageEvent("turn", tokens, cost_usd=cost, cost_source="estimated", model_name=self._model)

    def _item(self, phase: str, raw: JsonValue) -> Iterator[core.AgentEvent]:
        if not isinstance(raw, dict):
            self._coverage.malformed["item_not_object"] += 1
            return
        kind, item = raw.get("type", ""), _Item.model_validate(raw)
        if isinstance(kind, dict | list):
            self._coverage.malformed["item_type_not_scalar"] += 1
        elif kind not in _KNOWN_ITEMS:
            self._coverage.record_unknown("unknown_item_types", kind)
        elif phase == "item.started" and kind in _TOOL_ITEMS:
            yield self._tool_start(item, str(kind))
        elif phase == "item.updated" and kind in _TEXT_ITEMS and item.id and (text := item.message()):
            self._updated.setdefault(item.id, []).append(text)
        elif phase == "item.completed":
            yield from self._item_completed(raw, item, str(kind))

    def _tools(self, delta: int) -> None:
        self._active = max(0, self._active + delta)
        self._lifecycle.active_tools(self._active)

    def _tool_start(self, item: _Item, kind: str) -> core.ToolStartEvent:
        item_id = item.id
        if not item_id:  # idless starts and completions pair in FIFO order
            item_id = str(uuid.uuid4())
            self._fifo.setdefault(kind, []).append(item_id)
        self._tools(1)
        shell = kind == "command_execution"
        gaps = {"command_not_string": item.command} if shell else {
            "tool_not_string": item.tool, "tool_arguments_not_object": item.arguments}
        for reason in [reason for reason, value in gaps.items() if value is None]:
            self._coverage.warn(reason)
        command: dict[str, JsonValue] = {"command": unwrap_shell_command(item.command or "")}
        name, arguments = ("shell", command) if shell else (item.tool or "unknown", item.arguments or {})
        if self._host is not None and item.server != HOST_SERVER:
            self._host.observe_native_start(item_id, name)  # the endpoint charged its own host calls
        return core.ToolStartEvent(item_id, name, arguments)

    def _claim(self, kind: str) -> str:
        """The oldest unconsumed idless start, or a deterministic orphan id with a warning."""
        if fifo := self._fifo.get(kind):
            return fifo.pop(0)
        self._coverage.warn("unmatched_tool_result")
        self._orphans += 1
        return f"codex-unmatched-{self._orphans - 1}"

    def _item_completed(self, raw: dict[str, JsonValue], item: _Item, kind: str) -> Iterator[core.AgentEvent]:
        match kind:
            case "agent_message" | "reasoning":
                yield from self._text_completed(item, kind)
            case "file_change":
                start, result = _file_change_events(raw, self._root)
                if self._host is not None:
                    self._host.observe_native_start(start.id, start.name)
                yield from (start, result)
            case "error":
                self._coverage.error_items += 1
            case _:
                self._tools(-1)
                yield self._tool_result(item, item.id or self._claim(kind), kind, has_result="result" in raw)

    def _text_completed(self, item: _Item, kind: str) -> Iterator[core.AgentEvent]:
        if text := item.message() or "".join(self._updated.pop(item.id or "", [])):
            yield core.ThinkingEvent(text) if kind == "reasoning" else core.TextEvent(text)
        if kind == "agent_message":
            yield core.TurnEndEvent()  # an empty completed message also delimits the final answer

    def _tool_result(self, item: _Item, item_id: str, kind: str, *, has_result: bool) -> core.ToolResultEvent:
        if kind == "command_execution":
            if item.status == "declined":
                return core.ToolResultEvent(item_id, "Command declined by sandbox", is_error=True, status="declined")
            return core.ToolResultEvent(item_id, item.aggregated_output or "", is_error=item.exit_code != 0,
                                        exit_code=item.exit_code, status=item.status or None)
        result = item.result if isinstance(item.result, dict) else None
        if has_result and result is None:
            self._coverage.warn("tool_result_not_object")
        self._refuse_native_failure(item)
        # A result its MCP server marked as an error arrives only as a failed status.
        failed = bool(item.error) or item.status == "failed" or (result or {}).get("isError") is True
        return core.ToolResultEvent(item_id, "" if result is None else _mcp_result_text(result), is_error=failed,
                                    status=item.status)

    def _refuse_native_failure(self, item: _Item) -> None:
        """The host never saw this failed call (often a refused approval); resubmission cannot fix it."""
        error = item.error
        if not error or item.server != HOST_SERVER or self._host is None or self._host.binding.possibly_accepted:
            return
        detail = error.get("message") if isinstance(error, dict) else error
        raise CodexError("Codex failed a host tool call itself before acceptance and the invocation was "
                         f"stopped: {redact_structured_text(str(detail))[:256]}", category="TRANSPORT", retryable=False)

    def closing(self) -> None:
        if self._host is not None:
            self._host.binding.close_attempt()  # no callback is served while the process is torn down

    def _expired(self, stage: LifecycleStage, allowance_s: float | None, status: ExitStatus, *,
                 stdout_eof: bool) -> CodexLifecycleError:
        self._lifecycle.expiry(stage)
        return CodexLifecycleError(stage, allowance_s or 0.0, terminal=self._terminal is not None,
                                   stdout_eof=stdout_eof, returncode=status.returncode)

    def finalize(self, status: ExitStatus) -> Iterator[core.AgentEvent]:
        yield from self._coverage.take(final=True)
        if status.returncode:
            raise CodexError(process_exit_message("Codex", status.returncode, status.excerpt), category="PROCESS_EXIT")
        if self._pending is None or not self._completed:
            raise CodexError("Codex exited without valid public turn.completed or observed zero exit for its latest "
                             "turn", category="TRANSPORT", retryable=False if self._terminal is not None else None)
        if status.cleanup_expired:  # cleanup cannot manufacture a successful turn
            raise self._expired("cleanup", self.cleanup_timeout_s, status, stdout_eof=True)
        if self._host is not None:
            # Host acceptance is the only result; the completed turn, zero exit and cleanup settle it.
            self._pending.structured_output = self._host.binding.accepted_result
            self._host.binding.native_settled = self._host.binding.accepted
        yield self._pending
        if self._host is not None and not self._host.binding.closed:
            raise UnsubmittedTurn("Codex completed its turn without an accepted structured_output submission")

    def _stall_failed(self, error: StreamStalledError, status: ExitStatus) -> None:
        if self._host is not None and self._host.ready:
            self._mark_ready()
        if self._terminal is not None:
            raise self._expired("terminal_drain", self._drain_s, status, stdout_eof=False) from error
        stage = pre_call_launch_stage(
            error, saw_line=self._saw_line, ready=self._ready, bound=self._host is not None)
        if stage is None:
            self._lifecycle.expiry("preterminal_stream")
            return
        self._lifecycle.expiry(stage)
        if stage != "launch_process_start":
            raise StreamStalledError(error.cli, error.timeout_s, stage=stage, pre_call=True) from error

    def failed(self, error: Exception, status: ExitStatus) -> Iterable[core.AgentEvent]:
        if (self._host is not None and self._host.binding.fatal_error is not None
                and error is not self._host.binding.fatal_error):
            raise self._host.binding.fatal_error from error
        if isinstance(error, StreamStalledError):
            self._stall_failed(error, status)
        if type(error) is TimeoutError:  # the reap outlived its allowance
            raise self._expired("process_reap", self.reap_timeout_s, status, stdout_eof=True) from error
        if isinstance(error, OSError) and error.errno == errno.E2BIG and self._host is not None:
            # Developer instructions travel in one argument; only the platform knows its bound.
            raise CodexError("Codex could not start: the review instructions exceed this platform's single-argument "
                             "size", category="TRANSPORT", retryable=False) from error
        return ()

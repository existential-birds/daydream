"""Per-attempt presentation of agent events to a log, callback or live console sink.

Every displayed value is redacted whole before it is selected, cut or wrapped, so a
truncation can never shorten a credential into an unmatchable fragment.
"""

from __future__ import annotations

import inspect
import json
from typing import TYPE_CHECKING, Literal, Protocol

from rich.markdown import Markdown
from rich.status import Status
from rich.text import Text

from daydream.backends import AgentEvent, TextEvent, ThinkingEvent, ToolResultEvent, ToolStartEvent, UsageEvent
from daydream.backends.policy import display_shell_command
from daydream.redaction import redact_structured_text, redact_value
from daydream.ui.console import print_warning

if TYPE_CHECKING:
    from collections.abc import Callable, Mapping

    from rich.console import Console

_SUMMARY_MAX_CHARS = 200
_RESULT_MAX_LINES = 20
_THINKING_MAX_CHARS = 300

# Preferred argument per tool; unknown tools fall back to their first nonblank string.
_PRIMARY_TOOL_ARG: dict[str, tuple[str, ...]] = {
    "Read": ("file_path",),
    "Write": ("file_path",),
    "Edit": ("file_path",),
    "NotebookEdit": ("notebook_path", "file_path"),
    "Glob": ("pattern",),
    "Grep": ("pattern",),
    "Bash": ("command", "description"),
    "shell": ("command", "description"),
    "Skill": ("skill",),
    "Task": ("description", "subagent_type"),
    "Agent": ("description", "subagent_type"),
    "TaskCreate": ("subject",),
    "TaskOutput": ("task_id",),
    "TaskStop": ("task_id",),
    "TaskGet": ("taskId",),
    "TaskUpdate": ("taskId",),
    "WebFetch": ("url",),
    "WebSearch": ("query",),
}
# Plumbing arguments never lead a summary.
_MECHANICAL_TOOL_ARGS = frozenset({"block", "timeout"})


def tool_summary(name: str, args: Mapping[str, object]) -> str:
    """Return the redacted primary argument of one tool call, cut after redaction."""
    safe = redact_value(dict(args))
    for key in (*_PRIMARY_TOOL_ARG.get(name, ()), *safe):
        value = safe.get(key)
        if key in _MECHANICAL_TOOL_ARGS or not isinstance(value, str) or not value.strip():
            continue
        if name == "shell" and key == "command":  # Codex wraps commands for replay; show the cd-stripped form.
            value = redact_structured_text(display_shell_command(str(args[key])))
        return value[:_SUMMARY_MAX_CHARS]
    return ""


def _print_log(value: str) -> None:
    """Redact a complete verbose payload before printing it."""
    print(redact_structured_text(value), flush=True)


def _lines(text: str) -> list[str]:
    return redact_structured_text(text).strip().split("\n")


class _Sink:
    """Renders one attempt's narration, events and notices; tool ids map to their display labels."""

    buffers_text = True

    def __init__(self) -> None:
        self.tools: dict[str, str] = {}

    async def text(self, text: str) -> None:
        self.drain(text)

    def drain(self, text: str) -> None:
        """Print buffered narration synchronously, including during cancellation."""

    async def event(self, event: AgentEvent) -> None:
        """Render one non-text event."""

    async def notice(self, kind: Literal["aborted", "retry"], message: str) -> None:
        """Report an abort or retry in this sink's own wording."""

    def stop(self) -> None:
        self.tools.clear()


class _LogSink(_Sink):
    """Plain redacted lines on stdout (``--log``)."""

    def drain(self, text: str) -> None:
        if text:
            _print_log(text)

    async def event(self, event: AgentEvent) -> None:
        if isinstance(event, ThinkingEvent):
            _print_log(f"[thinking] {event.text}")
        elif isinstance(event, ToolStartEvent):
            self.tools[event.id] = event.name
            _print_log(f"[tool:{event.name}] {tool_summary(event.name, event.input)}")
        elif isinstance(event, ToolResultEvent):
            status = "ERROR" if event.is_error else "result"
            line = _lines(event.output)[0][:_SUMMARY_MAX_CHARS] or "(empty)"
            _print_log(f"[tool:{self.tools.pop(event.id, 'unknown')} {status}] {line}")
        elif isinstance(event, UsageEvent) and event.scope == "turn":
            _print_log(f"[metrics] prompt={event.usage.input_tokens} completion={event.usage.output_tokens}")
        elif isinstance(event, UsageEvent):
            _print_log(f"[cost] {'unknown' if event.cost_usd is None else f'${event.cost_usd:.4f}'}")

    async def notice(self, kind: Literal["aborted", "retry"], message: str) -> None:
        _print_log(f"[{kind}] {message}")


class _CallbackSink(_Sink):
    """One-line progress delivered to a fan-out caller's callback; narration keeps only its last line."""

    def __init__(self, callback: Callable[[Text], object]) -> None:
        super().__init__()
        self.callback = callback

    async def _send(self, text: Text) -> None:
        if inspect.isawaitable(result := self.callback(text)):
            await result

    async def text(self, text: str) -> None:
        if last := _lines(text)[-1]:
            await self._send(Text(f"    {last}", style="dim"))

    async def event(self, event: AgentEvent) -> None:
        if isinstance(event, ToolStartEvent):
            summary = tool_summary(event.name, event.input)
            await self._send(Text.assemble("    ", (event.name, "bold"), f" {summary}" if summary else ""))

    async def notice(self, kind: Literal["aborted", "retry"], message: str) -> None:
        notice = f"[budget] aborted: {message}" if kind == "aborted" else f"[retry] {message}"
        await self._send(Text(f"    {notice}", style="dim"))


class _LiveSink(_Sink):
    """Rich console output with a status line for in-flight tools."""

    def __init__(self, console: Console, *, quiet: bool, structured: bool) -> None:
        super().__init__()
        self.console, self.quiet, self.buffers_text = console, quiet, not structured
        self.status: Status | None = None

    def drain(self, text: str) -> None:
        if text.strip():
            self.console.print(Markdown(redact_structured_text(text.strip())))

    async def event(self, event: AgentEvent) -> None:
        if isinstance(event, ThinkingEvent):
            thought = redact_structured_text(event.text)
            cut = thought[:_THINKING_MAX_CHARS] + ("..." if len(thought) > _THINKING_MAX_CHARS else "")
            self.console.print(Text(f"💭 Thinking: {cut}", style="dim italic"))
        elif isinstance(event, ToolStartEvent):
            self.tools[event.id] = f"{event.name} {tool_summary(event.name, event.input)}".rstrip()
            self.console.print(Text(f"▸ {self.tools[event.id]}", style="bold"))
            self._status()
        elif isinstance(event, ToolResultEvent):
            self.tools.pop(event.id, None)
            self._status()
            if not self.quiet and event.output.strip():
                self._result(event.output, is_error=event.is_error)
        elif isinstance(event, UsageEvent) and event.scope == "total" and event.cost_usd:
            self.console.print(Text.assemble(("💰 ", "#8BE9FD"), (f"${event.cost_usd:.4f}", "dim")))

    def _result(self, output: str, *, is_error: bool) -> None:
        lines = redact_structured_text(output).rstrip().split("\n")
        text = Text("\n".join(f"    {line}" for line in lines[:_RESULT_MAX_LINES]), style="red" if is_error else "dim")
        if len(lines) > _RESULT_MAX_LINES:
            text.append(f"\n    ... ({len(lines) - _RESULT_MAX_LINES} more lines)", style="italic")
        self.console.print(text)

    def _status(self) -> None:
        if not self.tools:
            self.stop()
        elif self.status is None:
            self.status = Status(f"Running {next(reversed(self.tools.values()))}", console=self.console)
            self.status.start()
        else:
            self.status.update(f"Running {next(reversed(self.tools.values()))}")

    async def notice(self, kind: Literal["aborted", "retry"], message: str) -> None:
        print_warning(self.console, f"Turn aborted: {message}" if kind == "aborted" else message)

    def stop(self) -> None:
        if self.status is not None:
            self.status.stop()
            self.status = None
        super().stop()


class Presentation(Protocol):
    """The terminal choices a display reads; run policies and run-spec presentation both provide them."""

    @property
    def quiet(self) -> bool: ...

    @property
    def log_mode(self) -> bool: ...


class AgentDisplay:
    """Own streamed text and in-flight tools for one attempt; retries get fresh state."""

    def __init__(
        self,
        console: Console,
        policy: Presentation,
        callback: Callable[[Text], object] | None,
        *,
        structured: bool,
    ) -> None:
        self.sink: _Sink = (
            _LogSink()
            if policy.log_mode
            else _CallbackSink(callback)
            if callback is not None
            else _LiveSink(console, quiet=policy.quiet, structured=structured)
        )
        self.text_parts: list[str] = []

    def _take_text(self) -> str:
        text = "".join(self.text_parts)
        self.text_parts.clear()
        return text

    async def flush(self) -> None:
        """Emit buffered text."""
        await self.sink.text(self._take_text())

    async def observe(self, event: AgentEvent) -> None:
        if isinstance(event, TextEvent):
            if self.sink.buffers_text:
                self.text_parts.append(event.text)
            return
        await self.flush()
        await self.sink.event(event)

    def discard(self) -> None:
        """Stop the status line and forget in-flight tools without printing them."""
        self.sink.stop()

    async def aborted(self, reason: str) -> None:
        await self.flush()
        await self.sink.notice("aborted", reason)

    async def retry(self, message: str) -> None:
        await self.flush()
        await self.sink.notice("retry", message)

    def finish(self) -> None:
        """Drain buffered text and stop any running-tool status line."""
        self.sink.drain(self._take_text())
        self.sink.stop()


def present_result(policy: Presentation, value: object) -> None:
    """Log the host-resolved result after validation and any staged admission."""
    if policy.log_mode:
        _print_log(f"[result] {json.dumps(redact_value(value))[:500]}")

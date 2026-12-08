"""Per-attempt presentation of agent events to a log, callback or live console sink.

Every displayed value is redacted whole before it is selected, cut or wrapped, so a
truncation can never shorten a credential into an unmatchable fragment.
"""

from __future__ import annotations

import inspect
import json
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, assert_never

from rich.markdown import Markdown
from rich.status import Status
from rich.text import Text

from daydream.backends import (
    AgentEvent,
    CostEvent,
    MetricsEvent,
    TextEvent,
    ThinkingEvent,
    ToolResultEvent,
    ToolStartEvent,
)
from daydream.redaction import redact_structured_text, redact_value
from daydream.ui.console import print_warning

if TYPE_CHECKING:
    from collections.abc import Callable

    from rich.console import Console

    from daydream.run_context import InteractionPolicy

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


def tool_summary(name: str, args: dict[str, Any]) -> str:
    """Return the redacted primary argument of one tool call, cut after redaction."""
    safe = redact_value(args)
    for key in (*_PRIMARY_TOOL_ARG.get(name, ()), *safe):
        value = safe.get(key)
        if key in _MECHANICAL_TOOL_ARGS or not isinstance(value, str) or not value.strip():
            continue
        if name == "shell" and key == "command":
            # Codex wraps commands for replay; display the unwrapped, cd-stripped form.
            from daydream.backends.codex import display_shell_command  # noqa: PLC0415 - adapters stay lazy

            value = redact_structured_text(display_shell_command(args[key]))
        return value[:_SUMMARY_MAX_CHARS]
    return ""


def format_callback_progress(name: str, args: dict[str, Any]) -> Text:
    """Render one indented tool line for callback (fan-out) delivery."""
    line = Text("    ")
    line.append(name, style="bold")
    if summary := tool_summary(name, args):
        line.append(f" {summary}")
    return line


def format_callback_text(text: str) -> Text:
    """Render interleaved agent narration dimmed beneath progress lines."""
    return Text(f"    {text}", style="dim")


def _print_log(value: str) -> None:
    """Redact a complete verbose payload before printing it."""
    print(redact_structured_text(value), flush=True)


def _first_line(output: str) -> str:
    lines = redact_structured_text(output).strip().split("\n")
    return lines[0][:_SUMMARY_MAX_CHARS] if lines[0] else "(empty)"


def _result_text(output: str, *, is_error: bool) -> Text:
    lines = redact_structured_text(output).rstrip().split("\n")
    shown = "\n".join(f"    {line}" for line in lines[:_RESULT_MAX_LINES])
    text = Text(shown, style="red" if is_error else "dim")
    if len(lines) > _RESULT_MAX_LINES:
        text.append(f"\n    ... ({len(lines) - _RESULT_MAX_LINES} more lines)", style="italic")
    return text


@dataclass(frozen=True, slots=True)
class LogSink:
    """Plain redacted lines on stdout (``--log``)."""


@dataclass(frozen=True, slots=True)
class CallbackSink:
    """One-line progress delivered to a fan-out caller's callback."""

    callback: Callable[[Text], Any]


@dataclass(frozen=True, slots=True)
class LiveSink:
    """Rich console output with a status line for in-flight tools."""

    console: Console
    quiet: bool
    structured: bool


type DisplaySink = LogSink | CallbackSink | LiveSink


class AgentDisplay:
    """Own streamed text and in-flight tools for one attempt; retries get fresh state."""

    def __init__(
        self, console: Console, policy: InteractionPolicy,
        callback: Callable[[Text], Any] | None, *, structured: bool,
    ) -> None:
        self.sink: DisplaySink = (
            LogSink() if policy.log_mode
            else CallbackSink(callback) if callback is not None
            else LiveSink(console, policy.quiet, structured)
        )
        self.text_parts: list[str] = []
        self._tools: dict[str, str] = {}
        self._status: Status | None = None

    def _take_text(self) -> str:
        text = "".join(self.text_parts)
        self.text_parts.clear()
        return text

    def _drain_text(self) -> None:
        """Drain buffered text synchronously, including during cancellation."""
        match self.sink:
            case LogSink():
                if self.text_parts:
                    _print_log(self._take_text())
            case LiveSink(console=console):
                if text := self._take_text().strip():
                    console.print(Markdown(redact_structured_text(text)))
            case CallbackSink():
                pass
            case _:
                assert_never(self.sink)

    async def flush(self) -> None:
        """Emit buffered text; a callback receives only its last line."""
        if isinstance(self.sink, CallbackSink):
            lines = redact_structured_text(self._take_text()).strip().split("\n")
            if lines[-1]:
                await self._notify(self.sink, format_callback_text(lines[-1]))
        else:
            self._drain_text()

    @staticmethod
    async def _notify(sink: CallbackSink, text: Text) -> None:
        result = sink.callback(text)
        if inspect.isawaitable(result):
            await result

    async def observe(self, event: AgentEvent) -> None:
        if isinstance(event, TextEvent):
            if not (isinstance(self.sink, LiveSink) and self.sink.structured):
                self.text_parts.append(event.text)
            return
        await self.flush()
        match self.sink:
            case LogSink():
                self._log(event)
            case CallbackSink():
                if isinstance(event, ToolStartEvent):
                    await self._notify(self.sink, format_callback_progress(event.name, event.input))
            case LiveSink():
                self._live(self.sink, event)
            case _:
                assert_never(self.sink)

    def _log(self, event: AgentEvent) -> None:
        if isinstance(event, ThinkingEvent):
            _print_log(f"[thinking] {event.text}")
        elif isinstance(event, ToolStartEvent):
            self._tools[event.id] = event.name
            _print_log(f"[tool:{event.name}] {tool_summary(event.name, event.input)}")
        elif isinstance(event, ToolResultEvent):
            name = self._tools.pop(event.id, "unknown")
            status = "ERROR" if event.is_error else "result"
            _print_log(f"[tool:{name} {status}] {_first_line(event.output)}")
        elif isinstance(event, MetricsEvent):
            _print_log(f"[metrics] prompt={event.prompt_tokens} completion={event.completion_tokens}")
        elif isinstance(event, CostEvent):
            cost = f"${event.cost_usd:.4f}" if event.cost_usd is not None else "unknown"
            _print_log(f"[cost] {cost}")

    def _live(self, sink: LiveSink, event: AgentEvent) -> None:
        console = sink.console
        if isinstance(event, ThinkingEvent):
            thought = redact_structured_text(event.text)
            cut = thought[:_THINKING_MAX_CHARS] + ("..." if len(thought) > _THINKING_MAX_CHARS else "")
            console.print(Text(f"💭 Thinking: {cut}", style="dim italic"))
        elif isinstance(event, ToolStartEvent):
            header = f"{event.name} {tool_summary(event.name, event.input)}".rstrip()
            self._tools[event.id] = header
            console.print(Text(f"▸ {header}", style="bold"))
            self._update_status(console)
        elif isinstance(event, ToolResultEvent):
            self._tools.pop(event.id, None)
            self._update_status(console)
            if not sink.quiet and event.output.strip():
                console.print(_result_text(event.output, is_error=event.is_error))
        elif isinstance(event, CostEvent) and event.cost_usd:
            console.print(Text.assemble(("💰 ", "#8BE9FD"), (f"${event.cost_usd:.4f}", "dim")))

    def _update_status(self, console: Console) -> None:
        if not self._tools:
            self.discard()
            return
        message = f"Running {next(reversed(self._tools.values()))}"
        if self._status is None:
            self._status = Status(message, console=console)
            self._status.start()
        else:
            self._status.update(message)

    def discard(self) -> None:
        """Stop the status line and forget in-flight tools without printing them."""
        if self._status is not None:
            self._status.stop()
            self._status = None
        self._tools.clear()

    async def _report(self, log: str, callback: str, live: str) -> None:
        match self.sink:
            case LogSink():
                _print_log(log)
            case CallbackSink():
                await self._notify(self.sink, format_callback_text(callback))
            case LiveSink(console=console):
                print_warning(console, live)
            case _:
                assert_never(self.sink)

    async def aborted(self, reason: str) -> None:
        await self.flush()
        await self._report(f"[aborted] {reason}", f"[budget] aborted: {reason}", f"Turn aborted: {reason}")

    async def retry(self, message: str) -> None:
        await self.flush()
        await self._report(f"[retry] {message}", f"[retry] {message}", message)

    def finish(self) -> None:
        """Drain buffered text and stop any running-tool status line."""
        self._drain_text()
        self.discard()


def present_result(policy: InteractionPolicy, value: object) -> None:
    """Log the host-resolved result after validation and any staged admission."""
    if policy.log_mode:
        _print_log(f"[result] {json.dumps(redact_value(value))[:500]}")

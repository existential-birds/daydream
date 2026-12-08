"""The one typed customization seam for forks, embedders and tests.

``runner.run(spec, hooks=...)`` binds a frozen ``Hooks`` to the run context, so
agent turns, comment rendering and tracing read it without a registry. The
repository's ``[fix.supervisor] mode = "rules"`` supplies a built-in supervisor.
"""

from __future__ import annotations

import re
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

from daydream.generated_files import match_suffix_glob

if TYPE_CHECKING:
    from daydream.observability.config import TraceExporterFactory
    from daydream.reviews.rendering import ReviewRenderers
    from daydream.trajectory import DaydreamPhase


@dataclass(frozen=True)
class ToolDecision:
    """A supervisor's verdict on one tool call; a veto needs a reason."""

    veto: bool
    reason: str = ""

    def __post_init__(self) -> None:
        if self.veto and not self.reason.strip():
            raise ValueError("veto decisions require a non-blank reason")


type ToolSupervisor = Callable[[str, Mapping[str, Any], DaydreamPhase], ToolDecision]
type FindingsFilter = Callable[[list[dict[str, Any]]], list[dict[str, Any]]]


@dataclass(frozen=True, kw_only=True)
class Hooks:
    """Synchronous run customizations; every field defaults to Daydream's own behavior.

    ``filter_findings`` rewrites the canonical items after review and before
    publication; ``trace_exporters`` adds named ``--trace-to`` destinations.
    """

    tool_supervisor: ToolSupervisor | None = None
    filter_findings: FindingsFilter | None = None
    comment_renderer: ReviewRenderers | None = None
    trace_exporters: Mapping[str, TraceExporterFactory] = field(default_factory=dict)


class RuleBasedToolSupervisor:
    """Veto writes/edits to denied globs and Bash commands matching a denied regex."""

    def __init__(self, *, deny_globs: list[str], bash_deny: list[str]) -> None:
        self._deny_globs = tuple(deny_globs)
        self._bash_deny = tuple(re.compile(pattern) for pattern in bash_deny)

    def __call__(self, tool_name: str, tool_input: Mapping[str, Any], phase: DaydreamPhase) -> ToolDecision:
        del phase
        if tool_name in {"Write", "Edit"}:
            path = tool_input.get("file_path") or tool_input.get("path")
            matched = match_suffix_glob(path, self._deny_globs) if isinstance(path, str) else None
            if matched is not None:
                return ToolDecision(veto=True, reason=f"denied by glob '{matched}'")
        command = tool_input.get("command") if tool_name == "Bash" else None
        if isinstance(command, str):
            for pattern in self._bash_deny:
                if pattern.search(command):
                    return ToolDecision(veto=True, reason=f"Bash command denied by regex '{pattern.pattern}'")
        return ToolDecision(veto=False)

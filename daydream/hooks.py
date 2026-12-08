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
    from daydream.evidence.models import DaydreamPhase
    from daydream.observability.config import TraceExporterFactory
    from daydream.review_publish.models import ReviewRenderers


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


_WRITE_TOOLS = frozenset({"Write", "Edit", "patch"})
_SHELL_TOOLS = frozenset({"Bash", "shell"})


def _written_paths(tool_input: Mapping[str, Any]) -> list[str]:
    """Claude's ``file_path``/``path`` and every path in a Codex ``patch`` change list."""
    changes = tool_input.get("changes")
    paths = [change.get("path") for change in changes if isinstance(change, Mapping)] if isinstance(
        changes, list) else [tool_input.get("file_path") or tool_input.get("path")]
    return [path for path in paths if isinstance(path, str)]


class RuleBasedToolSupervisor:
    """Veto writes/edits/patches to denied globs and shell commands matching a denied regex.

    Claude's ``Write``/``Edit``/``Bash`` and Codex's ``patch``/``shell`` names are both covered.
    """

    def __init__(self, *, deny_globs: list[str], bash_deny: list[str]) -> None:
        self._deny_globs = tuple(deny_globs)
        self._bash_deny = tuple(re.compile(pattern) for pattern in bash_deny)

    def __call__(self, tool_name: str, tool_input: Mapping[str, Any], phase: DaydreamPhase) -> ToolDecision:
        del phase
        for path in _written_paths(tool_input) if tool_name in _WRITE_TOOLS else ():
            matched = match_suffix_glob(path, self._deny_globs)
            if matched is not None:
                return ToolDecision(veto=True, reason=f"denied by glob '{matched}'")
        command = tool_input.get("command") if tool_name in _SHELL_TOOLS else None
        if isinstance(command, str):
            for pattern in self._bash_deny:
                if pattern.search(command):
                    return ToolDecision(veto=True, reason=f"Bash command denied by regex '{pattern.pattern}'")
        return ToolDecision(veto=False)

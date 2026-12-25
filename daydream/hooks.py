"""The one typed customization seam: ``runner.run(spec, hooks=...)`` binds a frozen ``Hooks`` to the run context.

The repository's ``[fix.supervisor] mode = "rules"`` supplies the built-in ``RuleBasedToolSupervisor``.
"""

from __future__ import annotations

import re
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from typing import TYPE_CHECKING

from daydream.generated_files import match_suffix_glob

if TYPE_CHECKING:
    from collections.abc import Sequence

    from daydream.committed_review_model import ReviewTarget
    from daydream.evidence.models import DaydreamPhase
    from daydream.observability.config import TraceExporterFactory
    from daydream.review_precompiled import PrecompiledContextBlock
    from daydream.review_publish.models import ReviewRenderers
    from daydream.review_stage_inputs import SourceResolver


@dataclass(frozen=True)
class ToolDecision:
    """A supervisor's verdict on one tool call; a veto needs a reason."""

    veto: bool
    reason: str = ""

    def __post_init__(self) -> None:
        if self.veto and not self.reason.strip():
            raise ValueError("veto decisions require a non-blank reason")


type ToolSupervisor = Callable[[str, Mapping[str, object], DaydreamPhase], ToolDecision]
type FindingsFilter = Callable[[list[dict[str, object]]], list[dict[str, object]]]
type PrecompiledAnalyzer = Callable[[Sequence[ReviewTarget], SourceResolver], Sequence[PrecompiledContextBlock]]


@dataclass(frozen=True, kw_only=True)
class Hooks:
    """Synchronous customizations defaulting to Daydream's own behavior.

    ``filter_findings`` rewrites the canonical items before publication; ``trace_exporters`` adds ``--trace-to`` names.
    """

    tool_supervisor: ToolSupervisor | None = None
    filter_findings: FindingsFilter | None = None
    comment_renderer: ReviewRenderers | None = None
    precompiled_analyzers: tuple[PrecompiledAnalyzer, ...] = ()
    trace_exporters: Mapping[str, TraceExporterFactory] = field(default_factory=dict)


def _written_paths(tool_name: str, tool_input: Mapping[str, object]) -> list[str]:
    """Claude's ``file_path``/``path`` and every path in a Codex ``patch`` change list."""
    if tool_name not in {"Write", "Edit", "patch"}:
        return []
    changes = tool_input.get("changes")
    if isinstance(changes, list):
        paths = [change.get("path") for change in changes if isinstance(change, Mapping)]
    else:
        paths = [tool_input.get("file_path") or tool_input.get("path")]
    return [path for path in paths if isinstance(path, str)]


class RuleBasedToolSupervisor:
    """Veto writes to denied globs and shell commands matching a denied regex (Claude and Codex tool names)."""

    def __init__(self, *, deny_globs: list[str], bash_deny: list[str]) -> None:
        self._deny_globs = tuple(deny_globs)
        self._bash_deny = tuple(re.compile(pattern) for pattern in bash_deny)

    def __call__(self, tool_name: str, tool_input: Mapping[str, object], _phase: DaydreamPhase) -> ToolDecision:
        for path in _written_paths(tool_name, tool_input):
            if (matched := match_suffix_glob(path, self._deny_globs)) is not None:
                return ToolDecision(veto=True, reason=f"denied by glob '{matched}'")
        command = tool_input.get("command") if tool_name in {"Bash", "shell"} else None
        denied = next((p for p in self._bash_deny if isinstance(command, str) and p.search(command)), None)
        if denied is not None:
            return ToolDecision(veto=True, reason=f"Bash command denied by regex '{denied.pattern}'")
        return ToolDecision(veto=False)

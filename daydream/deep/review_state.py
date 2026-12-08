"""Typed state for one review run: frozen diff input, review outcome and fix-loop progress."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, Literal

from daydream.deep.artifacts import DeepArtifact

if TYPE_CHECKING:
    from pathlib import Path

    from daydream.committed_review_model import ChangeSummaryResult, ConfidenceResult, RiskResult
    from daydream.deep.fix_state import FixCycleState, RetainedTreeSnapshot
    from daydream.phases import PushReceipt
    from daydream.review_output import ReviewContext
    from daydream.review_planning import ReviewProgram
    from daydream.review_publish.models import PRInfo
    from daydream.run_session import RunSession
    from daydream.test_execution import TestRecipe

type DeepMode = Literal["review", "comment", "loop", "diagram"]


@dataclass(frozen=True)
class ImportGraph:
    """The changed-file import graph shared by review batching and diagram eligibility."""

    edges: dict[str, set[str]] = field(default_factory=dict)
    complete: bool = False


@dataclass(frozen=True, kw_only=True)
class ReviewInput:
    """What the run reviews, captured once before any model work.

    ``snapshot_diff`` is the full captured patch that keys, coverage, fragments and
    diagram prompts read; ``diff_path`` is its persisted copy.
    """

    mode: DeepMode
    snapshot_diff: str
    diff_path: Path
    changed_files: tuple[str, ...]
    graph: ImportGraph
    dd: Path
    analyzed_pr: PRInfo | None = None
    findings_out: Path | None = None

    @property
    def items_file(self) -> Path:
        """The canonical merged items; ``review-output.md`` is render-only."""
        return DeepArtifact.MERGED_ITEMS.at(self.dd)


@dataclass(frozen=True, kw_only=True)
class TerminalReview:
    """The sealed review outcome every later presentation reads."""

    result: dict[str, Any]
    items: list[dict[str, Any]]
    confidence: ConfidenceResult | None = None
    risk: RiskResult | None = None
    change_summary: ChangeSummaryResult | None = None


@dataclass
class ReviewState:
    """Review progress; ``program`` is planned before the review step and sealed once."""

    program: ReviewProgram | None = None
    terminal: TerminalReview | None = None
    report_context: ReviewContext | None = None
    author_context_unavailable: bool = False
    report_diagnostic: str | None = None
    diagrams: dict[str, Any] | None = None

    @property
    def planned(self) -> bool:
        return self.program is not None

    @property
    def sealed(self) -> bool:
        return self.program is not None and self.program.review.sealed

    @property
    def analysis_failed(self) -> bool:
        return self.terminal is not None and self.terminal.result.get("analysis_state") == "failed"


@dataclass
class FixLoopState:
    """Fix-loop progress, initialized at the accepted fix gate."""

    items: list[dict[str, Any]] = field(default_factory=list)
    cycle_state: FixCycleState | None = None
    iteration: int | None = None
    outcomes: dict[str, dict[str, Any]] = field(default_factory=dict)
    round_snapshot: RetainedTreeSnapshot | None = None
    push_receipt: PushReceipt | None = None
    test_recipe: TestRecipe | None = None
    quality_rounds: list[dict[str, Any]] = field(default_factory=list)

    @property
    def cycle(self) -> FixCycleState:
        if self.cycle_state is None:
            raise RuntimeError("fix cycle was not initialized at the accepted gate")
        return self.cycle_state


@dataclass
class DeepRun:
    """One review run: the session plus its typed review and fix state."""

    session: RunSession
    input: ReviewInput
    review: ReviewState = field(default_factory=ReviewState)
    fix: FixLoopState = field(default_factory=FixLoopState)
    #: The review's absolute host deadline, set when review-limited steps start; fixing never reads it.
    deadline: float | None = None

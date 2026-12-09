"""Typed state for one review run: frozen diff input, session-private paths and review outcome."""

from __future__ import annotations

import hashlib
from dataclasses import dataclass, field
from enum import StrEnum
from typing import TYPE_CHECKING, Literal

from daydream.artifacts.session import ArtifactSession, artifact_dir_for

if TYPE_CHECKING:
    from collections.abc import Mapping
    from pathlib import Path

    from pydantic import JsonValue

    from daydream.review_enrichment_models import ChangeSummaryResult, ConfidenceResult, RiskResult
    from daydream.review_output import ReviewContext
    from daydream.review_planning import ReviewProgram
    from daydream.review_publish.models import PRInfo
    from daydream.run_session import RunSession

type DeepMode = Literal["review", "comment", "loop"]


class DeepArtifact(StrEnum):
    """Fixed session-private review files; the fix loop's own live in ``daydream.fix.models.FixArtifact``."""

    # Canonical merged JSON drives fixes and posting; markdown is a derived view.
    MERGED_REPORT = "review-output.md"
    MERGED_ITEMS = "merged-items.json"
    # Coverage binds positive scope evidence to the analyzed revision.
    REVIEW_COVERAGE = "review-coverage.json"
    DIFF_KEY = "diff-key"

    def at(self, root: Path) -> Path:
        return root / self.value


def deep_dir(target: Path, *, session: ArtifactSession | None = None, allow_standalone: bool = False) -> Path:
    """Return the routed ``.daydream/deep/`` directory for *target*, creating it if absent."""
    d = artifact_dir_for(target, session=session, allow_standalone=allow_standalone) / "deep"
    d.mkdir(parents=True, exist_ok=True)
    return d


def diff_key(diff: str) -> str:
    return hashlib.sha256(diff.encode("utf-8")).hexdigest()


@dataclass(frozen=True, kw_only=True)
class ReviewInput:
    """What the run reviews, captured once before any model work.

    ``snapshot_diff`` is the full captured patch that keys, coverage and fragments
    read; ``diff_path`` is its persisted copy; ``graph`` is the changed-file import graph and
    whether it is complete.
    """

    mode: DeepMode
    snapshot_diff: str
    diff_path: Path
    changed_files: tuple[str, ...]
    dd: Path
    graph: tuple[Mapping[str, set[str]], bool] = ({}, True)
    analyzed_pr: PRInfo | None = None
    findings_out: Path | None = None

    @property
    def items_file(self) -> Path:
        """The canonical merged items; ``review-output.md`` is render-only."""
        return DeepArtifact.MERGED_ITEMS.at(self.dd)


@dataclass(frozen=True, kw_only=True)
class TerminalReview:
    """The sealed review outcome every later presentation reads."""

    result: dict[str, JsonValue]
    items: list[dict[str, JsonValue]]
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
class DeepRun:
    """One review run: the session plus its typed review state."""

    session: RunSession
    input: ReviewInput
    review: ReviewState = field(default_factory=ReviewState)

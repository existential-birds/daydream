"""Typed committed-review enrichment results: confidence, risk and change summary."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Annotated, Literal, Self

from pydantic import Field, model_validator

from daydream.repo_config import StrictModel
from daydream.repository_paths import RepoPath

CHANGE_SUMMARY_MAX_FILES = 25
CHANGE_SUMMARY_MAX_OVERVIEW = 600
CHANGE_SUMMARY_MAX_BULLETS = 8
CHANGE_SUMMARY_MAX_BULLET = 240
CHANGE_SUMMARY_MAX_FILE_DESCRIPTION = 200
type RiskLevel = Literal["low", "medium", "high", "critical"]
type Description = Annotated[str, Field(min_length=1, max_length=CHANGE_SUMMARY_MAX_FILE_DESCRIPTION)]
type Bullet = Annotated[str, Field(min_length=1, max_length=CHANGE_SUMMARY_MAX_BULLET)]
type Overview = Annotated[str, Field(min_length=1, max_length=CHANGE_SUMMARY_MAX_OVERVIEW)]


class Scorer(StrictModel):
    id: Literal["system1", "model"]
    version: Literal[1] = 1
    model: str | None


class ScoredConfidence(StrictModel):
    kind: Literal["scored"] = "scored"
    score: Annotated[int, Field(ge=0, le=5)]
    rationale: Annotated[str, Field(min_length=1, max_length=240)]
    scorer: Scorer


class UnscoredConfidence(StrictModel):
    kind: Literal["unscored"] = "unscored"
    reason: Literal["incomplete_coverage", "nothing_reviewed", "scorer_unavailable", "scorer_failed"]


class RatedRisk(StrictModel):
    kind: Literal["rated"] = "rated"
    level: RiskLevel
    rationale: Annotated[str, Field(min_length=1, max_length=240)]
    scorer: Scorer


class UnratedRisk(StrictModel):
    kind: Literal["unrated"] = "unrated"
    reason: Literal["not_requested", "incomplete_coverage", "nothing_reviewed", "scorer_unavailable",
                    "scorer_failed"]


class SummaryFile(StrictModel):
    path: RepoPath
    added_lines: Annotated[int, Field(ge=0)]
    removed_lines: Annotated[int, Field(ge=0)]
    binary: bool
    description: Description


class BuiltChangeSummary(StrictModel):
    kind: Literal["built"] = "built"
    overview: Overview
    key_changes: Annotated[list[Bullet], Field(min_length=1, max_length=CHANGE_SUMMARY_MAX_BULLETS)]
    files: Annotated[list[SummaryFile], Field(min_length=1, max_length=CHANGE_SUMMARY_MAX_FILES)]
    total_files: Annotated[int, Field(ge=1)]
    generator: Scorer

    @model_validator(mode="after")
    def _validate_total_files(self) -> Self:
        if self.total_files < len(self.files):
            raise ValueError("total_files must cover listed files")
        return self

    @property
    def more_files(self) -> int:
        return self.total_files - len(self.files)


class UnavailableChangeSummary(StrictModel):
    kind: Literal["unavailable"] = "unavailable"
    reason: Literal["not_requested", "no_changes", "incomplete_review", "generation_failed"]


type ConfidenceResult = Annotated[ScoredConfidence | UnscoredConfidence, Field(discriminator="kind")]
type RiskResult = Annotated[RatedRisk | UnratedRisk, Field(discriminator="kind")]
type ChangeSummaryResult = Annotated[BuiltChangeSummary | UnavailableChangeSummary, Field(discriminator="kind")]


class ConfidenceScoreAnswer(StrictModel):
    score: Annotated[int, Field(ge=0, le=4)]


class RiskAnswer(StrictModel):
    level: RiskLevel


class FileAnswer(StrictModel):
    path: RepoPath
    description: Description


class SummaryAnswer(StrictModel):
    overview: Overview
    key_changes: Annotated[list[Bullet], Field(min_length=1, max_length=CHANGE_SUMMARY_MAX_BULLETS)]
    files: Annotated[list[FileAnswer], Field(min_length=1, max_length=CHANGE_SUMMARY_MAX_FILES)]


class FileStat(StrictModel):
    path: str
    added_lines: int
    removed_lines: int
    binary: bool


@dataclass(frozen=True, kw_only=True)
class RequestedOutputs:
    """Opt-in sealed generations, each off by default; none fails the review or changes its coverage."""
    change_summary: bool = False
    risk: bool = False
    diagram: bool = False

    def requested(self) -> frozenset[str]:
        """The requested names, refusing a non-boolean switch."""
        switches = {"change_summary": self.change_summary, "risk": self.risk, "diagram": self.diagram}
        if any(type(flag) is not bool for flag in switches.values()):
            raise ValueError("committed review change_summary, risk and diagram must be booleans")
        return frozenset(name for name, on in switches.items() if on)

"""Serialize posterior evidence and derive conservative finding/run labels.

PR merge state is contextual; per-finding human dispositions decide outcome.
"""

from __future__ import annotations

import json
from dataclasses import asdict
from typing import Annotated, Any, Literal

from pydantic import Field, InstanceOf

from daydream.repo_config import StrictModel
from daydream_research.training.applied_signals import FixAppliedSignal, LocalCommitAppliedSignal
from daydream_research.training.labeler_signals import (
    CommentResolutionSignal,
    PerFindingResolution,
    PRMergeSignal,
    resolution_to_dict,
)
from daydream_research.training.models import DECISIVE_DISPOSITIONS, NON_DECISIVE_DISPOSITIONS

PerFindingLabel = Literal["accepted", "rejected", "ambiguous", "unanswered", "missing", "unknown"]


class _PosteriorRubric(StrictModel):
    """Posterior signals common to every authoritative source.

    Per-finding resolutions serialize as full provenance records and a separate
    labels-only view. None means no per-finding join was performed."""

    posterior_source: Literal["pr_review", "local_branch", "none"]
    pr_merge: InstanceOf[PRMergeSignal]
    fix_applied: InstanceOf[FixAppliedSignal]
    comment_resolution: InstanceOf[CommentResolutionSignal]
    per_finding_resolutions: list[InstanceOf[PerFindingResolution]] | None = None

    def _signals(self) -> dict[str, Any]:
        return {
            "pr_merge": {
                "merged": self.pr_merge.merged,
                "merged_at": self.pr_merge.merged_at,
                "state": self.pr_merge.state,
                "draft": self.pr_merge.draft,
            },
            "fix_applied": {**asdict(self.fix_applied), "window_commits": list(self.fix_applied.window_commits)},
            "comment_resolution": asdict(self.comment_resolution),
        }

    def per_finding_labels(self) -> list[PerFindingLabel]:
        """Finding-level labels never derive from merge state; only PR dispositions pass through."""
        return ["unknown" for _ in self.per_finding_resolutions or []]

    def to_json(self) -> str:
        """The persisted ``rubric_json``: source discriminator first, per-finding views only when joined."""
        out: dict[str, Any] = {"posterior_source": self.posterior_source, **self._signals()}
        if self.per_finding_resolutions is not None:
            out["per_finding_resolutions"] = [resolution_to_dict(r) for r in self.per_finding_resolutions]
            out["per_finding_outcomes"] = self.per_finding_labels()
        return json.dumps(out)


class PrReviewRubric(_PosteriorRubric):
    posterior_source: Literal["pr_review"] = "pr_review"

    def per_finding_labels(self) -> list[PerFindingLabel]:
        return [resolution.disposition for resolution in self.per_finding_resolutions or []]


class LocalBranchRubric(_PosteriorRubric):
    """PR-less runs: the local-commit verdict is the authoritative posterior."""

    posterior_source: Literal["local_branch"] = "local_branch"
    local_commit_applied: InstanceOf[LocalCommitAppliedSignal]

    def _signals(self) -> dict[str, Any]:
        return {**super()._signals(), "local_commit_applied": {"verdict": self.local_commit_applied.verdict}}


class NoPosteriorRubric(_PosteriorRubric):
    posterior_source: Literal["none"] = "none"


_LOCAL_VERDICT_LABELS = {"applied": "accepted", "rejected": "rejected"}

type Rubric = Annotated[PrReviewRubric | LocalBranchRubric | NoPosteriorRubric, Field(discriminator="posterior_source")]


def derive_outcome_label(rubric: Rubric) -> str:
    """Aggregate findings conservatively; merge state never supplies a label.

    PR evidence is accepted/rejected only when decisive findings agree without
    non-decisive findings. Mixed evidence is contested; no decisive findings is
    unknown. Local-branch verdicts map independently, and source none is unknown.
    Extractors guarantee signal invariants; this reducer does not repair them."""
    match rubric:
        case PrReviewRubric():
            dispositions = {r.disposition for r in rubric.per_finding_resolutions or []}
            decisive = dispositions & DECISIVE_DISPOSITIONS
            if len(decisive) == 1 and dispositions.isdisjoint(NON_DECISIVE_DISPOSITIONS):
                return next(iter(decisive))
            return "contested" if decisive else "unknown"
        case LocalBranchRubric():
            return _LOCAL_VERDICT_LABELS.get(rubric.local_commit_applied.verdict, "unknown")
        case _:
            return "unknown"

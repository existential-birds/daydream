"""Test the run outcome label and persisted ``rubric_json`` the rubric derives from posterior evidence."""

from __future__ import annotations

import json

from daydream_research.training.applied_signals import FixAppliedSignal, LocalCommitAppliedSignal
from daydream_research.training.labeler_signals import (
    CommentResolutionSignal,
    PerFindingDisposition,
    PerFindingResolution,
    PRMergeSignal,
)
from daydream_research.training.rubric import (
    LocalBranchRubric,
    NoPosteriorRubric,
    PrReviewRubric,
    derive_outcome_label,
)


def _res(disp: PerFindingDisposition) -> PerFindingResolution:
    return PerFindingResolution(
        fingerprint="a" * 64,
        comment_id=1 if disp != "missing" else None,
        disposition=disp,
        evidence=[],
        evidence_digest="x",
    )


MERGED = PRMergeSignal(merged=True, merged_at="2026-01-01T00:00:00Z", state="merged", author_login="author")
FIX = FixAppliedSignal("unknown", 0, 0, ("c1",))
COMMENTS = CommentResolutionSignal(1, 1, 0)


def _pr(*resolutions: PerFindingResolution) -> PrReviewRubric:
    return PrReviewRubric(
        pr_merge=MERGED, fix_applied=FIX, comment_resolution=COMMENTS, per_finding_resolutions=list(resolutions) or None
    )


def test_run_label_and_rubric_json_follow_the_posterior_source() -> None:
    assert derive_outcome_label(_pr(_res("accepted"), _res("unanswered"), _res("missing"))) == "contested"
    assert derive_outcome_label(_pr(_res("rejected"))) == "rejected"
    no_posterior = NoPosteriorRubric(
        pr_merge=MERGED, fix_applied=FIX, comment_resolution=COMMENTS, per_finding_resolutions=[_res("accepted")]
    )
    assert derive_outcome_label(no_posterior) == "unknown"
    local = LocalBranchRubric(
        pr_merge=MERGED,
        fix_applied=FIX,
        comment_resolution=COMMENTS,
        local_commit_applied=LocalCommitAppliedSignal("applied"),
        per_finding_resolutions=[_res("missing")],
    )
    assert derive_outcome_label(local) == "accepted"
    # Persisted bytes: source first, author_login omitted, local verdict before per-finding views,
    # and only PR dispositions pass through as finding labels.
    assert local.to_json() == (
        '{"posterior_source": "local_branch", "pr_merge": {"merged": true, "merged_at": "2026-01-01T00:00:00Z", '
        '"state": "merged", "draft": false}, "fix_applied": {"verdict": "unknown", "hunks_applied": 0, '
        '"hunks_total": 0, "window_commits": ["c1"]}, "comment_resolution": {"total": 1, "replied": 1, '
        '"unresolved": 0}, "local_commit_applied": {"verdict": "applied"}, "per_finding_resolutions": '
        '[{"fingerprint": "' + "a" * 64 + '", "comment_id": null, "disposition": "missing", "evidence": [], '
        '"evidence_digest": "x", "reply_captures": []}], "per_finding_outcomes": ["unknown"]}'
    )
    assert json.loads(_pr().to_json()).keys() == {"posterior_source", "pr_merge", "fix_applied", "comment_resolution"}

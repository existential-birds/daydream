"""Acquire one harvest row's external evidence into a rubric and reduce it to an annotation.

Qualifying decisive reply time pins PR outcomes, falling back to merge time; local
outcomes have no valid-time pin.
"""

from __future__ import annotations

import contextlib
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

from daydream.git.models import GitError, GitHubHTTPError, RateLimitError
from daydream.git.repo import GitRepo
from daydream_research.observation import reply_evidence_digest
from daydream_research.training import models
from daydream_research.training.applied_signals import (
    FixAppliedSignal,
    LocalCommitAppliedSignal,
    fix_applied_signal,
    local_commit_applied_signal,
)
from daydream_research.training.labeler_signals import (
    CommentResolutionSignal,
    PerFindingResolution,
    PRMergeSignal,
    comment_resolution_signal,
    index_pr_review_comments,
    per_finding_resolution_signal,
    pr_merge_signal,
    reviewer_logins_signal,
)
from daydream_research.training.models import record_evidence_digest
from daydream_research.training.rubric import LocalBranchRubric, PrReviewRubric, Rubric, derive_outcome_label

if TYPE_CHECKING:
    from collections.abc import Mapping
    from pathlib import Path

    from daydream_research.training.backfill_cache import GHApiFn
    from daydream_research.training.harvest_types import HarvestRow


# Git reads for the applied-change signals; an unanswerable query is empty.


def _diff_names(repo: Path, base: str, head: str) -> list[str]:
    try:
        return GitRepo(repo).changed_paths(f"{base}..{head}")
    except GitError:
        return []


def file_at(repo: Path, path: str, sha: str) -> str:
    try:
        return GitRepo(repo).show(sha, path).decode("utf-8", errors="replace")
    except GitError:
        return ""


# HTTP statuses meaning the PR/commit is genuinely absent (fork/deleted PR 404,
# unpushed-SHA 422) so a row may degrade to its local posterior; every other gh
# failure, including rate limits, is transient and must propagate so resume
# retries, not mislabel (#166).
_BENIGN_PR_ABSENCE_STATUSES = (404, 422)


def is_benign_pr_absence(exc: GitError) -> bool:
    """Recognize HTTP 404/422 as absent; unknown statuses propagate as transient failures."""
    return isinstance(exc, GitHubHTTPError) and exc.status in _BENIGN_PR_ABSENCE_STATUSES


# Rubric assembly — PR vs local branch.


_FIX_APPLIED_STUB = FixAppliedSignal(
    verdict="unknown",
    hunks_applied=0,
    hunks_total=0,
    window_commits=[],
)
"""Returned when the fix-applied cascade cannot run (missing captured recommendation,
empty changed_files, or any subprocess error). The rubric still
carries the field for schema stability; outcome derivation does not depend on
it for the PR-review path."""


def _safe_fix_applied(row: HarvestRow, *, repo_clone: Path) -> FixAppliedSignal:
    """Check recommended hunks; missing data or an empty changed-file set returns _FIX_APPLIED_STUB."""
    if not row.changed_files:
        return _FIX_APPLIED_STUB
    try:
        return fix_applied_signal(
            row.as_signal_row(),
            changed_files=list(row.changed_files),
            repo_clone=repo_clone,
            diff_fetcher=_diff_names,
            commits_in_window_fetcher=lambda repo, head, base: list(reversed(GitRepo(repo).log_shas(head, base) or [])),
            file_at_fetcher=file_at,
        )
    except FileNotFoundError, OSError, GitError:
        return _FIX_APPLIED_STUB


def _build_rubric_pr(
    row: HarvestRow,
    *,
    gh_api: GHApiFn,
    repo_clone: Path,
    pr_merge: PRMergeSignal,
) -> Rubric:
    """Combine a fetched PR state with scoped comment, fix, and finding signals.

    Fetch review comments once: both resolution signals and reviewer discovery
    reuse the index. PR/review author sets govern decisive reply eligibility."""
    signal_row = row.as_signal_row()
    fingerprints = list(row.findings_fingerprints)
    threads = index_pr_review_comments(signal_row, gh_api=gh_api, session_fingerprints=fingerprints)
    reviewer_logins: list[str] = []
    try:
        reviewer_logins = reviewer_logins_signal(
            signal_row, gh_api=gh_api, comments=threads.comments if threads else []
        )
    except RateLimitError:
        raise
    except GitError:
        pass
    per_finding = per_finding_resolution_signal(
        signal_row,
        recorded_fingerprints=fingerprints,
        gh_api=gh_api,
        threads=threads,
        pr_author_logins=frozenset({pr_merge.author_login}) if pr_merge.author_login else frozenset(),
        review_author_logins=frozenset(reviewer_logins),
    )
    return PrReviewRubric(
        pr_merge=pr_merge,
        fix_applied=_safe_fix_applied(row, repo_clone=repo_clone),
        comment_resolution=comment_resolution_signal(signal_row, gh_api=gh_api, threads=threads),
        per_finding_resolutions=per_finding if fingerprints else None,
    )


def _build_rubric_local(row: HarvestRow, *, repo_clone: Path | None) -> Rubric:
    """Build local-branch signals, forcing unknown when no clone was resolved.

    An unresolved repository cannot establish that a fix was rejected.
    """
    # Invariant: the local-commit posterior is valid ONLY for PR-less runs. A
    # degraded PR row's merge evidence was merely unavailable, so emit "unknown"
    # rather than risk a "rejected" false negative.
    local = LocalCommitAppliedSignal(verdict="unknown")
    if row.pr is None and repo_clone is not None:
        with contextlib.suppress(OSError):
            local = local_commit_applied_signal(
                row.as_signal_row(),
                repo_clone=repo_clone,
                commits_since_fetcher=lambda repo, branch, since: GitRepo(repo).log_shas(since, branch),
                file_at_fetcher=file_at,
            )
    return LocalBranchRubric(
        pr_merge=PRMergeSignal(merged=False, merged_at=None),
        fix_applied=_FIX_APPLIED_STUB,
        comment_resolution=CommentResolutionSignal(total=0, replied=0, unresolved=0),
        local_commit_applied=local,
        per_finding_resolutions=[
            PerFindingResolution(
                fingerprint=fingerprint,
                comment_id=None,
                disposition="missing",
                evidence_digest=reply_evidence_digest([]),
            )
            for fingerprint in row.findings_fingerprints
        ],
    )


def _pr_state_for_rubric(rubric: Rubric) -> str | None:
    """Return None for local runs; preserve the live open/closed state for unmerged PRs."""
    if rubric.posterior_source != "pr_review":
        return None
    if rubric.pr_merge.merged:
        return "merged"
    return rubric.pr_merge.state if rubric.pr_merge.state in ("open", "closed") else "closed"


# Per-run annotation builder


@dataclass(frozen=True)
class AnnotationPayload:
    """One run's complete annotation, retained in a typed observation.

    Unknown labels become []; evidence_sha is the captured head. valid_at is
    decisive PR reply time, then merge time, or None for local outcomes (the
    writer maps None to observed_at). rubric_json preserves acquisition-time
    provenance. Reply classifier version and combined evidence digest pin the dedup axis;
    no reply evidence yields a None digest."""

    labels: list[str]
    pr_state: str | None
    valid_at: str | None
    evidence_sha: str | None
    rubric_json: str | None
    reply_classifier_version: str | None = None
    reply_evidence_digest: str | None = None


def acquire_harvest_evidence(
    row: HarvestRow,
    *,
    gh_api: GHApiFn,
    repo_resolution: Path | None,
    fallback_clone: Path,
) -> Rubric:
    """Acquire one row's complete external evidence in established order."""
    pr_merge = None
    if row.pr is not None:
        try:
            pr_merge = pr_merge_signal(row.as_signal_row(), gh_api=gh_api)
        except GitError as exc:
            if not is_benign_pr_absence(exc):
                raise
    if pr_merge is None:
        return _build_rubric_local(row, repo_clone=repo_resolution)
    return _build_rubric_pr(
        row,
        gh_api=gh_api,
        repo_clone=repo_resolution or fallback_clone,
        pr_merge=pr_merge,
    )


def build_annotation(row: HarvestRow, rubric: Rubric) -> AnnotationPayload:
    """Purely reduce a validated row and its acquired rubric into an annotation."""
    outcome_label = derive_outcome_label(rubric)
    labels = [outcome_label] if outcome_label != "unknown" else []

    return AnnotationPayload(
        labels=labels,
        pr_state=_pr_state_for_rubric(rubric),
        valid_at=_rubric_valid_at(rubric),
        evidence_sha=row.head_sha,
        rubric_json=rubric.to_json(),
        reply_classifier_version=models.REPLY_CLASSIFIER_VERSION,
        reply_evidence_digest=record_evidence_digest(
            [resolution.evidence for resolution in rubric.per_finding_resolutions or []]
        ),
    )


def _rubric_valid_at(rubric: Rubric) -> str | None:
    """PR evidence time, falling back to merge time; local labels have no pin."""
    if rubric.posterior_source != "pr_review":
        return None
    decisive = _decisive_evidence_valid_at(rubric)
    if decisive is not None:
        return decisive
    return rubric.pr_merge.merged_at if rubric.pr_merge.merged else None


def _decisive_evidence_valid_at(rubric: Rubric) -> str | None:
    """Return the earliest qualifying reply timestamp supporting a decisive disposition.

    Exclude excluded:* authors and classifier labels that differ from the finding's
    accepted/rejected outcome. Skip missing/blank timestamps; absent decisive time
    lets the caller fall back to merge time or None.
    """
    stamps = [
        entry["created_at"]
        for resolution in rubric.per_finding_resolutions or []
        if resolution.disposition in ("accepted", "rejected")
        for entry in resolution.evidence
        if _decides(entry, resolution.disposition)
    ]
    return min(stamps) if stamps else None


def _decides(entry: Mapping[str, Any], disposition: str) -> bool:
    """A qualifying, timestamped reply whose own classification matches the finding's disposition."""
    reason, created_at = entry.get("reason"), entry.get("created_at")
    return (
        isinstance(reason, str)
        and not reason.startswith("excluded:")
        and entry.get("classifier_label") == disposition
        and isinstance(created_at, str)
        and bool(created_at)
    )

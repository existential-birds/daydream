"""Freeze the bytes a review reads before any model work.

A local review captures the working tree; a PR comment or findings export captures
the committed PR head against its pinned merge base. Fixing and diagram runs read
the live checkout. The capture is held through artifact finalization.
"""

from __future__ import annotations

import uuid
from contextlib import asynccontextmanager
from dataclasses import replace
from typing import TYPE_CHECKING

from daydream import git_ops, github_app, pr_review
from daydream.agent import console
from daydream.artifacts.workspace_owner import operational_worktree_root
from daydream.git_ops import GitError
from daydream.git_ops.captured_source import capture_source
from daydream.run_spec import FindingsExportMode, FixLoopMode, LocalReviewMode, PRCommentMode, RunSpec
from daydream.ui import print_info, print_warning

if TYPE_CHECKING:
    from collections.abc import AsyncIterator

    from daydream.artifacts.models import PrivateWorkspaceOwner
    from daydream.run_session import GitHubTarget
    from daydream.workspace import WorkContext


@asynccontextmanager
async def capture_review_workspace(
    work: WorkContext, spec: RunSpec, owner: PrivateWorkspaceOwner,
    github: github_app.GitHubExecutionInput, target: GitHubTarget,
) -> AsyncIterator[WorkContext]:
    """Hold accepted review bytes through execution and artifact finalization."""
    mode = spec.mode
    if not isinstance(mode, LocalReviewMode | PRCommentMode | FindingsExportMode):
        if isinstance(mode, FixLoopMode) and git_ops.has_worktree_edits(work.repo):
            print_info(console, "Fixing reviews the checkout as is: its tracked uncommitted edits are reviewed "
                                "with the commits and committed with the fixes.")
        yield work
        return
    assert work.head_sha is not None
    assert work.base_sha is not None
    committed = not isinstance(mode, LocalReviewMode)
    pr, head = None, work.head_sha
    if committed:
        pr = pinned_pr(work, spec, github, target)
        head = pr.head_sha
        if git_ops.status_porcelain(work.source).strip():
            print_info(console, "Committed PR review excludes local tracked and untracked edits.")
        base = pr.base_sha
    else:
        base = git_ops.resolve_diff_merge_base(work.repo, work.base_branch, head)
    destination = operational_worktree_root(owner) / f"review-capture-{uuid.uuid4().hex}"
    captured = capture_source(work.repo, destination, base_sha=base, head_sha=head, local=not committed,
                              exclude=list(spec.review.ignore_paths))
    try:
        captured.validate()
        yield replace(work, repo=captured.root, captured_source=captured, review_pr=pr,
                      head_sha=head, base_sha=base, base_branch=base, is_ephemeral=True)
    finally:
        try:
            captured.remove()
        except (OSError, GitError) as exc:
            print_warning(console, f"Captured source retained: cleanup or integrity failure ({type(exc).__name__}).")


def pinned_pr(
    work: WorkContext, spec: RunSpec, github: github_app.GitHubExecutionInput, target: GitHubTarget,
) -> pr_review.PRInfo:
    """The committed PR a comment or findings export reviews, with its base pinned to the merge base."""
    auth = github.auth
    if target.pr_number is not None:
        pr = pr_review.find_pr_by_number(work.source, target.pr_number, auth=auth)
    else:
        pr = pr_review.find_open_pr(work.source, branch=spec.branch, auth=auth)
    if pr is None:
        raise GitError("No target PR found; select the committed PR before rerunning the review.")
    tip = pr_review.capture_pr_base_tip(work.source, pr, auth=auth)
    if isinstance(spec.mode, PRCommentMode) and tip is None:
        raise GitError("The target PR base could not be pinned; fetch its refs and rerun.")
    try:
        base = git_ops.resolve_diff_merge_base(work.repo, spec.git.base or tip or pr.base_sha, pr.head_sha)
    except GitError as exc:
        raise GitError("The pinned PR comparison objects are unavailable; fetch its refs and rerun.") from exc
    return replace(pr, base_sha=base, pr_base_sha=tip)

"""Freeze the bytes a review reads before any model work.

A local review captures the working tree; a PR comment or findings export captures
the committed PR head against its pinned merge base. Fixing and diagram runs read
the live checkout. The capture is held through artifact finalization.
"""

from __future__ import annotations

import shutil
import uuid
from contextlib import asynccontextmanager
from dataclasses import replace
from typing import TYPE_CHECKING

from daydream.agent import console
from daydream.artifacts.workspace_owner import operational_worktree_root
from daydream.git.github import GitHubClient
from daydream.git.models import GitError
from daydream.git.repo import GitRepo
from daydream.git.snapshot import capture_source
from daydream.review_publish import placement
from daydream.run_spec import FindingsExportMode, FixLoopMode, LocalReviewMode, PRCommentMode, RunSpec
from daydream.ui import print_info, print_warning

if TYPE_CHECKING:
    from collections.abc import AsyncIterator

    from daydream import github_app
    from daydream.artifacts.models import PrivateWorkspaceOwner
    from daydream.review_publish.models import PRInfo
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
        if isinstance(mode, FixLoopMode) and GitRepo(work.repo).has_worktree_edits():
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
        if GitRepo(work.source).status_porcelain().strip():
            print_info(console, "Committed PR review excludes local tracked and untracked edits.")
        base = pr.base_sha
    else:
        base = GitRepo(work.repo).resolve_diff_merge_base(work.base_branch, head)
    destination = operational_worktree_root(owner) / f"review-capture-{uuid.uuid4().hex}"
    captured = capture_source(work.repo, destination, base_sha=base, head_sha=head, local=not committed,
                              exclude=list(spec.review.ignore_paths))
    try:
        captured.validate()
        yield replace(work, repo=captured.root, captured_source=captured, review_pr=pr,
                      head_sha=head, base_sha=base, base_branch=base, is_ephemeral=True)
    finally:
        try:
            shutil.rmtree(captured.root)
        except (OSError, GitError) as exc:
            print_warning(console, f"Captured source retained: cleanup or integrity failure ({type(exc).__name__}).")


def pinned_pr(
    work: WorkContext, spec: RunSpec, github: github_app.GitHubExecutionInput, target: GitHubTarget,
) -> PRInfo:
    """The committed PR a comment or findings export reviews, with its base pinned to the merge base."""
    client = GitHubClient(github.auth)
    if target.pr_number is not None:
        pr = placement.find_pr_by_number(work.source, target.pr_number, client=client)
    else:
        pr = placement.find_open_pr(work.source, client=client, branch=spec.branch)
    if pr is None:
        raise GitError("No target PR found; select the committed PR before rerunning the review.")
    tip = pr.pr_base_sha
    if isinstance(spec.mode, PRCommentMode) and tip is None:
        raise GitError("The target PR base could not be pinned; fetch its refs and rerun.")
    try:
        base = GitRepo(work.repo).resolve_diff_merge_base(spec.git.base or tip or pr.base_sha, pr.head_sha)
    except GitError as exc:
        raise GitError("The pinned PR comparison objects are unavailable; fetch its refs and rerun.") from exc
    return replace(pr, base_sha=base, pr_base_sha=tip)

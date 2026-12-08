"""Review publication step of the deep flow."""

from __future__ import annotations

from functools import partial
from typing import TYPE_CHECKING

from daydream.agent import console
from daydream.deep import review_terminal
from daydream.deep.review_terminal import findings_from_items, review_git
from daydream.evidence.recorder import root_usage
from daydream.review_output import render_github_review_context, render_review_run_id
from daydream.review_publish import publish
from daydream.review_publish.models import (
    DEFAULT_RENDERERS,
    NoPullRequest,
    PublishFailed,
    render_run_info,
)
from daydream.review_publish.publish import LiveTarget, SealedReview
from daydream.review_result import review_warnings
from daydream.run_context import resolve_run_context
from daydream.run_session import Stop
from daydream.ui import print_warning

if TYPE_CHECKING:
    from daydream.deep.review_state import DeepRun


def _live_target(ctx: DeepRun, *, comment: bool) -> LiveTarget:
    """Comment mode posts to the captured PR without asking; loop mode asks before posting to the branch's PR."""
    run, work, pinned = resolve_run_context(), ctx.session.work, ctx.input.analyzed_pr
    return LiveTarget(
        git=review_git(work), publication_dir=work.source if comment else work.repo,
        pr_number=ctx.session.target.pr_number, pinned=pinned if comment else None,
        snapshot_diff=ctx.input.snapshot_diff if comment else None, author=run.github_identity.login,
        confirm=None if comment else partial(run.confirm, safe_default=False, default="n", console=console))


async def _step_post_review(ctx: DeepRun) -> Stop | None:
    """Offer to post in loop mode; ``--comment`` auto-posts.

    In comment mode posting is the run's deliverable, so a missing PR or a
    failed GitHub submission ends the run with exit code 1 instead of the
    warn-and-continue the default deep flow gets (#8). Report-only review mode
    never resolves a PR or enters the posting helper.
    """
    if ctx.review.planned and not ctx.review.sealed:
        review_terminal.finalize_review(ctx, "completed")
    # A review without usable evidence still publishes its truthful notice, then fails the run.
    failed = ctx.review.analysis_failed
    if ctx.input.mode == "review":
        return Stop(1) if failed else None

    run = resolve_run_context()
    terminal = ctx.review.terminal
    assert terminal is not None, "post-review runs after the review is sealed"
    result, pinned = terminal.result, ctx.input.analyzed_pr
    comment = ctx.input.mode == "comment"
    if comment and pinned is None:
        print_warning(console, "Committed PR target was not captured; rerun the review before posting.")
        return Stop(1)
    warnings = review_warnings(result)
    run_id = render_review_run_id(result)
    review = SealedReview(
        findings=tuple(findings_from_items(terminal.items)),
        run_info=render_run_info(root_usage()) + "\n\n" + run_id,
        renderers=run.hooks.comment_renderer or DEFAULT_RENDERERS, complete=result["analysis_state"] == "complete",
        findings_readable=result["projection_valid"] is True, approve_on_clean=ctx.session.spec.review.approve_on_clean,
        review_warnings=warnings,
        review_summary=render_github_review_context(result, review_warnings=warnings))
    outcome = publish.publish_sealed_review(review, _live_target(ctx, comment=comment), auth=ctx.session.github.auth,
                                    console=console)
    if failed or (comment and isinstance(outcome, NoPullRequest | PublishFailed)):
        return Stop(1)
    return None

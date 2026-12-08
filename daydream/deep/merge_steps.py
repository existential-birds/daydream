"""Review publication step of the deep flow."""

from __future__ import annotations

from daydream.agent import console
from daydream.deep.review_state import DeepRun
from daydream.review_budget import (
    review_warnings,
)
from daydream.run_session import Stop
from daydream.trajectory import (
    get_current_recorder,
)
from daydream.ui import print_warning


async def _step_post_review(ctx: DeepRun) -> Stop | None:
    """Offer to post in loop mode; ``--comment`` auto-posts.

    In comment mode posting is the run's deliverable, so a missing PR or a
    failed GitHub submission ends the run with exit code 1 instead of the
    warn-and-continue the default deep flow gets (#8). Report-only review mode
    never resolves a PR or enters the posting helper.
    """
    from daydream.deep.review_terminal import finalize_review

    coverage = ctx.review.coverage
    if coverage is not None and not coverage.is_finalized:
        finalize_review(ctx, "completed")
    # A review without usable evidence still publishes its truthful notice, then fails the run.
    failed = ctx.review.analysis_failed
    if ctx.input.mode == "review":
        return Stop(1) if failed else None

    from daydream.pr_review import (
        PostStatus,
        parsed_issues_from_items,
        post_review_to_pr_from_report,
        resolve_review_renderers,
    )
    from daydream.pr_run_info import LiveRunInfoSource, render_live_run_info
    from daydream.review_reporting import render_github_review_context, render_review_run_id

    run_info = render_live_run_info(LiveRunInfoSource(get_current_recorder(), ctx.session.artifacts))
    if run_info.diagnostic is not None:
        print_warning(console, run_info.diagnostic)
    terminal = ctx.review.terminal
    assert terminal is not None, "post-review runs after the review is sealed"
    result, pinned = terminal.result, ctx.input.analyzed_pr
    comment = ctx.input.mode == "comment"
    if comment and pinned is None:
        print_warning(console, "Committed PR target was not captured; rerun the review before posting.")
        return Stop(1)
    warnings = review_warnings(result)
    run_id = render_review_run_id(result)
    outcome = await post_review_to_pr_from_report(
        ctx.session.work.repo,
        parsed_issues_from_items(terminal.items),
        run_info=run_info.markdown + ("\n\n" + run_id if run_id else ""),
        renderers=resolve_review_renderers(),
        console=console,
        post=comment,
        approve_on_clean=ctx.session.spec.review.approve_on_clean,
        pr_number=ctx.session.target.pr_number,
        diagram_blocks=(ctx.review.diagrams or {}).get("blocks"),
        review_warnings=warnings,
        review_summary=render_github_review_context(result, review_warnings=warnings),
        review_complete=result["analysis_state"] == "complete",
        findings_readable=result["projection_valid"],
        auth=ctx.session.github.auth,
        captured_pr=pinned if comment else None,
        snapshot_diff=ctx.input.snapshot_diff if comment else None,
        publication_dir=ctx.session.work.source if comment else None,
    )
    if failed or comment and outcome in (PostStatus.NO_PR, PostStatus.FAILED):
        return Stop(1)
    return None

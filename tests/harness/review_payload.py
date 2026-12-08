"""Test-side builder for the review write ``submit_review`` would send for placed findings."""

from __future__ import annotations

from typing import Any

from daydream.review_publish.models import (
    FindingPlacement,
    InlineComment,
    PostedReview,
    PRInfo,
    ReviewEvent,
    ReviewRenderers,
)
from daydream.review_publish.publish import ReviewSubmission, review_body


def payload_for(
    pr: PRInfo,
    placements: tuple[FindingPlacement, ...] = (),
    *,
    renderers: ReviewRenderers,
    run_info: str = "",
    approve_on_clean: bool = False,
    diagram_blocks: str | None = None,
) -> dict[str, Any]:
    """Return the review request body for these placements under the production approval gate."""
    approve = approve_on_clean and not any(placement.finding.blocks_approval for placement in placements)
    submission = ReviewSubmission(pr=pr, placements=placements, run_info=run_info, renderers=renderers,
                                  approve=approve, diagram_blocks=diagram_blocks)
    return {
        "event": (ReviewEvent.APPROVE if approve else ReviewEvent.COMMENT).value,
        "commit_id": pr.head_sha,
        "body": review_body(submission, placements),
        "comments": [{"path": p.finding.path, "line": p.posted_line, "side": "RIGHT",
                      "body": renderers.comment_body(p)} for p in placements if isinstance(p, InlineComment)],
    }


def recording_submit(captured: dict[str, ReviewSubmission]) -> Any:  # noqa: ANN401 - a submit_review stand-in
    """A ``submit_review`` stand-in that records the authorized submission and reports it posted."""
    def submit(_client: object, submission: ReviewSubmission) -> PostedReview:
        captured["plan"] = submission
        return PostedReview(review_url="https://github.com/acme/widgets/pull/42#pullrequestreview-1")
    return submit

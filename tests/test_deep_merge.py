"""A report-only review never enters pull request posting."""
from __future__ import annotations

from pathlib import Path

import pytest

from daydream.workspace import WorkContext
from tests.harness.specs import make_deep_run, make_session, make_spec


async def test_report_only_review_mode_never_enters_pr_posting(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Review (report-only) mode stops before PR resolution or posting."""
    from daydream.deep.merge_steps import _step_post_review

    work = WorkContext(repo=tmp_path, source=tmp_path, base_branch="main", base_sha="base", head_branch="feature",
                       head_sha="head", is_ephemeral=False, run_id="test-run")
    session = make_session(work, spec=make_spec(tmp_path))
    ctx = make_deep_run(session, dd=tmp_path / "private-deep", mode="review")

    async def _post_forbidden(*_args: object, **_kwargs: object) -> None:
        pytest.fail("report-only review mode must not resolve or post to a PR")

    monkeypatch.setattr("daydream.pr_review.post_review_to_pr_from_report", _post_forbidden)
    assert await _step_post_review(ctx) is None

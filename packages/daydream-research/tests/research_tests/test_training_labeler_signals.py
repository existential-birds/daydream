"""Test pure posterior-signal extraction with all external reads supplied by fetchers."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from daydream_research.training.applied_signals import (
    LocalCommitAppliedSignal,
    fix_applied_signal,
    local_commit_applied_signal,
)
from daydream_research.training.labeler_signals import (
    CommentResolutionSignal,
    comment_resolution_signal,
    per_finding_resolution_signal,
    pr_link_signal,
    pr_merge_signal,
)

from daydream.review_publish.models import DAYDREAM_FOOTER, DEFAULT_RENDERERS, PRInfo, finding_marker
from daydream.review_publish.publish import ReviewSubmission, review_body
from tests.harness.trajectory import diff_adding


def _fake_gh_responder(responses: Any) -> Any:
    def responder(repo: Any, endpoint: Any, **kwargs: Any) -> Any:
        return responses[(repo, endpoint)]

    return responder


def _row(**overrides: Any) -> dict[str, Any]:
    """Captured labeler inputs; callers supply the recommendation and branches."""
    return {"repo_slug": "org/repo", "head_sha": "abc", "recommended_patch": "", **overrides}


def test_reviewed_commit_line_does_not_break_daydream_footer_detection() -> None:
    """Reviewed-commit metadata must preserve detection and exactly one stable footer."""
    pr = PRInfo(
        number=1,
        head_sha="f" * 40,
        base_sha="0" * 40,
        base_ref="main",
        head_ref="feature",
        owner="acme",
        repo="widgets",
        url="https://github.com/acme/widgets/pull/1",
    )
    body = review_body(ReviewSubmission(pr=pr, placements=(), run_info="Fixture run info",
                                        renderers=DEFAULT_RENDERERS), ())
    assert "- **Reviewed commit:**" in body  # precondition: new line present
    assert body.count(DAYDREAM_FOOTER) == 1
    gh = _fake_gh_responder({("acme/widgets", "repos/acme/widgets/pulls/1/comments"): [
        _comment(1, body), _comment(2, "Acknowledged", in_reply_to=1),
    ]})
    assert comment_resolution_signal({"pr_repo": "acme/widgets", "pr_number": 1}, gh_api=gh) == (
        CommentResolutionSignal(total=1, replied=1, unresolved=0)
    )


def test_fix_applied_signal_without_matching_changes(
    tmp_path: Path) -> None:
    files = ["unrelated.py"]
    commits = ["c1"]
    verdict = "not_applied"
    row = _row(recommended_patch=diff_adding("foo = 1"), base_branch="main")
    sig = fix_applied_signal(
        row,
        changed_files=["app.py"],
        repo_clone=tmp_path,
        diff_fetcher=lambda repo, base, head: files,
        commits_in_window_fetcher=lambda repo, base, head: commits,
        file_at_fetcher=lambda repo, path, sha: "",
    )
    assert sig.verdict == verdict


def test_fix_applied_signal_50pct_hunk_threshold(tmp_path: Path) -> None:
    # Distinct new-side line numbers assign each added line to exactly one hunk.
    row = _row(recommended_patch=(
        "diff --git a/app.py b/app.py\n"
        "--- a/app.py\n"
        "+++ b/app.py\n"
        "@@ -1,1 +1,2 @@\n"
        " existing\n"
        "+foo = 1\n"
        "@@ -10,1 +11,2 @@\n"
        " existing\n"
        "+bar = 2\n"
        "@@ -20,1 +21,2 @@\n"
        " existing\n"
        "+baz = 3\n"
    ), base_branch="main")
    sig = fix_applied_signal(
        row,
        changed_files=["app.py"],
        repo_clone=tmp_path,
        diff_fetcher=lambda repo, base, head: ["app.py"],
        commits_in_window_fetcher=lambda repo, base, head: ["c1"],
        file_at_fetcher=lambda repo, path, sha: "foo = 1\nbar = 2\n",
    )
    assert sig.verdict == "applied"
    assert sig.hunks_applied == 2
    assert sig.hunks_total == 3


def test_local_commit_applied_signal_unreadable_window_returns_unknown(tmp_path: Path) -> None:
    """An unreadable commit window is unknown, not rejection. The fixture also lacks the change on base, so
    fallback cannot upgrade it.
    """
    row = _row(recommended_patch=diff_adding("foo = 1"), branch="feat/x", base_branch="main")
    sig = local_commit_applied_signal(
        row,
        repo_clone=tmp_path,
        commits_since_fetcher=lambda _repo, _branch, _since_sha: None,
        file_at_fetcher=lambda repo, path, sha: "",
    )
    assert sig == LocalCommitAppliedSignal(verdict="unknown")
    # No recommended hunks means no applied change; an empty search must not vacuously prove success.
    row = _row(recommended_patch="", branch="feat/squashed-away", base_branch="main")
    sig = local_commit_applied_signal(
        row,
        repo_clone=tmp_path,
        commits_since_fetcher=lambda _repo, _branch, _since_sha: None,
        file_at_fetcher=lambda repo, path, ref: "anything at all\n",
    )
    assert sig == LocalCommitAppliedSignal(verdict="unknown")


def test_local_commit_applied_signal_base_branch_fallback(
    tmp_path: Path,
) -> None:
    """A deleted branch uses the remote base before the possibly stale local tip."""
    available_ref = "main"
    expected_refs = ["origin/main", "main"]
    row = _row(recommended_patch=diff_adding("foo = 1"), branch="feat/squashed-away", base_branch="main")
    seen_refs: list[str] = []

    def _file_at(repo: Path, path: str, ref: str) -> str:
        seen_refs.append(ref)
        return "existing\nfoo = 1\n" if ref == available_ref else ""

    sig = local_commit_applied_signal(
        row,
        repo_clone=tmp_path,
        commits_since_fetcher=lambda _repo, _branch, _since_sha: None,
        file_at_fetcher=_file_at,
    )
    assert sig == LocalCommitAppliedSignal(verdict="applied")
    assert seen_refs == expected_refs


def _fake_commits_pulls(pulls: Any) -> Any:
    # pulls: list returned by repos/{slug}/commits/{sha}/pulls
    def responder(repo: Any, endpoint: str, **kwargs: Any) -> Any:
        assert endpoint == "repos/org/repo/commits/abc123/pulls"
        return pulls

    return responder


def test_pr_link_signal_matches_pr_by_head_sha() -> None:
    pulls = [{"number": 5, "head": {"sha": "other"}}, {"number": 7, "head": {"sha": "abc123"}}]
    row = {"repo_slug": "org/repo", "branch": "feat/x", "head_sha": "abc123", "pr_number": None}
    gh = _fake_commits_pulls(pulls)
    assert pr_link_signal(row, gh_api=gh) == (7, "org/repo")
    gh = _fake_commits_pulls([])  # must NOT be called (missing head_sha short-circuits)
    assert pr_link_signal({"repo_slug": "org/repo"}, gh_api=gh) is None


_FP_A = "a" * 64
_FP_C = "c" * 64


def _daydream_finding_comment(comment_id: int, fingerprint: str) -> dict[str, Any]:
    """A top-level daydream review comment carrying the footer + finding marker."""
    return {
        "id": comment_id,
        "in_reply_to_id": None,
        "user": {"login": "daydream-runner"},
        "body": f"A finding.\n\n{finding_marker(fingerprint)}\n\n{DAYDREAM_FOOTER}",
    }


def test_per_finding_resolution_signal_deleted_comment() -> None:
    row = {"pr_repo": "org/repo", "pr_number": 42}
    gh = _fake_gh_responder({("org/repo", "repos/org/repo/pulls/42/comments"): [_daydream_finding_comment(1, _FP_A)]})
    result = per_finding_resolution_signal(row, recorded_fingerprints=[_FP_A, _FP_C], gh_api=gh)
    assert [(r.fingerprint, r.comment_id, r.disposition) for r in result] == [
        (_FP_A, 1, "unanswered"),
        (_FP_C, None, "missing"),
    ]


def _comment(
    cid: int,
    body: str,
    in_reply_to: int | None = None,
    login: str = "alice",
    assoc: str = "MEMBER",
    bot: str = "User",
    created: str = "2026-08-01T00:00:00Z",
    **extra: Any,
) -> dict[str, Any]:
    self_reply = extra.pop("_self", False)
    comment: dict[str, Any] = {
        "id": cid,
        "in_reply_to_id": in_reply_to,
        "user": {"login": login, "type": bot},
        "author_association": assoc,
        "body": body,
        "created_at": created,
    }
    if self_reply:
        comment["is_self_reply"] = True
    comment.update(extra)
    return comment


def test_pr_merge_signal_legacy_payload_defaults() -> None:
    """A payload without state/draft (cached fixtures) degrades to safe defaults, not 'closed'."""
    gh = _fake_gh_responder({("org/repo", "repos/org/repo/pulls/3"): {"merged": False, "merged_at": None}})
    sig = pr_merge_signal({"pr_repo": "org/repo", "pr_number": 3}, gh_api=gh)
    assert sig.state == "unknown" and sig.draft is False


def test_local_commit_applied_signal_uses_recommended_patch(tmp_path: Path) -> None:
    """The local signal judges the recommended patch, not the reviewed diff the branch already contains."""
    row = {"repo_slug": "org/repo", "head_sha": "abc", "branch": "feature",
           "recommended_patch": diff_adding("recommended = 1")}
    sig = local_commit_applied_signal(
        row,
        repo_clone=tmp_path,
        commits_since_fetcher=lambda _repo, _branch, _since: ["c1"],
        file_at_fetcher=lambda _repo, _path, _sha: "existing\nreviewed = 2\n",
    )
    assert sig.verdict == "rejected"

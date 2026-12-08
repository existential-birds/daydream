"""Exercise post-findings through cli.main with real JSON processing; only GitHub is faked."""

from __future__ import annotations

import importlib
import json
from dataclasses import replace
from types import SimpleNamespace
from typing import TYPE_CHECKING, Any

import pytest
from rich.console import Console

from daydream.commands.admin import ArtifactEvent, publish_findings_artifact
from daydream.findings import write_findings_artifact
from daydream.review_publish.models import PRInfo, parse_finding_markers
from daydream.review_publish.publish import ReviewSubmission, review_body
from tests.harness.console import collapse_panel_text as _console_text
from tests.harness.review_result import findings_artifact
from tests.harness.scripts import cli_main
from tests.test_findings import immutable_findings_artifact

if TYPE_CHECKING:
    from pathlib import Path

    from tests.harness.fake_gh import FakeGitHubClient

_REVIEWS = "/repos/o/r/pulls/7/reviews"
_IMMUTABLE: dict[str, Any] = {"head_sha": "a" * 40, "base_sha": "b" * 40, "comparison_sha": "c" * 40}


def _post_argv(artifact: Path, *, pr: int = 7, head_sha: str | None = None, repo: str = "o/r",
               base_sha: str | None = None, comparison_sha: str | None = None) -> list[str]:
    """The ``post-findings`` argv for *artifact*; override only what a test varies."""
    return ["post-findings", str(artifact), "--pr", str(pr), "--head-sha", head_sha or "h" * 40, "--repo", repo,
            *(["--base-sha", base_sha] if base_sha is not None else []),
            *(["--comparison-sha", comparison_sha] if comparison_sha is not None else [])]


def _finding(fingerprint: str = "a" * 64, *, path: str = "a.py", line: int | None = 3, placement: str = "inline",
             title: str, severity: str | None = "high") -> dict[str, Any]:
    return {"fingerprint": fingerprint, "path": path, "line": line, "placement": placement, "title": title,
            "body": "Body text", "severity": severity, "confidence": "HIGH"}


def _write_artifact(path: Path, findings: list[dict[str, Any]], *, head_sha: str = "h" * 40) -> Path:
    write_findings_artifact(path, findings_artifact(findings, head_sha=head_sha, run_info="test run info"))
    return path


def test_post_findings_rejects_invalid_provenance_before_github(fake_gh: FakeGitHubClient, tmp_path: Path) -> None:
    """Every rejected immutable provenance fact fails before any GitHub read.

    A schema-2 PR/head check does not protect immutable requested/comparison bases,
    and CLI integer parsing hides Python's True == 1 alias from the library boundary.
    """
    path = tmp_path / "immutable.json"
    write_findings_artifact(path, immutable_findings_artifact([_finding(title="Confirmed concern")]))
    for changed in ({"pr": 8}, {"base_sha": "d" * 40}, {"base_sha": None}):
        assert cli_main(_post_argv(path, **{**_IMMUTABLE, **changed})) == 1, changed
    artifact = immutable_findings_artifact([_finding(title="Confirmed concern")])
    artifact["pr_number"] = artifact["immutable_input"]["provenance"]["pr_number"] = 1
    write_findings_artifact(path, artifact)
    assert publish_findings_artifact(path, ArtifactEvent(
        pr_number=True, head_sha="a" * 40, repo="o/r", base_sha="b" * 40, comparison_sha="c" * 40,
    ), auth=None, console=Console()) == 1
    assert fake_gh.records == [], "Rejected provenance must not reach even GitHub inventory reads"


def test_immutable_publisher_uses_original_head_and_gates_approval_on_complete_coverage(
    fake_gh: FakeGitHubClient, tmp_path: Path,
) -> None:
    """The synthetic analyzed revision survives export while posting targets captured original A.

    Partial coverage never approves and names its gap; complete empty coverage approves on clean.
    """
    path, complete_path = tmp_path / "immutable.json", tmp_path / "complete.json"
    artifact = immutable_findings_artifact([_finding(title="Confirmed concern")], state="incomplete")
    write_findings_artifact(path, artifact)
    write_findings_artifact(complete_path, immutable_findings_artifact([], state="complete"))
    for written in (path, complete_path):
        assert cli_main([*_post_argv(written, **_IMMUTABLE), "--approve-on-clean"]) == 0
    partial, complete = (post.payload for post in fake_gh.calls("POST", _REVIEWS))
    assert (partial["commit_id"], partial["event"], complete["commit_id"], complete["event"]) == (
        "a" * 40, "COMMENT", "a" * 40, "APPROVE")
    assert "Confirmed concern" in partial["comments"][0]["body"]
    assert "**Review incomplete.**" in partial["body"]
    assert "discovery: backend failure" in partial["body"]
    assert json.loads(path.read_text()) == artifact


def test_post_findings_approves_only_on_the_flag_and_minimizes_stale_threads(
    fake_gh: FakeGitHubClient, tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Repository config never approves; a complete review folds its own stale thread."""
    monkeypatch.chdir(tmp_path)
    (tmp_path / ".daydream.toml").write_text("approve_on_clean = true\n")
    fake_gh.serve_prior_threads(fingerprints=["e" * 64], viewer_did_author=True)
    artifact = _write_artifact(tmp_path / "findings.json", [_finding(line=1, title="Nit", severity="low")])
    assert cli_main(_post_argv(artifact)) == 0
    assert cli_main([*_post_argv(artifact), "--approve-on-clean"]) == 0
    posts = fake_gh.calls("POST", _REVIEWS)
    assert [post.payload["event"] for post in posts] == ["COMMENT", "APPROVE"]
    assert all(len(post.payload["comments"]) == 1 for post in posts)
    assert posts[1].payload["body"].startswith("Actionable comments posted: 1\n\n")
    assert sum("minimizeComment" in call.payload.get("query", "") for call in fake_gh.calls("POST", "graphql")) == 2


@pytest.mark.parametrize("immutable", [False, True], ids=["mutable", "immutable"])
def test_post_findings_matched_blocking_finding_prevents_approval(
    fake_gh: FakeGitHubClient, tmp_path: Path, *, immutable: bool,
) -> None:
    """Deduplication must retain blockers without reposting the matched findings."""
    findings = [_finding(title="Retained concern", severity=None if immutable else "medium"),
                _finding("b" * 64, path="b.py", line=5, title="New nit", severity="low")]
    artifact = tmp_path / "f.json"
    write_findings_artifact(artifact, (immutable_findings_artifact if immutable else findings_artifact)(findings))
    argv = [*_post_argv(artifact, **(_IMMUTABLE if immutable else {})), "--approve-on-clean", "--bot-login", "daydream"]
    fake_gh.serve_prior_threads(fingerprints=["a" * 64], viewer_did_author=True)
    assert cli_main(argv) == 0
    (post,) = fake_gh.calls("POST", _REVIEWS)
    assert post.payload["event"] == "COMMENT"
    assert [parse_finding_markers(comment["body"]) for comment in post.payload["comments"]] == [["b" * 64]]
    assert "Retained concern" not in json.dumps(post.payload)
    fake_gh.serve_prior_threads(fingerprints=["a" * 64, "b" * 64], viewer_did_author=True)
    assert cli_main(argv) == 0
    assert len(fake_gh.calls("POST", _REVIEWS)) == 1


def test_artifact_post_never_acquires_live_trajectory_details(
    fake_gh: FakeGitHubClient, tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    artifact = _write_artifact(tmp_path / "findings.json", [_finding(title="Finding")])
    document = json.loads(artifact.read_text())
    document["run_info"] = "Artifact-owned run details"
    document["terminal_result"]["run_id"] = "run```\n<script>"
    artifact.write_text(json.dumps(document))
    attempts: list[str] = []

    def forbidden(*_args: object, **_kwargs: object) -> None:
        attempts.append("live acquisition")
        raise AssertionError("artifact posting attempted live trajectory acquisition")

    # Import the orchestrators before patching so none keeps a stub.
    importlib.import_module("daydream.runner")
    with monkeypatch.context() as patch:
        # Every get_current_recorder alias reads this ContextVar at call time, including names bound before patching.
        patch.setattr("daydream.evidence.recorder.CURRENT_RECORDER", SimpleNamespace(get=forbidden))
        patch.setattr("tempfile.TemporaryDirectory", forbidden)
        assert cli_main(_post_argv(artifact)) == 0
    assert attempts == []
    body = fake_gh.calls("POST", _REVIEWS)[0].payload["body"]
    assert "Artifact-owned run details" in body
    assert body.count("- **Reviewed commit:**") == 1
    assert "Run:\n````text\nrun``` <script>\n````" in body


def test_post_findings_orders_file_writes_and_folds_failed_thread_once(
    fake_gh: FakeGitHubClient, tmp_path: Path, capsys: pytest.CaptureFixture[str],
) -> None:
    artifact = _write_artifact(tmp_path / "findings.json", [
        _finding("a" * 64, path="first.py", line=None, placement="file", title="First thread"),
        _finding("b" * 64, path="second.py", line=None, placement="file", title="Folded thread"),
        _finding("c" * 64, path="context.py", line=None, placement="body", title="Original body"),
        _finding("d" * 64, path="inline.py", line=3, title="Inline finding"),
    ])
    fake_gh.set_response("diff-paths", value=["first.py"])
    assert cli_main(_post_argv(artifact)) == 0
    writes = [call for call in fake_gh.calls("POST") if call.endpoint != "graphql"]
    assert [call.endpoint for call in writes] == [
        "repos/o/r/pulls/7/comments", "repos/o/r/pulls/7/comments", "repos/o/r/pulls/7/reviews"]
    assert [(call.payload["path"], call.payload["subject_type"]) for call in writes[:2]] == [
        ("first.py", "file"), ("second.py", "file")]
    payload = writes[-1].payload
    assert (payload["commit_id"], payload["event"], len(payload["comments"])) == ("h" * 40, "COMMENT", 1)
    assert payload["body"].startswith("Actionable comments posted: 4\n\n")
    assert "#### `context.py` (1)" in payload["body"]
    assert parse_finding_markers(payload["body"]) == ["c" * 64, "b" * 64]
    assert ("1 file-level comment(s) could not be confirmed as posted; folded into the review body."
            in _console_text(capsys))


@pytest.mark.parametrize("file_posts", [False, True], ids=["zero-writes", "partial-write"])
def test_post_findings_final_failure_reports_writes_without_echoing_github(
    fake_gh: FakeGitHubClient, tmp_path: Path, capsys: pytest.CaptureFixture[str], *, file_posts: bool,
) -> None:
    artifact = _write_artifact(tmp_path / "findings.json", [
        _finding(path="first.py", line=None, placement="file", title="File finding")])
    fake_gh.set_response("diff-paths", value=["first.py"] if file_posts else [])
    secret = "opaque-private-installation-credential"
    fake_gh.set_response("POST", "repos/o/r/pulls/7/reviews", {"__error__": f"HTTP 422: {secret}"})
    assert cli_main(_post_argv(artifact)) == 1
    writes = [call for call in fake_gh.calls("POST") if call.endpoint != "graphql"]
    assert [call.endpoint for call in writes] == ["repos/o/r/pulls/7/comments", "repos/o/r/pulls/7/reviews"]
    message = _console_text(capsys)
    already = " 1 file-level comment(s) were already posted." if file_posts else ""
    assert (f"PR Review Unconfirmed Could not confirm the PR review was posted.{already} "
            "(GitHub review submission failed)") in message
    assert secret not in message


def _review(review_id: int, commit_id: str, body: str, *, login: str = "daydream-bot[bot]") -> dict[str, Any]:
    return {"id": review_id, "user": {"login": login}, "commit_id": commit_id, "body": body}


@pytest.mark.parametrize("case", ["not_superseded", "already_superseded", "matched_findings", "same_head",
                                  "ancestor"])
def test_complete_clean_review_supersedes_only_a_current_unfinished_notice(
    fake_gh: FakeGitHubClient, tmp_path: Path, case: str,
) -> None:
    """A complete review with no findings answers the latest unfinished Daydream notice on its head or an ancestor.

    The shipped poster has no checkout, so ancestry comes from GitHub's comparison, never local history.
    Notices on other heads or PRs, by other logins, or without the current renderer's footer are not superseded,
    nor is any notice when findings already on the PR remain current. The earlier review is never edited,
    dismissed or minimized, and nothing is approved."""
    parent, head = "1" * 40, "2" * 40
    pr = PRInfo(number=7, head_sha=head, base_sha="", base_ref="", head_ref="", owner="o", repo="r", url="")

    def notice(commit_id: str, *warnings: str) -> str:
        return review_body(ReviewSubmission(pr=replace(pr, head_sha=commit_id), placements=(), run_info="run",
                                            review_warnings=warnings), ())

    unfinished = notice(head, "python: Review limit exhausted: tool_call_budget_exceeded")
    reviews = {
        "not_superseded": [_review(1, "d" * 40, notice("d" * 40, "python: backend failure")),
                           _review(2, head, unfinished, login="someone-else"),
                           _review(3, head, "⚠️ **Review incomplete.** typed by hand")],
        "already_superseded": [_review(1, head, unfinished), _review(2, head, notice(head))],
        "matched_findings": [_review(1, head, unfinished)],
        "same_head": [_review(1, head, notice(head)), _review(2, head, unfinished)],
        "ancestor": [_review(1, parent, notice(parent, "python: backend failure"))],
    }[case]
    fake_gh.set_response("GET", "repos/o/r/pulls/7/reviews", reviews)
    fake_gh.set_response("GET", "repos/o/r/pulls/8/reviews", [_review(1, head, unfinished)])
    fake_gh.set_response("GET", f"repos/o/r/compare/{parent}...{head}", {"status": "ahead"})
    fake_gh.set_response("GET", f"repos/o/r/compare/{'d' * 40}...{head}", {"status": "diverged"})
    findings = [_finding(title="Already posted")] if case == "matched_findings" else []
    fake_gh.serve_prior_threads(fingerprints=[finding["fingerprint"] for finding in findings], viewer_did_author=True)
    artifact = _write_artifact(tmp_path / "findings.json", findings, head_sha=head)

    assert cli_main([*_post_argv(artifact, head_sha=head), "--bot-login", "daydream-bot"]) == 0
    posts = fake_gh.calls("POST", _REVIEWS)
    assert not fake_gh.calls("PATCH") + fake_gh.calls("PUT") + fake_gh.calls("DELETE"), "never edited or dismissed"
    assert not any("minimizeComment" in call.payload.get("query", "") for call in fake_gh.calls("POST", "graphql"))
    if case not in {"same_head", "ancestor"}:
        assert posts == []
        return
    superseded = head if case == "same_head" else parent
    (post,) = posts
    assert (post.payload["event"], post.payload["commit_id"]) == ("COMMENT", head)
    assert (f"✅ **Review complete.** No findings in the complete review of `{head[:7]}`; this supersedes the "
            f"earlier unfinished review notice for `{superseded[:7]}`.") in post.payload["body"]

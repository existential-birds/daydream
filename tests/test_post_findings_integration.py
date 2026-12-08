"""Exercise post-findings through cli.main with real Git and JSON processing.

Only the gh subprocess boundary is faked. Assertions inspect exit codes,
posted review payloads, and GraphQL mutations."""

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
from tests.harness.fake_gh import FakeGh
from tests.harness.review_result import findings_artifact
from tests.harness.scripts import cli_main
from tests.test_findings import immutable_findings_artifact

if TYPE_CHECKING:
    from pathlib import Path


def _post_argv(
    artifact: Path, *, pr: int = 7, head_sha: str | None = None,
    repo: str = 'o/r', base_sha: str | None = None, comparison_sha: str | None = None,
) -> list[str]:
    """The ``post-findings`` argv for *artifact*; override only what a test varies."""
    return ["post-findings", str(artifact), "--pr", str(pr), "--head-sha", head_sha or "h" * 40, "--repo", repo,
        *(['--base-sha', base_sha] if base_sha is not None else []),
        *(['--comparison-sha', comparison_sha] if comparison_sha is not None else []),
    ]

def _finding(fingerprint: str, *, path: str, line: int | None, placement: str, title: str, severity: str = "high",
) -> dict[str, Any]:
    return {"fingerprint": fingerprint, "path": path, "line": line, "placement": placement, "title": title,
        "body": "Body text", "severity": severity, "confidence": "HIGH",
    }


def _inline_finding(title: str, *, severity: str = "high") -> dict[str, Any]:
    """An inline ``a.py:3`` finding; every default but title/severity is fixed."""
    return _finding("a" * 64, path="a.py", line=3, placement="inline", title=title, severity=severity)


def _write_artifact(path: Path, findings: list[dict[str, Any]], *, run_info: str = "test run info",
    head_sha: str = "h" * 40,
) -> Path:
    """Build a valid artifact via write_findings_artifact."""
    write_findings_artifact(path, findings_artifact(findings, head_sha=head_sha, run_info=run_info))
    return path



def test_post_findings_rejects_invalid_provenance_before_github(fake_gh: FakeGh, tmp_path: Path) -> None:
    """Every rejected immutable provenance fact fails before any GitHub read.

    A schema-2 PR/head check does not protect immutable requested/comparison bases,
    and CLI integer parsing hides Python's True == 1 alias from the library boundary.
    """
    path = tmp_path / 'immutable.json'
    write_findings_artifact(path, immutable_findings_artifact([_inline_finding('Confirmed concern')]))
    valid: dict[str, Any] = {'repo': 'o/r', 'pr': 7, 'head_sha': 'a' * 40, 'base_sha': 'b' * 40,
                             'comparison_sha': 'c' * 40}
    for changed in ({'pr': 8}, {'base_sha': 'd' * 40}, {'base_sha': None}):
        assert cli_main(_post_argv(path, **{**valid, **changed})) == 1, changed
    artifact = immutable_findings_artifact([_inline_finding('Confirmed concern')])
    artifact['pr_number'] = artifact['immutable_input']['provenance']['pr_number'] = 1
    write_findings_artifact(path, artifact)
    assert publish_findings_artifact(path, ArtifactEvent(
        pr_number=True, head_sha='a' * 40, repo='o/r', base_sha='b' * 40, comparison_sha='c' * 40,
    ), auth=None, console=Console()) == 1
    assert fake_gh.requests() == [], 'Rejected provenance must not reach even GitHub inventory reads'


def test_immutable_publisher_uses_original_head_and_gates_approval_on_complete_coverage(
    fake_gh: FakeGh, tmp_path: Path,
) -> None:
    """The synthetic analyzed revision survives export while posting targets captured original A.

    Partial coverage never approves and names its gap; complete empty coverage approves on clean.
    """
    path = tmp_path / 'immutable.json'
    artifact = immutable_findings_artifact([_inline_finding('Confirmed concern')], state='incomplete')
    write_findings_artifact(path, artifact)
    argv = _post_argv(path, head_sha='a' * 40, base_sha='b' * 40, comparison_sha='c' * 40)
    assert cli_main([*argv, '--approve-on-clean']) == 0
    posts = fake_gh.calls('POST', '/repos/o/r/pulls/7/reviews')
    assert len(posts) == 1 and posts[0].payload['commit_id'] == 'a' * 40
    assert posts[0].payload['event'] == 'COMMENT'
    assert 'Confirmed concern' in posts[0].payload['comments'][0]['body']
    body = posts[0].payload['body']
    assert '**Review incomplete.**' in body and 'discovery: backend failure' in body
    assert json.loads(path.read_text()) == artifact
    write_findings_artifact(path, immutable_findings_artifact([], state='complete'))
    assert cli_main([*argv, '--approve-on-clean']) == 0
    posts = fake_gh.calls('POST', '/repos/o/r/pulls/7/reviews')
    assert len(posts) == 2 and posts[1].payload['event'] == 'APPROVE'
    assert posts[1].payload['commit_id'] == 'a' * 40

def test_post_findings_minimizes_stale_threads_of_a_complete_review(fake_gh: FakeGh, tmp_path: Path) -> None:
    fake_gh.serve_prior_threads(fingerprints=["a" * 64], viewer_did_author=True,)
    artifact = _write_artifact(tmp_path / "findings.json", [])

    assert cli_main(_post_argv(artifact)) == 0
    assert sum("minimizeComment" in call.payload.get("query", "") for call in fake_gh.calls("POST", "graphql")) == 1

def test_post_findings_approves_only_on_the_flag_never_from_repo_config(
    fake_gh: FakeGh, tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.chdir(tmp_path)
    (tmp_path / ".daydream.toml").write_text("approve_on_clean = true\n")
    artifact = _write_artifact(
        tmp_path / "findings.json",
        [_finding("a" * 64, path="a.py", line=1, placement="inline", title="Nit", severity="low")],
    )

    assert cli_main(_post_argv(artifact)) == 0
    assert cli_main(_post_argv(artifact) + ["--approve-on-clean"]) == 0
    posts = fake_gh.calls("POST", "/repos/o/r/pulls/7/reviews")
    assert [post.payload["event"] for post in posts] == ["COMMENT", "APPROVE"]
    assert all(len(post.payload["comments"]) == 1 for post in posts)
    assert posts[1].payload["body"].startswith("Actionable comments posted: 1\n\n")

@pytest.mark.parametrize("immutable", [False, True], ids=["mutable", "immutable"])
def test_post_findings_matched_blocking_finding_prevents_approval(
    fake_gh: FakeGh, tmp_path: Path, immutable: bool,
) -> None:
    """Deduplication must retain blockers without reposting the matched findings."""
    retained = _inline_finding("Retained concern", severity="medium")
    if immutable:
        retained["severity"] = None
    findings = [retained,
        _finding("b" * 64, path="b.py", line=5, placement="inline", title="New nit", severity="low"),
    ]
    artifact = tmp_path / "f.json"
    data = immutable_findings_artifact(findings) if immutable else findings_artifact(findings)
    write_findings_artifact(artifact, data)
    argv = _post_argv(artifact, head_sha="a" * 40 if immutable else None,
                      base_sha="b" * 40 if immutable else None,
                      comparison_sha="c" * 40 if immutable else None)
    argv += ["--approve-on-clean", "--bot-login", "daydream"]
    fake_gh.serve_prior_threads(fingerprints=["a" * 64], viewer_did_author=True)
    assert cli_main(argv) == 0
    posts = fake_gh.calls("POST", "/repos/o/r/pulls/7/reviews")
    assert len(posts) == 1
    assert posts[0].payload["event"] == "COMMENT"
    assert [parse_finding_markers(comment["body"]) for comment in posts[0].payload["comments"]] == [["b" * 64]]
    assert "Retained concern" not in json.dumps(posts[0].payload)
    assert "no high/medium findings" not in posts[0].payload["body"]
    fake_gh.serve_prior_threads(fingerprints=["a" * 64, "b" * 64], viewer_did_author=True)
    assert cli_main(argv) == 0
    assert len(fake_gh.calls("POST", "/repos/o/r/pulls/7/reviews")) == 1

@pytest.mark.parametrize("run_info", ["Artifact-owned run details", ])
def test_artifact_post_never_acquires_live_trajectory_details(
    fake_gh: FakeGh, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, run_info: str | None,
) -> None:
    artifact = _write_artifact(
        tmp_path / "findings.json", [_finding("a" * 64, path="a.py", line=3, placement="inline", title="Finding")],
    )
    document = json.loads(artifact.read_text())
    document["run_info"] = run_info
    document["terminal_result"]["run_id"] = 'run```\n<script>'
    artifact.write_text(json.dumps(document))
    attempts: list[str] = []

    def forbidden(*_args: Any, **_kwargs: Any) -> Any:
        attempts.append("live acquisition")
        raise AssertionError("artifact posting attempted live trajectory acquisition")

    # Import the orchestrators before patching so none keeps a stub.
    importlib.import_module("daydream.runner")
    with monkeypatch.context() as patch:
        # Every get_current_recorder alias reads this ContextVar at call time, including names bound before patching.
        patch.setattr("daydream.evidence.recorder.CURRENT_RECORDER", SimpleNamespace(get=forbidden))
        patch.setattr("daydream.review_publish.models.live_usage", forbidden)
        patch.setattr("tempfile.TemporaryDirectory", forbidden)
        assert cli_main(_post_argv(artifact)) == 0
    assert attempts == []
    body = fake_gh.calls("POST", "/repos/o/r/pulls/7/reviews")[0].payload["body"]
    assert (run_info if run_info is not None else "*run details unavailable*") in body
    assert body.count("- **Reviewed commit:**") == 1
    assert 'Run:\n````text\nrun``` <script>\n````' in body

def test_post_findings_orders_file_writes_and_folds_failed_thread_once(
    fake_gh: FakeGh, tmp_path: Path, capsys: pytest.CaptureFixture[str],
) -> None:
    artifact = _write_artifact(tmp_path / "findings.json", [
        _finding("a" * 64, path="first.py", line=None, placement="file", title="First thread"),
        _finding("b" * 64, path="second.py", line=None, placement="file", title="Folded thread"),
        _finding("c" * 64, path="context.py", line=None, placement="body", title="Original body"),
        _finding("d" * 64, path="inline.py", line=3, placement="inline", title="Inline finding"),
    ])
    fake_gh.set_response("diff-paths", value=["first.py"])

    assert cli_main(_post_argv(artifact)) == 0

    writes = [call for call in fake_gh.calls("POST") if call.endpoint != "graphql"]
    assert [call.endpoint for call in writes] == [
        "repos/o/r/pulls/7/comments", "repos/o/r/pulls/7/comments", "repos/o/r/pulls/7/reviews",
    ]
    assert [call.payload["path"] for call in writes[:2]] == ["first.py", "second.py"]
    assert all(call.payload["subject_type"] == "file" for call in writes[:2])
    payload = writes[-1].payload
    assert payload["commit_id"] == "h" * 40
    assert payload["event"] == "COMMENT"
    assert len(payload["comments"]) == 1
    assert payload["body"].startswith("Actionable comments posted: 4\n\n")
    assert '#### `context.py` (1)' in payload["body"] and '<summary>context.py' not in payload["body"]
    markers = parse_finding_markers(payload["body"])
    assert markers == ["c" * 64, "b" * 64]
    assert payload["body"].index("Original body") < payload["body"].index("Folded thread")
    assert ("1 file-level comment(s) could not be confirmed as posted; folded into the review body."
            in _console_text(capsys))

@pytest.mark.parametrize("file_posts", [False, True], ids=["zero-writes", "partial-write"])
def test_post_findings_final_failure_reports_writes_without_echoing_github(
    fake_gh: FakeGh, tmp_path: Path, capsys: pytest.CaptureFixture[str], file_posts: bool,
) -> None:
    artifact = _write_artifact(tmp_path / "findings.json", [
        _finding("a" * 64, path="first.py", line=None, placement="file", title="File finding"),
    ])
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


@pytest.mark.parametrize("case", [
    "not_superseded", "already_superseded", "matched_findings", "same_head", "ancestor",
])
def test_complete_clean_review_supersedes_only_a_current_unfinished_notice(
    fake_gh: FakeGh, tmp_path: Path, case: str,
) -> None:
    """A complete review with no findings answers the latest unfinished Daydream notice on its head or an ancestor.

    The shipped poster has no checkout, so ancestry comes from GitHub's comparison, never local history.

    Notices on other heads or PRs, by other logins, or without the current renderer's footer are not superseded,
    nor is any notice when findings already on the PR remain current. The earlier review is never edited,
    dismissed or minimized, and nothing is approved."""
    parent, head = "1" * 40, "2" * 40
    pr = PRInfo(number=7, head_sha=head, base_sha="", base_ref="", head_ref="", owner="o", repo="r", url="")

    def notice(commit_id: str, **warning: str) -> str:
        submission = ReviewSubmission(pr=replace(pr, head_sha=commit_id), placements=(), run_info="run",
                                      review_warnings=tuple(warning.values()))
        return review_body(submission, ())

    unfinished = notice(head, warning="python: Review limit exhausted: tool_call_budget_exceeded")
    reviews = {
        "not_superseded": [
            _review(1, "d" * 40, notice("d" * 40, warning="python: backend failure")),
            _review(2, head, unfinished, login="someone-else"),
            _review(3, head, "⚠️ **Review incomplete.** typed by hand"),
        ],
        "already_superseded": [_review(1, head, unfinished), _review(2, head, notice(head))],
        "matched_findings": [_review(1, head, unfinished)],
        "same_head": [_review(1, head, notice(head)), _review(2, head, unfinished)],
        "ancestor": [_review(1, parent, notice(parent, warning="python: backend failure"))],
    }[case]
    fake_gh.set_response("GET", "repos/o/r/pulls/7/reviews", reviews)
    fake_gh.set_response("GET", "repos/o/r/pulls/8/reviews", [_review(1, head, unfinished)])
    fake_gh.set_response("GET", f"repos/o/r/compare/{parent}...{head}", {"status": "ahead"})
    fake_gh.set_response("GET", f"repos/o/r/compare/{'d' * 40}...{head}", {"status": "diverged"})
    findings = [_inline_finding("Already posted")] if case == "matched_findings" else []
    fake_gh.serve_prior_threads(fingerprints=[finding["fingerprint"] for finding in findings], viewer_did_author=True)
    artifact = _write_artifact(tmp_path / "findings.json", findings, head_sha=head)

    assert cli_main([*_post_argv(artifact, head_sha=head), "--bot-login", "daydream-bot"]) == 0
    posts = fake_gh.calls("POST", "/repos/o/r/pulls/7/reviews")
    assert not fake_gh.calls("PATCH") + fake_gh.calls("PUT") + fake_gh.calls("DELETE"), "never edited or dismissed"
    assert not any("minimizeComment" in call.payload.get("query", "") for call in fake_gh.calls("POST", "graphql"))
    if case not in {"same_head", "ancestor"}:
        assert posts == []
        return
    superseded = head if case == "same_head" else parent
    assert len(posts) == 1 and posts[0].payload["event"] == "COMMENT" and posts[0].payload["commit_id"] == head
    assert (f"✅ **Review complete.** No findings in the complete review of `{head[:7]}`; this supersedes the "
            f"earlier unfinished review notice for `{superseded[:7]}`.") in posts[0].payload["body"]

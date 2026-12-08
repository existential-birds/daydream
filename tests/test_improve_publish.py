"""Focused contracts for Improve's headless GitHub issue publisher."""

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING, Any

import pytest

from daydream.improve.publish import (
    ImprovePublishError,
    IssuePublisher,
    PublishResult,
    issue_body,
    member_fingerprint_marker,
    package_marker,
)
from tests.harness.git_helpers import git

if TYPE_CHECKING:
    from tests.harness.fake_gh import FakeGh

_ISSUES = "repos/acme/widgets/issues"


def _issue(package_id: str, *, state: str = "open", number: int = 7) -> dict[str, Any]:
    return {"number": number, "title": "Improve code reuse", "body": f"{package_marker(package_id)}\n\nplan",
            "html_url": f"https://github.com/acme/widgets/issues/{number}", "state": state}


def _serve(fake_gh: FakeGh, issues: list[dict[str, Any]]) -> None:
    """Serve the issue listing; any create attempt fails the request."""
    fake_gh.set_response("GET", _ISSUES, issues)
    fake_gh.set_response("POST", _ISSUES, {"__error__": "HTTP 500: create must not be attempted"})


def _publish(tmp_path: Path, *, package_id: str, title: str, plan: str = "# Complete plan\n",
             **kwargs: Any) -> PublishResult:
    """Write a plan and publish it through a connected test publisher."""
    plan_path = tmp_path / "plan.md"
    plan_path.write_text(plan, encoding="utf-8")
    publisher = IssuePublisher.connect(tmp_path, repo_slug="acme/widgets")
    return publisher.publish(package_id=package_id, title=title, plan_path=plan_path, **kwargs)


def test_package_marker_rejects_comment_injection() -> None:
    with pytest.raises(ValueError, match="package_id"):
        package_marker("package -->\nmalicious")


def test_connect_lists_every_issue_strictly_or_fails_closed(fake_gh: FakeGh, git_repo: Path) -> None:
    """The local base repository is inferred; every page of open and closed issues loads, pull requests are
    dropped, and an unreadable or malformed listing refuses before any create."""
    git(git_repo, "remote", "add", "origin", "https://github.com/acme/widgets.git")
    rows = [_issue(f"p{number}", number=number, state="closed" if number % 2 else "open") for number in range(1, 102)]
    rows[0]["body"] = None
    rows.append({**_issue("p102", number=102), "pull_request": {"url": "api"}})
    fake_gh.set_response("GET", _ISSUES, rows)
    fake_gh.set_response("POST", _ISSUES, _issue("p102", number=103))
    publisher = IssuePublisher.connect(git_repo)
    plan = git_repo / "plan.md"
    plan.write_text("# Plan\n", encoding="utf-8")
    assert publisher.repo_slug == "acme/widgets"
    assert publisher.publish(package_id="p101", title="t", plan_path=plan).disposition == "existing"
    assert publisher.publish(package_id="p102", title="t", plan_path=plan).disposition == "created"
    assert [call.query for call in fake_gh.calls("GET", _ISSUES)] == ["per_page=100&state=all"]
    for response in ({"__error__": "HTTP 502: offline"}, [{"number": "x"}]):
        fake_gh.set_response("GET", _ISSUES, response)
        with pytest.raises(ImprovePublishError, match="safely reconcile"):
            IssuePublisher.connect(git_repo, repo_slug="acme/widgets")
    assert len(fake_gh.calls("POST")) == 1


def test_all_member_aliases_reconcile_a_regrouped_package(fake_gh: FakeGh, tmp_path: Path) -> None:
    existing = _issue("older-package")
    existing["body"] = issue_body("older-package", "old plan", member_aliases=("member:aaa", "member:bbb"))
    _serve(fake_gh, [existing])
    result = _publish(tmp_path, package_id="regrouped-package", title="Reuse the existing handler",
                      member_aliases=("member:aaa", "member:bbb"))
    assert result.disposition == "existing"
    assert fake_gh.calls("POST") == []


def test_partial_member_alias_overlap_fails_instead_of_creating_duplicate_work(fake_gh: FakeGh, tmp_path: Path) -> None:
    existing = _issue("older-package")
    existing["body"] = issue_body("older-package", "old plan", member_aliases=("member:shared",))
    _serve(fake_gh, [_issue("unrelated-package", number=8), existing])
    with pytest.raises(ImprovePublishError, match="partially covers"):
        _publish(tmp_path, package_id="expanded-package", title="Expand reuse cleanup", plan="# Expanded plan\n",
                 member_aliases=("member:shared", "member:new"))
    # Colliding aliases without raw fingerprints can prove no complete coverage.
    with pytest.raises(ImprovePublishError, match="partially covers"):
        _publish(tmp_path, package_id="colliding-package", title="Two cleanups share one alias",
                 member_aliases=("member:shared", "member:shared"))
    assert fake_gh.calls("POST") == []


def test_colliding_member_aliases_require_every_raw_fingerprint(fake_gh: FakeGh, tmp_path: Path) -> None:
    existing = _issue("same-package")
    existing["body"] = issue_body(
        "same-package", "one cleanup", member_aliases=("member:shared",), member_fingerprints=("raw-first",),
    )
    _serve(fake_gh, [existing])
    with pytest.raises(ImprovePublishError, match="stale or overlapping"):
        _publish(tmp_path, package_id="same-package", title="Two distinct cleanups", plan="# Two distinct cleanups\n",
                 member_aliases=("member:shared", "member:shared"), member_fingerprints=("raw-first", "raw-second"))
    assert member_fingerprint_marker("raw-second") not in str(existing["body"])


def test_ambiguous_create_failure_reconciles_before_returning(fake_gh: FakeGh, tmp_path: Path) -> None:
    """A create whose response is lost reconciles from a fresh listing; with no match it stays a failure."""
    listed: list[dict[str, Any]] = []
    fake_gh.set_response("GET", _ISSUES, lambda _payload: listed)
    fake_gh.set_response("POST", _ISSUES, {"__error__": "HTTP 502: response lost"})
    with pytest.raises(ImprovePublishError, match="no matching issue"):
        _publish(tmp_path, package_id="reuse-handler", title="Reuse the existing handler")

    def create_with_garbled_response(_payload: Any) -> dict[str, Any]:
        listed.append(_issue("reuse-handler", number=19))
        return {}

    fake_gh.set_response("POST", _ISSUES, create_with_garbled_response)
    result = _publish(tmp_path, package_id="reuse-handler", title="Reuse the existing handler")
    assert (result.disposition, result.issue_url) == ("reconciled", "https://github.com/acme/widgets/issues/19")


def test_created_issue_is_remembered_and_duplicates_fail_closed(fake_gh: FakeGh, tmp_path: Path) -> None:
    fake_gh.set_response("GET", _ISSUES, [])
    fake_gh.set_response("POST", _ISSUES, lambda payload: {**_issue("x", number=5), **payload})
    plan_path = tmp_path / "plan.md"
    plan_path.write_text("# Plan\n", encoding="utf-8")
    publisher = IssuePublisher.connect(tmp_path, repo_slug="acme/widgets")
    first = publisher.publish(package_id="reuse-handler", title="Reuse", plan_path=plan_path)
    again = publisher.publish(package_id="reuse-handler", title="Reuse", plan_path=plan_path)
    assert (first.disposition, again.disposition) == ("created", "existing")
    assert [call.payload["title"] for call in fake_gh.calls("POST", _ISSUES)] == ["Reuse"]

    _serve(fake_gh, [_issue("reuse-handler", number=2), _issue("reuse-handler", number=3)])
    with pytest.raises(ImprovePublishError, match="Multiple GitHub issues"):
        _publish(tmp_path, package_id="reuse-handler", title="Reuse the existing handler")

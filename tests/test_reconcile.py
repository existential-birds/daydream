"""Tests for prior-finding inventory, partition, and stale resolution in `daydream/reconcile.py`."""
import json
from typing import Any

import httpx
import pytest
from rich.console import Console

from daydream.git import github
from daydream.git.github import GitHubClient
from daydream.git.models import RateLimitError
from daydream.reconcile import (
    fetch_prior_diagram_comments,
    fetch_prior_findings,
    minimize_comment,
    partition,
)
from daydream.review_publish.models import finding_marker


def _thread(comment_node_id: str, body: str, *, author: str | None = None,
            viewer_did_author: bool | None = None) -> dict[str, Any]:
    """One unresolved reviewThreads node carrying a single comment."""
    comment: dict[str, Any] = {"id": comment_node_id, "body": body, "isMinimized": False}
    if author is not None:
        comment["author"] = {"login": author}
    if viewer_did_author is not None:
        comment["viewerDidAuthor"] = bool(viewer_did_author)
    return {"isResolved": False, "comments": {"nodes": [comment]}}


def _page(nodes: list[dict[str, Any]], *, next_cursor: str | None = None) -> dict[str, Any]:
    """A reviewThreads GraphQL page; ``next_cursor`` set means another page follows."""
    return {"data": {"repository": {"pullRequest": {"reviewThreads": {
        "pageInfo": {"hasNextPage": next_cursor is not None, "endCursor": next_cursor}, "nodes": nodes,
    }}}}}


def _github(monkeypatch: pytest.MonkeyPatch, *replies: httpx.Response) -> tuple[GitHubClient, list[httpx.Request]]:
    """A client whose requests are answered, in order, by ``replies``."""
    queue, seen = list(replies), []

    def handle(request: httpx.Request) -> httpx.Response:
        seen.append(request)
        return queue.pop(0)

    monkeypatch.setattr(github, "TRANSPORT", httpx.MockTransport(handle))
    return GitHubClient(bearer="test-token"), seen


def _ok(value: Any) -> httpx.Response:
    return httpx.Response(200, json=value)


def test_known_bot_inventory_partitions_paginated_authorized_and_forged_markers(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Trust and partition the complete fetched population, including human-controlled marker text."""
    a, b, c, d, e, forged_thread, forged_review = (letter * 64 for letter in "abcdef0")
    resolved = _thread("C_RESOLVED", finding_marker(c), viewer_did_author=True)
    resolved["isResolved"] = True
    minimized = _thread("C_MINIMIZED", finding_marker(d), author="daydream")
    minimized["comments"]["nodes"][0]["isMinimized"] = True
    client, seen = _github(
        monkeypatch,
        _ok(_page([
            _thread("C_VIEWER", finding_marker(a), author="viewer-alias", viewer_did_author=True),
            _thread("C_FORGED", finding_marker(forged_thread), author="evil-attacker"),
            resolved,
            _thread("C_PLAIN", "a bot comment without a finding marker", viewer_did_author=True),
        ], next_cursor="CURSOR_1")),
        _ok(_page([
            _thread("C_BOT", finding_marker(b), author="DAYDREAM[bot]"),
            minimized,
            _thread("C_DUPLICATE", finding_marker(a), viewer_did_author=True),
        ])),
        _ok([
            {"id": 901, "node_id": "BODY", "body": finding_marker(e), "user": {"login": "daydream[bot]"}},
            {"id": 902, "node_id": "FORGED", "body": finding_marker(forged_review),
             "user": {"login": "evil-attacker"}},
            {"id": 903, "node_id": "BODY_DUPLICATE", "body": finding_marker(a), "user": {"login": "daydream"}},
        ]),
    )

    prior = fetch_prior_findings(client, "o/r", 7, bot_login="daydream", console=Console())

    assert prior == {a: "C_VIEWER", c: None, b: "C_BOT", d: None, e: None}
    assert list(prior) == [a, c, b, d, e]
    plan = partition(current=[a, c, "9" * 64], prior=prior)
    assert plan.new == ["9" * 64] and plan.matched == {a, c}
    assert plan.stale == {b: "C_BOT"}
    first, second, reviews = seen
    assert (first.method, first.url.path) == (second.method, second.url.path) == ("POST", "/graphql")
    assert [json.loads(call.content)["variables"] for call in (first, second)] == [
        {"owner": "o", "name": "r", "number": 7, "cursor": None},
        {"owner": "o", "name": "r", "number": 7, "cursor": "CURSOR_1"},
    ]
    assert (reviews.method, reviews.url.path) == ("GET", "/repos/o/r/pulls/7/reviews")


def test_unresolved_bot_inventory_accepts_only_viewer_proof(monkeypatch: pytest.MonkeyPatch) -> None:
    viewer, forged = "a" * 64, "b" * 64
    client, seen = _github(monkeypatch, _ok(_page([
        _thread("C_VIEWER", finding_marker(viewer), viewer_did_author=True),
        _thread("C_FORGED", finding_marker(forged), author="daydream[bot]"),
    ])), _ok([{"node_id": "REST_FORGED", "body": finding_marker(forged), "user": {"login": "daydream[bot]"}}]))
    assert fetch_prior_findings(client, "o/r", 7, bot_login=None, console=Console()) == {viewer: "C_VIEWER"}
    assert len(seen) == 2


def test_refused_graphql_dedups_from_rest_comments_without_minimization_targets(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A GraphQL endpoint GitHub refuses falls back to REST: markers dedupe by bot login, never minimizable.

    A rate limit is not a refusal and propagates.
    """
    inline, body = "a" * 64, "b" * 64
    client, seen = _github(
        monkeypatch, httpx.Response(403, json={"message": "Resource not accessible by integration"}),
        _ok([{"node_id": "PRRC_INLINE", "body": finding_marker(inline), "user": {"login": "daydream[bot]"}}]),
        _ok([{"node_id": "PRR_BODY", "body": finding_marker(body), "user": {"login": "daydream[bot]"}}]),
    )
    printed = Console(record=True, width=400)
    assert fetch_prior_findings(client, "o/r", 7, bot_login="daydream", console=printed) == {inline: None, body: None}
    assert [request.url.path for request in seen[1:]] == ["/repos/o/r/pulls/7/comments", "/repos/o/r/pulls/7/reviews"]
    assert "only GraphQL can minimize" in printed.export_text()
    limited, _ = _github(monkeypatch, httpx.Response(403, json={"message": "API rate limit exceeded"}))
    with pytest.raises(RateLimitError):
        fetch_prior_findings(limited, "o/r", 7, bot_login="daydream", console=printed)


# --- Prior diagram comments (issue #1113) ------------------------------------


def test_unresolved_bot_login_harvests_nothing_and_minimize_reports_failure(monkeypatch: pytest.MonkeyPatch) -> None:
    """REST has no ``viewerDidAuthor``, so an unresolved login must not query at all."""
    client, seen = _github(monkeypatch)
    assert fetch_prior_diagram_comments(client, "o/r", 7, bot_login=None) == []
    assert seen == []

    # Every minimize transport/shape failure is False; only a proven fold is True.
    for reply, expected in (
        (_ok({"data": {"minimizeComment": {"minimizedComment": {"isMinimized": True}}}}), True),
        (_ok({"data": {"minimizeComment": {"minimizedComment": {"isMinimized": False}}}}), False),
        (_ok({"data": {}}), False),
        (_ok({"errors": [{"message": "denied"}]}), False),
        (httpx.Response(502, text="bad gateway"), False),
    ):
        client, _ = _github(monkeypatch, reply)
        assert minimize_comment(client, "IC_1") is expected

"""Tests for prior-finding inventory, partition, and stale resolution in `daydream/reconcile.py`."""
from __future__ import annotations

from typing import Any

import pytest
from rich.console import Console

from daydream.git.github import GitHubClient
from daydream.git.models import RateLimitError
from daydream.reconcile import (
    fetch_prior_diagram_comments,
    fetch_prior_findings,
    minimize_comment,
    partition,
)
from daydream.review_publish.models import finding_marker
from tests.harness.fake_gh import FakeGh, thread

_CLIENT = GitHubClient(bearer="test-token")


def _requests(fake_gh: FakeGh) -> list[tuple[str, str]]:
    return [(record["method"], record["endpoint"]) for record in fake_gh.requests()]


def test_known_bot_inventory_partitions_paginated_authorized_and_forged_markers(fake_gh: FakeGh) -> None:
    """Trust and partition the complete fetched population, including human-controlled marker text."""
    a, b, c, d, e, forged_thread, forged_review = (letter * 64 for letter in "abcdef0")
    resolved = thread("C_RESOLVED", finding_marker(c), viewer_did_author=True)
    resolved["isResolved"] = True
    minimized = thread("C_MINIMIZED", finding_marker(d), author="daydream")
    minimized["comments"]["nodes"][0]["isMinimized"] = True
    fake_gh.serve_thread_pages(
        [thread("C_VIEWER", finding_marker(a), author="viewer-alias", viewer_did_author=True),
         thread("C_FORGED", finding_marker(forged_thread), author="evil-attacker"),
         resolved,
         thread("C_PLAIN", "a bot comment without a finding marker", viewer_did_author=True)],
        [thread("C_BOT", finding_marker(b), author="DAYDREAM[bot]"),
         minimized,
         thread("C_DUPLICATE", finding_marker(a), viewer_did_author=True)],
    )
    fake_gh.set_response("GET", "repos/o/r/pulls/7/reviews", [
        {"id": 901, "node_id": "BODY", "body": finding_marker(e), "user": {"login": "daydream[bot]"}},
        {"id": 902, "node_id": "FORGED", "body": finding_marker(forged_review), "user": {"login": "evil-attacker"}},
        {"id": 903, "node_id": "BODY_DUPLICATE", "body": finding_marker(a), "user": {"login": "daydream"}},
    ])

    prior = fetch_prior_findings(_CLIENT, "o/r", 7, bot_login="daydream", console=Console())

    assert prior == {a: "C_VIEWER", c: None, b: "C_BOT", d: None, e: None}
    assert list(prior) == [a, c, b, d, e]
    plan = partition(current=[a, c, "9" * 64], prior=prior)
    assert plan.new == ["9" * 64] and plan.matched == {a, c}
    assert plan.stale == {b: "C_BOT"}
    pages = fake_gh.calls("POST", "graphql")
    assert [page.payload["variables"] for page in pages] == [
        {"owner": "o", "name": "r", "number": 7, "cursor": None},
        {"owner": "o", "name": "r", "number": 7, "cursor": "CURSOR_1"},
    ]
    assert _requests(fake_gh)[2:] == [("GET", "repos/o/r/pulls/7/reviews")]


def test_unresolved_bot_inventory_accepts_only_viewer_proof(fake_gh: FakeGh) -> None:
    viewer, forged = "a" * 64, "b" * 64
    fake_gh.serve_thread_pages([thread("C_VIEWER", finding_marker(viewer), viewer_did_author=True),
                                thread("C_FORGED", finding_marker(forged), author="daydream[bot]")])
    fake_gh.set_response("GET", "repos/o/r/pulls/7/reviews", [
        {"node_id": "REST_FORGED", "body": finding_marker(forged), "user": {"login": "daydream[bot]"}}])
    assert fetch_prior_findings(_CLIENT, "o/r", 7, bot_login=None, console=Console()) == {viewer: "C_VIEWER"}
    assert len(fake_gh.requests()) == 2


def test_refused_graphql_dedups_from_rest_comments_without_minimization_targets(fake_gh: FakeGh) -> None:
    """A GraphQL endpoint GitHub refuses falls back to REST: markers dedupe by bot login, never minimizable.

    A rate limit is not a refusal and propagates.
    """
    inline, body = "a" * 64, "b" * 64
    fake_gh.set_response("POST", "graphql", {"__error__": "HTTP 403: Resource not accessible by integration"})
    fake_gh.set_response("GET", "repos/o/r/pulls/7/comments", [
        {"node_id": "PRRC_INLINE", "body": finding_marker(inline), "user": {"login": "daydream[bot]"}}])
    fake_gh.set_response("GET", "repos/o/r/pulls/7/reviews", [
        {"node_id": "PRR_BODY", "body": finding_marker(body), "user": {"login": "daydream[bot]"}}])
    printed = Console(record=True, width=400)
    assert fetch_prior_findings(_CLIENT, "o/r", 7, bot_login="daydream", console=printed) == {inline: None, body: None}
    assert _requests(fake_gh)[1:] == [("GET", "repos/o/r/pulls/7/comments"), ("GET", "repos/o/r/pulls/7/reviews")]
    assert "only GraphQL can minimize" in printed.export_text()
    fake_gh.set_response("POST", "graphql", {"__error__": "HTTP 403: API rate limit exceeded"})
    with pytest.raises(RateLimitError):
        fetch_prior_findings(_CLIENT, "o/r", 7, bot_login="daydream", console=printed)


# --- Prior diagram comments (issue #1113) ------------------------------------


def test_unresolved_bot_login_harvests_nothing_and_minimize_reports_failure(fake_gh: FakeGh) -> None:
    """REST has no ``viewerDidAuthor``, so an unresolved login must not query at all."""
    assert fetch_prior_diagram_comments(_CLIENT, "o/r", 7, bot_login=None) == []
    assert fake_gh.requests() == []

    # Every minimize transport/shape failure is False; only a proven fold is True.
    replies: tuple[tuple[Any, bool], ...] = (
        ({"data": {"minimizeComment": {"minimizedComment": {"isMinimized": True}}}}, True),
        ({"data": {"minimizeComment": {"minimizedComment": {"isMinimized": False}}}}, False),
        ({"data": {}}, False),
        ({"errors": [{"message": "denied"}]}, False),
        ({"__error__": "HTTP 502: bad gateway"}, False),
    )
    for reply, expected in replies:
        fake_gh.set_response("POST", "graphql", reply)
        assert minimize_comment(_CLIENT, "IC_1") is expected

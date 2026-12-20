from __future__ import annotations

from typing import TYPE_CHECKING

import pytest
from rich.console import Console

from daydream.git.github import GitHubClient
from daydream.git.models import RateLimitError
from daydream.reconcile import fetch_prior_findings, minimize_comment, partition
from daydream.review_publish.models import finding_marker
from tests.harness.fake_gh import thread

if TYPE_CHECKING:
    from tests.harness.fake_gh import FakeGitHubClient

_CLIENT = GitHubClient(bearer="test-token")


def test_reconcile_inventory_fallback_and_minimize(fake_gh: FakeGitHubClient) -> None:
    a, b, c, d, e, forged_thread, forged_review = (letter * 64 for letter in "abcdef0")
    resolved = thread("C_RESOLVED", finding_marker(c), viewer_did_author=True) | {"isResolved": True}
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
    pages = fake_gh.calls("POST", "graphql")
    assert [page.payload["variables"] for page in pages] == [
        {"owner": "o", "name": "r", "number": 7, "cursor": None},
        {"owner": "o", "name": "r", "number": 7, "cursor": "CURSOR_1"},
    ]
    assert [(record.method, record.endpoint) for record in fake_gh.records[2:]] == [
        ("GET", "repos/o/r/pulls/7/reviews")]
    plan = partition(current=[a, c, "9" * 64], prior=prior)
    assert (plan.new, plan.matched, plan.stale) == (["9" * 64], {a, c}, {b: "C_BOT"})
    viewer_only_start = len(fake_gh.records)
    assert fetch_prior_findings(_CLIENT, "o/r", 7, bot_login=None, console=Console()) == {a: "C_VIEWER", c: None}
    assert [(record.method, record.endpoint) for record in fake_gh.records[viewer_only_start:]] == [
        ("POST", "graphql"), ("POST", "graphql"), ("GET", "repos/o/r/pulls/7/reviews")]
    inline, body = "c" * 64, "d" * 64
    fake_gh.set_response("POST", "graphql", {"__error__": "HTTP 403: Resource not accessible by integration"})
    fake_gh.set_response("GET", "repos/o/r/pulls/7/comments", [
        {"node_id": "PRRC_INLINE", "body": finding_marker(inline), "user": {"login": "daydream[bot]"}}])
    fake_gh.set_response("GET", "repos/o/r/pulls/7/reviews", [
        {"node_id": "PRR_BODY", "body": finding_marker(body), "user": {"login": "daydream[bot]"}}])
    printed = Console(record=True, width=400)
    fallback_start = len(fake_gh.records)
    assert fetch_prior_findings(_CLIENT, "o/r", 7, bot_login="daydream", console=printed) == {inline: None, body: None}
    assert [(record.method, record.endpoint) for record in fake_gh.records[fallback_start:]] == [
        ("POST", "graphql"), ("GET", "repos/o/r/pulls/7/comments"), ("GET", "repos/o/r/pulls/7/reviews")]
    assert "only GraphQL can minimize" in printed.export_text()
    fake_gh.set_response("POST", "graphql", {"__error__": "HTTP 403: API rate limit exceeded"})
    with pytest.raises(RateLimitError):
        fetch_prior_findings(_CLIENT, "o/r", 7, bot_login="daydream", console=printed)
    for reply, expected in (
        ({"data": {"minimizeComment": {"minimizedComment": {"isMinimized": True}}}}, True),
        ({"data": {"minimizeComment": {"minimizedComment": {"isMinimized": False}}}}, False),
        ({"data": {}}, False), ({"errors": [{"message": "denied"}]}, False),
        ({"__error__": "HTTP 502: bad gateway"}, False)):
        fake_gh.set_response("POST", "graphql", reply)
        assert minimize_comment(_CLIENT, "IC_1") is expected

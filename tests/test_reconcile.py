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
    a, b = "a" * 64, "b" * 64
    fake_gh.serve_thread_pages([thread("C_VIEWER", finding_marker(a), viewer_did_author=True)],
                               [thread("C_BOT", finding_marker(b), author="daydream")])
    fake_gh.set_response("GET", "repos/o/r/pulls/7/reviews", [])
    prior = fetch_prior_findings(_CLIENT, "o/r", 7, bot_login="daydream", console=Console())
    assert (prior, partition(current=[a, "c" * 64], prior=prior).stale) == ({a: "C_VIEWER", b: "C_BOT"}, {b: "C_BOT"})
    inline, body = "c" * 64, "d" * 64
    fake_gh.set_response("POST", "graphql", {"__error__": "HTTP 403: Resource not accessible by integration"})
    fake_gh.set_response("GET", "repos/o/r/pulls/7/comments", [
        {"node_id": "PRRC_INLINE", "body": finding_marker(inline), "user": {"login": "daydream[bot]"}}])
    fake_gh.set_response("GET", "repos/o/r/pulls/7/reviews", [
        {"node_id": "PRR_BODY", "body": finding_marker(body), "user": {"login": "daydream[bot]"}}])
    printed = Console(record=True, width=400)
    assert fetch_prior_findings(_CLIENT, "o/r", 7, bot_login="daydream", console=printed) == {inline: None, body: None}
    fake_gh.set_response("POST", "graphql", {"__error__": "HTTP 403: API rate limit exceeded"})
    with pytest.raises(RateLimitError):
        fetch_prior_findings(_CLIENT, "o/r", 7, bot_login="daydream", console=printed)
    for reply, expected in (({"data": {"minimizeComment": {"minimizedComment": {"isMinimized": True}}}}, True),
                            ({"data": {"minimizeComment": {"minimizedComment": {"isMinimized": False}}}}, False),
                            ({"data": {}}, False), ({"errors": [{"message": "denied"}]}, False),
                            ({"__error__": "HTTP 502: bad gateway"}, False)):
        fake_gh.set_response("POST", "graphql", reply)
        assert minimize_comment(_CLIENT, "IC_1") is expected

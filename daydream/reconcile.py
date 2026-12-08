"""Reconcile marked findings against bot-authored GitHub history. GitHub is the cross-run
store; current fingerprints partition into new, matched, and stale. Minimize stale
inline comments as OUTDATED using least-privilege App access, which cannot resolve
review threads. Without GraphQL, REST still deduplicates but nothing is minimized.

A prior inventory maps each fingerprint to the node id of the open GraphQL inline
comment carrying it, or ``None`` when nothing is minimizable: review bodies, REST-read
comments, resolved threads and minimized comments.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

from pydantic import BaseModel

from daydream.bot_identity import bot_login_matches
from daydream.git.models import GitError, GitHubHTTPError, RateLimitError
from daydream.review_publish.models import parse_finding_markers
from daydream.ui import print_warning

if TYPE_CHECKING:
    from collections.abc import Iterable, Iterator, Sequence

    from rich.console import Console

    from daydream.git.github import GitHubClient


@dataclass
class ReconcilePlan:
    """New fingerprints retain current order; matched findings stay closed even after human
    resolution. Stale maps absent minimizable fingerprints to their comment node ids.
    """

    new: list[str]
    matched: set[str]
    stale: dict[str, str]


_REVIEW_THREADS_QUERY = """query($owner: String!, $name: String!, $number: Int!, $cursor: String) {
  repository(owner: $owner, name: $name) { pullRequest(number: $number) {
    reviewThreads(first: 100, after: $cursor) { pageInfo { hasNextPage endCursor } nodes { isResolved
      comments(first: 100) { nodes { id body isMinimized author { login } viewerDidAuthor } } } } } } }"""
_MINIMIZE_COMMENT_MUTATION = """mutation($subjectId: ID!) {
  minimizeComment(input: {subjectId: $subjectId, classifier: OUTDATED}) { minimizedComment { isMinimized } } }"""


def _graphql_refused(exc: GitError) -> bool:
    """GitHub refused the GraphQL endpoint itself (HTTP 403/404 that is not a rate limit)."""
    return isinstance(exc, GitHubHTTPError) and not isinstance(exc, RateLimitError) and exc.status in (403, 404)


Row = tuple[str | None, bool, str | None, str]
"""``(author login, viewer authored, minimizable node id, body)`` of one prior comment."""


class _Login(BaseModel):
    login: str | None = None


class _Comment(BaseModel):
    id: str
    body: str | None = None
    isMinimized: bool
    author: _Login | None = None
    viewerDidAuthor: bool = False


class _Comments(BaseModel):
    nodes: list[_Comment]


class _Thread(BaseModel):
    isResolved: bool
    comments: _Comments


class _PageInfo(BaseModel):
    hasNextPage: bool
    endCursor: str | None = None


class _Threads(BaseModel):
    """One page of GitHub GraphQL review threads, under its own field names."""

    pageInfo: _PageInfo
    nodes: list[_Thread]


class _RestItem(BaseModel):
    body: str | None = None
    user: _Login | None = None


def _dig(value: object, *keys: str) -> object:
    """The JSON value at ``keys``, or None when any level is absent or not an object."""
    for key in keys:
        value = value.get(key) if isinstance(value, dict) else None
    return value


def _graphql_rows(client: GitHubClient, repo_slug: str, pr_number: int) -> Iterator[Row]:
    """Inline comments over paginated GraphQL threads, minimizable only while open."""
    owner, name = repo_slug.split("/", 1)
    cursor: str | None = None
    while True:
        variables = {"owner": owner, "name": name, "number": pr_number, "cursor": cursor}
        response = client.graphql(_REVIEW_THREADS_QUERY, variables)
        threads = _Threads.model_validate(_dig(response, "data", "repository", "pullRequest", "reviewThreads"))
        yield from (
            (c.author.login if c.author else None, c.viewerDidAuthor,
             None if thread.isResolved or c.isMinimized else c.id, c.body or "")
            for thread in threads.nodes for c in thread.comments.nodes
        )  # fmt: skip
        if not threads.pageInfo.hasNextPage:
            return
        cursor = threads.pageInfo.endCursor


def _collect(prior: dict[str, str | None], rows: Iterable[Row], bot_login: str | None) -> None:
    """Admit markers by server-proven viewer authorship or a normalized bot-login match; first occurrence wins.

    Without bot identity, REST cannot prove authorship and no REST marker is trusted."""
    for login, viewer, node_id, body in rows:
        if viewer or (bot_login is not None and bot_login_matches(login, bot_login)):
            for fingerprint in parse_finding_markers(body):
                prior.setdefault(fingerprint, node_id)


def fetch_prior_findings(
    client: GitHubClient, repo_slug: str, pr_number: int, *, bot_login: str | None, console: Console
) -> dict[str, str | None]:
    """Inventory authenticated markers from GraphQL threads, then REST review bodies.

    Refused GraphQL warns and reads inline comments over REST; other API failures propagate.
    """
    prior: dict[str, str | None] = {}
    rest = [f"/repos/{repo_slug}/pulls/{pr_number}/reviews"]
    try:
        _collect(prior, _graphql_rows(client, repo_slug, pr_number), bot_login)
    except GitError as exc:
        if not _graphql_refused(exc):
            raise
        print_warning(console, "GitHub GraphQL is unavailable; reading prior inline findings over REST. "
                      "Stale inline findings stay visible because only GraphQL can minimize them.")  # fmt: skip
        rest.insert(0, f"/repos/{repo_slug}/pulls/{pr_number}/comments")
    items = (_RestItem.model_validate(item) for endpoint in rest for item in client.paginate(endpoint))
    rows = ((item.user.login if item.user else None, False, None, item.body or "") for item in items)
    _collect(prior, rows, bot_login)
    return prior


def partition(current: Sequence[str], prior: dict[str, str | None]) -> ReconcilePlan:
    """Keep prior matches closed, including human-resolved findings. Only absent findings
    with a minimizable comment become stale; the rest simply stop appearing.
    """
    current_set = set(current)
    return ReconcilePlan(
        new=[fp for fp in current if fp not in prior],
        matched={fp for fp in current if fp in prior},
        stale={fp: node_id for fp, node_id in prior.items() if fp not in current_set and node_id is not None},
    )


def minimize_comment(client: GitHubClient, node_id: str) -> bool:
    """Mark one carrying comment OUTDATED; transport, shape, or unsuccessful-result errors
    return False. The least-privilege token cannot use resolveReviewThread.
    """
    try:
        response = client.graphql(_MINIMIZE_COMMENT_MUTATION, {"subjectId": node_id})
    except GitError:
        return False
    return _dig(response, "data", "minimizeComment", "minimizedComment", "isMinimized") is True


def resolve_threads(client: GitHubClient, stale: dict[str, str], *, console: Console) -> tuple[int, int]:
    """Minimize stale comments best-effort and return success/failure counts. Failed
    mutations warn and do not stop later findings.
    """
    resolved = 0
    for fingerprint, node_id in stale.items():
        if minimize_comment(client, node_id):
            resolved += 1
        else:
            print_warning(console, f"minimizeComment failed or did not minimize finding {fingerprint[:12]}…")
    return resolved, len(stale) - resolved

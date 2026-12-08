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
from typing import TYPE_CHECKING, Any

from daydream.bot_identity import bot_login_matches
from daydream.git.models import GitError, GitHubHTTPError, RateLimitError
from daydream.review_publish.models import (
    parse_diagram_markers,
    parse_finding_markers,
)
from daydream.ui import print_warning

if TYPE_CHECKING:
    from collections.abc import Sequence

    from rich.console import Console

    from daydream.git.github import GitHubClient


@dataclass(frozen=True)
class PriorDiagramComment:
    """Bot-authored diagram comment with ordered unique marker kinds. REST omits minimized
    state; repeated minimizeComment calls are server-idempotent.
    """

    node_id: str
    kinds: tuple[str, ...]


@dataclass
class ReconcilePlan:
    """New fingerprints retain current order; matched findings stay closed even after human
    resolution. Stale maps absent minimizable fingerprints to their comment node ids.
    """

    new: list[str]
    matched: set[str]
    stale: dict[str, str]


_REVIEW_THREADS_QUERY = """
query($owner: String!, $name: String!, $number: Int!, $cursor: String) {
  repository(owner: $owner, name: $name) {
    pullRequest(number: $number) {
      reviewThreads(first: 100, after: $cursor) {
        pageInfo { hasNextPage endCursor }
        nodes {
          isResolved
          comments(first: 100) {
            nodes { id body isMinimized author { login } viewerDidAuthor }
          }
        }
      }
    }
  }
}
"""

_MINIMIZE_COMMENT_MUTATION = """
mutation($subjectId: ID!) {
  minimizeComment(input: {subjectId: $subjectId, classifier: OUTDATED}) {
    minimizedComment { isMinimized }
  }
}
"""


def _graphql_refused(exc: GitError) -> bool:
    """GitHub refused the GraphQL endpoint itself (HTTP 403/404 that is not a rate limit)."""
    return isinstance(exc, GitHubHTTPError) and not isinstance(exc, RateLimitError) and exc.status in (403, 404)


def _authored_by_bot(login: str | None, viewer_did_author: bool, bot_login: str | None) -> bool:
    """Accept server-proven viewer authorship or a normalized bot-login match. Without bot
    identity, REST cannot prove authorship and no marker is trusted.
    """
    return viewer_did_author or (bot_login is not None and bot_login_matches(login, bot_login))


def fetch_prior_findings(
    client: GitHubClient, repo_slug: str, pr_number: int, *, bot_login: str | None, console: Console,
) -> dict[str, str | None]:
    """Inventory authenticated markers from paginated GraphQL threads and REST review
    bodies. Viewer authorship or matching bot login is required; unresolved identity
    admits only viewer-proven GraphQL nodes. First fingerprint occurrence wins. Refused
    GraphQL warns and reads inline comments over REST; other API failures propagate.
    """
    owner, name = repo_slug.split("/", 1)
    prior: dict[str, str | None] = {}
    rest = [f"/repos/{repo_slug}/pulls/{pr_number}/reviews"]
    cursor: str | None = None
    while True:
        variables = {"owner": owner, "name": name, "number": pr_number, "cursor": cursor}
        try:
            response = client.graphql(_REVIEW_THREADS_QUERY, variables)
        except GitError as exc:
            if not _graphql_refused(exc):
                raise
            print_warning(console, "GitHub GraphQL is unavailable; reading prior inline findings over REST. "
                                   "Stale inline findings stay visible because only GraphQL can minimize them.")
            rest.insert(0, f"/repos/{repo_slug}/pulls/{pr_number}/comments")
            break
        threads = response["data"]["repository"]["pullRequest"]["reviewThreads"]
        for thread in threads["nodes"]:
            _inventory_thread(thread, prior, bot_login)
        if not threads["pageInfo"]["hasNextPage"]:
            break
        cursor = threads["pageInfo"]["endCursor"]
    for endpoint in rest:
        for item in client.paginate(endpoint):
            if _authored_by_bot((item.get("user") or {}).get("login"), False, bot_login):
                for fingerprint in parse_finding_markers(item.get("body") or ""):
                    prior.setdefault(fingerprint, None)
    return prior


def _inventory_thread(thread: dict[str, Any], prior: dict[str, str | None], bot_login: str | None) -> None:
    for comment in thread["comments"]["nodes"]:
        if _authored_by_bot((comment.get("author") or {}).get("login"), bool(comment.get("viewerDidAuthor")),
                            bot_login):
            closed = thread["isResolved"] or comment["isMinimized"]
            for fingerprint in parse_finding_markers(comment.get("body") or ""):
                prior.setdefault(fingerprint, None if closed else comment["id"])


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
        return bool(response["data"]["minimizeComment"]["minimizedComment"]["isMinimized"])
    except (GitError, KeyError, TypeError):
        return False


def fetch_prior_diagram_comments(
    client: GitHubClient, repo_slug: str, pr_number: int, *, bot_login: str | None,
) -> list[PriorDiagramComment]:
    """Read paginated issue comments and retain marked comments with proven bot authorship.
    Unresolved bot identity returns nothing without querying. Preserve API order and
    unique marker-kind order; API failures propagate.
    """
    if bot_login is None:
        return []
    prior: list[PriorDiagramComment] = []
    for comment in client.paginate(f"/repos/{repo_slug}/issues/{pr_number}/comments"):
        if not isinstance(comment, dict) or not bot_login_matches((comment.get("user") or {}).get("login"), bot_login):
            continue
        kinds = tuple(dict.fromkeys(kind for kind, _sha in parse_diagram_markers(comment.get("body") or "")))
        node_id = comment.get("node_id")
        if kinds and isinstance(node_id, str) and node_id:
            prior.append(PriorDiagramComment(node_id=node_id, kinds=kinds))
    return prior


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


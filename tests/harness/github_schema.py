"""Validate review-thread query fields against a checked-in GitHub GraphQL subset, per enclosing type."""

from __future__ import annotations

import re

# resolvedBy is valid but unused; keeping it distinguishes unused from invented fields.
SCHEMA_FIELDS: dict[str, set[str]] = {
    "PullRequestReviewThread": {"id", "isResolved", "isOutdated", "resolvedBy", "subjectType", "path", "line",
                                "originalLine", "originalStartLine", "diffSide", "startDiffSide", "comments"},
    "Comment": {"id", "databaseId", "body", "author", "isMinimized", "createdAt", "updatedAt", "url", "replyTo",
                "viewerDidAuthor"},
    "Actor": {"login"},
}
_NESTED = {"comments": "PullRequestReviewCommentConnection", "author": "Actor", "replyTo": "Comment",
           "reviewThreads": "PullRequestReviewThreadConnection"}
_NODES = {"PullRequestReviewThreadConnection": "PullRequestReviewThread",
          "PullRequestReviewCommentConnection": "Comment"}
# Routing fields are accepted in every context; __typename is never collected.
_MACHINERY = {"repository", "pullRequest", "reviewThreads", "node", "nodes", "pageInfo", "hasNextPage", "endCursor",
              "__typename"}
# An inline fragment's type, an aliased or plain field name, or a brace (arguments are removed first).
_TOKEN = re.compile(r"\.\.\.\s*on\s+(\w+)|(?:\w+\s*:\s*)?(\w+)|([{}])")
_ARGUMENTS = re.compile(r"\([^)]*\)")


def unknown_query_fields(query: str) -> set[str]:
    """Fields absent from their enclosing type's subset or the shared query machinery."""
    unknown: set[str] = set()
    stack: list[str | None] = []
    context: str | None = None
    opens: str | None = None  # the type a following ``{`` opens
    operation = False  # between ``query``/``mutation`` and its selection, names are not fields
    for fragment, name, brace in _TOKEN.findall(_ARGUMENTS.sub(" ", query)):
        if brace == "{":
            stack.append(context)
            context, operation = opens, False
        elif brace:
            context = stack.pop() if stack else None
        elif fragment or name in {"query", "mutation"}:
            opens, operation = fragment or None, not fragment
        elif not operation:
            opens = _NODES.get(context or "") if name == "nodes" else _NESTED.get(name)
            if name not in _MACHINERY | SCHEMA_FIELDS.get(context or "", set()):
                unknown.add(name)
    return unknown

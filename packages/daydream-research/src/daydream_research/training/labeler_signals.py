"""Posterior signals from captured recommendations and injected Git/GitHub fetchers.

PR merge and reply counts provide context; per-finding qualifying replies
provide semantic outcomes (applied-change signals live in ``applied_signals``).
Results are frozen dataclasses; fetcher errors propagate unless a signal
explicitly defines an unavailable-data result.
"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, Literal, cast

from daydream.review_publish.models import DAYDREAM_FOOTER_PREFIX, parse_finding_markers
from daydream_research.observation import reply_evidence_digest
from daydream_research.training.models import thaw_json
from daydream_research.training.reply_classifier import classify_reply, qualification_reason, user_str

if TYPE_CHECKING:
    from collections.abc import Callable, Mapping, Sequence


def _is_daydream_comment(comment: Mapping[str, Any]) -> bool:
    """Recognize any Daydream release by its version-stable footer prefix.

    Reviews use ordinary user accounts, so a bot-shaped login is insufficient."""
    return DAYDREAM_FOOTER_PREFIX in (comment.get("body") or "")


# Result dataclasses


@dataclass(frozen=True)
class PRMergeSignal:
    """PR merge/state context. author_login lets fork authors qualify even when
    their GitHub association is not OWNER, MEMBER, or COLLABORATOR."""

    merged: bool
    merged_at: str | None
    state: Literal["open", "closed", "merged", "unknown"] = "unknown"
    draft: bool = False
    author_login: str | None = None


@dataclass(frozen=True)
class CommentResolutionSignal:
    """PR review-comment resolution proxy.

    Attributes:
        total: Top-level bot comments on the PR.
        replied: Top-level bot comments that received at least one reply.
        unresolved: ``total - replied``.
    """

    total: int
    replied: int
    unresolved: int


PerFindingDisposition = Literal["accepted", "rejected", "ambiguous", "unanswered", "missing"]


def _reply_evidence(
    replies: list[dict[str, Any]],
    pr_author_logins: frozenset[str],
    review_author_logins: frozenset[str],
) -> list[dict[str, Any]]:
    """Persist every reply as a full evidence entry — never reduced to a count (M3)."""
    evidence = [
        {
            "reply_id": reply.get("id"),
            "author": user_str(reply, "login"),
            "author_association": reply.get("author_association", ""),
            "created_at": reply.get("created_at", ""),
            "body_sha256": hashlib.sha256(
                (reply["body"] if isinstance(reply.get("body"), str) else "").encode("utf-8")
            ).hexdigest(),
            "reason": qualification_reason(reply, pr_author_logins, review_author_logins),
            # Per-reply classifier axis (``classify_reply`` output): the field
            # harvest's ``_decisive_evidence_valid_at`` filters on, so an earlier
            # qualifying-but-ambiguous reply never moves ``valid_at`` ahead of
            # the reply that actually decided the disposition (M12).
            "classifier_label": classify_reply(reply),
        }
        for reply in replies
    ]
    return sorted(evidence, key=lambda entry: str(entry["reply_id"]))


def _reply_capture(reply: Mapping[str, Any]) -> dict[str, Any]:
    reply_id = reply.get("id")
    if type(reply_id) is not int or reply_id <= 0:
        raise ValueError("acquired reply has missing or invalid source reply ID")
    body = reply.get("body")
    text = body if isinstance(body, str) else None
    capture: dict[str, Any] = {
        "status": "available" if text is not None else "unproduced" if body is None else "unavailable",
        "source_reply_id": str(reply_id),
        "body_sha256": hashlib.sha256((text or "").encode("utf-8")).hexdigest(),
        "text": text,
        "captured_sha256": None if text is None else hashlib.sha256(text.encode("utf-8")).hexdigest(),
        "in_reply_to_id": str(reply["in_reply_to_id"]),
        **{name: reply[name] for name in ("created_at", "updated_at", "html_url") if isinstance(reply.get(name), str)},
    }
    if text is None:
        capture["reason"] = "reply_body_missing" if body is None else "reply_body_malformed"
    return capture


def _reply_captures(replies: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Retain source-bound text separately from the stable semantic projection."""
    return sorted((_reply_capture(reply) for reply in replies), key=lambda capture: capture["source_reply_id"])


def _disposition_from_evidence(evidence: list[dict[str, Any]]) -> PerFindingDisposition:
    """Count only qualifying votes, using the same classification we persist."""
    labels = {entry["classifier_label"] for entry in evidence if not entry["reason"].startswith("excluded:")}
    votes = labels & {"accepted", "rejected"}
    if len(votes) == 1:
        return cast("PerFindingDisposition", votes.pop())
    return "ambiguous" if labels else "unanswered"


@dataclass(frozen=True)
class PerFindingResolution:
    """One fingerprint's disposition and digest-pinned reply evidence.

    A missing comment has comment_id=None and disposition=missing. Surviving
    threads become accepted/rejected from agreeing qualifying votes, ambiguous
    from conflicting or nondirectional votes, or unanswered without qualifying
    authors. Evidence retains every reply's identity, timestamp, body hash,
    qualification reason, and classifier label, including excluded replies.
    reply_captures retains exact text, availability and source provenance
    separately from that semantic evidence and its digest."""

    fingerprint: str
    comment_id: int | None
    disposition: PerFindingDisposition
    evidence: Sequence[Mapping[str, Any]] = field(default_factory=list)
    evidence_digest: str = ""
    reply_captures: Sequence[Mapping[str, Any]] = field(default_factory=list)


def resolution_to_dict(r: PerFindingResolution) -> dict[str, Any]:
    """Serialize a ``PerFindingResolution`` to the canonical dict shape.

    Semantic evidence and retained reply captures are copied, never aliased.
    """

    return {
        "fingerprint": r.fingerprint,
        "comment_id": r.comment_id,
        "disposition": r.disposition,
        "evidence": [thaw_json(entry) for entry in r.evidence],
        "evidence_digest": r.evidence_digest,
        "reply_captures": [thaw_json(capture) for capture in r.reply_captures],
    }


# Signal extractors


def pr_merge_signal(
    row: dict[str, Any],
    *,
    gh_api: Callable[..., Any],
) -> PRMergeSignal:
    """Fetch merge/state context; absent PR identity returns an unmerged signal.

    Fetcher errors propagate and no request is made without both identity fields."""
    repo = row.get("pr_repo")
    number = row.get("pr_number")
    if repo is None or number is None:
        return PRMergeSignal(merged=False, merged_at=None)
    payload = gh_api(repo, f"repos/{repo}/pulls/{number}")
    user = payload.get("user") or {}
    return PRMergeSignal(
        merged=bool(payload.get("merged", False)),
        merged_at=payload.get("merged_at"),
        state=(
            "merged"
            if payload.get("merged")
            else payload.get("state")
            if payload.get("state") in ("open", "closed")
            else "unknown"
        ),
        draft=bool(payload.get("draft", False)),
        author_login=user.get("login"),
    )


@dataclass(frozen=True)
class PRCommentThreads:
    """One shared PR-comment index for aggregate and per-finding signals.

    IDs cover footer-marked top-level comments; an optional fingerprint scope
    excludes other runs' threads. Each fingerprint keeps its first comment id.
    replies_by_comment retains full reply objects for semantic classification;
    replied_ids is the subset with replies. comments keeps the unscoped fetched
    page so reviewer discovery reuses it instead of refetching."""

    top_level_daydream_ids: set[int]
    replied_ids: set[int]
    comment_id_by_fingerprint: dict[str, int]
    replies_by_comment: dict[int, list[dict[str, Any]]] = field(default_factory=dict)
    comments: list[dict[str, Any]] = field(default_factory=list)


def index_pr_review_comments(
    row: dict[str, Any],
    *,
    gh_api: Callable[..., Any],
    session_fingerprints: list[str] | None = None,
) -> PRCommentThreads | None:
    """Fetch review comments once and index Daydream threads and their replies.

    A supplied fingerprint list restricts top-level comments to matching markers;
    None indexes all Daydream threads. Missing PR identity returns None without
    fetching. Fetcher errors propagate. Pass the result to both resolution signals."""
    repo = row.get("pr_repo")
    number = row.get("pr_number")
    if repo is None or number is None:
        return None

    comments = gh_api(repo, f"repos/{repo}/pulls/{number}/comments", paginate=True)
    comment_id_by_fingerprint, top_level_daydream_ids = _daydream_threads(comments, session_fingerprints)
    # Keep full reply objects (author, association, body, timestamps): the text is classifier evidence.
    replies_by_comment: dict[int, list[dict[str, Any]]] = {}
    for comment in comments:
        if (in_reply_to := comment.get("in_reply_to_id")) in top_level_daydream_ids:
            replies_by_comment.setdefault(in_reply_to, []).append(comment)
    return PRCommentThreads(
        top_level_daydream_ids=top_level_daydream_ids,
        replied_ids=set(replies_by_comment),
        comment_id_by_fingerprint=comment_id_by_fingerprint,
        replies_by_comment=replies_by_comment,
        comments=comments,
    )


def _daydream_threads(
    comments: Sequence[Mapping[str, Any]], session_fingerprints: list[str] | None
) -> tuple[dict[str, int], set[int]]:
    """Map each in-scope marker to its first top-level Daydream comment id, and list those ids."""
    scope = set(session_fingerprints) if session_fingerprints is not None else None
    ids: set[int] = set()
    by_fingerprint: dict[str, int] = {}
    for comment in comments:
        if comment.get("in_reply_to_id") is not None or not _is_daydream_comment(comment):
            continue
        markers = parse_finding_markers(comment.get("body") or "")
        if scope is None or any(fp in scope for fp in markers):
            ids.add(comment["id"])
            for fingerprint in markers:
                by_fingerprint.setdefault(fingerprint, comment["id"])
    return by_fingerprint, ids


def comment_resolution_signal(
    row: dict[str, Any],
    *,
    gh_api: Callable[..., Any],
    threads: PRCommentThreads | None = None,
) -> CommentResolutionSignal:
    """Count Daydream threads with any reply, preserving the index's fingerprint scope.

    Reply presence is context, not acceptance. Reuse supplied threads or fetch
    once; a row without a PR returns (0, 0, 0). Harvest supplies a scoped index
    so other runs cannot inflate its counts."""
    if threads is None:
        threads = index_pr_review_comments(row, gh_api=gh_api)
    if threads is None:
        return CommentResolutionSignal(total=0, replied=0, unresolved=0)
    total = len(threads.top_level_daydream_ids)
    replied = len(threads.replied_ids)
    return CommentResolutionSignal(total=total, replied=replied, unresolved=total - replied)


def per_finding_resolution_signal(
    row: dict[str, Any],
    *,
    recorded_fingerprints: list[str],
    gh_api: Callable[..., Any] | None,
    threads: PRCommentThreads | None = None,
    pr_author_logins: frozenset[str] = frozenset(),
    review_author_logins: frozenset[str] = frozenset(),
) -> list[PerFindingResolution]:
    """Resolve recorded fingerprints in order against live comment markers.

    Qualifying decisive votes agree to accepted/rejected; conflicting or
    nondirectional votes yield ambiguous; no qualifying reply yields unanswered.
    Deleted, edited-away, or never-posted comments yield missing, never rejected.
    Persist every reply and its qualification reason, including PR/review-author
    gates. Reuse supplied threads or require gh_api; a row without a PR returns []."""
    if threads is None:
        if gh_api is None:
            raise ValueError("per_finding_resolution_signal needs gh_api when threads is not supplied")
        threads = index_pr_review_comments(row, gh_api=gh_api)
    if threads is None:
        return []

    resolutions: list[PerFindingResolution] = []
    for fingerprint in recorded_fingerprints:
        comment_id = threads.comment_id_by_fingerprint.get(fingerprint)
        replies = threads.replies_by_comment.get(comment_id, []) if comment_id is not None else []
        evidence = _reply_evidence(replies, pr_author_logins, review_author_logins)
        resolutions.append(
            PerFindingResolution(
                fingerprint=fingerprint,
                comment_id=comment_id,
                disposition="missing" if comment_id is None else _disposition_from_evidence(evidence),
                evidence=evidence,
                evidence_digest=reply_evidence_digest(evidence),
                reply_captures=_reply_captures(replies),
            )
        )
    return resolutions


def pr_link_signal(
    row: dict[str, Any],
    *,
    gh_api: Callable[..., Any],
) -> tuple[int, str] | None:
    """Find the first PR whose head exactly matches the archived head_sha.

    SHA matching avoids reused branch names. Return (number, head repo), falling
    back to the archived repo slug; missing identity or no match returns None.
    Fetcher errors propagate."""
    repo_slug = row.get("repo_slug")
    head_sha = row.get("head_sha")
    if not repo_slug or not head_sha:
        return None

    pulls = gh_api(repo_slug, f"repos/{repo_slug}/commits/{head_sha}/pulls", paginate=True)
    for pr in pulls:
        if pr.get("head", {}).get("sha") == head_sha:
            pr_number = pr.get("number")
            if pr_number is None:
                continue
            pr_repo = pr.get("head", {}).get("repo", {}).get("full_name") or repo_slug
            return int(pr_number), pr_repo
    return None


def reviewer_logins_signal(
    row: dict[str, Any],
    *,
    gh_api: Callable[..., Any],
    comments: Sequence[Mapping[str, Any]],
) -> list[str]:
    """Return sorted human reviewers and authors replying to Daydream threads.

    Union formal-review authors with reply authors from the already-fetched
    review comments; exclude bot logins and anyone who authored a Daydream-footer
    comment. merged_by does not qualify. Missing PR identity returns []; GitHub
    failures propagate."""
    repo = row.get("pr_repo")
    number = row.get("pr_number")
    if repo is None or number is None:
        return []

    # (a) Authors of PR reviews.
    reviews = gh_api(repo, f"repos/{repo}/pulls/{number}/reviews", paginate=True)
    logins = {user_str(review, "login") for review in reviews}
    # (b) Authors of replies to daydream's footer-marked top-level comments.
    daydream = [c for c in comments if c.get("in_reply_to_id") is None and _is_daydream_comment(c)]
    daydream_ids = {comment["id"] for comment in daydream}
    logins.update(user_str(c, "login") for c in comments if c.get("in_reply_to_id") in daydream_ids)
    # Exclude blanks, bots and any login that authored a daydream-footer comment.
    excluded = {user_str(comment, "login") for comment in daydream}
    humans = {name for name in logins if name and not name.endswith("[bot]") and name not in excluded}
    return sorted(humans)

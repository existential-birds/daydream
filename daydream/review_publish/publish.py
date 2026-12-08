"""Render and submit one GitHub review: comment bodies, approval gate, notices and the write.

``publish_review`` is the one submission path. A live review places its findings in
this checkout first (``publish_sealed_review``); a findings artifact arrives placed and
is reconciled against prior bot comments (``findings.publish_findings_artifact``).
"""

from __future__ import annotations

import logging
import os
import re
from collections import Counter
from dataclasses import dataclass, field, replace
from functools import partial
from typing import TYPE_CHECKING

from daydream.bot_identity import bot_login_matches
from daydream.git.github import GHReviewResponse, GitHubClient
from daydream.git.models import GitError, GitHubAuth
from daydream.review_publish import placement as _lookup
from daydream.review_publish.models import (
    DAYDREAM_FOOTER,
    DAYDREAM_FOOTER_PREFIX,
    FileComment,
    FindingPlacement,
    InlineComment,
    NoPullRequest,
    NothingToPost,
    PostedReview,
    PRInfo,
    PublishFailed,
    PublishResult,
    ReviewEvent,
    ReviewFinding,
    SummaryOnly,
    finding_marker,
    placed_body,
)
from daydream.review_publish.placement import place_findings, pr_diff
from daydream.review_reporting import render_github_review_context
from daydream.run_context import resolve_run_context
from daydream.severity import Severity
from daydream.ui import print_error, print_info, print_success, print_warning

if TYPE_CHECKING:
    from collections.abc import Callable
    from pathlib import Path

    from rich.console import Console

    from daydream.git.repo import GitRepo

_logger = logging.getLogger(__name__)
_REVIEWED_COMMIT = "- **Reviewed commit:**"
_SEVERITY_EMOJI = {"high": "⚠️", "medium": "🔵", "low": "💡"}
_UNFINISHED_NOTICE = re.compile(
    r"^⚠️ \*\*Review (?:incomplete|failed|completeness unavailable)\.\*\*", re.MULTILINE)


# --- rendering ---------------------------------------------------------------------------


@dataclass(frozen=True)
class FindingRenderContext:
    """Where the finding renders: ``inline``, ``file_level`` or ``summary``."""

    placement: str


@dataclass(frozen=True)
class SummaryFinding:
    """A body-only finding and its host-rendered block, which already carries its marker."""

    finding: ReviewFinding
    body_block: str


@dataclass(frozen=True)
class SummaryContext:
    """Summary-renderer input with optional host-grounded diagram blocks."""

    findings: tuple[SummaryFinding, ...]
    review_info: str
    diagrams: str | None = None


def default_render_finding(finding: ReviewFinding, ctx: FindingRenderContext) -> str:
    """The finding's human block; the host adds identity markers and the footer."""
    emoji = _SEVERITY_EMOJI.get(finding.severity or "", "")
    bold = ctx.placement != "inline" or bool(finding.title)
    header = f"{emoji + ' ' if emoji else ''}**{finding.title}**" if bold else ""
    tags = " · ".join(bit for bit in (finding.severity and f"severity: `{finding.severity}`",
                                      finding.confidence and f"confidence: `{finding.confidence}`") if bit)
    header = f"{header} | {tags}" if header and tags else header or tags
    if ctx.placement == "summary":
        return header + (f"\n\n{finding.body}\n" if finding.body else "")
    return "\n\n".join(part for part in (header, finding.body) if part)


def default_render_summary(ctx: SummaryContext) -> str:
    """Body-only findings grouped by file, diagrams, then run details."""
    grouped: dict[str, list[str]] = {}
    for entry in ctx.findings:
        grouped.setdefault(entry.finding.path, []).append(entry.body_block)
    section = "\n".join(["<details>", f"<summary>Additional findings ({len(ctx.findings)})</summary>",
                         *(f"\n#### `{path}` ({len(blocks)})\n\n" + "\n\n---\n\n".join(blocks)
                           for path, blocks in grouped.items()), "\n</details>"]) if ctx.findings else ""
    return "\n\n".join(part for part in (section, ctx.diagrams, ctx.review_info) if part)


@dataclass(frozen=True)
class ReviewRenderers:
    """Comment renderers; a failing or empty custom renderer falls back to the built-in one."""

    finding: Callable[[ReviewFinding, FindingRenderContext], str] = default_render_finding
    summary: Callable[[SummaryContext], str] = default_render_summary

    def _safe(self, render: Callable[[], object], fallback: Callable[[], str], label: str) -> str:
        try:
            result = render()
        except Exception as exc:  # noqa: BLE001 - any custom renderer error degrades to the default
            _logger.warning("%s renderer failed (%s); using default", label, exc)
            return fallback()
        if not isinstance(result, str) or not result:
            _logger.warning("%s renderer failed (returned %r); using default", label, result)
            return fallback()
        return result

    def render_finding(self, placement: FindingPlacement, kind: str) -> str:
        finding = placement.finding.model_copy(update={"body": placed_body(placement)})
        ctx = FindingRenderContext(kind)
        label = "builtin 'finding'" if self.finding is default_render_finding else "custom 'finding'"
        return self._safe(lambda: self.finding(finding, ctx), lambda: default_render_finding(finding, ctx), label)

    def comment_body(self, placement: FindingPlacement) -> str:
        """A thread body with the host-owned footer and finding marker."""
        kind = "inline" if isinstance(placement, InlineComment) else "file_level"
        rendered = self.render_finding(placement, kind)
        return f"{rendered}\n\n{DAYDREAM_FOOTER}\n\n{finding_marker(placement.finding.fingerprint)}".strip()

    def summary_body(self, ctx: SummaryContext) -> str:
        return self._safe(lambda: self.summary(ctx), lambda: default_render_summary(ctx), "custom 'summary'")


DEFAULT_RENDERERS = ReviewRenderers()


def run_renderers() -> ReviewRenderers:
    """The run's renderer selection (``Hooks.comment_renderer``), captured before payload assembly."""
    return resolve_run_context().hooks.comment_renderer or DEFAULT_RENDERERS


@dataclass(frozen=True)
class ReviewSubmission:
    """One authorized review: its target, placed new findings and host-owned context."""

    pr: PRInfo
    placements: tuple[FindingPlacement, ...]
    run_info: str
    renderers: ReviewRenderers = DEFAULT_RENDERERS
    approve: bool = False
    diagram_blocks: str | None = None
    review_warnings: tuple[str, ...] = ()
    review_summary: str | None = None


def review_body(submission: ReviewSubmission, placements: tuple[FindingPlacement, ...]) -> str:
    """The final review body: count, outcome notice, reviewed commit, summary and footer."""
    pr = submission.pr
    rollups = []
    for name, order in (("severity", tuple(Severity)), ("confidence", ("HIGH", "MEDIUM", "LOW"))):
        counts = Counter(getattr(placement.finding, name) for placement in placements)
        if labels := [f"{counts[key]} {key}" for key in order if counts[key]]:
            rollups.append(f"- **{name.title()}:** " + ", ".join(labels))
    # Only validated PR identity may name the reviewed commit; strip any the run info forged.
    info = "\n".join(line for line in submission.run_info.splitlines()
                     if not line.lstrip().startswith(_REVIEWED_COMMIT))
    info = f"{info}\n\n" + "\n".join(rollups) if rollups else info
    summary = submission.renderers.summary_body(SummaryContext(
        findings=tuple(SummaryFinding(placement.finding, submission.renderers.render_finding(placement, "summary")
                                      + f"\n{finding_marker(placement.finding.fingerprint)}")
                       for placement in placements if isinstance(placement, SummaryOnly)),
        review_info=f"<details>\n<summary>Run details</summary>\n\n{info}\n\n</details>",
        diagrams=submission.diagram_blocks or None))
    notice = submission.review_summary or (
        render_github_review_context(None, review_warnings=submission.review_warnings)
        if submission.review_warnings else "")
    commit = (f"{_REVIEWED_COMMIT} [`{pr.head_sha[:7]}`]"
              f"(https://github.com/{pr.head_repo or pr.slug}/commit/{pr.head_sha})")
    return "\n\n".join(part for part in (f"Actionable comments posted: {len(placements)}", notice, commit,
                                         summary, DAYDREAM_FOOTER) if part)


def submit_review(client: GitHubClient, submission: ReviewSubmission) -> PublishResult:
    """Post file threads in order, fold any that fail into the body, then post one final review."""
    pr, kept, folded = submission.pr, list[FindingPlacement](), list[FindingPlacement]()
    for placement in submission.placements:
        if isinstance(placement, FileComment):
            try:
                client.post(f"/repos/{pr.slug}/pulls/{pr.number}/comments", {
                    "commit_id": pr.head_sha, "path": placement.finding.path, "subject_type": "file",
                    "body": submission.renderers.comment_body(placement)})
            except GitError:
                folded.append(SummaryOnly(finding=placement.finding))
                continue
        kept.append(placement)
    placements = [*kept, *folded]  # a thread that failed folds in after the body-only findings
    body = review_body(submission, tuple(placements))
    comments = [{"path": placement.finding.path, "line": placement.posted_line, "side": "RIGHT",
                 "body": submission.renderers.comment_body(placement)}
                for placement in placements if isinstance(placement, InlineComment)]
    event = ReviewEvent.APPROVE if submission.approve else ReviewEvent.COMMENT
    try:
        response = GHReviewResponse.model_validate(client.post(
            f"/repos/{pr.slug}/pulls/{pr.number}/reviews",
            {"event": event.value, "commit_id": pr.head_sha, "body": body, "comments": comments}))
    except (GitError, ValueError):
        posted = sum(isinstance(placement, FileComment) for placement in placements)
        already = f" {posted} file-level comment(s) were already posted." if posted else ""
        return PublishFailed(reason=f"Could not confirm the PR review was posted.{already} "
                                    "(GitHub review submission failed)")
    if not response.html_url:
        return PublishFailed(reason="Could not confirm the PR review was posted.")
    return PostedReview(review_url=response.html_url, folded=len(folded))


def superseding_notice(client: GitHubClient, pr: PRInfo, *, author: str, console: Console) -> str | None:
    """A notice that this complete, findings-free review supersedes the author's newest unfinished notice.

    Only Daydream-footed reviews by ``author`` on the head or an ancestor count; lookup failures
    warn and supersede nothing.
    """
    if author == "unknown":
        print_warning(console, "Posting identity is unknown; earlier unfinished review notices were not checked.")
        return None
    try:
        reviews = [GHReviewResponse.model_validate(row)
                   for row in client.paginate(f"/repos/{pr.slug}/pulls/{pr.number}/reviews")]
    except (GitError, ValueError) as exc:
        print_warning(console, f"Could not check earlier review notices; an unfinished notice may remain ({exc}).")
        return None
    for review in sorted(reviews, key=lambda item: item.id, reverse=True):
        body, commit = review.body or "", review.commit_id
        if (commit is None or DAYDREAM_FOOTER_PREFIX not in body
                or not bot_login_matches(review.user.login if review.user else None, author)):
            continue
        if commit == pr.head_sha or _github_ancestor(client, pr, commit):
            if not _UNFINISHED_NOTICE.search(body):
                return None
            return (f"✅ **Review complete.** No findings in the complete review of `{pr.head_sha[:7]}`; "
                    f"this supersedes the earlier unfinished review notice for `{commit[:7]}`.")
    return None


def _github_ancestor(client: GitHubClient, pr: PRInfo, commit: str) -> bool:
    """Ask GitHub, since a posting run may have no checkout; unknown commits are not ancestors."""
    try:
        comparison = client.get(f"/repos/{pr.slug}/compare/{commit}...{pr.head_sha}")
    except GitError:
        return False
    return isinstance(comparison, dict) and comparison.get("status") == "ahead"


@dataclass(frozen=True)
class PublishPolicy:
    """Who may be superseded, whether to ask first, and an optional pre-write target check."""

    author: str | None = None
    complete: bool = True
    has_findings: bool = False
    confirm: Callable[[str], bool] | None = None
    revalidate: Callable[[], None] | None = field(default=None, repr=False)


def publish_review(client: GitHubClient, submission: ReviewSubmission, policy: PublishPolicy, *,
                   console: Console) -> PublishResult:
    """Gate, optionally confirm, revalidate and submit one review; report the outcome on ``console``."""
    pr = submission.pr
    if not (submission.placements or submission.approve or submission.diagram_blocks
            or submission.review_warnings or submission.review_summary):
        notice = (superseding_notice(client, pr, author=policy.author, console=console)
                  if policy.author is not None and policy.complete and not policy.has_findings else None)
        if notice is None:
            print_info(console, f"No new findings to post on PR #{pr.number}.")
            return NothingToPost()
        submission = replace(submission, review_summary=notice)
    kinds = Counter(placement.kind for placement in submission.placements)
    print_info(console, f"PR #{pr.number}: {kinds['inline']} inline, {kinds['file']} file-level, "
                        f"{kinds['body']} folded into body" + (" — will post event: APPROVE"
                                                                if submission.approve else ""))
    if policy.confirm is not None and not policy.confirm(
            "Post an APPROVE review for this clean PR? [y/N]" if submission.approve
            else "Post these as a PR review? [y/N]"):
        print_info(console, "Skipped posting to PR.")
        return NothingToPost()
    try:
        if policy.revalidate is not None:
            policy.revalidate()
    except GitError as exc:
        print_error(console, "PR Target Changed", str(exc))
        return PublishFailed(reason=str(exc))
    result = submit_review(client, submission)
    _report(result, console)
    return result


def _report(result: PublishResult, console: Console) -> None:
    match result:
        case PostedReview(folded=folded):
            if folded:
                print_warning(console, f"{folded} file-level comment(s) could not be confirmed as posted; "
                                       "folded into the review body.")
            print_success(console, f"Posted review: {result.review_url}")
        case PublishFailed(reason=reason):
            print_error(console, "PR Review Unconfirmed", reason)
        case _:
            pass


def bot_login(explicit: str | None, console: Console) -> str | None:
    """Explicit login over ``$DAYDREAM_BOT_HANDLE``; unresolved identity degrades dedup, never suppresses."""
    login = explicit or os.environ.get("DAYDREAM_BOT_HANDLE") or None
    if login is None:
        print_warning(console, "BOT_LOGIN_UNRESOLVED: no --bot-login and $DAYDREAM_BOT_HANDLE is unset; "
                               "prior-finding dedup is degraded (GraphQL still protected by viewerDidAuthor; "
                               "REST dedup unavailable) — may double-post, will never suppress.")
    return login


@dataclass(frozen=True)
class SealedReview:
    """What a sealed live review publishes, before placement."""

    findings: tuple[ReviewFinding, ...]
    run_info: str
    renderers: ReviewRenderers = DEFAULT_RENDERERS
    complete: bool = True
    findings_readable: bool = True
    approve_on_clean: bool = False
    diagram_blocks: str | None = None
    review_warnings: tuple[str, ...] = ()
    review_summary: str | None = None


@dataclass(frozen=True)
class LiveTarget:
    """Where a live review posts: a pinned PR (with its captured diff), an explicit number, or the branch's PR.

    ``git`` holds the reviewed objects; ``publication_dir`` is the checkout PR lookups run in.
    """

    git: GitRepo
    publication_dir: Path
    pr_number: int | None = None
    pinned: PRInfo | None = None
    snapshot_diff: str | None = None
    interactive: bool = True


def validate_pinned(target: LiveTarget, client: GitHubClient) -> None:
    """Recheck the captured PR's identity and base tip without replacing the reviewed identity."""
    captured = target.pinned
    assert captured is not None
    current = _lookup.find_pr_by_number(target.publication_dir, captured.number, client=client)
    fields = ("number", "owner", "repo", "head_sha", "base_ref", "head_ref", "head_repo")
    if current is None or any(getattr(current, key) != getattr(captured, key) for key in fields):
        raise GitError("The target PR changed after capture; rerun the committed review before posting.")
    if captured.pr_base_sha is None or current.pr_base_sha != captured.pr_base_sha:
        raise GitError("The target PR base changed or is unavailable; rerun the committed review before posting.")


def _resolve_live(target: LiveTarget, client: GitHubClient, console: Console) -> PRInfo | None:
    if target.pinned is not None:
        if target.snapshot_diff is None:
            raise GitError("Pinned committed publication requires its captured diff.")
        validate_pinned(target, client)
        return target.pinned
    if target.pr_number is not None:
        pr = _lookup.find_pr_by_number(target.publication_dir, target.pr_number, client=client)
        missing = f"PR #{target.pr_number} not found"
    else:
        pr = _lookup.find_open_pr(target.publication_dir, client=client)
        missing = "No open PR found for the current branch"
    if pr is None:
        print_warning(console, f"{missing}; skipping PR post.")
    return pr


def publish_sealed_review(review: SealedReview, target: LiveTarget, *, auth: GitHubAuth | None,
                          console: Console) -> PublishResult:
    """Place a sealed review's findings in this checkout and publish it.

    Unusable findings never post; a failed review with an outcome posts it findings-free.
    """
    findings = review.findings
    if not review.findings_readable:
        if review.complete or not review.review_summary:
            print_warning(console, "Merged items are unusable; skipping PR post.")
            return NothingToPost()
        print_warning(console, "Merged items are unusable; posting the review outcome without findings.")
        findings = ()
    client = GitHubClient(auth)
    try:
        pr = _resolve_live(target, client, console)
    except GitError as exc:
        print_error(console, "PR Lookup Failed", str(exc))
        return PublishFailed(reason=str(exc))
    if pr is None:
        return NoPullRequest()
    git = target.git
    diff = target.snapshot_diff if target.snapshot_diff is not None else pr_diff(git, pr, client=client)
    submission = ReviewSubmission(
        pr=pr, placements=place_findings(git, pr.head_sha, findings, diff=diff), run_info=review.run_info,
        renderers=review.renderers, diagram_blocks=review.diagram_blocks, review_warnings=review.review_warnings,
        review_summary=review.review_summary,
        approve=review.approve_on_clean and review.complete and not review.review_warnings
        and not any(finding.blocks_approval for finding in findings))
    policy = PublishPolicy(
        author=resolve_run_context().github_identity.login if target.pinned is not None else None,
        complete=review.complete, has_findings=bool(findings),
        confirm=partial(_confirm, console) if target.interactive else None,
        revalidate=partial(validate_pinned, target, client) if target.pinned is not None else None)
    return publish_review(client, submission, policy, console=console)


def _confirm(console: Console, question: str) -> bool:
    return resolve_run_context().confirm(question, safe_default=False, default="n", console=console)

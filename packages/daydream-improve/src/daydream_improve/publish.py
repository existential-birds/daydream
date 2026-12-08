"""Idempotent GitHub issue publication of validated local plans.

The plan Markdown is copied verbatim behind stable package and member markers stored in GitHub,
so reconciliation needs no local state (fresh CI checkouts included). It never creates branches,
commits or pushes. Any partial overlap with an existing issue fails closed.
"""

from __future__ import annotations

import re
from typing import TYPE_CHECKING, Any

from daydream.agent import console
from daydream.evidence.models import DaydreamPhase
from daydream.git.github import GHIssue, GitHubClient, create_issue, list_issues, repository_from_git
from daydream.git.models import GitError, RepoId
from daydream.redaction import redact_text
from daydream.ui import print_error, print_success, print_warning

if TYPE_CHECKING:
    from collections.abc import Sequence
    from pathlib import Path

    from daydream.git.models import GitHubAuth
    from daydream_improve.outcomes import PlanAttemptResult, PlanEntry
    from daydream_improve.state import ImproveState

_IDENTITY = re.compile(r"[A-Za-z0-9][A-Za-z0-9._:-]{0,127}")


class ImprovePublishError(RuntimeError):
    """A plan cannot be published without risking a duplicate or overlapping issue."""


def markers(package_id: str, member_ids: Sequence[str]) -> tuple[str, list[str]]:
    """Injection-safe package and member markers."""
    for value in (package_id, *member_ids):
        if _IDENTITY.fullmatch(value) is None:
            raise ImprovePublishError("issue identities may contain only letters, numbers, '.', '_', ':' or '-'")
    return (f"<!-- daydream-improve: package={package_id} -->",
            [f"<!-- daydream-improve-member: id={member} -->" for member in dict.fromkeys(member_ids)])


class IssuePublisher:
    """One repository's issues, loaded once (a fail-closed preflight) and reconciled across plans."""

    def __init__(self, client: GitHubClient, repository: RepoId, issues: list[GHIssue]) -> None:
        self.client, self.repository, self.issues = client, repository, issues

    @classmethod
    def connect(cls, repo: Path, *, slug: str | None, auth: GitHubAuth | None) -> IssuePublisher:
        try:
            repository = RepoId.parse(slug) if slug is not None else repository_from_git(repo)
        except GitError:
            repository = None
        if repository is None:
            raise ImprovePublishError("Cannot resolve the GitHub repository for this checkout")
        client = GitHubClient(auth)
        try:
            return cls(client, repository, list_issues(client, repository, state="all"))
        except GitError as exc:
            raise ImprovePublishError("Cannot safely reconcile existing Improve issues; none were created") from exc

    def _existing(self, package: str, members: list[str]) -> GHIssue | None:
        """The one issue covering this package exactly; any other overlap is refused."""
        exact = {issue.html_url: issue for issue in self.issues
                 if package in issue.body or (members and all(marker in issue.body for marker in members))}
        related = {issue.html_url for issue in self.issues if any(marker in issue.body for marker in members)}
        if len(exact) > 1 or related - exact.keys():
            urls = ", ".join(sorted({*exact, *related}))
            raise ImprovePublishError(f"GitHub issues overlap this Improve work package only partially: {urls}")
        return next(iter(exact.values()), None)

    def publish(self, *, package_id: str, member_ids: Sequence[str], title: str, plan: Path) -> tuple[str, str]:
        """``(disposition, url)``; a failed create is reconciled before the error reaches a retrying caller."""
        package, members = markers(package_id, member_ids)
        try:
            text = plan.read_text(encoding="utf-8")
        except (OSError, ValueError) as exc:  # an undecodable plan is unreadable too
            raise ImprovePublishError(f"Cannot read Improve plan {plan.name}: {exc}") from exc
        if (existing := self._existing(package, members)) is not None:
            return "existing", existing.html_url
        try:
            created = create_issue(self.client, self.repository, title=title,
                                   body="\n".join([package, *members]) + f"\n\n{text}")
        except GitError as create_error:
            try:
                self.issues = list_issues(self.client, self.repository, state="all")
            except GitError as lookup_error:
                raise ImprovePublishError(f"Issue creation failed and could not be reconciled: {create_error}; "
                                          f"lookup error: {lookup_error}") from create_error
            if (existing := self._existing(package, members)) is None:
                raise ImprovePublishError(f"Issue creation failed: {create_error}") from create_error
            return "reconciled", existing.html_url
        self.issues.append(created)
        return "created", created.html_url


def _candidates(state: ImproveState, publication: dict[str, Any]) -> list[tuple[dict[str, Any], Path]]:
    """Plans with a validated local file; every other selected package is a recorded local failure."""
    entries = {entry.number: entry for entry in state.result.index.plans}
    candidates = []
    for attempt in state.result.attempts:
        identity = _identity(attempt, entries.get(attempt.number) if attempt.number is not None else None)
        path = None if attempt.status == "blocked" else attempt.path
        if path is not None and (state.plans_dir / path).is_file():
            candidates.append(({**identity, "plan_path": path}, state.plans_dir / path))
        else:
            stage = "plan-write" if attempt.status == "blocked" else "local-plan"
            publication["failed"].append({**identity, "plan_path": path, "stage": stage,
                                          "error": "No validated local plan file exists for this package."})
    return candidates


def _identity(attempt: PlanAttemptResult, entry: PlanEntry | None) -> dict[str, Any]:
    """The indexed package identity, else the attempted finding's."""
    if entry is None:
        return {"package_id": attempt.finding.id, "member_ids": attempt.finding.member_ids,
                "title": attempt.finding.title}
    return {"package_id": entry.package_id, "member_ids": entry.member_ids, "title": entry.title}


def _save(state: ImproveState, publication: dict[str, Any]) -> None:
    failed, published = bool(publication["failed"]), bool(publication["published"])
    publication["status"] = ("disabled" if not publication["enabled"] else "partial" if failed and published
                             else "failed" if failed else "complete")
    state.write("published-issues.json", publication, phase=DaydreamPhase.PLAN_WRITE)


async def step_publish(state: ImproveState) -> None:
    """Copy each validated local plan into one idempotent issue; failures exit 1, or 2 when some published."""
    session = state.session
    publication: dict[str, Any] = {"enabled": state.publish_issues, "repository": session.target.repo,
                                   "published": [], "failed": []}
    state.result.publication = publication
    candidates = _candidates(state, publication) if state.publish_issues else []
    try:
        publisher = IssuePublisher.connect(session.work.repo, slug=session.target.repo,
                                           auth=session.github.auth) if candidates else None
    except ImprovePublishError as exc:
        error = redact_text(str(exc))
        publication["failed"] += [{**identity, "stage": "github", "error": error} for identity, _ in candidates]
        print_error(console, "Improve issue publishing failed", error)
        candidates, publisher = [], None
    for identity, plan in candidates:
        assert publisher is not None  # connected whenever there are candidates
        publication["repository"] = publisher.repository.slug
        try:
            disposition, url = publisher.publish(package_id=identity["package_id"], member_ids=identity["member_ids"],
                                                 title=identity["title"], plan=plan)
        except ImprovePublishError as exc:
            publication["failed"].append({**identity, "stage": "github", "error": redact_text(str(exc))})
            print_warning(console, f"Issue publishing failed for {identity['title']}: {redact_text(str(exc))}")
        else:
            publication["published"].append({**identity, "disposition": disposition, "issue_url": url})
            print_success(console, f"Issue {disposition} for {identity['title']}: {url}")
        _save(state, publication)
    _save(state, publication)
    if publication["failed"]:
        state.exit_code = max(state.exit_code, 2 if publication["published"] else 1)

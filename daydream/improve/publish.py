"""Idempotent GitHub issue publication for locally written Improve plans.

The local plan remains the plan writer's validated output. Publication copies
that Markdown verbatim into an issue body; it never creates branches, commits,
or pushes. A stable marker stored in GitHub makes reconciliation independent of
local ``daydream_plans`` state, which is important for fresh CI checkouts.
"""

from __future__ import annotations

import re
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

from daydream.git.github import GHIssue, GitHubClient, create_issue, list_issues, repository_from_git
from daydream.git.models import GitError, GitHubAuth, RepoId

PublicationDisposition = Literal["created", "existing", "reconciled"]
_PACKAGE_ID_RE = re.compile(r"[A-Za-z0-9][A-Za-z0-9._:-]{0,127}")
_MEMBER_ALIAS_MARKER_PREFIX = "<!-- daydream-improve-member: alias="
_MEMBER_FINGERPRINT_MARKER_PREFIX = "<!-- daydream-improve-member: fingerprint="


class ImprovePublishError(RuntimeError):
    """Raised when an Improve plan cannot be published without duplication risk."""


@dataclass(frozen=True)
class PublishResult:
    """Outcome of publishing one locally written plan."""

    disposition: PublicationDisposition
    issue_url: str


def _validated_marker(value: str, label: str, prefix: str, suffix: str) -> str:
    """Validate one injection-prone identifier and wrap it in its marker."""
    if _PACKAGE_ID_RE.fullmatch(value) is None:
        raise ValueError(
            f"{label} must contain only letters, numbers, '.', '_', ':', or '-'"
        )
    return f"{prefix}{value}{suffix}"


def package_marker(package_id: str) -> str:
    """Return the stable, injection-safe issue marker for a work package."""
    return _validated_marker(
        package_id, "package_id", "<!-- daydream-improve: package=", " -->"
    )


def member_marker(member_alias: str) -> str:
    """Return an injection-safe marker for one stable package member alias."""
    return _validated_marker(
        member_alias, "member_alias", _MEMBER_ALIAS_MARKER_PREFIX, " -->"
    )


def member_fingerprint_marker(fingerprint: str) -> str:
    """Return an injection-safe marker for one audit-time member identity."""
    return _validated_marker(
        fingerprint,
        "member fingerprint",
        _MEMBER_FINGERPRINT_MARKER_PREFIX,
        " -->",
    )


def _distinct_markers(
    values: Sequence[str], marker: Callable[[str], str]
) -> tuple[str, ...]:
    """Map ``marker`` over ``values``, preserving first-occurrence order."""
    return tuple(marker(value) for value in dict.fromkeys(values))


def issue_body(
    package_id: str,
    plan_markdown: str,
    *,
    member_aliases: Sequence[str],
    member_fingerprints: Sequence[str] = (),
) -> str:
    """Prefix a complete plan with its durable GitHub reconciliation marker."""
    if not plan_markdown.strip():
        raise ValueError("plan Markdown must not be empty")
    markers = (
        package_marker(package_id),
        *_distinct_markers(member_aliases, member_marker),
        *_distinct_markers(member_fingerprints, member_fingerprint_marker),
    )
    return f"{'\n'.join(markers)}\n\n{plan_markdown}"


def _repository(repo: Path, explicit: str | None) -> RepoId:
    if explicit is not None:
        parsed = RepoId.parse(explicit)
        if parsed is None:
            raise ImprovePublishError(f"Invalid GitHub repository slug {explicit!r}; expected owner/repo")
        return parsed
    try:
        inferred = repository_from_git(repo)
    except GitError as exc:
        raise ImprovePublishError("Cannot infer the GitHub repository from this checkout") from exc
    if inferred is None:
        raise ImprovePublishError("Cannot infer the GitHub repository from this checkout")
    return inferred


class IssuePublisher:
    """Publish plans to one repository with strict cross-run reconciliation.

    Construct with :meth:`connect` once per Improve run. The initial issue
    lookup doubles as a fail-closed preflight and is cached across all plans.
    """

    def __init__(self, client: GitHubClient, repository: RepoId, issues: list[GHIssue]) -> None:
        self._client = client
        self.repository = repository
        self._issues = issues

    @property
    def repo_slug(self) -> str:
        return self.repository.slug

    @classmethod
    def connect(cls, repo: Path, *, repo_slug: str | None = None, auth: GitHubAuth | None = None) -> IssuePublisher:
        """Resolve the repository and load open and closed issues strictly."""
        resolved = _repository(repo, repo_slug)
        client = GitHubClient(auth)
        try:
            issues = list_issues(client, resolved, state="all")
        except GitError as exc:
            raise ImprovePublishError(
                "Cannot safely reconcile existing Improve issues; no issues were created"
            ) from exc
        return cls(client, resolved, issues)

    def _matches(self, marker: str) -> list[GHIssue]:
        return [issue for issue in self._issues if marker in issue.body]

    def _existing(
        self,
        package: str,
        required_members: tuple[str, ...],
        related_members: tuple[str, ...],
    ) -> GHIssue | None:
        """Resolve one issue only when it covers the complete current package.

        Member aliases let a fresh checkout recognize a package whose wording
        or grouping changed. Any partial overlap fails closed: reusing that
        issue would lose new work, while creating another would give the user
        overlapping issues.
        """
        package_matches = self._matches(package)
        related: list[GHIssue] = []
        full_member_matches: list[GHIssue] = []
        if related_members:
            for issue in self._issues:
                body = issue.body
                if any(marker in body for marker in related_members):
                    related.append(issue)
                if required_members and all(
                    marker in body for marker in required_members
                ):
                    full_member_matches.append(issue)

        candidates = {issue.html_url: issue for issue in [*package_matches, *full_member_matches]}
        related_keys = {issue.html_url for issue in related}
        if len(candidates) > 1 or (
            candidates and related_keys - set(candidates)
        ):
            urls = ", ".join(dict.fromkeys(issue.html_url for issue in [*candidates.values(), *related]))
            raise ImprovePublishError(
                "Multiple GitHub issues overlap the same Improve work package: "
                f"{urls}"
            )

        if package_matches:
            existing = package_matches[0]
            body = existing.body
            has_member_metadata = (
                _MEMBER_ALIAS_MARKER_PREFIX in body
                or _MEMBER_FINGERPRINT_MARKER_PREFIX in body
            )
            if required_members and has_member_metadata and not all(
                marker in body for marker in required_members
            ):
                raise ImprovePublishError(
                    "An existing GitHub issue only partially covers this Improve "
                    "work package; refusing to publish stale or overlapping plan text"
                )
            return existing
        if full_member_matches:
            return full_member_matches[0]
        if related:
            raise ImprovePublishError(
                "An existing GitHub issue only partially covers this Improve work "
                "package; refusing to create an overlapping issue"
            )
        return None

    def _refresh_after_failed_create(self, create_error: GitError) -> None:
        try:
            self._issues = list_issues(self._client, self.repository, state="all")
        except GitError as lookup_error:
            raise ImprovePublishError(
                "GitHub issue creation failed and its outcome could not be reconciled; "
                f"creation error: {create_error}; lookup error: {lookup_error}"
            ) from create_error

    def publish(
        self,
        *,
        package_id: str,
        title: str,
        plan_path: Path,
        member_aliases: Sequence[str] = (),
        member_fingerprints: Sequence[str] = (),
    ) -> PublishResult:
        """Copy one validated local plan into an idempotent GitHub issue.

        A failed create may have reached GitHub even when the client saw an
        error. The issue set is therefore refreshed before the error is exposed
        to a caller that might retry.
        """
        try:
            plan_markdown = plan_path.read_text(encoding="utf-8")
        except OSError as exc:
            raise ImprovePublishError(f"Cannot read Improve plan {plan_path}: {exc}") from exc
        try:
            body = issue_body(
                package_id,
                plan_markdown,
                member_aliases=member_aliases,
                member_fingerprints=member_fingerprints,
            )
        except ValueError as exc:
            raise ImprovePublishError(str(exc)) from exc
        marker = package_marker(package_id)
        alias_markers = _distinct_markers(member_aliases, member_marker)
        fingerprint_markers = _distinct_markers(member_fingerprints, member_fingerprint_marker)
        # A repeated stable alias is deliberately ambiguous: two independent
        # findings share the same semantic anchor. In that case only the raw
        # member fingerprints can prove that every member is covered.
        aliases_collide = len(set(member_aliases)) < len(member_aliases)
        required_markers = (
            fingerprint_markers if aliases_collide else alias_markers
        ) or fingerprint_markers
        related_markers = tuple(dict.fromkeys((*alias_markers, *fingerprint_markers)))
        existing = self._existing(marker, required_markers, related_markers)
        if existing is not None:
            return PublishResult(
                disposition="existing",
                issue_url=existing.html_url,
            )

        try:
            created = create_issue(self._client, self.repository, title=title, body=body)
        except GitError as create_error:
            self._refresh_after_failed_create(create_error)
            existing = self._existing(marker, required_markers, related_markers)
            if existing is None:
                raise ImprovePublishError(
                    f"GitHub issue creation failed and no matching issue appeared during reconciliation: {create_error}"
                ) from create_error
            return PublishResult(
                disposition="reconciled",
                issue_url=existing.html_url,
            )

        self._issues.append(created)
        return PublishResult(disposition="created", issue_url=created.html_url)

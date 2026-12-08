"""Fetch complete CI snapshots through the bounded GitHub transport."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Protocol
from urllib.parse import quote

from daydream.git.github import GitHubClient
from daydream.git.models import GitError, GitHubAuth, GitHubHTTPError, GitHubPageLimits, GitHubRequestBudget
from daydream.remote_ci.evidence import (
    CIObservation,
    RemoteCIIdentityMismatch,
    RemoteCILimits,
    RemoteCISnapshot,
    RemoteCITarget,
)
from daydream.remote_ci.parsing import (
    parse_active_workflows,
    parse_observations,
    parse_pr_ci_binding,
    parse_required_policy,
)


class RemoteCIFetcher(Protocol):
    """One complete remote-CI poll under a shared absolute request budget."""

    async def fetch(
        self, target: RemoteCITarget, *, budget: GitHubRequestBudget
    ) -> RemoteCISnapshot: ...


async def _object(client: GitHubClient, path: str, budget: GitHubRequestBudget) -> dict[str, Any]:
    value = await client.aget(path, budget=budget)
    if not isinstance(value, dict):
        raise GitError(f"GitHub {path} returned an invalid top-level shape")
    return value


async def _classic_required_checks(
    client: GitHubClient, base: str, branch: str, budget: GitHubRequestBudget,
) -> dict[str, Any] | None:
    """Classic required checks, or None only for an unprotected branch (HTTP 404)."""
    try:
        return await _object(
            client, f"{base}/branches/{quote(branch, safe='')}/protection/required_status_checks", budget)
    except GitHubHTTPError as exc:
        if exc.status == 404:
            return None
        raise


@dataclass(frozen=True)
class GitHubRemoteCIFetcher:
    """Fetch normalized CI evidence through the sole async GitHub boundary."""

    limits: RemoteCILimits = field(default_factory=RemoteCILimits)
    auth: GitHubAuth | None = field(default=None, repr=False, compare=False)

    async def fetch(
        self, target: RemoteCITarget, *, budget: GitHubRequestBudget
    ) -> RemoteCISnapshot:
        client = GitHubClient(self.auth)
        base = f"repos/{target.base_repository}"
        pages = GitHubPageLimits(per_page=self.limits.per_page, max_pages=self.limits.max_pages)
        try:
            binding = parse_pr_ci_binding(await _object(client, f"{base}/pulls/{target.pr_number}", budget), target)
            active_rules = await client.bounded_pages(
                f"{base}/rules/branches/{quote(target.base_ref, safe='')}", envelope=None, limits=pages, budget=budget)
            classic = await _classic_required_checks(client, base, target.base_ref, budget)
            policy = parse_required_policy(active_rules, classic)
            workflows = parse_active_workflows(await client.bounded_pages(
                f"{base}/actions/workflows", envelope="workflows", limits=pages, budget=budget))
            head = await self._observations(client, base, target.pushed_sha, pages=pages, budget=budget)
            merge: tuple[CIObservation, ...] = ()
            if binding.merge_sha is not None and binding.merge_sha != target.pushed_sha:
                merge = await self._observations(client, base, binding.merge_sha, pages=pages, budget=budget)
        except RemoteCIIdentityMismatch:
            raise
        except ValueError as exc:
            raise GitError("GitHub remote CI response failed strict validation") from exc
        return RemoteCISnapshot(
            target=target, binding=binding, policy=policy, active_workflows=workflows,
            head_observations=head, merge_observations=merge,
        )

    async def _observations(
        self, client: GitHubClient, base: str, sha: str, *, pages: GitHubPageLimits, budget: GitHubRequestBudget,
    ) -> tuple[CIObservation, ...]:
        checks = await client.bounded_pages(
            f"{base}/commits/{sha}/check-runs?filter=latest", envelope="check_runs", limits=pages, budget=budget)
        statuses = await client.bounded_pages(
            f"{base}/commits/{sha}/statuses", envelope=None, limits=pages, budget=budget)
        return parse_observations(checks, statuses, expected_sha=sha, limit=self.limits.diagnostic_chars)

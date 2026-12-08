"""Fetch the static branch policy once, then poll the PR and exact-SHA observations to a terminal verdict."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import TYPE_CHECKING
from urllib.parse import quote

import anyio
from pydantic import ValidationError

from daydream import remote_ci as ci
from daydream.git.github import GitHubClient
from daydream.git.models import (
    DeadlineExpired,
    GitError,
    GitHubAuth,
    GitHubHTTPError,
    GitHubPageLimits,
    GitHubRequestBudget,
)

if TYPE_CHECKING:
    from collections.abc import Awaitable, Callable


@dataclass(frozen=True)
class Limits:
    poll_s: float = 10.0
    discovery_s: float = 120.0
    completion_s: float = 1800.0
    request_s: float = 30.0
    stable_polls: int = 2
    pages: GitHubPageLimits = field(default_factory=GitHubPageLimits)


class _Check(ci.Row):
    context: str
    integration_id: int | None = None
    app_id: int | None = None


class _RuleParameters(ci.Row):
    required_status_checks: tuple[_Check, ...] = ()


class _Classic(ci.Row):
    contexts: tuple[str, ...] = ()
    checks: tuple[_Check, ...] = ()


def branch_policy(rules: list[dict[str, object]], classic: object, workflows: list[dict[str, object]]) -> ci.Policy:
    """Union ruleset and classic requirements; a context pinned to any app is required only from those apps."""
    params = [_RuleParameters.model_validate(rule.get("parameters"))
              for rule in rules if rule.get("type") == "required_status_checks"]
    found = [(check.context, check.integration_id) for p in params for check in p.required_status_checks]
    if classic is not None:
        row = _Classic.model_validate(classic)
        found += [(context, None) for context in row.contexts] + [(c.context, c.app_id) for c in row.checks]
    pinned = {context for context, app in found if app is not None}
    contexts = sorted({ci.RequiredContext(context=context, app_id=app) for context, app in found
                       if app is not None or context not in pinned}, key=lambda r: (r.context, r.app_id or -1))
    return ci.Policy(contexts=tuple(contexts),
                  active_workflows=sum(row.get("state") == "active" for row in workflows))


@dataclass(frozen=True)
class _GitHub:
    client: GitHubClient
    target: ci.RemoteCITarget
    limits: Limits
    budget: GitHubRequestBudget

    @property
    def base(self) -> str:
        return f"repos/{self.target.base_repository}"

    async def pages(self, path: str, envelope: str | None) -> list[dict[str, object]]:
        return await self.client.bounded_pages(f"{self.base}/{path}", envelope=envelope, limits=self.limits.pages,
                                               budget=self.budget)

    async def policy(self) -> ci.Policy:
        ref = quote(self.target.base_ref, safe="")
        rules = await self.pages(f"rules/branches/{ref}", None)
        try:
            classic = await self.client.aget(f"{self.base}/branches/{ref}/protection/required_status_checks",
                                             budget=self.budget)
        except GitHubHTTPError as exc:
            if exc.status != 404:
                raise
            classic = None
        return branch_policy(rules, classic, await self.pages("actions/workflows", "workflows"))

    async def observed(self, sha: str) -> tuple[ci.CIObservation, ...]:
        return ci.observations(await self.pages(f"commits/{sha}/check-runs?filter=latest", "check_runs"),
                            await self.pages(f"commits/{sha}/statuses", None), sha=sha)

    async def poll(self) -> ci.Poll:
        """The live PR and the pushed SHA's ci.observations; the merge commit's only when the head has none."""
        pull = ci.PullRow.model_validate(await self.client.aget(f"{self.base}/pulls/{self.target.pr_number}",
                                                             budget=self.budget))
        head = await self.observed(self.target.pushed_sha)
        merge = pull.merge_commit_sha
        if head or merge is None or merge == self.target.pushed_sha:
            return ci.Poll(pull=pull, head=head)
        return ci.Poll(pull=pull, head=head, merge=await self.observed(merge))


def _key(poll: ci.Poll) -> tuple[object, ...]:
    """ci.Poll identity for stability: head/merge SHAs and each observation's state, not its prose."""
    states = tuple((o.source, o.context, getattr(o, "app_id", None), o.raw_state) for o in (*poll.head, *poll.merge))
    return poll.pull.head.sha, poll.pull.merge_commit_sha, states


@dataclass
class _Waiter:
    target: ci.RemoteCITarget
    limits: Limits
    clock: Callable[[], float]
    publish: Callable[[ci.RemoteCIOutcome], None]
    started: float = 0.0
    stable: int = 0
    bound: bool = False
    last: tuple[object, ...] | None = None
    outcome: ci.RemoteCIOutcome | None = None

    def emit(self, outcome: ci.RemoteCIOutcome) -> ci.RemoteCIOutcome:
        self.outcome = outcome
        self.publish(outcome)
        return outcome

    def ended(self, status: str, reason: str, diagnostic: str | None = None) -> ci.RemoteCIOutcome:
        return ci.make_outcome(status, reason, target=self.target, diagnostic=ci.diagnostic(diagnostic),
                               evidence=None if self.outcome is None else self.outcome.evidence)

    def judge(self, policy: ci.Policy, poll: ci.Poll) -> ci.RemoteCIOutcome:
        key = _key(poll)
        self.stable, self.last = (self.stable + 1 if key == self.last else 1), key
        elapsed = max(0.0, self.clock() - self.started)
        outcome = ci.evaluate(self.target, policy, poll, ci.Timing(
            discovery_s=self.limits.discovery_s, completion_s=self.limits.completion_s,
            stable_required=self.limits.stable_polls, elapsed_s=elapsed, stable_polls=self.stable))
        if self.bound and poll.pull.head.sha != self.target.pushed_sha:
            outcome = ci.make_outcome("superseded", "the pull request head changed after binding to the pushed commit",
                                      target=self.target, evidence=outcome.evidence)
        self.bound = self.bound or poll.pull.head.sha == self.target.pushed_sha
        if outcome.status == "pending" and elapsed >= self.limits.completion_s:
            self.outcome = outcome
            return self.ended("timed_out", "remote CI did not settle before the completion deadline")
        return outcome


async def wait(target: ci.RemoteCITarget, *, auth: GitHubAuth | None, publish: Callable[[ci.RemoteCIOutcome], None],
               limits: Limits | None = None, clock: Callable[[], float] = anyio.current_time,
               sleep: Callable[[float], Awaitable[None]] = anyio.sleep) -> ci.RemoteCIOutcome:
    """Publish every complete poll's outcome and return the first terminal one; interruption publishes cancelled."""
    limits = limits or Limits()
    waiter = _Waiter(target, limits, clock, publish, started=clock())
    github = _GitHub(GitHubClient(auth), target, limits, GitHubRequestBudget(
        deadline=waiter.started + limits.completion_s, per_request_seconds=limits.request_s, monotonic=clock))
    try:
        policy = await github.policy()
        while True:
            outcome = waiter.emit(waiter.judge(policy, await github.poll()))
            if outcome.status != "pending":
                return outcome
            await sleep(min(limits.poll_s, max(0.0, waiter.started + limits.completion_s - clock())))
    except DeadlineExpired:
        return waiter.emit(waiter.ended("timed_out", "remote CI deadline expired before a terminal state"))
    except (GitError, ValidationError, ValueError) as exc:
        return waiter.emit(waiter.ended("unavailable", "GitHub remote CI evidence is unavailable", str(exc)))
    except (anyio.get_cancelled_exc_class(), KeyboardInterrupt):
        with anyio.CancelScope(shield=True):
            waiter.emit(waiter.ended("cancelled", "remote CI verification was interrupted"))
        raise

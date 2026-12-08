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
    from collections.abc import Awaitable, Callable, Mapping, Sequence

    from pydantic import JsonValue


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


class _Rule(ci.Row):
    type: str
    parameters: dict[str, object] | None = None


class _RuleParameters(ci.Row):
    required_status_checks: tuple[_Check, ...] = ()


class _Classic(ci.Row):
    contexts: tuple[str, ...] = ()
    checks: tuple[_Check, ...] = ()


class _Workflow(ci.Row):
    state: str


def branch_policy(rules: Sequence[Mapping[str, object]], classic: object,
                  workflows: Sequence[Mapping[str, object]]) -> ci.Policy:
    """Union ruleset and classic requirements; a context pinned to any app is required only from those apps."""
    params = [_RuleParameters.model_validate(rule.parameters) for rule in map(_Rule.model_validate, rules)
              if rule.type == "required_status_checks"]
    row = _Classic() if classic is None else _Classic.model_validate(classic)
    found = [(check.context, check.integration_id) for p in params for check in p.required_status_checks]
    found += [(context, None) for context in row.contexts] + [(check.context, check.app_id) for check in row.checks]
    pinned = {context for context, app in found if app is not None}
    contexts = {ci.RequiredContext(context=context, app_id=app) for context, app in found
                if app is not None or context not in pinned}
    return ci.Policy(contexts=tuple(sorted(contexts, key=lambda r: (r.context, r.app_id or -1))),
                     active_workflows=sum(_Workflow.model_validate(row).state == "active" for row in workflows))


@dataclass(frozen=True)
class _GitHub:
    client: GitHubClient
    target: ci.RemoteCITarget
    limits: Limits
    budget: GitHubRequestBudget

    @property
    def base(self) -> str:
        return f"repos/{self.target.base_repository}"

    async def pages(self, path: str, envelope: str | None) -> list[dict[str, JsonValue]]:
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
        """The live PR and the pushed SHA's observations; the merge commit's only when the head has none."""
        pull = ci.PullRow.model_validate(await self.client.aget(f"{self.base}/pulls/{self.target.pr_number}",
                                                                budget=self.budget))
        head, merge = await self.observed(self.target.pushed_sha), pull.merge_commit_sha
        if head or merge is None or merge == self.target.pushed_sha:
            return ci.Poll(pull=pull, head=head)
        return ci.Poll(pull=pull, head=head, merge=await self.observed(merge))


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

    def ended(self, status: ci.CIStatus, reason: str, diagnostic: str | None = None) -> ci.RemoteCIOutcome:
        """A terminal outcome that keeps the last complete poll's evidence."""
        return ci.RemoteCIOutcome(status=status, reason=reason, target=self.target,
                                  diagnostic=ci.diagnostic(diagnostic),
                                  evidence=None if self.outcome is None else self.outcome.evidence)

    def judge(self, policy: ci.Policy, poll: ci.Poll) -> ci.RemoteCIOutcome:
        """Evaluate one poll; stability counts identical SHAs and observation states, not their prose."""
        key = (poll.pull.head.sha, poll.pull.merge_commit_sha,
               tuple((o.source, o.context, o.app_id, o.raw_state) for o in (*poll.head, *poll.merge)))
        self.stable, self.last = (self.stable + 1 if key == self.last else 1), key
        elapsed = max(0.0, self.clock() - self.started)
        self.outcome = ci.evaluate(self.target, policy, poll, ci.Timing(
            discovery_s=self.limits.discovery_s, completion_s=self.limits.completion_s,
            stable_required=self.limits.stable_polls, elapsed_s=elapsed, stable_polls=self.stable))
        at_head = poll.pull.head.sha == self.target.pushed_sha
        if self.bound and not at_head:
            return self.ended("superseded", "the pull request head changed after binding to the pushed commit")
        self.bound = self.bound or at_head
        if self.outcome.status == "pending" and elapsed >= self.limits.completion_s:
            return self.ended("timed_out", "remote CI did not settle before the completion deadline")
        return self.outcome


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
        while (outcome := waiter.emit(waiter.judge(policy, await github.poll()))).status == "pending":
            await sleep(min(limits.poll_s, max(0.0, waiter.started + limits.completion_s - clock())))
    except DeadlineExpired:
        return waiter.emit(waiter.ended("timed_out", "remote CI deadline expired before a terminal state"))
    except (GitError, ValidationError, ValueError) as exc:
        return waiter.emit(waiter.ended("unavailable", "GitHub remote CI evidence is unavailable", str(exc)))
    except (anyio.get_cancelled_exc_class(), KeyboardInterrupt):
        with anyio.CancelScope(shield=True):
            waiter.emit(waiter.ended("cancelled", "remote CI verification was interrupted"))
        raise
    return outcome

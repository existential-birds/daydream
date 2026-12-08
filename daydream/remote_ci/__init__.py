"""Exact pushed-SHA remote CI: typed GitHub REST rows, pure verdict evaluation, and the policy-once waiter.

Required contexts union active rulesets and classic protection; app-pinned contexts match only that
app's check runs. Without required contexts every reported observation must finish; with nothing
reported and no active workflow after discovery, the repository observably has no CI.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Literal
from urllib.parse import quote

import anyio
from pydantic import BaseModel, ConfigDict, ValidationError

from daydream.git.github import GitHubClient
from daydream.git.models import DeadlineExpired, GitError, GitHubHTTPError, GitHubPageLimits, GitHubRequestBudget
from daydream.redaction import redact_structured_text, redact_url

if TYPE_CHECKING:
    from collections.abc import Awaitable, Callable, Mapping, Sequence

    from pydantic import JsonValue

    from daydream.git.models import GitHubAuth

type ObservationState = Literal["pass", "pending", "fail"]
type CIStatus = Literal["pending", "passed", "no_ci", "failed", "missing", "timed_out", "unavailable", "superseded",
                        "cancelled"]
# Check-run conclusions and statuses, plus commit-status states; anything else fails strict validation.
_STATES: dict[str, ObservationState] = {
    **dict.fromkeys(("success", "neutral", "skipped"), "pass"),
    **dict.fromkeys(("failure", "error", "cancelled", "timed_out", "action_required", "stale", "startup_failure"),
                    "fail"),
    **dict.fromkeys(("queued", "in_progress", "requested", "waiting", "pending"), "pending"),
}
_DIAGNOSTIC_CHARS = 2_000


class Row(BaseModel):
    """A GitHub REST object: unknown fields ignored, known ones validated."""

    model_config = ConfigDict(extra="ignore", frozen=True)


class _Repo(Row):
    full_name: str


class _Ref(Row):
    ref: str
    sha: str = ""
    repo: _Repo


class PullRow(Row):
    number: int
    html_url: str
    state: Literal["open", "closed"]
    base: _Ref
    head: _Ref
    merge_commit_sha: str | None = None


class _App(Row):
    id: int


class _Output(Row):
    title: str | None = None
    summary: str | None = None


class CheckRunRow(Row):
    id: int
    name: str
    head_sha: str
    status: str
    conclusion: str | None = None
    app: _App
    details_url: str | None = None
    output: _Output = _Output()


class StatusRow(Row):
    id: int
    context: str
    state: str
    target_url: str | None = None
    description: str | None = None


class _Check(Row):
    context: str
    integration_id: int | None = None
    app_id: int | None = None


class _Rule(Row):
    type: str
    parameters: dict[str, object] | None = None


class _RuleParameters(Row):
    required_status_checks: tuple[_Check, ...] = ()


class _Classic(Row):
    contexts: tuple[str, ...] = ()
    checks: tuple[_Check, ...] = ()


class _Workflow(Row):
    state: str


class Frozen(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")


class RemoteCITarget(Frozen):
    """The fixed pull request and the exact pushed commit CI must report on."""

    base_repository: str
    base_ref: str
    head_repository: str
    head_ref: str
    pr_number: int
    pr_url: str
    remote: str
    pushed_sha: str

    def matches(self, row: PullRow) -> bool:
        """Whether the live PR still names this target's base and head identity."""
        return ((row.number, row.html_url, row.base.repo.full_name.lower(), row.base.ref,
                 row.head.repo.full_name.lower(), row.head.ref)
                == (self.pr_number, self.pr_url, self.base_repository.lower(), self.base_ref,
                    self.head_repository.lower(), self.head_ref))


class RequiredContext(Frozen):
    context: str
    app_id: int | None = None

    @property
    def label(self) -> str:
        return self.context if self.app_id is None else f"{self.context} (app {self.app_id})"


class CIObservation(Frozen):
    """The latest check run per (name, app) or newest commit status per context."""

    source: Literal["check_run", "status"]
    context: str
    app_id: int | None = None
    state: ObservationState
    raw_state: str
    url: str | None = None
    diagnostic: str | None = None

    def satisfies(self, required: RequiredContext) -> bool:
        """Check runs match exactly and honor an app pin; statuses match casefolded and never a pinned context."""
        if self.source == "status":
            return required.app_id is None and self.context.casefold() == required.context.casefold()
        return self.context == required.context and required.app_id in (None, self.app_id)


def diagnostic(*parts: str | None) -> str | None:
    """Redacted, bounded diagnostic text, or ``None`` when every part is empty."""
    text = " — ".join(part for part in parts if part)
    return redact_structured_text(text)[:_DIAGNOSTIC_CHARS] if text else None


def _url(url: str | None) -> str | None:
    return None if url is None else redact_url(url, limit=_DIAGNOSTIC_CHARS)


def _check_observation(run: CheckRunRow) -> CIObservation:
    """A completed run's conclusion or a live run's status; any other combination fails closed."""
    if (run.status == "completed") != (run.conclusion is not None):
        raise ValueError("a check run's conclusion must exist exactly when it is completed")
    raw = run.conclusion or run.status
    return CIObservation(source="check_run", context=run.name, app_id=run.app.id, raw_state=raw, state=_STATES[raw],
                         url=_url(run.details_url), diagnostic=diagnostic(run.output.title, run.output.summary))


def observations(checks: Sequence[Mapping[str, object]], statuses: Sequence[Mapping[str, object]], *,
                 sha: str) -> tuple[CIObservation, ...]:
    """The latest check run per (name, app) and newest status per context, for exactly ``sha``."""
    try:
        runs = sorted((CheckRunRow.model_validate(row) for row in checks), key=lambda run: run.id)
        if any(run.head_sha != sha for run in runs):
            raise ValueError("check-run evidence belongs to a different SHA")
        newest: dict[str, StatusRow] = {}
        for status in (StatusRow.model_validate(row) for row in statuses):
            newest.setdefault(status.context.casefold(), status)
        found = [*map(_check_observation, {(run.name, run.app.id): run for run in runs}.values()),
                 *(CIObservation(source="status", context=row.context, state=_STATES[row.state], raw_state=row.state,
                                 url=_url(row.target_url), diagnostic=diagnostic(row.description))
                   for row in newest.values())]
    except (ValidationError, KeyError) as exc:
        raise ValueError("GitHub CI evidence failed strict validation") from exc
    return tuple(sorted(found, key=lambda o: (o.source, o.context.casefold(), o.app_id or 0)))


class CIEvidence(Frozen):
    """What one complete poll established about the pushed commit."""

    head_sha: str
    merge_sha: str | None
    evidence_sha: str | None
    required: tuple[CIObservation, ...] = ()
    advisory: tuple[CIObservation, ...] = ()
    failing: tuple[str, ...] = ()
    pending: tuple[str, ...] = ()
    missing: tuple[str, ...] = ()
    active_workflows: int = 0
    stable_polls: int = 1
    elapsed_s: float = 0.0

    @property
    def urls(self) -> tuple[str, ...]:
        return tuple(sorted({o.url for o in (*self.required, *self.advisory) if o.url is not None}))


class RemoteCIOutcome(Frozen):
    """One complete poll's verdict; only ``passed`` and ``no_ci`` are green and only ``pending`` keeps waiting."""

    status: CIStatus
    reason: str
    target: RemoteCITarget | None = None
    evidence: CIEvidence | None = None
    diagnostic: str | None = None


class Policy(Frozen):
    """The static branch requirements, fetched once per wait."""

    contexts: tuple[RequiredContext, ...] = ()
    active_workflows: int = 0


class Poll(Frozen):
    """One complete observation poll: the live PR and the commits' observations."""

    pull: PullRow
    head: tuple[CIObservation, ...]
    merge: tuple[CIObservation, ...] = ()


class Timing(Frozen):
    """Discovery and completion spans, required stability, and where this poll sits in them."""

    discovery_s: float
    completion_s: float
    stable_required: int
    elapsed_s: float
    stable_polls: int


def branch_policy(rules: Sequence[Mapping[str, object]], classic: object,
                  workflows: Sequence[Mapping[str, object]]) -> Policy:
    """Union ruleset and classic requirements; a context pinned to any app is required only from those apps."""
    params = [_RuleParameters.model_validate(rule.parameters) for rule in map(_Rule.model_validate, rules)
              if rule.type == "required_status_checks"]
    row = _Classic() if classic is None else _Classic.model_validate(classic)
    found = [(check.context, check.integration_id) for p in params for check in p.required_status_checks]
    found += [(context, None) for context in row.contexts] + [(check.context, check.app_id) for check in row.checks]
    pinned = {context for context, app in found if app is not None}
    contexts = {RequiredContext(context=context, app_id=app) for context, app in found
                if app is not None or context not in pinned}
    return Policy(contexts=tuple(sorted(contexts, key=lambda r: (r.context, r.app_id or -1))),
                  active_workflows=sum(_Workflow.model_validate(row).state == "active" for row in workflows))


def _partition(policy: Policy, observed: tuple[CIObservation, ...]) -> dict[str, tuple[object, ...]]:
    matched = {req: [o for o in observed if o.satisfies(req)] for req in policy.contexts}
    states = {req.label: {o.state for o in found} for req, found in matched.items()}
    required = tuple(dict.fromkeys(o for found in matched.values() for o in found))
    return {"required": required, "advisory": tuple(o for o in observed if o not in required),
            "missing": tuple(label for label, seen in states.items() if not seen),
            "failing": tuple(label for label, seen in states.items() if "fail" in seen),
            "pending": tuple(label for label, seen in states.items() if "pending" in seen and "fail" not in seen)}


def evaluate(target: RemoteCITarget, policy: Policy, poll: Poll, timing: Timing) -> RemoteCIOutcome:
    """Classify one complete poll under the required-check policy and the elapsed spans."""
    pull, discovered = poll.pull, timing.elapsed_s >= timing.discovery_s
    evidence = CIEvidence(head_sha=pull.head.sha, merge_sha=pull.merge_commit_sha, evidence_sha=None,
                          active_workflows=policy.active_workflows, stable_polls=timing.stable_polls,
                          elapsed_s=timing.elapsed_s)
    status: CIStatus
    if pull.state != "open" or not target.matches(pull):
        status, reason = "superseded", "the fixed pull request identity changed or closed"
    elif pull.head.sha != target.pushed_sha:
        status, reason = (("missing", "the pushed commit never became the PR head") if discovered
                          else ("pending", "the pushed commit is not yet the pull request head"))
    else:
        use_merge = pull.merge_commit_sha is not None and poll.merge and not poll.head
        observed = poll.merge if use_merge else poll.head
        evidence = evidence.model_copy(update={"evidence_sha": pull.merge_commit_sha if use_merge
                                               else target.pushed_sha, **_partition(policy, observed)})
        status, reason = _classify(policy, evidence, observed, timing)
    return RemoteCIOutcome(status=status, reason=reason, target=target, evidence=evidence)


def _classify(policy: Policy, evidence: CIEvidence, observed: tuple[CIObservation, ...],
              timing: Timing) -> tuple[CIStatus, str]:
    completed, discovered = timing.elapsed_s >= timing.completion_s, timing.elapsed_s >= timing.discovery_s
    stable = timing.stable_polls >= timing.stable_required
    pending = bool(evidence.pending) or (not policy.contexts and any(o.state == "pending" for o in observed))
    rules: tuple[tuple[bool, tuple[CIStatus, str]], ...] = (
        (bool(evidence.failing), ("failed", "a required CI producer failed")),
        (pending, ("timed_out", "required or reported CI remained pending") if completed else (
            "pending", "CI is pending")),
        (bool(evidence.missing), ("missing", "required CI was not reported") if discovered else (
            "pending", "waiting for required CI")),
        (bool(policy.contexts or observed), ("passed", "all required or reported CI passed") if stable else (
            "pending", "CI identity is stabilizing")),
        (policy.active_workflows > 0, ("missing", "active workflows reported no CI for the pushed commit")
         if discovered else ("pending", "waiting for active workflows")),
        (not discovered or not stable, ("pending", "discovering remote CI")),
    )
    return next((verdict for hit, verdict in rules if hit), ("no_ci", "no remote CI is configured"))


@dataclass(frozen=True)
class Limits:
    poll_s: float = 10.0
    discovery_s: float = 120.0
    completion_s: float = 1800.0
    request_s: float = 30.0
    stable_polls: int = 2
    pages: GitHubPageLimits = field(default_factory=GitHubPageLimits)


@dataclass
class _Waiter:
    """One wait's GitHub reads, poll stability and last complete outcome."""

    target: RemoteCITarget
    limits: Limits
    clock: Callable[[], float]
    publish: Callable[[RemoteCIOutcome], None]
    client: GitHubClient
    started: float
    budget: GitHubRequestBudget
    stable: int = 0
    bound: bool = False
    last: tuple[object, ...] | None = None
    outcome: RemoteCIOutcome | None = None

    async def pages(self, path: str, envelope: str | None) -> list[dict[str, JsonValue]]:
        return await self.client.bounded_pages(f"repos/{self.target.base_repository}/{path}", envelope=envelope,
                                               limits=self.limits.pages, budget=self.budget)

    async def policy(self) -> Policy:
        ref = quote(self.target.base_ref, safe="")
        rules = await self.pages(f"rules/branches/{ref}", None)
        try:
            classic = await self.client.aget(f"repos/{self.target.base_repository}/branches/{ref}/protection/"
                                             "required_status_checks", budget=self.budget)
        except GitHubHTTPError as exc:
            if exc.status != 404:
                raise
            classic = None
        return branch_policy(rules, classic, await self.pages("actions/workflows", "workflows"))

    async def observed(self, sha: str) -> tuple[CIObservation, ...]:
        return observations(await self.pages(f"commits/{sha}/check-runs?filter=latest", "check_runs"),
                            await self.pages(f"commits/{sha}/statuses", None), sha=sha)

    async def poll(self) -> Poll:
        """The live PR and the pushed SHA's observations; the merge commit's only when the head has none."""
        pull = PullRow.model_validate(await self.client.aget(
            f"repos/{self.target.base_repository}/pulls/{self.target.pr_number}", budget=self.budget))
        head, merge = await self.observed(self.target.pushed_sha), pull.merge_commit_sha
        if head or merge is None or merge == self.target.pushed_sha:
            return Poll(pull=pull, head=head)
        return Poll(pull=pull, head=head, merge=await self.observed(merge))

    def emit(self, outcome: RemoteCIOutcome) -> RemoteCIOutcome:
        self.outcome = outcome
        self.publish(outcome)
        return outcome

    def ended(self, status: CIStatus, reason: str, detail: str | None = None) -> RemoteCIOutcome:
        """A terminal outcome that keeps the last complete poll's evidence."""
        return RemoteCIOutcome(status=status, reason=reason, target=self.target, diagnostic=diagnostic(detail),
                               evidence=None if self.outcome is None else self.outcome.evidence)

    def judge(self, policy: Policy, poll: Poll) -> RemoteCIOutcome:
        """Evaluate one poll; stability counts identical SHAs and observation states, not their prose."""
        key = (poll.pull.head.sha, poll.pull.merge_commit_sha,
               tuple((o.source, o.context, o.app_id, o.raw_state) for o in (*poll.head, *poll.merge)))
        self.stable, self.last = (self.stable + 1 if key == self.last else 1), key
        elapsed = max(0.0, self.clock() - self.started)
        self.outcome = evaluate(self.target, policy, poll, Timing(
            discovery_s=self.limits.discovery_s, completion_s=self.limits.completion_s,
            stable_required=self.limits.stable_polls, elapsed_s=elapsed, stable_polls=self.stable))
        at_head = poll.pull.head.sha == self.target.pushed_sha
        if self.bound and not at_head:
            return self.ended("superseded", "the pull request head changed after binding to the pushed commit")
        self.bound = self.bound or at_head
        if self.outcome.status == "pending" and elapsed >= self.limits.completion_s:
            return self.ended("timed_out", "remote CI did not settle before the completion deadline")
        return self.outcome


async def wait(target: RemoteCITarget, *, auth: GitHubAuth | None, publish: Callable[[RemoteCIOutcome], None],
               limits: Limits | None = None, clock: Callable[[], float] = anyio.current_time,
               sleep: Callable[[float], Awaitable[None]] = anyio.sleep) -> RemoteCIOutcome:
    """Publish every complete poll's outcome and return the first terminal one; interruption publishes cancelled."""
    limits, started = limits or Limits(), clock()
    waiter = _Waiter(target, limits, clock, publish, GitHubClient(auth), started, GitHubRequestBudget(
        deadline=started + limits.completion_s, per_request_seconds=limits.request_s, monotonic=clock))
    try:
        policy = await waiter.policy()
        while (outcome := waiter.emit(waiter.judge(policy, await waiter.poll()))).status == "pending":
            await sleep(min(limits.poll_s, max(0.0, started + limits.completion_s - clock())))
    except DeadlineExpired:
        return waiter.emit(waiter.ended("timed_out", "remote CI deadline expired before a terminal state"))
    except (GitError, ValidationError, ValueError) as exc:
        return waiter.emit(waiter.ended("unavailable", "GitHub remote CI evidence is unavailable", str(exc)))
    except (anyio.get_cancelled_exc_class(), KeyboardInterrupt):
        with anyio.CancelScope(shield=True):
            waiter.emit(waiter.ended("cancelled", "remote CI verification was interrupted"))
        raise
    return outcome

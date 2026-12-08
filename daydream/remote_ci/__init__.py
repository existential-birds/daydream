"""Exact pushed-SHA remote CI: typed GitHub REST rows, observations, and pure verdict evaluation.

Required contexts union active rulesets and classic protection; app-pinned contexts match only that
app's check runs. Without required contexts every reported observation must finish; with nothing
reported and no active workflow after discovery, the repository observably has no CI.
"""

from __future__ import annotations

from typing import Annotated, Literal

from pydantic import BaseModel, ConfigDict, Field, TypeAdapter, ValidationError

from daydream.redaction import redact_structured_text, redact_url

type ObservationState = Literal["pass", "pending", "fail"]
_CHECK_STATES: dict[str, ObservationState] = {
    **dict.fromkeys(("success", "neutral", "skipped"), "pass"),
    **dict.fromkeys(("failure", "cancelled", "timed_out", "action_required", "stale", "startup_failure"), "fail"),
    **dict.fromkeys(("queued", "in_progress", "requested", "waiting", "pending"), "pending"),
}
_STATUS_STATES: dict[str, ObservationState] = {"success": "pass", "pending": "pending", "failure": "fail",
                                               "error": "fail"}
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


class CheckRunObs(Frozen):
    source: Literal["check_run"] = "check_run"
    context: str
    app_id: int
    state: ObservationState
    raw_state: str
    url: str | None = None
    diagnostic: str | None = None

    def satisfies(self, required: RequiredContext) -> bool:
        return self.context == required.context and required.app_id in (None, self.app_id)


class LegacyStatusObs(Frozen):
    source: Literal["status"] = "status"
    context: str
    state: ObservationState
    raw_state: str
    url: str | None = None
    diagnostic: str | None = None

    def satisfies(self, required: RequiredContext) -> bool:
        return required.app_id is None and self.context.casefold() == required.context.casefold()


type CIObservation = Annotated[CheckRunObs | LegacyStatusObs, Field(discriminator="source")]


def _url(value: str | None) -> str | None:
    return None if value is None else redact_url(value, limit=_DIAGNOSTIC_CHARS)


def _raw_state(run: CheckRunRow) -> str:
    """A completed run's conclusion or a live run's status; any other combination fails closed."""
    if run.status == "completed" and run.conclusion is not None:
        return run.conclusion
    if run.status != "completed" and run.conclusion is None:
        return run.status
    raise ValueError("a check run's conclusion must exist exactly when it is completed")


def diagnostic(*parts: str | None) -> str | None:
    """Redacted, bounded diagnostic text, or ``None`` when every part is empty."""
    text = " — ".join(part for part in parts if part)
    return redact_structured_text(text)[:_DIAGNOSTIC_CHARS] if text else None


def observations(checks: list[dict[str, object]], statuses: list[dict[str, object]], *,
                 sha: str) -> tuple[CIObservation, ...]:
    """The latest check run per (name, app) and newest status per context, for exactly ``sha``."""
    try:
        runs = [CheckRunRow.model_validate(row) for row in checks]
        legacy = [StatusRow.model_validate(row) for row in statuses]
        if any(run.head_sha != sha for run in runs):
            raise ValueError("check-run evidence belongs to a different SHA")
        latest: dict[tuple[str, int], CheckRunRow] = {}
        for run in sorted(runs, key=lambda run: run.id):
            latest[run.name, run.app.id] = run
        found: list[CIObservation] = [
            CheckRunObs(context=run.name, app_id=run.app.id, raw_state=raw, state=_CHECK_STATES[raw],
                        url=_url(run.details_url), diagnostic=diagnostic(run.output.title, run.output.summary))
            for run in latest.values() for raw in [_raw_state(run)]]
        newest: dict[str, StatusRow] = {}
        for status in legacy:
            newest.setdefault(status.context.casefold(), status)
        found += [LegacyStatusObs(context=row.context, state=_STATUS_STATES[row.state], raw_state=row.state,
                                  url=_url(row.target_url), diagnostic=diagnostic(row.description))
                  for row in newest.values()]
    except (ValidationError, KeyError) as exc:
        raise ValueError("GitHub CI evidence failed strict validation") from exc
    return tuple(sorted(found, key=lambda o: (o.source, o.context.casefold(), getattr(o, "app_id", 0))))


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


class _Outcome(Frozen):
    reason: str
    target: RemoteCITarget | None = None
    evidence: CIEvidence | None = None
    diagnostic: str | None = None


class CIPending(_Outcome):
    status: Literal["pending"] = "pending"


class CIPassed(_Outcome):
    status: Literal["passed"] = "passed"


class CINoCI(_Outcome):
    status: Literal["no_ci"] = "no_ci"


class CIFailed(_Outcome):
    status: Literal["failed"] = "failed"


class CIMissingOrTimedOut(_Outcome):
    status: Literal["missing", "timed_out"]


class CIUnavailableOrAborted(_Outcome):
    status: Literal["unavailable", "superseded", "cancelled"]


type RemoteCIOutcome = Annotated[CIPending | CIPassed | CINoCI | CIFailed | CIMissingOrTimedOut
                                 | CIUnavailableOrAborted, Field(discriminator="status")]
_OUTCOMES: TypeAdapter[RemoteCIOutcome] = TypeAdapter(RemoteCIOutcome)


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


def _partition(policy: Policy, observed: tuple[CIObservation, ...]) -> dict[str, tuple[object, ...]]:
    matched = {req: [o for o in observed if o.satisfies(req)] for req in policy.contexts}
    required = tuple(dict.fromkeys(o for found in matched.values() for o in found))
    return {"required": required, "advisory": tuple(o for o in observed if o not in required),
            "missing": tuple(req.label for req, found in matched.items() if not found),
            "failing": tuple(req.label for req, found in matched.items() if any(o.state == "fail" for o in found)),
            "pending": tuple(req.label for req, found in matched.items()
                             if found and not any(o.state == "fail" for o in found)
                             and any(o.state == "pending" for o in found))}


def evaluate(target: RemoteCITarget, policy: Policy, poll: Poll, timing: Timing) -> RemoteCIOutcome:
    """Classify one complete poll under the required-check policy and the elapsed spans."""
    pull, discovered = poll.pull, timing.elapsed_s >= timing.discovery_s
    base = CIEvidence(head_sha=pull.head.sha, merge_sha=pull.merge_commit_sha, evidence_sha=None,
                      active_workflows=policy.active_workflows, stable_polls=timing.stable_polls,
                      elapsed_s=timing.elapsed_s)
    if pull.state != "open" or not target.matches(pull):
        return CIUnavailableOrAborted(status="superseded", reason="the fixed pull request identity changed or "
                                      "closed", target=target, evidence=base)
    if pull.head.sha != target.pushed_sha:
        return (CIMissingOrTimedOut(status="missing", reason="the pushed commit never became the PR head",
                                    target=target, evidence=base) if discovered else
                CIPending(reason="the pushed commit is not yet the pull request head", target=target, evidence=base))
    use_merge = pull.merge_commit_sha is not None and poll.merge and not poll.head
    observed = poll.merge if use_merge else poll.head
    evidence = base.model_copy(update={
        "evidence_sha": pull.merge_commit_sha if use_merge else target.pushed_sha, **_partition(policy, observed)})
    status, reason = _classify(policy, evidence, observed, timing)
    return make_outcome(status, reason, target=target, evidence=evidence)


def make_outcome(status: str, reason: str, **fields: object) -> RemoteCIOutcome:
    """The typed outcome variant for ``status``."""
    return _OUTCOMES.validate_python({"status": status, "reason": reason, **fields})


def _classify(policy: Policy, evidence: CIEvidence, observed: tuple[CIObservation, ...],
              timing: Timing) -> tuple[str, str]:
    completed, discovered = timing.elapsed_s >= timing.completion_s, timing.elapsed_s >= timing.discovery_s
    stable = timing.stable_polls >= timing.stable_required
    pending = bool(evidence.pending) or (not policy.contexts and any(o.state == "pending" for o in observed))
    rules = (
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

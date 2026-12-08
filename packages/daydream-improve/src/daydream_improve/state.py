"""One Improve run's typed state, its artifact writer, and the one fan-out every model phase shares."""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

import anyio

from daydream.evidence.lifecycle import dispatch_scope, maybe_fork, partial_or_failed_terminal, phase_scope
from daydream.evidence.models import LifecycleReasonCode, LifecycleStatus
from daydream.evidence.recorder import get_current_recorder
from daydream.redaction import redact_text
from daydream_improve.outcomes import PlanIndex
from daydream_improve.prompts import PLAYBOOKS, VETTING_STRATEGY

if TYPE_CHECKING:
    from collections.abc import Awaitable, Callable, Sequence
    from pathlib import Path

    from daydream.evidence.models import DaydreamPhase
    from daydream.run_session import RunSession
    from daydream_improve.coverage import Coverage, PartitionGroup
    from daydream_improve.detection import StackAssignment
    from daydream_improve.models import EffortTier, Finding, ReconCommand
    from daydream_improve.outcomes import PlanAttemptResult
    from daydream_improve.services import Service


@dataclass
class ReconResult:
    """What recon learned: repository facts, commands, services, stacks, partitions and coverage."""

    facts: dict[str, Any] = field(default_factory=dict)
    commands: list[ReconCommand] = field(default_factory=list)
    services: list[Service] = field(default_factory=list)
    all_services: list[Service] = field(default_factory=list)
    stacks: list[StackAssignment] = field(default_factory=list)
    groups: list[PartitionGroup] = field(default_factory=list)
    coverage: Coverage | None = None
    submodules: dict[str, str] = field(default_factory=dict)
    branch_diff: str | None = None


@dataclass
class ImproveResult:
    """The audit, selection, planning and publication outcomes."""

    categories: tuple[str, ...] = ()
    failed_assignments: dict[str, str] = field(default_factory=dict)
    counts: dict[str, int] = field(default_factory=dict)
    findings: list[Finding] = field(default_factory=list)
    selected: list[Finding] = field(default_factory=list)
    selection_mode: str = ""
    attempts: list[PlanAttemptResult] = field(default_factory=list)
    index: PlanIndex = field(default_factory=PlanIndex)
    publication: dict[str, Any] | None = None


@dataclass
class ImproveState:
    """The session bound to its audit snapshot, the request, and every phase's results."""

    session: RunSession
    improve_dir: Path
    tier: EffortTier
    effort: str
    focus: str | None = None
    scope: str | None = None
    description: str | None = None
    recon: ReconResult = field(default_factory=ReconResult)
    result: ImproveResult = field(default_factory=ImproveResult)
    exit_code: int = 0

    @property
    def audit_repo(self) -> Path:
        """The independent snapshot every model turn runs in."""
        if self.session.audit_workspace is None:
            raise RuntimeError("improve run has no bound audit workspace")
        return self.session.audit_workspace.repo

    @property
    def plans_dir(self) -> Path:
        return self.session.work.repo / "daydream_plans"

    @property
    def publish_issues(self) -> bool:
        """Issue publication is an explicit repository opt-in."""
        return self.session.repo.improve.github.publish_issues

    def strategy(self, stage: str) -> str:
        """The profile's ``improve.*`` strategy, else Improve's packaged default."""
        category = stage.removeprefix("improve.audit.")
        return self.session.strategy(stage, PLAYBOOKS[category] if category != stage else VETTING_STRATEGY)

    def recon_summary(self) -> str:
        return json.dumps(self.recon.facts, sort_keys=True) if self.recon.facts else "(none supplied)"

    def write(self, name: str, payload: dict[str, Any], *, phase: DaydreamPhase) -> None:
        """Persist one ``.daydream/improve`` document stamped with this run's evidence identity."""
        recorder = get_current_recorder()
        provenance = {"session_id": "unrecorded" if recorder is None else recorder.session_id, "phase": phase.value}
        document = {"artifact_provenance": provenance, **payload}
        (self.improve_dir / name).write_text(json.dumps(document, indent=2) + "\n", encoding="utf-8")


async def fanout_phase[R](
    phase: DaydreamPhase, jobs: Sequence[tuple[str, Callable[[], Awaitable[R]]]], *, limit: int,
    incomplete: Callable[[R], bool] = lambda _result: False,
) -> list[R | str]:
    """Run named sibling jobs under one phase, dispatch and fork each; a failure is its redacted message.

    The phase ends partial when some jobs fail (or return ``incomplete`` results), failed when all
    do, and skipped when there is nothing to run.
    """
    recorder = get_current_recorder()
    results: list[R | str] = ["not run"] * len(jobs)
    limiter = anyio.CapacityLimiter(max(1, limit))
    async with (phase_scope(phase) as scope,
                dispatch_scope(recorder, phase=phase, descriptors=tuple(name for name, _ in jobs)) as dispatch):

        async def run_one(index: int, name: str, job: Callable[[], Awaitable[R]]) -> None:
            async with limiter, maybe_fork(recorder, name, dispatch=dispatch):
                try:
                    results[index] = await job()
                except Exception as exc:  # noqa: BLE001 - one sibling's failure is recorded, never fatal
                    results[index] = redact_text(f"{type(exc).__name__}: {exc}")

        async with anyio.create_task_group() as group:
            for index, (name, job) in enumerate(jobs):
                group.start_soon(run_one, index, name, job)
        failed = sum(isinstance(result, str) or incomplete(result) for result in results)
        if not jobs:
            scope.finish(LifecycleStatus.SKIPPED, LifecycleReasonCode.NO_ELIGIBLE_WORK)
        elif failed:
            status, reason = partial_or_failed_terminal(failed < len(jobs))
            if dispatch is not None:
                dispatch.finish(status, reason)
            scope.finish(status, reason)
    return results

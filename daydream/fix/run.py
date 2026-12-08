"""One accepted fix cycle's typed state, its session-bound artifact writers, and the shared step helpers."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

from daydream import agent, ui
from daydream.evidence.lifecycle import phase_scope
from daydream.evidence.models import DaydreamPhase
from daydream.evidence.recorder import current_session_id
from daydream.fix.confine import confine
from daydream.fix.models import FixArtifact, FixResolved
from daydream.fix.verify import verify_fixes
from daydream.json_utils import atomic_write_json
from daydream.observability.spans import step_scope

if TYPE_CHECKING:
    from collections.abc import Awaitable, Callable
    from pathlib import Path

    from daydream.fix.confine import FixCycle, RetainedTree
    from daydream.fix.heal import HealResult
    from daydream.fix.models import FixVerdict, PushReceipt, TestRecipe, TestRun
    from daydream.fix.verify import Recommendation
    from daydream.run_session import RunSession


@dataclass
class FixRecord:
    """What ``fix-outcomes.json`` records beyond its evidence key."""

    outcomes: dict[str, FixVerdict] = field(default_factory=dict)
    recommendations: list[Recommendation] = field(default_factory=list)
    failures: dict[str, str] = field(default_factory=dict)
    recommended_capture: dict[str, object] | None = None
    stabilization: str | None = None

    def payload(self) -> dict[str, object]:
        return {"outcomes": {uid: verdict.model_dump(mode="json") for uid, verdict in self.outcomes.items()},
                "recommendations": [entry.model_dump(mode="json") for entry in self.recommendations],
                "failures": self.failures, "recommended_capture": self.recommended_capture,
                "stabilization": self.stabilization}


@dataclass
class FixRun:
    """One accepted fix cycle's inputs, typed state and session-bound artifact writers."""

    session: RunSession
    dd: Path
    reviewed: frozenset[str]
    items: list[dict[str, Any]]
    recipe: TestRecipe | None = None
    opened: FixCycle | None = None
    record: FixRecord = field(default_factory=FixRecord)
    receipt: PushReceipt | None = None
    settled: bool = False

    @property
    def cycle(self) -> FixCycle:
        assert self.opened is not None, "fix steps run inside an opened cycle"
        return self.opened

    @property
    def session_id(self) -> str:
        return self.cycle.session_id if self.opened else current_session_id() or self.session.work.run_id

    def write(self, artifact: FixArtifact, payload: object) -> None:
        atomic_write_json(artifact.at(self.dd), payload, sort_keys=True)

    def audit(self, tree_key: str) -> None:
        self.write(FixArtifact.FOOTPRINT, self.cycle.footprint.audit_payload(
            self.session_id, self.cycle.evidence_key(tree_key)))

    def record_outcomes(self, tree_key: str) -> None:
        """One outcomes record: verdicts by uid, advisory recommendations, failures, capture and stabilization."""
        self.write(FixArtifact.OUTCOMES, {"session_id": self.session_id,
                                          "evidence_key": self.cycle.evidence_key(tree_key), **self.record.payload()})

    def record_tests(self, outcome: str, runs: list[TestRun], heal: HealResult | None = None) -> None:
        self.write(FixArtifact.TEST_VERDICT, {
            "session_id": self.session_id, "outcome": outcome, "passed": outcome == "passed",
            "runs": [run.model_dump(mode="json") for run in runs],
            "repairs": [] if heal is None else [repair.model_dump(mode="json") for repair in heal.repairs]})

    def fail(self, phase: str, title: str, detail: str | None = None, *, round_number: int | None = None) -> int:
        """Restore protected state, report the failure, and stop the run."""
        try:
            confine(self.cycle, phase=phase, round_number=round_number)
        except Exception as exc:  # noqa: BLE001 - reported next to the original failure, which still stops the run
            ui.print_error(agent.console, "Fix failure confinement failed", str(exc))
        if detail is None:
            ui.print_warning(agent.console, title)
        else:
            ui.print_error(agent.console, title, detail)
        return 1


type _Body = Callable[[FixRun], Awaitable[int | None]]


async def step(run: FixRun, name: str, body: _Body, *, iteration: int | None = None,
               phase: str | None = None) -> int | None:
    """Run one step inside its observability span; a non-None code ends the run."""
    with step_scope(name, phase=phase or name, iteration=iteration) as observed:
        code = await body(run)
        observed.finish(code or 0)
        return code


async def verify_tree(run: FixRun, tree: RetainedTree, pass_number: int) -> dict[str, FixVerdict]:
    """Verify every canonical finding against the retained tree and record the verdicts by item uid."""
    assert run.recipe is not None
    async with phase_scope(DaydreamPhase.VERIFY):
        verdicts = await verify_fixes(run.session.backend_for("verify"), run.session.work.repo, run.items,
                                      patch=tree.verifier_patch, pass_number=pass_number, recipe=run.recipe)
    previous, uids = run.record.outcomes, [item["item_uid"] for item in run.items]
    run.record.outcomes = {uid: verdict.model_copy(update={"path": run.cycle.targets.get(uid)})
                    if isinstance(verdict, FixResolved) else verdict
                    for uid, verdict in zip(uids, verdicts, strict=True)}
    run.cycle.mark_verified(tree.tree_key)
    run.record_outcomes(tree.tree_key)
    run.audit(tree.tree_key)
    return previous

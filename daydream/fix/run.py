"""One accepted fix cycle's typed state, its session-bound artifact writers, and the shared step helpers."""

from __future__ import annotations

from dataclasses import InitVar, dataclass, field
from typing import TYPE_CHECKING

from daydream import agent, ui
from daydream.evidence.lifecycle import phase_scope
from daydream.evidence.models import DaydreamPhase
from daydream.evidence.recorder import current_session_id
from daydream.fix.confine import confine
from daydream.fix.models import FixArtifact, FixItem
from daydream.fix.verify import verify_fixes
from daydream.json_utils import atomic_write_json
from daydream.observability.spans import step_scope

if TYPE_CHECKING:
    from collections.abc import Awaitable, Callable, Mapping, Sequence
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


@dataclass
class FixRun:
    """One accepted fix cycle's canonical findings, typed state and session-bound artifact writers."""

    session: RunSession
    dd: Path
    reviewed: frozenset[str]
    items: InitVar[Sequence[Mapping[str, object]]]
    findings: list[FixItem] = field(init=False)
    recipe: TestRecipe | None = None
    opened: FixCycle | None = None
    record: FixRecord = field(default_factory=FixRecord)
    receipt: PushReceipt | None = None
    settled: bool = False

    def __post_init__(self, items: Sequence[Mapping[str, object]]) -> None:
        self.findings = [FixItem.model_validate(item) for item in items]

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
        """Verdicts by uid, advisory recommendations, failures, capture and stabilization under one evidence key."""
        record = self.record
        self.write(FixArtifact.OUTCOMES, {
            "session_id": self.session_id, "evidence_key": self.cycle.evidence_key(tree_key),
            "outcomes": {uid: verdict.model_dump(mode="json") for uid, verdict in record.outcomes.items()},
            "recommendations": [entry.model_dump(mode="json") for entry in record.recommendations],
            "failures": record.failures, "recommended_capture": record.recommended_capture,
            "stabilization": record.stabilization})

    def record_tests(self, outcome: str, runs: list[TestRun], heal: HealResult | None = None) -> None:
        self.write(FixArtifact.TEST_VERDICT, {
            "session_id": self.session_id, "outcome": outcome, "passed": outcome == "passed",
            "runs": [run.model_dump(mode="json") for run in runs],
            "repairs": [repair.model_dump(mode="json") for repair in (heal.repairs if heal else [])]})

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


async def step(run: FixRun, name: str, body: Callable[[FixRun], Awaitable[int | None]], *,
               iteration: int | None = None, phase: str | None = None) -> int | None:
    """Run one step inside its observability span; a non-None code ends the run."""
    with step_scope(name, phase=phase or name, iteration=iteration) as observed:
        code = await body(run)
        observed.finish(code or 0)
        return code


async def verify_tree(run: FixRun, tree: RetainedTree, pass_number: int) -> dict[str, FixVerdict]:
    """Verify every canonical finding against the retained tree, record the verdicts, and return the previous ones."""
    assert run.recipe is not None
    async with phase_scope(DaydreamPhase.VERIFY):
        verdicts = await verify_fixes(run.session.backend_for("verify"), run.session.work.repo, run.findings,
                                      patch=tree.patch.decode("utf-8", errors="replace"), pass_number=pass_number,
                                      recipe=run.recipe)
    previous, policy = run.record.outcomes, run.cycle.footprint.policy_revision
    run.record.outcomes = {
        item.item_uid: verdict if verdict.actionable else verdict.model_copy(
            update={"path": run.cycle.targets.get(item.item_uid)})
        for item, verdict in zip(run.findings, verdicts, strict=True)}
    run.cycle.verified_tree = (tree.tree_key, policy)
    run.record_outcomes(tree.tree_key)
    run.audit(tree.tree_key)
    return previous

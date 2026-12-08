"""The fix loop: gate, recommendation verify, up to three fix/fix-verify rounds, then test, commit and CI.

``deep`` hands ``run_fix_loop`` a ``FixRun``. Command readiness is checked before any verifier or
fixer runs: an unresolved suite is recorded as configuration evidence and stops the run untouched.
Every failure after the cycle opens restores protected state before the run stops.
"""

from __future__ import annotations

from dataclasses import InitVar, dataclass, field
from functools import partial
from typing import TYPE_CHECKING

from daydream import agent, ui
from daydream.artifacts.session import review_output_path_for
from daydream.evidence.lifecycle import phase_scope
from daydream.evidence.models import DaydreamPhase
from daydream.evidence.recorder import current_session_id
from daydream.fix import finalize
from daydream.fix.confine import FixCycle, confine, require_empty_index
from daydream.fix.dispatch import BUDGET_STOP, FanOut, fix_round
from daydream.fix.models import FixArtifact, FixItem, TestBlocked, UnresolvedCommand
from daydream.fix.testing import resolve_recipe
from daydream.fix.verify import verify_recommendations, verify_tree
from daydream.git.models import GitError
from daydream.json_utils import atomic_write_json
from daydream.observability.spans import step_scope
from daydream.run_context import resolve_run_context
from daydream.run_spec import FixLoopMode

if TYPE_CHECKING:
    from collections.abc import Awaitable, Callable, Mapping, Sequence
    from pathlib import Path

    from daydream.fix.heal import HealResult
    from daydream.fix.models import FixVerdict, PushReceipt, TestRecipe, TestRun
    from daydream.fix.verify import Recommendation
    from daydream.run_session import RunSession

FIX_ROUNDS = 3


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
    outcomes: dict[str, FixVerdict] = field(default_factory=dict)
    recommendations: list[Recommendation] = field(default_factory=list)
    failures: dict[str, str] = field(default_factory=dict)
    recommended_capture: dict[str, object] | None = None
    stabilization: str | None = None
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
        self.write(FixArtifact.OUTCOMES, {
            "session_id": self.session_id, "evidence_key": self.cycle.evidence_key(tree_key),
            "outcomes": {uid: verdict.model_dump(mode="json") for uid, verdict in self.outcomes.items()},
            "recommendations": [entry.model_dump(mode="json") for entry in self.recommendations],
            "failures": self.failures, "recommended_capture": self.recommended_capture,
            "stabilization": self.stabilization})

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


async def _gate(run: FixRun) -> int | None:
    """The fix-apply gate, an empty-index preflight, command readiness, then the baseline and footprint."""
    session, work = run.session, run.session.work
    if not resolve_run_context().confirm("Apply fixes now? [y/N]", safe_default=False, console=agent.console):
        report = review_output_path_for(work.repo, session=session.artifacts,
                                        allow_standalone=session.allow_standalone_artifacts)
        ui.print_success(agent.console, f"Report written to {report}. Exiting.")
        return 0
    try:
        # A rejected index preflight preserves the prior run's artifacts as well as its source bytes.
        require_empty_index(work)
        for stale in (*(artifact.at(run.dd) for artifact in FixArtifact), run.dd.parent / "recommended.patch"):
            stale.unlink(missing_ok=True)
    except (OSError, GitError) as exc:
        ui.print_error(agent.console, "Fix preflight failed", str(exc))
        return 1
    if not run.findings:
        ui.print_success(agent.console, "No actionable items -- done.")
        return 0
    return _open(run)


def _open(run: FixRun) -> int | None:
    """Command readiness before any verifier or fixer, then the cycle's baseline and footprint."""
    session, work = run.session, run.session.work
    mode = session.spec.mode
    run.recipe = resolve_recipe(mode.test_command if isinstance(mode, FixLoopMode) else None, session.repo.test,
                                repo=work.repo)
    if isinstance(run.recipe.command, UnresolvedCommand):
        run.record_tests("blocked", [TestBlocked(command=run.recipe.command, tree_key="")])
        ui.print_error(agent.console, "Test command configuration prevents execution", run.recipe.command.message)
        return 1
    try:
        run.opened = FixCycle.open(work, run.session_id, reviewed=set(run.reviewed), items=run.findings)
        run.audit(run.cycle.tree_key())
    except (OSError, ValueError, GitError) as exc:
        ui.print_error(agent.console, "Fix preflight failed", str(exc))
        return 1
    return None


async def _verify(run: FixRun) -> int | None:
    """Advisory recommendation verdicts, attached to the items the fixer reads."""
    assert run.recipe is not None
    async with phase_scope(DaydreamPhase.VERIFY):
        run.recommendations = await verify_recommendations(
            run.session.backend_for("verify"), run.session.work.repo, run.findings,
            strategy=run.session.strategy("verification"), recipe=run.recipe)
    verdicts = {entry.issue_id: entry for entry in run.recommendations}
    run.findings = [item if (entry := verdicts.get(item.id)) is None else item.model_copy(update={
        "verifier_verdict": entry.verdict, "evidence": entry.evidence,
        "unverified_assumptions": tuple(entry.unverified_assumptions)}) for item in run.findings]
    run.record_outcomes(run.cycle.tree_key())
    agent.console.print(ui.format_verdict_join([item.model_dump() for item in run.findings]))
    return None


def _round_items(run: FixRun, round_number: int) -> list[FixItem]:
    """Round one dispatches every finding; later rounds re-dispatch actionable ones, retargeted within scope."""
    cycle, dispatched = run.cycle, []
    for item in run.findings:
        verdict = run.outcomes.get(item.item_uid)
        if round_number > 1 and (verdict is None or not verdict.actionable):
            continue
        retarget = None if verdict is None or verdict.verdict not in ("wrong_target", "regressed") else (
            cycle.footprint.accept_retarget(cycle.work.repo, item.item_uid, verdict.path, round_number=round_number))
        copy = item.model_copy(update={"file": retarget or item.file, "previous": verdict})
        cycle.targets[item.item_uid] = copy.file
        dispatched.append(copy)
    return dispatched


async def _fix(run: FixRun, round_number: int) -> int | None:
    """One confined fix round; a group that failed outright stops the run with every group restored."""
    assert run.recipe is not None
    fix = run.session.repo.fix
    fan = FanOut(backend=run.session.backend_for("fix"), footprint=run.cycle.footprint, recipe=run.recipe,
                 group_wall_s=fix.group_max_wall_s, group_items=fix.group_max_serial_items)
    async with phase_scope(DaydreamPhase.FIX):
        try:
            run.failures = await fix_round(run.session.work, _round_items(run, round_number), fan)
        except Exception as exc:  # noqa: BLE001 - any dispatch failure restores protected state and stops
            return run.fail("fix_failure", "Fix failed", str(exc), round_number=round_number)
    if failed := sorted(key for key, reason in run.failures.items() if not reason.startswith(BUDGET_STOP)):
        run.record_outcomes(run.cycle.tree_key())
        return run.fail("fix_failure", "Failed fix groups were restored; this run will not commit successful "
                        f"sibling-group edits: {', '.join(failed)}", round_number=round_number)
    try:
        confine(run.cycle, phase="fix", round_number=round_number)
        run.cycle.retained = run.cycle.capture()
    except (OSError, ValueError, GitError) as exc:
        return run.fail("fix_failure", "Fix scope enforcement failed", str(exc), round_number=round_number)
    return None


async def _fix_verify(run: FixRun, round_number: int) -> int | None:
    """Route the next round; a regression blocks the commit, exhausted rounds go on to the tests."""
    assert run.cycle.retained is not None, "every fix round captures its retained tree"
    try:
        await verify_tree(run, run.cycle.retained, round_number)
    except Exception as exc:  # noqa: BLE001 - a verifier failure restores protected state and stops
        return run.fail("fix_verify_failure", "Fix verification failed", str(exc), round_number=round_number)
    actionable = [verdict for verdict in run.outcomes.values() if verdict.actionable]
    if actionable and round_number < FIX_ROUNDS:
        return None
    run.settled = True
    for number, item in enumerate(run.findings, 1):
        if (verdict := run.outcomes.get(item.item_uid)) is not None:
            ui.print_fix_complete(agent.console, number, len(run.findings), outcome=verdict.verdict)
    if any(verdict.verdict == "regressed" for verdict in actionable):
        ui.print_error(agent.console, "Fix verification failed",
                       "The retained changes introduce a regression; commit and push blocked.")
        return 1
    if actionable:
        ui.print_warning(agent.console, f"Fix attempts exhausted with {len(actionable)} finding(s) still "
                                        "unresolved; continuing to validate the retained changes before commit.")
    return None


async def run_fix_loop(run: FixRun) -> int:
    """Fix gate, verify, up to three fix/fix-verify rounds, test, commit, then remote CI after a push."""
    rounds = [(name, partial(body, round_number=number), number) for number in range(1, FIX_ROUNDS + 1)
              for name, body in (("fix", _fix), ("fix-verify", _fix_verify))]
    steps: list[tuple[str, Callable[[FixRun], Awaitable[int | None]], int | None]] = [
        ("fix-gate", _gate, None), ("verify", _verify, None), *rounds, ("test", finalize.run_tests, None),
        ("commit", finalize.commit, None), ("remote-ci", finalize.check_remote_ci, None)]
    for name, body, iteration in steps:
        if (iteration is not None and run.settled) or (name == "remote-ci" and run.receipt is None):
            continue
        # The commit step runs on the fix backend, so its span carries the fix phase.
        with step_scope(name, phase="fix" if name == "commit" else name, iteration=iteration) as observed:
            code = await body(run)
            observed.finish(code or 0)
        if code is not None:
            return code
    return 0

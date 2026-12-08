"""The fix loop: gate, recommendation verify, up to three fix/fix-verify rounds, then test, commit and CI.

Command readiness is checked before any verifier or fixer runs: an unresolved suite is
recorded as configuration evidence and stops the run untouched. Every failure after the
cycle opens restores protected state before the run stops.
"""

from __future__ import annotations

from functools import partial
from typing import TYPE_CHECKING, Any

from daydream import agent, ui
from daydream.artifacts.session import review_output_path_for
from daydream.evidence.lifecycle import phase_scope
from daydream.evidence.models import DaydreamPhase
from daydream.evidence.recorder import current_session_id
from daydream.fix import finalize
from daydream.fix.confine import FixCycle, confine, require_empty_index
from daydream.fix.dispatch import FanOut, fix_round
from daydream.fix.models import FixArtifact, FixResolved, FixRetargeted, TestBlocked, UnresolvedCommand
from daydream.fix.run import FixRun, step, verify_tree
from daydream.fix.testing import resolve_recipe
from daydream.fix.verify import verify_recommendations
from daydream.git.models import GitError
from daydream.run_context import resolve_run_context
from daydream.run_spec import FixLoopMode

if TYPE_CHECKING:

    from daydream.fix.models import FixVerdict

FIX_ROUNDS = 3
_BUDGET_PREFIX = "file_group_budget_exceeded:"


def _blocked(run: FixRun, command: UnresolvedCommand) -> int:
    run.record_tests("blocked", [TestBlocked(command=command, tree_key="")])
    ui.print_error(agent.console, "Test command configuration prevents execution", command.message)
    return 1


async def _gate(run: FixRun) -> int | None:
    """The fix-apply gate, then command readiness, then the cycle's baseline and footprint."""
    session, work = run.session, run.session.work
    if not resolve_run_context().confirm(safe_default=False, question="Apply fixes now? [y/N]", default="n",
                                         console=agent.console):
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
    if not run.items:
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
        return _blocked(run, run.recipe.command)
    try:
        run.opened = FixCycle.open(work, current_session_id() or work.run_id, reviewed=set(run.reviewed),
                                   items=run.items)
        run.audit(run.cycle.tree_key())
    except (OSError, ValueError, GitError) as exc:
        ui.print_error(agent.console, "Fix preflight failed", str(exc))
        return 1
    return None


async def _verify(run: FixRun) -> int | None:
    """Advisory recommendation verdicts, attached to the items the fixer reads."""
    assert run.recipe is not None
    async with phase_scope(DaydreamPhase.VERIFY):
        run.record.recommendations = await verify_recommendations(
            run.session.backend_for("verify"), run.session.work.repo, run.items,
            strategy=run.session.strategy("verification"), recipe=run.recipe)
    verdicts = {entry.issue_id: entry for entry in run.record.recommendations}
    for item in run.items:
        if (entry := verdicts.get(item["id"])) is not None:
            item.update(verifier_verdict=entry.verdict, evidence=entry.evidence,
                        unverified_assumptions=entry.unverified_assumptions)
    run.record_outcomes(run.cycle.tree_key())
    agent.console.print(ui.format_verdict_join(run.items))
    return None


def _actionable(verdict: FixVerdict) -> bool:
    return not isinstance(verdict, FixResolved)


def _round_items(run: FixRun, round_number: int) -> list[dict[str, Any]]:
    """Round one dispatches every finding; later rounds re-dispatch actionable ones, retargeted within scope."""
    cycle, dispatched = run.cycle, []
    for item in run.items:
        verdict = run.record.outcomes.get(item["item_uid"])
        if round_number > 1 and (verdict is None or not _actionable(verdict)):
            continue
        copy = dict(item)
        if isinstance(verdict, FixRetargeted):
            accepted = cycle.footprint.accept_retarget(cycle.work.repo, item["item_uid"], verdict.path,
                                                       round_number=round_number)
            if accepted is not None:
                copy.update(file=accepted, fix_verify_path=accepted)
        if verdict is not None:
            copy.update(fix_verify_verdict=verdict.verdict, fix_verify_reason=verdict.reason)
        cycle.targets[item["item_uid"]] = copy["file"]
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
            run.record.failures = await fix_round(run.session.work, _round_items(run, round_number), fan)
        except Exception as exc:  # noqa: BLE001 - any dispatch failure restores protected state and stops
            return run.fail("fix_failure", "Fix failed", str(exc), round_number=round_number)
    failed = sorted(key for key, reason in run.record.failures.items() if not reason.startswith(_BUDGET_PREFIX))
    if failed:
        run.record_outcomes(run.cycle.tree_key())
        return run.fail("fix_failure", "Failed fix groups were restored; this run will not commit successful "
                        f"sibling-group edits: {', '.join(failed)}", round_number=round_number)
    try:
        confine(run.cycle, phase="fix", round_number=round_number)
        run.cycle.retained = run.cycle.capture()
    except (OSError, ValueError, GitError) as exc:
        return run.fail("fix_failure", "Fix scope enforcement failed", str(exc), round_number=round_number)
    return None


def _summary(run: FixRun) -> None:
    for number, item in enumerate(run.items, 1):
        if (verdict := run.record.outcomes.get(item["item_uid"])) is not None:
            ui.print_fix_complete(agent.console, number, len(run.items), outcome=verdict.verdict)


async def _fix_verify(run: FixRun, round_number: int) -> int | None:
    """Route the next round; a regression blocks the commit, exhausted rounds go on to the tests."""
    assert run.cycle.retained is not None, "every fix round captures its retained tree"
    try:
        await verify_tree(run, run.cycle.retained, round_number)
    except Exception as exc:  # noqa: BLE001 - a verifier failure restores protected state and stops
        return run.fail("fix_verify_failure", "Fix verification failed", str(exc), round_number=round_number)
    actionable = [verdict for verdict in run.record.outcomes.values() if _actionable(verdict)]
    if actionable and round_number < FIX_ROUNDS:
        return None
    run.settled = True
    _summary(run)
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
    for name, body in (("fix-gate", _gate), ("verify", _verify)):
        if (code := await step(run, name, body)) is not None:
            return code
    for number in range(1, FIX_ROUNDS + 1):
        for name, round_step in (("fix", _fix), ("fix-verify", _fix_verify)):
            if (code := await step(run, name, partial(round_step, round_number=number), iteration=number)) is not None:
                return code
        if run.settled:
            break
    return await finalize.finish(run)



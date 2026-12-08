"""Test and heal, stabilize the retained tree, commit and push it, then wait for exact pushed-SHA CI.

Stabilization runs at most two guard passes: a pass that changed the tree, or had to
rerun the suite, earns exactly one more. Only passing (or explicitly ignored, unrepaired)
evidence whose input and output tree equal the final retained tree lets the commit run.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import anyio

from daydream import agent, ui
from daydream.clock import now_iso
from daydream.evidence.lifecycle import phase_scope
from daydream.evidence.models import DaydreamPhase
from daydream.fix.commit_push import PushAttemptError, commit_push
from daydream.fix.confine import confine
from daydream.fix.footprint import FixFootprintEvent
from daydream.fix.heal import Healer
from daydream.fix.models import FixArtifact, FixResolved, FixVerdict, TestBlocked, TestPassed
from daydream.fix.run import step, verify_tree
from daydream.fix.testing import run_suite
from daydream.git.github import GitHubClient
from daydream.git.models import GitError, RepoId
from daydream.redaction import redact_structured_text
from daydream.remote_ci import RemoteCIOutcome, RemoteCITarget, make_outcome, wait as remote_wait
from daydream.review_publish.placement import find_pr_by_number
from daydream.run_context import resolve_run_context

if TYPE_CHECKING:
    from daydream.fix.confine import RetainedTree
    from daydream.fix.heal import HealResult
    from daydream.fix.models import PushReceipt, TestRun
    from daydream.fix.run import FixRun

_PASSES = 2


async def _test(run: FixRun) -> int | None:
    """The canonical suite with bounded repair; only a pass or an unrepaired ignore goes on to stabilize."""
    assert run.recipe is not None
    async with phase_scope(DaydreamPhase.TEST):
        try:
            heal = await Healer(cycle=run.cycle, recipe=run.recipe, backend=run.session.backend_for("fix"),
                                items=run.items, handoff=FixArtifact.HANDOFF.at(run.dd),
                                wall_s=run.session.repo.fix.repair_execution_wall_s).run()
            run.record_tests(heal.outcome, heal.runs, heal)
        except Exception as exc:  # noqa: BLE001 - any test failure restores protected state and stops
            return run.fail("test_failure", "Test evidence failed", str(exc))
    if heal.outcome in ("blocked", "failed"):
        return run.fail("test_failure", "Tests failed after fix attempt.")
    return await _stabilize(run, heal)


def _matches(evidence: TestRun, run: FixRun, tree: RetainedTree) -> bool:
    return (not isinstance(evidence, TestBlocked) and evidence.key.session_id == run.cycle.session_id
            and evidence.key.tree_key == tree.tree_key == evidence.output_tree_key)


def _worsened(previous: dict[str, FixVerdict], current: dict[str, FixVerdict]) -> bool:
    """A regression, or a finding that became actionable on the stabilized tree."""
    return any(verdict.verdict == "regressed" or (
        not isinstance(verdict, FixResolved)
        and getattr(previous.get(uid), "verdict", None) not in ("unresolved", "wrong_target"))
        for uid, verdict in current.items())


def _override_red() -> bool:
    """A changed-tree red retest proceeds only on a fresh interactive decision, never an assumed one."""
    context = resolve_run_context()
    return context.policy.assume is None and context.confirm(
        safe_default=False, question="Final no-heal validation is still red. Ignore and continue? [y/N]",
        default="n", console=agent.console)


def _unstable(run: FixRun, reason: str, pass_number: int | None) -> int:
    run.record.stabilization = reason
    try:
        run.record_outcomes(run.cycle.tree_key())
    except (OSError, GitError) as exc:
        ui.print_error(agent.console, "Stabilization failure audit failed", str(exc))
    return run.fail("post_test_failure", "Post-test stabilization failed", reason, round_number=pass_number)


async def _retest(run: FixRun, heal: HealResult) -> str | None:
    """One no-heal rerun on the changed tree, recorded with the heal loop's runs and repairs."""
    assert run.recipe is not None
    try:
        evidence = await run_suite(run.cycle.work.repo, run.recipe, session_id=run.cycle.session_id,
                                   tree_key=run.cycle.tree_key)
    except (OSError, GitError) as exc:
        return f"final test failed to run: {exc}"
    heal.runs.append(evidence)
    red = not isinstance(evidence, (TestPassed, TestBlocked))
    ignore = red and not heal.repairs and _override_red()  # a repaired tree proceeds only on a passing suite
    heal.outcome = "passed" if isinstance(evidence, TestPassed) else "ignored" if ignore else (
        "blocked" if isinstance(evidence, TestBlocked) else "failed")
    run.record_tests(heal.outcome, heal.runs, heal)
    return f"final test could not run: {evidence.command.message}" if isinstance(evidence, TestBlocked) else None


async def _reverify(run: FixRun, tree: RetainedTree, pass_number: int) -> str | None:
    """Re-verify a tree the verifier has not judged; a new regression or actionable finding fails."""
    if run.cycle.verified(tree.tree_key):
        return None
    try:
        previous = await verify_tree(run, tree, pass_number)
    except Exception as exc:  # noqa: BLE001 - reported as the stabilization failure
        return f"final verifier failed: {exc}"
    return "final verifier remains actionable" if _worsened(previous, run.record.outcomes) else None


async def _pass(run: FixRun, heal: HealResult, pass_number: int) -> tuple[RetainedTree, bool, bool] | str:
    """Guard, capture and re-verify a changed tree; returns (tree, mutated, reran) or a failure reason."""
    try:
        mutated = confine(run.cycle, phase="post_test", round_number=pass_number)
        tree = run.cycle.capture()
        run.audit(tree.tree_key)
    except (OSError, ValueError, GitError) as exc:
        return f"guard/capture/audit failed: {exc}"
    if (failure := await _reverify(run, tree, pass_number)) is not None:
        return failure
    if pass_number > 1 or _matches(heal.runs[-1], run, tree):
        return tree, mutated, False
    if (failure := await _retest(run, heal)) is not None:
        return failure
    return tree, mutated, True


async def _stabilize(run: FixRun, heal: HealResult) -> int | None:
    for pass_number in range(1, _PASSES + 1):
        result = await _pass(run, heal, pass_number)
        if isinstance(result, str):
            return _unstable(run, result, pass_number)
        tree, mutated, reran = result
        if pass_number == 1 and (mutated or reran):
            continue
        evidence = heal.runs[-1]
        proceed = isinstance(evidence, TestPassed) or heal.outcome == "ignored"
        if mutated or not run.cycle.verified(tree.tree_key) or not _matches(evidence, run, tree) or not proceed:
            return _unstable(run, "post-test tree did not stabilize", pass_number)
        return _capture(run, tree, evidence)
    return _unstable(run, "post-test pass bound exhausted", _PASSES)


def _capture(run: FixRun, tree: RetainedTree, evidence: TestRun) -> int | None:
    """The finalized tree and the evidence that validated it become one commit authorization."""
    try:
        (run.dd.parent / "recommended.patch").write_bytes(tree.patch)
        run.record.recommended_capture = {"capture_point": "post_test", "tree_key": tree.tree_key,
                           "evidence_key": run.cycle.evidence_key(tree.tree_key)}
        run.record_outcomes(tree.tree_key)
    except OSError as exc:
        return _unstable(run, f"recommended capture failed: {exc}", None)
    run.cycle.retained = tree
    run.cycle.test_evidence = evidence if isinstance(evidence, TestPassed) else None
    return None


def _push_verdict(run: FixRun, receipt: PushReceipt, started_at: str, diagnostic: str | None = None) -> None:
    run.write(FixArtifact.PUSH_VERDICT, {
        "session_id": run.cycle.session_id, "status": "failed" if diagnostic else "succeeded",
        **receipt.model_dump(mode="json"), "started_at": started_at, "updated_at": now_iso(),
        "diagnostic": None if diagnostic is None else redact_structured_text(diagnostic)[:2_000]})


async def _commit(run: FixRun) -> int | None:
    """Stage the finalized retained paths once, then commit and push them through ordinary hooks."""
    cycle, tree = run.cycle, run.cycle.retained
    assert tree is not None, "stabilization finalizes the retained tree"
    assert run.recipe is not None
    started = now_iso()
    resolved = [item for item in run.items if isinstance(run.record.outcomes.get(item["item_uid"]), FixResolved)]
    try:
        for path in sorted(tree.paths):
            cycle.footprint.record(FixFootprintEvent(action="stage", path=path, origin="staging", phase="commit",
                                                     reason="final retained path selected for the validated index"))
        run.audit(tree.tree_key)
        run.receipt = await commit_push(cycle, tree, run.recipe, resolved)
        if run.receipt is not None:
            _push_verdict(run, run.receipt, started)
    except PushAttemptError as exc:
        try:
            _push_verdict(run, exc.receipt, started, str(exc))
        except OSError as artifact_exc:
            ui.print_error(agent.console, "Push verdict persistence failed", str(artifact_exc))
        ui.print_error(agent.console, "Commit/Push Failed", str(exc))
        return 1
    except Exception as exc:  # noqa: BLE001 - every commit failure stops the run with its message
        ui.print_error(agent.console, "Commit/Push Failed", str(exc))
        return 1
    return None


def _target(run: FixRun, receipt: PushReceipt) -> RemoteCITarget:
    """Bind the pushed repository and branch to the one configured pull request."""
    target, work = run.session.target, run.session.work
    if target.repo is None or RepoId.parse(target.repo) is None or not target.pr_number:
        raise GitError("remote CI requires a configured GitHub base repository and pull request number")
    pr = find_pr_by_number(work.repo, target.pr_number, client=GitHubClient(run.session.github.auth))
    if pr is None or pr.head_repo is None or receipt.pushed_repository is None:
        raise GitError(f"pull request #{target.pr_number} or its head repository is unavailable")
    expected = {"configured base repository": (target.repo.lower(), f"{pr.owner}/{pr.repo}".lower()),
                "base ref": (work.base_branch, pr.base_ref), "head ref": (receipt.branch, pr.head_ref),
                "head repository": (receipt.pushed_repository.lower(), pr.head_repo.lower())}
    if mismatched := [name for name, (wanted, actual) in expected.items() if wanted != actual]:
        raise GitError(f"remote CI identity does not match the pushed target: {', '.join(mismatched)}")
    return RemoteCITarget(base_repository=f"{pr.owner}/{pr.repo}", base_ref=pr.base_ref, head_repository=pr.head_repo,
                          head_ref=pr.head_ref, pr_number=pr.number, pr_url=pr.url, remote=receipt.remote,
                          pushed_sha=receipt.sha)


def report_ci(outcome: RemoteCIOutcome) -> None:
    """Render only normalized GitHub evidence."""
    console, evidence = agent.console, outcome.evidence
    ui.print_info(console, f"Remote CI result: {outcome.status} — {outcome.reason}")
    if evidence is not None:
        for label, names in (("Failing", evidence.failing), ("Pending", evidence.pending),
                             ("Missing", evidence.missing),
                             ("Advisory not green", [o.context for o in evidence.advisory if o.state != "pass"])):
            if names:
                ui.print_warning(console, f"{label} CI: {', '.join(names)}")
        for url in evidence.urls:
            ui.print_info(console, f"CI details: {url}")
    if outcome.status in ("passed", "no_ci"):
        ui.print_success(console, "Exact pushed-SHA remote CI passed." if outcome.status == "passed"
                         else "Remote CI was observably not configured.")


async def _remote_ci(run: FixRun) -> int | None:
    """Wait for the exact pushed SHA's CI, recording every complete poll; anything but green fails."""
    assert run.receipt is not None
    started, polls = now_iso(), 0

    def publish(outcome: RemoteCIOutcome) -> None:
        nonlocal polls
        polls += 1
        run.write(FixArtifact.REMOTE_CI_VERDICT, {"session_id": run.cycle.session_id, "started_at": started,
                                                  "updated_at": now_iso(), "polls": polls,
                                                  **outcome.model_dump(mode="json")})

    interrupted: BaseException | None = None
    try:
        async with phase_scope(DaydreamPhase.REMOTE_CI, host=True) as phase:
            try:
                target = _target(run, run.receipt)
            except (GitError, ValueError) as exc:
                outcome = make_outcome("unavailable", "remote CI target identity is unavailable", diagnostic=str(exc))
                publish(outcome)
            else:
                ui.print_info(agent.console, f"Verifying remote CI for {target.base_repository} PR "
                                             f"#{target.pr_number} at {target.pushed_sha}")
                try:
                    outcome = await remote_wait.wait(target, auth=run.session.github.auth, publish=publish)
                except (anyio.get_cancelled_exc_class(), KeyboardInterrupt) as exc:
                    # Re-raised after the scope closes, so the phase ends as cancelled, not as a failed body.
                    interrupted, outcome = exc, make_outcome("cancelled", "remote CI verification was interrupted")
            phase.stop_reason = outcome.status
    except OSError as exc:
        ui.print_error(agent.console, "Remote CI verification failed", str(exc))
        return 1
    if interrupted is not None:
        raise interrupted
    report_ci(outcome)
    return None if outcome.status in ("passed", "no_ci") else 1


async def finish(run: FixRun) -> int:
    """Test, then commit (on the fix backend), then remote CI after a push."""
    code = await step(run, "test", _test)
    if code is None:
        code = await step(run, "commit", _commit, phase="fix")
    if code is None and run.receipt is not None:
        code = await step(run, "remote-ci", _remote_ci)
    return code or 0

"""Test and heal, stabilize the retained tree, commit and push it, then wait for exact pushed-SHA CI.

Stabilization runs at most two guard passes: a pass that changed the tree, or had to
rerun the suite, earns exactly one more. Only passing (or explicitly ignored, unrepaired)
evidence whose input and output tree equal the final retained tree lets the commit run.
``TreeGuard`` stages that tree once and proves after every hook that the commit, index and
worktree still hold exactly it. Passing test evidence is reused only when its ``ExecutionKey``
equals the gate's target; otherwise the suite runs for real.
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING

import anyio

import daydream
from daydream import agent, ui
from daydream.clock import now_iso
from daydream.evidence.lifecycle import phase_scope
from daydream.evidence.models import DaydreamPhase
from daydream.evidence.recorder import get_current_recorder
from daydream.fix.confine import FixFootprintEvent, confine
from daydream.fix.heal import Healer
from daydream.fix.models import (
    ExecutionKey,
    FixArtifact,
    FixVerdict,
    PushReceipt,
    ResolvedCommand,
    TestBlocked,
    TestPassed,
)
from daydream.fix.run import step, verify_tree
from daydream.fix.testing import head_sha, run_command, run_suite
from daydream.git import worktree_state as ws
from daydream.git.github import GitHubClient
from daydream.git.models import GitError, MissingPath, RegularPath, RepoId, RepoProvenance
from daydream.git.repo import GitRepo
from daydream.redaction import redact_structured_text
from daydream.remote_ci import RemoteCIOutcome, RemoteCITarget, wait as remote_wait
from daydream.review_publish.placement import find_pr_by_number
from daydream.run_context import resolve_run_context

if TYPE_CHECKING:
    from daydream.fix.confine import FixCycle, RetainedTree
    from daydream.fix.heal import HealResult
    from daydream.fix.models import FixItem, TestRecipe, TestRun
    from daydream.fix.run import FixRun
    from daydream.git.models import GitPathState


async def _test(run: FixRun) -> int | None:
    """The canonical suite with bounded repair; only a pass or an unrepaired ignore goes on to stabilize."""
    assert run.recipe is not None
    async with phase_scope(DaydreamPhase.TEST):
        try:
            heal = await Healer(cycle=run.cycle, recipe=run.recipe, backend=run.session.backend_for("fix"),
                                items=run.findings, handoff=FixArtifact.HANDOFF.at(run.dd),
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
    return any(verdict.verdict == "regressed" or (verdict.actionable and getattr(
        previous.get(uid), "verdict", None) not in ("unresolved", "wrong_target")) for uid, verdict in current.items())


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
    if isinstance(evidence, TestBlocked):
        heal.outcome = "blocked"
        run.record_tests(heal.outcome, heal.runs, heal)
        return f"final test could not run: {evidence.command.message}"
    # A repaired tree proceeds only on a passing suite; a red one only on a fresh interactive decision.
    context = resolve_run_context()
    heal.outcome = "passed" if isinstance(evidence, TestPassed) else "ignored" if (
        not heal.repairs and context.policy.assume is None and context.confirm(
            safe_default=False, question="Final no-heal validation is still red. Ignore and continue? [y/N]",
            default="n", console=agent.console)) else "failed"
    run.record_tests(heal.outcome, heal.runs, heal)
    return None


async def _pass(run: FixRun, pass_number: int) -> tuple[RetainedTree, bool] | str:
    """Guard, capture, audit and re-verify a tree the verifier has not judged; a failure is a reason string."""
    try:
        mutated = confine(run.cycle, phase="post_test", round_number=pass_number)
        tree = run.cycle.capture()
        run.audit(tree.tree_key)
    except (OSError, ValueError, GitError) as exc:
        return f"guard/capture/audit failed: {exc}"
    if run.cycle.verified(tree.tree_key):
        return tree, mutated
    try:
        previous = await verify_tree(run, tree, pass_number)
    except Exception as exc:  # noqa: BLE001 - reported as the stabilization failure
        return f"final verifier failed: {exc}"
    return "final verifier remains actionable" if _worsened(previous, run.record.outcomes) else (tree, mutated)


async def _stabilize(run: FixRun, heal: HealResult, pass_number: int = 1) -> int | None:
    """A first pass that changed the tree or needs a rerun earns exactly one more; the last pass must settle."""
    result = await _pass(run, pass_number)
    if isinstance(result, str):
        return _unstable(run, result, pass_number)
    tree, mutated = result
    settled = not mutated and _matches(heal.runs[-1], run, tree)
    if pass_number == 1 and not settled:
        if not _matches(heal.runs[-1], run, tree) and (failure := await _retest(run, heal)) is not None:
            return _unstable(run, failure, pass_number)
        return await _stabilize(run, heal, 2)
    if not settled or not (isinstance(heal.runs[-1], TestPassed) or heal.outcome == "ignored"):
        return _unstable(run, "post-test tree did not stabilize", pass_number)
    return _capture(run, tree, heal.runs[-1])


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


class PushAttemptError(GitError):
    """A push or its exact remote-ref verification failed; ``receipt`` names what was attempted."""

    def __init__(self, message: str, *, receipt: PushReceipt) -> None:
        super().__init__(message)
        self.receipt = receipt


def _index_projection(state: GitPathState) -> GitPathState:
    """Git keeps only the owner executable bit of a regular file's mode."""
    if isinstance(state, RegularPath):
        return state.model_copy(update={"mode": 0o100755 if state.mode & 0o100 else 0o100644})
    return state


@dataclass(frozen=True)
class TreeGuard:
    """The staged retained tree plus every worktree path a hook could disturb."""

    repo: Path
    sha_before: str
    retained: frozenset[str]
    staged: tuple[GitPathState, ...]
    watched: tuple[GitPathState, ...]

    @classmethod
    def stage(cls, cycle: FixCycle, tree: RetainedTree) -> TreeGuard:
        """Validate the untouched empty index and the retained states, then stage them once."""
        repo, git = cycle.work.repo, GitRepo(cycle.work.repo)
        if ws.snapshot_index(repo) != cycle.base.initial_index or cycle.base.initial_index.paths:
            raise GitError("Index changed during the fix cycle; refusing to stage")
        expected = tuple(sorted(tree.states, key=lambda state: os.fsencode(state.path)))
        if ws.snapshot_worktree_paths(repo, tree.paths) != expected:
            raise GitError("Worktree changed after retained-tree verification")
        sha_before = git.head_sha()
        watched = ws.snapshot_worktree_paths(
            repo, tree.paths | frozenset(git.confined_changed_paths(sha_before, runtime_artifacts=False)))
        git.stage_paths([Path(path) for path in sorted(tree.paths)])
        staged = ws.snapshot_index_paths(repo, tree.paths)
        if frozenset(ws.snapshot_index(repo).paths) != tree.paths or staged != tuple(map(_index_projection, expected)):
            raise GitError("Staged index does not match the retained tree")
        return cls(repo, sha_before, tree.paths, staged, watched)

    def _problem(self) -> str | None:
        git, expected = GitRepo(self.repo), {state.path: state for state in self.watched}
        if frozenset(git.changed_paths(self.sha_before, "HEAD")) != self.retained:
            return "Committed path set does not match the validated staged index"
        if ws.snapshot_commit_paths(self.repo, "HEAD", self.retained) != self.staged:
            return "Committed content does not match the validated staged index"
        if ws.snapshot_index(self.repo).paths:
            return "Commit hooks left staged index changes"
        ordered = sorted({*expected, *git.confined_changed_paths("HEAD", runtime_artifacts=False)}, key=os.fsencode)
        current = ws.snapshot_worktree_paths(self.repo, ordered)
        if current != tuple(expected.get(path, MissingPath(path=path)) for path in ordered):
            return "Commit or validation hooks changed the worktree"
        return None

    def verify(self, checked: str) -> None:
        """Fail closed when hooks altered the commit, left staged entries, or touched the worktree."""
        try:
            problem = self._problem()
        except GitError as exc:
            problem = str(exc)
        if problem is not None:
            raise GitError(f"Local commit {GitRepo(self.repo).head_sha()} was created, but {checked} validation "
                           f"failed; push blocked: {problem}")


def _argv(recipe: TestRecipe) -> tuple[str, ...]:
    if not isinstance(recipe.command, ResolvedCommand):
        raise GitError(recipe.command.message)
    return recipe.command.argv


async def _validate(cycle: FixCycle, tree: RetainedTree, recipe: TestRecipe, gate: str, head: str) -> None:
    """Reuse green evidence whose key equals this gate's target, else run the canonical suite; red raises."""
    target = ExecutionKey(session_id=cycle.session_id, argv=_argv(recipe), package=recipe.package,
                          tree_key=tree.tree_key, head_sha=head)
    evidence = None if cycle.test_evidence is None else cycle.test_evidence.reusable_key
    mismatched = ["evidence"] if evidence is None else [
        name for name in ExecutionKey.model_fields if getattr(evidence, name) != getattr(target, name)]
    if (recorder := get_current_recorder()) is not None:
        recorder.emit_phase_event(DaydreamPhase.COMMIT, "evidence_reuse",
                                  metadata={"gate": gate, "reused": not mismatched, "mismatched": mismatched})
    if not mismatched:
        ui.print_success(agent.console, f"Evidence reuse ({gate}): reused matching evidence")
        return
    ui.print_info(agent.console, f"Evidence reuse ({gate}): ran real validation ({', '.join(mismatched)})")
    if not (await run_command(target.argv, cwd=cycle.work.repo, wall_s=recipe.wall_s)).passed:
        raise RuntimeError(f"{gate} validation failed: the configured test command exited non-zero.")


def commit_message(items: list[FixItem], run_id: str) -> str:
    """A deterministic subject under 72 characters, the finding list, and run/version trailers."""
    first = items[0].description.strip() if items else ""
    subject = f"fix: {first[0].lower() + first[1:] if first else 'apply automated review fixes'}"[:71].rstrip()
    body = [f"- {item.file.strip()}: {item.description.strip()}"
            for item in sorted(items, key=lambda item: (item.file.strip(), item.description.strip()))]
    return "\n".join([subject, "", *body, "", f"Daydream-Run: {run_id}", f"Daydream-Version: {daydream.__version__}"])


async def _push(git: GitRepo) -> PushReceipt:
    """Push the current branch and prove the remote holds the exact captured commit."""
    branch = git.current_branch()
    if branch is None:
        raise GitError(f"Cannot push: {git.root} is in a detached-HEAD state with no current branch")
    sha, raw_remote = git.head_sha(), git.remote_url("origin")
    provenance = None if raw_remote is None else RepoProvenance.from_remote_url(raw_remote)
    repository = None if provenance is None else provenance.repository
    receipt = PushReceipt(remote="origin", branch=branch, sha=sha,
                          pushed_repository=None if repository is None else repository.slug.lower())
    async with phase_scope(DaydreamPhase.PUSH, host=True):
        try:
            git.push_branch(branch, remote="origin")
            moved = git.current_branch() != branch or git.head_sha() != sha or git.remote_url("origin") != raw_remote
            landed = not moved and git.remote_contains_commit(branch, sha, remote="origin")
        except GitError as exc:
            raise PushAttemptError(str(exc), receipt=receipt) from exc
    if moved:
        raise PushAttemptError("Push verification failed: local branch, HEAD, or remote URL changed during the "
                               "push", receipt=receipt)
    if not landed:
        raise PushAttemptError(f"Push verification failed: remote does not report refs/heads/{branch} at {sha}",
                               receipt=receipt)
    return receipt


async def commit_push(cycle: FixCycle, tree: RetainedTree, recipe: TestRecipe,
                      items: list[FixItem]) -> PushReceipt | None:
    """Commit and push the retained tree, or validate it uncommitted when the operator declines."""
    agent.console.print()
    git = GitRepo(cycle.work.repo)
    if not resolve_run_context().confirm(safe_default=False, question="Commit and push changes? [y/N]",
                                         default="n", console=agent.console):
        ui.print_dim(agent.console, "Skipping commit and push")
        await _validate(cycle, tree, recipe, "declined-commit", head_sha(cycle.work.repo))
        ui.print_success(agent.console, "Commit declined; post-fix validation passed (changes left uncommitted)")
        return None
    _argv(recipe)
    if not tree.paths:
        ui.print_info(agent.console, "Nothing to commit — no daydream changes")
        return None
    guard = TreeGuard.stage(cycle, tree)
    async with phase_scope(DaydreamPhase.COMMIT, host=True):
        git.commit_staged(commit_message(items, cycle.work.run_id))
    guard.verify("post-commit")
    # The repository's own pre-push hook always runs during the push; this only skips a redundant suite.
    if git.has_executable_pre_push_hook():
        async with phase_scope(DaydreamPhase.HOOK_RUN, host=True):
            await _validate(cycle, tree, recipe, "pre-push", guard.sha_before)
        guard.verify("post-hook")
    receipt = await _push(git)
    ui.print_success(agent.console, "Changes pushed; verifying remote CI...")
    return receipt


def _push_verdict(run: FixRun, receipt: PushReceipt, started_at: str, diagnostic: str | None = None) -> None:
    run.write(FixArtifact.PUSH_VERDICT, {
        "session_id": run.cycle.session_id, "status": "failed" if diagnostic else "succeeded",
        **receipt.model_dump(mode="json"), "started_at": started_at, "updated_at": now_iso(),
        "diagnostic": None if diagnostic is None else redact_structured_text(diagnostic)[:2_000]})


async def _commit(run: FixRun) -> int | None:
    """Stage the finalized retained paths once, then commit and push them through ordinary hooks."""
    cycle, tree, started = run.cycle, run.cycle.retained, now_iso()
    assert tree is not None, "stabilization finalizes the retained tree"
    assert run.recipe is not None
    resolved = [item for item in run.findings
                if (verdict := run.record.outcomes.get(item.item_uid)) is not None and not verdict.actionable]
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
    groups = () if evidence is None else (
        ("Failing", evidence.failing), ("Pending", evidence.pending), ("Missing", evidence.missing),
        ("Advisory not green", [o.context for o in evidence.advisory if o.state != "pass"]))
    for label, names in groups:
        if names:
            ui.print_warning(console, f"{label} CI: {', '.join(names)}")
    for url in () if evidence is None else evidence.urls:
        ui.print_info(console, f"CI details: {url}")
    if outcome.status in ("passed", "no_ci"):
        ui.print_success(console, "Exact pushed-SHA remote CI passed." if outcome.status == "passed"
                         else "Remote CI was observably not configured.")


async def _remote_ci(run: FixRun) -> int | None:
    """Wait for the exact pushed SHA's CI, recording every complete poll; anything but green fails."""
    assert run.receipt is not None
    started, polls = now_iso(), [0]

    def publish(outcome: RemoteCIOutcome) -> None:
        polls[0] += 1
        run.write(FixArtifact.REMOTE_CI_VERDICT, {"session_id": run.cycle.session_id, "started_at": started,
                                                  "updated_at": now_iso(), "polls": polls[0],
                                                  **outcome.model_dump(mode="json")})

    interrupted: BaseException | None = None
    try:
        async with phase_scope(DaydreamPhase.REMOTE_CI, host=True) as phase:
            try:
                target = _target(run, run.receipt)
                ui.print_info(agent.console, f"Verifying remote CI for {target.base_repository} PR "
                                             f"#{target.pr_number} at {target.pushed_sha}")
                outcome = await remote_wait.wait(target, auth=run.session.github.auth, publish=publish)
            except (GitError, ValueError) as exc:
                outcome = RemoteCIOutcome(status="unavailable", reason="remote CI target identity is unavailable",
                                          diagnostic=str(exc))
                publish(outcome)
            except (anyio.get_cancelled_exc_class(), KeyboardInterrupt) as exc:
                # Re-raised after the scope closes, so the phase ends as cancelled, not as a failed body.
                interrupted, outcome = exc, RemoteCIOutcome(status="cancelled",
                                                            reason="remote CI verification was interrupted")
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

"""Commit exactly the retained, tested tree through ordinary Git hooks, then push it verifiably.

``TreeGuard`` stages the retained paths once and proves after every hook that the commit,
index and worktree still hold exactly that tree. Passing test evidence is reused only
when its ``ExecutionKey`` equals the gate's target; otherwise the suite runs for real.
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any

import daydream
from daydream import agent, ui
from daydream.evidence.lifecycle import phase_scope
from daydream.evidence.models import DaydreamPhase
from daydream.evidence.recorder import get_current_recorder
from daydream.fix.models import ExecutionKey, PushReceipt, ResolvedCommand
from daydream.fix.testing import head_sha, run_command
from daydream.git import worktree_state as ws
from daydream.git.models import GitError, MissingPath, RegularPath, RepoProvenance
from daydream.git.repo import GitRepo
from daydream.run_context import resolve_run_context

if TYPE_CHECKING:
    from daydream.fix.confine import FixCycle, RetainedTree
    from daydream.fix.models import TestRecipe
    from daydream.git.models import GitPathState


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
        if frozenset(state.path for state in expected) != tree.paths:
            raise GitError("Retained path set does not match retained tree states")
        if ws.snapshot_worktree_paths(repo, tree.paths) != expected:
            raise GitError("Worktree changed after retained-tree verification")
        sha_before = git.head_sha()
        watched = tree.paths | frozenset(git.confined_changed_paths(sha_before, runtime_artifacts=False))
        watched_states = ws.snapshot_worktree_paths(repo, watched)
        git.stage_paths([Path(path) for path in sorted(tree.paths)])
        if frozenset(ws.snapshot_index(repo).paths) != tree.paths:
            raise GitError("Staged index path set does not match the retained path set")
        staged = ws.snapshot_index_paths(repo, tree.paths)
        if staged != tuple(map(_index_projection, expected)):
            raise GitError("Staged index content does not match the retained tree")
        return cls(repo, sha_before, tree.paths, staged, watched_states)

    def _problem(self) -> str | None:
        git = GitRepo(self.repo)
        if frozenset(git.changed_paths(self.sha_before, "HEAD")) != self.retained:
            return "Committed path set does not match the validated staged index"
        if ws.snapshot_commit_paths(self.repo, "HEAD", self.retained) != self.staged:
            return "Committed content does not match the validated staged index"
        if ws.snapshot_index(self.repo).paths:
            return "Commit hooks left staged index changes"
        expected = {state.path: state for state in self.watched}
        ordered = sorted(set(expected) | set(git.confined_changed_paths("HEAD", runtime_artifacts=False)),
                         key=os.fsencode)
        if ws.snapshot_worktree_paths(self.repo, ordered) != tuple(
                expected.get(path, MissingPath(path=path)) for path in ordered):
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


def _reused(cycle: FixCycle, tree: RetainedTree, recipe: TestRecipe, *, gate: str, head: str) -> bool:
    """Whether the finalized passing evidence's key equals this gate's target, recorded either way."""
    target = ExecutionKey(session_id=cycle.session_id, argv=_argv(recipe), package=recipe.package,
                          tree_key=tree.tree_key, head_sha=head)
    evidence = None if cycle.test_evidence is None else cycle.test_evidence.reusable_key
    mismatched = ["evidence"] if evidence is None else [
        name for name in ExecutionKey.model_fields if getattr(evidence, name) != getattr(target, name)]
    recorder = get_current_recorder()
    if recorder is not None:
        recorder.emit_phase_event(DaydreamPhase.COMMIT, "evidence_reuse",
                                  metadata={"gate": gate, "reused": not mismatched, "mismatched": mismatched})
    if mismatched:
        ui.print_info(agent.console, f"Evidence reuse ({gate}): ran real validation ({', '.join(mismatched)})")
    else:
        ui.print_success(agent.console, f"Evidence reuse ({gate}): reused matching evidence")
    return not mismatched


async def _validate(cycle: FixCycle, tree: RetainedTree, recipe: TestRecipe, gate: str, head: str) -> None:
    """Reuse matching green evidence or run the canonical suite; red validation raises."""
    if _reused(cycle, tree, recipe, gate=gate, head=head):
        return
    result = await run_command(_argv(recipe), cwd=cycle.work.repo, wall_s=recipe.wall_s)
    if not result.passed:
        raise RuntimeError(f"{gate} validation failed: the configured test command exited non-zero.")


def commit_message(items: list[dict[str, Any]], run_id: str) -> str:
    """A deterministic subject under 72 characters, the finding list, and run/version trailers."""
    first = str(items[0].get("description") or "").strip() if items else ""
    subject = f"fix: {first[0].lower() + first[1:] if first else 'apply automated review fixes'}"
    subject = subject[:71].rstrip() if len(subject) >= 72 else subject
    rows = sorted((str(i.get("file", "")).strip(), str(i.get("description", "")).strip()) for i in items)
    body = [f"- {': '.join(part for part in row if part)}" for row in rows if any(row)]
    return "\n".join([subject, "", *body, "", f"Daydream-Run: {run_id}", f"Daydream-Version: {daydream.__version__}"])


async def _push(git: GitRepo) -> PushReceipt:
    """Push the current branch and prove the remote holds the exact captured commit."""
    branch = git.current_branch()
    if branch is None:
        raise GitError(f"Cannot push: {git.root} is in a detached-HEAD state with no current branch")
    sha, raw_remote = git.head_sha(), git.remote_url("origin")
    provenance = None if raw_remote is None else RepoProvenance.from_remote_url(raw_remote)
    slug = None if provenance is None or provenance.repository is None else provenance.repository.slug.lower()
    receipt = PushReceipt(remote="origin", branch=branch, sha=sha, pushed_repository=slug)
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
                      items: list[dict[str, Any]]) -> PushReceipt | None:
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

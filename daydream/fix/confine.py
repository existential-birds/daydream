"""One accepted fix cycle's baseline, its retained tree, and run-wide mutation confinement.

``stable_ref`` (HEAD plus pre-gate tracked edits) is the authority for attribution,
rollback and test identity; commit selection is relative to the original HEAD.
Confinement restores every edit outside the run's authorized footprint, every edit to
existing generated output, and all protected pre-existing untracked and gitlink state,
leaving the index byte-identical. It is the only generated-file guard.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, Literal

from daydream.config import REVIEW_OUTPUT_FILE
from daydream.fix.footprint import AuthorizedFixFootprint, FixFootprintEvent
from daydream.generated_files import is_generated_file, related_manifest_paths
from daydream.git import worktree_state as ws
from daydream.git.models import GitError, GitPathState, PathAbsentError
from daydream.git.repo import GitRepo
from daydream.quote_scrub import scrub_smart_quotes_changed_files

if TYPE_CHECKING:
    from pathlib import Path

    from daydream.fix.models import TestPassed
    from daydream.workspace import WorkContext


def require_empty_index(work: WorkContext) -> ws.IndexSnapshot:
    """Capture the pre-run index, rejecting any staged entry before mutation."""
    snapshot = ws.snapshot_index(work.repo)
    if snapshot.paths:
        raise GitError("Cannot start the fix cycle with staged changes. Unstage or commit "
                       "them first; Daydream did not modify the worktree.")
    return snapshot


@dataclass(frozen=True)
class RetainedTree:
    """The authorized patch relative to HEAD plus the run-relative full tree key."""

    paths: frozenset[str]
    states: tuple[GitPathState, ...]
    tree_key: str
    patch: bytes

    @property
    def verifier_patch(self) -> str:
        return self.patch.decode("utf-8", errors="replace")


@dataclass(frozen=True)
class Baseline:
    """The tree the cycle started from: a stash-or-HEAD ref, HEAD, the empty index and owner-held paths."""

    stable_ref: str
    stable_head: str
    initial_index: ws.IndexSnapshot
    preexisting_untracked: dict[str, GitPathState]
    preexisting_gitlinks: tuple[GitPathState, ...]


@dataclass
class FixCycle:
    """One accepted fix gate's stable baseline, authorization and latest evidence."""

    work: WorkContext
    session_id: str
    base: Baseline
    footprint: AuthorizedFixFootprint
    retained: RetainedTree | None = None
    test_evidence: TestPassed | None = None
    verified_tree: tuple[str, int] | None = None
    targets: dict[str, str] = field(default_factory=dict)

    @classmethod
    def open(cls, work: WorkContext, session_id: str, *, reviewed: set[str], items: list[dict[str, Any]]) -> FixCycle:
        """Snapshot the baseline and build the footprint; any failure leaves the tree untouched."""
        initial_index = require_empty_index(work)
        git = GitRepo(work.repo)
        head = git.head_sha()
        base = Baseline(stable_ref=git.stash_create() or head, stable_head=head, initial_index=initial_index,
                        preexisting_untracked=ws.snapshot_untracked_paths(work.repo, include_runtime_artifacts=False),
                        preexisting_gitlinks=ws.snapshot_worktree_gitlinks(work.repo))
        return cls(work=work, session_id=session_id, base=base,
                   footprint=AuthorizedFixFootprint.build(work.repo, reviewed, items))

    def tree_key(self) -> str:
        """The full run-relative delta key, including untracked additions and gitlinks."""
        return ws.tree_key(ws.snapshot_worktree_delta(
            self.work.repo, self.base.stable_ref, preexisting_untracked=self.base.preexisting_untracked,
            preexisting_gitlinks=self.base.preexisting_gitlinks))

    def evidence_key(self, tree_key: str) -> dict[str, object]:
        return {"tree_key": tree_key, "policy_revision": self.footprint.policy_revision}

    def capture(self) -> RetainedTree:
        """Capture the authorized HEAD delta; pre-existing untracked owner files are never enrolled."""
        changed = set(GitRepo(self.work.repo).confined_changed_paths(self.base.stable_head))
        paths = frozenset((changed & self.footprint.run_allowed_paths) - set(self.base.preexisting_untracked))
        return RetainedTree(paths=paths, states=ws.snapshot_worktree_paths(self.work.repo, paths),
                            tree_key=self.tree_key(),
                            patch=ws.build_recommended_patch_strict(self.work.repo, self.base.stable_head, paths))

    def verified(self, tree_key: str) -> bool:
        """Whether the verifier already judged this tree under the current policy revision."""
        return self.verified_tree == (tree_key, self.footprint.policy_revision)

    def mark_verified(self, tree_key: str) -> None:
        self.verified_tree = (tree_key, self.footprint.policy_revision)


def restore_generated(cycle: FixCycle, *, phase: str, round_number: int | None) -> list[str]:
    """Restore edits to existing generated output and its lockfile manifests; approve new generated files."""
    git, restores = GitRepo(cycle.work.repo), set[str]()
    for path in git.confined_changed_paths(cycle.base.stable_ref):
        if path.startswith(".daydream/") or path == REVIEW_OUTPUT_FILE:
            continue
        try:
            baseline = git.show(cycle.base.stable_ref, path)
        except PathAbsentError:
            current = cycle.work.repo / path
            if current.is_file() and is_generated_file(path, current.read_bytes()):
                cycle.footprint.widen(cycle.work.repo, FixFootprintEvent(
                    action="approve_generated", path=path, origin="generated", phase=phase, round_number=round_number,
                    reason="new generated output approved by generated-file policy"))
            continue
        if is_generated_file(path, baseline):
            restores.update((path, *related_manifest_paths(path)))
    if restores:
        ws.restore_worktree_paths_from_ref(cycle.work.repo, cycle.base.stable_ref, sorted(restores))
        for path in sorted(restores):
            cycle.footprint.record(FixFootprintEvent(
                action="restore", path=path, origin="guard", phase=phase, round_number=round_number,
                reason="restored an edit to existing generated output or its manifest"))
    return sorted(restores)


def _protected_state(repo: Path, cycle: FixCycle, untracked: dict[str, GitPathState]) -> dict[str, GitPathState]:
    return {path: untracked[path] if path in untracked else ws.snapshot_worktree_paths(repo, [path])[0]
            for path in cycle.base.preexisting_untracked}


def _residuals(cycle: FixCycle) -> tuple[set[str], set[str], set[str], set[str]]:
    """Out-of-footprint tracked and new paths, mutated protected untracked state, mutated gitlinks."""
    repo, allowed = cycle.work.repo, cycle.footprint.run_allowed_paths
    gitlinks = {state.path: state for state in cycle.base.preexisting_gitlinks}
    current_links = {state.path: state for state in ws.snapshot_worktree_paths(repo, gitlinks)}
    untracked = ws.snapshot_untracked_paths(repo, include_runtime_artifacts=False)
    protected = _protected_state(repo, cycle, untracked)
    # A pre-run checkout different from its superproject entry is owner state unless the run changed it.
    unchanged_links = {path for path, state in gitlinks.items() if current_links[path] == state}
    tracked = set(GitRepo(repo).changed_paths(cycle.base.stable_ref)) - allowed - unchanged_links
    new = set(untracked) - set(cycle.base.preexisting_untracked) - allowed
    mutated = {path for path, state in cycle.base.preexisting_untracked.items() if protected[path] != state}
    return tracked, new, mutated, set(gitlinks) - unchanged_links - allowed


def _reason(cycle: FixCycle, path: str, new: set[str]) -> tuple[Literal["remove", "restore"], str]:
    if path in new and path not in cycle.base.preexisting_untracked:
        return "remove", "removed a new untracked path outside the authorized run footprint"
    if path in cycle.base.preexisting_untracked:
        return "restore", "restored protected pre-existing untracked state"
    if path in {state.path for state in cycle.base.preexisting_gitlinks}:
        return "restore", "restored protected pre-existing gitlink checkout"
    return "restore", "restored tracked content outside the authorized run footprint"


def enforce_footprint(cycle: FixCycle, *, phase: str, round_number: int | None) -> bool:
    """Restore every run-external edit while preserving authorized siblings; return whether anything moved."""
    repo, index_before = cycle.work.repo, ws.snapshot_index(cycle.work.repo)
    tracked, new, mutated, links = _residuals(cycle)
    to_restore = tracked | new | mutated | links
    if to_restore:
        gitlinks = {state.path: state for state in cycle.base.preexisting_gitlinks}
        rollback = ws.WorktreeRollbackSnapshot(
            ref=cycle.base.stable_ref, index=index_before,
            path_states=(*ws.snapshot_commit_paths(repo, cycle.base.stable_ref,
                                                   tracked - set(cycle.base.preexisting_untracked) - set(gitlinks)),
                         *(gitlinks[path] for path in links)),
            # A protected untracked file the run staged is restored from its own bytes, never deleted.
            untracked={path: cycle.base.preexisting_untracked[path]
                       for path in mutated | (tracked & set(cycle.base.preexisting_untracked))})
        ws.restore_group_from_snapshot(repo, rollback, to_restore)
        for path in sorted(to_restore, key=lambda value: value.encode("utf-8", "surrogateescape")):
            action, reason = _reason(cycle, path, new)
            cycle.footprint.record(FixFootprintEvent(action=action, path=path, origin="guard", phase=phase,
                                                     round_number=round_number, reason=reason))
    if ws.snapshot_index(repo) != index_before:
        raise GitError("scope enforcement changed the repository index")
    if any(_residuals(cycle)):
        raise GitError("scope enforcement left paths outside the authorized run footprint or protected state")
    return bool(to_restore)


def confine(cycle: FixCycle, *, phase: str, round_number: int | None) -> bool:
    """Generated-file guard, footprint enforcement, then quote scrub; return whether the tree changed."""
    before = cycle.tree_key()
    restored = restore_generated(cycle, phase=phase, round_number=round_number)
    moved = enforce_footprint(cycle, phase=phase, round_number=round_number)
    changed = set(GitRepo(cycle.work.repo).confined_changed_paths(cycle.base.stable_ref))
    retained = changed & cycle.footprint.run_allowed_paths
    scrub_smart_quotes_changed_files(cycle.work.repo, sorted(retained - set(cycle.base.preexisting_untracked)),
                                     pre_fix_ref=cycle.base.stable_ref)
    return bool(restored) or moved or before != cycle.tree_key()

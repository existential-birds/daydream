"""Disposable fixer repositories and the join-before-publication write boundary."""

from __future__ import annotations

import stat
import tempfile
from contextlib import asynccontextmanager
from dataclasses import replace
from pathlib import Path
from typing import TYPE_CHECKING

from daydream.fix.footprint import FixFootprintEvent
from daydream.git.models import GitError, MissingPath
from daydream.git.repo import GitRepo
from daydream.git.worktree_state import (
    WorktreeRollbackSnapshot,
    copy_worktree_paths,
    restore_group_worktree_from_snapshot,
    restore_raw_index,
    snapshot_ignored_owner_paths,
    snapshot_index,
    snapshot_raw_index,
    snapshot_untracked_paths,
    snapshot_worktree_paths,
    writable_copy,
)

if TYPE_CHECKING:
    from collections.abc import AsyncIterator, Iterable

    from daydream.fix.footprint import AuthorizedFixFootprint
    from daydream.workspace import WorkContext


def _real_directories(root: Path, paths: Iterable[str]) -> dict[str, int]:
    """Every parent directory of ``paths`` with its mode; a non-directory ancestor fails closed."""
    directories: dict[str, int] = {}
    for path in paths:
        for ancestor in (root / path).parents:
            if ancestor == root:
                break
            try:
                metadata = ancestor.lstat()
            except FileNotFoundError:
                continue
            if not stat.S_ISDIR(metadata.st_mode):
                raise GitError("fix baseline ancestor is not a real directory")
            directories[str(ancestor.relative_to(root))] = stat.S_IMODE(metadata.st_mode)
    return directories


class FixIsolationRound:
    """Keep every fix group away from shared source and index state.

    Not a filesystem sandbox: a shell may address the original checkout, so the parent
    is restored after *all* agents join and before any group's authorized result is
    imported. Failed or cancelled groups never publish their disposable checkout.
    """

    def __init__(self, work: WorkContext, footprint: AuthorizedFixFootprint) -> None:
        self.work, self.footprint = work, footprint
        self._temporary = tempfile.TemporaryDirectory(prefix="daydream-fix-")
        self.root = Path(self._temporary.name).resolve()
        self.template = self.root / "baseline"
        self._published: list[tuple[Path, frozenset[str]]] = []
        try:
            self._raw_index = snapshot_raw_index(work.repo)
            git = GitRepo(work.repo)
            untracked = {**snapshot_untracked_paths(work.repo, include_runtime_artifacts=False),
                         **snapshot_ignored_owner_paths(work.repo)}
            paths = {*git.ls_files(), *git.tree_paths("HEAD")}
            self.parent = WorktreeRollbackSnapshot(
                ref=git.head_sha(), index=snapshot_index(work.repo),
                path_states=snapshot_worktree_paths(work.repo, paths, allow_leaf_symlink=True), untracked=untracked)
            self._directories = _real_directories(work.repo, (*paths, *untracked))
            writable_copy(work.repo, self.template, include_untracked=True)
        except BaseException:
            self._temporary.cleanup()
            raise

    def create_group(self, paths: Iterable[str]) -> tuple[WorkContext, WorktreeRollbackSnapshot]:
        """An independently writable repository at the round baseline, with its rollback point."""
        destination = self.root / str(len(list(self.root.iterdir())))
        writable_copy(self.template, destination, include_untracked=True)
        snapshot = WorktreeRollbackSnapshot(
            ref=GitRepo(destination).head_sha(), index=snapshot_index(destination),
            path_states=snapshot_worktree_paths(destination, paths, allow_leaf_symlink=True),
            untracked=snapshot_untracked_paths(destination, include_runtime_artifacts=False))
        return replace(self.work, repo=destination, is_ephemeral=True), snapshot

    def retain_group(self, repo: Path, paths: frozenset[str], snapshot: WorktreeRollbackSnapshot) -> None:
        """Queue a successful group's assigned paths; audit everything else it wrote as discarded."""
        admitted = paths - set(self.parent.untracked)
        self.audit_group(repo, snapshot, admitted=admitted)
        self._published.append((repo, admitted))

    def audit_group(self, repo: Path, snapshot: WorktreeRollbackSnapshot, *,
                    admitted: frozenset[str] = frozenset()) -> None:
        """Record discarded writes even when a group never succeeds."""
        baseline = {state.path: state for state in (
            *self.parent.path_states, *snapshot.path_states, *snapshot.untracked.values())}
        changed = GitRepo(repo).confined_changed_paths(snapshot.ref, runtime_artifacts=False)
        for state in snapshot_worktree_paths(repo, changed, allow_leaf_symlink=True):
            if state.path not in admitted and state != baseline.get(state.path, MissingPath(path=state.path)):
                self._audit(state.path, "discarded isolated fixer write outside its assigned footprint")

    def _audit(self, path: str, reason: str) -> None:
        self.footprint.record(FixFootprintEvent(action="restore", path=path, origin="guard", phase="fix_group",
                                                reason=reason))

    def restore_parent(self) -> None:
        """Undo direct parent writes, never following a replaced parent directory, then the raw index."""
        try:
            self._restore_directories()
            git = GitRepo(self.work.repo)
            paths = {*git.confined_changed_paths(self.parent.ref, runtime_artifacts=False), *self.parent.untracked,
                     *(state.path for state in self.parent.path_states),
                     *snapshot_ignored_owner_paths(self.work.repo)}
            baseline = {state.path: state for state in (*self.parent.path_states, *self.parent.untracked.values())}
            changed = {state.path for state in snapshot_worktree_paths(self.work.repo, paths, allow_leaf_symlink=True)
                       if state != baseline.get(state.path, MissingPath(path=state.path))}
            if changed:
                restore_group_worktree_from_snapshot(self.work.repo, self.parent, changed,
                                                     allow_leaf_type_replacement=True)
                for path in sorted(changed):
                    self._audit(path, "restored a direct parent write before importing isolated fixes")
        finally:
            restore_raw_index(self.work.repo, self._raw_index)

    def _restore_directories(self) -> None:
        for relative, mode in sorted(self._directories.items(), key=lambda item: (item[0].count("/"), item[0])):
            directory = self.work.repo / relative
            if directory.is_symlink() or (directory.exists() and not directory.is_dir()):
                directory.unlink()
                self._audit(relative, "removed replacement of a parent directory without following it")
            if not directory.exists():
                directory.mkdir(mode=mode)
            directory.chmod(mode)

    def publish(self) -> None:
        """Import only retained assigned states, after every writer has joined."""
        for source, paths in self._published:
            copy_worktree_paths(source, self.work.repo, paths)

    def close(self) -> None:
        self._temporary.cleanup()


@asynccontextmanager
async def isolated_round(work: WorkContext, footprint: AuthorizedFixFootprint) -> AsyncIterator[FixIsolationRound]:
    """Join isolated writers, restore direct parent writes, then import fixes; restoration also follows failure."""
    isolation = FixIsolationRound(work, footprint)
    try:
        try:
            yield isolation
        except BaseException as fanout_error:
            try:
                isolation.restore_parent()
                isolation.publish()
            except BaseException as restore_error:  # noqa: BLE001 - both failures are re-raised together
                raise BaseExceptionGroup("fix fan-out failed and parent restoration also failed",
                                         [fanout_error, restore_error]) from None
            raise
        isolation.restore_parent()
        isolation.publish()
    finally:
        isolation.close()

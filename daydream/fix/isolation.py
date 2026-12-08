"""Disposable fixer repositories and the join-before-publication write boundary."""

from __future__ import annotations

import stat
import tempfile
from contextlib import asynccontextmanager
from dataclasses import replace
from pathlib import Path
from typing import TYPE_CHECKING

from daydream.fix.confine import FixFootprintEvent
from daydream.git import worktree_state as ws
from daydream.git.models import GitError, MissingPath
from daydream.git.repo import GitRepo

if TYPE_CHECKING:
    from collections.abc import AsyncIterator, Iterable

    from daydream.fix.confine import AuthorizedFixFootprint
    from daydream.git.models import GitPathState
    from daydream.workspace import WorkContext


def _real_directories(root: Path, paths: Iterable[str]) -> dict[str, int]:
    """Every existing parent directory of ``paths`` with its mode; a non-directory ancestor fails closed."""
    directories: dict[str, int] = {}
    for ancestor in {parent for path in paths for parent in (root / path).parents if parent.is_relative_to(root)}:
        try:
            mode = ancestor.lstat().st_mode
        except FileNotFoundError:
            continue
        if not stat.S_ISDIR(mode):
            raise GitError("fix baseline ancestor is not a real directory")
        if ancestor != root:
            directories[str(ancestor.relative_to(root))] = stat.S_IMODE(mode)
    return directories


def _snapshot(repo: Path, paths: Iterable[str], untracked: dict[str, GitPathState]) -> ws.WorktreeRollbackSnapshot:
    return ws.WorktreeRollbackSnapshot(ref=GitRepo(repo).head_sha(), index=ws.snapshot_index(repo), untracked=untracked,
                                       path_states=ws.snapshot_worktree_paths(repo, paths, allow_leaf_symlink=True))


def _changed(repo: Path, paths: Iterable[str], baseline: Iterable[GitPathState]) -> list[str]:
    """The ``paths`` whose current state differs from ``baseline`` (a path absent there was missing)."""
    known = {state.path: state for state in baseline}
    return [state.path for state in ws.snapshot_worktree_paths(repo, paths, allow_leaf_symlink=True)
            if state != known.get(state.path, MissingPath(path=state.path))]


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
        self._published: list[tuple[Path, frozenset[str]]] = []
        try:
            self._raw_index = ws.snapshot_raw_index(work.repo)
            git = GitRepo(work.repo)
            untracked = {**ws.snapshot_untracked_paths(work.repo, include_runtime_artifacts=False),
                         **ws.snapshot_ignored_owner_paths(work.repo)}
            paths = {*git.ls_files(), *git.tree_paths("HEAD")}
            self.parent = _snapshot(work.repo, paths, untracked)
            self._directories = _real_directories(work.repo, (*paths, *untracked))
            ws.writable_copy(work.repo, self.root / "baseline", include_untracked=True)
        except BaseException:
            self._temporary.cleanup()
            raise

    def create_group(self, paths: Iterable[str]) -> tuple[WorkContext, ws.WorktreeRollbackSnapshot]:
        """An independently writable repository at the round baseline, with its rollback point."""
        destination = self.root / str(len(list(self.root.iterdir())))
        ws.writable_copy(self.root / "baseline", destination, include_untracked=True)
        untracked = ws.snapshot_untracked_paths(destination, include_runtime_artifacts=False)
        return replace(self.work, repo=destination, is_ephemeral=True), _snapshot(destination, paths, untracked)

    def retain_group(self, repo: Path, paths: frozenset[str], snapshot: ws.WorktreeRollbackSnapshot) -> None:
        """Queue a successful group's assigned paths; audit everything else it wrote as discarded."""
        admitted = paths - set(self.parent.untracked)
        self.audit_group(repo, snapshot, admitted=admitted)
        self._published.append((repo, admitted))

    def audit_group(self, repo: Path, snapshot: ws.WorktreeRollbackSnapshot, *,
                    admitted: frozenset[str] = frozenset()) -> None:
        """Record discarded writes even when a group never succeeds."""
        changed = GitRepo(repo).confined_changed_paths(snapshot.ref, runtime_artifacts=False)
        for path in _changed(repo, changed, (*self.parent.path_states, *snapshot.path_states,
                                             *snapshot.untracked.values())):
            if path not in admitted:
                self._audit(path, "discarded isolated fixer write outside its assigned footprint")

    def _audit(self, path: str, reason: str) -> None:
        self.footprint.record(FixFootprintEvent(action="restore", path=path, origin="guard", phase="fix_group",
                                                reason=reason))

    def restore_parent(self) -> None:
        """Undo direct parent writes, never following a replaced parent directory, then the raw index."""
        repo = self.work.repo
        try:
            for relative, mode in sorted(self._directories.items(), key=lambda item: (item[0].count("/"), item[0])):
                directory = repo / relative
                if directory.is_symlink() or (directory.exists() and not directory.is_dir()):
                    directory.unlink()
                    self._audit(relative, "removed replacement of a parent directory without following it")
                directory.mkdir(mode=mode, exist_ok=True)
                directory.chmod(mode)
            paths = {*GitRepo(repo).confined_changed_paths(self.parent.ref, runtime_artifacts=False),
                     *self.parent.untracked, *(state.path for state in self.parent.path_states),
                     *ws.snapshot_ignored_owner_paths(repo)}
            changed = _changed(repo, paths, (*self.parent.path_states, *self.parent.untracked.values()))
            if changed:
                ws.restore_group_worktree_from_snapshot(repo, self.parent, changed, allow_leaf_type_replacement=True)
            for path in sorted(changed):
                self._audit(path, "restored a direct parent write before importing isolated fixes")
        finally:
            ws.restore_raw_index(repo, self._raw_index)

    def publish(self) -> None:
        """Import only retained assigned states, after every writer has joined."""
        for source, paths in self._published:
            ws.copy_worktree_paths(source, self.work.repo, paths)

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

"""Exact worktree and index state for the fix loop: capture, compare, restore, present and copy.

States are binary-safe and content-addressed through the repository's own object store,
so a rollback needs no surviving checkout. Every observed path is proven confined to the
user's checkout before it is read, replaced or removed.
"""

from __future__ import annotations

import hashlib
import os
import shutil
import stat
from dataclasses import dataclass
from typing import TYPE_CHECKING

from pydantic import Field

from daydream.git.models import (
    GitError,
    GitlinkPath,
    GitPathState,
    MissingPath,
    RegularPath,
    SnapshotPreparationError,
    SymlinkPath,
    path_state,
)
from daydream.git.repo import GitRepo, is_runtime_artifact, literal, require_confined
from daydream.repo_config import StrictModel

if TYPE_CHECKING:
    from collections.abc import Iterable, Mapping
    from pathlib import Path

# Dependency installations and tool caches are runtime output, not owner source state.
_RUNTIME_DIRECTORIES = frozenset({
    ".daydream", ".git", ".venv", "venv", "node_modules", "__pycache__", ".pytest_cache", ".mypy_cache",
    ".ruff_cache", ".cache", ".tox", ".nox",
})


class IndexSnapshot(StrictModel):
    """A complete index tree plus the paths it changes relative to HEAD."""
    tree_sha: str
    paths: tuple[str, ...]


class WorktreeRollbackSnapshot(StrictModel):
    """One round's tracked, untracked and index rollback point."""
    ref: str
    index: IndexSnapshot
    path_states: tuple[GitPathState, ...] = ()
    untracked: dict[str, GitPathState] = Field(default_factory=dict)


@dataclass(frozen=True)
class RawIndexSnapshot:
    """Exact index bytes, including intent-to-add and entry flags."""
    content: bytes | None
    mode: int | None


def _write_blob(repo: GitRepo, content: bytes) -> str:
    oid = repo.run("hash-object", "-w", "--stdin", input=content, check="git hash-object failed").stdout
    return oid.decode().strip()


def _read_blob(repo: GitRepo, oid: str) -> bytes:
    return repo.run("cat-file", "blob", oid, retries=2, check="git cat-file blob failed").stdout


def _require_clean_gitlink(nested: Path) -> GitRepo:
    """A gitlink is only evidence or a restore target when its checkout has no extra content."""
    sub = GitRepo(nested)
    try:
        sub.assert_is_worktree()
    except GitError as exc:
        raise GitError("gitlink working tree is unavailable for exact evidence") from exc
    status = sub.run("status", "--porcelain=v1", "-z", "--untracked-files=all", "--ignore-submodules=none",
                     retries=2, check="could not inspect gitlink working tree")
    if status.stdout:
        raise GitError("dirty gitlink cannot provide commit-only evidence or be restored")
    return sub


def _worktree_state(repo: GitRepo, path: str, *, allow_leaf_symlink: bool) -> GitPathState:
    require_confined(repo.root, path, allow_leaf_symlink=allow_leaf_symlink)
    absolute = repo.root / path
    try:
        info = absolute.lstat()
    except FileNotFoundError:
        return MissingPath(path=path)
    except OSError as exc:
        raise GitError("could not inspect a confined worktree path") from exc
    if stat.S_ISLNK(info.st_mode):
        return SymlinkPath(path=path, digest=_write_blob(repo, os.fsencode(absolute.readlink())))
    if stat.S_ISDIR(info.st_mode) and [e.mode for e in repo.entries("ls-files", "--stage", "--", literal(path))] == [
            "160000"]:
        return GitlinkPath(path=path, digest=_require_clean_gitlink(absolute).head_sha())
    if not stat.S_ISREG(info.st_mode):
        raise GitError("unsupported worktree path type")
    try:
        fd = os.open(absolute, os.O_RDONLY | os.O_NOFOLLOW)
        with os.fdopen(fd, "rb") as stream:
            content = stream.read()
    except OSError as exc:
        raise GitError("could not read a confined worktree path") from exc
    # Actual permissions, so an untracked path entering the index keeps its identity.
    return RegularPath(path=path, mode=stat.S_IFREG | stat.S_IMODE(info.st_mode), digest=_write_blob(repo, content))


def snapshot_worktree_paths(repo: Path, paths: Iterable[str], *,
                            allow_leaf_symlink: bool = False) -> tuple[GitPathState, ...]:
    """Binary-safe worktree states for exact confined paths, in byte order."""
    git = GitRepo(repo)
    return tuple(_worktree_state(git, path, allow_leaf_symlink=allow_leaf_symlink)
                 for path in sorted(set(paths), key=os.fsencode))


def snapshot_untracked_paths(repo: Path, *, include_runtime_artifacts: bool = True) -> dict[str, GitPathState]:
    git = GitRepo(repo)
    return {path: _worktree_state(git, path, allow_leaf_symlink=True) for path in git.untracked()
            if include_runtime_artifacts or not is_runtime_artifact(path)}


def snapshot_ignored_owner_paths(repo: Path) -> dict[str, GitPathState]:
    """Ignored owner files (private to parent recovery), excluding generated runtime trees."""
    git = GitRepo(repo)
    return {path: _worktree_state(git, path, allow_leaf_symlink=True) for path in git.untracked(ignored=True)
            if not _RUNTIME_DIRECTORIES.intersection(path.split("/")[:-1]) and not is_runtime_artifact(path)}


def snapshot_worktree_gitlinks(repo: Path) -> tuple[GitPathState, ...]:
    """Every tracked gitlink's actual clean checked-out commit."""
    entries = GitRepo(repo).entries("ls-files", "--stage")
    return snapshot_worktree_paths(repo, [e.path for e in entries if e.mode == "160000" and e.stage == "0"])


def snapshot_worktree_delta(repo: Path, ref: str, *, preexisting_untracked: Mapping[str, GitPathState],
                            preexisting_gitlinks: tuple[GitPathState, ...] = ()) -> tuple[GitPathState, ...]:
    """Source delta from ``ref`` plus protected paths; runtime output never invalidates evidence."""
    git = GitRepo(repo)
    paths = (set(git.confined_changed_paths(ref, runtime_artifacts=False)) | set(preexisting_untracked)
             | {state.path for state in preexisting_gitlinks})
    return tuple(_worktree_state(git, path, allow_leaf_symlink=path in preexisting_untracked)
                 for path in sorted(paths, key=os.fsencode))


def _tree_states(repo: Path, args: tuple[str, ...], paths: Iterable[str]) -> tuple[GitPathState, ...]:
    unique = sorted(set(paths), key=os.fsencode)
    for path in unique:
        require_confined(repo, path, allow_leaf_symlink=True)
    found: dict[str, GitPathState] = {}
    for entry in GitRepo(repo).entries(*args, "--", *map(literal, unique)) if unique else ():
        if entry.path not in unique or entry.stage != "0":
            raise GitError("git returned an unexpected or unresolved tree-state entry")
        found[entry.path] = path_state(entry.path, int(entry.mode, 8), entry.oid)
    return tuple(found.get(path, MissingPath(path=path)) for path in unique)


def snapshot_index_paths(repo: Path, paths: Iterable[str]) -> tuple[GitPathState, ...]:
    return _tree_states(repo, ("ls-files", "--stage"), paths)


def snapshot_commit_paths(repo: Path, ref: str, paths: Iterable[str]) -> tuple[GitPathState, ...]:
    return _tree_states(repo, ("ls-tree", ref), paths)


def snapshot_index(repo: Path) -> IndexSnapshot:
    """The complete index tree, without changing the worktree."""
    git = GitRepo(repo)
    tree = git.read("write-tree", check=f"git write-tree failed in {repo}")
    paths = git.paths("diff", "--cached", "--name-only", "HEAD", "--", check=f"git diff --cached failed in {repo}")
    return IndexSnapshot(tree_sha=tree, paths=tuple(sorted(set(paths), key=os.fsencode)))


def snapshot_raw_index(repo: Path) -> RawIndexSnapshot:
    path = GitRepo(repo).git_path("index")
    try:
        return RawIndexSnapshot(path.read_bytes(), stat.S_IMODE(path.stat().st_mode))
    except FileNotFoundError:
        return RawIndexSnapshot(None, None)


def restore_raw_index(repo: Path, snapshot: RawIndexSnapshot) -> None:
    """Restore exact bytes under Git's ordinary exclusive index lock."""
    path = GitRepo(repo).git_path("index")
    lock = path.with_name(path.name + ".lock")
    try:
        descriptor = os.open(lock, os.O_WRONLY | os.O_CREAT | os.O_EXCL, snapshot.mode or 0o644)
    except OSError as exc:
        raise GitError("could not acquire index lock for exact restoration") from exc
    try:
        with os.fdopen(descriptor, "wb") as stream:
            stream.write(snapshot.content or b"")
        if snapshot.content is None:
            path.unlink(missing_ok=True)
        else:
            lock.replace(path)
    finally:
        lock.unlink(missing_ok=True)


def tree_key(states: Iterable[GitPathState]) -> str:
    """Hash a canonical, length-prefixed sequence of content-only path states."""
    digest = hashlib.sha256()
    for state in sorted(states, key=lambda item: os.fsencode(item.path)):
        mode = b"-" if state.mode is None else format(state.mode, "o").encode()
        digest_bytes = b"-" if state.digest is None else state.digest.encode()
        for value in (os.fsencode(state.path), state.state.encode(), mode, digest_bytes):
            digest.update(len(value).to_bytes(8, "big") + value)
    return digest.hexdigest()


def _remove_leaf(root: Path, path: str) -> None:
    require_confined(root, path, allow_leaf_symlink=True)
    absolute = root / path
    try:
        if absolute.is_dir() and not absolute.is_symlink():
            shutil.rmtree(absolute)
        else:
            absolute.unlink(missing_ok=True)
    except OSError as exc:
        raise GitError("could not remove confined worktree path") from exc


def _restore_state(repo: GitRepo, state: GitPathState, *, allow_type_replacement: bool) -> None:
    if isinstance(state, MissingPath):
        _remove_leaf(repo.root, state.path)
        return
    require_confined(repo.root, state.path,
                     allow_leaf_symlink=allow_type_replacement or isinstance(state, SymlinkPath))
    if isinstance(state, GitlinkPath):
        nested = _require_clean_gitlink(repo.root / state.path)
        nested.run("checkout", "--detach", state.digest, check=f"could not restore gitlink {state.path!r}")
        if nested.head_sha() != state.digest:
            raise GitError(f"gitlink {state.path!r} did not reach its captured commit")
        return
    content = _read_blob(repo, state.digest)
    _remove_leaf(repo.root, state.path)
    absolute = repo.root / state.path
    try:
        absolute.parent.mkdir(parents=True, exist_ok=True)
        if isinstance(state, SymlinkPath):
            absolute.symlink_to(os.fsdecode(content))
            return
        fd = os.open(absolute, os.O_WRONLY | os.O_CREAT | os.O_EXCL, stat.S_IMODE(state.mode))
        with os.fdopen(fd, "wb") as stream:
            stream.write(content)
        absolute.chmod(stat.S_IMODE(state.mode))
    except OSError as exc:
        raise GitError("could not restore confined worktree path") from exc


def restore_group_worktree_from_snapshot(repo: Path, snapshot: WorktreeRollbackSnapshot, paths: Iterable[str], *,
                                         allow_leaf_type_replacement: bool = False) -> None:
    """Restore requested paths from the snapshot (else its ref) without touching the index.

    Every gitlink is proven clean before any path changes, so restoration never discards
    nested user state.
    """
    requested = sorted(set(paths), key=os.fsencode)
    tracked = {state.path: state for state in snapshot.path_states}
    committed = {state.path: state for state in snapshot_commit_paths(
        repo, snapshot.ref, [p for p in requested if p not in tracked and p not in snapshot.untracked])}
    plan = [
        (snapshot.untracked[p], True) if p in snapshot.untracked else (tracked[p], False) if p in tracked
        else (committed[p], isinstance(committed[p], MissingPath))
        for p in requested
    ]
    git = GitRepo(repo)
    for state, _ in plan:
        if isinstance(state, GitlinkPath):
            _require_clean_gitlink(repo / state.path)
    for state, replace in plan:
        _restore_state(git, state, allow_type_replacement=replace or allow_leaf_type_replacement)


def restore_group_from_snapshot(repo: Path, snapshot: WorktreeRollbackSnapshot, paths: Iterable[str]) -> None:
    """Restore the requested paths and the complete snapshot index."""
    try:
        restore_group_worktree_from_snapshot(repo, snapshot, paths)
    finally:
        GitRepo(repo).run("read-tree", snapshot.index.tree_sha, check=f"git read-tree failed in {repo}")


def restore_worktree_paths_from_ref(repo: Path, ref: str, paths: Iterable[str]) -> None:
    """Restore exact paths from ``ref`` without changing the index."""
    unique = sorted(set(paths), key=os.fsencode)
    for state in snapshot_commit_paths(repo, ref, unique):
        require_confined(repo, state.path, allow_leaf_symlink=isinstance(state, SymlinkPath))
    if unique:
        GitRepo(repo).run("restore", f"--source={ref}", "--worktree", "--no-overlay", "--", *map(literal, unique),
                        check=f"git restore --worktree failed in {repo}")


def copy_worktree_paths(source: Path, destination: Path, paths: Iterable[str]) -> None:
    """Import exact file/type/mode states into another repository without staging them."""
    states = snapshot_worktree_paths(source, paths, allow_leaf_symlink=True)
    src, dst = GitRepo(source), GitRepo(destination)
    for state in states:
        require_confined(destination, state.path, allow_leaf_symlink=True)
        if isinstance(state, GitlinkPath):
            raise GitError("isolated fixer cannot publish a gitlink mutation")
        if state.digest is not None and _write_blob(dst, _read_blob(src, state.digest)) != state.digest:
            raise GitError("isolated fixer blob transfer changed identity")
    for state in states:
        _restore_state(dst, state, allow_type_replacement=True)


def build_recommended_patch_strict(repo: Path, base_ref: str, retained_paths: Iterable[str]) -> bytes:
    """Deterministic binary-capable patch of exact paths against ``base_ref``."""
    unique = sorted(set(retained_paths), key=os.fsencode)
    base = {state.path: state for state in snapshot_commit_paths(repo, base_ref, unique)}
    current = {state.path: state for state in snapshot_worktree_paths(repo, unique)}
    git, chunks = GitRepo(repo), []
    for path in unique:
        if isinstance(base[path], MissingPath) and not isinstance(current[path], MissingPath):
            proc = git.run("diff", "--no-index", "--binary", "--full-index", "--", "/dev/null", path)
            if proc.returncode not in {0, 1}:
                raise GitError(f"git diff --no-index --binary failed in {repo}")
        else:
            proc = git.run("diff", "--binary", "--full-index", "--no-ext-diff", base_ref, "--", literal(path),
                           check=f"git diff --binary failed in {repo}")
        chunks.append(proc.stdout)
    return b"".join(chunks)


@dataclass(frozen=True)
class IndependentSnapshot:
    """A standalone writable repository and the lexical locations of its outward symlinks."""
    repo: Path
    outward_symlinks: frozenset[Path]


def writable_copy(source: Path, destination: Path, *, include_untracked: bool) -> IndependentSnapshot:
    """Clone a checkout's commit, branches, index and worktree into independent storage.

    Parent symlinks are refused; leaf symlinks stay links. Git routing variables and hooks never
    reach these commands. The caller owns cleanup of ``destination``.
    """
    source, destination = source.resolve(strict=True), destination.resolve()
    if source.is_relative_to(destination) or destination.is_relative_to(source) or destination.exists():
        raise SnapshotPreparationError("snapshot destination must be new and disjoint from the source")
    env = {k: v for k, v in os.environ.items() if not k.startswith("GIT_")} | {
        "GIT_CONFIG_COUNT": "1", "GIT_CONFIG_KEY_0": "core.hooksPath", "GIT_CONFIG_VALUE_0": os.devnull}
    user, copy = GitRepo(source, env), GitRepo(destination, env)
    try:
        user.assert_is_worktree()
        paths = user.ls_files() + (user.untracked() if include_untracked else [])
        if user.is_unborn_head():
            destination.mkdir(parents=True)
            fmt = user.read("rev-parse", "--show-object-format", check="cannot determine object format")
            copy.run(
                "init", "--quiet", "--template=", f"--object-format={fmt}",
                f"--initial-branch={user.symbolic_head(strict=True)}", check="init failed",
            )
        else:
            paths += _clone_commit(user, copy)
        if copy.read("config", "--get-all", "remote.origin.url") or (destination / ".git/objects/info/alternates"
                                                                       ).exists():
            raise SnapshotPreparationError("snapshot retains alternates or remotes")
        for rel in sorted(set(paths)):
            _copy_leaf(source, destination, rel)
        if patch := user.staged_patch():
            copy.apply(patch, "--cached")
    except (OSError, ValueError) as exc:
        raise SnapshotPreparationError(f"snapshot preparation failed: {type(exc).__name__}") from exc
    outward = frozenset(destination / rel for rel in set(paths) if (destination / rel).is_symlink()
                        and not (destination / rel).resolve().is_relative_to(destination))
    return IndependentSnapshot(destination, outward)


def _clone_commit(user: GitRepo, copy: GitRepo) -> list[str]:
    """Clone HEAD and every local branch without remotes; returns the committed paths."""
    user.run("clone", "--quiet", "--no-local", "--no-checkout", str(user.root), str(copy.root),
             timeout=300, check="snapshot clone failed")
    copy.checkout_detach(user.head_sha())
    for remote in copy.read("remote").split():
        copy.run("remote", "remove", remote, check="snapshot remote removal failed")
    copy.update_refs(dict(line.split() for line in user.read(
        "for-each-ref", "refs/heads", "--format=%(refname) %(objectname)").splitlines()))
    return [e.path for e in user.entries("ls-tree", "-r", "HEAD")]


def _copy_leaf(source: Path, destination: Path, rel: str) -> None:
    """Mirror one path's type and bytes; a vanished or now-unreachable path becomes a deletion."""
    if not require_parents_real(source, rel) or not require_parents_real(destination, rel):
        raise SnapshotPreparationError("snapshot path has a symlinked parent")
    src, dst = source / rel, destination / rel
    if dst.is_dir() and not dst.is_symlink() and not src.is_dir():
        shutil.rmtree(dst)
    elif dst.is_symlink() or (dst.exists() and not dst.is_dir()):
        dst.unlink()
    try:
        mode = src.lstat().st_mode
    except (FileNotFoundError, NotADirectoryError):
        return
    dst.parent.mkdir(parents=True, exist_ok=True)
    if stat.S_ISLNK(mode):
        dst.symlink_to(src.readlink())
    elif stat.S_ISDIR(mode):
        dst.mkdir(exist_ok=True)
    elif stat.S_ISREG(mode):
        shutil.copy2(src, dst, follow_symlinks=False)
    else:
        raise SnapshotPreparationError("snapshot path is not a regular file, symlink, or directory")


def require_parents_real(root: Path, rel: str) -> bool:
    """Whether every parent of a relative path below ``root`` is a real directory or absent."""
    parts = rel.split("/")
    if not rel or {"", ".", "..", ".git"} & set(parts) or "\0" in rel:
        raise SnapshotPreparationError("invalid snapshot-relative path")
    parent = root
    for part in parts[:-1]:
        parent /= part
        if parent.is_symlink():
            return False
    return True

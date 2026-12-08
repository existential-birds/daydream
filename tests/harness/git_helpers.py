"""Real Git helpers, deterministic seed repositories and no-follow tree snapshots."""

from __future__ import annotations

import hashlib
import os
import stat
import subprocess
from typing import TYPE_CHECKING, NamedTuple

from daydream.workspace import WorkContext

if TYPE_CHECKING:
    from pathlib import Path

type Files = dict[str, str] | dict[str, str | bytes]


def git(repo: Path, *args: str, check: bool = True, env: dict[str, str] | None = None) -> str:
    """Run a git command in *repo* and return stripped stdout."""
    env = {**os.environ, **env} if env else None
    return subprocess.run(["git", *args], cwd=repo, capture_output=True, text=True, env=env, check=check).stdout.strip()


def configure_identity(repo: Path) -> None:
    git(repo, "config", "user.email", "test@example.com")
    git(repo, "config", "user.name", "Tester")


def commit(repo: Path, message: str, *, env: dict[str, str] | None = None) -> str:
    git(repo, "commit", "-m", message, env=env)
    return git(repo, "rev-parse", "HEAD")


def work_context(repo: Path, *, run_id: str) -> WorkContext:
    """A real-HEAD, non-ephemeral ``WorkContext`` for a source checkout."""
    head = git(repo, "rev-parse", "HEAD")
    return WorkContext(repo=repo, source=repo, base_branch="main", base_sha=head, head_branch="main", head_sha=head,
                       run_id=run_id)


def init_repo(repo: Path) -> None:
    repo.mkdir(parents=True, exist_ok=True)
    git(repo, "init", "-b", "main")
    configure_identity(repo)


def repo_with_main(parent: Path, name: str = "repo") -> Path:
    """``parent/name`` with one initial commit of ``base.txt`` on ``main``."""
    repo = parent / name
    init_repo(repo)
    write_and_stage(repo, "base.txt", "base\n")
    commit(repo, "initial")
    return repo


def write_and_stage(repo: Path, files: Files | str, content: str | bytes = "") -> None:
    """Write and stage one ``name, content`` pair or a whole path/content map."""
    files = {files: content} if isinstance(files, str) else files
    for name, data in files.items():
        path = repo / name
        path.parent.mkdir(parents=True, exist_ok=True)
        if isinstance(data, bytes):
            path.write_bytes(data)
        else:
            path.write_text(data)
    if files:
        git(repo, "add", "--", *files)


def seed_feature_branch(repo: Path, *, base: Files, feature: Files, base_message: str = "base",
                        feature_message: str = "feature", base_ref: str | None = None) -> str:
    """Create main and feature commits from path/content maps; return feature HEAD.

    ``base_ref`` also branches the base commit under that name for configs that resolve a literal ref."""
    init_repo(repo)
    write_and_stage(repo, base)
    commit(repo, base_message)
    if base_ref is not None:
        git(repo, "branch", base_ref)
    git(repo, "checkout", "-b", "feature")
    write_and_stage(repo, feature)
    return commit(repo, feature_message)


def bare_remote(path: Path) -> Path:
    path.mkdir(parents=True, exist_ok=True)
    git(path, "init", "--bare", "-b", "main")
    return path


def tracked_source_state(repo: Path) -> dict[str, object]:
    """Everything a review run must never mutate in the source checkout."""
    return {"head": git(repo, "rev-parse", "HEAD"), "refs": git(repo, "show-ref"),
            "index": git(repo, "ls-files", "--stage"), "diff": git(repo, "diff", "--binary", "HEAD"),
            "bytes": {name: (repo / name).read_bytes() for name in git(repo, "ls-files").splitlines()}}


class TreeEntry(NamedTuple):
    path: str
    kind: str
    mode: int
    sha256: str | None


def tree_entries(root: Path, *paths: Path) -> tuple[TreeEntry, ...]:
    """Every entry under each existing *path*, relative to *root*, without following links."""
    entries: list[TreeEntry] = []
    pending = sorted((path for path in paths if os.path.lexists(path)), reverse=True)
    while pending:
        path = pending.pop()
        info = path.lstat()
        relative, mode = path.relative_to(root).as_posix(), stat.S_IMODE(info.st_mode)
        if stat.S_ISDIR(info.st_mode):
            entries.append(TreeEntry(relative, "directory", mode, None))
            pending.extend(sorted(path.iterdir(), key=lambda child: os.fsencode(child.name), reverse=True))
        elif stat.S_ISLNK(info.st_mode):
            entries.append(TreeEntry(relative, "symlink", mode, str(path.readlink())))
        else:
            entries.append(TreeEntry(relative, "file", mode, hashlib.sha256(path.read_bytes()).hexdigest()))
    return tuple(entries)


def public_tree(root: Path) -> tuple[TreeEntry, ...]:
    """The checkout's generated public roots."""
    return tree_entries(root, root / ".daydream", root / ".review-output.md")

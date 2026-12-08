"""Real Git helpers and deterministic seed repositories."""

from __future__ import annotations

import os
import subprocess
from typing import TYPE_CHECKING, Any

from daydream.workspace import WorkContext

if TYPE_CHECKING:
    from pathlib import Path



def git(repo: Path, *args: str, check: bool = True, env: dict[str, str] | None = None) -> str:
    """Run a git command in *repo* and return stripped stdout (test helper)."""
    proc = subprocess.run(
        ["git", *args],
        cwd=repo, capture_output=True, text=True, env={**os.environ, **env} if env else None, check=check,
    )
    return proc.stdout.strip()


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
        is_ephemeral=False, run_id=run_id,
    )


def write_and_stage(repo: Path, name: str, content: str | bytes) -> None:
    _write_and_stage_files(repo, {name: content})


def init_repo(repo: Path) -> None:
    repo.mkdir(parents=True, exist_ok=True)
    git(repo, "init", "-b", "main")
    configure_identity(repo)


def _write_and_stage_files(repo: Path, files: dict[str, str] | dict[str, str | bytes]) -> None:
    """Stage the supplied paths together after writing one fixture revision."""
    for name, content in files.items():
        path = repo / name
        path.parent.mkdir(parents=True, exist_ok=True)
        if isinstance(content, bytes):
            path.write_bytes(content)
        else:
            path.write_text(content)
    if files:
        git(repo, "add", "--", *files)


def seed_feature_branch(repo: Path, *, base: dict[str, str] | dict[str, str | bytes],
    feature: dict[str, str] | dict[str, str | bytes], base_message: str = "base",
    feature_message: str = "feature", base_ref: str | None = None,
) -> str:
    """Create main and feature commits from path/content maps; return feature HEAD.

    ``base_ref`` additionally branches the base commit under that name, for callers whose
    review config resolves ``--base`` against a literal ref rather than a SHA.
    """
    init_repo(repo)
    _write_and_stage_files(repo, base)
    commit(repo, base_message)
    if base_ref is not None:
        git(repo, "branch", base_ref)
    git(repo, "checkout", "-b", "feature")
    _write_and_stage_files(repo, feature)
    return commit(repo, feature_message)


def bare_remote(path: Path) -> Path:
    path.mkdir(parents=True, exist_ok=True)
    git(path, "init", "--bare", "-b", "main")
    return path


def tracked_source_state(repo: Path) -> dict[str, Any]:
    """Everything a review run must never mutate in the source checkout."""
    tracked = git(repo, "ls-files").splitlines()
    return {"head": git(repo, "rev-parse", "HEAD"), "refs": git(repo, "show-ref"),
        "index": git(repo, "ls-files", "--stage"), "diff": git(repo, "diff", "--binary", "HEAD"),
        "bytes": {name: (repo / name).read_bytes() for name in tracked},
    }

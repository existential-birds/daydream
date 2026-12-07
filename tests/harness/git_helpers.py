"""Real Git helpers and deterministic seed repositories."""

from __future__ import annotations

import contextlib
import os
import selectors
import shutil
import subprocess
import sys
from collections.abc import Iterator
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from daydream.workspace import WorkContext


def git(repo: Path, *args: str, check: bool = True, env: dict[str, str] | None = None) -> str:
    """Run a git command in *repo* and return stripped stdout (test helper)."""
    proc = subprocess.run(  # noqa: S603 - arguments are not user-controlled
        ["git", *args],  # noqa: S607 - git is a trusted command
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


def expire_selector_on_read(monkeypatch: pytest.MonkeyPatch) -> None:
    """Advance ``git_ops.process`` monotonic time past the deadline on the first read-only select."""
    from daydream.git_ops import process as git_process
    from tests.harness.fake_clock import FakeClock

    fake_clock = FakeClock(monotonic_value=10.0)
    real_selector = selectors.DefaultSelector

    class _ExpiredOnReadSelector(selectors.BaseSelector):
        def __init__(self) -> None:
            self._inner = real_selector()

        def register(self, fileobj: Any, events: int, data: Any = None) -> selectors.SelectorKey:
            return self._inner.register(fileobj, events, data)

        def unregister(self, fileobj: Any) -> selectors.SelectorKey:
            return self._inner.unregister(fileobj)

        def select(self, timeout: float | None = None) -> list[tuple[selectors.SelectorKey, int]]:
            if not any(key.events & selectors.EVENT_WRITE for key in self._inner.get_map().values()):
                fake_clock.advance(1.0)
                return []
            return self._inner.select(timeout)

        def get_map(self) -> Any:
            return self._inner.get_map()

        def close(self) -> None:
            self._inner.close()

    monkeypatch.setattr(git_process, "time", SimpleNamespace(monotonic=fake_clock.monotonic))
    monkeypatch.setattr(git_process, "selectors", SimpleNamespace(
        DefaultSelector=_ExpiredOnReadSelector, EVENT_READ=selectors.EVENT_READ, EVENT_WRITE=selectors.EVENT_WRITE,
    ))


@contextlib.contextmanager
def install_diff_base_git_shim(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, *, mode: str, head: str,
) -> Iterator[Path]:
    """Put an external ``git`` shim on ``PATH`` for the duration of the block.

    The shim answers the branch-focus resolver's probes from ``mode`` (one of
    ``malformed-head``, ``uppercase-head``, ``abbreviated-head``, ``sha256-head``,
    ``invalid-utf8-head``, ``malformed-merge``, and ``remove-after-preference``, which delegates then
    deletes itself) and delegates everything else to the real git, so
    resolver failure paths and their redaction run against a real transport. ``head`` is the
    recorded SHA whose ``rev-parse --verify <head>^{commit}`` probe is answered. Yields the shim
    directory so callers can assert its name never reaches a message.
    """
    real_git = shutil.which("git")
    assert real_git is not None
    shim_dir = tmp_path / "diff base git shim"
    shim_dir.mkdir(exist_ok=True)
    shim = shim_dir / "git"
    # Adjacent string literals, not an f-string: the invalid-utf8 mode must emit exact bytes.
    shim.write_text(
        f"#!{sys.executable}\n"
        "import os, subprocess, sys\n"
        "args = sys.argv[1:]\n"
        "mode = os.environ['DAYDREAM_TEST_GIT_SHIM_MODE']\n"
        "real = os.environ['DAYDREAM_TEST_REAL_GIT']\n"
        "head = os.environ['DAYDREAM_TEST_HEAD']\n"
        "is_preference = args[:2] == ['rev-parse', '--verify'] and "
        "len(args) == 3 and args[2].startswith('refs/remotes/origin/')\n"
        "is_head = args[:2] == ['rev-parse', '--verify'] and "
        "len(args) == 3 and args[2] == head + '^{commit}'\n"
        "if mode == 'malformed-head' and is_head:\n"
        "    print('PRIVATE_STDOUT_SENTINEL')\n"
        "    raise SystemExit(0)\n"
        "if mode == 'uppercase-head' and is_head:\n"
        "    print(head.upper())\n"
        "    raise SystemExit(0)\n"
        "if mode == 'abbreviated-head' and is_head:\n"
        "    print(head[:12])\n"
        "    raise SystemExit(0)\n"
        "if mode == 'sha256-head' and is_head:\n"
        "    print(head + head[:24])\n"
        "    raise SystemExit(0)\n"
        "if mode == 'invalid-utf8-head' and is_head:\n"
        "    os.write(1, b'\\xff\\xfe\\n')\n"
        "    raise SystemExit(0)\n"
        "if mode == 'malformed-merge' and args[:1] == ['merge-base']:\n"
        "    print('PRIVATE_MERGE_SENTINEL')\n"
        "    raise SystemExit(0)\n"
        "if mode == 'remove-after-preference' and is_preference:\n"
        "    result = subprocess.run([real, *args])\n"
        "    os.unlink(sys.argv[0])\n"
        "    raise SystemExit(result.returncode)\n"
        "raise SystemExit(subprocess.run([real, *args]).returncode)\n",
        encoding="utf-8",
    )
    shim.chmod(0o755)
    with monkeypatch.context() as shim_env:
        shim_env.setenv("DAYDREAM_TEST_GIT_SHIM_MODE", mode)
        shim_env.setenv("DAYDREAM_TEST_REAL_GIT", real_git)
        shim_env.setenv("DAYDREAM_TEST_HEAD", head)
        shim_env.setenv("PATH", str(shim_dir))
        yield shim_dir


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



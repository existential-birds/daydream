"""Disposable read-only checkouts shared by concurrent native invocations of one cwd.

A checkout is a standalone clone of HEAD, index, tracked and nonignored untracked
files, without a source remote; it is path hiding, not a filesystem sandbox. The
child environment drops paths back to the source (``PWD`` and Git redirects) and, on
Darwin, prepends real git so a sandbox never runs the xcrun shim.
"""

from __future__ import annotations

import asyncio
import logging
import os
import re
import subprocess
import sys
import tempfile
from contextlib import asynccontextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING

import anyio

from daydream.git.worktree_state import writable_copy
from daydream.prompts import grounding

if TYPE_CHECKING:
    from collections.abc import AsyncIterator, Mapping

_logger = logging.getLogger(__name__)
# Variables that would give an isolated child a handle on the caller's repository.
_SOURCE_HANDLES = ("PWD", "OLDPWD", "GIT_DIR", "GIT_WORK_TREE", "GIT_INDEX_FILE", "GIT_OBJECT_DIRECTORY",
                   "GIT_COMMON_DIR", "GIT_ALTERNATE_OBJECT_DIRECTORIES", "GIT_CEILING_DIRECTORIES", "GIT_PREFIX")
# A hung xcrun must fail open, never wedge the process.
_XCRUN_TIMEOUT_S = 5


def _real_git_dir(environment: Mapping[str, str]) -> str | None:
    """One bounded ``xcrun --find git`` probe; any failure leaves PATH unchanged."""
    try:
        proc = subprocess.run(["xcrun", "--find", "git"], capture_output=True, text=True, check=False,
                              timeout=_XCRUN_TIMEOUT_S, env=dict(environment))
    except (OSError, subprocess.SubprocessError) as exc:
        _logger.warning("could not resolve real git via 'xcrun --find git' (%s); leaving child PATH unchanged", exc)
        return None
    git_path = proc.stdout.strip()
    if proc.returncode != 0 or not git_path or not Path(git_path).is_file() or not os.access(git_path, os.X_OK):
        _logger.warning("could not resolve real git via 'xcrun --find git' (exit %s, target %r); leaving child "
                        "PATH unchanged", proc.returncode, git_path)
        return None
    return str(Path(git_path).parent)


def isolated_child_environment(environment: Mapping[str, str]) -> dict[str, str]:
    """A child environment for a checkout, without handles back to the source repository."""
    child = {name: value for name, value in environment.items() if name not in _SOURCE_HANDLES}
    if sys.platform == "darwin" and "PATH" in child and (real_git := _real_git_dir(child)):
        child["PATH"] = real_git + os.pathsep + child["PATH"]
    return child


def rebind_source_paths(text: str, source: Path, checkout: Path) -> str:
    """Replace every spelling of *source* at a path boundary, keeping the search helper's command.

    The helper's interpreter is a host tool that may live in an ignored environment
    under the source, which the checkout does not carry.
    """
    helper = grounding.DAYDREAM_SEARCH_COMMAND
    parts = text.split(helper)
    for candidate in {str(source), str(source.resolve())}:
        pattern = re.escape(candidate).replace("/", "/+") + r"(?![\w.-])"
        parts = [re.sub(pattern, str(checkout), part) for part in parts]
    return helper.join(parts)


@dataclass
class _Checkout:
    path: Path
    temp_dir: tempfile.TemporaryDirectory[str]
    refs: int = 0


class DisposableCheckouts:
    """Reference-count one checkout per concurrent cwd; the last holder deletes it, so later calls rebuild."""

    def __init__(self, prefix: str) -> None:
        self._prefix = prefix
        self._lock = asyncio.Lock()
        self._checkouts: dict[Path, _Checkout] = {}

    async def _acquire(self, cwd: Path) -> _Checkout:
        async with self._lock:
            checkout = self._checkouts.get(cwd)
            if checkout is None:
                temp_dir = tempfile.TemporaryDirectory(prefix=self._prefix)
                try:
                    snapshot = await asyncio.to_thread(writable_copy, cwd, Path(temp_dir.name) / "repo",
                                                       include_untracked=True)
                except BaseException:
                    temp_dir.cleanup()
                    raise
                checkout = self._checkouts[cwd] = _Checkout(snapshot.repo, temp_dir)
            checkout.refs += 1
            return checkout

    @asynccontextmanager
    async def hold(self, cwd: Path) -> AsyncIterator[Path]:
        """The shared checkout of the worktree root *cwd*; raises GitError, OSError or shutil.Error."""
        checkout = await self._acquire(cwd)
        try:
            yield checkout.path
        finally:
            with anyio.CancelScope(shield=True):
                await self._release(cwd, checkout)

    async def _release(self, cwd: Path, checkout: _Checkout) -> None:
        async with self._lock:
            checkout.refs -= 1
            if checkout.refs <= 0:
                self._checkouts.pop(cwd, None)
                checkout.temp_dir.cleanup()

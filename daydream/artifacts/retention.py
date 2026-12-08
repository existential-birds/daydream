"""Bound a workspace's finished runs, private and public (docs/runtime.md#artifacts-and-recovery).

Run directories are created and finalized only under the exclusive workspace lock,
so while a closing session still holds it every other run directory is finished.
"""

from __future__ import annotations

import shutil
import stat
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from pathlib import Path


def prune_runs(runs: Path, *, current: str, retained: int) -> int:
    """Keep the newest *retained* run directories under *runs*, *current* included when it exists.

    Links are never followed. Return how many could not be deleted; each stays in place.
    """
    try:
        if not all(stat.S_ISDIR(directory.lstat().st_mode) for directory in (runs.parent, runs)):
            return 1
        finished = [run for run in runs.iterdir() if run.name != current and stat.S_ISDIR(run.lstat().st_mode)]
        finished.sort(key=lambda run: (run.lstat().st_mtime_ns, run.name), reverse=True)
    except FileNotFoundError:
        return 0
    except OSError:
        return 1
    failures = 0
    for run in finished[max(retained - (runs / current).is_dir(), 0):]:
        try:
            shutil.rmtree(run)
        except OSError:
            failures += 1
    return failures

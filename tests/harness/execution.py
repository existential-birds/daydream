"""Shared builders for test-execution fixtures."""

from __future__ import annotations

import shlex
import sys
from typing import TYPE_CHECKING, Literal

if TYPE_CHECKING:
    from pathlib import Path


def host_test_command(directory: Path, *, mode: Literal["pass", "first", "all"] = "pass",
                      output: str | None = None) -> str:
    """Create a real suite with an external counter; first/all modes exit nonzero.

    Keep directory outside the target worktree so instrumentation cannot change
    the tree being validated. The counter is named suite-count.txt.
    """
    directory.mkdir(parents=True, exist_ok=True)
    counter = directory / "suite-count.txt"
    script = directory / "suite.py"
    script.write_text(
        "from pathlib import Path\nimport sys\n"
        f"counter = Path({str(counter)!r})\n"
        "count = int(counter.read_text()) + 1 if counter.exists() else 1\n"
        "counter.write_text(str(count))\n"
        f"failed = {mode == 'all'!r} or ({mode == 'first'!r} and count == 1)\n"
        f"print({output!r} if {output is not None!r} else ('1 failed' if failed else '2 passed'))\n"
        "sys.exit(1 if failed else 0)\n"
    )
    return shlex.join([sys.executable, str(script)])

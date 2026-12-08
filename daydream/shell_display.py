"""Decode Codex's ``/bin/<shell> -lc`` wrappers without loading the adapter.

The UI and tool supervisors read commands through these helpers; stored tool inputs
keep ``unwrap_shell_command`` output so replayable bytes never change.
"""

from __future__ import annotations

import re
import shlex

_SHELL_LC_PREFIX = re.compile(r"^/bin/(?:zsh|bash|sh)\s+-lc\s+")
_CD_PREFIX = re.compile(r"^cd\s+\S+\s*&&\s*")


def unwrap_shell_command(command: str) -> str:
    """Decode /bin/{zsh,bash,sh} -lc payloads without changing replayable command bytes.

    A single shlex payload is returned verbatim, including leading cd. A bare multi-word
    payload (``/bin/zsh -lc ls -la``) keeps its raw remainder so embedded quotes survive.
    Unknown wrappers, missing payloads, malformed quoting, and quoted payloads followed
    by extra arguments return the original input unchanged.
    """
    try:
        argv = shlex.split(command)
    except ValueError:
        return command
    if len(argv) < 2 or argv[0] not in ("/bin/zsh", "/bin/bash", "/bin/sh") or argv[1] != "-lc":
        return command
    if len(argv) == 3:
        return argv[2]
    wrapper = _SHELL_LC_PREFIX.match(command)
    payload = command[wrapper.end():] if wrapper is not None else ""
    return payload if payload and payload[0] not in ("'", '"') else command


def display_shell_command(command: str) -> str:
    """Decode a shell wrapper and strip one leading ``cd <dir> &&`` for display."""
    return _CD_PREFIX.sub("", unwrap_shell_command(command), count=1)


def supervisor_shell_command(command: str) -> str:
    """The command start-anchored supervisor rules such as ``^make`` match; never redacted or capped."""
    return display_shell_command(command)

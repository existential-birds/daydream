"""Deny-by-default PreToolUse hook for one Antigravity (``agy``) invocation.

Packaged data: the adapter copies this file into the invocation's private run
directory and ``agy`` runs it there as ``<python> guard.py <policy.json>`` with the
hook payload on stdin. It uses the standard library only and never imports
``daydream``, so the hook costs one isolated (``-I``) interpreter start.

``agy`` allows a tool when the hook exits 0 with empty stdout, denies it on a
``{"decision": "deny"}`` object, and fails closed on a non-zero exit. Only a positive
allow decision exits 0 silently; every internal failure prints a denial and exits non-zero.
"""

from __future__ import annotations

import json
import os
import re
import sys
from collections.abc import Iterator
from pathlib import Path

_MCP_TOOL = "call_mcp_tool"
_SHELL_TOOL = "run_command"
_REASON_MAX_CHARS = 512


def _split_chained(command: str, separator: re.Pattern[str]) -> list[str]:
    """Split *command* on unquoted separators captured in group 1 of *separator*."""
    parts: list[str] = []
    start = 0
    for match in separator.finditer(command):
        if match.group(1) is not None:
            parts.append(command[start : match.start()])
            start = match.end()
    parts.append(command[start:])
    return parts


def _strings(value: object) -> Iterator[str]:
    """Every string anywhere in a JSON argument value, keys included."""
    if isinstance(value, str):
        yield value
    elif isinstance(value, dict):
        for key, item in value.items():
            yield from _strings(key)
            yield from _strings(item)
    elif isinstance(value, list):
        for item in value:
            yield from _strings(item)


def _decide(payload: object, policy: object) -> str | None:
    if not isinstance(policy, dict):
        return "the guard policy is malformed"
    allowed, root_text = policy.get("allowed_tools"), policy.get("protected_root")
    mcp_server, denied_commands = policy.get("mcp_server"), policy.get("denied_commands")
    chain_separator = policy.get("chain_separator")
    # Relative strings resolve against the invocation's own working directory. The payload's ``cwd`` is one
    # of agy's workspace roots, which can be the run directory itself, so it is never used.
    base = policy.get("working_directory")
    if (not isinstance(allowed, list) or not isinstance(root_text, str) or not root_text
            or not isinstance(base, str) or not base
            or not isinstance(denied_commands, list)
            or not (mcp_server is None or isinstance(mcp_server, str))):
        return "the guard policy is malformed"
    separator: re.Pattern[str] | None = None
    if denied_commands:
        if not isinstance(chain_separator, str) or not chain_separator:
            return "the guard policy is malformed"
        separator = re.compile(chain_separator)
    elif chain_separator is not None:
        return "the guard policy is malformed"
    if not isinstance(payload, dict) or not isinstance(call := payload.get("toolCall"), dict):
        return "the hook payload is malformed"
    name, args = call.get("name"), call.get("args", {})
    if not isinstance(name, str) or not isinstance(args, dict):
        return "the hook payload is malformed"
    if name not in allowed:
        return f"tool {name!r} is not allowed in this invocation"
    if name == _MCP_TOOL and (mcp_server is None or args.get("ServerName") != mcp_server):
        return "only this invocation's own MCP server may be called"

    root = Path(root_text).resolve()
    for text in _strings(args):
        if root_text in text or str(root) in text:  # any spelling that names it, such as a file:// URL
            return "the invocation's private run directory is not accessible"
        candidate = Path(base, os.path.expanduser(text)).resolve()
        if candidate == root or root in candidate.parents:
            return "the invocation's private run directory is not accessible"

    command = args.get("CommandLine")
    if name == _SHELL_TOOL and not isinstance(command, str):
        return "the command line is malformed"
    if isinstance(command, str) and separator is not None:
        # Match every rule per quote-aware chained segment so patterns never bleed across separators.
        segments = _split_chained(command, separator)
        for entry in denied_commands:
            pattern = re.compile(entry["pattern"])
            if any(pattern.search(part) for part in segments):
                return str(entry["reason"])
    return None


def decide(payload: object, policy: object) -> str | None:
    """Return the denial reason for one hook payload, or None to allow; never raises."""
    try:
        return _decide(payload, policy)
    except Exception as exc:  # noqa: BLE001 - an unexpected shape or path must deny, not allow
        return f"the tool call could not be checked ({type(exc).__name__})"


def _deny(reason: str, exit_code: int) -> int:
    """Print one denial; a denial that cannot be written still blocks through its exit code."""
    try:
        decision = {"decision": "deny", "reason": f"daydream guard: {reason}"[:_REASON_MAX_CHARS]}
        sys.stdout.write(json.dumps(decision) + "\n")
        sys.stdout.flush()
    except Exception:  # noqa: BLE001
        return exit_code or 2
    return exit_code


def main(argv: list[str]) -> int:
    """Decide the hook payload on stdin under the policy file named by ``argv[1]``."""
    try:
        policy = json.loads(Path(argv[1]).read_text(encoding="utf-8"))
        payload = json.loads(sys.stdin.read())
    except Exception as exc:  # noqa: BLE001 - unreadable input fails closed
        return _deny(f"the guard could not read its input ({type(exc).__name__})", 2)
    reason = decide(payload, policy)
    return 0 if reason is None else _deny(reason, 0)


if __name__ == "__main__":
    sys.exit(main(sys.argv))

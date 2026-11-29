"""Shell-command rules shared by the adapters that guard a native shell tool.

Pure and import-free: Claude matches the dangerous patterns in its SDK hooks, and
Antigravity serializes them, with its background rule and chain separator, into
its per-run guard policy.
"""

from __future__ import annotations

import re

# Unquoted chain separators (``&&``, ``||``, ``;``, newline). Quoted strings and
# backslash escapes are skipped whole so separators inside quotes do not split a
# command. A lone ``|`` or ``&`` is left alone: ``|&`` and ``2>&1`` are not chains,
# and splitting pipes would misread piped ``cmd | grep /`` as a root scan.
CHAIN_SEPARATOR_PATTERN: re.Pattern[str] = re.compile(
    r"""'[^']*+'|"(?:[^"\\]++|\\[\s\S])*+"|\\[\s\S]|(&&|\|\||[;\n])"""
)

# One shell word (handles quoted/escaped values inside wrapper args and assignments).
_WORD = r"""(?:[^\s'"\\]++|\\[\s\S]|'[^']*+'|"(?:[^"\\]++|\\[\s\S])*+")"""
_ENV_ASSIGN = rf"[A-Za-z_]\w*={_WORD}*+"


def _wrapper(name: str, *, flag: str, arg_flag: str = "") -> str:
    """Build a regex fragment for one wrapper command plus its optional flags and ``--``."""
    opts = rf"(?:{arg_flag})\s++{_WORD}++|{flag}" if arg_flag else flag
    return rf"{name}(?:\s++(?:{opts}))*+(?:\s++--)?"


# Repeatable leading shell prefixes: inline ``VAR=val`` assignments and common
# execution wrappers (``xargs`` is excluded because it appends target paths at
# runtime, so ``xargs grep /`` searches for literal ``/`` rather than scanning root).
_LONG_OR_SHORT_FLAG = rf"-(?:-\w[\w-]*+(?:={_WORD}++)?|\w++)"
_COMMAND_PREFIX = (
    r"^\s*+(?:(?:"
    + "|".join((
        _ENV_ASSIGN,
        _wrapper(
            "sudo",
            flag=_LONG_OR_SHORT_FLAG,
            arg_flag=(
                r"-[CDghpRrtTUu]"
                r"|--(?:user|group|chdir|host|prompt|role|type|other-user|close-from|command-timeout)"
            ),
        ),
        _wrapper("env", flag=_LONG_OR_SHORT_FLAG, arg_flag=r"-[uC]|--(?:unset|chdir)"),
        _wrapper("nice", flag=r"-(?:[+-]?\d++|n[+-]?\d++|-adjustment=[+-]?\d++)", arg_flag=r"-n|--adjustment"),
        _wrapper(
            "time",
            flag=rf"-(?:[alhpqv]++|-(?:append|portability|quiet|verbose)|-(?:format|output)={_WORD}++)",
            arg_flag=r"-[fo]|--(?:format|output)",
        ),
        _wrapper("command", flag=r"-p"),
        _wrapper("exec", flag=r"-[cl]++", arg_flag=r"-a"),
    ))
    + r")\s++)*+"
)

# Catastrophic commands denied in ALL phases (always-on guard, #177). These
# are the runaway-turn pathologies: full-filesystem-root scans that take hours,
# plus an unrecoverable wipe. Matched per chained command via one regex so
# ``_COMMAND_PREFIX`` is compiled and serialized once.
DANGEROUS_COMMAND_PATTERN: re.Pattern[str] = re.compile(
    rf"(?s){_COMMAND_PREFIX}(?:"
    r"find\s+/(\s|$)"  # find / ...  (root-anchored scan)
    r"|grep\b.*\s/\s*$"  # grep ... /  (root is the sole trailing path)
    # Match recursive rm flags in any order plus a standalone / or /* target.
    # Subpaths such as /home are outside this catastrophic-wipe backstop.
    r"|rm\b(?=.*(?:^|\s)(?:-\w*[rR]\w*|--recursive)\b)(?=.*(?:^|\s)/\*?(?:\s|$))"
    r")"
)

# An unquoted background control operator: a lone ``&`` that is not part of ``&&``,
# ``&>``, ``>&``, ``<&`` or ``|&``. The possessive loop consumes quoted strings,
# escapes and those operators whole, so only a bare ``&`` is left to match.
BACKGROUND_COMMAND_PATTERN: re.Pattern[str] = re.compile(
    r"""^(?:[^&'"\\|<>]|\\[\s\S]|'[^']*'|"(?:[^"\\]|\\[\s\S])*"|&&|&>|[|<>]&?+)*+&"""
)


def split_chained_commands(cmd: str) -> list[str]:
    """Split *cmd* on unquoted chain separators (``&&``, ``||``, ``;``, newline)."""
    parts: list[str] = []
    start = 0
    for match in CHAIN_SEPARATOR_PATTERN.finditer(cmd):
        if match.group(1) is not None:
            parts.append(cmd[start : match.start()])
            start = match.end()
    parts.append(cmd[start:])
    return parts


def is_dangerous_command(cmd: str) -> bool:
    """Match catastrophic root scans/wipes per chained command; scoped paths and unmatched commands pass."""
    return any(DANGEROUS_COMMAND_PATTERN.search(segment) for segment in split_chained_commands(cmd))

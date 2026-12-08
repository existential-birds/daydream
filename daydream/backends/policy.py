"""One declarative tool policy and its pure evaluation, shared by every guarded adapter.

Claude evaluates it in a PreToolUse hook; plugin adapters serialize its fields for an
out-of-process hook. Evaluation never raises: a malformed call or
policy is a denial. The shell rules are a backstop for runaway turns, not a sandbox;
quoted ``$``/backticks still expand in Bash, so read-only commands are an allowlist.
Codex's ``/bin/<shell> -lc`` wrappers are decoded here too, so the UI and tool
supervisors read commands without loading the adapter.
"""

from __future__ import annotations

import os
import re
import shlex
from dataclasses import dataclass
from pathlib import Path, PureWindowsPath
from typing import TYPE_CHECKING

from daydream.prompts.grounding import READ_ONLY_BASH_ALLOWLIST

if TYPE_CHECKING:
    from collections.abc import Iterator, Mapping

# Unquoted chain separators (&&, ||, ;, newline); a lone | or & is not a chain.
_CHAIN = re.compile(r"""'[^']*+'|"(?:[^"\\]++|\\[\s\S])*+"|\\[\s\S]|(&&|\|\||[;\n])""")
_WORD = r"""(?:[^\s'"\\]++|\\[\s\S]|'[^']*+'|"(?:[^"\\]++|\\[\s\S])*+")"""
_FLAG = rf"-(?:-\w[\w-]*+(?:={_WORD}++)?|\w++)"


def _wrapper(name: str, *, flag: str, arg_flag: str = "") -> str:
    options = rf"(?:{arg_flag})\s++{_WORD}++|{flag}" if arg_flag else flag
    return rf"{name}(?:\s++(?:{options}))*+(?:\s++--)?"


# Leading VAR=val assignments and execution wrappers; xargs appends paths at runtime and is excluded.
_PREFIX = r"^\s*+(?:(?:" + "|".join((
    rf"[A-Za-z_]\w*={_WORD}*+",
    _wrapper("sudo", flag=_FLAG, arg_flag=r"-[CDghpRrtTUu]|--(?:user|group|chdir|host|prompt|role|type"
                                           r"|other-user|close-from|command-timeout)"),
    _wrapper("env", flag=_FLAG, arg_flag=r"-[uC]|--(?:unset|chdir)"),
    _wrapper("nice", flag=r"-(?:[+-]?\d++|n[+-]?\d++|-adjustment=[+-]?\d++)", arg_flag=r"-n|--adjustment"),
    _wrapper("time", flag=rf"-(?:[alhpqv]++|-(?:append|portability|quiet|verbose)|-(?:format|output)={_WORD}++)",
             arg_flag=r"-[fo]|--(?:format|output)"),
    _wrapper("command", flag=r"-p"),
    _wrapper("exec", flag=r"-[cl]++", arg_flag=r"-a"),
)) + r")\s++)*+"
# Root-anchored scans and recursive root wipes: the runaway-turn pathologies (#177).
_DANGEROUS = re.compile(rf"(?s){_PREFIX}(?:find\s+/(\s|$)|grep\b.*\s/\s*$"
                        r"|rm\b(?=.*(?:^|\s)(?:-\w*[rR]\w*|--recursive)\b)(?=.*(?:^|\s)/\*?(?:\s|$)))")
# A lone unquoted & that is not part of &&, &>, >&, <& or |&.
_BACKGROUND = re.compile(r"""^(?:[^&'"\\|<>]|\\[\s\S]|'[^']*'|"(?:[^"\\]|\\[\s\S])*"|&&|&>|[|<>]&?+)*+&""")
_CONTROL_TOKENS = frozenset({"|", ";", "&", "`", "$", "<", ">"})
_SINGLE_QUOTED = re.compile(r"'[^']*'")
_SHELL_LC_PREFIX = re.compile(r"^/bin/(?:zsh|bash|sh)\s+-lc\s+")
_CD_PREFIX = re.compile(r"^cd\s+\S+\s*&&\s*")
_AUDIT_FIELDS: Mapping[str, frozenset[str]] = {
    "Read": frozenset({"file_path", "offset", "limit"}),
    "Grep": frozenset({"pattern", "path", "output_mode", "-n", "-i", "multiline", "head_limit", "offset"}),
    "Glob": frozenset({"pattern", "path"}),
}


@dataclass(frozen=True)
class Allow:
    """The call may run."""


@dataclass(frozen=True)
class Deny:
    """The call is refused with a model-visible reason."""

    reason: str


type Decision = Allow | Deny


@dataclass(frozen=True)
class ToolPolicy:
    """Which tools one invocation may call and which arguments they may carry.

    ``shell_tools`` maps a shell tool to its command argument. ``read_only_shell``
    admits only allowlisted inspection commands; ``guard_commands`` denies root
    scans/wipes and background commands. ``protected_root`` is a directory no argument
    may name. ``audit_root`` confines Read/Grep/Glob to one snapshot, refusing Glob
    across ``audit_symlinks``. ``mcp_server`` is the only server ``mcp_tool`` may call.
    """

    allowed: frozenset[str] | None = None
    shell_tools: Mapping[str, str] | None = None
    read_only_shell: bool = False
    guard_commands: bool = True
    protected_root: str | None = None
    working_directory: str | None = None
    audit_root: str | None = None
    audit_symlinks: frozenset[str] = frozenset()
    mcp_server: tuple[str, str] | None = None  # (tool name, server name)


def unwrap_shell_command(command: str) -> str:
    """Decode /bin/{zsh,bash,sh} -lc payloads without changing replayable command bytes.

    A single shlex payload is returned verbatim, including leading cd; a bare multi-word
    payload keeps its raw remainder so embedded quotes survive. Anything else (unknown
    wrappers, malformed quoting, quoted payloads with extra arguments) is returned unchanged.
    """
    argv = _tokens(command, posix=True) or []
    if len(argv) < 3 or argv[0] not in ("/bin/zsh", "/bin/bash", "/bin/sh") or argv[1] != "-lc":
        return command
    if len(argv) == 3:
        return argv[2]
    wrapper = _SHELL_LC_PREFIX.match(command)
    payload = command[wrapper.end():] if wrapper is not None else ""
    return payload if payload[:1] not in ("", "'", '"') else command


def display_shell_command(command: str) -> str:
    """Decode a shell wrapper and strip one leading ``cd <dir> &&`` for display."""
    return _CD_PREFIX.sub("", unwrap_shell_command(command), count=1)


def split_chained_commands(command: str) -> list[str]:
    """Split on unquoted chain separators (&&, ||, ;, newline)."""
    parts, start = [], 0
    for match in _CHAIN.finditer(command):
        if match.group(1) is not None:
            parts.append(command[start:match.start()])
            start = match.end()
    return [*parts, command[start:]]


def is_dangerous_command(command: str) -> bool:
    """Match catastrophic root scans/wipes per chained command."""
    return any(_DANGEROUS.search(segment) for segment in split_chained_commands(command))


def _tokens(command: str, *, posix: bool) -> list[str] | None:
    lexer = shlex.shlex(command, posix=posix)
    lexer.commenters = ""  # a mid-word # would otherwise hide later redirection or chaining
    lexer.whitespace_split = posix
    try:
        return list(lexer)
    except ValueError:
        return None


def _expands(tokens: list[str]) -> bool:
    """Double-quoted (or concatenated) substitutions still expand in Bash; only a whole '...' is literal."""
    return any(("$" in token or "`" in token) and not _SINGLE_QUOTED.fullmatch(token) for token in tokens)


def _allowlisted(argv: list[str]) -> bool:
    for family in READ_ONLY_BASH_ALLOWLIST:
        words = shlex.split(family)
        if argv[:len(words)] == words:
            rest = argv[len(words):]
            rest = rest[:rest.index("--")] if "--" in rest else rest
            return not (family.startswith("git ") and any(t == "--output" or t.startswith("--output=") for t in rest))
    return False


def is_read_only_command(command: str) -> bool:
    """One allowlisted command without shell controls, leading subshells or Git output writes."""
    stripped = command.strip()
    controls = _tokens(stripped, posix=False) if stripped and not {"\n", "\r"} & set(command) else None
    argv = _tokens(stripped, posix=True) if controls else None
    if not controls or not argv or controls[0] in {"(", ")"} or _CONTROL_TOKENS & set(controls):
        return False
    return not _expands(controls) and _allowlisted(argv)


def _strings(value: object) -> Iterator[str]:
    if isinstance(value, str):
        yield value
    elif isinstance(value, dict):
        for key, item in value.items():
            yield from _strings(key)
            yield from _strings(item)
    elif isinstance(value, list):
        for item in value:
            yield from _strings(item)


def _names_protected_root(policy: ToolPolicy, arguments: dict[str, object]) -> bool:
    if policy.protected_root is None:
        return False
    root = Path(policy.protected_root).resolve()
    base = policy.working_directory or policy.protected_root
    for text in _strings(arguments):
        if policy.protected_root in text or str(root) in text:  # any spelling, such as a file:// URL
            return True
        candidate = Path(base, Path(text).expanduser()).resolve()
        if candidate == root or root in candidate.parents:
            return True
    return False


def _relative(value: object) -> str | None:
    if not isinstance(value, str) or not value or "\x00" in value or "\\" in value or PureWindowsPath(value).drive:
        return None
    return None if Path(value).is_absolute() or ".." in Path(value).parts else value


def _inside(root: Path, value: object, *, directory: bool) -> Path | None:
    if directory and value is None:
        return root
    if not isinstance(value, str) or (directory and _relative(value) is None) or _relative(value.lstrip("/")) is None:
        return None
    try:
        resolved = (root / value).resolve(strict=True)
    except (OSError, RuntimeError, ValueError):
        return None
    ok = resolved.is_relative_to(root) and (resolved.is_dir() if directory else resolved.is_file())
    return resolved if ok else None


def symlink_inventory(root: Path) -> frozenset[str]:
    """Lexical links below *root*, without traversing link targets."""
    links: set[str] = set()
    pending = [root]
    try:
        while pending:
            directory = pending.pop()
            with os.scandir(directory) as entries:
                for entry in entries:
                    if entry.is_symlink():
                        links.add(str(directory / entry.name))
                    elif entry.is_dir(follow_symlinks=False):
                        pending.append(directory / entry.name)
    except OSError as exc:
        raise ValueError("cannot inventory audit-root symlinks") from exc
    return frozenset(links)


def _glob_decision(policy: ToolPolicy, root: Path, arguments: dict[str, object]) -> Decision:
    raw = arguments.get("path")
    base = _inside(root, raw, directory=True)
    if _relative(arguments.get("pattern")) is None or base is None:
        return Deny("audit isolation denied Glob outside its root")
    lexical = root / raw if isinstance(raw, str) else root
    crossed = any(base == link or link.is_relative_to(base) or lexical.is_relative_to(link)
                  for link in map(Path, policy.audit_symlinks))
    return Deny("audit isolation denied Glob across a symlink") if crossed else Allow()


def _audit_decision(policy: ToolPolicy, name: str, arguments: dict[str, object]) -> Decision:
    assert policy.audit_root is not None
    root, fields = Path(policy.audit_root), _AUDIT_FIELDS.get(name)
    if fields is None or not set(arguments) <= fields:
        return Deny(f"audit isolation denied unsupported {name} options")
    ints = [arguments[key] for key in ("offset", "limit", "head_limit") if key in arguments]
    flags = [arguments[key] for key in ("-n", "-i", "multiline") if key in arguments]
    if any(type(value) is not int or value < 0 for value in ints) or any(type(v) is not bool for v in flags) or (
            arguments.get("output_mode") not in {None, "content", "files_with_matches", "count"}):
        return Deny(f"audit isolation denied malformed {name} options")
    pattern = arguments.get("pattern")
    if name == "Glob":
        return _glob_decision(policy, root, arguments)
    if name == "Grep" and (not isinstance(pattern, str) or not pattern or "\x00" in pattern):
        return Deny("audit isolation denied malformed Grep pattern")
    path = arguments.get("file_path" if name == "Read" else "path")
    return Allow() if _inside(root, path, directory=False) else Deny(f"audit isolation denied {name} outside its root")


def _shell_decision(policy: ToolPolicy, command: object, arguments: dict[str, object]) -> Decision:
    if not isinstance(command, str):
        return Deny("the command line is malformed")
    if policy.read_only_shell and not is_read_only_command(command):
        return Deny(f"read-only guard: non-read-only command blocked: {command!r}")
    if policy.guard_commands and is_dangerous_command(command):
        return Deny(f"dangerous command blocked (always-on guard): {command!r}")
    if policy.guard_commands and (arguments.get("run_in_background") or _BACKGROUND.search(command)):
        return Deny("background command blocked (always-on guard): daydream reads this turn's final text as the "
                    "result and background work is killed when the turn ends, so it never reports. Run it in the "
                    "foreground and wait for it to finish.")
    return Allow()


def _gate_denial(policy: ToolPolicy, name: str, arguments: dict[str, object]) -> str | None:
    if policy.allowed is not None and name not in policy.allowed:
        return f"tool {name!r} is not allowed in this invocation"
    if policy.mcp_server is not None and name == policy.mcp_server[0] and (
            arguments.get("ServerName") != policy.mcp_server[1]):
        return "only this invocation's own MCP server may be called"
    if _names_protected_root(policy, arguments):
        return "the invocation's private run directory is not accessible"
    return None


def _decide(policy: ToolPolicy, name: object, arguments: object) -> Decision:
    if not isinstance(name, str) or not isinstance(arguments, dict):
        return Deny("the tool call is malformed")
    if (reason := _gate_denial(policy, name, arguments)) is not None:
        return Deny(reason)
    if policy.audit_root is not None and name in _AUDIT_FIELDS:
        return _audit_decision(policy, name, arguments)
    if policy.shell_tools and name in policy.shell_tools:
        return _shell_decision(policy, arguments.get(policy.shell_tools[name]), arguments)
    return Allow()


def evaluate_tool_call(policy: ToolPolicy, name: object, arguments: object) -> Decision:
    """Allow or deny one tool call; an unexpected shape or path denies, never allows."""
    try:
        return _decide(policy, name, arguments)
    except Exception as exc:  # noqa: BLE001 - a guard that raises would fail open
        return Deny(f"the tool call could not be checked ({type(exc).__name__})")

"""Deny-by-default PreToolUse hook for one Antigravity (``agy``) invocation.

``agy`` runs ``<python> -I -m daydream_backend_antigravity.guard <policy.json>`` with
the hook payload on stdin. It allows a tool when the hook exits 0 with empty stdout,
denies it on a ``{"decision": "deny"}`` object, and fails closed on a non-zero exit.
Only a positive ``Allow`` exits 0 silently; every internal failure prints a denial and
exits non-zero.
"""

from __future__ import annotations

import json
import sys

# An import failure exits non-zero with no stdout, which agy treats as a denial.
from dataclasses import asdict
from pathlib import Path

from daydream.backends.policy import Allow, ToolPolicy, evaluate_tool_call

_REASON_MAX_CHARS = 512


def dump_policy(policy: ToolPolicy) -> str:
    """The policy file this hook reads."""
    values = asdict(policy)
    for name in ("allowed", "audit_symlinks"):
        values[name] = None if values[name] is None else sorted(values[name])
    return json.dumps(values)


def load_policy(text: str) -> ToolPolicy:
    values = json.loads(text)
    allowed, links, server = values.pop("allowed"), values.pop("audit_symlinks"), values.pop("mcp_server")
    return ToolPolicy(allowed=None if allowed is None else frozenset(allowed), audit_symlinks=frozenset(links),
                      mcp_server=None if server is None else (server[0], server[1]), **values)


def _deny(reason: str, exit_code: int) -> int:
    """Print one denial; a denial that cannot be written still blocks through its exit code."""
    try:
        decision = {"decision": "deny", "reason": f"daydream guard: {reason}"[:_REASON_MAX_CHARS]}
        sys.stdout.write(json.dumps(decision) + "\n")
        sys.stdout.flush()
    except Exception:  # noqa: BLE001 - the exit code alone still denies
        return exit_code or 2
    return exit_code


def main(argv: list[str]) -> int:
    """Decide the hook payload on stdin under the policy file named by ``argv[1]``."""
    try:
        policy = load_policy(Path(argv[1]).read_text(encoding="utf-8"))
        payload = json.loads(sys.stdin.read())
        call = payload.get("toolCall") if isinstance(payload, dict) else None
    except Exception as exc:  # noqa: BLE001 - unreadable input or policy fails closed
        return _deny(f"the guard could not read its input ({type(exc).__name__})", 2)
    if not isinstance(call, dict):
        return _deny("the hook payload is malformed", 0)
    decision = evaluate_tool_call(policy, call.get("name"), call.get("args", {}))
    return 0 if isinstance(decision, Allow) else _deny(decision.reason, 0)


if __name__ == "__main__":
    sys.exit(main(sys.argv))

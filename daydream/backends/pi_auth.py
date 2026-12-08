"""Pi's native agent directory and the auth.json literals its stream must never carry."""

from __future__ import annotations

import json
from pathlib import Path
from typing import TYPE_CHECKING

from daydream.redaction import is_credential_field

if TYPE_CHECKING:
    from collections.abc import Mapping

    from daydream.backends import BackendExecutionInput


def pi_agent_dir(execution_input: BackendExecutionInput | None, environment: Mapping[str, str]) -> Path:
    """The captured agent directory, else ``PI_CODING_AGENT_DIR``, else ``$HOME/.pi/agent``."""
    default = str(Path(environment.get("HOME", str(Path.home()))) / ".pi/agent")
    captured = execution_input.pi_agent_dir if execution_input is not None else None
    return captured or Path(environment.get("PI_CODING_AGENT_DIR", default))


def native_auth_literals(agent_dir: Path) -> frozenset[str]:
    """Harvest Pi's native credentials, with their JSON-escaped spellings, for stream scrubbing.

    Pi refreshes auth.json itself, so each invocation harvests it again. Every stdout
    line is scrubbed before parsing: a credential the agent reads back cannot reach
    events, diagnostics or recorded evidence, even inside truncated prose.
    """
    try:
        auth = json.loads((agent_dir / "auth.json").read_text(encoding="utf-8"))
    except (OSError, UnicodeError, ValueError):
        return frozenset()
    entries = [entry for entry in auth.values() if isinstance(entry, dict)] if isinstance(auth, dict) else []
    secrets = [value for entry in entries for key, value in entry.items()
               if isinstance(value, str) and value.strip() and is_credential_field(key, entry)]
    literals: set[str] = set()
    for _ in range(4):  # raw, then each JSON string nesting a JSONL line can add
        literals.update(secrets)
        secrets = [json.dumps(secret)[1:-1] for secret in secrets]
    return frozenset(literals)

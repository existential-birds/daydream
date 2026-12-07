"""Shared assertions for the external protocol-CLI backend contract tests."""

from __future__ import annotations

import hashlib
from pathlib import Path
from typing import Any

from daydream.backends import ResultEvent, TextEvent


def assert_protocol_cli_invariants(fixture: Any, target: Path, prompt: str, events: list[Any], backend: Any
) -> dict[str, Any]:
    """Assert the transport invariants every protocol-CLI backend must hold.

    Returns the recorded observation so the caller can add its backend-specific
    argv assertions.
    """
    observation: dict[str, Any] = fixture.read_observations()[0]
    assert observation["effective_cwd"] == str(target)
    assert observation["inherited_cwd"] == str(target)
    assert observation["stdin_bytes"] == 0
    assert observation["prompt_sha256"] == hashlib.sha256(prompt.encode()).hexdigest()
    assert observation["cwd_canaries"]["SOURCE_CANARY"] is True
    assert observation["walk_truncated"] is False
    assert any(isinstance(event, TextEvent) and event.text == "CURRENT_REASONING_CANARY" for event in events)
    assert len([event for event in events if isinstance(event, ResultEvent)]) == 1
    assert backend._transports == []
    return observation

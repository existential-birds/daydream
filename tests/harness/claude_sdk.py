"""Real Claude SDK message types with test defaults, and a scripted client.

The ``Mock*`` names subclass the SDK dataclasses ClaudeBackend dispatches on, only adding
defaults; patch_claude_sdk installs a client class and scripted_client replays messages,
optionally capturing options and prompt.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import TYPE_CHECKING

from claude_agent_sdk import types as sdk

if TYPE_CHECKING:
    from collections.abc import AsyncIterator, Sequence

    import pytest

MockTextBlock, MockThinkingBlock, MockToolResultBlock = sdk.TextBlock, sdk.ThinkingBlock, sdk.ToolResultBlock


@dataclass
class MockToolUseBlock(sdk.ToolUseBlock):
    input: dict[str, object] = field(default_factory=dict)


@dataclass
class MockAssistantMessage(sdk.AssistantMessage):
    content: list[sdk.ContentBlock] = field(default_factory=list)
    model: str = ""


@dataclass
class MockUserMessage(sdk.UserMessage):
    content: list[sdk.ContentBlock] = field(default_factory=list)


@dataclass
class MockResultMessage(sdk.ResultMessage):
    subtype: str = "success"
    duration_ms: int = 0
    duration_api_ms: int = 0
    is_error: bool = False
    num_turns: int = 1
    session_id: str = ""  # empty suppresses continuation
    total_cost_usd: float | None = 0.001


def patch_claude_sdk(monkeypatch: pytest.MonkeyPatch, client_class: type) -> None:
    """Patch the SDK client ClaudeBackend constructs, for this test only."""
    monkeypatch.setattr("daydream.backends.claude.ClaudeSDKClient", client_class)


def scripted_client(messages: Sequence[object], *, captured: dict[str, object] | None = None) -> type:
    """A client class yielding messages in order; ``captured`` records "options" and the queried "prompt"."""
    capture = {} if captured is None else captured

    class _ScriptedClient:
        def __init__(self, options: object = None) -> None:
            self.options = capture["options"] = options

        async def __aenter__(self) -> _ScriptedClient:
            return self

        async def __aexit__(self, *args: object) -> None:
            return None

        async def query(self, prompt: str) -> None:
            capture["prompt"] = prompt

        async def receive_response(self) -> AsyncIterator[object]:
            for message in messages:
                yield message

    return _ScriptedClient

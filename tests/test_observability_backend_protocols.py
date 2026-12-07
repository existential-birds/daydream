"""Real Claude/Codex/Pi acceptance through runner and loopback OTLP.

Only external SDK/CLI boundaries are doubled: SDK-shaped Claude messages,
public Codex JSONL, and labeled canned Pi JSONL.
Check options, hierarchy, aggregate/capability evidence, usage, two turns, and
privacy. Backend-specific canaries expose cross-task inheritance. Generic gRPC
and all destination HTTP transports retain their real encoders.

The sanitized Pi replay contains placeholder text with pinned native start
1788690314289ms, 86,936 normalized input, 8,401 output, and $0.00402781."""

from __future__ import annotations

import json
import os
import textwrap
from collections.abc import AsyncGenerator, Callable
from pathlib import Path
from typing import TYPE_CHECKING, Any

from daydream.backends import RequestEvent
from daydream.backends.claude import ClaudeBackend
from daydream.run_config import RunConfig
from tests.conftest import ExtDir
from tests.harness.claude_sdk import (
    MockAssistantMessage,
    MockResultMessage,
    MockTextBlock,
    MockToolResultBlock,
    MockToolUseBlock,
    MockUserMessage,
)
from tests.harness.otlp import TraceCollector, attributes, kind_of as _kind

if TYPE_CHECKING:
    import pytest

# Distinct backend canaries expose cross-task, fan-out, and destination leaks.
_CANARIES = {
    "claude": "canary-claude-opus-main-7f3a", "codex": "canary-codex-golden-91bd", "pi": "canary-pi-replay-53ce",
}

_FLOW_IMPORTS = """
import json
from daydream.agent import run_agent
from daydream.extensions import FlowStep, Stop
from daydream.trajectory import DaydreamPhase
"""

_SINGLE_AGENT_BODY = """
output, _, aborted = await run_agent(
    ctx.backend_for("review"), ctx.work.repo, "inspect the sample", phase=DaydreamPhase.REVIEW,
)
(ctx.data["daydream_dir"] / "protocol-result.json").write_text(json.dumps({"output": str(output)}))
return Stop(1) if aborted else None
"""


def _flow(ext_dir: ExtDir, body: str = _SINGLE_AGENT_BODY) -> None:
    source = _FLOW_IMPORTS + "\nasync def probe(ctx):\n"
    source += textwrap.indent(body, "    ")
    source += "\ndef register(r):\n"
    source += "    r.register_phase(FlowStep(name='protocol-acceptance', run=probe))\n"
    source += "    r.set_flow('protocol-acceptance', ['protocol-acceptance'])\n"
    ext_dir.write_module(source)


def _flow_config(make_config: Callable[..., RunConfig], repo: Path, *, backend: str,) -> RunConfig:
    """Pin review_backend so the runner selects the intended real adapter instead of default Claude."""
    return make_config(repo, flow_name="protocol-acceptance", review_backend=backend)


def _configure_otlp(monkeypatch: pytest.MonkeyPatch, endpoint: str, *, protocol: str = "http/protobuf") -> None:
    monkeypatch.setenv("OTEL_EXPORTER_OTLP_TRACES_ENDPOINT", endpoint)
    monkeypatch.setenv("OTEL_EXPORTER_OTLP_TRACES_PROTOCOL", protocol)
    monkeypatch.setenv("OTEL_EXPORTER_OTLP_TRACES_TIMEOUT", "2")
    monkeypatch.setenv("DAYDREAM_TRACE_TO", "otlp")


def _attempt(spans: list[dict[str, Any]]) -> dict[str, Any]:
    attempts = _kind(spans, "attempt")
    assert len(attempts) == 1
    return attempts[0]


def _assert_portable_hierarchy(spans: list[dict[str, Any]]) -> None:
    """One root, one trace, complete chain: run > step > agent > attempt."""
    roots = [span for span in spans if not span.get("parentSpanId")]
    assert len(roots) == 1
    assert len({span["traceId"] for span in spans}) == 1
    by_id = {span["spanId"]: span for span in spans}
    attempt = _attempt(spans)
    agent = by_id[attempt["parentSpanId"]]
    assert attributes(agent)["daydream.span.kind"] == "agent"
    assert attributes(agent)["gen_ai.agent.name"] == "review"
    phase = by_id[agent["parentSpanId"]]
    assert attributes(phase)["daydream.span.kind"] == "step"
    assert phase["parentSpanId"] == roots[0]["spanId"]


def _assert_leak_free(receiver: TraceCollector, *canaries: str) -> None:
    payload = json.dumps([request["body"] for request in receiver.requests])
    for canary in canaries:
        assert canary in payload, f"canary {canary} missing from wire payload"
    home = os.environ.get("HOME", "/home/operator")
    assert home not in payload
    daydream_prices = os.environ.get("DAYDREAM_PRICES_FILE")
    if daydream_prices:
        assert daydream_prices not in payload


# Claude: real ClaudeBackend through the actual SDK option surface


def _claude_messages(canary: str) -> list[Any]:
    usage = {"input_tokens": 60, "output_tokens": 12, "cache_read_input_tokens": 20, "cache_creation_input_tokens": 5}
    return [MockAssistantMessage(
            content=[MockToolUseBlock(id="tool-claude-1", name="Read", input={"path": "src/main.py"})],
            model="claude-opus-4-5-20250901", usage=usage, message_id="msg-claude-1",
        ),
        MockUserMessage(
            content=[MockToolResultBlock(tool_use_id="tool-claude-1", content=f"tool result {canary}", is_error=False)]
        ),
        MockAssistantMessage(content=[MockTextBlock(f"done {canary}")], model="claude-opus-4-5-20250901", usage=usage,
            message_id="msg-claude-2",
        ),
        MockResultMessage(
            subtype="success", duration_ms=150, duration_api_ms=120, is_error=False, session_id="native-claude-session",
            stop_reason="end_turn", total_cost_usd=0.021, usage=usage, result=f"done {canary}",
        ),
    ]


class _RecordingClaudeBackend(ClaudeBackend):
    """Real ClaudeBackend that additionally records RequestEvents for assertion."""

    def __init__(self, recorded: list[RequestEvent], **kwargs: Any) -> None:
        super().__init__(**kwargs)
        self._recorded = recorded

    async def execute(self, cwd: Path, prompt: str, *args: Any, **kwargs: Any) -> AsyncGenerator[Any, None]:
        async for event in super().execute(cwd, prompt, *args, **kwargs):
            if isinstance(event, RequestEvent):
                self._recorded.append(event)
            yield event



# Codex: real CodexBackend replaying committed public JSONL + multi-turn fake

# Pi: real PiBackend with the explicitly labeled long-generation replay


# Real generic HTTP/protobuf + gRPC integration for the destinations (plan 791)


# Step 3 lifecycle matrix: real-runner retry with a failed billed attempt

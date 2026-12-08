"""Recorder steps: one per TurnEndEvent, and a mid-turn failure stays on its in-flight step."""

from typing import TYPE_CHECKING

import pytest

from daydream.agent import run_agent
from daydream.backends import TextEvent, TokenUsage, ToolResultEvent, ToolStartEvent, TurnEndEvent, UsageEvent
from daydream.backends.claude import ClaudeAgentError
from daydream.evidence.models import DaydreamPhase
from tests.harness.backend import ScriptedBackend
from tests.harness.trajectory import make_recorder, read_trajectory

if TYPE_CHECKING:
    from pathlib import Path


async def test_tool_calls_spanning_turn_boundaries_stay_with_their_turns(tmp_path: Path) -> None:
    """Delayed results find their closed host step, and a late native model relabels closed steps."""
    recorder = make_recorder(tmp_path, agent_model_name="claude")
    async with recorder:
        async with recorder.invocation(phase=DaydreamPhase.REVIEW) as inv:
            inv.observe(TextEvent(text="Calling tool..."))
            inv.observe(ToolStartEvent(id="tool_1", name="Read", input={"path": "/x"}))
            inv.observe(TurnEndEvent())
            inv.observe(ToolStartEvent(id="tool_2", name="Read", input={"path": "/y"}))
            inv.observe(TurnEndEvent())
            inv.observe(ToolResultEvent(id="tool_2", output="second", is_error=False))
            inv.observe(ToolResultEvent(id="tool_1", output="first", is_error=False))
        async with recorder.invocation(phase=DaydreamPhase.REVIEW) as inv:
            inv.observe(UsageEvent("turn", TokenUsage(1, 1), model_name="native-model"))
            inv.observe(TextEvent(text="Done."))
            inv.observe(TurnEndEvent())
    agent = [s for s in read_trajectory(recorder.path)["steps"] if s["source"] == "agent"]
    assert len(agent) == 3
    for step, call_id, output in ((agent[0], "tool_1", "first"), (agent[1], "tool_2", "second")):
        assert [call["tool_call_id"] for call in step["tool_calls"]] == [call_id]
        assert [(result["source_call_id"], result["content"])
                for result in step["observation"]["results"]] == [(call_id, output)]
    assert [step["model_name"] for step in agent] == ["native-model"] * 3
    assert [step["extra"]["turn_boundary"] for step in agent] == ["turn_end", "turn_end", "turn_end"]


async def test_mid_turn_backend_error_is_recorded_in_trajectory(tmp_path: Path) -> None:
    """Propagate an SDK error result and persist its error marker/type on the in-flight step."""
    recorder = make_recorder(tmp_path)
    target_path = recorder.path
    backend = ScriptedBackend(events=[
        TextEvent(text="applying fix"), ToolStartEvent(id="t1", name="Edit", input={"path": "a.py"}),
        ToolResultEvent(id="t1", output="ok", is_error=False),
        ClaudeAgentError("Claude agent run failed: error_during_execution"),
    ], model="mock-model")
    # (a) the adapter's exception propagates through the production entrypoint.
    with pytest.raises(ClaudeAgentError):
        async with recorder:
            await run_agent(backend, tmp_path, "fix this", phase=DaydreamPhase.FIX)
    # (b) the emitted trajectory carries the error marker + subtype.
    assert target_path.exists()
    traj = read_trajectory(target_path)
    errored = [s for s in traj["steps"] if s.get("extra", {}).get("error_subtype")]
    assert len(errored) == 1
    assert errored[0]["extra"]["error"] is True
    assert errored[0]["extra"]["error_subtype"] == "ClaudeAgentError"
    # The marker lands on the in-flight Step that already held the turn's
    # output — not a synthetic empty step.
    assert errored[0]["message"] == "applying fix"
    assert errored[0]["tool_calls"][0]["tool_call_id"] == "t1"

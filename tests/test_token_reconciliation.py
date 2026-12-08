"""Authoritative session usage reconciles onto steps so their sum equals final metrics.

run_agent forwards turn boundaries, so per-call granularity survives collapsed per-message usage.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import pytest

from daydream.agent import run_agent
from daydream.backends import (
    AgentEvent,
    ResultEvent,
    TextEvent,
    TokenUsage,
    TurnEndEvent,
    UsageEvent,
)
from daydream.evidence.models import DaydreamPhase
from tests.harness.backend import ScriptedBackend
from tests.harness.trajectory import make_recorder, read_trajectory, step_token_sum

if TYPE_CHECKING:
    from pathlib import Path

_END = ResultEvent(structured_output=None, continuation=None)
# Claude-shaped streams: near-constant single-digit completion per message, then an authoritative call total.
_CALLS: tuple[tuple[DaydreamPhase, int, int], ...] = (
    (DaydreamPhase.REVIEW, 100, 66_737), (DaydreamPhase.FIX, 150, 60_000), (DaydreamPhase.TEST, 200, 55_000))
# One invocation per batch: open-step merges, closed-step folds, zero restatements and minted residual steps.
_SUBSET_BATCHES: tuple[tuple[AgentEvent, ...], ...] = (
    (TextEvent("turn-1"), UsageEvent("turn", TokenUsage(10, 5, 2, 0, 3), cost_usd=0.01, message_id="m1"),
     UsageEvent("turn", TokenUsage(20, 4, 1, 7, 0), cost_usd=0.02, message_id="m2"), TurnEndEvent(),
     TextEvent("turn-2"), UsageEvent("turn", TokenUsage(5, 2), message_id="m3"),
     UsageEvent("total", TokenUsage(35, 11, 3, 7, 3), cost_usd=0.03), TurnEndEvent()),
    # Positive total residuals merge into an open step that already carries keys.
    (TextEvent("open-merge"), UsageEvent("turn", TokenUsage(10, 5, 0, 2, 3), cost_usd=0.01, message_id="m4"),
     UsageEvent("total", TokenUsage(15, 8, 0, 4, 5), cost_usd=0.02)),
    # A subset-only total residual folds onto the closed step without minting a step.
    (TextEvent("closed-subset-only"), UsageEvent("turn", TokenUsage(100, 50), cost_usd=0.01, message_id="m5"),
     TurnEndEvent(), UsageEvent("total", TokenUsage(100, 50, 0, 14, 9), cost_usd=0.01)),
    # A delta-0 restatement with zero subsets mints no phantom step.
    (TextEvent("closed-zero-subset"), UsageEvent("turn", TokenUsage(20, 10), cost_usd=0.01, message_id="m6"),
     TurnEndEvent(), UsageEvent("total", TokenUsage(20, 10, 0, 0, 0), cost_usd=0.01)),
    # A cost-only residual with an unplaced positive subset folds the subset onto the closed step.
    (TextEvent("closed-cost-plus-subset"), UsageEvent("turn", TokenUsage(100, 50), cost_usd=0.01, message_id="m7"),
     TurnEndEvent(), UsageEvent("total", TokenUsage(100, 50, 0, 21, 13), cost_usd=0.03)),
    # Without a closed agent step, a subset-only residual preserves both keys on a minted step.
    (UsageEvent("total", TokenUsage(0, 0, 0, 11, 8), cost_usd=0.0),),
    # A total leaving prompt and cached usage unknown mints them as absent, never zero.
    (UsageEvent("total", TokenUsage(None, 4), cost_usd=0.01),),
)


def _extra(reasoning: int, cache_write: int) -> dict[str, int]:
    return {"reasoning_tokens": reasoning, "cache_write_tokens": cache_write}


async def test_authoritative_usage_reconciles_onto_steps(tmp_path: Path) -> None:
    """Session totals reconcile per call, never cumulatively, and step sums equal final metrics."""
    recorder = make_recorder(tmp_path / "calls")
    async with recorder:
        for index, (phase, prompt_tokens, total) in enumerate(_CALLS):
            await run_agent(ScriptedBackend(events=[
                TextEvent(text=f"turn {index + 1} output"),
                UsageEvent("turn", TokenUsage(prompt_tokens, 12), message_id=f"msg_{index}"),
                TurnEndEvent(message_id=f"msg_{index}"), UsageEvent("total", TokenUsage(600, total), cost_usd=0.5),
                _END], model="mock-model"), tmp_path, f"prompt {index + 1}", phase=phase)
        # With only a user step, an agent step is minted for the metrics.
        async with recorder.invocation(phase=DaydreamPhase.REVIEW) as inv:
            inv.observe_user_step(prompt="go")
            inv.observe(UsageEvent("turn", TokenUsage(100, 25), cost_usd=0.01, message_id="m0"))
            inv.observe(_END)
    traj = read_trajectory(recorder.path)
    agent_steps = [step for step in traj["steps"] if step["source"] == "agent"]
    turn_steps = [step for step in agent_steps if step.get("metrics", {}).get("completion_tokens") == 12]
    assert [step["metrics"]["prompt_tokens"] for step in turn_steps] == [100, 150, 200]
    assert [step["extra"]["daydream_phase"] for step in agent_steps[:6]] == ["review", "review", "fix", "fix",
                                                                             "test", "test"]
    assert agent_steps[-1]["metrics"]["completion_tokens"] == 25
    final = traj["final_metrics"]
    assert final["total_prompt_tokens"] == step_token_sum(traj, "prompt_tokens")
    assert final["total_completion_tokens"] == step_token_sum(traj, "completion_tokens")
    assert final["total_cost_usd"] == pytest.approx(1.51)


async def test_usage_subsets_merge_fold_and_mint_without_phantom_steps(tmp_path: Path) -> None:
    recorder = make_recorder(tmp_path)
    async with recorder:
        for batch in _SUBSET_BATCHES:
            async with recorder.invocation(phase=DaydreamPhase.REVIEW) as inv:
                for event in batch:
                    inv.observe(event)
    metrics = [step["metrics"] for step in read_trajectory(recorder.path)["steps"]]
    assert [entry.get("extra") for entry in metrics] == [
        _extra(3, 7), None, _extra(5, 4), _extra(9, 14), None, _extra(13, 21), None, _extra(8, 11), None]
    assert metrics[6]["cost_usd"] == pytest.approx(0.02)
    assert metrics[7] == {"extra": _extra(8, 11)}
    assert metrics[8] == {"completion_tokens": 4, "cost_usd": 0.01}

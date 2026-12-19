"""Authoritative session usage reconciles onto steps so their sum equals final metrics."""

from __future__ import annotations

from typing import TYPE_CHECKING

import pytest

from daydream.backends import AgentEvent, TextEvent, TokenUsage, TurnEndEvent, UsageEvent
from daydream.evidence.models import DaydreamPhase
from tests.harness.trajectory import make_recorder, read_trajectory

if TYPE_CHECKING:
    from pathlib import Path

_U, _T, _TE = UsageEvent, TextEvent, TurnEndEvent
_SUBSET_BATCHES: tuple[tuple[AgentEvent, ...], ...] = (
    (_T("turn-1"), _U("turn", TokenUsage(10, 5, 2, 0, 3), cost_usd=0.01, message_id="m1"),
     _U("turn", TokenUsage(20, 4, 1, 7, 0), cost_usd=0.02, message_id="m2"), _TE(),
     _T("turn-2"), _U("turn", TokenUsage(5, 2), message_id="m3"),
     _U("total", TokenUsage(35, 11, 3, 7, 3), cost_usd=0.03), _TE()),
    (_T("open-merge"), _U("turn", TokenUsage(10, 5, 0, 2, 3), cost_usd=0.01, message_id="m4"),
     _U("total", TokenUsage(15, 8, 0, 4, 5), cost_usd=0.02)),
    (_T("closed-subset-only"), _U("turn", TokenUsage(100, 50), cost_usd=0.01, message_id="m5"), _TE(),
     _U("total", TokenUsage(100, 50, 0, 14, 9), cost_usd=0.01)),
    (_T("closed-zero-subset"), _U("turn", TokenUsage(20, 10), cost_usd=0.01, message_id="m6"), _TE(),
     _U("total", TokenUsage(20, 10, 0, 0, 0), cost_usd=0.01)),
    (_T("closed-cost-plus-subset"), _U("turn", TokenUsage(100, 50), cost_usd=0.01, message_id="m7"), _TE(),
     _U("total", TokenUsage(100, 50, 0, 21, 13), cost_usd=0.03)),
    (_U("total", TokenUsage(0, 0, 0, 11, 8), cost_usd=0.0),),
    (_U("total", TokenUsage(None, 4), cost_usd=0.01),),
)


async def test_usage_subsets_merge_fold_and_mint_without_phantom_steps(tmp_path: Path) -> None:
    recorder = make_recorder(tmp_path)
    async with recorder:
        for batch in _SUBSET_BATCHES:
            async with recorder.invocation(phase=DaydreamPhase.REVIEW) as inv:
                for event in batch:
                    inv.observe(event)
    traj = read_trajectory(recorder.path)
    metrics = [step["metrics"] for step in traj["steps"]]
    assert all(traj["final_metrics"][f"total_{k}"] == sum(e.get(k) or 0 for e in metrics)
               for k in ("prompt_tokens", "completion_tokens"))
    assert [entry.get("extra") for entry in metrics] == [
        {"reasoning_tokens": 3, "cache_write_tokens": 7}, None, {"reasoning_tokens": 5, "cache_write_tokens": 4},
        {"reasoning_tokens": 9, "cache_write_tokens": 14}, None, {"reasoning_tokens": 13, "cache_write_tokens": 21},
        None, {"reasoning_tokens": 8, "cache_write_tokens": 11}, None]
    assert (metrics[6]["cost_usd"], metrics[7], metrics[8]) == (
        pytest.approx(0.02), {"extra": {"reasoning_tokens": 8, "cache_write_tokens": 11}},
        {"completion_tokens": 4, "cost_usd": 0.01})
    assert all(traj["final_metrics"]["extra"][k] == sum((e.get("extra") or {}).get(k) or 0 for e in metrics)
               for k in ("reasoning_tokens", "cache_write_tokens"))

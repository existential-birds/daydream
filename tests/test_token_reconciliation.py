"""Authoritative session usage must reconcile onto steps so their sum equals
final metrics. run_agent must forward turn boundaries to preserve granularity."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

from daydream.agent import run_agent
from daydream.backends import (
    AgentEvent,
    ResultEvent,
    TextEvent,
    TokenUsage,
    ToolResultEvent,
    ToolStartEvent,
    TurnEndEvent,
    UsageEvent,
)
from daydream.evidence.models import DaydreamPhase
from tests.harness.backend import ScriptedBackend
from tests.harness.trajectory import (
    make_recorder,
    read_trajectory,
    step_token_sum,
)

# -- Per-phase session totals (one run_agent call per phase) -----------------
# Claude-shaped stream: near-constant single-digit completion_tokens per
# message, with the authoritative whole-call session total on the total UsageEvent.
_PHASE_SESSION_TOTALS: list[int] = [66_737, 60_000, 55_000]
PHASES = [DaydreamPhase.REVIEW, DaydreamPhase.FIX, DaydreamPhase.TEST]


def _make_backend(turn_idx: int) -> ScriptedBackend:
    """Claude-shaped usage: single-digit per-message completion followed by
    an authoritative per-call total, in real SDK emission order."""
    return ScriptedBackend(events=[TextEvent(text=f"turn {turn_idx + 1} output"),
            # near-constant single-digit completion (SDK bug shape)
            UsageEvent("turn", TokenUsage([100, 150, 200][turn_idx], 12), message_id=f"msg_{turn_idx:02d}"),
            TurnEndEvent(message_id=f"msg_{turn_idx:02d}"),
            UsageEvent("total", TokenUsage(600, _PHASE_SESSION_TOTALS[turn_idx]), cost_usd=0.5),
            ResultEvent(structured_output=None, continuation=None),
        ], model="mock-model",
    )


async def _run_three_turns(tmp_path: Path) -> dict[str, Any]:
    """Drive 3 sequential run_agent() calls, return the trajectory dict."""
    recorder = make_recorder(tmp_path)
    async with recorder:
        for i in range(3):
            backend = _make_backend(i)
            await run_agent(backend, tmp_path, f"prompt {i + 1}", phase=PHASES[i])
    return read_trajectory(recorder.path)

async def _run_write_agent(tmp_path: Path, *, content: str) -> dict[str, Any]:
    """One real run_agent call with a 16 KB Write argument to exercise the token floor."""
    events: list[AgentEvent] = [TextEvent(text="turn 0"),
        ToolStartEvent(id="w1", name="Write", input={"file_path": "/tmp/f.txt", "content": content}),
        ToolResultEvent(id="w1", output="ok", is_error=False),
        UsageEvent("turn", TokenUsage(100, 10), message_id="m0"),
        TurnEndEvent(message_id="m0"),
        UsageEvent("total", TokenUsage(600, 66_737), cost_usd=0.5),
        ResultEvent(structured_output=None, continuation=None),
    ]
    recorder = make_recorder(tmp_path)
    async with recorder:
        await run_agent(
            ScriptedBackend(events=events, model="mock-model"), tmp_path, "prompt", phase=DaydreamPhase.REVIEW
        )
    return read_trajectory(recorder.path)


def _tool_argument_floor(traj: dict[str, Any]) -> Any:
    """floor = SUM(len(json.dumps(tool_call['arguments'])) / 4) over recorded calls."""
    total = 0
    for s in traj["steps"]:
        for tc in s.get("tool_calls") or []:
            total += len(json.dumps(tc["arguments"]))
    return total // 4

async def _assert_subset_reconciliation(tmp_path: Path) -> None:
    """Verify reasoning/cache_write subset merging, closed-step folding, and zero-restatement silence."""
    sub_rec = make_recorder(tmp_path)
    async with sub_rec:
        async with sub_rec.invocation(phase=DaydreamPhase.REVIEW) as inv:
            for ev in (
                TextEvent("turn-1"),
                UsageEvent("turn", TokenUsage(10, 5, 2, 0, 3), cost_usd=0.01, message_id="m1"),
                UsageEvent("turn", TokenUsage(20, 4, 1, 7, 0), cost_usd=0.02, message_id="m2"),
                TurnEndEvent(),
                TextEvent("turn-2"),
                UsageEvent("turn", TokenUsage(5, 2), message_id="m3"),
                UsageEvent("total", TokenUsage(35, 11, 3, 7, 3), cost_usd=0.03),
                TurnEndEvent(),
            ):
                inv.observe(ev)
        invocations: tuple[tuple[AgentEvent, ...], ...] = (
            # Positive total residuals merge into an open step that already carries keys.
            (
                TextEvent("open-merge"),
                UsageEvent("turn", TokenUsage(10, 5, 0, 2, 3), cost_usd=0.01, message_id="m4"),
                UsageEvent("total", TokenUsage(15, 8, 0, 4, 5), cost_usd=0.02),
            ),
            # Closed step + subset-only total residual folds onto the closed step without minting a step.
            (
                TextEvent("closed-subset-only"),
                UsageEvent("turn", TokenUsage(100, 50), cost_usd=0.01, message_id="m5"),
                TurnEndEvent(),
                UsageEvent("total", TokenUsage(100, 50, 0, 14, 9), cost_usd=0.01),
            ),
            # Closed step + delta-0 restatement with reasoning=0/cache_write=0 mints no phantom step.
            (
                TextEvent("closed-zero-subset"),
                UsageEvent("turn", TokenUsage(20, 10), cost_usd=0.01, message_id="m6"),
                TurnEndEvent(),
                UsageEvent("total", TokenUsage(20, 10, 0, 0, 0), cost_usd=0.01),
            ),
            # Closed step + cost-only residual with unplaced positive subset folds subset onto closed step.
            (
                TextEvent("closed-cost-plus-subset"),
                UsageEvent("turn", TokenUsage(100, 50), cost_usd=0.01, message_id="m7"),
                TurnEndEvent(),
                UsageEvent("total", TokenUsage(100, 50, 0, 21, 13), cost_usd=0.03),
            ),
            # No closed agent step + subset-only total residual preserves both keys on a minted step.
            (UsageEvent("total", TokenUsage(0, 0, 0, 11, 8), cost_usd=0.0),),
            # A total leaving prompt and cached usage unknown mints them as absent, never zero.
            (UsageEvent("total", TokenUsage(None, 4), cost_usd=0.01),),
        )
        for batch in invocations:
            async with sub_rec.invocation(phase=DaydreamPhase.REVIEW) as next_inv:
                for event in batch:
                    next_inv.observe(event)
    sub_steps = read_trajectory(sub_rec.path)["steps"]
    assert len(sub_steps) == 9
    assert sub_steps[0]["metrics"]["extra"] == {"reasoning_tokens": 3, "cache_write_tokens": 7}
    assert "extra" not in sub_steps[1]["metrics"]
    assert sub_steps[2]["metrics"]["extra"] == {"reasoning_tokens": 5, "cache_write_tokens": 4}
    assert sub_steps[3]["metrics"]["extra"] == {"reasoning_tokens": 9, "cache_write_tokens": 14}
    assert "extra" not in sub_steps[4]["metrics"]
    assert sub_steps[5]["metrics"]["extra"] == {"reasoning_tokens": 13, "cache_write_tokens": 21}
    assert sub_steps[6]["metrics"]["cost_usd"] == pytest.approx(0.02)
    assert "extra" not in sub_steps[6]["metrics"]
    assert sub_steps[7]["metrics"] == {"extra": {"reasoning_tokens": 8, "cache_write_tokens": 11}}
    assert sub_steps[8]["metrics"] == {"completion_tokens": 4, "cost_usd": 0.01}


async def test_authoritative_usage_reconciles_onto_steps(tmp_path: Path) -> None:
    """Session totals reconcile per call, never cumulatively, and step sums equal final metrics."""
    traj = await _run_write_agent(tmp_path / "write", content="y" * 16_000)
    assert traj["final_metrics"]["total_completion_tokens"] >= _tool_argument_floor(traj)
    # With only a user/context step, mint an agent step for metrics.
    recorder = make_recorder(tmp_path / "minted")
    async with recorder:
        async with recorder.invocation(phase=DaydreamPhase.REVIEW) as inv:
            inv.observe_user_step(prompt="go")  # non-agent user step only
            # No TextEvent/TurnEnd: self.steps non-empty but no agent step.
            inv.observe(UsageEvent("turn", TokenUsage(100, 25), cost_usd=0.01, message_id="m0"))
            inv.observe(ResultEvent(structured_output=None, continuation=None))
    traj = read_trajectory(recorder.path)
    final = traj["final_metrics"]
    step_sum = step_token_sum(traj, "completion_tokens")
    assert final.get("total_completion_tokens") == 25
    assert step_sum == 25
    traj = await _run_three_turns(tmp_path / "phases")

    agent_steps = [s for s in traj["steps"] if s["source"] == "agent"]

    # Per-call values -- NOT cumulative. Read off the per-turn steps only
    # (completion == the near-constant single digit 12 distinguishes them from
    # the residual total-usage steps; do not index agent_steps[i], the residual
    # steps shift indices).
    turn_steps = [s for s in agent_steps
        if s.get("metrics")
        and s["metrics"].get("prompt_tokens")
        and s["metrics"].get("completion_tokens") == 12
    ]
    assert [s["metrics"]["prompt_tokens"] for s in turn_steps] == [100, 150, 200]
    assert [step["extra"]["daydream_phase"] for step in agent_steps] == [
        "review", "review", "fix", "fix", "test", "test",
    ]
    final = traj["final_metrics"]
    assert final["total_prompt_tokens"] == step_token_sum(traj, "prompt_tokens") == 1800
    assert final["total_completion_tokens"] == step_token_sum(traj, "completion_tokens") == 181_737
    assert final["total_cost_usd"] == pytest.approx(1.5)
    await _assert_subset_reconciliation(tmp_path / "subsets")

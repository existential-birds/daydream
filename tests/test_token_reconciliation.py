"""Authoritative session usage reconciles onto steps so their sum equals final metrics."""

from __future__ import annotations

from typing import TYPE_CHECKING

import pytest

from daydream.backends import AgentEvent, TextEvent, TokenUsage, TurnEndEvent, UsageEvent
from daydream.evidence.models import DaydreamPhase, UsageLedger
from tests.harness.trajectory import make_recorder, read_trajectory

if TYPE_CHECKING:
    from pathlib import Path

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


async def test_usage_subsets_merge_fold_and_mint_without_phantom_steps(tmp_path: Path) -> None:
    """Totals reconcile per invocation: residuals merge, fold or mint, and step sums equal final metrics."""
    recorder = make_recorder(tmp_path)
    async with recorder:
        for batch in _SUBSET_BATCHES:
            async with recorder.invocation(phase=DaydreamPhase.REVIEW) as inv:
                for event in batch:
                    inv.observe(event)
    traj = read_trajectory(recorder.path)
    metrics = [step["metrics"] for step in traj["steps"]]
    for key in ("prompt_tokens", "completion_tokens"):
        assert traj["final_metrics"][f"total_{key}"] == sum(entry.get(key) or 0 for entry in metrics)
    assert [entry.get("extra") for entry in metrics] == [
        _extra(3, 7), None, _extra(5, 4), _extra(9, 14), None, _extra(13, 21), None, _extra(8, 11), None]
    assert metrics[6]["cost_usd"] == pytest.approx(0.02)
    assert metrics[7] == {"extra": _extra(8, 11)}
    assert metrics[8] == {"completion_tokens": 4, "cost_usd": 0.01}
    final_extra = traj["final_metrics"]["extra"]
    for key in ("reasoning_tokens", "cache_write_tokens"):
        assert final_extra[key] == sum((entry.get("extra") or {}).get(key) or 0 for entry in metrics)


def test_usage_ledger_usage_and_final_metrics_extra_omit_absent_dimensions() -> None:
    """Observed reasoning/cache-write (including zero) project to usage and seal extra; absent stay omitted."""
    empty = UsageLedger()
    assert empty.usage() == {}
    assert empty.final_metrics(0) == {"total_steps": 0}

    empty.charge("review", prompt=10, completion=4, reasoning=0, cache_creation=0)
    assert empty.cost_sources == set()
    assert empty.usage() == {
        "prompt_tokens": 10, "completion_tokens": 4, "reasoning_tokens": 0,
        "cache_write_tokens": 0, "total_tokens": 14}
    assert empty.final_metrics(4) == {
        "total_prompt_tokens": 10, "total_completion_tokens": 4, "total_steps": 4,
        "extra": {"reasoning_tokens": 0, "cache_write_tokens": 0}}

    full = UsageLedger()
    full.charge("review", prompt=10, completion=4, cached=2, reasoning=1, cache_creation=3, cost=0.001)
    assert list(full.usage()) == [
        "prompt_tokens", "completion_tokens", "cached_tokens", "reasoning_tokens",
        "cache_write_tokens", "cost_usd", "total_tokens"]


def test_usage_ledger_folds_forks_once_with_scope_extras_and_cost_sources() -> None:
    """Folding merges phase shares, reasoning/cache extras and observed cost provenance once."""
    parent, child = UsageLedger(), UsageLedger()
    parent.charge("review", prompt=100, completion=10, cost=0.01, cost_source="estimated")
    parent.charge("review", prompt=1, cost=None, cost_source="reported")  # absent cost records no source
    child.charge("review", prompt=50, completion=5, reasoning=3, cache_creation=2,
                 cost=0.02, cost_source="reported")
    child.charge("challenge", cache_creation=0, cost=0.0, cost_source="reported")
    assert (parent.cost_sources, parent.phases["review"].cost_sources) == ({"estimated"}, {"estimated"})

    parent.fold(child)
    usage = parent.usage()
    assert usage["cost_usd"] == pytest.approx(0.03)
    assert {key: value for key, value in usage.items() if key != "cost_usd"} == {
        "prompt_tokens": 151, "completion_tokens": 15, "reasoning_tokens": 3,
        "cache_write_tokens": 2, "total_tokens": 166}
    metrics = parent.final_metrics(2)
    assert metrics["total_cost_usd"] == pytest.approx(0.03)
    assert {key: value for key, value in metrics.items() if key != "total_cost_usd"} == {
        "total_prompt_tokens": 151, "total_completion_tokens": 15, "total_steps": 2,
        "extra": {"daydream_metric_scope": "whole_run_including_forks",
                  "total_steps_scope": "local_trajectory",
                  "reasoning_tokens": 3, "cache_write_tokens": 2}}
    assert parent.cost_sources == {"estimated", "reported"}
    assert parent.phases["review"].cost_sources == {"estimated", "reported"}
    assert parent.phases["challenge"].cost_sources == {"reported"}

    folded = UsageLedger()
    plain = UsageLedger()
    plain.charge("fix", prompt=2)
    folded.fold(plain)
    assert folded.final_metrics(0) == {
        "total_prompt_tokens": 2, "total_steps": 0,
        "extra": {"daydream_metric_scope": "whole_run_including_forks",
                  "total_steps_scope": "local_trajectory"}}

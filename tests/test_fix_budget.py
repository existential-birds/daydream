"""Per-file-group budget precedence; real-path enforcement: test_precision_budgets_and_tiers.py."""

from __future__ import annotations

from typing import TYPE_CHECKING

from daydream.file_group_budget import FileGroupBudget
from tests.harness.fake_clock import FakeClock

if TYPE_CHECKING:
    import pytest


def test_group_budget_items_outrank_wall_time_and_deadline_tracks_clock(monkeypatch: pytest.MonkeyPatch) -> None:
    budget = FileGroupBudget(max_wall_seconds=0.0, max_serial_items=1)
    budget.record_item()
    assert budget.check() == "group_serial_item_limit"
    fake = FakeClock(monotonic_value=1_000.0).install(monkeypatch)
    budget = FileGroupBudget(max_wall_seconds=600.0, max_serial_items=6)
    assert (budget.deadline, budget.remaining(), budget.check()) == (1_600.0, 600.0, None)
    fake.advance(600.0)
    assert (budget.check(), budget.remaining()) == ("group_wall_budget_exceeded", 0.0)
    fake.advance(1.0)
    assert budget.remaining() == 0.0  # clamped, never negative

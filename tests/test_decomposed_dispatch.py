"""Deterministic contract tests for B>=2 decomposition, risk/LPT batch ordering, and solo capacity retry."""

from __future__ import annotations

from types import SimpleNamespace
from typing import TYPE_CHECKING, Any

import anyio
import pytest

from daydream.committed_review import run_committed_review
from daydream.review_capacity import MIN_WORK_CALLS, ScheduleBudgets, follow_up_groups
from daydream.review_system1_hooks import System1Hooks
from tests.harness.fake_clock import FakeClock
from tests.harness.git_helpers import seed_feature_branch
from tests.harness.review_agent import Reviewer, install
from tests.test_committed_review import request_for, sealed_of
from tests.test_deep_orchestrator import _profile_with_pipeline

if TYPE_CHECKING:
    from pathlib import Path

    from daydream.host_tools import HostToolBinding


@pytest.fixture(autouse=True)
def fake_clock(monkeypatch: pytest.MonkeyPatch) -> FakeClock:
    return FakeClock(monotonic_value=100.0).install(monkeypatch)


def _seed_batches(repo: Path, batch_sizes: list[int]) -> None:
    """Create *len(batch_sizes)* distinct 4-file batches with controlled diff sizes."""
    base: dict[str, str | bytes] = {}
    feature: dict[str, str | bytes] = {}
    idx = 0
    for b_idx, pad_lines in enumerate(batch_sizes):
        for local in range(4):
            name = f"b{b_idx:02d}_m{local:02d}.py"
            base[name] = f"def helper_{idx}(x: int) -> int:\n    return x + 1\n"
            pad = "".join(f"    v_{k} = x + {k}  # batch {b_idx} padding line {k:03d}\n" for k in range(pad_lines))
            feature[name] = f"def helper_{idx}(x: int) -> int:\n{pad}    return x / 0\n"
            idx += 1
    seed_feature_branch(repo, base=base, feature=feature)


async def test_b2_to_b4_decomposes_concurrently_while_b1_keeps_single_batch_fast_path(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    assert not ScheduleBudgets.carve(started=0.0, deadline=120.0, tool_calls=60, batch_count=1).decompose
    for count in (2, 3, 4):
        assert ScheduleBudgets.carve(started=0.0, deadline=120.0, tool_calls=60, batch_count=count).decompose
    assert ScheduleBudgets.carve(started=0.0, deadline=120.0, tool_calls=20, batch_count=4).decompose
    tight = ScheduleBudgets.carve(started=0.0, deadline=120.0, tool_calls=18, batch_count=4)
    assert not tight.decompose
    assert tight.investigation.limit is not None
    assert tight.investigation.limit - tight.cross_calls < MIN_WORK_CALLS * 4

    b1_repo = tmp_path / "one_batch"
    _seed_batches(b1_repo, [1])
    install(monkeypatch, Reviewer())
    profile = _profile_with_pipeline(reviewer_investigation_budget_s=120, reviewer_tool_call_budget=60)
    b1_value = sealed_of(await run_committed_review(request_for(b1_repo, profile=profile)))
    assert b1_value["settings"]["assignment_policy"] == {
        "name": "broad", "decomposed": False, "planned_assignments": 1, "cross_assignment": "not_applicable",
    }

    b2_repo = tmp_path / "two_batches"
    _seed_batches(b2_repo, [1, 1])
    entered = 0
    both_entered = anyio.Event()

    async def concurrent_discovery(binding: HostToolBinding, value: dict[str, Any], _: int) -> dict[str, Any]:
        nonlocal entered
        del binding
        entered += 1
        if entered == 2:
            both_entered.set()
        with anyio.fail_after(5.0):
            await both_entered.wait()
        return value

    install(monkeypatch, Reviewer(hooks={"discovery": concurrent_discovery}))
    b2_value = sealed_of(await run_committed_review(request_for(b2_repo, profile=profile)))
    assert b2_value["settings"]["assignment_policy"] == {
        "name": "broad", "decomposed": True, "planned_assignments": 2, "cross_assignment": "required",
    }
    assert b2_value["terminal_result"]["analysis_state"] == "complete"


async def test_lpt_orders_largest_decomposed_batch_first_at_t0(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    repo = tmp_path / "lpt_order"
    _seed_batches(repo, [1, 25, 4])
    reviewer = Reviewer()
    install(monkeypatch, reviewer)
    profile = _profile_with_pipeline(reviewer_investigation_budget_s=120, reviewer_tool_call_budget=80)
    value = sealed_of(await run_committed_review(request_for(repo, profile=profile)))
    discovery_attempts = sorted(
        (a for a in value["attempts"] if a["kind"] == "discovery"),
        key=lambda a: int(a["attempt_id"].split(":")[-1]),
    )
    assert len(discovery_attempts) == 3
    assert [a["targets"][0][:3] for a in discovery_attempts] == ["b01", "b02", "b00"]


def test_order_batches_prioritizes_hard_denied_paths_without_system1_hints() -> None:
    fake_review = SimpleNamespace(
        targets={
            "big.py": SimpleNamespace(file="src/big.py"),
            "auth.py": SimpleNamespace(file="auth/tokens.py"),
            "small.py": SimpleNamespace(file="src/small.py"),
        },
        inputs=SimpleNamespace(diffs={"big.py": "x" * 500, "auth.py": "x" * 10, "small.py": "x" * 20}),
    )
    ordered = System1Hooks(None, {}).order_batches([("small.py",), ("big.py",), ("auth.py",)], fake_review)  # type: ignore[arg-type]
    assert ordered == [["auth.py"], ["big.py"], ["small.py"]]


def test_follow_up_groups_retries_solo_capacity_stopped_target_unsupplied_once() -> None:
    attempt = SimpleNamespace(
        attempt_id="a1", kind="discovery", targets=("t1",), progress=False,
        binding=SimpleNamespace(fatal_error=SimpleNamespace(code="native_capacity")),
    )
    fake_review = SimpleNamespace(
        attempts={"a1": attempt}, closed_attempts={"a1", "a2"}, decisions={}, owners={}, targets={"t1": object()},
    )
    followed, unsupplied = set[str](), set[str]()
    first = follow_up_groups(fake_review, System1Hooks(None, {}), followed, unsupplied)  # type: ignore[arg-type]
    assert first == [(["t1"], False)]
    unsupplied.add("t1")
    attempt2 = SimpleNamespace(
        attempt_id="a2", kind="follow_up", targets=("t1",), progress=False,
        binding=SimpleNamespace(fatal_error=SimpleNamespace(code="native_capacity")),
    )
    fake_review.attempts["a2"] = attempt2
    second = follow_up_groups(fake_review, System1Hooks(None, {}), followed, unsupplied)  # type: ignore[arg-type]
    assert second == []

"""Deterministic contract tests for B>=2 decomposition, risk/LPT batch ordering, and solo capacity retry."""

from __future__ import annotations

from types import SimpleNamespace
from typing import TYPE_CHECKING, Any

import anyio
import pytest

from daydream import review_stage_inputs
from daydream.committed_review import run_committed_review
from daydream.committed_review_model import HunkTarget
from daydream.diff_parser import HUNK_HEADER
from daydream.review_admission import Attempt
from daydream.review_budget import ReasonCode
from daydream.review_capacity import MIN_WORK_CALLS, ScheduleBudgets, follow_up_groups
from daydream.review_stage_inputs import BATCH_MAX_BYTES, TARGET_MAX_BYTES, StageInputs, plan_targets
from daydream.review_system1 import ReviewPrefetchHints
from daydream.review_system1_hooks import System1Hooks
from tests.harness.fake_clock import FakeClock
from tests.harness.git_helpers import git, seed_feature_branch
from tests.harness.review_agent import Reviewer, install, lookup
from tests.test_committed_review import request_for, sealed_of
from tests.test_deep_orchestrator import _profile_with_pipeline

if TYPE_CHECKING:
    from collections.abc import Sequence
    from pathlib import Path

    from daydream.committed_review_model import ReviewTarget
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
    assert tight.local is tight.investigation
    assert (tight.local.deadline, tight.local.deadline_owner is tight.ledger) == (120.0, True)
    assert set(tight.local_reserves) == {"challenge_tool_calls", "finalization_s"}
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


def test_order_batches_prioritizes_hard_denied_then_production_before_tests() -> None:
    fake_review = SimpleNamespace(
        targets={
            "big.py": SimpleNamespace(file="src/big.py"),
            "auth.py": SimpleNamespace(file="auth/tokens.py"),
            "small.py": SimpleNamespace(file="src/small.py"),
            "test_big.py": SimpleNamespace(file="tests/test_big.py"),
        },
        inputs=SimpleNamespace(diffs={"big.py": "x" * 500, "auth.py": "x" * 10, "small.py": "x" * 20,
                                      "test_big.py": "x" * 900}),
    )
    batches = [("small.py",), ("test_big.py",), ("big.py",), ("auth.py",)]
    ordered = System1Hooks(None, {}).order_batches(batches, fake_review)  # type: ignore[arg-type]
    assert ordered == [["auth.py"], ["big.py"], ["small.py"], ["test_big.py"]]
    hinted = System1Hooks(None, {})
    hinted.hints = ReviewPrefetchHints()
    assert hinted.order_batches(batches, fake_review) == [  # type: ignore[arg-type]
        ["big.py"], ["small.py"], ["auth.py"], ["test_big.py"]]


def test_follow_up_groups_retries_solo_capacity_stopped_target_unsupplied_once() -> None:
    cap_binding = SimpleNamespace(fatal_error=SimpleNamespace(code="native_capacity"))
    attempt = Attempt(attempt_id="a1", kind="discovery", targets=("t1",), claims={}, binding=cap_binding)  # type: ignore[arg-type]
    superseded = Attempt(attempt_id="a0", kind="discovery", targets=("t1",), claims={}, superseded_by="a1",
                         binding=cap_binding)  # type: ignore[arg-type]
    fake_review = SimpleNamespace(
        attempts={"a0": superseded, "a1": attempt}, closed_attempts={"a0", "a1", "a2"},
        decisions={}, owners={}, targets={"t1": object()},
    )
    unsupplied = set[str]()
    first = follow_up_groups(fake_review, System1Hooks(None, {}), unsupplied)  # type: ignore[arg-type]
    assert first == [(["t1"], False)]
    assert (superseded.dispatch.followed, attempt.dispatch.followed) == (False, True)
    unsupplied.add("t1")
    attempt2 = Attempt(attempt_id="a2", kind="follow_up", targets=("t1",), claims={}, binding=cap_binding)  # type: ignore[arg-type]
    fake_review.attempts["a2"] = attempt2
    second = follow_up_groups(fake_review, System1Hooks(None, {}), unsupplied)  # type: ignore[arg-type]
    assert second == []


def _new_file_diff(path: str, lines: list[str]) -> str:
    body = "".join(f"+{line}\n" for line in lines)
    return (f"diff --git a/{path} b/{path}\nnew file mode 100644\n--- /dev/null\n+++ b/{path}\n"
            f"@@ -0,0 +1,{len(lines)} @@\n{body}")


def _captured_batches(tmp_path: Path, name: str, diff: str, files: list[str],
                      graph: dict[str, set[str]]) -> tuple[StageInputs, list[tuple[str, ...]]]:
    path = tmp_path / name
    path.write_text(diff)
    inputs = StageInputs.capture(path, files, None)
    return inputs, inputs.batches([target.target_id for target in inputs.targets], graph)


def _lf_lines(text: str) -> list[str]:
    lines = text.split("\n")
    return [line + "\n" for line in lines[:-1]] + ([lines[-1]] if lines[-1] else [])


def _chunk_payload(text: str) -> list[str]:
    lines = _lf_lines(text)
    return lines[next(i for i, line in enumerate(lines) if line.startswith("@@ ")) + 1:]


def _assert_chunk_target(target: ReviewTarget, text: str, path: str, *, limit: int = TARGET_MAX_BYTES) -> None:
    lines = _lf_lines(text)
    start = next(i for i, line in enumerate(lines) if line.startswith("@@ "))
    match = HUNK_HEADER.match(lines[start])
    assert match is not None
    assert target.kind == "hunk"
    assert target.file == path
    assert target.target_id.startswith("part:")
    payload = lines[start + 1:]
    assert sum(len(line.encode()) for line in payload) <= limit
    header = (int(match[1]), int(match[2] or 1), int(match[3]), int(match[4] or 1))
    assert header == (target.old_start, target.old_count, target.new_start, target.new_count)
    stripped = [line.removesuffix("\n") for line in payload]
    assert (sum(line[:1] in {"-", " ", ""} for line in stripped),
            sum(line[:1] in {"+", " ", ""} for line in stripped)) == (
                target.old_count, target.new_count)


def _assert_contiguous_refs(chunks: Sequence[tuple[ReviewTarget, str]], old_total: int, new_total: int) -> None:
    for side, total in (("old", old_total), ("new", new_total)):
        ranges = sorted((ref.source_range.start, ref.source_range.end) for target, _ in chunks
                        for ref in target.source_options if ref.side == side and ref.source_range is not None)
        if total == 0:
            assert not ranges
            continue
        assert ranges[0][0] == 1
        assert ranges[-1][1] == total
        assert all(ranges[i][1] + 1 == ranges[i + 1][0] for i in range(len(ranges) - 1))


def test_oversized_hunks_chunk_into_bounded_targets() -> None:
    added = [f"+VALUE_{i:04d} = compute_with_long_context({i}, {i + 1})  # padding\n" for i in range(900)]
    modified = [line for i in range(600) for line in (
        f"-old_{i:04d} = compute_old_value({i})  # padding\n",
        f"+new_{i:04d} = compute_new_value({i})  # padding\n")]
    modified.append("\\ No newline at end of file\n")
    deleted = [f"-REMOVED_{i:04d} = compute_removed_value({i})  # padding\n" for i in range(900)]
    diff = "".join([
        "diff --git a/added.py b/added.py\nnew file mode 100644\n--- /dev/null\n+++ b/added.py\n"
        f"@@ -0,0 +1,{len(added)} @@\n", *added,
        "diff --git a/modified.py b/modified.py\n--- a/modified.py\n+++ b/modified.py\n@@ -1,600 +1,600 @@\n",
        *modified,
        "diff --git a/deleted.py b/deleted.py\ndeleted file mode 100644\n--- a/deleted.py\n+++ /dev/null\n"
        f"@@ -1,{len(deleted)} +0,0 @@\n", *deleted,
        "diff --git a/single.py b/single.py\nnew file mode 100644\n--- /dev/null\n+++ b/single.py\n"
        "@@ -0,0 +1,1 @@\n+" + "x" * (TARGET_MAX_BYTES * 2) + "\n",
    ])
    planned: dict[str, list[tuple[ReviewTarget, str]]] = {
        "added.py": [], "modified.py": [], "deleted.py": [], "single.py": []}
    for target, text in plan_targets(diff, planned):
        planned[target.file].append((target, text))
    expected = {"added.py": (added, 0, 900), "modified.py": (modified, 600, 600), "deleted.py": (deleted, 900, 0)}
    for path, (payload, old_total, new_total) in expected.items():
        chunks = planned[path]
        assert len(chunks) >= 2
        for target, text in chunks:
            _assert_chunk_target(target, text, path)
        assert [line for _, text in chunks for line in _chunk_payload(text)] == payload
        _assert_contiguous_refs(chunks, old_total, new_total)
    single = planned["single.py"]
    assert len(single) == 1
    assert single[0][0].kind == "hunk"
    assert single[0][0].new_count == 1
    assert len(single[0][1].encode()) > TARGET_MAX_BYTES


def test_chunk_headers_track_zero_count_line_positions(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(review_stage_inputs, "TARGET_MAX_BYTES", 30)
    payload = [
        " ctx = 1\n", "-old_line = 1\n", "-old_line = 2\n",
        "+new_line = 1\n", "+new_line = 2\n", " ctx = 2\n",
    ]
    diff = ("diff --git a/f.py b/f.py\n--- a/f.py\n+++ b/f.py\n"
            f"@@ -10,4 +20,4 @@\n{''.join(payload)}")
    targets = plan_targets(diff, ["f.py"])
    assert all(isinstance(target, HunkTarget) for target, _ in targets)
    headers = [(target.old_start, target.old_count, target.new_start, target.new_count)
               for target, _ in targets if isinstance(target, HunkTarget)]
    assert headers == [(10, 2, 20, 1), (12, 1, 20, 0), (12, 0, 21, 1), (13, 1, 22, 2)]
    assert [line for _, text in targets for line in _chunk_payload(text)] == payload
    assert (sum(header[1] for header in headers), sum(header[3] for header in headers)) == (4, 4)
    # Multi-block paths keep each block header and malformed "@@ " lines do not truncate the hunk.
    multi = (
        "diff --git a/m.py b/m.py\n--- a/m.py\n+++ b/m.py\n@@ -1,1 +1,1 @@\n-a = 1\n+a = 2\n@@ not a hunk\n"
        "diff --git a/m.py b/m.py\nold mode 100644\nnew mode 100755\n--- a/m.py\n+++ b/m.py\n"
        "@@ -2,1 +2,1 @@\n-b = 1\n+b = 2\n"
    )
    multi_targets = plan_targets(multi, ["m.py"])
    assert len(multi_targets) == 2
    assert "old mode 100644\n" not in multi_targets[0][1]
    assert "@@ not a hunk\n" in multi_targets[0][1]
    assert "old mode 100644\n" in multi_targets[1][1]


def test_chunking_splits_lf_only_and_counts_unprefixed_empty_context(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(review_stage_inputs, "TARGET_MAX_BYTES", 70)
    payload = [
        " context before\n",
        "\n",
        "-removed\u2028-again\n",
        "+added \u2028+part\u2029-part\r part\f+part\n",
        " context after\n",
    ]
    diff = ("diff --git a/f.py b/f.py\n--- a/f.py\n+++ b/f.py\n"
            f"@@ -10,4 +20,4 @@\n{''.join(payload)}")
    chunks = [(target, text) for target, text in plan_targets(diff, ["f.py"]) if isinstance(target, HunkTarget)]
    assert len(chunks) == 2
    for target, text in chunks:
        _assert_chunk_target(target, text, "f.py", limit=70)
        assert any(line[:1] in {"-", "+"} for line in _chunk_payload(text))
    assert [line for _, text in chunks for line in _chunk_payload(text)] == payload
    assert [(target.old_start, target.old_count, target.new_start, target.new_count)
            for target, _ in chunks] == [(10, 3, 20, 2), (13, 1, 22, 2)]
    assert (sum(target.old_count for target, _ in chunks),
            sum(target.new_count for target, _ in chunks)) == (4, 4)


def test_chunking_preserves_heading_and_skips_context_only_targets(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(review_stage_inputs, "TARGET_MAX_BYTES", 50)
    payload = [" " + "c" * 18 + "\n", "-" + "r" * 18 + "\n", "+" + "a" * 18 + "\n"]
    diff = ("diff --git a/f.py b/f.py\n--- a/f.py\n+++ b/f.py\n"
            f"@@ -1,2 +1,2 @@ def section():\n{''.join(payload)}")
    chunks = [(target, text) for target, text in plan_targets(diff, ["f.py"]) if isinstance(target, HunkTarget)]
    assert len(chunks) == 2
    for target, text in chunks:
        _assert_chunk_target(target, text, "f.py", limit=50)
        assert next(line for line in _lf_lines(text) if line.startswith("@@ ")).endswith(" @@ def section():\n")
        assert any(line[:1] in {"-", "+"} for line in _chunk_payload(text))
    assert [line for _, text in chunks for line in _chunk_payload(text)] == payload
    assert (sum(target.old_count for target, _ in chunks),
            sum(target.new_count for target, _ in chunks)) == (2, 2)


def test_chunking_keeps_trailing_context_within_byte_cap(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(review_stage_inputs, "TARGET_MAX_BYTES", 100)
    payload = ["-" + "a" * 38 + "\n", "+" + "b" * 8 + "\n", " " + "c" * 58 + "\n"]
    diff = ("diff --git a/f.py b/f.py\n--- a/f.py\n+++ b/f.py\n"
            f"@@ -1,2 +1,2 @@\n{''.join(payload)}")
    chunks = [(target, text) for target, text in plan_targets(diff, ["f.py"]) if isinstance(target, HunkTarget)]
    assert len(chunks) == 2
    for target, text in chunks:
        _assert_chunk_target(target, text, "f.py", limit=100)
        assert any(line[:1] in {"-", "+"} for line in _chunk_payload(text))
    assert [line for _, text in chunks for line in _chunk_payload(text)] == payload
    assert [(target.old_start, target.old_count, target.new_start, target.new_count)
            for target, _ in chunks] == [(1, 1, 0, 0), (2, 1, 1, 2)]
    _assert_contiguous_refs(chunks, 2, 2)


def test_oversized_lines_with_adjacent_context_do_not_block_chunking(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(review_stage_inputs, "TARGET_MAX_BYTES", 100)
    payload = [" ctx lead\n", "-" + "x" * 198 + "\n", "-old = 1\n",
               "+new = 1\n", "+" + "y" * 198 + "\n", " ctx trail\n"]
    diff = ("diff --git a/f.py b/f.py\n--- a/f.py\n+++ b/f.py\n"
            f"@@ -1,4 +1,4 @@\n{''.join(payload)}")
    chunks = [(target, text) for target, text in plan_targets(diff, ["f.py"]) if isinstance(target, HunkTarget)]
    assert len(chunks) == 3
    for target, text in chunks:
        _assert_chunk_target(target, text, "f.py", limit=300)
        assert any(line[:1] in {"-", "+"} for line in _chunk_payload(text))
    assert [line for _, text in chunks for line in _chunk_payload(text)] == payload
    assert [(target.old_start, target.old_count, target.new_start, target.new_count)
            for target, _ in chunks] == [(1, 2, 1, 1), (3, 1, 2, 1), (4, 1, 3, 2)]
    sizes = [sum(len(line.encode()) for line in _chunk_payload(text)) for _, text in chunks]
    assert sizes[1] <= 100 < min(sizes[0], sizes[2])
    _assert_contiguous_refs(chunks, 4, 4)


_LARGE_PROD = {
    f"src/m{i}.py": [f"VALUE_{j} = compute({j})  # production line {j}" for j in range(200)]
    for i in range(5)
}
_LARGE_TEST_LINES = [
    line for i in range(750) for line in (f"def test_case_{i}(value):", f"    assert value == {i}")
]


def test_batches_cap_diff_and_isolate_oversized_test_files(tmp_path: Path) -> None:
    files = [*_LARGE_PROD, "tests/test_big.py", "zzzz.py"]
    diff = "".join(_new_file_diff(name, lines) for name, lines in {
        **_LARGE_PROD, "tests/test_big.py": _LARGE_TEST_LINES, "zzzz.py": ["VALUE = 1"],
    }.items())
    inputs, batches = _captured_batches(tmp_path, "large.patch", diff, files, {
        "tests/test_big.py": {"src/m0.py", "zzzz.py"},
    })
    target_files = {target.target_id: target.file for target in inputs.targets}
    assert sorted(tid for batch in batches for tid in batch) == sorted(target_files)
    assert all(len(batch) <= 4 for batch in batches)
    assert max(sum(len(inputs.diffs[tid].encode()) for tid in batch) for batch in batches) <= BATCH_MAX_BYTES
    test_targets = {tid for tid, path in target_files.items() if path == "tests/test_big.py"}
    test_batches = [batch for batch in batches if set(batch) & test_targets]
    prod_targets = set(target_files) - test_targets
    prod_batches = [batch for batch in batches if not set(batch) & test_targets]
    assert len(test_targets) >= 2
    assert len(test_batches) >= 2
    assert all(set(batch) <= test_targets for batch in test_batches)
    assert all(set(batch) <= prod_targets for batch in prod_batches)
    assert (len(batches), len(prod_batches)) == (4, 2)
    anchored = next(batch for batch in prod_batches if "src/m0.py" in batch)
    assert {"src/m0.py", "zzzz.py"} <= set(anchored)
    small_diff = (_new_file_diff("src/small.py", ["VALUE = 1"])
                  + _new_file_diff("tests/test_small.py", ["def test_small():", "    assert True"]))
    small_inputs, small_batches = _captured_batches(
        tmp_path, "small.patch", small_diff, ["src/small.py", "tests/test_small.py"],
        {"tests/test_small.py": {"src/small.py"}})
    assert len(small_batches) == 1
    assert len(small_batches[0]) == len(small_inputs.targets)


def test_batches_backfill_older_production_batch_when_newest_is_full(tmp_path: Path) -> None:
    older = {f"a{i}.py": [f"VALUE_{j} = compute({j})  # production line {j}" for j in range(200)]
             for i in range(3)}
    newer = {"c_big.py": [f"VALUE_{j} = compute({j})  # production line {j}" for j in range(100)],
             "d.py": ["VALUE = 1"], "e.py": ["VALUE = 2"], "f.py": ["VALUE = 3"]}
    lines = {**older, "b_test.py": _LARGE_TEST_LINES, **newer, "z.py": ["VALUE = 4"]}
    diff = "".join(_new_file_diff(name, body) for name, body in lines.items())
    inputs, batches = _captured_batches(tmp_path, "backfill.patch", diff, list(lines), {})
    target_files = {target.target_id: target.file for target in inputs.targets}
    assert sorted(tid for batch in batches for tid in batch) == sorted(target_files)
    assert all(len(batch) <= 4 for batch in batches)
    assert max(sum(len(inputs.diffs[tid].encode()) for tid in batch) for batch in batches) <= BATCH_MAX_BYTES
    test_targets = {tid for tid, path in target_files.items() if path == "b_test.py"}
    test_batches = [batch for batch in batches if set(batch) & test_targets]
    production = [batch for batch in batches if not set(batch) & test_targets]
    assert len(test_batches) >= 2
    assert all(set(batch) <= test_targets for batch in test_batches)
    assert (len(batches), len(production)) == (4, 2)
    assert production == [
        ("a0.py", "a1.py", "a2.py", "z.py"),
        ("c_big.py", "d.py", "e.py", "f.py"),
    ]


def test_batches_keep_coupled_component_targets_together(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(review_stage_inputs, "BATCH_MAX_BYTES", 800)
    lines = {"a_old.py": ["x" * 20] * 5, "b_big.py": ["x" * 20] * 25,
             "c_a.py": ["x" * 20] * 6, "d_b.py": ["x" * 20] * 2}
    diff = "".join(_new_file_diff(path, body) for path, body in lines.items())
    _, batches = _captured_batches(tmp_path, "coupled.patch", diff, list(lines), {"c_a.py": {"d_b.py"}})
    assert batches == [("a_old.py", "c_a.py", "d_b.py"), ("b_big.py",)]


async def test_large_added_file_decomposes_within_batch_cap_and_local_phase_share(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, fake_clock: FakeClock,
) -> None:
    repo = tmp_path / "large_added"
    base = dict.fromkeys(_LARGE_PROD, "VALUE = 0\n")
    feature = {name: "".join(f"{line}\n" for line in lines) for name, lines in _LARGE_PROD.items()}
    feature["tests/test_big.py"] = "".join(f"{line}\n" for line in _LARGE_TEST_LINES)
    seed_feature_branch(repo, base=base, feature=feature)
    inputs, batches = _captured_batches(
        tmp_path, "decomposed.patch", git(repo, "diff", "main..HEAD"), [*_LARGE_PROD, "tests/test_big.py"], {})
    test_targets = {target.target_id for target in inputs.targets if target.file == "tests/test_big.py"}
    assert len(batches) >= 3
    entered_test, entered_prod = anyio.Event(), anyio.Event()

    async def concurrent_discovery(binding: HostToolBinding, value: dict[str, Any], _: int) -> dict[str, Any]:
        batch_files = {lookup(binding, target["target_id"])["file"] for target in value["targets"]}
        if "tests/test_big.py" in batch_files:
            entered_test.set()
        if batch_files - {"tests/test_big.py"}:
            entered_prod.set()
        with anyio.fail_after(5.0):
            await entered_test.wait()
            await entered_prod.wait()
        fake_clock.monotonic_value = max(fake_clock.monotonic_value, 100.0 + 360.0 * 0.45)
        return value

    def cross_past_half(_binding: HostToolBinding, value: dict[str, Any], _: int) -> dict[str, Any]:
        fake_clock.monotonic_value = max(fake_clock.monotonic_value, 100.0 + 360.0 * 0.75)
        return value

    reviewer = Reviewer(claimed=lambda _: False,
                        hooks={"discovery": concurrent_discovery, "cross_assignment": cross_past_half})
    install(monkeypatch, reviewer)
    profile = _profile_with_pipeline(reviewer_investigation_budget_s=120, reviewer_tool_call_budget=120)
    value = sealed_of(await run_committed_review(request_for(repo, profile=profile)))
    limits = value["settings"]["limits"]
    budgets = ScheduleBudgets.carve(started=100.0, deadline=100.0 + limits["effective_investigation_s"],
                                    tool_calls=limits["effective_tool_calls"], batch_count=len(batches))
    discovery = [attempt for attempt in value["attempts"] if attempt["kind"] == "discovery"]
    assert (value["settings"]["assignment_policy"]["decomposed"], value["terminal_result"]["analysis_state"],
            len(discovery), entered_test.is_set(), entered_prod.is_set()) == (
                True, "complete", len(batches), True, True)
    assert budgets.decompose
    expected_d = 100.0 + limits["effective_investigation_s"]
    assert (budgets.local.deadline, budgets.investigation.deadline, budgets.challenge.deadline,
            budgets.local.deadline_owner is budgets.ledger, budgets.investigation.deadline_owner is budgets.ledger,
            budgets.challenge.deadline_owner is budgets.ledger) == (
                expected_d, expected_d, expected_d, True, True, True)
    assert set(budgets.cross_reserves) == {"challenge_tool_calls", "finalization_s"}
    assert set(budgets.local_reserves) == {"cross_assignment_tool_calls", "challenge_tool_calls", "finalization_s"}
    assert "protected_challenge_s" not in limits
    fake_clock.monotonic_value = expected_d
    wall_stop = budgets.local.stop(ReasonCode.HOST_WALL_BUDGET_EXHAUSTION)
    assert (wall_stop.bound, wall_stop.limit, wall_stop.spent) == (
        "committed", round(limits["effective_investigation_s"], 3), round(limits["effective_investigation_s"], 3))
    assert all(set(attempt["targets"]) <= test_targets or not (set(attempt["targets"]) & test_targets)
               for attempt in discovery)

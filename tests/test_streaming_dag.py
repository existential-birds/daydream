"""Deterministic contract tests for B>=2 decomposition, streaming micro-challenges, LPT+Risk order,
overlapping pre-inlined cross-assignment, and confirmed-set dedup (zero sleeps)."""

from __future__ import annotations

import json
from types import SimpleNamespace
from typing import TYPE_CHECKING, Any

import anyio
import httpx
import pytest

from daydream import clock
from daydream.backends.pi_hosted import UnsupportedHostedPolicy
from daydream.committed_review import run_committed_review
from daydream.committed_review_model import HOST_DEDUP_ATTEMPT
from daydream.host_tools import HostToolBinding, HostToolEndpoint
from daydream.review_budget import BudgetLedger
from daydream.review_capacity import MIN_WORK_CALLS, CapacityGate, ScheduleBudgets, follow_up_groups
from daydream.review_streaming import (
    PumpContext,
    StreamingChallengePump,
    chunk_challenge_claims,
    dedup_confirmed_claims,
    run_streaming_stage,
)
from daydream.review_system1_hooks import System1Hooks
from daydream.system1 import ClientConfig, System1Client, System1Config
from daydream.system1_triage import ChallengeTriagePlan, ClaimTriage
from tests.harness.fake_clock import FakeClock
from tests.harness.git_helpers import seed_feature_branch
from tests.harness.review_agent import Reviewer, assignment_of, install, lookup
from tests.test_committed_review import request_for, sealed_of
from tests.test_deep_orchestrator import _profile_with_pipeline

if TYPE_CHECKING:
    from pathlib import Path

    from daydream.review_engine import Review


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


def _seed_lpt_cross_repo(repo: Path) -> None:
    """Create 3 full 4-file batches: Batch 0 (c0..c3) + Batch 1 (c4..c7) linked by c4->c3 import,
    and a much larger decoupled Batch 2 (z0..z3) so LPT plans z* first while c0..c3 <-> c4..c7 overlap."""
    base: dict[str, str | bytes] = {}
    feature: dict[str, str | bytes] = {}
    for i in range(8):
        imp = f"from c{i - 1} import fn_{i - 1}\n" if i > 0 else ""
        base[f"c{i}.py"] = f"{imp}def fn_{i}(x: int) -> int:\n    return x + 1\n"
        feature[f"c{i}.py"] = f"{imp}def fn_{i}(x: int) -> int:\n    return x / 0\n"
    for i in range(4):
        pad = "".join(f"    v_{k} = x + {k}  # large batch padding {k:03d}\n" for k in range(25))
        base[f"z{i}.py"] = f"def big_{i}(x: int) -> int:\n    return x + 1\n"
        feature[f"z{i}.py"] = f"def big_{i}(x: int) -> int:\n{pad}    return x / 0\n"
    seed_feature_branch(repo, base=base, feature=feature)


async def test_b2_to_b4_decomposes_concurrently_while_b1_keeps_single_batch_fast_path(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Exact threshold boundary: B=1 never splits; B in {2,3,4} splits iff I - X >= MIN_WORK_CALLS * B.
    assert not ScheduleBudgets.carve(started=0.0, deadline=120.0, tool_calls=60, batch_count=1).decompose
    for count in (2, 3, 4):
        ok = ScheduleBudgets.carve(started=0.0, deadline=120.0, tool_calls=60, batch_count=count)
        assert ok.decompose is True
        assert ok.investigation.limit is not None
        assert ok.challenge.limit == 60 - ok.investigation.limit
    # For B=4, MIN_WORK_CALLS * 4 = 8: tool_calls=20 gives I=10, X=2 (local 8 >= 8 -> split); 18 gives I=9, X=2 (7 < 8).
    assert ScheduleBudgets.carve(started=0.0, deadline=120.0, tool_calls=20, batch_count=4).decompose is True
    tight = ScheduleBudgets.carve(started=0.0, deadline=120.0, tool_calls=18, batch_count=4)
    assert not tight.decompose
    assert tight.investigation.limit is not None
    assert tight.investigation.limit - tight.cross_calls < MIN_WORK_CALLS * 4

    # Single-batch PR preserves single-batch fast path (decomposed=False, cross_assignment=not_applicable).
    b1_repo = tmp_path / "one_batch"
    _seed_batches(b1_repo, [1])
    install(monkeypatch, Reviewer())
    profile = _profile_with_pipeline(reviewer_investigation_budget_s=120, reviewer_tool_call_budget=60)
    b1_val = sealed_of(await run_committed_review(request_for(b1_repo, profile=profile)))
    assert b1_val["settings"]["assignment_policy"] == {
        "name": "broad", "decomposed": False, "planned_assignments": 1, "cross_assignment": "not_applicable",
    }

    # 2-batch PR fans out into 2 concurrent discovery attempts (proved via anyio.Event barrier).
    repo = tmp_path / "two_batch"
    _seed_batches(repo, [1, 1])
    entered: dict[str, anyio.Event] = {"b00": anyio.Event(), "b01": anyio.Event()}

    async def concurrent_discovery(binding: HostToolBinding, value: dict[str, Any], _: int) -> dict[str, Any]:
        del binding
        tag = "b00" if any(t["target_id"].startswith("b00_") for t in value["targets"]) else "b01"
        other = "b01" if tag == "b00" else "b00"
        entered[tag].set()
        with anyio.fail_after(5.0):
            await entered[other].wait()
        return value

    install(monkeypatch, Reviewer(hooks={"discovery": concurrent_discovery}))
    value = sealed_of(await run_committed_review(request_for(repo, profile=profile)))
    assert value["settings"]["assignment_policy"] == {
        "name": "broad", "decomposed": True, "planned_assignments": 2, "cross_assignment": "required",
    }
    assert value["terminal_result"]["analysis_state"] == "complete"


def _challenge_round_tokens(calls: list[dict[str, Any]]) -> dict[int, set[str]]:
    tokens: dict[int, set[str]] = {}
    for call in calls:
        if call["kind"] == "challenge":
            token = call["prompt"].split(" ", 1)[0]
            for claim in assignment_of(call["prompt"])["claims"]:
                tokens.setdefault(int(claim["revision"]), set()).add(token)
    return tokens


async def test_streaming_micro_challenge_starts_before_slow_discovery_sibling_finishes_and_never_double_challenges(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    repo = tmp_path / "streaming_dag"
    _seed_batches(repo, [1, 1])
    challenge_entered = anyio.Event()
    challenged_pairs: list[tuple[str, int]] = []
    rev1_sizes: list[int] = []
    revised_once = False

    async def discovery_hook(binding: HostToolBinding, value: dict[str, Any], _: int) -> dict[str, Any]:
        del binding
        if any(t["target_id"].startswith("b01_") for t in value["targets"]):
            with anyio.fail_after(5.0):
                await challenge_entered.wait()
        return value

    async def challenge_hook(binding: HostToolBinding, value: dict[str, Any], _: int) -> dict[str, Any]:
        nonlocal revised_once
        del binding
        challenge_entered.set()
        verdicts = value["verdicts"]
        if verdicts and verdicts[0]["revision"] == 1:
            rev1_sizes.append(len(verdicts))
        challenged_pairs.extend((v["uid"], v["revision"]) for v in verdicts)
        if not revised_once and verdicts and verdicts[0]["revision"] == 1:
            revised_once = True
            target_uid = verdicts[0]["uid"]
            first_claim = next(
                c for call in reviewer.calls if call["kind"] == "challenge"
                for c in call["work"]["claims"] if c["uid"] == target_uid
            )
            refs = [{k: r[k] for k in ("source_id", "basis", "source_range")}
                    for r in first_claim["payload"]["evidence_refs"]]
            verdicts[0]["verdict"] = "rejected"
            verdicts[0]["grounds"] = "Superseded by revised scope."
            value["claims"] = [{
                "uid": first_claim["uid"], "revision": first_claim["revision"],
                "title": "Revised zero division",
                "payload": {**first_claim["payload"], "claim": "Revised unconditional division.",
                            "evidence_refs": refs},
            }]
        return value

    reviewer = Reviewer(
        claimed=lambda path: path.startswith("b00_"),
        hooks={"discovery": discovery_hook, "challenge": challenge_hook},
    )
    install(monkeypatch, reviewer)
    profile = _profile_with_pipeline(reviewer_investigation_budget_s=120, reviewer_tool_call_budget=80)
    value = sealed_of(await run_committed_review(request_for(repo, profile=profile)))

    assert challenge_entered.is_set()
    assert value["terminal_result"]["analysis_state"] == "complete"
    assert len(challenged_pairs) == 5
    assert len(set(challenged_pairs)) == 5
    assert sorted(rev1_sizes) == [1, 3]
    round_tokens = _challenge_round_tokens(reviewer.calls)
    assert (len(round_tokens[1]), len(round_tokens[2])) == (1, 1)
    assert round_tokens[1] != round_tokens[2]


async def test_lpt_dispatch_order_and_parallel_overlapping_cross_assignment(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    repo = tmp_path / "lpt_cross"
    _seed_lpt_cross_repo(repo)
    cross_entered = anyio.Event()
    dropped_once = False

    async def discovery_hook(binding: HostToolBinding, value: dict[str, Any], _: int) -> dict[str, Any]:
        nonlocal dropped_once
        del binding
        if any(t["target_id"].startswith("z") for t in value["targets"]):
            with anyio.fail_after(5.0):
                await cross_entered.wait()
            if not dropped_once and len(value["targets"]) > 1:
                dropped_once = True
                value["targets"] = value["targets"][:-1]
        return value

    async def cross_hook(binding: HostToolBinding, value: dict[str, Any], _: int) -> dict[str, Any]:
        del binding
        cross_entered.set()
        return value

    reviewer = Reviewer(hooks={"discovery": discovery_hook, "cross_assignment": cross_hook})
    install(monkeypatch, reviewer)
    profile = _profile_with_pipeline(reviewer_investigation_budget_s=120, reviewer_tool_call_budget=80)
    value = sealed_of(await run_committed_review(request_for(repo, profile=profile)))

    assert value["terminal_result"]["analysis_state"] == "complete"
    assert cross_entered.is_set()
    first_discovery = next(
        call for call in reviewer.calls if call["kind"] == "discovery" and call["review_stage_scope_id"] == "attempt:1"
    )
    first_targets = assignment_of(first_discovery["prompt"])["work"]["targets"]["ids"]
    assert all(target.startswith("z") for target in first_targets), first_targets
    cross_calls = [call for call in reviewer.calls if call["kind"] == "cross_assignment"]
    assert len(cross_calls) == 1
    cross_work = assignment_of(cross_calls[0]["prompt"])["work"]
    assert cross_work["targets"]["ids"] == []
    assert "Focused cross-batch pair excerpt" in cross_calls[0]["prompt"]
    pairs = cross_work["advisory_hints"]["coupled_batch_pairs"]
    assert any(["c4.py", "c3.py"] in pair["import_edges"] for pair in pairs)
    # Trailing undecided target from z* is resolved cleanly by follow_up.
    assert any(call["kind"] == "follow_up" for call in reviewer.calls)


async def test_confirmed_set_dedup_handles_cross_attempt_text_non_overlap_and_system1_semantic_dedup(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    repo = tmp_path / "dedup_confirmed"
    base: dict[str, str | bytes] = {
        f"b00_m{i:02d}.py": (
            f"def top_{i}(x: int) -> int:\n    return x + 1\n"
            + ("\n" * 20)
            + f"def far_{i}(x: int) -> int:\n    return x + 2\n"
        )
        for i in range(4)
    }
    feature: dict[str, str | bytes] = {
        f"b00_m{i:02d}.py": (
            f"def top_{i}(x: int) -> int:\n    return x / 0\n"
            + ("\n" * 20)
            + f"def far_{i}(x: int) -> int:\n    return x / 0\n"
        )
        for i in range(4)
    }
    for i in range(4):
        base[f"b01_m{i:02d}.py"] = f"def other_{i}(x: int) -> int:\n    return x + 1\n"
        feature[f"b01_m{i:02d}.py"] = f"def other_{i}(x: int) -> int:\n    return x + 2\n"
    seed_feature_branch(repo, base=base, feature=feature)

    def _dup_discovery(binding: HostToolBinding, value: dict[str, Any], _: int) -> dict[str, Any]:
        if value["claims"] and value["claims"][0]["payload"]["file"] == "b00_m00.py":
            first = value["claims"][0]
            far_opt = next(
                o for o in lookup(binding, "b00_m00.py")["source_options"]
                if o["side"] == "new" and o["source_range"] is not None and o["source_range"]["end"] >= 23
            )
            far_ref = {key: far_opt[key] for key in ("source_id", "basis", "source_range")}
            # 4 claims split naturally across 2 real micro-challenges ([0,1,2] and [3]) at MICRO_CHALLENGE_MAX_CLAIMS=3.
            # Claim 0 (high, line 1) and Claim 3 (medium, line 2) confirm in DIFFERENT attempts -> text dedup merges.
            # Claim 1 (low, line 23) has identical claim text far away (no range overlap) -> must NOT be deduped!
            # Claim 2 (low, line 2) has distinct wording on same file -> stays confirmed without System 1.
            value["claims"] = [
                {**first, "title": "Zero top high", "payload": {**first["payload"], "severity": "high", "line": 1}},
                {**first, "title": "Zero far low", "payload": {
                    **first["payload"], "severity": "low", "line": 23, "evidence_refs": [far_ref],
                }},
                {**first, "title": "Zero distinct wording", "payload": {
                    **first["payload"], "severity": "low", "line": 2,
                    "claim": "Unconditional runtime error on denominator zero.",
                    "trigger": "Invoke top_0 with any integer.",
                    "consequence": "Worker crashes immediately.",
                }},
                {**first, "title": "Zero top med", "payload": {**first["payload"], "severity": "medium", "line": 2}},
            ]
        return value

    reviewer = Reviewer(claimed=lambda path: path == "b00_m00.py", hooks={"discovery": _dup_discovery})
    install(monkeypatch, reviewer)
    profile = _profile_with_pipeline(reviewer_investigation_budget_s=120, reviewer_tool_call_budget=80)
    value = sealed_of(await run_committed_review(request_for(repo, profile=profile)))

    claims = value["claims"]
    high = next(c for c in claims if c["payload"]["severity"] == "high")
    med = next(c for c in claims if c["payload"]["severity"] == "medium")
    far_low = next(c for c in claims if c["payload"]["line"] == 23)
    distinct_low = next(c for c in claims if c["title"] == "Zero distinct wording")
    # Cross-attempt proof: high and med confirmed in two distinct challenge attempts before host:dedup ran.
    assert high["verdicts"][0]["attempt_id"] != med["verdicts"][0]["attempt_id"]
    assert high["disposition"] == "confirmed"
    assert med["disposition"] == "duplicate"
    assert med["verdicts"][-1]["attempt_id"] == HOST_DEDUP_ATTEMPT
    assert med["verdicts"][-1]["duplicate_of"] == high["uid"]
    # Non-overlapping distant line with identical wording and distinct-wording same-line claim both survive.
    assert far_low["disposition"] == "confirmed"
    assert distinct_low["disposition"] == "confirmed"


_DISTINCT_FIVE_CLAIMS = (
    ("Division crashes", "Zero denominator causes crash.", "Call top with zero.", "Process dies."),
    ("Missing auth", "Unauthenticated admin mutation.", "Send without token.", "Data leaked."),
    ("Stale cache race", "Concurrent write drops entry.", "Interleave updates.", "Lost update."),
    ("Unbounded alloc", "Malformed payload allocates gigabytes.", "Pass huge header.", "OOM kill."),
    ("Silent wrap", "Overflow wraps signed integer.", "Pass max int value.", "Wrong balance."),
)


async def _admit_submit(review: Review, aid: str, deadline: float, payload: dict[str, Any]) -> None:
    b, _ = review.open(aid, budget=BudgetLedger("t", limit=10, deadline=deadline), reserves={}, incremental=False)
    async with b.attempt(HostToolEndpoint):
        b.admit(f"s-{aid}", "structured_output", payload, terminal=True)
        b.submit(f"s-{aid}", payload)
    review.close(aid)


async def test_cluster_preserving_chunk_split_and_system1_semantic_dedup(tmp_path: Path) -> None:
    from tests.test_review_oneshot import _review_from_repo  # noqa: PLC0415

    repo = tmp_path / "semantic_dedup_repo"
    seed_feature_branch(
        repo,
        base={"b00_m00.py": "def top_0(x: int) -> int:\n    return x + 1\n"},
        feature={"b00_m00.py": "def top_0(x: int) -> int:\n    return x / 0\n"},
    )
    review, _ = _review_from_repo(repo, tmp_path / "unit_dedup")
    try:
        deadline = clock.monotonic() + 30.0
        (aid,) = review.plan("discovery", [("b00_m00.py",)])
        opt = review.targets["b00_m00.py"].source_options[0]
        ref = {"source_id": opt.source_id, "basis": "supplied_diff",
               "source_range": None if opt.source_range is None else opt.source_range.model_dump()}
        sub = {
            "targets": [{"target_id": "b00_m00.py", "status": "reviewed", "reason": "ok", "evidence_refs": []}],
            "claims": [
                {"uid": "", "revision": 0, "title": title, "payload": {
                    "claim": claim_txt, "trigger": trig, "consequence": cons,
                    "grounds": "Observed.", "file": "b00_m00.py", "line": 1, "severity": "high",
                    "evidence_refs": [ref],
                }}
                for title, claim_txt, trig, cons in _DISTINCT_FIVE_CLAIMS
            ],
        }
        await _admit_submit(review, aid, deadline, sub)
        uids = list(review.claims)
        hooks = System1Hooks(None, {})
        hooks.challenge = ChallengeTriagePlan(
            triages={u: ClaimTriage(revision=1, calibrated_severity="high") for u in uids},
            # Cross the default 3-claim boundary ([0,1,2] vs [3,4]) so plain chunking would split the cluster.
            duplicate_clusters=((uids[2], uids[3]),), search_max=0.15,
        )
        chunks = chunk_challenge_claims(review, [("b00_m00.py",)], hooks, has_fast=False)
        assert len(chunks) == 2
        assert any(uids[2] in ch and uids[3] in ch for ch in chunks)
        for u in uids[:2]:
            (cid,) = review.plan("challenge", claims=[{u: 1}])
            v = {"claims": [], "verdicts": [
                {"uid": u, "revision": 1, "verdict": "confirmed", "duplicate_of": None,
                 "grounds": "Confirmed.", "evidence_refs": []}]}
            await _admit_submit(review, cid, deadline, v)
        s1_calls: list[dict[str, Any]] = []
        s1_resp = {
            "model": "system1-test",
            "answers": {
                "is_duplicate": {"type": "noul", "noul": 0.95},
                "prompt_injection_attempt": {"type": "noul", "noul": 0.01},
            },
            "usage": {"input_tokens": 50, "output_tokens": 0},
        }

        def _s1_reply(req: httpx.Request) -> httpx.Response:
            s1_calls.append(json.loads(req.content))
            return httpx.Response(200, json=s1_resp)

        s1_client = System1Client(
            System1Config(client=ClientConfig(enabled=True, endpoint="https://s1.example.test/v1", api_key="sk-test")),
            transport=httpx.MockTransport(_s1_reply),
        )
        await dedup_confirmed_claims(review, System1Hooks(s1_client, {}), BudgetLedger("d", limit=4))
        verdict = review.claims[uids[1]].verdicts[-1]
        assert (len(s1_calls), review.claims[uids[1]].disposition, verdict.attempt_id) == (
            1, "duplicate", HOST_DEDUP_ATTEMPT
        )
        assert "semantic duplicate" in verdict.grounds
        assert json.loads(review.claims[uids[1]].model_dump_json())["verdicts"][-1]["duplicate_of"] == uids[0]
        with pytest.raises(ValueError, match="attempts take only"):
            review.plan("challenge", claims=[{uids[2]: 1}, {uids[2]: 1}])
    finally:
        if review.inputs.captured is not None:
            review.inputs.captured.close()


async def test_review_plan_rejects_intra_group_duplicates_and_pump_cancels_investigate_on_unsupported(
    tmp_path: Path,
) -> None:
    from tests.test_review_oneshot import _review_from_repo  # noqa: PLC0415

    repo = tmp_path / "unsupported_pump"
    seed_feature_branch(
        repo,
        base={"a.py": "def fn(x: int) -> int:\n    return x + 1\n"},
        feature={"a.py": "def fn(x: int) -> int:\n    return x / 0\n"},
    )
    review, _ = _review_from_repo(repo, tmp_path / "unit_unsup")
    try:
        with pytest.raises(ValueError, match="attempts take only"):
            review.plan("discovery", [("a.py", "a.py")])
        deadline = clock.monotonic() + 30.0
        (aid,) = review.plan("discovery", [("a.py",)])
        b, _ = review.open(
            aid, budget=BudgetLedger("d", limit=10, deadline=deadline), reserves={}, incremental=False)
        opt = review.targets["a.py"].source_options[0]
        ref = {"source_id": opt.source_id, "basis": "supplied_diff",
               "source_range": None if opt.source_range is None else opt.source_range.model_dump()}
        sub = {
            "targets": [{"target_id": "a.py", "status": "reviewed", "reason": "ok", "evidence_refs": []}],
            "claims": [{"uid": "", "revision": 0, "title": "Div0", "payload": {
                "claim": "Zero division.", "trigger": "Call fn.", "consequence": "Crash.",
                "grounds": "Observed.", "file": "a.py", "line": 1, "severity": "high", "evidence_refs": [ref],
            }}],
        }
        async with b.attempt(HostToolEndpoint):
            b.admit("c1", "structured_output", sub, terminal=True)
            b.submit("c1", sub)
        review.close(aid)

        investigate_cancelled = False

        async def blocked_investigate() -> None:
            nonlocal investigate_cancelled
            try:
                await anyio.sleep_forever()
            except anyio.get_cancelled_exc_class():
                investigate_cancelled = True
                raise

        async def fail_dispatch(_slot: object, _attempt: str, _spec: object, _tok: str) -> None:
            raise UnsupportedHostedPolicy("unregistered challenge model")

        budget = BudgetLedger("chal", limit=8, deadline=deadline)
        fake_backend = SimpleNamespace(capabilities=SimpleNamespace(fanout_concurrency=2))
        ctx = PumpContext(
            review=review, batches=[["a.py"]], system1=System1Hooks(None, {}), settings={},
            gate=CapacityGate(2), backend=fake_backend, budget=budget, diff_by_file={}, has_fast=False,
        )
        pump = StreamingChallengePump(ctx, None, fail_dispatch)
        with anyio.fail_after(3.0), pytest.raises(UnsupportedHostedPolicy, match="unregistered challenge model"):
            await run_streaming_stage(review, pump, None, blocked_investigate)
        assert investigate_cancelled is True
    finally:
        if review.inputs.captured is not None:
            review.inputs.captured.close()


async def test_single_target_native_capacity_stop_in_decomposed_review_retries_unsupplied_once(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    from daydream.host_tools import HostToolFatal  # noqa: PLC0415

    # 5 files produce 2 batches (4 files + 1 solo file `z_solo.py`) in a decomposed review.
    repo = tmp_path / "cap_single_retry"
    base = {f"m{i}.py": f"def f{i}(x: int) -> int:\n    return x\n" for i in range(4)}
    base["z_solo.py"] = "def solo(x: int) -> int:\n    return x\n"
    feature = {f"m{i}.py": f"def f{i}(x: int) -> int:\n    return x + 1\n" for i in range(4)}
    feature["z_solo.py"] = "def solo(x: int) -> int:\n    return x + 2\n"
    seed_feature_branch(repo, base=base, feature=feature)
    solo_calls: list[bool] = []

    def fail_supplied_solo(binding: HostToolBinding, work: dict[str, Any], _idx: int) -> dict[str, Any]:
        targets = tuple(t["target_id"] for t in work["targets"])
        if targets == ("z_solo.py",):
            incremental = "review_admit" in binding.host_tools
            solo_calls.append(incremental)
            if not incremental:
                raise binding.fail(HostToolFatal("context overflow", code="native_capacity", preacceptance=True))
        return work

    reviewer = Reviewer(hooks={"discovery": fail_supplied_solo, "follow_up": fail_supplied_solo})
    install(monkeypatch, reviewer)
    profile = _profile_with_pipeline(reviewer_investigation_budget_s=120, reviewer_tool_call_budget=60)
    sealed = sealed_of(await run_committed_review(request_for(repo, profile=profile)))
    assert sealed["terminal_result"]["analysis_state"] == "complete"
    assert sealed["terminal_result"]["targets"]["reviewed"] == 5
    assert solo_calls == [False, True]
    assert [a["kind"] for a in sealed["attempts"] if a["targets"] == ["z_solo.py"]] == ["discovery", "follow_up"]

    # If the supply=False retry ALSO stops on native_capacity, it stops cleanly without an infinite loop.
    always_calls: list[bool] = []

    def always_cap(binding: HostToolBinding, work: dict[str, Any], _idx: int) -> dict[str, Any]:
        if tuple(t["target_id"] for t in work["targets"]) == ("z_solo.py",):
            always_calls.append("review_admit" in binding.host_tools)
            raise binding.fail(HostToolFatal("still too large", code="native_capacity", preacceptance=True))
        return work

    loop_reviewer = Reviewer(hooks={"discovery": always_cap, "follow_up": always_cap, "cross_assignment": always_cap})
    install(monkeypatch, loop_reviewer)
    sealed_stop = sealed_of(await run_committed_review(request_for(repo, profile=profile)))
    assert sealed_stop["terminal_result"]["analysis_state"] == "incomplete"
    assert always_calls[0] is False
    assert always_calls[1] is True
    assert len(always_calls) <= 3


async def test_overlapping_cross_unsupported_policy_cancels_local_discovery(tmp_path: Path) -> None:
    from daydream.committed_review_model import ReviewedDecision  # noqa: PLC0415
    from daydream.review_streaming import CrossBoundary, Signal, run_with_overlapping_cross  # noqa: PLC0415
    from tests.test_review_oneshot import _review_from_repo  # noqa: PLC0415

    repo = tmp_path / "cross_cancel"
    seed_feature_branch(
        repo,
        base={"a.py": "x = 1\n", "b.py": "y = 1\n"},
        feature={"a.py": "x = 2\n", "b.py": "y = 2\n"},
    )
    review, _ = _review_from_repo(repo, tmp_path / "cross_cancel_state")
    try:
        review.decisions["a.py"] = ReviewedDecision(
            reason="done", attempt_id="a1", evidence_refs=[review.targets["a.py"].source_options[0]],
        )
        local_cancelled = False

        async def slow_local() -> None:
            nonlocal local_cancelled
            try:
                await anyio.sleep_forever()
            except anyio.get_cancelled_exc_class():
                local_cancelled = True
                raise

        async def bad_cross() -> bool:
            raise UnsupportedHostedPolicy("unsupported cross model")

        with anyio.fail_after(3.0), pytest.raises(UnsupportedHostedPolicy, match="unsupported cross model"):
            await run_with_overlapping_cross(
                CrossBoundary((), frozenset()), [["a.py"], ["b.py"]], review, Signal(), slow_local, bad_cross,
            )
        assert local_cancelled is True
    finally:
        if review.inputs.captured is not None:
            review.inputs.captured.close()


def test_uncommitted_calls_tracks_transferred_continuation_without_double_counting() -> None:
    from daydream.review_budget import BudgetLedger  # noqa: PLC0415
    from daydream.review_capacity import uncommitted_calls  # noqa: PLC0415

    parent = BudgetLedger("committed:challenge", limit=20)
    worker = parent.carve("committed:challenge", limit=6)
    active = {worker}
    assert uncommitted_calls(parent, active) == 14
    assert worker.charge() is True
    assert uncommitted_calls(parent, active) == 14

    # Transfer worker budget to inline multi-turn continuation (one-shot escalation) and charge continuation.
    cont = worker.transfer("committed:challenge")
    assert uncommitted_calls(parent, active) == 14
    assert cont.charge() is True
    assert cont.charge() is True
    # Parent has 17 remaining, continuation has 3 unspent -> still 14 uncommitted (zero double-counting).
    assert uncommitted_calls(parent, active) == 14
    cont.cap_remaining(1)
    assert uncommitted_calls(parent, active) == 16
    cont.release()
    assert uncommitted_calls(parent, active) == 17

    # BudgetLedger.carve_isolated returns None when headroom < reserve, and otherwise isolates local/cross/recovery.
    tight_inv = BudgetLedger("inv", limit=6)
    tight_local = tight_inv.carve("local", limit=4)
    tight_pool = tight_local.carve_pool("disc", 2, minimum=2)
    assert tight_pool is not None
    assert tight_inv.carve_isolated("cross", tight_local, limit=2, reserve=2) is None
    assert tight_local.limit == 4
    for child in tight_pool:
        child.release()

    inv = BudgetLedger("inv", limit=16)
    local = inv.carve("local", limit=12)
    pool = local.carve_pool("disc", 2, minimum=2)
    assert pool is not None
    assert pool[0].charge() is True
    pool[0].release()
    cross = inv.carve_isolated("cross", local, limit=4, reserve=2)
    assert cross is not None
    assert (cross.limit, local.limit) == (4, 10)
    # Exhausting both cross (4) and local (9 more) still leaves exactly reserve=2 on inv.
    assert sum(cross.charge() for _ in range(10)) == 4
    assert sum(pool[1].charge() for _ in range(20)) == 9
    pool[1].release()
    assert inv.remaining_tool_calls == 2


async def test_overlapping_cross_runs_investigation_followup_after_local_followup_refusal(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    # 1. Normal budget (tool_calls=32 -> inv=16, cross_calls=4, local_overlap=10, recovery=2): overlap cross gets full
    #    limit=4 (never starved below MIN_WORK_CALLS) while local is capped at 10 so even if BOTH exhaust their budgets,
    #    MIN_WORK_CALLS=2 remain on b.investigation for the trailing undecided target.
    repo = tmp_path / "overlap_followup"
    base = {f"m{i}.py": f"def f{i}(x: int) -> int:\n    return x\n" for i in range(5)}
    feature = {f"m{i}.py": f"def f{i}(x: int) -> int:\n    return x + 1\n" for i in range(5)}
    seed_feature_branch(repo, base=base, feature=feature)
    dropped_once = False
    cross_limits: list[int | None] = []

    def drop_one_and_burn(binding: HostToolBinding, work: dict[str, Any], _idx: int) -> dict[str, Any]:
        nonlocal dropped_once
        tids = [t["target_id"] for t in work["targets"]]
        if not dropped_once and len(tids) > 1:
            dropped_once = True
            for idx in range(7):
                binding.admit(f"rd-{idx}", "read", None)
            return {**work, "targets": work["targets"][:-1]}
        return work

    def burn_overlap_cross(binding: HostToolBinding, work: dict[str, Any], _idx: int) -> dict[str, Any]:
        cross_limits.append(binding.budget.limit)
        for idx in range(0 if work["targets"] else 3):
            binding.admit(f"cx-{idx}", "read", None)
        return work

    install(monkeypatch, Reviewer(hooks={"discovery": drop_one_and_burn, "cross_assignment": burn_overlap_cross}))
    profile = _profile_with_pipeline(reviewer_investigation_budget_s=120, reviewer_tool_call_budget=32)
    sealed = sealed_of(await run_committed_review(request_for(repo, profile=profile)))
    assert sealed["terminal_result"]["analysis_state"] == "complete"
    assert sealed["terminal_result"]["targets"]["reviewed"] == 5
    assert cross_limits[0] == 4
    assert any(hs["kind"] == "follow_up" for hs in sealed["host_stops"])
    assert any(a["kind"] == "cross_assignment" and a["targets"] == [] for a in sealed["attempts"])
    assert any(a["kind"] == "cross_assignment" and len(a["targets"]) == 1 for a in sealed["attempts"])

    # 2. Tight budget (tool_calls=12 -> inv=6, cross_calls=2, local=4): overlap stays off so sequential cross owns
    #    the trailing undecided target directly instead of spending cross calls on an empty-target attempt.
    tight_dropped = False

    def drop_one_tight(binding: HostToolBinding, work: dict[str, Any], _idx: int) -> dict[str, Any]:
        nonlocal tight_dropped
        tids = [t["target_id"] for t in work["targets"]]
        if not tight_dropped and len(tids) > 1:
            tight_dropped = True
            binding.admit("rd-tight", "read", None)
            return {**work, "targets": work["targets"][:-1]}
        return work

    install(monkeypatch, Reviewer(hooks={"discovery": drop_one_tight}))
    tight = _profile_with_pipeline(reviewer_investigation_budget_s=120, reviewer_tool_call_budget=12)
    tight_sealed = sealed_of(await run_committed_review(request_for(repo, profile=tight)))
    assert tight_sealed["terminal_result"]["analysis_state"] == "complete"
    assert tight_sealed["terminal_result"]["targets"]["reviewed"] == 5
    assert not any(a["kind"] == "cross_assignment" and a["targets"] == [] for a in tight_sealed["attempts"])
    assert any(a["kind"] == "cross_assignment" and len(a["targets"]) == 1 for a in tight_sealed["attempts"])


async def test_final_challenge_pass_does_not_rechallenge_already_unresolved_revision(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    from daydream.review_budget import ReasonCode, StopRecord  # noqa: PLC0415
    from daydream.review_scheduler import ReviewChange, ReviewPlan, Schedule, Window  # noqa: PLC0415
    from tests.test_review_oneshot import _review_from_repo  # noqa: PLC0415

    # Claim A@1 already received an explicit "unresolved" verdict; Claim B@1 is unseen; Claim C@1 was in a stopped
    # attempt with no verdict on rev 1. _challenge must dispatch B@1 and C@1 once and NEVER double-challenge A@1.
    repo = tmp_path / "no_double_unresolved"
    seed_feature_branch(
        repo,
        base={"m0.py": "def f0(x: int) -> int:\n    return x\n", "m1.py": "def f1(x: int) -> int:\n    return x\n"},
        feature={"m0.py": "def f0(x: int) -> int:\n    return x + 1\n",
                 "m1.py": "def f1(x: int) -> int:\n    return x + 1\n"},
    )
    review, diff_path = _review_from_repo(repo, tmp_path / "no_double_state")
    try:
        now, deadline = clock.monotonic(), clock.monotonic() + 120.0
        (disc_id,) = review.plan("discovery", [("m0.py", "m1.py")])
        ref0, ref1 = (
            {"source_id": opt.source_id, "basis": "supplied_diff",
             "source_range": None if opt.source_range is None else opt.source_range.model_dump()}
            for opt in (review.targets["m0.py"].source_options[0], review.targets["m1.py"].source_options[0])
        )
        await _admit_submit(review, disc_id, deadline, {
            "targets": [
                {"target_id": tid, "status": "reviewed", "reason": "ok", "evidence_refs": []}
                for tid in ("m0.py", "m1.py")
            ],
            "claims": [
                {"uid": "", "revision": 0, "title": t, "payload": {
                    "claim": c, "trigger": tr, "consequence": co, "grounds": "Observed.",
                    "file": f, "line": 1, "severity": "high", "evidence_refs": [r],
                }}
                for (t, c, tr, co), f, r in zip(_DISTINCT_FIVE_CLAIMS[:3], ("m0.py", "m1.py", "m0.py"),
                                                (ref0, ref1, ref0), strict=True)
            ],
        })
        uid_a, uid_b, uid_c = list(review.claims)
        (aid_a,) = review.plan("challenge", claims=[{uid_a: 1}])
        await _admit_submit(review, aid_a, deadline, {"claims": [], "verdicts": [
            {"uid": uid_a, "revision": 1, "verdict": "unresolved", "duplicate_of": None,
             "grounds": "Ambiguous.", "evidence_refs": []},
        ]})
        review.finish(aid_a, None, settled=True, allocation=4)
        (aid_c,) = review.plan("challenge", claims=[{uid_c: 1}])
        review.finish(aid_c, StopRecord(code=ReasonCode.BACKEND_FAILURE, owner="challenge"),
                      settled=False, allocation=4)
        review.close(aid_c)

        dispatched_pairs: list[tuple[str, int]] = []

        def _record_challenge(_b: HostToolBinding, val: dict[str, Any], _i: int) -> dict[str, Any]:
            dispatched_pairs.extend((v["uid"], v["revision"]) for v in val["verdicts"])
            return val

        from daydream.backends import create_backend  # noqa: PLC0415

        install(monkeypatch, Reviewer(hooks={"challenge": _record_challenge}))
        fake = create_backend("claude", model="fake")
        sched = Schedule(
            review, {"discovery": fake, "challenge": fake},
            {"pipeline": {"reviewer_investigation_budget_s": 120, "reviewer_tool_call_budget": 40},
             "strategies": {"discovery": "Find defects.", "challenge": "Verify claims."}},
            ReviewPlan(run_id=review.run_id, subject=review.subject,
                       change=ReviewChange(diff_path, list(review.files)), started=now),
            System1Hooks(None, {}),
            Window(started=now, deadline=deadline, tool_calls=40, batches=[("m0.py",), ("m1.py",)]),
        )
        await sched._challenge(None, attempted={(uid_a, 1), (uid_c, 1)}, last=[aid_a, aid_c])  # noqa: SLF001
        assert set(dispatched_pairs) == {(uid_b, 1), (uid_c, 1)}
        assert (uid_a, 1) not in dispatched_pairs
        assert len(review.claims[uid_a].verdicts) == 1
        assert (review.claims[uid_b].disposition, review.claims[uid_c].disposition) == ("confirmed", "confirmed")
    finally:
        if review.inputs.captured is not None:
            review.inputs.captured.close()


def test_follow_up_groups_ignores_open_attempts_until_closed(tmp_path: Path) -> None:
    """Open local attempts (with progress or native_capacity) are skipped until ``review.close`` runs."""
    from daydream.host_tool_state import Failed  # noqa: PLC0415
    from daydream.host_tools import HostToolFatal  # noqa: PLC0415
    from tests.test_review_oneshot import _review_from_repo  # noqa: PLC0415

    repo = tmp_path / "open_attempts_repo"
    seed_feature_branch(
        repo,
        base={"m0.py": "def a() -> int:\n    return 0\n", "m1.py": "def b() -> int:\n    return 0\n",
              "m2.py": "def c() -> int:\n    return 0\n"},
        feature={"m0.py": "def a() -> int:\n    return 1\n", "m1.py": "def b() -> int:\n    return 2\n",
                 "m2.py": "def c() -> int:\n    return 3\n"},
    )
    review, _ = _review_from_repo(repo, tmp_path / "open_attempts_state")
    try:
        t0, t1, t2 = (t.target_id for t in review.inputs.targets)
        (aid_prog, aid_cap) = review.plan("discovery", [[t0, t1], [t2]])
        ledger = BudgetLedger(owner="local", limit=20, deadline=clock.monotonic() + 60.0)
        review.open(aid_prog, budget=ledger, reserves=None, incremental=True)
        review.open(aid_cap, budget=ledger, reserves=None, incremental=False)
        review.attempts[aid_prog].progress = 1
        review.attempts[aid_cap].bound().state = Failed(HostToolFatal("cap", code="native_capacity"))

        followed, unsupplied = set[str](), set[str]()
        # Neither attempt is closed yet -> no follow-up groups and neither marked followed.
        assert follow_up_groups(review, System1Hooks(None, {}), followed, unsupplied) == []
        assert followed == set()

        # Closing aid_prog unlocks only aid_prog's undecided targets; aid_cap stays ignored while still open.
        review.close(aid_prog)
        assert aid_prog in review.closed_attempts
        assert aid_cap not in review.closed_attempts
        groups_after_prog = follow_up_groups(review, System1Hooks(None, {}), followed, unsupplied)
        assert groups_after_prog == [([t0, t1], True)]
        assert followed == {aid_prog}

        # Closing aid_cap unlocks its capacity-stopped unsupplied retry.
        review.close(aid_cap)
        assert follow_up_groups(review, System1Hooks(None, {}), followed, unsupplied) == [([t2], False)]
        assert followed == {aid_prog, aid_cap}
    finally:
        if review.inputs.captured is not None:
            review.inputs.captured.close()


async def test_stopped_challenge_claim_retried_at_most_once_despite_concurrent_unseen_work(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A stopped claim revision is retried at most once even while unseen/revised claims keep _challenge looping."""
    from daydream.review_budget import ReasonCode, StopRecord  # noqa: PLC0415
    from daydream.review_scheduler import ReviewChange, ReviewPlan, Schedule, Window  # noqa: PLC0415
    from tests.test_review_oneshot import _review_from_repo  # noqa: PLC0415

    repo = tmp_path / "once_after_stop"
    seed_feature_branch(
        repo,
        base={"m0.py": "def f0(x: int) -> int:\n    return x\n", "m1.py": "def f1(x: int) -> int:\n    return x\n"},
        feature={"m0.py": "def f0(x: int) -> int:\n    return x + 1\n",
                 "m1.py": "def f1(x: int) -> int:\n    return x + 1\n"},
    )
    review, diff_path = _review_from_repo(repo, tmp_path / "once_after_stop_state")
    try:
        now, deadline = clock.monotonic(), clock.monotonic() + 120.0
        (disc_id,) = review.plan("discovery", [("m0.py", "m1.py")])
        ref0, ref1 = (
            {"source_id": opt.source_id, "basis": "supplied_diff",
             "source_range": None if opt.source_range is None else opt.source_range.model_dump()}
            for opt in (review.targets["m0.py"].source_options[0], review.targets["m1.py"].source_options[0])
        )
        await _admit_submit(review, disc_id, deadline, {
            "targets": [
                {"target_id": tid, "status": "reviewed", "reason": "ok", "evidence_refs": []}
                for tid in ("m0.py", "m1.py")
            ],
            "claims": [
                {"uid": "", "revision": 0, "title": t, "payload": {
                    "claim": c, "trigger": tr, "consequence": co, "grounds": "Observed.",
                    "file": f, "line": 1, "severity": "high", "evidence_refs": [r],
                }}
                for (t, c, tr, co), f, r in zip(_DISTINCT_FIVE_CLAIMS[:2], ("m0.py", "m1.py"), (ref0, ref1),
                                                strict=True)
            ],
        })
        uid_b, uid_c = list(review.claims)
        # Seed a prior stopped attempt for C@1 while B@1 is still unseen.
        (aid_c,) = review.plan("challenge", claims=[{uid_c: 1}])
        review.finish(aid_c, StopRecord(code=ReasonCode.BACKEND_FAILURE, owner="challenge"),
                      settled=False, allocation=4)
        review.close(aid_c)

        dispatched_history: list[list[tuple[str, int]]] = []

        def _hook(_b: HostToolBinding, val: dict[str, Any], _i: int) -> dict[str, Any]:
            pairs = [(v["uid"], v["revision"]) for v in val["verdicts"]]
            dispatched_history.append(pairs)
            if (uid_c, 1) in pairs:
                raise RuntimeError("transient stop on C@1 retry")
            if (uid_b, 1) in pairs:
                # Revise B@1 to rev 2 so unseen work keeps the _challenge loop alive into round 2.
                return {
                    "verdicts": val["verdicts"],
                    "claims": [{
                        "uid": uid_b, "revision": 1, "title": "Refined claim B",
                        "payload": {
                            "claim": "Refined defect description.", "trigger": "Call f0.",
                            "consequence": "Wrong result.", "grounds": "Verified.",
                            "file": "m0.py", "line": 1, "severity": "high", "evidence_refs": [ref0],
                        },
                    }],
                }
            return val

        from daydream.backends import create_backend  # noqa: PLC0415

        install(monkeypatch, Reviewer(hooks={"challenge": _hook}))
        fake = create_backend("claude", model="fake")
        sched = Schedule(
            review, {"discovery": fake, "challenge": fake},
            {"pipeline": {"reviewer_investigation_budget_s": 120, "reviewer_tool_call_budget": 40},
             "strategies": {"discovery": "Find defects.", "challenge": "Verify claims."}},
            ReviewPlan(run_id=review.run_id, subject=review.subject,
                       change=ReviewChange(diff_path, list(review.files)), started=now),
            System1Hooks(None, {}),
            Window(started=now, deadline=deadline, tool_calls=40, batches=[("m0.py",), ("m1.py",)]),
        )
        await sched._challenge(None, attempted={(uid_c, 1)}, last=[aid_c])  # noqa: SLF001
        c_dispatches = sum(1 for batch in dispatched_history if (uid_c, 1) in batch)
        assert c_dispatches == 1
        assert any((uid_b, 2) in batch for batch in dispatched_history)
        assert review.claims[uid_b].disposition == "confirmed"
    finally:
        if review.inputs.captured is not None:
            review.inputs.captured.close()


async def test_incremental_challenge_triage_pairs_fresh_claims_against_owned_pending_claims(
    tmp_path: Path,
) -> None:
    """Cross-wave duplicate pairing includes already-owned in-flight pending claims on the same file."""
    from tests.test_review_oneshot import _review_from_repo  # noqa: PLC0415

    repo = tmp_path / "owned_dup_pair"
    seed_feature_branch(
        repo,
        base={"m0.py": "def f0(x: int) -> int:\n    return x\n", "m1.py": "def f1(x: int) -> int:\n    return x\n"},
        feature={"m0.py": "def f0(x: int) -> int:\n    return x + 1\n",
                 "m1.py": "def f1(x: int) -> int:\n    return x + 1\n"},
    )
    review, _ = _review_from_repo(repo, tmp_path / "owned_dup_pair_state")
    try:
        deadline = clock.monotonic() + 120.0
        (disc_a, disc_b) = review.plan("discovery", [("m0.py",), ("m1.py",)])
        ref0 = {
            "source_id": review.targets["m0.py"].source_options[0].source_id, "basis": "supplied_diff",
            "source_range": (None if (r := review.targets["m0.py"].source_options[0].source_range) is None
                             else r.model_dump()),
        }
        await _admit_submit(review, disc_a, deadline, {
            "targets": [{"target_id": "m0.py", "status": "reviewed", "reason": "ok", "evidence_refs": []}],
            "claims": [{
                "uid": "", "revision": 0, "title": "Off-by-one increment in f0",
                "payload": {
                    "claim": "f0 returns x + 1 instead of x.", "trigger": "Call f0(1).",
                    "consequence": "Wrong result.", "grounds": "Observed.",
                    "file": "m0.py", "line": 1, "severity": "high", "evidence_refs": [ref0],
                },
            }],
        })
        (uid_a,) = list(review.claims)

        def _s1_reply(req: httpx.Request) -> httpx.Response:
            body = json.loads(req.content)
            q_ids = set(body.get("questions", ()))
            answers: dict[str, Any] = {"prompt_injection_attempt": {"type": "noul", "noul": 0.01}}
            if "is_duplicate" in q_ids:
                answers["is_duplicate"] = {"type": "noul", "noul": 0.95}
            else:
                answers["obviously_invalid"] = {"type": "noul", "noul": 0.05}
                answers["needs_repo_search"] = {"type": "noul", "noul": 0.8}
                answers["severity"] = {"type": "choice", "choice": "high"}
            return httpx.Response(200, json={
                "model": "system1-test", "answers": answers, "usage": {"input_tokens": 50, "output_tokens": 0},
            })

        s1_client = System1Client(
            System1Config(client=ClientConfig(enabled=True, endpoint="https://s1.example.test/v1", api_key="sk-test")),
            transport=httpx.MockTransport(_s1_reply),
        )
        hooks = System1Hooks(s1_client, {})
        ledger = BudgetLedger("triage", limit=10, deadline=deadline)
        settings: dict[str, Any] = {}
        # Wave 1 triages claim A, then A@1 becomes owned by an in-flight challenge attempt.
        await hooks.challenge_triage(review, {"m0.py": ""}, ledger, settings)
        review.plan("challenge", claims=[{uid_a: 1}])
        assert f"{uid_a}@1" in review.owners

        # Wave 2 admits claim B on the same file while A@1 is still owned and pending.
        await _admit_submit(review, disc_b, deadline, {
            "targets": [{"target_id": "m1.py", "status": "reviewed", "reason": "ok", "evidence_refs": []}],
            "claims": [{
                "uid": "", "revision": 0, "title": "f0 adds one unexpectedly",
                "payload": {
                    "claim": "f0 adds 1 to x.", "trigger": "Call f0(1).",
                    "consequence": "Wrong result.", "grounds": "Observed.",
                    "file": "m0.py", "line": 2, "severity": "high", "evidence_refs": [ref0],
                },
            }],
        })
        uid_b = next(uid for uid in review.claims if uid != uid_a)
        await hooks.challenge_triage(review, {"m0.py": ""}, ledger, settings)
        assert hooks.challenge is not None
        assert any({uid_a, uid_b}.issubset(set(cluster)) for cluster in hooks.challenge.duplicate_clusters)
    finally:
        if review.inputs.captured is not None:
            review.inputs.captured.close()

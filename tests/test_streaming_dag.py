"""Deterministic contract tests for B>=2 decomposition, streaming micro-challenges, LPT+Risk order,
overlapping pre-inlined cross-assignment, and confirmed-set dedup (zero sleeps)."""

from __future__ import annotations

import json
from typing import TYPE_CHECKING, Any

import anyio
import httpx
import pytest

from daydream import clock
from daydream.committed_review import run_committed_review
from daydream.committed_review_model import HOST_DEDUP_ATTEMPT
from daydream.host_tools import HostToolBinding, HostToolEndpoint
from daydream.review_budget import BudgetLedger
from daydream.review_capacity import MIN_WORK_CALLS, ScheduleBudgets
from daydream.review_streaming import chunk_challenge_claims, dedup_confirmed_claims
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
    # Cross-attempt proof: high and med confirmed in two distinct challenge attempts before host:dedup ran.
    assert high["verdicts"][0]["attempt_id"] != med["verdicts"][0]["attempt_id"]
    assert high["disposition"] == "confirmed"
    assert med["disposition"] == "duplicate"
    assert med["verdicts"][-1]["attempt_id"] == HOST_DEDUP_ATTEMPT
    assert med["verdicts"][-1]["duplicate_of"] == high["uid"]
    # Non-overlapping distant line with identical wording is preserved (never falsely suppressed).
    assert far_low["disposition"] == "confirmed"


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
        b, _ = review.open(
            aid, budget=BudgetLedger("test", limit=10, deadline=deadline), reserves={}, incremental=False)
        opt = review.targets["b00_m00.py"].source_options[0]
        ref = {"source_id": opt.source_id, "basis": "supplied_diff",
               "source_range": None if opt.source_range is None else opt.source_range.model_dump()}
        sub = {
            "targets": [{"target_id": "b00_m00.py", "status": "reviewed", "reason": "ok", "evidence_refs": []}],
            "claims": [
                {"uid": "", "revision": 0, "title": f"Bug {k}", "payload": {
                    "claim": f"Distinct wording {k}", "trigger": f"Trigger {k}", "consequence": f"Fail {k}",
                    "grounds": "Observed.", "file": "b00_m00.py", "line": 1, "severity": "high",
                    "evidence_refs": [ref],
                }}
                for k in range(5)
            ],
        }
        async with b.attempt(HostToolEndpoint):
            b.admit("c1", "structured_output", sub, terminal=True)
            b.submit("c1", sub)
        review.close(aid)
        uids = list(review.claims)
        hooks = System1Hooks(None, {})
        hooks.challenge = ChallengeTriagePlan(
            triages={u: ClaimTriage(revision=1, calibrated_severity="high") for u in uids},
            duplicate_clusters=((uids[0], uids[1]),), search_max=0.15,
        )
        chunks = chunk_challenge_claims(review, [("b00_m00.py",)], hooks, has_fast=False)
        assert len(chunks) == 2
        assert any(uids[0] in ch and uids[1] in ch for ch in chunks)
        for u in uids[:2]:
            (cid,) = review.plan("challenge", claims=[{u: 1}])
            cb, _ = review.open(
                cid, budget=BudgetLedger("c", limit=4, deadline=deadline), reserves={}, incremental=False)
            v = {"claims": [], "verdicts": [
                {"uid": u, "revision": 1, "verdict": "confirmed", "duplicate_of": None,
                 "grounds": "Confirmed.", "evidence_refs": []}]}
            async with cb.attempt(HostToolEndpoint):
                cb.admit(f"v-{u}", "structured_output", v, terminal=True)
                cb.submit(f"v-{u}", v)
            review.close(cid)
        s1_client = System1Client(
            System1Config(client=ClientConfig(enabled=True, endpoint="https://s1.example.test/v1", api_key="sk-test")),
            transport=httpx.MockTransport(lambda _r: httpx.Response(200, json={
                "model": "system1-test",
                "answers": {
                    "is_duplicate": {"type": "noul", "noul": 0.95},
                    "prompt_injection_attempt": {"type": "noul", "noul": 0.01},
                },
            })),
        )
        await dedup_confirmed_claims(review, System1Hooks(s1_client, {}), BudgetLedger("d", limit=4))
        assert review.claims[uids[1]].disposition == "duplicate"
        assert review.claims[uids[1]].verdicts[-1].attempt_id == HOST_DEDUP_ATTEMPT
        assert json.loads(review.claims[uids[1]].model_dump_json())["verdicts"][-1]["duplicate_of"] == uids[0]
        # Cross-chunk disjointness in Review.plan rejects duplicate (uid, rev) across chunks.
        with pytest.raises(ValueError, match="attempts take only"):
            review.plan("challenge", claims=[{uids[2]: 1}, {uids[2]: 1}])
    finally:
        if review.inputs.captured is not None:
            review.inputs.captured.close()

"""Deterministic contract tests for streaming micro-challenges and overlapping cross-assignment."""

from __future__ import annotations

import asyncio
from contextlib import contextmanager
from dataclasses import replace
from typing import TYPE_CHECKING, Any, NoReturn, cast

import anyio
import httpx
import pytest

from daydream import (
    agent,
    clock,
    committed_review_model as crm,
    review_capacity as cap,
    review_oneshot as oneshot,
    review_streaming as streaming,
    review_telemetry as telemetry,
    system1_triage as s1t,
)
from daydream.backends import BackendExecutionInput, create_backend
from daydream.backends.openai_compat import OneShotConfig
from daydream.backends.pi_hosted import UnsupportedHostedPolicy
from daydream.committed_review import run_committed_review
from daydream.host_tool_state import Failed
from daydream.host_tools import HostToolBinding, HostToolEndpoint, HostToolFatal
from daydream.observability import spans as obs_spans
from daydream.review_budget import BudgetExhausted, BudgetLedger, ReasonCode, StopRecord
from daydream.review_scheduler import ReviewChange, ReviewPlan, Schedule, Window
from daydream.review_stage_inputs import BATCH_MAX_FILES
from daydream.review_system1_hooks import System1Hooks
from tests.harness.fake_clock import FakeClock
from tests.harness.git_helpers import seed_feature_branch
from tests.harness.review_agent import Reviewer, assignment_of, install
from tests.harness.trajectory import make_recorder
from tests.test_committed_review import request_for, sealed_of
from tests.test_decomposed_dispatch import _seed_batches
from tests.test_deep_orchestrator import _profile_with_pipeline
from tests.test_review_oneshot import _review_from_repo

if TYPE_CHECKING:
    from collections.abc import Callable, Iterator, Sequence
    from contextlib import AbstractAsyncContextManager, AbstractContextManager
    from pathlib import Path

    from daydream.backends import Backend
    from daydream.review_capacity import DispatchSpec
    from daydream.review_engine import Review
    from daydream.review_profile import ResolvedProfile

_DISTINCT = (
    ("Division crashes", "Zero denominator causes crash.", "Call with zero.", "Process dies."),
    ("Missing auth", "Unauthenticated admin mutation.", "Send without token.", "Data leaked."),
    ("Stale cache race", "Concurrent write drops entry.", "Interleave updates.", "Lost update."),
    ("Unbounded alloc", "Malformed payload allocates gigabytes.", "Pass huge header.", "OOM kill."),
    ("Silent wrap", "Overflow wraps signed integer.", "Pass max int value.", "Wrong balance."),
)


@pytest.fixture(autouse=True)
def fake_clock(monkeypatch: pytest.MonkeyPatch) -> FakeClock:
    return FakeClock(monotonic_value=100.0).install(monkeypatch)


def _profile(calls: int = 80) -> ResolvedProfile:
    return _profile_with_pipeline(reviewer_investigation_budget_s=120, reviewer_tool_call_budget=calls)


def _ref(review: Review, tid: str) -> dict[str, Any]:
    opt = review.targets[tid].source_options[0]
    return {"source_id": opt.source_id, "basis": "supplied_diff",
            "source_range": None if opt.source_range is None else opt.source_range.model_dump()}


def _claim(title: str, file: str, ref: dict[str, Any], *, desc: tuple[str, str, str] = ("Bug.", "Call.", "Fail."),
           uid: str = "", rev: int = 0) -> dict[str, Any]:
    return {"uid": uid, "revision": rev, "title": title, "payload": {
        "claim": desc[0], "trigger": desc[1], "consequence": desc[2], "grounds": "Observed.",
        "file": file, "line": 1, "severity": "high", "evidence_refs": [ref]}}


async def _submit(review: Review, aid: str, payload: dict[str, Any]) -> None:
    b, _ = review.open(aid, budget=BudgetLedger("t", limit=10, deadline=220.0), reserves={}, incremental=False)
    async with b.attempt(HostToolEndpoint):
        b.admit(f"s-{aid}", "structured_output", payload, terminal=True)
        b.submit(f"s-{aid}", payload)
    review.close(aid)


async def _admit_discovery(review: Review, targets: Sequence[str], claims: Sequence[dict[str, Any]]) -> None:
    rows = [{"target_id": t, "status": "reviewed", "reason": "ok", "evidence_refs": []} for t in targets]
    await _submit(review, review.plan("discovery", [tuple(targets)])[0], {"targets": rows, "claims": list(claims)})


def _decide(r: Review, tid: str, aid: str = "attempt:1") -> None:
    r.decisions[tid] = crm.ReviewedDecision(
        reason="ok", evidence_refs=[r.targets[tid].source_options[0]], attempt_id=aid)


def _stop_challenge(r: Review, aid: str, alloc: int = 2) -> None:
    r.close(aid)
    r.finish(aid, StopRecord(code=ReasonCode.BACKEND_FAILURE, owner="challenge"), settled=False, allocation=alloc)


@contextmanager
def _temp_review(tmp_path: Path, name: str, names: Sequence[str]) -> Iterator[tuple[Review, Path]]:
    seed_feature_branch(tmp_path / name, base={n: f"v={i}\n" for i, n in enumerate(names)},
                        feature={n: f"v={i + 1}\n" for i, n in enumerate(names)})
    review, diff_path = _review_from_repo(tmp_path / name, tmp_path / f"{name}_state")
    try:
        yield review, diff_path
    finally:
        if review.inputs.captured is not None:
            review.inputs.captured.close()


def _make_schedule(review: Review, diff_path: Path, batches: list[tuple[str, ...]], *,
                   tool_calls: int = 40, cross_backend: Backend | None = None,
                   one_shot: OneShotConfig | None = None) -> Schedule:
    now, fake = clock.monotonic(), create_backend("claude", model="fake")
    cfg: dict[str, Any] = {"pipeline": {"reviewer_investigation_budget_s": 120,
                                        "reviewer_tool_call_budget": tool_calls},
                           "strategies": {"discovery": "Find.", "challenge": "Judge."}}
    return Schedule(
        review, {"discovery": fake, "challenge": fake, "cross_assignment": cross_backend or fake}, cfg,
        ReviewPlan(run_id=review.run_id, subject=review.subject,
                   change=ReviewChange(diff_path, list(review.files)), started=now,
                   prepared=oneshot.PreparedAcceleration(one_shot=one_shot)),
        System1Hooks(None, {}), Window(started=now, deadline=now + 120.0, tool_calls=tool_calls, batches=batches))


def _tokens_by_rev(calls: list[dict[str, Any]]) -> dict[int, set[str]]:
    tokens: dict[int, set[str]] = {}
    for c in (x for x in calls if x["kind"] == "challenge"):
        for cl in assignment_of(c["prompt"])["claims"]:
            tokens.setdefault(int(cl["revision"]), set()).add(c["prompt"].split(" ", 1)[0])
    return tokens


async def test_streaming_micro_challenges(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Micro-challenges start before slow discovery finishes, share rev-1 token, and never double-challenge."""
    _seed_batches(repo := tmp_path / "streaming_dag", [1, 1])
    entered, pairs, sizes, revised = anyio.Event(), list[tuple[str, int]](), list[int](), [False]

    async def disc_hook(_b: HostToolBinding, val: dict[str, Any], _: int) -> dict[str, Any]:
        if any(t["target_id"].startswith("b01_") for t in val["targets"]):
            with anyio.fail_after(5.0):
                await entered.wait()
        return val

    async def chal_hook(_b: HostToolBinding, val: dict[str, Any], _: int) -> dict[str, Any]:
        entered.set()
        verdicts = val["verdicts"]
        if verdicts and verdicts[0]["revision"] == 1:
            sizes.append(len(verdicts))
        pairs.extend((v["uid"], v["revision"]) for v in verdicts)
        if not revised[0] and verdicts and verdicts[0]["revision"] == 1:
            revised[0] = True
            c0 = next(c for call in reviewer.calls if call["kind"] == "challenge"
                      for c in call["work"]["claims"] if c["uid"] == verdicts[0]["uid"])
            refs = [{k: r[k] for k in ("source_id", "basis", "source_range")} for r in c0["payload"]["evidence_refs"]]
            verdicts[0] |= {"verdict": "rejected", "grounds": "Superseded."}
            val["claims"] = [{"uid": c0["uid"], "revision": 1, "title": "Revised div0",
                              "payload": {**c0["payload"], "claim": "Revised division.", "evidence_refs": refs}}]
        return val

    reviewer = Reviewer(claimed=lambda p: p.startswith("b00_"), hooks={"discovery": disc_hook, "challenge": chal_hook})
    install(monkeypatch, reviewer)
    value = sealed_of(await run_committed_review(request_for(repo, profile=_profile())))
    tokens = _tokens_by_rev(reviewer.calls)
    assert (entered.is_set(), value["terminal_result"]["analysis_state"], len(pairs), len(set(pairs)),
            sorted(sizes), len(tokens[1]), len(tokens[2]), tokens[1] != tokens[2]) == (
        True, "complete", 5, 5, [1, 3], 1, 1, True)


async def test_lpt_order_and_overlapping_cross(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """LPT launches the largest decoupled batch first while cross_assignment overlaps with pre-inlined pairs."""
    repo, pad = tmp_path / "lpt_cross", "".join(f"    v_{k} = x + {k}  # pad {k:03d}\n" for k in range(25))
    imps = [f"from c{i - 1} import fn_{i - 1}\n" if i else "" for i in range(8)]
    base = ({f"c{i}.py": f"{imps[i]}def fn_{i}(x: int) -> int:\n    return x + 1\n" for i in range(8)}
            | {f"z{i}.py": f"def big_{i}(x: int) -> int:\n    return x + 1\n" for i in range(4)})
    feat = ({f"c{i}.py": f"{imps[i]}def fn_{i}(x: int) -> int:\n    return x / 0\n" for i in range(8)}
            | {f"z{i}.py": f"def big_{i}(x: int) -> int:\n{pad}    return x / 0\n" for i in range(4)})
    seed_feature_branch(repo, base=base, feature=feat)
    cross_entered, dropped = anyio.Event(), [False]

    async def disc_hook(_b: HostToolBinding, val: dict[str, Any], _: int) -> dict[str, Any]:
        if any(t["target_id"].startswith("z") for t in val["targets"]):
            with anyio.fail_after(5.0):
                await cross_entered.wait()
            if not dropped[0] and len(val["targets"]) > 1:
                dropped[0], val["targets"] = True, val["targets"][:-1]
        return val

    def cross_hook(_b: HostToolBinding, val: dict[str, Any], _: int) -> dict[str, Any]:
        cross_entered.set()
        return val

    reviewer = Reviewer(hooks={"discovery": disc_hook, "cross_assignment": cross_hook})
    install(monkeypatch, reviewer)
    value = sealed_of(await run_committed_review(request_for(repo, profile=_profile())))
    first = next(c for c in reviewer.calls if c["kind"] == "discovery" and c["review_stage_scope_id"] == "attempt:1")
    cross_calls = [c for c in reviewer.calls if c["kind"] == "cross_assignment"]
    cross_work = assignment_of(cross_calls[0]["prompt"])["work"]
    assert (value["terminal_result"]["analysis_state"], cross_entered.is_set(), len(cross_calls),
            all(t.startswith("z") for t in assignment_of(first["prompt"])["work"]["targets"]["ids"]),
            cross_work["targets"]["ids"], "Focused cross-batch pair excerpt" in cross_calls[0]["prompt"],
            any(["c4.py", "c3.py"] in p["import_edges"] for p in cross_work["advisory_hints"]["coupled_batch_pairs"]),
            any(c["kind"] == "follow_up" for c in reviewer.calls)) == (
        "complete", True, 1, True, [], True, True, True)


async def test_cluster_chunking_preserves_atomic_clusters_and_splits_oversized(tmp_path: Path) -> None:
    """chunk_challenge_claims keeps small S1 duplicate clusters together and splits oversized clusters."""
    with _temp_review(tmp_path, "chunk_clusters", ["a.py"]) as (review, _):
        ref = _ref(review, "a.py")
        await _admit_discovery(review, ["a.py"], [_claim(t, "a.py", ref, desc=(c, tr, co))
                                                  for t, c, tr, co in _DISTINCT])
        uids, hooks = list(review.claims), System1Hooks(None, {})
        triages = {u: s1t.ClaimTriage(revision=1, calibrated_severity="high") for u in uids}
        hooks.challenge = s1t.ChallengeTriagePlan(triages, ((uids[2], uids[3]),), 0.15)
        chunks = streaming.chunk_challenge_claims(review, [("a.py",)], hooks, has_fast=False)
        hooks.challenge = s1t.ChallengeTriagePlan(triages, (tuple(uids),), 0.25)
        big = streaming.chunk_challenge_claims(review, [("a.py",)], hooks, has_fast=False)
        assert (len(chunks), any(uids[2] in ch and uids[3] in ch for ch in chunks),
                sorted(len(c) for c in big), {u for c in big for u in c}) == (2, True, [2, 3], set(uids))
        with pytest.raises(ValueError, match="attempts take only"):
            review.plan("challenge", claims=[{uids[2]: 1}, {uids[2]: 1}])


def test_budget_isolation_uncommitted_calls_and_carve_isolated() -> None:
    """Isolated challenge/cross reserves, transfer tracking in uncommitted_calls, and carve_isolated bounds."""
    carved = cap.ScheduleBudgets.carve(started=0.0, deadline=120.0, tool_calls=60, batch_count=3)
    assert carved.investigation.limit is not None
    parent = BudgetLedger("committed:challenge", limit=20)
    worker, dup_w, to_p = parent.carve("w", limit=6), parent.carve("d", limit=4), parent.carve("p", limit=3)
    pre_u, w_ch, cont = cap.uncommitted_calls(parent, {worker}), worker.charge(), worker.transfer("committed:challenge")
    dup_w.transferred_to, to_p.transferred_to = cont, parent
    mid = (cont.charge(), cont.charge(), cap.uncommitted_calls(parent, [worker, dup_w, to_p]))
    cont.cap_remaining(1)
    u_cap = cap.uncommitted_calls(parent, {worker})
    cont.release()
    tight, inv, ample, t2 = (BudgetLedger(n, limit=k) for n, k in (("t", 6), ("inv", 16), ("ample", 100), ("t2", 2)))
    t_loc, local, sib = tight.carve("local", limit=4), inv.carve("local", limit=12), ample.carve("sib")
    t_pool, pool = t_loc.carve_pool("disc", 2, minimum=2), local.carve_pool("disc", 2, minimum=2)
    assert t_pool is not None
    assert pool is not None
    tight_res = (tight.carve_isolated("cx", t_loc, limit=2, reserve=2), t_loc.limit, pool[0].charge())
    for child in (*t_pool, pool[0]):
        child.release()
    cross = inv.carve_isolated("cx", local, limit=4, reserve=2)
    small = ample.carve_isolated("sm", sib, limit=1, reserve=2)
    assert cross is not None
    assert small is not None
    spent = (cross.limit, local.limit, sum(cross.charge() for _ in range(10)), sum(pool[1].charge() for _ in range(20)))
    pool[1].release()
    specs = cap.plan_round(["attempt:1", "attempt:2"], "cross_assignment", 2, None, BudgetLedger("cx", limit=10), {})
    assert (carved.challenge.limit, pre_u, w_ch, mid, u_cap, cap.uncommitted_calls(parent, {worker}), tight_res, spent,
            inv.remaining_tool_calls, small.limit, sib.limit,
            t2.carve_isolated("s", t2.carve("sib"), limit=1, reserve=2),
            [s.allocation for s in specs], all(s.budget is None and s.assignment_id is None for s in specs)) == (
        60 - carved.investigation.limit, 14, True, (True, True, 14), 16, 17, (None, 4, True), (4, 10, 4, 9),
        2, 1, 97, None, [5, 5], True)


def test_budget_isolation_rejects_negative_reserve_and_foreign_ledgers() -> None:
    """carve_isolated and uncommitted_calls reject negative reserves and foreign-tree ledgers."""
    parent, foreign = BudgetLedger("parent", limit=20), BudgetLedger("foreign", limit=20)
    child, foreign_child = parent.carve("child", limit=8), foreign.carve("f_child", limit=8)
    with pytest.raises(ValueError, match="non-negative reserve"):
        parent.carve_isolated("cx", child, limit=4, reserve=-1)
    with pytest.raises(ValueError, match="same-tree sibling"):
        parent.carve_isolated("cx", foreign_child, limit=4, reserve=2)
    with pytest.raises(ValueError, match="parent reserve tree"):
        cap.uncommitted_calls(parent, [foreign_child])
    child.transferred_to = foreign_child
    with pytest.raises(ValueError, match="parent reserve tree"):
        cap.uncommitted_calls(parent, [child])


async def test_overlap_cross_reserve_and_tight_fallback(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Overlap caps cross_assignment to its X reserve; tight budgets fall back to sequential cross_assignment."""
    seed_feature_branch(repo := tmp_path / "overlap_followup", base={f"m{i}.py": f"v={i}\n" for i in range(5)},
                        feature={f"m{i}.py": f"v={i + 1}\n" for i in range(5)})
    state, cross_limits = [7], list[int | None]()

    def _drop(b: HostToolBinding, w: dict[str, Any], _: int) -> dict[str, Any]:
        if state[0] and len(w["targets"]) > 1:
            reads, state[0] = state[0], 0
            for i in range(reads):
                b.admit(f"rd-{i}", "read", None)
            return {**w, "targets": w["targets"][:-1]}
        return w

    def _burn(b: HostToolBinding, w: dict[str, Any], _: int) -> dict[str, Any]:
        cross_limits.append(b.budget.limit)
        for i in range(0 if w["targets"] else 3):
            b.admit(f"cx-{i}", "read", None)
        return w

    reviewer = Reviewer(hooks={"discovery": _drop, "cross_assignment": _burn})
    install(monkeypatch, reviewer)
    sealed = sealed_of(await run_committed_review(request_for(repo, profile=_profile(32))))
    state[0] = 1
    install(monkeypatch, Reviewer(hooks={"discovery": _drop}))
    tight_s = sealed_of(await run_committed_review(request_for(repo, profile=_profile(12))))
    assert (sealed["terminal_result"]["analysis_state"], sealed["terminal_result"]["targets"]["reviewed"],
            cross_limits[0], any(hs["kind"] == "follow_up" for hs in sealed["host_stops"]),
            any(a["kind"] == "cross_assignment" and not a["targets"] for a in sealed["attempts"]),
            [(len(assignment_of(c["prompt"])["work"]["targets"]["ids"]),
              "Supplied target, as review_source returns it:" in c["prompt"])
             for c in reviewer.calls if c["kind"] == "follow_up"],
            tight_s["terminal_result"]["analysis_state"], tight_s["terminal_result"]["targets"]["reviewed"],
            any(a["kind"] == "cross_assignment" and not a["targets"] for a in tight_s["attempts"]),
            any(a["kind"] == "cross_assignment" and len(a["targets"]) == 1 for a in tight_s["attempts"])) == (
        "complete", 5, 4, True, True, [(1, True)], "complete", 5, False, True)


async def test_challenge_retry_and_stop_once_guard(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Challenge skips already-verdicted unresolved claims, retries stopped once, and challenges rev 2."""
    with _temp_review(tmp_path, "retry_once", ["m0.py", "m1.py"]) as (review, diff_path):
        refs = [_ref(review, f) for f in ("m0.py", "m1.py", "m0.py")]
        await _admit_discovery(review, ["m0.py", "m1.py"], [
            _claim(t, f, r, desc=(c, tr, co))
            for (t, c, tr, co), f, r in zip(_DISTINCT[:3], ("m0.py", "m1.py", "m0.py"), refs, strict=True)])
        uid_a, uid_b, uid_c = list(review.claims)
        (aid_a, aid_c) = review.plan("challenge", claims=[{uid_a: 1}, {uid_c: 1}])
        await _submit(review, aid_a, {"claims": [], "verdicts": [
            {"uid": uid_a, "revision": 1, "verdict": "unresolved", "duplicate_of": None,
             "grounds": "Ambig.", "evidence_refs": []}]})
        review.finish(aid_a, None, settled=True, allocation=4)
        _stop_challenge(review, aid_c, alloc=4)
        history: list[list[tuple[str, int]]] = []

        def _hook(_b: HostToolBinding, val: dict[str, Any], _: int) -> dict[str, Any]:
            pairs = [(v["uid"], v["revision"]) for v in val["verdicts"]]
            history.append(pairs)
            if (uid_c, 1) in pairs:
                raise RuntimeError("transient stop on C@1 retry")
            if (uid_b, 1) in pairs:
                return {"verdicts": val["verdicts"], "claims": [_claim("Refined", "m1.py", refs[1], uid=uid_b, rev=1)]}
            return val

        install(monkeypatch, Reviewer(hooks={"challenge": _hook}))
        sched = _make_schedule(review, diff_path, [("m0.py",), ("m1.py",)])
        await sched._challenge(None, attempted={(uid_a, 1), (uid_c, 1)}, last=[aid_a, aid_c])  # noqa: SLF001
        flat = [p for batch in history for p in batch]
        assert ((uid_a, 1) not in flat, len(review.claims[uid_a].verdicts), flat.count((uid_c, 1)),
                (uid_b, 2) in flat, review.claims[uid_b].disposition) == (True, 1, 1, True, "confirmed")


async def test_deferred_challenge_retries_preserved(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Budget-sliced challenge rounds preserve deferred prog/retry claims across subsequent rounds."""
    with _temp_review(tmp_path, "defer_retry", ["b0.py", "b1.py", "b2.py"]) as (review, diff_path):
        await _admit_discovery(review, ["b0.py", "b1.py", "b2.py"], [
            _claim(t, f"b{i}.py", _ref(review, f"b{i}.py"), desc=(c, tr, co))
            for i, (t, c, tr, co) in enumerate(_DISTINCT[:3])])
        uid_u, uid_p, uid_s = list(review.claims)
        (aid_p, aid_s) = review.plan("challenge", claims=[{uid_p: 1}, {uid_s: 1}])
        review.attempts[aid_p].progress = 1
        review.close(aid_p)
        review.finish(aid_p, None, settled=True, allocation=2)
        _stop_challenge(review, aid_s, alloc=2)
        rounds: list[list[tuple[str, int]]] = []

        def _rec(_b: HostToolBinding, val: dict[str, Any], _: int) -> dict[str, Any]:
            rounds.append([(x["uid"], x["revision"]) for x in val["verdicts"]])
            return val

        install(monkeypatch, Reviewer(hooks={"challenge": _rec}))
        sched = _make_schedule(review, diff_path, [("b0.py",), ("b1.py",), ("b2.py",)], tool_calls=6)
        for _ in range(3):
            sched._budgets.ledger.charge()  # noqa: SLF001
        await sched._challenge(None, attempted={(uid_p, 1), (uid_s, 1)}, last=[aid_p, aid_s])  # noqa: SLF001
        assert (len(rounds), {p for r in rounds for p in r},
                [review.claims[u].disposition for u in (uid_u, uid_p, uid_s)]) == (
            3, {(uid_u, 1), (uid_p, 1), (uid_s, 1)}, ["confirmed", "confirmed", "confirmed"])


async def test_cross_boundaries_hunk_split_two_batch_and_s1_pairs_ready(tmp_path: Path) -> None:
    """All cross-batch edges (including hunk-splits and >4 edges) plus S1 semantic pairs gate overlap."""
    files = [*(f"m{i}.py" for i in range(6)), "big.py", "h.py", "tail.py"]
    with _temp_review(tmp_path, "hunk_edges", files) as (rev, _):
        rev.targets["part:big2"] = rev.targets["big.py"].model_copy(update={"target_id": "part:big2"})
        diffs = cast("dict[str, str]", rev.inputs.diffs)
        diffs["part:big2"] = diffs["big.py"]
        batches, two_b_in = [("big.py",), ("h.py",), ("part:big2",), ("tail.py",)], [("big.py", "tail.py"), ("h.py",)]
        boundary = streaming.analyze_cross_boundaries(batches, rev, {"big.py": {"h.py"}})
        _decide(rev, "big.py")
        _decide(rev, "h.py")
        two_b = streaming.analyze_cross_boundaries(two_b_in, rev, {"big.py": {"h.py"}})
        m_batches = [(f"m{i}.py",) for i in range(6)]
        many = streaming.analyze_cross_boundaries(m_batches, rev, {f"m{i}.py": {f"m{i + 1}.py"} for i in range(5)})
        semantic_pair = s1t.CoupledBatchPair(0, 5, ("m0.py",), ("m5.py",), (), 0.95, "", "")
        before_s1 = streaming.cross_pairs_ready((semantic_pair,), m_batches, rev)
        await _admit_discovery(rev, ["m0.py", "m5.py"], [])
        after_s1 = streaming.cross_pairs_ready((semantic_pair,), m_batches, rev)
        assert ({(p.batch_a, p.batch_b) for p in boundary.pairs}, boundary.boundary_targets,
                boundary.ready_for_overlap(batches, rev), two_b.boundary_targets,
                two_b.ready_for_overlap(two_b_in, rev), len(many.pairs), many.boundary_targets,
                before_s1, after_s1) == (
            {(0, 1), (1, 2)}, frozenset({"big.py", "h.py", "part:big2"}), False,
            frozenset({"big.py", "h.py"}), True, 4, frozenset(f"m{i}.py" for i in range(6)), False, True)


def _install_gate_recorders(
    monkeypatch: pytest.MonkeyPatch, gate: cap.CapacityGate, *,
    on_slot: Callable[[Backend], None] | None = None,
) -> tuple[list[tuple[object, int | None]], list[tuple[object, int, int | None]]]:
    gated, batched = list[tuple[object, int | None]](), list[tuple[object, int, int | None]]()
    orig_slot, orig_batch = gate.priority_slot, gate.priority_batch

    def _rec_slot(bk: Backend, *, priority: int | None = None,
                  pre_reserved: bool = False) -> AbstractAsyncContextManager[None]:
        gated.append((bk, priority))
        if on_slot is not None:
            on_slot(bk)
        return (orig_slot(bk, pre_reserved=pre_reserved) if priority is None
                else orig_slot(bk, priority=priority, pre_reserved=pre_reserved))

    def _rec_batch(bk: Backend, count: int, *,
                   priority: int | None = None) -> AbstractContextManager[cap.PriorityBatch]:
        batched.append((bk, count, priority))
        return orig_batch(bk, count) if priority is None else orig_batch(bk, count, priority=priority)

    monkeypatch.setattr(gate, "priority_slot", _rec_slot)
    monkeypatch.setattr(gate, "priority_batch", _rec_batch)
    return gated, batched


async def _assert_enrichment_default_lane(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    with _temp_review(tmp_path / "enr_lane", "enr_lane", ["e.py"]) as (rev, diff):
        sched = _make_schedule(rev, diff, [("e.py",)])
        sched.plan = replace(sched.plan, requested=frozenset({"change_summary"}))
        sched._gate = (gate := cap.CapacityGate(1))  # noqa: SLF001
        sched.backends["change_summary"] = (sum_bk := create_backend("claude", model="fake-sum"))
        disc_bk = sched.backends["discovery"]
        held, release_hold = anyio.Event(), anyio.Event()
        enr_waiting, stream_started, order = anyio.Event(), anyio.Event(), list[str]()
        gated, _ = _install_gate_recorders(
            monkeypatch, gate, on_slot=lambda bk: enr_waiting.set() if bk is sum_bk else None)

        async def _noop(*_a: object, **_kw: object) -> None:
            return None

        async def _fake_run_agent(*_a: object, **_kw: object) -> NoReturn:
            order.append("ENRICHMENT")
            raise RuntimeError("stop-enrichment")

        async def _holder() -> None:
            async with gate.priority_slot(disc_bk, priority=cap.SlotPriority.BACKGROUND):
                held.set()
                await release_hold.wait()

        async def _stream_waiter() -> None:
            stream_started.set()
            async with gate.priority_slot(disc_bk, priority=cap.SlotPriority.STREAM_CHALLENGE):
                order.append("STREAM_CHALLENGE")

        monkeypatch.setattr(sched, "_investigate_and_challenge", _noop)
        monkeypatch.setattr(agent, "run_agent", _fake_run_agent)
        with anyio.fail_after(2):
            async with anyio.create_task_group() as group:
                group.start_soon(_holder)
                await held.wait()
                group.start_soon(sched.run, None)
                await enr_waiting.wait()
                await anyio.lowlevel.checkpoint()
                enr_lanes = dict(gate._waiting)  # noqa: SLF001
                group.start_soon(_stream_waiter)
                await stream_started.wait()
                await anyio.lowlevel.checkpoint()
                release_hold.set()
        assert (enr_lanes, order, [bk for bk, _ in gated]) == (
            {cap.SlotPriority.BACKGROUND: 1}, ["STREAM_CHALLENGE", "ENRICHMENT"], [disc_bk, sum_bk, disc_bk])


async def _assert_challenge_and_single_lanes(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    with _temp_review(tmp_path / "chal_lane", "chal_lane", ["c0.py", "c1.py", "d0.py", "d1.py"]) as (rev, diff):
        sched = _make_schedule(rev, diff, [("c0.py",), ("c1.py",), ("d0.py",), ("d1.py",)])
        disc_bk = sched.backends["discovery"]
        sched.backends["challenge"] = (chal_bk := create_backend("claude", model="fake-chal"))
        gated, batched = _install_gate_recorders(monkeypatch, sched._gate)  # noqa: SLF001

        async def _enter_chal(slot: AbstractAsyncContextManager[None], aid: str, *_a: object, **_kw: object) -> None:
            async with slot:
                rev.close(aid)

        monkeypatch.setattr(sched, "_slot_dispatch", _enter_chal)
        await _admit_discovery(rev, ["c0.py", "c1.py"], [
            _claim("Bug0", "c0.py", _ref(rev, "c0.py")),
            _claim("Bug1", "c1.py", _ref(rev, "c1.py"), desc=("Crash.", "x", "Dead.")),
        ])
        u0, u1 = list(rev.claims)
        await sched._round(rev.plan("challenge", claims=[{u0: 1}]), None, sched._budgets.challenge, {})  # noqa: SLF001
        await sched._round(rev.plan("challenge", claims=[{u0: 1}, {u1: 1}]),  # noqa: SLF001
                           None, sched._budgets.challenge, {})  # noqa: SLF001
        await sched._round(rev.plan("discovery", [("d0.py",), ("d1.py",)]),  # noqa: SLF001
                           None, sched._budgets.local, {})  # noqa: SLF001
        assert (gated, batched) == (
            [(chal_bk, cap.SlotPriority.CHALLENGE)] * 3 + [(disc_bk, cap.SlotPriority.DISCOVERY)] * 2,
            [(chal_bk, 2, cap.SlotPriority.CHALLENGE), (disc_bk, 2, cap.SlotPriority.DISCOVERY)],
        )

    with _temp_review(tmp_path / "single_lane", "single_lane", ["s.py"]) as (rev, diff):
        sched = _make_schedule(rev, diff, [("s.py",)])
        disc_bk = sched.backends["discovery"]
        gated, batched = _install_gate_recorders(monkeypatch, sched._gate)  # noqa: SLF001

        async def _cap_then_ok(slot: AbstractAsyncContextManager[None], aid: str, dispatch: DispatchSpec,
                               **_kw: object) -> None:
            async with slot:
                if dispatch.supply:
                    rev.open(aid, budget=dispatch.parent, reserves={}, incremental=False)[0].fail(
                        HostToolFatal("cap", code="native_capacity", preacceptance=True))
                else:
                    _decide(rev, "s.py", aid)
                rev.close(aid)

        monkeypatch.setattr(sched, "_slot_dispatch", _cap_then_ok)
        await sched._investigate_single()  # noqa: SLF001
        assert (gated, batched) == ([(disc_bk, cap.SlotPriority.DISCOVERY)] * 2, [])
    await _assert_enrichment_default_lane(tmp_path, monkeypatch)


async def test_overlap_recovery_and_single_cross_gate(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Overlap recovery routes via discovery, skips retried solo cap stops, and calls cross_gate once."""
    with _temp_review(tmp_path, "rec_skip", [f"f{i}.py" for i in range(6)]) as (review, diff_path):
        sched = _make_schedule(review, diff_path, [("f0.py", "f1.py"), ("f2.py", "f3.py"), ("f4.py", "f5.py")],
                               cross_backend=create_backend("claude", model="fake-cross"))
        (aid_a, aid_c) = review.plan("follow_up", [("f0.py",), ("f5.py",)])
        led = BudgetLedger("a", limit=4, deadline=clock.monotonic() + 60.0)
        review.open(aid_a, budget=led, reserves={}, incremental=False)[0].fail(
            HostToolFatal("cap", code="native_capacity", preacceptance=True))
        review.attempts[aid_c].progress = 1
        review.close(aid_a)
        review.close(aid_c)
        sched._unsupplied.update({"f0.py", "f5.py"})  # noqa: SLF001
        review.host_stop("follow_up", led.stop(ReasonCode.HOST_TOOL_BUDGET_EXHAUSTION))
        gated, rounds, gate_calls = list[tuple[object, int | None]](), list[tuple[tuple[str, ...], bool]](), [0]
        orig_slot = sched._gate.priority_slot  # noqa: SLF001

        def _rec_slot(bk: Backend, *, priority: int | None = None,
                      pre_reserved: bool = False) -> AbstractAsyncContextManager[None]:
            gated.append((bk, priority))
            return (orig_slot(bk, pre_reserved=pre_reserved) if priority is None
                    else orig_slot(bk, priority=priority, pre_reserved=pre_reserved))

        async def _step(slot: AbstractAsyncContextManager[None], aid: str, dispatch: DispatchSpec,
                        **_kw: object) -> None:
            async with slot:
                rounds.append((tids := review.attempts[aid].targets, dispatch.supply))
                if tids:
                    _decide(review, tids[0], aid)
                    review.attempts[aid].progress = 1
                    (dispatch.budget or dispatch.parent).charge()
                review.close(aid)

        async def _fake_gate(*_a: object, **_kw: object) -> bool:
            gate_calls[0] += 1
            sched.system1.cross = s1t.CrossAssignmentPlan()
            return False

        monkeypatch.setattr(sched._gate, "priority_slot", _rec_slot)  # noqa: SLF001
        monkeypatch.setattr(sched, "_slot_dispatch", _step)
        monkeypatch.setattr(sched.system1, "cross_gate", _fake_gate)
        monkeypatch.setattr(sched._budgets.investigation, "carve_isolated", lambda *_a, **_kw: None)  # noqa: SLF001
        await sched._run_overlap_recovery(None)  # noqa: SLF001
        rec_gated = list(gated)
        _decide(review, "f0.py", "manual")
        not_unfin = not review.unfinished()
        review.host_stop("follow_up", led.stop(ReasonCode.INTERRUPTION))
        r1 = await sched._dispatch_cross([("f0.py",), ("f1.py",)], None, overlap=True)  # noqa: SLF001
        r2 = await sched._dispatch_cross([("f0.py",), ("f1.py",)], None, overlap=False)  # noqa: SLF001
        assert (bool(rec_gated),
                all(bk is sched.backends["discovery"] and p == cap.SlotPriority.DISCOVERY for bk, p in rec_gated),
                gated[len(rec_gated):] == [(sched.backends["cross_assignment"], cap.SlotPriority.CROSS)],
                all(sup and len(t) <= BATCH_MAX_FILES and "f0.py" not in t for t, sup in rounds),
                not_unfin, review.unfinished(), r1, r2, gate_calls[0]) == (
            True, True, True, True, True, True, False, True, 1)
    await _assert_challenge_and_single_lanes(tmp_path, monkeypatch)


async def test_overlap_recovery_host_stop_on_exhausted_investigation_budget(tmp_path: Path) -> None:
    """Overlap recovery records a follow_up HostStop when investigation budget runs out."""
    with _temp_review(tmp_path, "rec_stop", ["x0.py", "x1.py"]) as (rev, diff):
        sched = _make_schedule(rev, diff, [("x0.py",), ("x1.py",)], tool_calls=4)
        sched._budgets.investigation.charge()  # noqa: SLF001
        await sched._run_overlap_recovery(None)  # noqa: SLF001
        assert [(e.kind, e.stop.code) for e in rev.log if isinstance(e, crm.HostStop)] == [
            ("follow_up", ReasonCode.HOST_TOOL_BUDGET_EXHAUSTION)]


async def test_dispatch_cross_expired_ledger_refuses_without_planning(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, fake_clock: FakeClock,
) -> None:
    """Pre-plan _dispatch_cross returns False on expired overlap and records HostStop on non-overlap."""
    with _temp_review(tmp_path, "cross_exp", ["x0.py", "x1.py"]) as (rev, diff):
        sched = _make_schedule(rev, diff, [("x0.py",), ("x1.py",)])
        planned, gate_calls, orig_plan = list[str](), 0, rev.plan

        def _spy_plan(kind: crm.AttemptKind, groups: Sequence[Sequence[str]] = ((),)) -> list[str]:
            planned.append(kind)
            return orig_plan(kind, groups)

        async def _advancing_gate(*_a: object, **_kw: object) -> bool:
            nonlocal gate_calls
            gate_calls += 1
            fake_clock.advance(60.0)
            return False

        monkeypatch.setattr(rev, "plan", _spy_plan)
        monkeypatch.setattr(sched.system1, "cross_gate", _advancing_gate)
        over_during = await sched._dispatch_cross([("x0.py",), ("x1.py",)], None, overlap=True)  # noqa: SLF001
        over_already = await sched._dispatch_cross([("x0.py",), ("x1.py",)], None, overlap=True)  # noqa: SLF001
        stops_after_overlap = [e for e in rev.log if isinstance(e, crm.HostStop)]
        seq = await sched._dispatch_cross([("x0.py",), ("x1.py",)], None, overlap=False)  # noqa: SLF001
        stops = [(e.kind, e.stop.code, e.stop.owner) for e in rev.log if isinstance(e, crm.HostStop)]
        assert (over_during, over_already, seq, gate_calls, planned, stops_after_overlap, stops) == (
            False, False, False, 1, [], [],
            [("cross_assignment", ReasonCode.HOST_WALL_BUDGET_EXHAUSTION, "committed:investigation")])
    with _temp_review(tmp_path, "cross_tool", ["x0.py", "x1.py"]) as (rev_t, diff_t):
        s_t, g = _make_schedule(rev_t, diff_t, [("x0.py",), ("x1.py",)]), [0]
        async def _drain(*_a: object, **_kw: object) -> bool:
            g[0] += 1
            while s_t._budgets.investigation.remaining_tool_calls:  # noqa: SLF001
                s_t._budgets.investigation.charge()  # noqa: SLF001
            return False
        monkeypatch.setattr(rev_t, "plan", lambda *_a, **_kw: _raise(AssertionError("unexpected plan")))
        monkeypatch.setattr(s_t.system1, "cross_gate", _drain)
        assert (await s_t._dispatch_cross([("x0.py",), ("x1.py",)], None, overlap=False), await s_t._dispatch_cross([("x0.py",), ("x1.py",)], None, overlap=False), g[0], [(e.kind, e.stop.code) for e in rev_t.log if isinstance(e, crm.HostStop)]) == (False, False, 1, [("cross_assignment", ReasonCode.HOST_TOOL_BUDGET_EXHAUSTION)])  # noqa: E501,SLF001
    with _temp_review(tmp_path, "cross_ov", ["x0.py", "x1.py"]) as (rev_o, diff_o):
        s_o, res_ov = _make_schedule(rev_o, diff_o, [("x0.py",), ("x1.py",)]), list[bool]()
        s_o._gate, s_o.system1.cross = cap.CapacityGate(1), s1t.CrossAssignmentPlan()  # noqa: SLF001
        async def _call_ov() -> None:
            res_ov.append(await s_o._dispatch_cross([("x0.py",), ("x1.py",)], None, overlap=True))  # noqa: SLF001
        await _hold_wait(s_o._gate, s_o.backends["discovery"], _call_ov, lambda: fake_clock.advance(60.0))  # noqa: SLF001
        assert (res_ov, await s_o._dispatch_cross([("x0.py",), ("x1.py",)], None, overlap=False), [(e.kind, e.stop.code) for e in rev_o.log if isinstance(e, crm.HostStop)]) == ([False], False, [("cross_assignment", ReasonCode.HOST_WALL_BUDGET_EXHAUSTION)])  # noqa: E501,SLF001


async def test_unsupported_cancel_and_solo_capacity_retry(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """UnsupportedHostedPolicy cancels siblings immediately; solo capacity stops retry once unsupplied."""
    with _temp_review(tmp_path, "unsup", ["a.py", "b.py"]) as (review, _):
        await _admit_discovery(review, ["a.py"], [_claim("Div0", "a.py", _ref(review, "a.py"))])
        cancelled = {"inv": False, "loc": False}

        async def _block(key: str) -> None:
            try:
                await anyio.sleep_forever()
            except anyio.get_cancelled_exc_class():
                cancelled[key] = True
                raise

        async def _bad(*_a: object) -> NoReturn:
            raise UnsupportedHostedPolicy("bad model")

        ctx = streaming.PumpContext(review, [["a.py"]], System1Hooks(None, {}), {}, cap.CapacityGate(2),
                                    create_backend("claude", model="fake"),
                                    BudgetLedger("c", limit=8, deadline=clock.monotonic() + 30.0), {}, has_fast=False)
        with anyio.fail_after(3.0), pytest.raises(UnsupportedHostedPolicy, match="bad model"):
            await streaming.run_streaming_stage(
                review, streaming.StreamingChallengePump(ctx, None, _bad), None, lambda: _block("inv"))
        with anyio.fail_after(3.0), pytest.raises(UnsupportedHostedPolicy, match="bad model"):
            await streaming.run_with_overlapping_cross(
                streaming.CrossBoundary((), frozenset()), [["a.py"], ["b.py"]], review, streaming.Signal(),
                lambda: _block("loc"), _bad)
    seed_feature_branch(repo := tmp_path / "solo_cap",
                        base={f"m{i}.py": f"v={i}\n" for i in range(4)} | {"z.py": "z=1\n"},
                        feature={f"m{i}.py": f"v={i + 1}\n" for i in range(4)} | {"z.py": "z=2\n"})
    calls: list[bool] = []

    def _cap_once(b: HostToolBinding, w: dict[str, Any], _: int) -> dict[str, Any]:
        if tuple(t["target_id"] for t in w["targets"]) == ("z.py",):
            calls.append(inc := "review_admit" in b.host_tools)
            if not inc:
                raise b.fail(HostToolFatal("overflow", code="native_capacity", preacceptance=True))
        return w

    install(monkeypatch, Reviewer(hooks={"discovery": _cap_once, "follow_up": _cap_once}))
    s_ok = sealed_of(await run_committed_review(request_for(repo, profile=_profile(60))))
    assert (cancelled, s_ok["terminal_result"]["analysis_state"], calls) == (
        {"inv": True, "loc": True}, "complete", [False, True])


async def test_open_attempts_and_pump_min_work_calls(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """follow_up_groups ignores open attempts; StreamingChallengePump enforces MIN_WORK_CALLS."""
    with _temp_review(tmp_path, "open_pump", ["b0.py", "b1.py", "b2.py"]) as (review, _):
        (a_prog, a_cap) = review.plan("discovery", [["b0.py"], ["b1.py"]])
        led = BudgetLedger("loc", limit=20, deadline=clock.monotonic() + 60.0)
        review.open(a_prog, budget=led, reserves=None, incremental=True)
        review.open(a_cap, budget=led, reserves=None, incremental=False)
        review.attempts[a_prog].progress = 1
        review.attempts[a_cap].bound().state = Failed(HostToolFatal("cap", code="native_capacity"))
        followed, unsup = set[str](), set[str]()
        g0 = cap.follow_up_groups(review, System1Hooks(None, {}), followed, unsup)
        review.close(a_prog)
        g1 = cap.follow_up_groups(review, System1Hooks(None, {}), followed, unsup)
        review.close(a_cap)
        g2 = cap.follow_up_groups(review, System1Hooks(None, {}), followed, unsup)

        await _admit_discovery(review, ["b0.py", "b1.py", "b2.py"], [
            _claim(t, f"b{i}.py", _ref(review, f"b{i}.py"), desc=(c, tr, co))
            for i, (t, c, tr, co) in enumerate(_DISTINCT[:3])])
        allocs, two_started, hold = list[int | None](), anyio.Event(), anyio.Event()

        async def _dispatch(_slot: AbstractAsyncContextManager[None], _aid: str, spec: DispatchSpec, _tok: str) -> None:
            allocs.append(None if spec.budget is None else spec.budget.limit)
            if len(allocs) == 2:
                two_started.set()
            await hold.wait()

        pump_lanes, orig_slot = list[int | None](), (pump_gate := cap.CapacityGate(4)).priority_slot

        def _rec_stream(bk: Backend, *, priority: int | None = None,
                        pre_reserved: bool = False) -> AbstractAsyncContextManager[None]:
            pump_lanes.append(priority)
            return (orig_slot(bk, pre_reserved=pre_reserved) if priority is None
                    else orig_slot(bk, priority=priority, pre_reserved=pre_reserved))

        monkeypatch.setattr(pump_gate, "priority_slot", _rec_stream)
        ctx = streaming.PumpContext(review, [("b0.py",), ("b1.py",), ("b2.py",)], System1Hooks(None, {}), {},
                                    pump_gate, create_backend("claude", model="fake"),
                                    BudgetLedger("ch", limit=5, deadline=clock.monotonic() + 30.0), {}, has_fast=False)
        pump = streaming.StreamingChallengePump(ctx, None, _dispatch)

        async def _stop_after_wave() -> None:
            with anyio.fail_after(3.0):
                await two_started.wait()
            pump.stop(drain=False)
            hold.set()

        await streaming.run_streaming_stage(review, pump, None, _stop_after_wave)
        assert (g0, g1, g2, sorted(a for a in allocs if a is not None), len(pump.attempted), pump_lanes) == (
            [], [(["b0.py"], True)], [(["b1.py"], False)], [2, 3], 2,
            [cap.SlotPriority.STREAM_CHALLENGE, cap.SlotPriority.STREAM_CHALLENGE])


async def test_challenge_loop_retriages_revised_claims(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Schedule._challenge invokes incremental challenge_triage again when round 1 creates revision 2."""
    with _temp_review(tmp_path, "retriage", ["m0.py", "m1.py"]) as (review, diff):
        await _admit_discovery(review, ["m1.py"], [_claim("Bug 1", "m1.py", _ref(review, "m1.py"))])
        uid1, triage_revs, rounds = next(iter(review.claims)), list[int](), [0]

        async def _track_triage(rev: Review, *_args: object) -> None:
            triage_revs.extend(c.revision for c in rev.pending())

        async def _fake_round(aids: list[str], *_args: object, **_kw: object) -> None:
            rounds[0] += 1
            for aid in aids:
                upd: dict[str, object] = {"revision": 2} if rounds[0] == 1 else {"disposition": "confirmed"}
                review.claims[uid1] = review.claims[uid1].model_copy(update=upd)
                review.close(aid)
                review.finish(aid, None, settled=True, allocation=4)

        sched = _make_schedule(review, diff, [("m0.py",), ("m1.py",)], tool_calls=20)
        monkeypatch.setattr(sched.system1, "challenge_triage", _track_triage)
        monkeypatch.setattr(sched, "_round", _fake_round)
        await sched._challenge(None)  # noqa: SLF001
        assert triage_revs == [1, 2]


def _bounded_pump_context(
    review: Review, files: Sequence[str],
) -> tuple[cap.CapacityGate, Backend, streaming.PumpContext]:
    gate = cap.CapacityGate(4)
    backend = create_backend("claude", model="fake", execution_input=BackendExecutionInput.from_environment(
        {"DAYDREAM_FANOUT_CONCURRENCY": "2"}, backend="claude"))
    ctx = streaming.PumpContext(review, [(f,) for f in files], System1Hooks(None, {}), {}, gate, backend,
                                BudgetLedger("ch", limit=40, deadline=clock.monotonic() + 60.0), {}, has_fast=False)
    return gate, backend, ctx


async def _drive_bounded_wave(
    pump: streaming.StreamingChallengePump, monkeypatch: pytest.MonkeyPatch,
    barriers: tuple[anyio.Event, anyio.Event, anyio.Event, anyio.Event, anyio.Event],
    review: Review,
) -> None:
    wave1_full, w1_rel, w1_done, w3_entered, rest_rel = barriers
    orig_open, orig_stop, budget_checks, stopped_ev = pump._budget_open, pump.stop, [0], anyio.Event()  # noqa: SLF001

    def _count_open() -> bool:
        budget_checks[0] += 1
        return orig_open()

    def _track_stop(*, drain: bool = True) -> None:
        orig_stop(drain=drain)
        stopped_ev.set()

    monkeypatch.setattr(pump, "_budget_open", _count_open)
    monkeypatch.setattr(pump, "stop", _track_stop)

    async def _investigate() -> None:
        await wave1_full.wait()
        assert (len(pump._active), len(pump.dispatched)) == (2, 2)  # noqa: SLF001
        checks_before = budget_checks[0]
        pump.notify()
        await anyio.lowlevel.checkpoint()
        assert (budget_checks[0], len(pump.dispatched)) == (checks_before + 1, 2)
        w1_rel.set()
        await w1_done.wait()
        await w3_entered.wait()
        assert len(pump._active) == 2  # noqa: SLF001

    async def _release_after_stop() -> None:
        await stopped_ev.wait()
        await anyio.lowlevel.checkpoint()
        rest_rel.set()

    async with anyio.create_task_group() as group:
        group.start_soon(streaming.run_streaming_stage, review, pump, None, _investigate)
        group.start_soon(_release_after_stop)


async def _assert_exhausted_drain_exits(tmp_path: Path) -> None:
    files = ["x.py", "y.py"]
    with _temp_review(tmp_path / "exhausted_drain", "exhausted_drain", files) as (review, _):
        await _admit_discovery(review, files, [
            _claim(t, f, _ref(review, f), desc=(c, tr, co))
            for (t, c, tr, co), f in zip(_DISTINCT[:2], files, strict=True)])
        gate, backend, _ = _bounded_pump_context(review, files)
        spent = BudgetLedger("ch", limit=2, deadline=clock.monotonic() + 60.0)
        ctx = streaming.PumpContext(review, [(f,) for f in files], System1Hooks(None, {}), {}, gate, backend,
                                    spent, {}, has_fast=False)
        entered, release = anyio.Event(), anyio.Event()

        async def _dispatch(slot: AbstractAsyncContextManager[None], _aid: str, spec: DispatchSpec, _tok: str) -> None:
            async with slot:
                assert spec.budget is not None
                assert (spec.budget.charge(), spec.budget.charge()) == (True, True)
                entered.set()
                await release.wait()

        pump = streaming.StreamingChallengePump(ctx, None, _dispatch)

        async def _stop_and_release() -> None:
            await entered.wait()
            release.set()

        with anyio.fail_after(3.0):
            await streaming.run_streaming_stage(review, pump, None, _stop_and_release)
        assert (len(pump.dispatched), len(pump._active)) == (1, 0)  # noqa: SLF001


async def test_streaming_pump_bounds_workers_no_spin_and_drains_on_stop(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """StreamingChallengePump bounds active workers to gate.limit, never busy-spins, and drains after stop."""
    files = ["a.py", "b.py", "c.py", "d.py", "e.py"]
    with _temp_review(tmp_path, "pump_bound", files) as (review, _):
        await _admit_discovery(review, files, [
            _claim(t, f, _ref(review, f), desc=(c, tr, co))
            for (t, c, tr, co), f in zip(_DISTINCT, files, strict=True)])
        gate, backend, ctx = _bounded_pump_context(review, files)
        assert gate.limit(backend) == 2
        w1_done, w1_rel, rest_rel = anyio.Event(), anyio.Event(), anyio.Event()
        wave1_full, w3_entered = anyio.Event(), anyio.Event()
        active_peaks, entered = list[int](), [0]

        async def _dispatch(slot: AbstractAsyncContextManager[None], _aid: str, _spec: DispatchSpec, _tok: str) -> None:
            active_peaks.append(len(pump._active))  # noqa: SLF001
            async with slot:
                entered[0] += 1
                if (idx := entered[0]) == 1:
                    await w1_rel.wait()
                    w1_done.set()
                else:
                    (wave1_full if idx == 2 else w3_entered).set()
                    await rest_rel.wait()

        pump = streaming.StreamingChallengePump(ctx, None, _dispatch)
        with anyio.fail_after(5.0):
            await _drive_bounded_wave(pump, monkeypatch, (wave1_full, w1_rel, w1_done, w3_entered, rest_rel), review)
        assert (max(active_peaks) <= 2, len(pump.dispatched), len(pump.attempted), len(pump._active)) == (  # noqa: SLF001
            True, 5, 5, 0)
    await _assert_exhausted_drain_exits(tmp_path)


async def _admit_while_gate_held(
    ctx: streaming.PumpContext, files: Sequence[str], pump: streaming.StreamingChallengePump,
    events: tuple[anyio.Event, anyio.Event, anyio.Event, anyio.Event], entered_count: list[int],
) -> None:
    queued_two, chal_entered_one, chal_one_rel, chal_done = events
    both_held, rel_disc_1, rel_disc_2, held_count = anyio.Event(), anyio.Event(), anyio.Event(), [0]

    async def _disc_slot(rel: anyio.Event) -> None:
        async with ctx.gate.priority_slot(ctx.backend):
            held_count[0] += 1
            if held_count[0] == 2:
                both_held.set()
            await rel.wait()

    async with anyio.create_task_group() as disc_group:
        disc_group.start_soon(_disc_slot, rel_disc_1)
        disc_group.start_soon(_disc_slot, rel_disc_2)
        await both_held.wait()
        await _admit_discovery(ctx.review, files, [
            _claim(t, f, _ref(ctx.review, f), desc=(c, tr, co))
            for (t, c, tr, co), f in zip(_DISTINCT[:3], files, strict=True)])
        await queued_two.wait()
        assert (ctx.gate._active_total, len(pump._active), entered_count[0]) == (2, 2, 0)  # noqa: SLF001
        rel_disc_1.set()
        await chal_entered_one.wait()
        assert (ctx.gate._active_total, entered_count[0]) == (2, 1)  # noqa: SLF001
        chal_one_rel.set()
        rel_disc_2.set()
    await chal_done.wait()


async def test_streaming_pump_does_not_stall_when_gate_full_at_admission(tmp_path: Path) -> None:
    """Pump queues up to gate.limit workers when on_claims_admitted fires with all gate slots held by discovery."""
    files = ["a.py", "b.py", "c.py"]
    with _temp_review(tmp_path, "gate_full_admit", files) as (review, _):
        gate, _backend, ctx = _bounded_pump_context(review, files)
        queued_two, chal_entered_one, chal_one_rel, chal_done = (
            anyio.Event(), anyio.Event(), anyio.Event(), anyio.Event())
        queued_count, entered_count = [0], [0]

        async def _dispatch(slot: AbstractAsyncContextManager[None], _aid: str, _spec: DispatchSpec, _tok: str) -> None:
            queued_count[0] += 1
            if queued_count[0] == 2:
                queued_two.set()
            async with slot:
                entered_count[0] += 1
                if entered_count[0] == 1:
                    chal_entered_one.set()
                    await chal_one_rel.wait()
                if entered_count[0] == 3:
                    chal_done.set()

        pump = streaming.StreamingChallengePump(ctx, None, _dispatch)
        with anyio.fail_after(5.0):
            await streaming.run_streaming_stage(
                review, pump, None, lambda: _admit_while_gate_held(
                    ctx, files, pump, (queued_two, chal_entered_one, chal_one_rel, chal_done), entered_count))
        assert (len(pump.dispatched), len(pump.attempted), gate._active_total) == (3, 3, 0)  # noqa: SLF001


def _led(dl: float = 30.0, limit: int = 8, name: str = "committed:discovery") -> BudgetLedger:
    return BudgetLedger(name, deadline=clock.monotonic() + dl, limit=limit, start_floor=1)

def _raise(exc: BaseException) -> NoReturn:
    raise exc

def _os(cfg: OneShotConfig, rev: Review, aid: str, led: BudgetLedger) -> Any:  # noqa: ANN401
    return oneshot.run_one_shot_attempt(cfg, rev, rev.attempts[aid], instructions="i", prompt="p", budget=led, reserves={})  # noqa: E501

async def _slot(sched: Schedule, aid: str, led: BudgetLedger | None = None, **kw: Any) -> None:  # noqa: ANN401
    await sched._slot_dispatch(sched._gate.priority_slot(sched.backends["discovery"]), aid,  # noqa: SLF001
                               cap.DispatchSpec(led or _led(), {}, supply=kw.pop("supply", True)), **kw)

async def _hold_wait(gate: cap.CapacityGate, bk: Backend, waiter: Callable[[], Any], on_wait: Callable[[], None]) -> None:  # noqa: E501
    held, rel = anyio.Event(), anyio.Event()
    async def _hold() -> None:
        async with gate.priority_slot(bk):
            held.set()
            await rel.wait()
    async with anyio.create_task_group() as tg:
        tg.start_soon(_hold)
        await held.wait()
        tg.start_soon(waiter)
        with anyio.fail_after(3.0):
            while not gate._waiting:  # noqa: SLF001
                await anyio.lowlevel.checkpoint()
        on_wait()
        rel.set()

async def _assert_batch_skip(sched: Schedule, rev: Review, bk: Backend, mp: pytest.MonkeyPatch) -> str:
    gate, orig_finish = cap.CapacityGate(1), rev.finish
    sched._gate = gate  # noqa: SLF001
    entered, skipped, release, chal = anyio.Event(), anyio.Event(), anyio.Event(), anyio.Event()
    a_live, a_skip = rev.plan("discovery", [("a.py",), ("b.py",)])
    async def _hold(aid: str, _d: DispatchSpec) -> None:
        if aid == a_live:
            entered.set()
            await release.wait()
    async def _chal() -> None:
        async with gate.priority_slot(bk, priority=cap.SlotPriority.CHALLENGE):
            chal.set()
    def _on_fin(aid: str, *a: Any, **kw: Any) -> None:  # noqa: ANN401
        orig_finish(aid, *a, **kw)
        if aid == a_skip:
            skipped.set()
    with mp.context() as m, anyio.fail_after(3.0):
        m.setattr(sched, "_dispatch_multi", _hold)
        m.setattr(rev, "finish", _on_fin)
        async with anyio.create_task_group() as tg:
            tg.start_soon(sched._run_batch, [a_live, a_skip], [cap.DispatchSpec(b1 := _led(20.0, 4), {}, budget=b1, supply=False), cap.DispatchSpec(b2 := _led(-1.0, 4), {}, budget=b2)], "discovery", bk, None)  # noqa: E501,SLF001
            await entered.wait()
            await skipped.wait()
            assert not gate._waiting  # noqa: SLF001
            tg.start_soon(_chal)
            while not gate._waiting:  # noqa: SLF001
                await anyio.lowlevel.checkpoint()
            assert gate._waiting == {cap.SlotPriority.CHALLENGE: 1}  # noqa: SLF001
            release.set()
            await chal.wait()
    with gate.priority_batch(bk, 3, priority=cap.SlotPriority.DISCOVERY) as batch:
        assert gate._waiting == {cap.SlotPriority.DISCOVERY: 3}  # noqa: SLF001
        for n, exp in ((2, {cap.SlotPriority.DISCOVERY: 1}), (5, {}), (1, {})):
            batch.skip(n)
            assert gate._waiting == exp  # noqa: SLF001
    return a_skip

async def test_expired_refusals_and_batch_skip_release(tmp_path: Path, fake_clock: FakeClock, monkeypatch: pytest.MonkeyPatch) -> None:  # noqa: E501
    """Refuse expired/spent ledgers pre-slot, via PriorityBatch.skip(), and mid-await without mutating parents."""
    with _temp_review(tmp_path, "exp_ref", ["a.py", "b.py", "c.py", "d.py"]) as (rev, diff_path):
        sched = _make_schedule(rev, diff_path, [("a.py",), ("b.py",), ("c.py",)], tool_calls=40)
        bk = sched.backends["discovery"]
        a_skip = await _assert_batch_skip(sched, rev, bk, monkeypatch)
        gate, (a_mid, a_pre) = sched._gate, rev.plan("discovery", [("c.py",), ("d.py",)])  # noqa: SLF001
        for obj, attr in ((bk, "execute"), (sched, "_try_one_shot"), (sched, "_first_message")):
            monkeypatch.setattr(obj, attr, lambda *_a, n=attr, **_kw: _raise(AssertionError(f"hit {n}")))
        parent = BudgetLedger("committed:local", deadline=clock.monotonic() + 5.0, limit=10, start_floor=2)
        async with make_recorder(tmp_path / "rec_mid") as rec:
            await _hold_wait(gate, bk, lambda: _slot(sched, a_mid, parent, recorder=rec), lambda: fake_clock.advance(6.0))  # noqa: E501
            assert not [e for e in rec.phase_event_summaries() if e["event"] == "phase_end"]
        await _slot(sched, a_pre, parent)
        led, (a_tool,) = BudgetLedger("committed:local", deadline=clock.monotonic() + 10.0, limit=5, start_floor=2), rev.plan("discovery", [("d.py",)])  # noqa: E501
        await sched._slot_dispatch(gate.priority_slot(bk), a_tool, cap.DispatchSpec(led, {}, allocation=1))  # noqa: SLF001
        recs = {e.attempt_id: e for e in rev.log if isinstance(e, crm.AttemptRecord)}
        hw, ht = ReasonCode.HOST_WALL_BUDGET_EXHAUSTION, ReasonCode.HOST_TOOL_BUDGET_EXHAUSTION
        assert (parent.stopped, led.stopped, [None if (s := recs[x].stop) is None else (s.code, s.owner) for x in (a_skip, a_mid, a_pre, a_tool)]) == (None, None, [(hw, "committed:discovery")] * 3 + [(ht, "committed:discovery")])  # noqa: E501

async def _run_faults(mp: pytest.MonkeyPatch, cases: Sequence[tuple[object, str, object, Callable[[], Any], type[BaseException] | None]]) -> list[Any]:  # noqa: E501
    out: list[Any] = []
    for obj, attr, val, call, exc_t in cases:
        with mp.context() as m:
            m.setattr(obj, attr, val)
            if exc_t is None:
                out.append(await call())
            else:
                with pytest.raises(exc_t):
                    await call()
    return out

async def _assert_post_setup_guards(sched: Schedule, rev: Review, fc: FakeClock, mp: pytest.MonkeyPatch) -> list[str]:
    hits: list[str] = []
    orig_msg, ids = sched._first_message, rev.plan("discovery", [("a.py",), ("b.py",), ("c.py",), ("d.py",)])  # noqa: SLF001
    async def _adv(res: Any, *a: Any, **kw: Any) -> Any:  # noqa: ANN401
        fc.advance(25.0)
        return await res(*a, **kw) if callable(res) else res
    def _hit(n: str) -> Any:  # noqa: ANN401
        hits.append(n)
        raise AssertionError(n)
    with mp.context() as m:
        for obj, name in ((agent, "run_agent"), (oneshot, "run_one_shot_attempt")):
            m.setattr(obj, name, lambda *_a, n=name, **_kw: _hit(n))
        r1 = await _run_faults(mp, [
            (sched, "_first_message", lambda *a, **kw: _adv(orig_msg, *a, **kw), lambda: sched._dispatch_multi(ids[1], cap.DispatchSpec(_led(20.0, 6), {})), None),  # noqa: E501,SLF001
            (sched, "_first_message", lambda *a, **kw: _adv(orig_msg, *a, **kw), lambda: _slot(sched, ids[3], _led(20.0, 6)), None)])  # noqa: E501
        m.setattr(sched, "_first_message", lambda *_a, **_kw: _hit("_first_message"))
        r2 = await _run_faults(mp, [
            (rev, "check", lambda: fc.advance(25.0), lambda: sched._dispatch_multi(ids[0], cap.DispatchSpec(_led(20.0, 6), {})), None),  # noqa: E501,SLF001
            (oneshot, "preinlined_for_attempt", lambda *_a, **_kw: _adv((None, False)), lambda: _slot(sched, ids[2], _led(20.0, 6)), None)])  # noqa: E501
    assert (r1, r2, hits) == ([False, None], [False, None], [])
    return ids

async def _assert_pre_and_entered_stops(sched: Schedule, rev: Review, cfg: OneShotConfig, fc: FakeClock, mp: pytest.MonkeyPatch) -> list[str]:  # noqa: E501
    g = [("a.py",), ("b.py",), ("c.py",), ("d.py",)]
    a_wait, a_os_pre, a_m_cancel, a_err_pre = rev.plan("discovery", g)
    parent, sched._gate = _led(limit=40, name="committed:local"), cap.CapacityGate(1)  # noqa: SLF001
    async with anyio.create_task_group() as c_tg:
        c_tg.start_soon(lambda: _hold_wait(sched._gate, sched.backends["discovery"], lambda: _slot(sched, a_wait, parent), c_tg.cancel_scope.cancel))  # noqa: E501,SLF001
    ce, re, mo = asyncio.CancelledError, RuntimeError, ReasonCode.MISSING_OUTPUT
    await _run_faults(mp, [
        (rev, "check", lambda: _raise(ce()), lambda: _os(cfg, rev, a_os_pre, _led()), ce),
        (rev, "check", lambda: _raise(ce()), lambda: sched._dispatch_multi(a_m_cancel, cap.DispatchSpec(parent, {})), ce),  # noqa: E501,SLF001
        (rev, "check", lambda: _raise(re("pre-err")), lambda: sched._dispatch_multi(a_err_pre, cap.DispatchSpec(parent, {})), None)])  # noqa: E501,SLF001
    a_err_in, a_os_err, a_os_cancel, a_route = rev.plan("discovery", g)
    def _exp_fn(exc: BaseException) -> Any:  # noqa: ANN401
        async def _fn(*_a: object, **_kw: object) -> Any:  # noqa: ANN401
            fc.advance(25.0)
            raise exc
        return _fn
    await _run_faults(mp, [
        (agent, "run_agent", lambda *_a, budget, **_kw: _raise(re("ag")) if budget.stop(mo) else None, lambda: sched._dispatch_multi(a_err_in, cap.DispatchSpec(parent, {})), None),  # noqa: E501,SLF001
        (sched, "_first_message", lambda *_a, **_kw: _raise(re("prompt-err")), lambda: _slot(sched, a_os_err, parent), None),  # noqa: E501
        (sched, "_first_message", lambda *_a, **_kw: _raise(ce()), lambda: _slot(sched, a_os_cancel, parent), ce),
        (sched.system1, "route", lambda *_a, **_kw: _raise(re("route-boom")), lambda: _slot(sched, a_route, parent, supply=False), re)])  # noqa: E501
    a_m_exp, a_os_exp, a_exp_cancel = rev.plan("discovery", [("a.py",), ("b.py",), ("c.py",)])
    exp_p1, exp_p2, exp_p3 = _led(5.0, 8, "committed:local"), _led(30.0, 8, "committed:local"), _led(60.0, 8, "committed:local")  # noqa: E501
    await _run_faults(mp, [
        (sched, "_first_message", _exp_fn(re("prompt-exp")), lambda: sched._dispatch_multi(a_m_exp, cap.DispatchSpec(exp_p1, {})), None),  # noqa: E501,SLF001
        (sched, "_first_message", _exp_fn(re("prompt-exp")), lambda: _slot(sched, a_os_exp, exp_p2), None),
        (sched, "_first_message", _exp_fn(ce()), lambda: sched._dispatch_multi(a_exp_cancel, cap.DispatchSpec(exp_p3, {})), ce)])  # noqa: E501,SLF001
    assert (parent.stopped, exp_p1.stopped, exp_p2.stopped, exp_p3.stopped) == (None, None, None, None)
    return [a_wait, a_os_pre, a_m_cancel, a_err_pre, a_err_in, a_os_err, a_os_cancel, a_m_exp, a_os_exp, a_exp_cancel]

async def test_post_setup_refusals_and_pre_agent_stop(tmp_path: Path, fake_clock: FakeClock, monkeypatch: pytest.MonkeyPatch) -> None:  # noqa: E501
    """Verify post-escalation/post-setup refusals, pre_agent_stop telemetry, fail-open one-shot, and no swallowing."""
    with _temp_review(tmp_path, "pre_stop", ["a.py", "b.py", "c.py", "d.py"]) as (review, diff_path):
        cfg = OneShotConfig(endpoint_url="https://api.example.com/v1", model="m", transport=httpx.MockTransport(lambda _r: httpx.Response(500)))  # noqa: E501
        sched = _make_schedule(review, diff_path, [("a.py",)], tool_calls=20, one_shot=cfg)
        traces: list[tuple[str, dict[str, object]]] = []
        monkeypatch.setattr(obs_spans, "record_active_event", lambda n, a: traces.append((n, dict(a))))
        orig_run, orig_fb, orig_open = agent.run_agent, oneshot.plan_one_shot_fallback, review.open
        (a_esc,), b_esc = review.plan("discovery", [("d.py",)]), _led(20.0, 6)
        def _fb_expire(*a: Any) -> str | None:  # noqa: ANN401
            fake_clock.advance(40.0)
            return orig_fb(*a)
        try:
            with monkeypatch.context() as mp:
                mp.setattr(oneshot, "plan_one_shot_fallback", _fb_expire)
                mp.setattr(review, "open", lambda aid, **kw: _raise(AssertionError(f"opened {aid}")) if b_esc.expired() else orig_open(aid, **kw))  # noqa: E501
                mp.setattr(agent, "run_agent", lambda *a, **kw: _raise(AssertionError("unexpected")) if b_esc.expired() else orig_run(*a, **kw))  # noqa: E501
                await _slot(sched, a_esc, b_esc)
            guard_ids = await _assert_post_setup_guards(sched, review, fake_clock, monkeypatch)
            b_open, b_tool_os = _led(30.0, 4, "committed:discovery"), BudgetLedger("committed:discovery", deadline=clock.monotonic() + 100.0, limit=1, start_floor=2)  # noqa: E501
            a_failopen, a_hard_os, a_exp_err, a_exp_ret = review.plan("discovery", [("a.py",), ("b.py",), ("c.py",), ("d.py",)])  # noqa: E501
            out, out_hard, out_exp, out_ret, out_tool = await _run_faults(monkeypatch, [
                (review, "check", lambda: _raise(RuntimeError("transient")), lambda: _os(cfg, review, a_failopen, b_open), None),  # noqa: E501
                (review, "check", lambda: _raise(BudgetExhausted()), lambda: _os(cfg, review, a_hard_os, _led(30.0, 4, "committed:discovery")), None),  # noqa: E501
                (review, "check", lambda: _raise(RuntimeError("transient")), lambda: _os(cfg, review, a_exp_err, _led(-1.0, 4, "committed:discovery")), None),  # noqa: E501
                (review, "check", lambda: fake_clock.advance(40.0), lambda: _os(cfg, review, a_exp_ret, _led(10.0, 4, "committed:discovery")), None),  # noqa: E501
                (review, "check", lambda: None, lambda: _os(cfg, review, review.plan("discovery", [("a.py",)])[0], b_tool_os), None)])  # noqa: E501
            hw, ht, it, bf, mo = ReasonCode.HOST_WALL_BUDGET_EXHAUSTION, ReasonCode.HOST_TOOL_BUDGET_EXHAUSTION, ReasonCode.INTERRUPTION, ReasonCode.BACKEND_FAILURE, ReasonCode.MISSING_OUTPUT  # noqa: E501
            existing_stop = (b_stopped := _led()).stop(mo)
            b_zero = BudgetLedger("committed:discovery", limit=1)
            assert (telemetry.exhausted_code(b_zero), b_zero.charge(), telemetry.exhausted_code(b_zero)) == (None, True, ht)  # noqa: E501
            assert (sched._one_shot.get() is not None, out.escalate, b_open.stopped, out_hard.escalate, out_hard.stop and out_hard.stop.code, out_exp.escalate, out_exp.stop and out_exp.stop.code, out_exp.stop and out_exp.stop.error and out_exp.stop.error.get("type"), out_ret.escalate, out_ret.stop and out_ret.stop.code, out_tool.escalate, out_tool.stop and out_tool.stop.code, telemetry.pre_agent_stop_if(b_stopped, RuntimeError("x"), hard=True) is existing_stop) == (True, True, None, False, hw, False, hw, "RuntimeError", False, hw, False, ht, True)  # noqa: E501,SLF001
            extra_ids = await _assert_pre_and_entered_stops(sched, review, cfg, fake_clock, monkeypatch)
            recs, o = {e.attempt_id: e for e in review.log if isinstance(e, crm.AttemptRecord)}, "one_shot"
            assert ([a.get("daydream.stop.code") for n, a in traces if n == "daydream.stop"], len(traces)) == ([*["host_wall_budget_exhaustion"] * 8, "host_tool_budget_exhaustion", *["interruption"] * 3, "backend_failure", "backend_failure", "interruption", *["host_wall_budget_exhaustion"] * 2, "interruption"], 18)  # noqa: E501
            assert (all((gs := recs[x].stop) is not None and gs.error is None for x in guard_ids), None if (sm := recs[extra_ids[-3]].stop) is None or sm.error is None else sm.error.get("type"), [None if (s := recs[x].stop) is None else (s.code, recs[x].route) for x in (*guard_ids, sched._escalated_to[a_esc], *extra_ids)]) == (True, "RuntimeError", [(hw, None), (hw, None), (hw, o), (hw, o), (hw, None), (it, None), (it, o), (it, None), (bf, None), (mo, None), (bf, o), (it, o), (hw, None), (hw, o), (it, None)])  # noqa: E501,SLF001
        finally:
            await sched._one_shot.aclose()  # noqa: SLF001

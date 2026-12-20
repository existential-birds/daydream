"""Deterministic contract tests for streaming micro-challenges and overlapping cross-assignment."""

from __future__ import annotations

from contextlib import contextmanager
from typing import TYPE_CHECKING, Any, NoReturn, cast

import anyio
import httpx
import pytest

from daydream import (
    agent,
    clock,
    committed_review_model as crm,
    review_capacity as cap,
    review_dispatch_prompt as dp,
    review_oneshot,
    review_streaming as streaming,
    system1_triage as s1t,
)
from daydream.agent_stream import Completed, Stopped
from daydream.backends import BackendExecutionInput, create_backend
from daydream.backends.openai_compat import OneShotConfig
from daydream.backends.pi_hosted import UnsupportedHostedPolicy
from daydream.committed_review import run_committed_review
from daydream.evidence.recorder import get_current_recorder
from daydream.host_tool_state import Failed
from daydream.host_tools import HostToolBinding, HostToolEndpoint, HostToolFatal
from daydream.observability import spans as obs_spans
from daydream.review_budget import BudgetLedger, ReasonCode, StopRecord
from daydream.review_enrichments import Enrichments
from daydream.review_scheduler import ReviewChange, ReviewPlan, Schedule, Window
from daydream.review_stage_inputs import BATCH_MAX_FILES
from daydream.review_system1_hooks import System1Hooks
from tests.harness.fake_clock import FakeClock
from tests.harness.git_helpers import seed_feature_branch
from tests.harness.review_agent import Reviewer, assignment_of, install
from tests.harness.trajectory import make_recorder, read_trajectory
from tests.test_committed_review import request_for, sealed_of
from tests.test_decomposed_dispatch import _seed_batches
from tests.test_deep_orchestrator import _profile_with_pipeline
from tests.test_review_oneshot import _review_from_repo

if TYPE_CHECKING:
    from collections.abc import Iterator, Mapping, Sequence
    from contextlib import AbstractAsyncContextManager, AbstractContextManager
    from pathlib import Path

    from daydream.agent_stream import AgentOutcome
    from daydream.backends import Backend
    from daydream.evidence.recorder import EvidenceRecorder
    from daydream.review_admission import Attempt
    from daydream.review_capacity import DispatchSpec
    from daydream.review_engine import Review
    from daydream.review_oneshot import OneShotOutcome
    from daydream.review_profile import ResolvedProfile
    from daydream.review_result import JsonObject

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
                   tool_calls: int = 40, cross_backend: Backend | None = None) -> Schedule:
    now, fake = clock.monotonic(), create_backend("claude", model="fake")
    cfg: dict[str, Any] = {"pipeline": {"reviewer_investigation_budget_s": 120,
                                        "reviewer_tool_call_budget": tool_calls},
                           "strategies": {"discovery": "Find.", "challenge": "Judge."}}
    return Schedule(
        review, {"discovery": fake, "challenge": fake, "cross_assignment": cross_backend or fake}, cfg,
        ReviewPlan(run_id=review.run_id, subject=review.subject,
                   change=ReviewChange(diff_path, list(review.files)), started=now),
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
    monkeypatch: pytest.MonkeyPatch, gate: cap.CapacityGate,
) -> tuple[list[tuple[object, int]], list[tuple[object, int]]]:
    gated, batched = list[tuple[object, int]](), list[tuple[object, int]]()
    orig_slot, orig_batch = gate.priority_slot, gate.priority_batch

    def _rec_slot(bk: Backend, *, priority: int = cap.SlotPriority.BACKGROUND,
                  pre_reserved: bool = False) -> AbstractAsyncContextManager[None]:
        gated.append((bk, priority))
        return orig_slot(bk, priority=priority, pre_reserved=pre_reserved)

    def _rec_batch(bk: Backend, count: int, *,
                   priority: int = cap.SlotPriority.BACKGROUND) -> AbstractContextManager[cap.PriorityBatch]:
        batched.append((bk, priority))
        return orig_batch(bk, count, priority=priority)

    monkeypatch.setattr(gate, "priority_slot", _rec_slot)
    monkeypatch.setattr(gate, "priority_batch", _rec_batch)
    return gated, batched


async def _assert_cross_and_challenge(
    sched: Schedule, tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> tuple[bool, bool, list[tuple[bool, int]]]:
    r1 = await sched._dispatch_cross([("f0.py",), ("f1.py",)], None, overlap=True)  # noqa: SLF001
    r2 = await sched._dispatch_cross([("f0.py",), ("f1.py",)], None, overlap=False)  # noqa: SLF001
    with _temp_review(tmp_path / "chal_lane", "chal_lane", ["c.py"]) as (chal_rev, chal_diff):
        chal_sched = _make_schedule(chal_rev, chal_diff, [("c.py",)])
        chal_bk = create_backend("claude", model="fake-chal")
        chal_sched.backends["challenge"] = chal_bk
        chal_gated, _ = _install_gate_recorders(monkeypatch, chal_sched._gate)  # noqa: SLF001

        async def _enter_chal(slot: AbstractAsyncContextManager[None], aid: str, *_a: object, **_kw: object) -> None:
            async with slot:
                chal_rev.close(aid)

        monkeypatch.setattr(chal_sched, "_slot_dispatch", _enter_chal)
        await _admit_discovery(chal_rev, ["c.py"], [_claim("Div0", "c.py", _ref(chal_rev, "c.py"))])
        uid_c = next(iter(chal_rev.claims))
        await chal_sched._round(chal_rev.plan("challenge", claims=[{uid_c: chal_rev.claims[uid_c].revision}]),  # noqa: SLF001
                                None, chal_sched._budgets.challenge, {})  # noqa: SLF001
        assert (chal_sched._gate._active_total, chal_sched._gate._waiting) == (0, {})  # noqa: SLF001
    return r1, r2, [(bk is chal_bk and bk is not chal_sched.backends["discovery"], p) for bk, p in chal_gated]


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
        gated, batched = _install_gate_recorders(monkeypatch, sched._gate)  # noqa: SLF001
        rounds, gate_calls = list[tuple[tuple[str, ...], bool]](), [0]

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

        monkeypatch.setattr(sched, "_slot_dispatch", _step)
        monkeypatch.setattr(sched.system1, "cross_gate", _fake_gate)
        monkeypatch.setattr(sched._budgets.investigation, "carve_isolated", lambda *_a, **_kw: None)  # noqa: SLF001
        await sched._run_overlap_recovery(None)  # noqa: SLF001
        rec_gated = list(gated)
        gated.clear()
        _decide(review, "f0.py", "manual")
        not_unfin = not review.unfinished()
        review.host_stop("follow_up", led.stop(ReasonCode.INTERRUPTION))
        r1, r2, chal_lanes = await _assert_cross_and_challenge(sched, tmp_path, monkeypatch)
        assert ({(bk is sched.backends["discovery"], p) for bk, p in rec_gated},
                batched, gated, chal_lanes,
                all(sup and len(t) <= BATCH_MAX_FILES and "f0.py" not in t for t, sup in rounds),
                not_unfin, review.unfinished(), r1, r2, gate_calls[0]) == (
            {(True, cap.SlotPriority.DISCOVERY)}, [(sched.backends["discovery"], cap.SlotPriority.DISCOVERY)],
            [(sched.backends["cross_assignment"], cap.SlotPriority.CROSS)], [(True, cap.SlotPriority.CHALLENGE)],
            True, True, True, False, True, 1)


async def test_overlap_recovery_host_stop_on_exhausted_investigation_budget(tmp_path: Path) -> None:
    """Overlap recovery records a follow_up HostStop when investigation budget runs out."""
    with _temp_review(tmp_path, "rec_stop", ["x0.py", "x1.py"]) as (rev, diff):
        sched = _make_schedule(rev, diff, [("x0.py",), ("x1.py",)], tool_calls=4)
        sched._budgets.investigation.charge()  # noqa: SLF001
        await sched._run_overlap_recovery(None)  # noqa: SLF001
        assert [(e.kind, e.stop.code) for e in rev.log if isinstance(e, crm.HostStop)] == [
            ("follow_up", ReasonCode.HOST_TOOL_BUDGET_EXHAUSTION)]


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


async def test_open_attempts_and_pump_min_work_calls(tmp_path: Path) -> None:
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

        ctx = streaming.PumpContext(review, [("b0.py",), ("b1.py",), ("b2.py",)], System1Hooks(None, {}), {},
                                    cap.CapacityGate(4), create_backend("claude", model="fake"),
                                    BudgetLedger("ch", limit=5, deadline=clock.monotonic() + 30.0), {}, has_fast=False)
        pump = streaming.StreamingChallengePump(ctx, None, _dispatch)

        async def _stop_after_wave() -> None:
            with anyio.fail_after(3.0):
                await two_started.wait()
            pump.stop(drain=False)
            hold.set()

        await streaming.run_streaming_stage(review, pump, None, _stop_after_wave)
        assert (g0, g1, g2, sorted(a for a in allocs if a is not None), len(pump.attempted)) == (
            [], [(["b0.py"], True)], [(["b1.py"], False)], [2, 3], 2)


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


async def _drive_bounded_pump(
    pump: streaming.StreamingChallengePump, gate: cap.CapacityGate, backend: Backend,
    sync: tuple[anyio.Event, anyio.Event, anyio.Event, anyio.Event, anyio.Event],
    state: tuple[list[str], list[int]],
) -> None:
    disc_both_held, disc_release_one, disc_release_two, chal_release, wave_two_ready = sync
    events, budget_checks = state
    cross_started, cross_entered, cross_release = anyio.Event(), anyio.Event(), anyio.Event()

    async def _cross_waiter() -> None:
        cross_started.set()
        async with gate.priority_slot(backend, priority=cap.SlotPriority.CROSS):
            events.append("CROSS")
            cross_entered.set()
            await cross_release.wait()

    await disc_both_held.wait()
    pump.notify()
    await anyio.lowlevel.checkpoint()
    await anyio.lowlevel.checkpoint()
    assert (len(pump._active), len(pump.dispatched)) == (2, 2)  # noqa: SLF001
    checks_before = budget_checks[0]
    pump.notify()
    await anyio.lowlevel.checkpoint()
    assert (budget_checks[0], len(pump.dispatched)) == (checks_before + 1, 2)
    async with anyio.create_task_group() as cross_group:
        cross_group.start_soon(_cross_waiter)
        await cross_started.wait()
        await anyio.lowlevel.checkpoint()
        disc_release_one.set()
        await cross_entered.wait()
        assert events == ["CROSS"]
        cross_release.set()
    disc_release_two.set()
    chal_release.set()
    await wave_two_ready.wait()
    pump.stop(drain=True)


async def _assert_pump_drains_after_stop(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    with _temp_review(tmp_path / "drain_stop", "drain_stop", ["x.py", "y.py", "z.py"]) as (rev, _):
        await _admit_discovery(rev, ["x.py", "y.py", "z.py"], [
            _claim(t, f, _ref(rev, f), desc=(c, tr, co))
            for (t, c, tr, co), f in zip(_DISTINCT[:3], ["x.py", "y.py", "z.py"], strict=True)])
        gate, backend = cap.CapacityGate(1), create_backend("claude", model="fake")
        w1_entered, w1_release, seen_lanes = anyio.Event(), anyio.Event(), list[int]()
        orig_slot = gate.priority_slot

        def _rec_stream_slot(bk: Backend, *, priority: int = cap.SlotPriority.BACKGROUND,
                             pre_reserved: bool = False) -> AbstractAsyncContextManager[None]:
            seen_lanes.append(priority)
            return orig_slot(bk, priority=priority, pre_reserved=pre_reserved)

        monkeypatch.setattr(gate, "priority_slot", _rec_stream_slot)

        async def _dispatch(slot: AbstractAsyncContextManager[None], _aid: str, _spec: DispatchSpec, _tok: str) -> None:
            async with slot:
                if not w1_entered.is_set():
                    w1_entered.set()
                    await w1_release.wait()

        ctx = streaming.PumpContext(rev, [("x.py",), ("y.py",), ("z.py",)], System1Hooks(None, {}), {}, gate, backend,
                                    BudgetLedger("ch", limit=20, deadline=clock.monotonic() + 60.0), {}, has_fast=False)
        pump = streaming.StreamingChallengePump(ctx, None, _dispatch)

        async def _stop_while_full() -> None:
            await w1_entered.wait()
            pump.stop(drain=True)
            w1_release.set()

        with anyio.fail_after(3):
            await streaming.run_streaming_stage(rev, pump, None, _stop_while_full)
        assert (len(pump.dispatched), seen_lanes) == (3, [cap.SlotPriority.STREAM_CHALLENGE] * 3)


async def test_streaming_pump_bounds_active_workers_and_yields_to_cross(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """StreamingChallengePump bounds active workers to gate.limit, never busy-spins, and yields to CROSS."""
    files = ["a.py", "b.py", "c.py", "d.py", "e.py"]
    with _temp_review(tmp_path, "pump_cap", files) as (review, _):
        await _admit_discovery(review, files, [
            _claim(t, f, _ref(review, f), desc=(c, tr, co))
            for (t, c, tr, co), f in zip(_DISTINCT, files, strict=True)])
        gate, backend = cap.CapacityGate(4), create_backend(
            "claude", model="fake",
            execution_input=BackendExecutionInput.from_environment(
                {"DAYDREAM_FANOUT_CONCURRENCY": "2"}, backend="claude"))
        assert gate.limit(backend) == 2
        disc_held, disc_release_one, disc_release_two = 0, anyio.Event(), anyio.Event()
        disc_both_held, chal_release, wave_two_ready = anyio.Event(), anyio.Event(), anyio.Event()
        events, chal_gate_entered, active_peaks = list[str](), [0], list[int]()

        async def _dispatch(slot: AbstractAsyncContextManager[None], aid: str, _spec: DispatchSpec, _tok: str) -> None:
            active_peaks.append(len(pump._active))  # noqa: SLF001
            async with slot:
                chal_gate_entered[0] += 1
                events.append(f"chal:{aid}")
                if chal_gate_entered[0] <= 2:
                    await chal_release.wait()
                if len(pump.dispatched) == 5:
                    wave_two_ready.set()

        ctx = streaming.PumpContext(review, [(f,) for f in files], System1Hooks(None, {}), {}, gate, backend,
                                    BudgetLedger("ch", limit=40, deadline=clock.monotonic() + 60.0), {}, has_fast=False)
        pump = streaming.StreamingChallengePump(ctx, None, _dispatch)
        orig_budget_open, budget_checks = pump._budget_open, [0]  # noqa: SLF001

        def _count_open() -> bool:
            budget_checks[0] += 1
            return orig_budget_open()

        monkeypatch.setattr(pump, "_budget_open", _count_open)

        async def _disc_holder(release_ev: anyio.Event) -> None:
            nonlocal disc_held
            async with gate.priority_slot(backend, priority=cap.SlotPriority.DISCOVERY):
                disc_held += 1
                if disc_held == 2:
                    disc_both_held.set()
                await release_ev.wait()

        sync = (disc_both_held, disc_release_one, disc_release_two, chal_release, wave_two_ready)
        with anyio.fail_after(5):
            async with anyio.create_task_group() as group:
                group.start_soon(_disc_holder, disc_release_one)
                group.start_soon(_disc_holder, disc_release_two)
                group.start_soon(streaming.run_streaming_stage, review, pump, None,
                                   lambda: _drive_bounded_pump(pump, gate, backend, sync, (events, budget_checks)))
        assert (max(active_peaks) <= 2, len(pump.dispatched), events[0]) == (True, 5, "CROSS")
    await _assert_pump_drains_after_stop(tmp_path, monkeypatch)


async def _assert_wait_and_batch_skip_expiry(
    sched: Schedule, review: Review, fake_clock: FakeClock,
) -> None:
    fresh_parent = BudgetLedger("committed:local", deadline=clock.monotonic() + 10.0, limit=20)
    (aid_wait,) = review.plan("discovery", [("b.py",)])
    (aid_batch_skip,) = review.plan("discovery", [("c.py",)])
    held, release_hold, stream_entered = anyio.Event(), anyio.Event(), anyio.Event()
    disc_bk = sched.backends["discovery"]

    async def _hold() -> None:
        async with sched._gate.priority_slot(disc_bk, priority=cap.SlotPriority.CROSS):  # noqa: SLF001
            held.set()
            await release_hold.wait()

    async def _stream() -> None:
        async with sched._gate.priority_slot(disc_bk, priority=cap.SlotPriority.STREAM_CHALLENGE):  # noqa: SLF001
            stream_entered.set()

    with anyio.fail_after(2), sched._gate.priority_batch(disc_bk, 1, priority=cap.SlotPriority.DISCOVERY) as batch:  # noqa: SLF001
        async with anyio.create_task_group() as group:
            group.start_soon(_hold)
            await held.wait()
            group.start_soon(sched._slot_dispatch, sched._gate.priority_slot(disc_bk),  # noqa: SLF001
                             aid_wait, cap.DispatchSpec(fresh_parent, {}))
            group.start_soon(_stream)
            await anyio.lowlevel.checkpoint()
            fake_clock.advance(11.0)
            await sched._slot_dispatch(batch.slot(), aid_batch_skip,  # noqa: SLF001
                                       cap.DispatchSpec(fresh_parent, {}), on_skip=batch.skip)
            release_hold.set()
            await stream_entered.wait()
    assert fresh_parent.stopped is None
    for aid in (aid_wait, aid_batch_skip):
        entry = next(e for e in review.log if isinstance(e, crm.AttemptRecord) and e.attempt_id == aid)
        assert entry.stop is not None
        assert (entry.stop.code, entry.stop.owner) == (ReasonCode.HOST_WALL_BUDGET_EXHAUSTION, "committed:discovery")


async def _assert_post_escalation_expiry(
    review: Review, diff_path: Path, fake_clock: FakeClock, monkeypatch: pytest.MonkeyPatch,
    *, spend_calls: bool = False,
) -> None:
    from daydream.backends.openai_compat import OneShotHttpBackend  # noqa: PLC0415

    http_calls = [0]

    def _503(_req: httpx.Request) -> httpx.Response:
        http_calls[0] += 1
        return httpx.Response(503, json={"error": "down"})

    cfg = OneShotConfig(endpoint_url="https://api.example.com/v1", model="m", api_key="sk-test-secret-123456",
                        transport=httpx.MockTransport(_503))
    sched = _make_schedule(review, diff_path, [], tool_calls=10)
    object.__setattr__(sched.plan.prepared, "one_shot", cfg)
    seen_scopes, first_msg_ids = list[object](), list[str]()
    orig_first, orig_run = sched._first_message, agent.run_agent  # noqa: SLF001
    orig_fallback = review_oneshot.plan_one_shot_fallback

    async def _track_first_message(
        attempt: Attempt, token: str, *, supply: bool, incremental: bool,
        backend: Backend | None = None, preinlined: Sequence[tuple[JsonObject, str]] | None = None,
    ) -> tuple[str, str]:
        first_msg_ids.append(attempt.attempt_id)
        return await orig_first(attempt, token, supply=supply, incremental=incremental,
                                backend=backend, preinlined=preinlined)

    async def _track_run_agent(bk: Backend, *args: object, **kw: object) -> AgentOutcome | Completed:
        seen_scopes.append(kw.get("review_stage_scope_id"))
        if isinstance(bk, OneShotHttpBackend):
            return await orig_run(bk, *args, **kw)  # type: ignore[arg-type]
        return Completed(None, None)

    def _expire_fallback(rev: Review, att: Attempt, out: OneShotOutcome) -> str | None:
        cont = orig_fallback(rev, att, out)
        assert cont is not None
        if spend_calls:
            for _ in range(len(rev.attempts[att.attempt_id].targets or []) + 10):
                parent_os.charge()
        else:
            fake_clock.advance(31.0)
        return cont

    with monkeypatch.context() as mp:
        mp.setattr(sched, "_first_message", _track_first_message)
        mp.setattr(review_oneshot, "plan_one_shot_fallback", _expire_fallback)
        mp.setattr(agent, "run_agent", _track_run_agent)
        parent_os = BudgetLedger("committed:local", deadline=clock.monotonic() + (300.0 if spend_calls else 30.0),
                                 limit=10, start_floor=1)
        (aid_cont_src,) = review.plan("discovery", [("d.py",)])
        assert await sched._try_one_shot(review.attempts[aid_cont_src], cap.DispatchSpec(parent_os, {})) is True  # noqa: SLF001
    cont_id = sched._resolved(aid_cont_src)  # noqa: SLF001
    cont_rec = next(e for e in review.log if isinstance(e, crm.AttemptRecord) and e.attempt_id == cont_id)
    expected_code = ReasonCode.HOST_TOOL_BUDGET_EXHAUSTION if spend_calls else ReasonCode.HOST_WALL_BUDGET_EXHAUSTION
    assert cont_rec.stop is not None
    assert (http_calls[0] >= 1, cont_rec.stop.code, cont_rec.stop.owner, parent_os.stopped,
            cont_id in first_msg_ids, cont_id in seen_scopes, cont_id in sched._round_tokens,  # noqa: SLF001
            cont_id in sched._preinlined, cont_id in sched._queued) == (  # noqa: SLF001
        True, expected_code, "committed:discovery", None, False, False, False, False, False)


async def _assert_tool_exhausted_refusals(
    review: Review, diff_path: Path, traces: list[tuple[str, Mapping[str, object]]],
) -> None:
    sched2 = _make_schedule(review, diff_path, [("a.py",), ("b.py",)], tool_calls=12)
    inv2 = sched2._budgets.investigation  # noqa: SLF001
    while inv2.remaining_tool_calls:
        inv2.charge()
    assert await sched2._dispatch_cross([("a.py",), ("b.py",)], None, overlap=True) is False  # noqa: SLF001
    assert await sched2._dispatch_cross([("a.py",), ("b.py",)], None, overlap=False) is False  # noqa: SLF001
    host_stops = [(e.kind, e.stop.code) for e in review.log if isinstance(e, crm.HostStop)]
    assert host_stops[-1] == ("cross_assignment", ReasonCode.HOST_TOOL_BUDGET_EXHAUSTION)
    seen_cross_gate: list[bool] = []

    async def _allow_noop(*_a: object, **_kw: object) -> bool:
        seen_cross_gate.append(True)
        return True

    sched2.system1.cross_gate = _allow_noop  # type: ignore[method-assign]
    assert await sched2._dispatch_cross([("a.py",), ("b.py",)], None, overlap=False) is True  # noqa: SLF001
    assert seen_cross_gate == [True]
    assert [(e.kind, e.stop.code) for e in review.log if isinstance(e, crm.HostStop)] == host_stops
    (aid_tool,) = review.plan("discovery", [("b.py",)])
    spent_parent = BudgetLedger("committed:local", deadline=clock.monotonic() + 60.0, limit=0, start_floor=1)
    await sched2._slot_dispatch(sched2._gate.priority_slot(sched2.backends["discovery"]),  # noqa: SLF001
                                aid_tool, cap.DispatchSpec(spent_parent, {}))
    assert spent_parent.stopped is None
    rec_tool = next(e for e in review.log if isinstance(e, crm.AttemptRecord) and e.attempt_id == aid_tool)
    assert rec_tool.stop is not None
    assert rec_tool.stop.code == ReasonCode.HOST_TOOL_BUDGET_EXHAUSTION
    unbounded = BudgetLedger("committed:local", deadline=clock.monotonic() + 60.0, limit=None, start_floor=1)
    (aid_alloc0,) = review.plan("discovery", [("c.py",)])
    sched2._round_tokens[aid_alloc0] = "tok-stale"  # noqa: SLF001
    sched2._preinlined[aid_alloc0] = [({"x": 1}, "blk")]  # noqa: SLF001
    sched2._queued[aid_alloc0] = 7  # noqa: SLF001
    await sched2._dispatch_multi(aid_alloc0, cap.DispatchSpec(unbounded, {}, allocation=0))  # noqa: SLF001
    rec_a0 = next(e for e in review.log if isinstance(e, crm.AttemptRecord) and e.attempt_id == aid_alloc0)
    assert rec_a0.stop is not None
    assert rec_a0.stop.code == ReasonCode.HOST_TOOL_BUDGET_EXHAUSTION
    assert aid_alloc0 not in sched2._round_tokens  # noqa: SLF001
    assert aid_alloc0 not in sched2._preinlined  # noqa: SLF001
    assert aid_alloc0 not in sched2._queued  # noqa: SLF001
    assert [(n, a.get("daydream.stop.code")) for n, a in traces[-3:]] == [
        ("daydream.stop", "host_tool_budget_exhaustion")] * 3


async def _assert_mid_await_expiries(
    review: Review, diff_path: Path, fake_clock: FakeClock, monkeypatch: pytest.MonkeyPatch,
) -> None:
    sched = _make_schedule(review, diff_path, [("a.py",)], tool_calls=20)
    object.__setattr__(sched.plan.prepared, "one_shot", OneShotConfig(
        endpoint_url="https://api.example.com/v1", model="m",
        transport=httpx.MockTransport(lambda _req: httpx.Response(200, json={})),
    ))
    called = [0, 0]

    async def _expire_preinline(*_a: object) -> tuple[None, bool]:
        fake_clock.advance(40.0)
        return None, False

    async def _count_first(*_a: object, **_kw: object) -> tuple[str, str]:
        called[0] += 1
        return "sys", "usr"

    async def _count_agent(*_a: object, **_kw: object) -> Completed:
        called[1] += 1
        return Completed(None, None)

    monkeypatch.setattr(review_oneshot, "preinlined_for_attempt", _expire_preinline)
    monkeypatch.setattr(sched, "_first_message", _count_first)
    monkeypatch.setattr(agent, "run_agent", _count_agent)
    (aid_os,) = review.plan("discovery", [("d.py",)])
    led_os = BudgetLedger("committed:local", deadline=clock.monotonic() + 30.0, limit=10, start_floor=1)
    assert await sched._try_one_shot(review.attempts[aid_os], cap.DispatchSpec(led_os, {})) is True  # noqa: SLF001
    assert called == [0, 0]
    rec_os = next(e for e in review.log if isinstance(e, crm.AttemptRecord) and e.attempt_id == aid_os)
    assert rec_os.stop is not None
    assert (rec_os.stop.code, rec_os.route) == (ReasonCode.HOST_WALL_BUDGET_EXHAUSTION, "one_shot")

    monkeypatch.setattr(review, "check", lambda: fake_clock.advance(40.0))
    (aid_chk,) = review.plan("discovery", [("a.py",)])
    led_chk = BudgetLedger("committed:discovery", deadline=clock.monotonic() + 30.0, limit=4, start_floor=1)
    await sched._dispatch_multi(aid_chk, cap.DispatchSpec(led_chk, {}))  # noqa: SLF001
    monkeypatch.setattr(review, "check", lambda: None)

    async def _expire_first(*_a: object, **_kw: object) -> tuple[str, str]:
        fake_clock.advance(40.0)
        called[0] += 1
        return "sys", "usr"

    monkeypatch.setattr(sched, "_first_message", _expire_first)
    (aid_fm,) = review.plan("discovery", [("b.py",)])
    led_fm = BudgetLedger("committed:discovery", deadline=clock.monotonic() + 30.0, limit=4, start_floor=1)
    await sched._dispatch_multi(aid_fm, cap.DispatchSpec(led_fm, {}))  # noqa: SLF001
    assert called == [1, 0]
    for aid in (aid_os, aid_chk, aid_fm):
        rec_a = next(e for e in review.log if isinstance(e, crm.AttemptRecord) and e.attempt_id == aid)
        assert rec_a.stop is not None
        assert rec_a.stop.code == ReasonCode.HOST_WALL_BUDGET_EXHAUSTION


async def test_expired_ledger_refusals_and_cross_preplan_guard(
    tmp_path: Path, fake_clock: FakeClock, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Expired and tool-spent ledgers refuse before setup/execute, keep parent clean, and emit trace stops."""
    with _temp_review(tmp_path, "expired_refuse", ["a.py", "b.py", "c.py", "d.py"]) as (review, diff_path):
        sched = _make_schedule(review, diff_path, [("a.py",), ("b.py",), ("c.py",)], tool_calls=40)
        counts = [0, 0, 0]
        traces: list[tuple[str, Mapping[str, object]]] = []

        async def _count_one_shot(*_a: object, **_kw: object) -> bool:
            counts[0] += 1
            return False

        async def _count_first_message(*_a: object, **_kw: object) -> tuple[str, str]:
            counts[1] += 1
            return "sys", "usr"

        async def _count_run_agent(*_a: object, **_kw: object) -> Completed:
            counts[2] += 1
            return Completed(None, None)

        monkeypatch.setattr(obs_spans, "record_active_event", lambda name, attrs: traces.append((name, dict(attrs))))
        rec = make_recorder(tmp_path / "rec_expired")
        async with rec:
            with monkeypatch.context() as mp:
                mp.setattr(sched, "_try_one_shot", _count_one_shot)
                mp.setattr(sched, "_first_message", _count_first_message)
                mp.setattr(agent, "run_agent", _count_run_agent)
                parent_local = sched._budgets.local  # noqa: SLF001
                fake_clock.advance(200.0)
                assert await sched._dispatch_cross([("a.py",), ("b.py",)], rec, overlap=True) is False  # noqa: SLF001
                assert not any(isinstance(e, crm.HostStop) for e in review.log)
                assert await sched._dispatch_cross([("a.py",), ("b.py",)], rec, overlap=False) is False  # noqa: SLF001
                assert [(e.kind, e.stop.code) for e in review.log if isinstance(e, crm.HostStop)] == [
                    ("cross_assignment", ReasonCode.HOST_WALL_BUDGET_EXHAUSTION)]
                (aid_pre,) = review.plan("discovery", [("a.py",)])
                await sched._slot_dispatch(sched._gate.priority_slot(sched.backends["discovery"]),  # noqa: SLF001
                                           aid_pre, cap.DispatchSpec(parent_local, {}))
                assert parent_local.stopped is None
                rec_pre = next(e for e in review.log if isinstance(e, crm.AttemptRecord) and e.attempt_id == aid_pre)
                assert rec_pre.stop is not None
                assert (rec_pre.stop.code, rec_pre.stop.owner) == (
                    ReasonCode.HOST_WALL_BUDGET_EXHAUSTION, "committed:discovery")
                await _assert_wait_and_batch_skip_expiry(sched, review, fake_clock)
                assert counts == [0, 0, 0]
                assert [(n, a.get("daydream.stop.code")) for n, a in traces] == [
                    ("daydream.stop", "host_wall_budget_exhaustion")] * 4
            await _assert_post_escalation_expiry(review, diff_path, fake_clock, monkeypatch)
            await _assert_post_escalation_expiry(review, diff_path, fake_clock, monkeypatch, spend_calls=True)
            assert [(n, a.get("daydream.stop.code")) for n, a in traces[4:]] == [
                ("daydream.stop", "host_wall_budget_exhaustion"), ("daydream.stop", "host_tool_budget_exhaustion")]
            await _assert_tool_exhausted_refusals(review, diff_path, traces)
            await _assert_mid_await_expiries(review, diff_path, fake_clock, monkeypatch)
        events = read_trajectory(rec.path)["extra"].get("phase_events", [])
        assert [(ev.get("metadata", {}).get("stage"), ev["status"], ev["reason_code"])
                for ev in events if ev["event"] == "phase_end"] == [
            ("committed-discovery-oneshot", "failed", "domain_failure"),
            ("committed-discovery-oneshot", "failed", "domain_failure"),
        ]


async def _run_enrichment_phase_stops(
    review: Review, sched: Schedule, outcomes: list[StopRecord | BaseException | str | None],
) -> None:
    outcomes.extend([
        StopRecord(code=ReasonCode.HOST_WALL_BUDGET_EXHAUSTION, owner="committed:risk"),
        StopRecord(code=ReasonCode.HOST_TOOL_BUDGET_EXHAUSTION, owner="committed:confidence"),
        None,  # unaccepted enrichment -> MISSING_OUTPUT
        "unclean_conf",
        "fatal_conf",
        HostToolFatal("expired", code="deadline_expired", preacceptance=False),
        RuntimeError("boom"),
    ])
    enr = Enrichments(review, sched.backends, {},
                      BudgetLedger("committed", deadline=clock.monotonic() + 60.0, limit=10),
                      None, frozenset({"risk"}), sched.diff_by_file, {})
    await enr._judge(enr._risk_judge())  # noqa: SLF001
    await enr._confidence()  # noqa: SLF001
    await enr._judge(enr._risk_judge())  # noqa: SLF001
    conf_unclean = await enr._confidence()  # noqa: SLF001
    assert conf_unclean is not None
    assert conf_unclean.kind == "unscored"
    conf_fatal = await enr._confidence()  # noqa: SLF001
    assert conf_fatal is not None
    assert conf_fatal.kind == "unscored"
    await enr._judge(enr._risk_judge())  # noqa: SLF001
    await enr._confidence()  # noqa: SLF001


async def _run_discovery_phase_stops(review: Review, sched: Schedule) -> None:
    disc_ids: list[str] = []
    for tid in ("b.py", "c.py", "d.py", "e.py"):
        (aid_d,) = review.plan("discovery", [(tid,)])
        disc_ids.append(aid_d)
        led = BudgetLedger("committed:discovery", deadline=clock.monotonic() + 60.0, limit=4)
        await sched._dispatch_multi(aid_d, cap.DispatchSpec(led, {}))  # noqa: SLF001
    rec_u = next(e for e in review.log if isinstance(e, crm.AttemptRecord) and e.attempt_id == disc_ids[2])
    rec_f = next(e for e in review.log if isinstance(e, crm.AttemptRecord) and e.attempt_id == disc_ids[3])
    assert rec_u.stop is not None
    assert rec_u.stop.code == ReasonCode.BACKEND_FAILURE
    assert rec_f.stop is not None
    assert (rec_f.settled, rec_f.stop.code) == (False, ReasonCode.HOST_WALL_BUDGET_EXHAUSTION)


async def _assert_enrichment_fork_partial(
    root: Path, review: Review, sched: Schedule, outcomes: list[StopRecord | BaseException | str | None],
    rec: EvidenceRecorder,
) -> None:
    outcomes.append(RuntimeError("boom"))
    enr_fork = Enrichments(review, sched.backends, {},
                           BudgetLedger("committed", deadline=clock.monotonic() + 60.0, limit=10),
                           None, frozenset({"risk"}), sched.diff_by_file, {})
    assert await enr_fork._judge(enr_fork._risk_judge(), fork=rec) is None  # noqa: SLF001
    forks = [p for p in root.rglob("*committed-risk*") if p.is_file()]
    assert len(forks) == 1
    fork_data = read_trajectory(forks[0])
    assert fork_data["extra"].get("partial") is True
    fork_ends = [ev for ev in fork_data["extra"]["phase_events"] if ev["event"] == "phase_end"]
    assert [(ev.get("metadata", {}).get("stage"), ev["status"], ev["reason_code"]) for ev in fork_ends] == [
        ("committed-risk", "failed", "domain_failure"),
    ]


async def test_committed_review_phase_scope_records_stop_outcomes(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Stopped, MISSING_OUTPUT, and escaping exceptions emit timed_out / failed phase_end events."""
    with _temp_review(tmp_path, "phase_stops", ["a.py", "b.py", "c.py", "d.py", "e.py"]) as (review, diff_path):
        await _admit_discovery(review, ["a.py"], [_claim("Bug", "a.py", _ref(review, "a.py"))])
        uid = next(iter(review.claims))
        sched = _make_schedule(
            review, diff_path, [("a.py",), ("b.py",), ("c.py",), ("d.py",), ("e.py",)], tool_calls=20)
        outcomes: list[StopRecord | BaseException | str | None] = [
            StopRecord(code=ReasonCode.HOST_WALL_BUDGET_EXHAUSTION, owner="committed:discovery"),
            StopRecord(code=ReasonCode.HOST_TOOL_BUDGET_EXHAUSTION, owner="committed:discovery"),
            "unclean",
            "fatal_disc",
            None,  # unaccepted -> MISSING_OUTPUT
        ]

        async def _fake_run_agent(*_a: object, **kw: object) -> Completed | Stopped:
            if (cur := get_current_recorder()) is not None and cur.parent is not None:
                cur.extend_steps([{"step_id": cur.next_step_id(), "timestamp": clock.now_iso(),
                                   "source": "agent", "message": "partial"}])
            nxt = outcomes.pop(0)
            if isinstance(nxt, BaseException):
                raise nxt
            if nxt in ("unclean", "unclean_conf", "fatal_disc", "fatal_conf"):
                binding = cast("HostToolBinding", kw["host_tools"])
                is_conf = nxt in ("unclean_conf", "fatal_conf")
                tid = "e.py" if nxt == "fatal_disc" else "d.py"
                payload: dict[str, object] = (
                    {"score": 2} if is_conf else
                    {"targets": [{"target_id": tid, "status": "reviewed",
                                  "reason": "Checked.", "evidence_refs": []}], "claims": []})
                async with binding.attempt(HostToolEndpoint):
                    binding.admit("c1", "structured_output", payload, terminal=True)
                    binding.submit("c1", payload)
                    binding.native_settled = True
                if nxt in ("unclean", "unclean_conf"):
                    binding.cleanup_complete = False
                else:
                    binding.fail(HostToolFatal("expired", code="deadline_expired", preacceptance=False))
                return Completed(None, None)
            assert not isinstance(nxt, str)
            return Completed(None, None) if nxt is None else Stopped(nxt, None, None)

        monkeypatch.setattr(agent, "run_agent", _fake_run_agent)
        rec = make_recorder(tmp_path / "rec_phases")
        async with rec:
            await _run_discovery_phase_stops(review, sched)
            (aid_m,) = review.plan("challenge", claims=[{uid: 1}])
            led_m = BudgetLedger("committed:challenge", deadline=clock.monotonic() + 60.0, limit=4)
            await sched._dispatch_multi(aid_m, cap.DispatchSpec(led_m, {}))  # noqa: SLF001
            review.claims[uid] = review.claims[uid].model_copy(update={"disposition": "confirmed"})
            await _run_enrichment_phase_stops(review, sched, outcomes)
            await _assert_enrichment_fork_partial(tmp_path / "rec_phases", review, sched, outcomes, rec)
        ends = [ev for ev in read_trajectory(rec.path)["extra"]["phase_events"] if ev["event"] == "phase_end"]
        assert [(ev.get("metadata", {}).get("stage"), ev["status"], ev["reason_code"]) for ev in ends] == [
            ("committed-discovery", "timed_out", "timed_out"),
            ("committed-discovery", "failed", "domain_failure"),
            ("committed-discovery", "failed", "domain_failure"),
            ("committed-discovery", "timed_out", "timed_out"),
            ("committed-challenge", "failed", "domain_failure"),
            ("committed-risk", "timed_out", "timed_out"),
            ("committed-confidence", "failed", "domain_failure"),
            ("committed-risk", "failed", "domain_failure"),
            ("committed-confidence", "failed", "domain_failure"),
            ("committed-confidence", "timed_out", "timed_out"),
            ("committed-risk", "timed_out", "timed_out"),
            ("committed-confidence", "failed", "domain_failure"),
        ]


async def test_cancel_unlogged_unbounded_multi_budget_and_concurrent_summary_failure(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture,
) -> None:
    """cancel_unlogged keeps parent clean, unbounded multi_budget skips limit check, and failed summary falls back."""
    with _temp_review(tmp_path, "round3_guards", ["a.py", "b.py"]) as (review, diff):
        sched = _make_schedule(review, diff, [("a.py",)], tool_calls=12)
        traces: list[tuple[str, Mapping[str, object]]] = []
        monkeypatch.setattr(obs_spans, "record_active_event", lambda name, attrs: traces.append((name, dict(attrs))))
        parent = BudgetLedger("committed:local", deadline=clock.monotonic() + 60.0, limit=10)
        (aid_c,) = review.plan("discovery", [("a.py",)])
        dp.cancel_unlogged(review, aid_c, cap.DispatchSpec(parent, {}))
        rec_c = next(e for e in review.log if isinstance(e, crm.AttemptRecord) and e.attempt_id == aid_c)
        assert parent.stopped is None
        assert rec_c.stop is not None
        assert (rec_c.stop.code, rec_c.stop.owner) == (ReasonCode.INTERRUPTION, "committed:discovery")
        assert [(n, a.get("daydream.stop.code")) for n, a in traces] == [("daydream.stop", "interruption")]
        dl = clock.monotonic() + 60.0
        assert (
            dp.exhausted_code(BudgetLedger("committed:local", deadline=dl, limit=0)),
            dp.exhausted_code(BudgetLedger("committed:local", deadline=dl, limit=0, start_floor=1)),
            dp.exhausted_code(BudgetLedger("committed:local", deadline=dl, limit=None, start_floor=1), limit=0),
        ) == (None, ReasonCode.HOST_TOOL_BUDGET_EXHAUSTION, ReasonCode.HOST_TOOL_BUDGET_EXHAUSTION)

        unbounded = BudgetLedger("committed:local", deadline=clock.monotonic() + 60.0, limit=None)
        child = cap.multi_budget(review.attempts[aid_c], "discovery", cap.DispatchSpec(unbounded, {}), sched.system1)
        assert (child.limit, child.remaining_tool_calls) == (None, None)
        fast_child = cap.multi_budget(
            review.attempts[aid_c], "challenge_fast", cap.DispatchSpec(unbounded, {}), sched.system1)
        fast_direct = cap.multi_budget(review.attempts[aid_c], "challenge_fast", cap.DispatchSpec(
            BudgetLedger("committed:challenge", deadline=clock.monotonic() + 60.0, limit=None), {}), sched.system1)
        assert (fast_child.limit, fast_child.remaining_tool_calls) == (None, None)
        assert (fast_direct.limit, fast_direct.remaining_tool_calls) == (None, None)

        secret, gate, bk = "sk-secret123456789", cap.CapacityGate(2), sched.backends["discovery"]
        ready, entered = anyio.Event(), anyio.Event()
        ready.set()
        enr = Enrichments(review, sched.backends, {},
                          BudgetLedger("committed", deadline=clock.monotonic() + 60.0, limit=10),
                          None, frozenset({"change_summary"}), sched.diff_by_file, {})

        async def _boom() -> tuple[None, int]:
            entered.set()
            raise RuntimeError(f"summary error TOKEN={secret} " + "x" * 900)

        monkeypatch.setattr(enr, "run_summary_isolated", _boom)
        with caplog.at_level("WARNING", logger="daydream.review_streaming"):
            async with streaming.concurrent_summary(gate, bk, ready, enr, None, enabled=True) as summary:
                assert summary is not None
                await entered.wait()
                assert await summary() is None
        assert not gate._active  # noqa: SLF001
        assert secret not in caplog.text
        assert "REDACTED_ENV_VAR" in caplog.text
        assert "x" * 600 not in caplog.text


async def test_pre_agent_cancellation_traces_stop_once_and_keeps_oneshot_route(
    tmp_path: Path, fake_clock: FakeClock, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Pre-agent cancellations emit one daydream.stop event and preserve route='one_shot' across expiries/cancels."""
    import asyncio  # noqa: PLC0415

    with _temp_review(tmp_path, "pre_agent_cancel", ["a.py", "b.py", "c.py", "d.py"]) as (review, diff_path):
        sched = _make_schedule(review, diff_path, [("a.py",)], tool_calls=20)
        traces: list[tuple[str, Mapping[str, object]]] = []
        monkeypatch.setattr(obs_spans, "record_active_event", lambda name, attrs: traces.append((name, dict(attrs))))

        # 1. Cancelled during _dispatch_multi review.check before agent span exists.
        monkeypatch.setattr(review, "check", lambda: (_ for _ in ()).throw(asyncio.CancelledError()))
        (aid_chk,) = review.plan("discovery", [("a.py",)])
        with pytest.raises(asyncio.CancelledError):
            await sched._slot_dispatch(sched._gate.priority_slot(sched.backends["discovery"]),  # noqa: SLF001
                                       aid_chk, cap.DispatchSpec(sched._budgets.local, {}))  # noqa: SLF001
        monkeypatch.setattr(review, "check", lambda: None)

        # 2. Cancelled during _dispatch_multi _first_message before agent span exists.
        async def _cancel_first(*_a: object, **_kw: object) -> tuple[str, str]:
            raise asyncio.CancelledError

        monkeypatch.setattr(sched, "_first_message", _cancel_first)
        (aid_fm,) = review.plan("discovery", [("b.py",)])
        with pytest.raises(asyncio.CancelledError):
            await sched._slot_dispatch(sched._gate.priority_slot(sched.backends["discovery"]),  # noqa: SLF001
                                       aid_fm, cap.DispatchSpec(sched._budgets.local, {}))  # noqa: SLF001

        # 3. Cancelled during _try_one_shot _first_message preserves route="one_shot".
        object.__setattr__(sched.plan.prepared, "one_shot", OneShotConfig(
            endpoint_url="https://api.example.com/v1", model="m",
            transport=httpx.MockTransport(lambda _req: httpx.Response(200, json={}))))
        (aid_os_c,) = review.plan("discovery", [("c.py",)])
        with pytest.raises(asyncio.CancelledError):
            await sched._slot_dispatch(sched._gate.priority_slot(sched.backends["discovery"]),  # noqa: SLF001
                                       aid_os_c, cap.DispatchSpec(sched._budgets.local, {}))  # noqa: SLF001

        # 4. Expired during _try_one_shot _first_message preserves route="one_shot".
        async def _expire_first(*_a: object, **_kw: object) -> tuple[str, str]:
            fake_clock.advance(40.0)
            return "sys", "usr"

        monkeypatch.setattr(sched, "_first_message", _expire_first)
        (aid_os_e,) = review.plan("discovery", [("d.py",)])
        led_os = BudgetLedger("committed:local", deadline=clock.monotonic() + 30.0, limit=10, start_floor=1)
        assert await sched._try_one_shot(review.attempts[aid_os_e], cap.DispatchSpec(led_os, {})) is True  # noqa: SLF001

        assert [(n, a.get("daydream.stop.code")) for n, a in traces] == [
            ("daydream.stop", "interruption"),
            ("daydream.stop", "interruption"),
            ("daydream.stop", "interruption"),
            ("daydream.stop", "host_wall_budget_exhaustion"),
        ]
        for aid, code, route in (
            (aid_chk, ReasonCode.INTERRUPTION, None),
            (aid_fm, ReasonCode.INTERRUPTION, None),
            (aid_os_c, ReasonCode.INTERRUPTION, "one_shot"),
            (aid_os_e, ReasonCode.HOST_WALL_BUDGET_EXHAUSTION, "one_shot"),
        ):
            rec = next(e for e in review.log if isinstance(e, crm.AttemptRecord) and e.attempt_id == aid)
            assert (rec.stop is not None and rec.stop.code, rec.route) == (code, route)

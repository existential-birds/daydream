"""Deterministic contract tests for streaming micro-challenges and concurrent cross-assignment."""

from __future__ import annotations

import json
from contextlib import contextmanager, nullcontext
from dataclasses import replace
from typing import TYPE_CHECKING, Any, NoReturn, cast

import anyio
import httpx
import pytest

from daydream import (
    agent,
    clock,
    committed_review_model as crm,
    review_attempt_dispatch as attempt_dispatch,
    review_capacity as cap,
    review_dispatch_prompt,
    review_engine,
    review_oneshot as oneshot,
    review_scheduler as sched_mod,
    review_streaming as streaming,
    system1_triage as s1t,
)
from daydream.backends import BackendExecutionInput, ResultEvent, create_backend
from daydream.backends.openai_compat import OneShotConfig
from daydream.backends.pi_hosted import UnsupportedHostedPolicy
from daydream.committed_review import run_committed_review
from daydream.host_tool_state import Closed, Failed, Open
from daydream.host_tools import HostToolBinding, HostToolEndpoint, HostToolFatal, UnsubmittedTurn
from daydream.retry import RetryPolicy
from daydream.review_budget import BudgetLedger, ReasonCode, StopRecord
from daydream.review_capacity import DispatchSpec
from daydream.review_scheduler import ReviewChange, ReviewPlan, Schedule, Window
from daydream.review_sealing import seal
from daydream.review_stage_inputs import BATCH_MAX_FILES
from daydream.review_system1 import ReviewPrefetchHints, TargetTriage
from daydream.review_system1_hooks import FAST_CHALLENGE_CALL_CAP, FAST_MISSING_OUTPUT_THRESHOLD, System1Hooks
from daydream.system1 import ClientConfig, System1Client, System1Config
from tests.harness.backend import ScriptedBackend
from tests.harness.fake_clock import FakeClock
from tests.harness.git_helpers import seed_feature_branch
from tests.harness.review_agent import Reviewer, assignment_of, install
from tests.harness.trajectory import make_recorder, read_trajectory, root_trajectory
from tests.test_committed_review import GROUNDED, LAYERED, _oneshot_http_response, request_for, sealed_of
from tests.test_decomposed_dispatch import _seed_batches
from tests.test_deep_orchestrator import _profile_with_pipeline
from tests.test_review_diagram import _install_diagram_routing
from tests.test_review_oneshot import _review_from_repo

if TYPE_CHECKING:
    from collections.abc import Callable, Iterator, Sequence
    from contextlib import AbstractAsyncContextManager
    from pathlib import Path

    from daydream.backends import Backend
    from daydream.evidence.recorder import EvidenceRecorder
    from daydream.review_admission import Attempt
    from daydream.review_engine import Review
    from daydream.review_profile import ResolvedProfile

_DISTINCT = (
    ("Division crashes", "Zero denominator causes crash.", "Call with zero.", "Process dies."),
    ("Missing auth", "Unauthenticated admin mutation.", "Send without token.", "Data leaked."),
    ("Stale cache race", "Concurrent write drops entry.", "Interleave updates.", "Lost update."),
    ("Unbounded alloc", "Malformed payload allocates gigabytes.", "Pass huge header.", "OOM kill."),
    ("Silent wrap", "Overflow wraps signed integer.", "Pass max int value.", "Wrong balance."),
)
_W = ReasonCode.HOST_WALL_BUDGET_EXHAUSTION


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
                   prepared: oneshot.PreparedAcceleration | None = None) -> Schedule:
    now, fake = clock.monotonic(), create_backend("claude", model="fake")
    cfg: dict[str, Any] = {"pipeline": {"reviewer_investigation_budget_s": 120,
                                        "reviewer_tool_call_budget": tool_calls},
                           "strategies": {"discovery": "Find.", "challenge": "Judge."}}
    return Schedule(
        review, {"discovery": fake, "challenge": fake, "cross_assignment": cross_backend or fake}, cfg,
        ReviewPlan(run_id=review.run_id, subject=review.subject, change=ReviewChange(diff_path, list(review.files)),
                   started=now, prepared=prepared or oneshot.PreparedAcceleration()),
        System1Hooks(None, {}), Window(started=now, deadline=now + 120.0, tool_calls=tool_calls, batches=batches))


def _tokens_by_rev(calls: list[dict[str, Any]]) -> dict[int, set[str]]:
    tokens: dict[int, set[str]] = {}
    for c in (x for x in calls if x["kind"] == "challenge"):
        for cl in assignment_of(c["prompt"])["claims"]:
            tokens.setdefault(int(cl["revision"]), set()).add(c["prompt"].split(" ", 1)[0])
    return tokens


def _spy_micro_challenge_pool(
    monkeypatch: pytest.MonkeyPatch,
) -> tuple[list[int], list[int], anyio.Event, list[int], list[list[tuple[object, int | None]]]]:
    active, at_promote, promoted, at_dedup, gated_runs = (
        [0], list[int](), anyio.Event(), list[int](), list[list[tuple[object, int | None]]]())
    orig_init, orig_prom, orig_dedup = (
        Schedule.__init__, streaming.StreamingChallengePump.promote_to_final, System1Hooks.dedup_confirmed_claims)

    def _init(self: Schedule, *args: Any, **kwargs: Any) -> None:  # noqa: ANN401
        orig_init(self, *args, **kwargs)
        gated_runs.append(_install_gate_recorders(monkeypatch, self._gate)[0])

    def _prom(self: streaming.StreamingChallengePump, ledger: BudgetLedger | None = None) -> None:
        at_promote.append(active[0])
        orig_prom(self, ledger)
        promoted.set()

    async def _dedup(self: System1Hooks, rev: Review, led: BudgetLedger) -> None:
        at_dedup.append(active[0])
        await orig_dedup(self, rev, led)

    monkeypatch.setattr(Schedule, "__init__", _init)
    monkeypatch.setattr(streaming.StreamingChallengePump, "promote_to_final", _prom)
    monkeypatch.setattr(System1Hooks, "dedup_confirmed_claims", _dedup)
    return active, at_promote, promoted, at_dedup, gated_runs


async def test_streaming_micro_challenges(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Micro-challenges start during discovery, promote without draining, share rev tokens, and dedup at 0 active."""
    _seed_batches(repo := tmp_path / "streaming_dag", [1, 1])
    entered, pairs, sizes, revised = anyio.Event(), list[tuple[str, int]](), list[int](), [False]
    active, at_promote, promoted, at_dedup, gated_runs = _spy_micro_challenge_pool(monkeypatch)
    parents_limits: list[tuple[str | None, int | None]] = []

    async def disc_hook(_b: HostToolBinding, val: dict[str, Any], _: int) -> dict[str, Any]:
        if any(t["target_id"].startswith("b01_") for t in val["targets"]):
            with anyio.fail_after(5.0):
                await entered.wait()
        return val

    async def chal_hook(b: HostToolBinding, val: dict[str, Any], _: int) -> dict[str, Any]:
        active[0] += 1
        try:
            parents_limits.append((None if b.budget.parent is None else b.budget.parent.owner, b.budget.limit))
            entered.set()
            verdicts = val["verdicts"]
            if verdicts and verdicts[0]["revision"] == 1:
                sizes.append(len(verdicts))
            pairs.extend((v["uid"], v["revision"]) for v in verdicts)
            if not revised[0] and verdicts and verdicts[0]["revision"] == 1:
                revised[0] = True
                with anyio.fail_after(5.0):
                    await promoted.wait()
                c0 = next(c for call in reviewer.calls if call["kind"] == "challenge"
                          for c in call["work"]["claims"] if c["uid"] == verdicts[0]["uid"])
                refs = [{k: r[k] for k in ("source_id", "basis", "source_range")}
                        for r in c0["payload"]["evidence_refs"]]
                verdicts[0] |= {"verdict": "rejected", "grounds": "Superseded."}
                val["claims"] = [{"uid": c0["uid"], "revision": 1, "title": "Revised div0",
                                  "payload": {**c0["payload"], "claim": "Revised division.", "evidence_refs": refs}}]
            return val
        finally:
            active[0] -= 1

    reviewer = Reviewer(claimed=lambda p: p.startswith("b00_"), hooks={"discovery": disc_hook, "challenge": chal_hook})
    install(monkeypatch, reviewer)
    value = sealed_of(await run_committed_review(request_for(repo, profile=_profile())))
    tokens = _tokens_by_rev(reviewer.calls)
    chal_lanes = [p for _, p in gated_runs[0] if p in {
        cap.SlotPriority.STREAM_FLOOR, cap.SlotPriority.STREAM_CHALLENGE, cap.SlotPriority.CHALLENGE}]
    assert (entered.is_set(), value["terminal_result"]["analysis_state"], len(pairs), len(set(pairs)),
            sorted(sizes), len(tokens[1]), len(tokens[2]), tokens[1] != tokens[2],
            at_promote[0] >= 1, at_dedup, parents_limits[0], parents_limits[-1],
            chal_lanes[0], chal_lanes[-1]) == (
        True, "complete", 5, 5, [1, 3], 1, 1, True, True, [0], ("committed:challenge", 12), ("committed", None),
        cap.SlotPriority.STREAM_FLOOR, cap.SlotPriority.CHALLENGE)


async def test_concurrent_cross_takes_capacity_first_with_scoped_shares(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Scoped cross_assignment shares take their capacity before discovery, which runs while System 1 computes
    their focus, and divide the changed files."""
    imps = [f"from c{i - 1} import fn_{i - 1}\n" if i else "" for i in range(36)]
    base = {f"c{i}.py": f"{imps[i]}def fn_{i}(x: int) -> int:\n    return x + 1\n" for i in range(36)}
    feat = {f"c{i}.py": f"{imps[i]}def fn_{i}(x: int) -> int:\n    return x / 0\n" for i in range(36)}
    seed_feature_branch(repo := tmp_path / "concurrent_cross", base=base, feature=feat)
    disc_entered, cross_entered, cross_first, during_gate = anyio.Event(), anyio.Event(), list[bool](), list[bool]()

    async def disc_hook(_b: HostToolBinding, val: dict[str, Any], _: int) -> dict[str, Any]:
        # Nine batches on a gate of four (two cross_assignment shares, not the three that one per four batches
        # would plan): no local attempt can finish unless cross_assignment got its slots first.
        disc_entered.set()
        with anyio.move_on_after(5.0):
            await cross_entered.wait()
        cross_first.append(cross_entered.is_set())
        return val

    def cross_hook(_b: HostToolBinding, val: dict[str, Any], _: int) -> dict[str, Any]:
        cross_entered.set()
        return val

    async def gate(*_a: object, **_kw: object) -> bool:
        with anyio.move_on_after(5.0):  # Local discovery starts during the gate; cross_assignment waits for it.
            await disc_entered.wait()
        during_gate.append(disc_entered.is_set() and not cross_entered.is_set())
        return False

    reviewer = Reviewer(hooks={"discovery": disc_hook, "cross_assignment": cross_hook})
    install(monkeypatch, reviewer)
    monkeypatch.setattr("daydream.review_scheduler.FANOUT_CEILING", 4)
    monkeypatch.setattr(System1Hooks, "cross_gate", gate)
    value = sealed_of(await run_committed_review(request_for(repo, profile=_profile())))
    cross = [(c, assignment_of(c["prompt"])["work"]) for c in reviewer.calls if c["kind"] == "cross_assignment"]
    scopes = [work["cross_scope"] for _, work in cross]
    paired = [(c, work, work["advisory_hints"]["coupled_batch_pairs"]) for c, work in cross]
    assert (value["terminal_result"]["analysis_state"], all(cross_first), during_gate,
            [work["targets"]["ids"] for _, work in cross], sorted(file for scope in scopes for file in scope),
            sorted(tuple(e) for _, _, pairs in paired for p in pairs for e in p["import_edges"]),
            all("Focused cross-batch pair excerpt" in c["prompt"] and all(
                {*p["files_a"], *p["files_b"]} & set(work["cross_scope"]) for p in pairs)
                for c, work, pairs in paired if pairs)) == (
        "complete", True, [True], [[], []], sorted(base),  # the pair that straddles both shares goes to each
        [("c12.py", "c11.py"), ("c16.py", "c15.py"), ("c20.py", "c19.py"), ("c20.py", "c19.py"), ("c24.py", "c23.py")],
        True)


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


def test_budget_isolation_and_cross_round_splits() -> None:
    """Isolated challenge reserves and cross_assignment round splits."""
    carved = cap.ScheduleBudgets.carve(started=0.0, deadline=120.0, tool_calls=60, batch_count=3)
    assert carved.investigation.limit is not None
    specs = cap.plan_round(["attempt:1", "attempt:2"], "cross_assignment", 2, None, BudgetLedger("cx", limit=10), {})
    assert (carved.challenge.limit, [s.allocation for s in specs],
            all(s.budget is None and s.assignment_id is None for s in specs)) == (
        60 - carved.investigation.limit, [5, 5], True)


async def test_concurrent_cross_reserve_and_tight_fallback(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Concurrent cross_assignment is capped to its X reserve and recovery follows up the target local work left
    undecided; tight budgets run cross_assignment after local discovery."""
    seed_feature_branch(repo := tmp_path / "cross_followup", base={f"m{i}.py": f"v={i}\n" for i in range(5)},
                        feature={f"m{i}.py": f"v={i + 1}\n" for i in range(5)})
    state, cross_limits = [9], list[int | None]()

    def _drop(b: HostToolBinding, w: dict[str, Any], _: int) -> dict[str, Any]:
        if state[0] and len(w["targets"]) > 1:
            reads, state[0] = state[0], 0
            for i in range(reads):
                b.admit(f"rd-{i}", "read", None)
            return {**w, "targets": w["targets"][:-1]}
        return w

    def _limit(b: HostToolBinding, w: dict[str, Any], _: int) -> dict[str, Any]:
        cross_limits.append(b.budget.limit)
        return w

    reviewer = Reviewer(hooks={"discovery": _drop, "cross_assignment": _limit})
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
        pool = sched._new_challenge_pool(None, sched._budgets.ledger, final_mode=True)  # noqa: SLF001
        pool.attempted.update({(uid_a, 1), (uid_c, 1)})
        pool.fold_retries([aid_a, aid_c])
        await pool.run()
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
        pool = sched._new_challenge_pool(None, sched._budgets.ledger, final_mode=True)  # noqa: SLF001
        pool.attempted.update({(uid_p, 1), (uid_s, 1)})
        pool.fold_retries([aid_p, aid_s])
        await pool.run()
        assert (len(rounds), {p for r in rounds for p in r},
                [review.claims[u].disposition for u in (uid_u, uid_p, uid_s)]) == (
            3, {(uid_u, 1), (uid_p, 1), (uid_s, 1)}, ["confirmed", "confirmed", "confirmed"])


async def test_cross_boundaries_cover_hunk_splits_and_cap_pairs(tmp_path: Path) -> None:
    """Cross-batch import pairs include hunk-split targets and stay within the focused-pair cap."""
    files = [*(f"m{i}.py" for i in range(6)), "big.py", "h.py", "tail.py"]
    with _temp_review(tmp_path, "hunk_edges", files) as (rev, _):
        rev.targets["part:big2"] = rev.targets["big.py"].model_copy(update={"target_id": "part:big2"})
        diffs = cast("dict[str, str]", rev.inputs.diffs)
        diffs["part:big2"] = diffs["big.py"]
        pairs = streaming.analyze_cross_boundaries(
            [("big.py",), ("h.py",), ("part:big2",), ("tail.py",)], rev, {"big.py": {"h.py"}})
        many = streaming.analyze_cross_boundaries(
            [(f"m{i}.py",) for i in range(6)], rev, {f"m{i}.py": {f"m{i + 1}.py"} for i in range(5)})
        assert ({(p.batch_a, p.batch_b) for p in pairs}, len(many)) == ({(0, 1), (1, 2)}, s1t.MAX_FOCUSED_CROSS_PAIRS)


def _waiting_counts(gate: cap.PriorityLimiter) -> dict[int, int]:
    counts: dict[int, int] = {}
    for priority, _seq, waiter in gate._heap:  # noqa: SLF001
        if not (waiter.done or priority != waiter.priority):
            counts[priority] = counts.get(priority, 0) + 1
    return counts


class _RecordedLease(cap.SlotLease):
    def __init__(
        self, lease: cap.SlotLease, on_enter: Callable[[], None] | None, on_promote: Callable[[int], None],
    ) -> None:
        self._lease, self._on_enter, self._on_promote = lease, on_enter, on_promote

    async def __aenter__(self) -> None:
        if self._on_enter is not None:
            self._on_enter()
        await self._lease.__aenter__()

    async def __aexit__(self, *exc: object) -> None:
        await self._lease.__aexit__(*exc)

    def promote(self, priority: int) -> None:
        self._on_promote(priority)
        self._lease.promote(priority)

    def cancel(self) -> None:
        self._lease.cancel()


def _install_gate_recorders(
    monkeypatch: pytest.MonkeyPatch, gate: cap.PriorityLimiter, *,
    on_slot: Callable[[Backend], None] | None = None,
) -> tuple[list[tuple[object, int | None]], list[tuple[object, int, int | None]]]:
    gated, batched = list[tuple[object, int | None]](), list[tuple[object, int, int | None]]()
    orig_slot, orig_reserve = gate.slot, gate.reserve

    def _record(bk: Backend, priority: int | None) -> None:
        gated.append((bk, priority))
        if on_slot is not None:
            on_slot(bk)

    def _rec_slot(bk: Backend, *, priority: int | None = None) -> cap.SlotLease:
        _record(bk, priority)
        lease = orig_slot(bk) if priority is None else orig_slot(bk, priority=priority)
        return _RecordedLease(lease, None, lambda prio: gated.append((bk, prio)))

    @contextmanager
    def _rec_reserve(bk: Backend, count: int, *, priority: int | None = None) -> Iterator[list[cap.SlotLease]]:
        batched.append((bk, count, priority))
        cm = orig_reserve(bk, count) if priority is None else orig_reserve(bk, count, priority=priority)
        with cm as leases:
            yield [_RecordedLease(lease, lambda: _record(bk, priority), lambda prio: gated.append((bk, prio)))
                   for lease in leases]

    monkeypatch.setattr(gate, "slot", _rec_slot)
    monkeypatch.setattr(gate, "reserve", _rec_reserve)
    return gated, batched


@contextmanager
def _open_review(repo: Path, state_dir: Path) -> Iterator[tuple[Review, Path]]:
    review, diff_path = _review_from_repo(repo, state_dir)
    try:
        yield review, diff_path
    finally:
        if review.inputs.captured is not None:
            review.inputs.captured.close()


async def _assert_enrichment_default_lane(repo: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    fake = FakeClock(100.0).install(monkeypatch)
    with _open_review(repo, tmp_path / "enr_state") as (rev, diff):
        sched = _make_schedule(rev, diff, [("f0.py",)])
        sched._budgets, sched.plan, sched._gate, sched.backends["change_summary"] = (  # noqa: SLF001
            cap.ScheduleBudgets.carve(started=100.0, deadline=500.0, tool_calls=40, batch_count=1),
            replace(sched.plan, requested=frozenset({"change_summary"})),
            (gate := cap.PriorityLimiter(1)),
            (sum_bk := create_backend("claude", model="fake-sum")))
        disc_bk = sched.backends["discovery"]
        held, release_hold, enr_waiting, stream_started = (anyio.Event() for _ in range(4))
        order, seen_enr = list[str](), list[tuple[float | None, object]]()
        gated, _ = _install_gate_recorders(
            monkeypatch, gate, on_slot=lambda bk: enr_waiting.set() if bk is sum_bk else None)

        async def _noop(*_a: object, **_kw: object) -> None:
            return None

        async def _fake_run_agent(*_a: object, **kw: object) -> NoReturn:
            order.append("ENRICHMENT")
            seen_enr.append((cast("BudgetLedger", kw["budget"]).deadline, kw["host_tools"]))
            raise RuntimeError("stop-enrichment")

        async def _holder() -> None:
            async with gate.slot(disc_bk, priority=cap.SlotPriority.BACKGROUND):
                held.set()
                await release_hold.wait()

        async def _stream_waiter() -> None:
            stream_started.set()
            async with gate.slot(disc_bk, priority=cap.SlotPriority.STREAM_CHALLENGE):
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
                enr_lanes = _waiting_counts(gate)
                group.start_soon(_stream_waiter)
                await stream_started.wait()
                await anyio.lowlevel.checkpoint()
                fake.advance(25.0)
                release_hold.set()
        assert (enr_lanes, order, [bk for bk, _ in gated],
                [(d, cast("HostToolBinding", b).state) for d, b in seen_enr]) == (
            {cap.SlotPriority.BACKGROUND: 1}, ["STREAM_CHALLENGE", "ENRICHMENT"], [disc_bk, sum_bk, disc_bk],
            [(245.0, Closed(final=True))])
        _assert_schedule_ceiling(rev, diff)


def _assert_schedule_ceiling(rev: Review, diff: Path) -> None:
    cfg: dict[str, Any] = {"pipeline": {"reviewer_investigation_budget_s": 120, "reviewer_tool_call_budget": 40},
                           "strategies": {"discovery": "Find.", "challenge": "Judge."}}
    win = Window(started=0.0, deadline=120.0, tool_calls=40, batches=[("f0.py",)])
    claude_inp = BackendExecutionInput.from_environment({}, backend="claude")
    codex_inp = BackendExecutionInput.from_environment({}, backend="codex")
    bks_default = {"discovery": create_backend("claude", model="fake", execution_input=claude_inp),
                   "challenge": create_backend("codex", model="fake", execution_input=codex_inp)}
    default_sched = Schedule(rev, bks_default, dict(cfg), ReviewPlan(
        run_id=rev.run_id, subject=rev.subject, change=ReviewChange(diff, list(rev.files)), started=0.0),
        System1Hooks(None, {}), win)
    pi_inp = BackendExecutionInput.from_environment({}, backend="pi")
    disc_two = BackendExecutionInput.from_environment({"DAYDREAM_FANOUT_CONCURRENCY": "2"}, backend="pi")
    bks_mixed = {"discovery": create_backend("pi", model="fake", execution_input=disc_two),
                 "change_summary": create_backend("pi", model="fake", execution_input=pi_inp)}
    capped_sched = Schedule(rev, bks_mixed, dict(cfg), ReviewPlan(
        run_id=rev.run_id, subject=rev.subject, change=ReviewChange(diff, list(rev.files)), started=0.0,
        fanout_ceiling=2), System1Hooks(None, {}), win)
    env_sched = Schedule(rev, bks_mixed, dict(cfg), ReviewPlan(
        run_id=rev.run_id, subject=rev.subject, change=ReviewChange(diff, list(rev.files)), started=0.0,
        system1_env={"DAYDREAM_FANOUT_CONCURRENCY": "2"}), System1Hooks(None, {}), win)
    assert (default_sched._gate._ceiling, capped_sched._gate._ceiling, env_sched._gate._ceiling) == (  # noqa: SLF001
        sched_mod.FANOUT_CEILING, 2, 2)


async def _assert_discovery_and_single_lanes(repo: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    with _open_review(repo, tmp_path / "disc_state") as (rev, diff):
        sched = _make_schedule(rev, diff, [("f0.py",), ("f1.py",)])
        disc_bk = sched.backends["discovery"]
        gated, batched = _install_gate_recorders(monkeypatch, sched._gate)  # noqa: SLF001

        async def _enter_disc(slot: AbstractAsyncContextManager[None], aid: str, *_a: object, **_kw: object) -> None:
            async with slot:
                rev.close(aid)

        monkeypatch.setattr(sched, "_slot_dispatch", _enter_disc)
        await sched._round(rev.plan("discovery", [("f0.py",), ("f1.py",)]),  # noqa: SLF001
                           None, sched._budgets.local, {})  # noqa: SLF001
        assert (gated, batched) == (
            [(disc_bk, cap.SlotPriority.DISCOVERY)] * 2, [(disc_bk, 2, cap.SlotPriority.DISCOVERY)])

    with _open_review(repo, tmp_path / "single_state") as (rev, diff):
        sched = _make_schedule(rev, diff, [("f0.py",)])
        disc_bk = sched.backends["discovery"]
        gated, batched = _install_gate_recorders(monkeypatch, sched._gate)  # noqa: SLF001
        retries: list[tuple[str, bool]] = []

        async def _cap_then_ok(slot: AbstractAsyncContextManager[None], aid: str, dispatch: DispatchSpec,
                               **_kw: object) -> None:
            async with slot:
                if dispatch.supply:
                    rev.open(aid, budget=dispatch.parent, reserves={}, incremental=False)[0].fail(
                        HostToolFatal("cap", code="native_capacity", preacceptance=True))
                else:
                    retries.append((rev.attempts[aid].kind, dispatch.supply))
                    _decide(rev, "f0.py", aid)
                rev.close(aid)

        monkeypatch.setattr(sched, "_slot_dispatch", _cap_then_ok)
        await sched._investigate_single()  # noqa: SLF001
        assert (gated, batched, retries) == (
            [(disc_bk, cap.SlotPriority.DISCOVERY)] * 2, [], [("discovery", False)])
    await _assert_single_capacity_retry_with_early_claim(repo, tmp_path, monkeypatch)
    await _assert_enrichment_default_lane(repo, tmp_path, monkeypatch)


async def _assert_single_capacity_retry_with_early_claim(
    repo: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    for label, via_cont in (("direct", False), ("cont", True)):
        with _open_review(repo, tmp_path / f"single_early_{label}") as (rev, diff):
            sched = _make_schedule(rev, diff, [("f0.py",)])
            seen: list[tuple[str, bool, list[str]]] = []

            async def _claim_then_cap(slot: AbstractAsyncContextManager[None], aid: str, dispatch: DispatchSpec,
                                      *, _rev: Review = rev, _seen: list[tuple[str, bool, list[str]]] = seen,
                                      _cont: bool = via_cont, **_kw: object) -> None:
                async with slot:
                    if dispatch.supply:
                        b, _ = _rev.open(aid, budget=dispatch.parent, reserves={}, incremental=True)
                        b.state = Open()
                        b.admit("ad1", "review_admit", None)
                        b.call("ad1", "review_admit", {
                            "targets": [], "claims": [_claim("EarlyCap", "f0.py", _ref(_rev, "f0.py"))]})
                        if _cont:
                            cid = _rev.continue_attempt(aid, targets=["f0.py"])
                            _rev.open(cid, budget=dispatch.parent, reserves={}, incremental=False)[0].fail(
                                HostToolFatal("cap", code="native_capacity", preacceptance=False))
                            _rev.close(cid)
                            return
                        b.fail(HostToolFatal("cap", code="native_capacity", preacceptance=False))
                    else:
                        retained = cast("dict[str, Any]", _rev.context(aid)["retained_conclusions"])
                        _seen.append((_rev.attempts[aid].kind, dispatch.supply,
                                      [c["title"] for c in retained["claims"]]))
                        _decide(_rev, "f0.py", aid)
                    _rev.close(aid)

            monkeypatch.setattr(sched, "_slot_dispatch", _claim_then_cap)
            await sched._investigate_single()  # noqa: SLF001
            assert seen == [("follow_up", False, ["EarlyCap"])]
    await _assert_single_capacity_retry_decided(repo, tmp_path, monkeypatch)


async def _assert_single_capacity_retry_decided(
    repo: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    with _open_review(repo, tmp_path / "single_decided") as (rev, diff):
        sched = _make_schedule(rev, diff, [("f0.py", "f1.py")])
        seen: list[tuple[str, bool, tuple[str, ...], bool]] = []

        async def _decide_then_cap(slot: AbstractAsyncContextManager[None], aid: str, dispatch: DispatchSpec,
                                   **_kw: object) -> None:
            async with slot:
                if dispatch.supply:
                    b, _ = rev.open(aid, budget=dispatch.parent, reserves={}, incremental=True)
                    b.state = Open()
                    b.admit("ad1", "review_admit", None)
                    b.call("ad1", "review_admit", {"targets": [
                        {"target_id": "f0.py", "status": "reviewed", "reason": "", "evidence_refs": []}],
                        "claims": []})
                    b.fail(HostToolFatal("cap", code="native_capacity", preacceptance=False))
                else:
                    att = rev.attempts[aid]
                    seen.append((att.kind, dispatch.supply, att.targets, "retained_conclusions" in rev.context(aid)))
                    _decide(rev, "f1.py", aid)
                rev.close(aid)

        monkeypatch.setattr(sched, "_slot_dispatch", _decide_then_cap)
        await sched._investigate_single()  # noqa: SLF001
        assert seen == [("follow_up", False, ("f1.py",), False)]


async def _assert_one_slot_discovery_keeps_cross_serial(
    repo: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    with _open_review(repo, tmp_path / "one_slot_state") as (review, diff_path):
        # A discovery backend limited to one invocation cannot share the gate, so cross_assignment follows local
        # work even though its own backend could run two beside it.
        sched = _make_schedule(review, diff_path, [("f0.py", "f1.py"), ("f2.py", "f3.py")],
                               cross_backend=create_backend("claude", model="fake-cross"))
        discovery, order = sched.backends["discovery"], list[str]()
        monkeypatch.setattr(discovery, "capabilities", replace(discovery.capabilities, fanout_concurrency=1))

        async def _mark(name: str) -> None:
            order.append(name)

        for name in ("_local", "_dispatch_cross", "_round"):
            monkeypatch.setattr(sched, name, lambda *_a, _n=name, **_k: _mark(_n))
        await sched._investigate_decomposed([["f0.py", "f1.py"], ["f2.py", "f3.py"]], None)  # noqa: SLF001
        assert order == ["_local", "_dispatch_cross"]


async def test_recovery_and_cross_lanes(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Recovery routes via discovery and skips retried solo cap stops; cross_assignment takes the CROSS lane, after
    local work when discovery has a single slot."""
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
        rounds = list[tuple[tuple[str, ...], bool]]()
        gated, _ = _install_gate_recorders(monkeypatch, sched._gate)  # noqa: SLF001

        async def _step(slot: AbstractAsyncContextManager[None], aid: str, dispatch: DispatchSpec,
                        **_kw: object) -> None:
            async with slot:
                rounds.append((tids := review.attempts[aid].targets, dispatch.supply))
                if tids:
                    _decide(review, tids[0], aid)
                    review.attempts[aid].progress = 1
                    (dispatch.budget or dispatch.parent).charge()
                review.close(aid)

        monkeypatch.setattr(sched, "_slot_dispatch", _step)
        await sched._run_recovery(None)  # noqa: SLF001
        rec_gated = list(gated)
        _decide(review, "f0.py", "manual")
        not_unfin = not review.unfinished()
        review.host_stop("follow_up", led.stop(ReasonCode.INTERRUPTION))
        await sched._dispatch_cross([("f0.py",), ("f1.py",)])  # noqa: SLF001
        assert (bool(rec_gated),
                all(bk is sched.backends["discovery"] and p == cap.SlotPriority.DISCOVERY for bk, p in rec_gated),
                gated[len(rec_gated):] == [(sched.backends["cross_assignment"], cap.SlotPriority.CROSS)],
                all(sup and len(t) <= BATCH_MAX_FILES and "f0.py" not in t for t, sup in rounds),
                not_unfin, review.unfinished()) == (True, True, True, True, True, True)
    await _assert_one_slot_discovery_keeps_cross_serial(tmp_path / "rec_skip", tmp_path, monkeypatch)
    await _assert_discovery_and_single_lanes(tmp_path / "rec_skip", tmp_path, monkeypatch)


async def test_recovery_host_stop_on_exhausted_investigation_budget(tmp_path: Path) -> None:
    """Recovery records a follow_up HostStop when investigation budget runs out."""
    with _temp_review(tmp_path, "rec_stop", ["x0.py", "x1.py"]) as (rev, diff):
        sched = _make_schedule(rev, diff, [("x0.py",), ("x1.py",)], tool_calls=4)
        sched._budgets.investigation.charge()  # noqa: SLF001
        await sched._run_recovery(None)  # noqa: SLF001
        assert [(e.kind, e.stop.code) for e in rev.log if isinstance(e, crm.HostStop)] == [
            ("follow_up", ReasonCode.HOST_TOOL_BUDGET_EXHAUSTION)]


async def test_dispatch_cross_expired_ledger_refuses_without_planning(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, fake_clock: FakeClock,
) -> None:
    """_dispatch_cross records a HostStop without planning when the ledger expires during its gate."""
    with _temp_review(tmp_path, "cross_exp", ["x0.py", "x1.py"]) as (rev, diff):
        sched = _make_schedule(rev, diff, [("x0.py",), ("x1.py",)])
        planned, orig_plan = list[str](), rev.plan

        def _spy_plan(kind: crm.AttemptKind, groups: Sequence[Sequence[str]] = ((),)) -> list[str]:
            planned.append(kind)
            return orig_plan(kind, groups)

        async def _advancing_gate(*_a: object, **_kw: object) -> bool:
            fake_clock.advance(120.0)
            return False

        monkeypatch.setattr(rev, "plan", _spy_plan)
        monkeypatch.setattr(sched.system1, "cross_gate", _advancing_gate)
        await sched._dispatch_cross([("x0.py",), ("x1.py",)])  # noqa: SLF001
        stops = [(e.kind, e.stop.code, e.stop.owner, e.stop.bound) for e in rev.log if isinstance(e, crm.HostStop)]
        assert (planned, stops) == (
            [], [("cross_assignment", ReasonCode.HOST_WALL_BUDGET_EXHAUSTION, "committed:investigation", "committed")])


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

        ctx = streaming.PumpContext(review, [["a.py"]], System1Hooks(None, {}), {}, cap.PriorityLimiter(2),
                                    create_backend("claude", model="fake"),
                                    BudgetLedger("c", limit=8, deadline=clock.monotonic() + 30.0), {}, has_fast=False)
        with anyio.fail_after(3.0), pytest.raises(UnsupportedHostedPolicy, match="bad model"):
            await streaming.run_streaming_stage(
                review, streaming.StreamingChallengePump(ctx, None, _bad), lambda: _block("inv"))
        with anyio.fail_after(3.0), pytest.raises(UnsupportedHostedPolicy, match="bad model"):
            await streaming.run_concurrently(lambda: _block("loc"), _bad)
    seed_feature_branch(repo := tmp_path / "solo_cap",
                        base={f"m{i}.py": f"v={i}\n" for i in range(4)} | {"z.py": "z=1\n"},
                        feature={f"m{i}.py": f"v={i + 1}\n" for i in range(4)} | {"z.py": "z=2\n"})
    calls: list[bool] = []

    def _cap_once(b: HostToolBinding, w: dict[str, Any], _: int) -> dict[str, Any]:
        if tuple(t["target_id"] for t in w["targets"]) == ("z.py",):
            calls.append(supplied := "Supplied target," in reviewer.calls[-1]["prompt"])
            if supplied:
                raise b.fail(HostToolFatal("overflow", code="native_capacity", preacceptance=True))
        return w

    reviewer = Reviewer(hooks={"discovery": _cap_once, "follow_up": _cap_once})
    install(monkeypatch, reviewer)
    s_ok = sealed_of(await run_committed_review(request_for(repo, profile=_profile(60))))
    assert (cancelled, s_ok["terminal_result"]["analysis_state"], calls) == (
        {"inv": True, "loc": True}, "complete", [True, False])


async def test_open_attempts_and_pump_min_work_calls(
    pump_repo: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """follow_up_groups ignores open attempts; pool enforces MIN_WORK_CALLS and reaches full 5-slot concurrency."""
    files = ["a.py", "b.py", "c.py", "d.py", "e.py"]
    with _open_review(pump_repo, tmp_path / "open_pump") as (review, _):
        (a_prog, a_cap), unsup = review.plan("discovery", [["a.py"], ["b.py"]]), set[str]()
        led = BudgetLedger("loc", limit=20, deadline=clock.monotonic() + 60.0)
        review.open(a_prog, budget=led, reserves=None, incremental=True)
        review.open(a_cap, budget=led, reserves=None, incremental=False)
        review.attempts[a_prog].progress = 1
        review.attempts[a_cap].bound().state = Failed(HostToolFatal("cap", code="native_capacity"))
        g0 = cap.follow_up_groups(review, System1Hooks(None, {}), unsup)
        review.close(a_prog)
        g1 = cap.follow_up_groups(review, System1Hooks(None, {}), unsup)
        review.close(a_cap)
        g2 = cap.follow_up_groups(review, System1Hooks(None, {}), unsup)

        await _admit_pump_claims(review, files[:3])
        allocs, target_n, ready, hold, bk = (
            list[int | None](), [2], [anyio.Event()], [anyio.Event()], create_backend("claude", model="fake"))

        async def _dispatch(slot: AbstractAsyncContextManager[None], _aid: str, spec: DispatchSpec, _tok: str) -> None:
            allocs.append(None if spec.budget is None else spec.budget.limit)
            async with slot:
                if len(allocs) == target_n[0]:
                    ready[0].set()
                await hold[0].wait()

        gated, _ = _install_gate_recorders(monkeypatch, pump_gate := cap.PriorityLimiter(4))
        ctx = streaming.PumpContext(review, [(f,) for f in files[:3]], System1Hooks(None, {}), {},
                                    pump_gate, bk, BudgetLedger("ch", limit=5, deadline=clock.monotonic() + 30.0),
                                    {}, has_fast=False)
        pump = streaming.StreamingChallengePump(ctx, None, _dispatch)

        async def _stop_after_wave(abort: streaming.StreamingChallengePump | None = None) -> None:
            with anyio.fail_after(3.0):
                await ready[0].wait()
            if abort is not None:
                abort.stop()
            hold[0].set()

        await streaming.run_streaming_stage(review, pump, lambda: _stop_after_wave(pump))
        assert (g0, g1, g2, sorted(a for a in allocs if a is not None), len(pump.attempted), [p for _, p in gated]) == (
            [], [(["a.py"], True)], [(["b.py"], False)], [12, 12], 2,
            [cap.SlotPriority.STREAM_FLOOR, cap.SlotPriority.STREAM_CHALLENGE])

    with _open_review(pump_repo, tmp_path / "tight_pool") as (tight_rev, _):
        await _admit_pump_claims(tight_rev, files)
        allocs[:], target_n[0], ready[0], hold[0] = [], 5, anyio.Event(), anyio.Event()
        tight_ctx = streaming.PumpContext(
            tight_rev, [(f,) for f in files], System1Hooks(None, {}), {}, cap.PriorityLimiter(5), bk,
            BudgetLedger("committed:challenge", limit=40, deadline=clock.monotonic() + 60.0), {}, has_fast=False)
        await streaming.run_streaming_stage(tight_rev, streaming.StreamingChallengePump(tight_ctx, None, _dispatch),
                                            _stop_after_wave)
        assert allocs == [12] * 5


async def test_challenge_loop_retriages_revised_claims(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Schedule._challenge invokes incremental challenge_triage again when rev 1 creates revision 2."""
    with _temp_review(tmp_path, "retriage", ["m0.py", "m1.py"]) as (review, diff):
        await _admit_discovery(review, ["m1.py"], [_claim("Bug 1", "m1.py", _ref(review, "m1.py"))])
        uid1, triage_revs, rounds = next(iter(review.claims)), list[int](), [0]

        async def _track_triage(rev: Review, *_args: object) -> None:
            triage_revs.extend(c.revision for c in rev.pending())

        async def _fake_dispatch(slot: AbstractAsyncContextManager[None], aid: str, *_args: object) -> None:
            async with slot:
                rounds[0] += 1
                upd: dict[str, object] = {"revision": 2} if rounds[0] == 1 else {"disposition": "confirmed"}
                review.claims[uid1] = review.claims[uid1].model_copy(update=upd)
                review.close(aid)
                review.finish(aid, None, settled=True, allocation=None)

        sched = _make_schedule(review, diff, [("m0.py",), ("m1.py",)], tool_calls=20)
        monkeypatch.setattr(sched.system1, "challenge_triage", _track_triage)
        monkeypatch.setattr(sched, "_dispatch_challenge", _fake_dispatch)
        await sched._challenge(None)  # noqa: SLF001
        assert triage_revs == [1, 2]


@pytest.fixture(scope="module")
def pump_repo(tmp_path_factory: pytest.TempPathFactory) -> Path:
    files = ["a.py", "b.py", "c.py", "d.py", "e.py"]
    seed_feature_branch(repo := tmp_path_factory.mktemp("pump") / "repo",
                        base={n: f"v={i}\n" for i, n in enumerate(files)},
                        feature={n: f"v={i + 1}\n" for i, n in enumerate(files)})
    return repo


def _bounded_pump_context(
    review: Review, files: Sequence[str], *, limit: int = 40,
) -> tuple[cap.PriorityLimiter, Backend, streaming.PumpContext]:
    gate = cap.PriorityLimiter(4)
    backend = create_backend("claude", model="fake", execution_input=BackendExecutionInput.from_environment(
        {"DAYDREAM_FANOUT_CONCURRENCY": "2"}, backend="claude"))
    ctx = streaming.PumpContext(review, [(f,) for f in files], System1Hooks(None, {}), {}, gate, backend,
                                BudgetLedger("ch", limit=limit, deadline=clock.monotonic() + 60.0), {}, has_fast=False)
    return gate, backend, ctx


async def _admit_pump_claims(review: Review, files: Sequence[str]) -> None:
    await _admit_discovery(review, files, [
        _claim(t, f, _ref(review, f), desc=(c, tr, co))
        for (t, c, tr, co), f in zip(_DISTINCT[:len(files)], files, strict=True)])


async def _assert_exhausted_drain_exits(repo: Path, tmp_path: Path) -> None:
    files = ["a.py", "b.py"]
    with _open_review(repo, tmp_path / "exhausted_state") as (review, _):
        await _admit_pump_claims(review, files)
        _gate, _backend, ctx = _bounded_pump_context(review, files, limit=2)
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
            await streaming.run_streaming_stage(review, pump, _stop_and_release)
        assert (len(pump.dispatched), pump.in_flight) == (1, 0)


async def _drive_bounded_wave(
    pump: streaming.StreamingChallengePump, review: Review, monkeypatch: pytest.MonkeyPatch,
    events: tuple[anyio.Event, anyio.Event, anyio.Event, anyio.Event, anyio.Event],
) -> None:
    wave1_full, w1_rel, w1_done, w3_entered, rest_rel = events
    orig_open, orig_promote, budget_checks, promoted_ev = (
        pump._budget_open, pump.promote_to_final, [0], anyio.Event())  # noqa: SLF001

    def _count_open() -> bool:
        budget_checks[0] += 1
        return orig_open()

    def _track_promote(ledger: BudgetLedger | None = None) -> None:
        orig_promote(ledger)
        promoted_ev.set()

    monkeypatch.setattr(pump, "_budget_open", _count_open)
    monkeypatch.setattr(pump, "promote_to_final", _track_promote)

    async def _investigate() -> None:
        await wave1_full.wait()
        assert (pump.in_flight, len(pump.dispatched)) == (2, 2)
        checks_before = budget_checks[0]
        pump.notify()
        await anyio.lowlevel.checkpoint()
        assert (budget_checks[0], len(pump.dispatched)) == (checks_before + 1, 2)
        w1_rel.set()
        await w1_done.wait()
        await w3_entered.wait()
        assert pump.in_flight == 2

    async def _release_after_promote() -> None:
        await promoted_ev.wait()
        await anyio.lowlevel.checkpoint()
        rest_rel.set()

    with anyio.fail_after(5.0):
        async with anyio.create_task_group() as group:
            group.start_soon(streaming.run_streaming_stage, review, pump, _investigate)
            group.start_soon(_release_after_promote)


async def test_streaming_pump_bounds_workers_no_spin_and_drains_on_stop(
    pump_repo: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """StreamingChallengePump bounds active workers to gate.limit, never busy-spins, and drains after stop."""
    files = ["a.py", "b.py", "c.py", "d.py", "e.py"]
    with _open_review(pump_repo, tmp_path / "bound_state") as (review, _):
        await _admit_pump_claims(review, files)
        gate, backend, ctx = _bounded_pump_context(review, files)
        assert gate.limit(backend) == 2
        w1_done, w1_rel, rest_rel, wave1_full, w3_entered = (anyio.Event() for _ in range(5))
        active_peaks, entered = list[int](), [0]

        async def _dispatch(slot: AbstractAsyncContextManager[None], _aid: str, _spec: DispatchSpec, _tok: str) -> None:
            active_peaks.append(pump.in_flight)
            async with slot:
                entered[0] += 1
                if (idx := entered[0]) == 1:
                    await w1_rel.wait()
                    w1_done.set()
                else:
                    (wave1_full if idx == 2 else w3_entered).set()
                    await rest_rel.wait()

        pump = streaming.StreamingChallengePump(ctx, None, _dispatch)
        await _drive_bounded_wave(pump, review, monkeypatch, (wave1_full, w1_rel, w1_done, w3_entered, rest_rel))
        assert (max(active_peaks) <= 2, len(pump.dispatched), len(pump.attempted), pump.in_flight) == (
            True, 5, 5, 0)
    await _assert_exhausted_drain_exits(pump_repo, tmp_path)


async def _hold_two_slots(
    ctx: streaming.PumpContext, rel_disc: tuple[anyio.Event, anyio.Event], group: anyio.abc.TaskGroup,
) -> None:
    both_held, held = anyio.Event(), [0]

    async def _slot(rel: anyio.Event) -> None:
        async with ctx.gate.slot(ctx.backend):
            held[0] += 1
            if held[0] == 2:
                both_held.set()
            await rel.wait()

    for rel in rel_disc:
        group.start_soon(_slot, rel)
    await both_held.wait()


async def test_streaming_pump_does_not_stall_when_gate_full_at_admission(pump_repo: Path, tmp_path: Path) -> None:
    """Pump queues up to gate.limit workers when on_claims_admitted fires with all gate slots held by discovery."""
    files = ["a.py", "b.py", "c.py"]
    with _open_review(pump_repo, tmp_path / "gate_full_state") as (review, _):
        gate, _backend, ctx = _bounded_pump_context(review, files)
        queued_two, chal_entered_one, chal_one_rel, chal_done = (anyio.Event() for _ in range(4))
        rel_disc = (anyio.Event(), anyio.Event())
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

        async def _admit_while_gate_held() -> None:
            async with anyio.create_task_group() as disc_group:
                await _hold_two_slots(ctx, rel_disc, disc_group)
                await _admit_pump_claims(review, files)
                await queued_two.wait()
                assert (ctx.gate.active_count, pump.in_flight, entered_count[0]) == (2, 2, 0)
                rel_disc[0].set()
                await chal_entered_one.wait()
                assert (ctx.gate.active_count, entered_count[0]) == (2, 1)
                chal_one_rel.set()
                rel_disc[1].set()
            await chal_done.wait()

        pump = streaming.StreamingChallengePump(ctx, None, _dispatch)
        with anyio.fail_after(5.0):
            await streaming.run_streaming_stage(review, pump, _admit_while_gate_held)
        assert (len(pump.dispatched), len(pump.attempted), gate.active_count) == (3, 3, 0)


def _stop_fact(rev: Review, aid: str) -> tuple[object, object, object, bool]:
    rec = next(e for e in rev.log if isinstance(e, crm.AttemptRecord) and e.attempt_id == aid)
    return (rec.stop.code, rec.stop.owner, rec.stop.error, rec.settled) if rec.stop else (None, None, "err", False)


def _spy_rec[T](log: list[str], tag: str, *, ret: T) -> T:
    log.append(tag)
    return ret


async def _spy_aret[T](log: list[str], tag: str, ret: T) -> T:
    log.append(tag)
    return ret


async def _hold_bg(gate: cap.PriorityLimiter, bk: Backend, ev: anyio.Event, rel: anyio.Event | None = None,
                   prio: int = cap.SlotPriority.BACKGROUND) -> None:
    async with gate.slot(bk, priority=prio):
        ev.set()
        if rel is not None:
            await rel.wait()


async def _assert_preslot_skip(rev: Review, sched: Schedule, mp: pytest.MonkeyPatch, fc: FakeClock) -> None:
    sched._gate, bk = (gate := cap.PriorityLimiter(2)), sched.backends["discovery"]  # noqa: SLF001
    gated, _ = _install_gate_recorders(mp, gate)
    a0, a1 = rev.plan("discovery", [("a.py",), ("b.py",)])
    exp_p, live_p = (BudgetLedger("l", deadline=clock.monotonic() + d, limit=10) for d in (10, 60))
    fc.advance(15.0)
    r1, r2, chal_in, a1_in = (anyio.Event() for _ in range(4))
    async def _fake_multi(aid: str, _d: DispatchSpec) -> None:
        if aid == a1:
            a1_in.set()
            await chal_in.wait()
    mp.setattr(sched, "_dispatch_multi", _fake_multi)
    with anyio.fail_after(3.0):
        async with anyio.create_task_group() as group:
            for rel in (r1, r2):
                group.start_soon(_hold_bg, gate, bk, held := anyio.Event(), rel)
                await held.wait()
            group.start_soon(_hold_bg, gate, bk, chal_in, None, cap.SlotPriority.CHALLENGE)
            while cap.SlotPriority.CHALLENGE not in _waiting_counts(gate):
                await anyio.lowlevel.checkpoint()
            group.start_soon(sched._run_batch, [a0, a1],  # noqa: SLF001
                             [cap.DispatchSpec(exp_p, {}), cap.DispatchSpec(live_p, {})], "discovery", bk, None)
            while a0 not in rev.closed_attempts:
                await anyio.lowlevel.checkpoint()
            r1.set()
            await a1_in.wait()
            r2.set()
    assert ([p for _, p in gated].count(cap.SlotPriority.DISCOVERY), chal_in.is_set(), _waiting_counts(gate),
            exp_p.stopped, _stop_fact(rev, a0)) == (1, True, {}, None, (_W, "committed:discovery", None, False))


async def test_preslot_skip_and_mid_await_expired_dispatch_guards(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, fake_clock: FakeClock, recorder: EvidenceRecorder) -> None:
    with _temp_review(tmp_path, "guards_ab", ["a.py", "b.py"]) as (rev, diff):
        sched, mp = _make_schedule(rev, diff, [("a.py",), ("b.py",)]), monkeypatch
        await _assert_preslot_skip(rev, sched, mp, fake_clock)
        sched._gate, bk = (gate := cap.PriorityLimiter(1)), sched.backends["discovery"]  # noqa: SLF001
        aid, cross_id = rev.plan("discovery", [("a.py",)])[0], rev.plan("cross_assignment", [()])[0]
        parent, cross_p = (BudgetLedger("l", deadline=clock.monotonic() + d, limit=10) for d in (10.0, 25.0))
        events, results = list[str](), list[bool]()
        for mod, name in ((sched_mod, "maybe_fork"), (attempt_dispatch, "phase_scope")):
            mp.setattr(mod, name, lambda *_a, _t=name, **_k: _spy_rec(events, _t, ret=nullcontext()))
        for obj, attr, ret in ((sched, "_try_one_shot", False),
                               (sched, "_first_message", ("", "")), (bk, "execute", None)):
            mp.setattr(obj, attr, lambda *_a, _t=attr, _r=ret, **_kw: _spy_aret(events, _t, _r))
        focused, cross_in = anyio.Event(), anyio.Event()
        async def _call_slot() -> None:
            slot = gate.slot(bk, priority=cap.SlotPriority.DISCOVERY)
            results.append(await sched._slot_dispatch(slot, aid, cap.DispatchSpec(parent, {}),  # noqa: SLF001
                                                    recorder=recorder, on_enter=lambda: events.append("on_enter")))
        async def _call_cross() -> None:
            slot = gate.slot(bk, priority=cap.SlotPriority.CROSS)
            results.append(await sched._slot_dispatch(slot, cross_id, cap.DispatchSpec(cross_p, {}, ready=focused),  # noqa: SLF001
                                                    recorder=recorder, on_enter=cross_in.set))
        with anyio.fail_after(3.0):
            async with anyio.create_task_group() as group:
                group.start_soon(_hold_bg, gate, bk, held := anyio.Event(), rel := anyio.Event())
                await held.wait()
                group.start_soon(_call_slot)
                while cap.SlotPriority.DISCOVERY not in _waiting_counts(gate):
                    await anyio.lowlevel.checkpoint()
                fake_clock.advance(15.0)
                rel.set()
            async with anyio.create_task_group() as group:
                group.start_soon(_call_cross)
                await cross_in.wait()
                fake_clock.advance(15.0)
                focused.set()
        ok_end = any(e.get("status") == "succeeded" for e in recorder.phase_event_summaries())
        assert (results, events, parent.stopped, cross_p.stopped, ok_end,
                _stop_fact(rev, aid), _stop_fact(rev, cross_id)) == (
            [False, False], ["on_enter"], None, None, False,
            (_W, "committed:discovery", None, False), (_W, "committed:cross_assignment", None, False))


async def test_post_escalation_continuation_refuses_in_dispatch_multi(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, fake_clock: FakeClock) -> None:
    with _temp_review(tmp_path, "post_esc", ["a.py"]) as (rev, diff):
        sched, mp, seen = _make_schedule(rev, diff, [("a.py",)]), monkeypatch, list[str]()
        sched.plan = replace(sched.plan, prepared=oneshot.PreparedAcceleration(
            one_shot=OneShotConfig(endpoint_url="https://x", model="m")))
        aid, parent = rev.plan("discovery", [("a.py",)])[0], BudgetLedger("x", limit=10, deadline=clock.monotonic() + 9)
        async def _fake_one_shot(_c: OneShotConfig, r: Review, a: Attempt, **_k: object) -> oneshot.OneShotOutcome:
            r.finish(a.attempt_id, None, settled=False, allocation=10, route="one_shot_escalated")
            fake_clock.advance(120.0)
            return oneshot.OneShotOutcome(
                settled=False, escalate=True, reason="need", stop=None, remaining_targets=a.targets)
        mp.setattr(sched.system1, "route", lambda _a, b: _spy_rec(seen, "route", ret=("discovery", b["discovery"])))
        mp.setattr(sched, "_announce", lambda a, *_a, **_k: _spy_rec(seen, f"ann:{a.attempt_id}", ret=False))
        mp.setattr(sched, "_first_message", lambda a, *_a, **_k: _spy_aret(seen, f"msg:{a.attempt_id}", ("i", "p")))
        mp.setattr(agent, "run_agent", lambda *_a, **_kw: _spy_aret(seen, "run_agent", None))
        mp.setattr(oneshot, "run_one_shot_attempt", _fake_one_shot)
        mp.setattr(sched._one_shot, "get", lambda: None)  # noqa: SLF001
        res = await sched._slot_dispatch(sched._gate.slot(sched.backends["discovery"]), aid,  # noqa: SLF001
                                         cap.DispatchSpec(parent, {}))
        cont_id = rev.attempts[aid].superseded_by
        assert cont_id is not None
        assert rev.resolve_attempt(aid) == cont_id
        assert (res, seen, parent.stopped, cont_id in rev.closed_attempts, rev.owners, _stop_fact(rev, cont_id)) == (
            True, [f"msg:{aid}", f"ann:{aid}"], None, True, {}, (_W, "committed:discovery", None, False))


async def test_continuous_pool_straggler_inline_revision_and_retry(
    pump_repo: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Revision 2 and retryable failures run and finish immediately behind a straggler."""
    files = ["a.py", "b.py", "c.py"]
    with _open_review(pump_repo, tmp_path / "straggler") as (review, diff):
        await _admit_pump_claims(review, files)
        u1, u2, u3 = list(review.claims)
        straggler_release, rev2_done, retry_done = anyio.Event(), anyio.Event(), anyio.Event()
        pairs, u3_tries = list[tuple[str, int]](), [0]

        async def _hook(_b: HostToolBinding, val: dict[str, Any], _: int) -> dict[str, Any]:
            c0 = val["verdicts"][0]
            pairs.append(pair := (c0["uid"], c0["revision"]))
            if pair[0] == u1:
                await straggler_release.wait()
            elif pair == (u2, 1):
                return {"verdicts": [{**c0, "verdict": "rejected", "grounds": "Revise."}],
                        "claims": [_claim("Rev 2", "b.py", _ref(review, "b.py"), uid=u2, rev=1)]}
            elif pair == (u2, 2):
                rev2_done.set()
            elif pair == (u3, 1):
                u3_tries[0] += 1
                if u3_tries[0] == 1:
                    raise RuntimeError("transient stop")
                retry_done.set()
            return val

        install(monkeypatch, Reviewer(hooks={"challenge": _hook}))
        sched = _make_schedule(review, diff, [(f,) for f in files], tool_calls=30)

        async def _drive() -> None:
            await rev2_done.wait()
            await retry_done.wait()
            assert not straggler_release.is_set()
            straggler_release.set()

        with anyio.fail_after(3.0):
            async with anyio.create_task_group() as tg:
                tg.start_soon(sched._challenge, None)  # noqa: SLF001
                tg.start_soon(_drive)
        assert (len(pairs), [review.claims[u].disposition for u in (u1, u2, u3)]) == (5, ["confirmed"] * 3)


async def test_final_pool_expiry_waits_for_active_and_emits_single_host_stop(
    pump_repo: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, fake_clock: FakeClock,
) -> None:
    """Final mode waits for active workers before declaring exhaustion and emits one HostStop at budget.expired()."""
    files = ["a.py", "b.py"]
    with _open_review(pump_repo, tmp_path / "exp_wait") as (rev, diff):
        await _admit_pump_claims(rev, files)
        entered, release = anyio.Event(), anyio.Event()

        async def _slow_chal(_b: HostToolBinding, val: dict[str, Any], _: int) -> dict[str, Any]:
            entered.set()
            await release.wait()
            return val

        install(monkeypatch, Reviewer(hooks={"challenge": _slow_chal}))
        sched = _make_schedule(rev, diff, [(f,) for f in files], tool_calls=2)
        sched._gate = cap.PriorityLimiter(1)  # noqa: SLF001

        async def _expire_while_active() -> None:
            await entered.wait()
            fake_clock.advance(120.0)
            await anyio.lowlevel.checkpoint()
            assert not any(isinstance(e, crm.HostStop) for e in rev.log)
            release.set()

        with anyio.fail_after(3.0):
            async with anyio.create_task_group() as tg:
                tg.start_soon(sched._challenge, None)  # noqa: SLF001
                tg.start_soon(_expire_while_active)
        stops = [(e.kind, e.stop.code) for e in rev.log if isinstance(e, crm.HostStop)]
        chal_attempts = [e for e in rev.log if isinstance(e, crm.AttemptRecord) and e.kind == "challenge"]
        assert (len(chal_attempts), stops) == (1, [("challenge", ReasonCode.HOST_WALL_BUDGET_EXHAUSTION)])


async def test_one_shot_prompt_size_gate(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Oversized one-shot prompts skip HTTP, cache context, preserve round tokens, and leave diagram unaffected."""
    repo, prof = tmp_path / "gate_repo", _profile()
    workers = {f"worker/job_{i}.py": f"def run_job_{i}(x: int) -> int:\n    return x + 1\n" for i in range(6)}
    seed_feature_branch(repo, base={**dict.fromkeys(LAYERED, "# placeholder\n"), **workers},
                        feature={**LAYERED, **{k: v.replace("x + 1", "x / 0") for k, v in workers.items()}})
    counts = dict.fromkeys(("files_with_all", "supplied_target_context", "preinlined_claim_blocks"), 0)

    def _spy(attr: str, *objs: object) -> None:
        orig = getattr(objs[0], attr)
        def _wrap(*args: object, **kwargs: object) -> object:
            counts[attr] += 1
            return orig(*args, **kwargs)
        for obj in objs:
            monkeypatch.setattr(obj, attr, _wrap)

    _spy("files_with_all", review_engine.Review)
    _spy("supplied_target_context", review_dispatch_prompt)
    _spy("preinlined_claim_blocks", review_dispatch_prompt, oneshot)
    def _claimed(path: str) -> bool:
        return path in {"worker/job_0.py", "api/handlers.py"}
    install(monkeypatch, Reviewer(claimed=_claimed, hooks={"diagram": lambda *_: GROUNDED}))
    await run_committed_review(request_for(repo, profile=prof, diagram=True, one_shot=None))
    base_counts, http_bodies = dict(counts), list[dict[str, Any]]()
    counts.update(dict.fromkeys(counts, 0))

    def _http(req: httpx.Request) -> httpx.Response:
        b = json.loads(req.content)
        if "coordinate_skeleton" in (msg := b["messages"][1]["content"]):
            http_bodies.append(b)
            return _oneshot_http_response(GROUNDED)
        is_chal, a = "verdicts" in b["response_format"]["json_schema"]["schema"]["properties"], assignment_of(msg)
        rows = ([{"uid": c["uid"], "revision": c["revision"], "verdict": "confirmed", "duplicate_of": None,
                  "grounds": "Ok.", "evidence_refs": []} for c in a["claims"]] if is_chal else
                [{"target_id": t, "status": "reviewed", "reason": "", "evidence_refs": []}
                 for t in a["work"]["targets"]["ids"]])
        return _oneshot_http_response({("verdicts" if is_chal else "targets"): rows,
                                       "claims": [], "need_more_context": None})

    def _cfg(limit: int | None) -> OneShotConfig:
        return OneShotConfig(endpoint_url="https://api.example.test/v1", model="deepseek/deepseek-v4.1-flash-1214",
                             max_prompt_bytes=limit, transport=httpx.MockTransport(_http))

    _install_diagram_routing(monkeypatch, reviewer := Reviewer(claimed=_claimed))
    sealed = sealed_of(await run_committed_review(request_for(repo, profile=prof, diagram=True, one_shot=_cfg(8_000))))
    gated_counts, disc_calls = dict(counts), [c for c in reviewer.calls if c["kind"] == "discovery"]
    gated_os = json.loads((repo / ".daydream/review-summary.json").read_text())["runtime_telemetry"]["one_shot"]
    install(monkeypatch, Reviewer())
    uncapped = sealed_of(await run_committed_review(request_for(repo, profile=prof, one_shot=_cfg(None))))
    assert (gated_counts == base_counts and all(v > 0 for v in base_counts.values()), len(http_bodies),
            "coordinate_skeleton" in http_bodies[0]["messages"][1]["content"], "one_shot" not in sealed["settings"],
            sealed["terminal_result"]["analysis_state"], sealed["diagram"]["kind"], len(disc_calls) >= 2,
            len({c["prompt"].split(" ", 1)[0] for c in disc_calls}),
            any(c["kind"] == "challenge" for c in reviewer.calls), gated_os,
            any(a["route"] == "one_shot_escalated" for a in sealed["attempts"]),
            uncapped["terminal_result"]["analysis_state"], uncapped["settings"]["one_shot"]["settled"] >= 2,
            uncapped["settings"]["one_shot"]["escalations"]) == (
        True, 1, True, True, "complete", "sequence", True, 1, True,
        {"attempts": None, "settled": None, "escalations": None, "by_reason": {}}, False, "complete", True, 0)


async def _hold_lane(
    dg: anyio.abc.TaskGroup, gate: cap.PriorityLimiter, bk: Backend, count: int, prio: cap.SlotPriority,
) -> list[anyio.Event]:
    rels = [anyio.Event() for _ in range(count)]
    for rel in rels:
        dg.start_soon(_hold_bg, gate, bk, h := anyio.Event(), rel, prio)
        await h.wait()
    return rels


async def _assert_narrow_cap_has_zero_floor(
    repo: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, caps: tuple[int, int, int | None],
) -> None:
    """When either challenge or discovery has cap < 4, STREAM_FLOOR gets 0 slots so discovery never starves."""
    gate_cap, chal_cap, disc_cap = caps
    with _open_review(repo, tmp_path / f"narrow_{gate_cap}_{chal_cap}_{disc_cap}") as (rev, diff):
        gate = cap.PriorityLimiter(gate_cap)
        chal_bk = create_backend("claude", model="fake", execution_input=BackendExecutionInput.from_environment(
            {"DAYDREAM_FANOUT_CONCURRENCY": str(chal_cap)}, backend="claude"))
        disc_bk = None if disc_cap is None else create_backend(
            "claude", model="fake-disc", execution_input=BackendExecutionInput.from_environment(
                {"DAYDREAM_FANOUT_CONCURRENCY": str(disc_cap)}, backend="claude"))
        files = ["a.py", "b.py"]
        ctx = streaming.PumpContext(rev, [(f,) for f in files], System1Hooks(None, {}), {},
                                    gate, chal_bk, BudgetLedger("ch", limit=40, deadline=clock.monotonic() + 60.0),
                                    {}, has_fast=False)
        gated, _ = _install_gate_recorders(monkeypatch, gate)
        bl_in, bl_rel, ch_in, ch_done = anyio.Event(), anyio.Event(), anyio.Event(), [0]
        holder_bk = disc_bk or chal_bk

        async def _dispatch(slot: AbstractAsyncContextManager[None], *_a: object) -> None:
            async with slot:
                ch_done[0] += 1
                if ch_done[0] == 2:
                    ch_in.set()

        async def _investigate() -> None:
            async with anyio.create_task_group() as dg:
                rels = await _hold_lane(dg, gate, holder_bk, 2, cap.SlotPriority.DISCOVERY)
                dg.start_soon(_hold_bg, gate, holder_bk, bl_in, bl_rel, cap.SlotPriority.DISCOVERY)
                while cap.SlotPriority.DISCOVERY not in _waiting_counts(gate):
                    await anyio.lowlevel.checkpoint()
                await _admit_pump_claims(rev, files)
                while _waiting_counts(gate).get(cap.SlotPriority.STREAM_CHALLENGE, 0) < 2:
                    await anyio.lowlevel.checkpoint()
                assert ch_done[0] == 0
                rels[0].set()
                await bl_in.wait()
                # Shared backend stays blocked until bl_rel frees a slot; distinct wide chal_bk is not poisoned.
                if disc_bk is None:
                    assert ch_done[0] == 0
                else:
                    await ch_in.wait()
                rels[1].set()
                bl_rel.set()
            await ch_in.wait()

        pump = streaming.StreamingChallengePump(ctx, None, _dispatch, discovery_backend=disc_bk)
        with anyio.fail_after(3.0):
            await streaming.run_streaming_stage(rev, pump, _investigate)
        sched = _make_schedule(rev, diff, [("a.py",)])
        assert ([p for _, p in gated if p != cap.SlotPriority.DISCOVERY],
                sched._new_challenge_pool(None, sched._budgets.ledger)._discovery_backend  # noqa: SLF001
                is sched.backends["discovery"]) == ([cap.SlotPriority.STREAM_CHALLENGE] * 2, True)


async def _drive_wide_floor_wave(
    rev: Review, gate: cap.PriorityLimiter, bk: Backend, evs: dict[str, anyio.Event],
    fl_active: list[int], entered: list[int],
) -> None:
    bl_count, bl_in = [0], anyio.Event()

    async def _backlog() -> None:
        async with gate.slot(bk, priority=cap.SlotPriority.DISCOVERY):
            bl_count[0] += 1
            if bl_count[0] == 1:
                bl_in.set()
            await evs["bl_rel"].wait()

    async with anyio.create_task_group() as dg:
        rels = await _hold_lane(dg, gate, bk, 8, cap.SlotPriority.DISCOVERY)
        for _ in range(6):
            dg.start_soon(_backlog)
        await _admit_pump_claims(rev, ["a.py", "b.py", "c.py", "d.py"])
        while (_waiting_counts(gate).get(cap.SlotPriority.STREAM_FLOOR, 0) < 2
               or _waiting_counts(gate).get(cap.SlotPriority.STREAM_CHALLENGE, 0) < 2):
            await anyio.lowlevel.checkpoint()
        dg.start_soon(_hold_bg, gate, bk, evs["cross_in"], evs["cross_rel"], cap.SlotPriority.CROSS)
        while cap.SlotPriority.CROSS not in _waiting_counts(gate):
            await anyio.lowlevel.checkpoint()
        rels[0].set()
        await evs["cross_in"].wait()
        assert (entered[0], bl_count[0]) == (0, 0)
        evs["cross_rel"].set()
        rels[1].set()
        await evs["two_fl_in"].wait()
        assert (fl_active[0], bl_count[0]) == (2, 0)
        rels[2].set()
        await bl_in.wait()
        assert entered[0] == 2
        evs["fl_rel"].set()
        await evs["two_fl_done"].wait()
        # Already-queued STREAM_CHALLENGE workers (c.py, d.py) promote to STREAM_FLOOR without new claims.
        while (fl_active[0] + _waiting_counts(gate).get(cap.SlotPriority.STREAM_FLOOR, 0)) < 2:
            await anyio.lowlevel.checkpoint()
        rels[3].set()
        rels[4].set()
        await evs["two_prom_in"].wait()
        assert (fl_active[0], bl_count[0]) == (2, 1)
        for ev in (evs["prom_rel"], evs["bl_rel"], *rels[5:]):
            ev.set()


async def test_stream_floor_concurrency_cross_precedence_and_narrow_cap(
    pump_repo: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """STREAM_FLOOR lets min(2, cap // 4) challenges run during discovery backlog without starving CROSS."""
    with _open_review(pump_repo, tmp_path / "wide_floor") as (rev, _):
        gate, bk = cap.PriorityLimiter(8), create_backend("claude", model="fake")
        gated, _ = _install_gate_recorders(monkeypatch, gate)
        ctx = streaming.PumpContext(rev, [(f"{c}.py",) for c in "abcd"], System1Hooks(None, {}), {}, gate, bk,
                                    BudgetLedger("ch", limit=40, deadline=clock.monotonic() + 60.0), {}, has_fast=False)
        evs = {n: anyio.Event() for n in (
            "cross_in", "cross_rel", "two_fl_in", "fl_rel", "two_fl_done", "two_prom_in", "prom_rel", "bl_rel")}
        fl_active, fl_done, entered = [0], [0], [0]

        async def _dispatch(slot: AbstractAsyncContextManager[None], *_a: object) -> None:
            async with slot:
                entered[0] += 1
                fl_active[0] += 1
                if fl_active[0] == 2:
                    evs["two_fl_in" if fl_done[0] == 0 else "two_prom_in"].set()
                await evs["fl_rel" if fl_done[0] == 0 and entered[0] <= 2 else "prom_rel"].wait()
                fl_active[0] -= 1
                fl_done[0] += 1
                if fl_done[0] == 2:
                    evs["two_fl_done"].set()

        with anyio.fail_after(3.0):
            await streaming.run_streaming_stage(rev, streaming.StreamingChallengePump(ctx, None, _dispatch),
                lambda: _drive_wide_floor_wave(rev, gate, bk, evs, fl_active, entered))
        assert ([p for _, p in gated if p == cap.SlotPriority.STREAM_FLOOR], gate.active_count,
                _waiting_counts(gate)) == ([cap.SlotPriority.STREAM_FLOOR] * 4, 0, {})
    await _assert_narrow_cap_has_zero_floor(pump_repo, tmp_path, monkeypatch, (4, 2, None))
    await _assert_narrow_cap_has_zero_floor(pump_repo, tmp_path, monkeypatch, (8, 8, 2))
    for concurrent_promote in (False, True):
        await _assert_promotable_waiter_external_cancel(
            pump_repo, tmp_path, monkeypatch, concurrent_promote=concurrent_promote)
    await _assert_lease_cancel_wakes_queued()


async def _assert_lease_cancel_wakes_queued() -> None:
    gate, bk = cap.PriorityLimiter(1), create_backend("claude", model="fake")
    held, cancelled = gate.slot(bk), [False]
    async with held:
        queued = gate.slot(bk)

        async def _wait() -> None:
            try:
                async with queued:
                    pass
            except anyio.get_cancelled_exc_class():
                cancelled[0] = True

        with anyio.fail_after(2.0):
            async with anyio.create_task_group() as group:
                group.start_soon(_wait)
                while cap.SlotPriority.BACKGROUND not in _waiting_counts(gate):
                    await anyio.lowlevel.checkpoint()
                queued.cancel()
    assert (cancelled[0], gate.active_count, _waiting_counts(gate)) == (True, 0, {})


async def _assert_promotable_waiter_external_cancel(
    repo: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, *, concurrent_promote: bool,
) -> None:
    """External cancellation stops queued or just-promoted STREAM_CHALLENGE waiters with zero leaked counts."""
    with _open_review(repo, tmp_path / f"cancel_prom_{concurrent_promote}") as (rev, _):
        gate, bk = cap.PriorityLimiter(8), create_backend("claude", model="fake")
        ctx = streaming.PumpContext(rev, [(f"{c}.py",) for c in "abc"], System1Hooks(None, {}), {}, gate, bk,
                                    BudgetLedger("ch", limit=40, deadline=clock.monotonic() + 60.0), {},
                                    has_fast=False)
        entered, outer = [0], anyio.CancelScope()

        async def _dispatch(slot: AbstractAsyncContextManager[None], *_a: object) -> None:
            async with slot:
                entered[0] += 1

        pump = streaming.StreamingChallengePump(ctx, None, _dispatch)
        if concurrent_promote:
            orig_promote = pump._promote_queued  # noqa: SLF001

            def _promote_then_cancel() -> None:
                orig_promote()
                outer.cancel()

            monkeypatch.setattr(pump, "_promote_queued", _promote_then_cancel)

        async def _drive() -> None:
            async with anyio.create_task_group() as dg:
                rels = await _hold_lane(dg, gate, bk, 8, cap.SlotPriority.DISCOVERY)
                await _admit_pump_claims(rev, ["a.py", "b.py", "c.py"])
                while _waiting_counts(gate).get(cap.SlotPriority.STREAM_CHALLENGE, 0) < 1:
                    await anyio.lowlevel.checkpoint()
                if concurrent_promote:
                    rels[0].set()
                    await anyio.sleep_forever()
                else:
                    outer.cancel()

        with anyio.fail_after(3.0), outer:
            await streaming.run_streaming_stage(rev, pump, _drive)
        assert (outer.cancelled_caught, entered[0], pump.in_flight, pump._floor,  # noqa: SLF001
                pump._queued_stream, gate.active_count, _waiting_counts(gate)) == (  # noqa: SLF001
            True, 1 if concurrent_promote else 0, 0, set(), {}, 0, {})


async def test_one_shot_circuit_breaker_trips_per_kind_and_ignores_wall_stops(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, fake_clock: FakeClock,
) -> None:
    """3 per-call discovery timeouts trip discovery breaker once without affecting challenge or deadline_expired."""
    _seed_batches(repo := tmp_path / "breaker", [1, 1, 1, 1, 1])
    monkeypatch.setenv("DAYDREAM_FANOUT_CONCURRENCY", "1")
    http_kinds: list[str] = []

    def _timeout_discovery(req: httpx.Request) -> httpx.Response:
        body = json.loads(req.content)
        if "verdicts" not in body["response_format"]["json_schema"]["schema"]["properties"]:
            http_kinds.append("discovery")
            raise httpx.ReadTimeout("upstream stalled", request=req)
        http_kinds.append("challenge")
        claims = assignment_of(body["messages"][1]["content"])["claims"]
        return _oneshot_http_response({"verdicts": [
            {"uid": c["uid"], "revision": c["revision"], "verdict": "confirmed", "duplicate_of": None,
             "grounds": "Confirmed.", "evidence_refs": []} for c in claims], "claims": [], "need_more_context": None})

    cfg = OneShotConfig(endpoint_url="https://api.example.test/v1", model="fast-model",
                        transport=httpx.MockTransport(_timeout_discovery))
    install(monkeypatch, Reviewer(claimed=lambda p: p.endswith("_m00.py")))
    sealed = sealed_of(await run_committed_review(request_for(repo, profile=_profile(), one_shot=cfg)))
    breaker_events = [
        e for e in root_trajectory(repo)["extra"]["phase_events"] if e["event"] == "one_shot_circuit_open"]
    summary = json.loads((repo / ".daydream/review-summary.json").read_text())
    assert (sealed["terminal_result"]["analysis_state"], http_kinds.count("discovery"),
            http_kinds.count("challenge"), [e["metadata"] for e in breaker_events],
            summary["runtime_telemetry"]["one_shot"]) == (
        "complete", 3, 5, [{"kind": "discovery"}],
        {"attempts": 8, "settled": 5, "escalations": 3, "by_reason": {"timeout": 3}})

    with _temp_review(tmp_path, "wall_stop_breaker", ["w0.py", "w1.py", "w2.py"]) as (review, diff):
        wall_calls = 0

        def _wall_timeout(req: httpx.Request) -> httpx.Response:
            nonlocal wall_calls
            wall_calls += 1
            fake_clock.advance(200.0)
            raise httpx.ReadTimeout("wall expired", request=req)

        wall_cfg = OneShotConfig(endpoint_url="https://api.example.test/v1", model="fast-model", timeout_s=60.0,
                                 transport=httpx.MockTransport(_wall_timeout))
        sched = _make_schedule(review, diff, [("w0.py",), ("w1.py",), ("w2.py",)],
                               prepared=oneshot.PreparedAcceleration(one_shot=wall_cfg))
        for tid in ("w0.py", "w1.py", "w2.py"):
            (aid,) = review.plan("discovery", [(tid,)])
            ledger = BudgetLedger("committed:local", deadline=clock.monotonic() + 50.0, limit=10)
            assert await sched._try_one_shot(review.attempts[aid], DispatchSpec(ledger, {})) is True  # noqa: SLF001
        assert (wall_calls, sched._one_shot.allow_attempt("discovery"),  # noqa: SLF001
                cast("dict[str, Any]", sched.settings)["one_shot"]["escalations"]) == (3, True, 0)
        await sched._one_shot.aclose()  # noqa: SLF001


async def test_one_shot_circuit_rechecked_after_async_prompt_prep(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """If the breaker trips while prepare_one_shot_attempt awaits, _try_one_shot falls back with zero HTTP."""
    with _temp_review(tmp_path, "recheck_breaker", ["r0.py"]) as (review, diff):
        http_calls, preparing, tripped = [0], anyio.Event(), anyio.Event()
        cfg = OneShotConfig(endpoint_url="https://api.example.test/v1", model="fast-model",
                            transport=httpx.MockTransport(lambda _r: (http_calls.__setitem__(0, http_calls[0] + 1),
                                                                      _oneshot_http_response({}))[1]))
        sched = _make_schedule(review, diff, [("r0.py",)], prepared=oneshot.PreparedAcceleration(one_shot=cfg))
        (aid,) = review.plan("discovery", [("r0.py",)])
        review.attempts[aid].dispatch.framing_token = "tok-keep"
        orig_first = sched._first_message  # noqa: SLF001

        async def _paused_first(*args: object, **kwargs: object) -> tuple[str, str]:
            preparing.set()
            await tripped.wait()
            return await orig_first(*args, **kwargs)  # type: ignore[arg-type]

        monkeypatch.setattr(sched, "_first_message", _paused_first)
        ledger = BudgetLedger("committed:local", deadline=clock.monotonic() + 50.0, limit=10)
        result: list[bool] = []

        async def _run_try() -> None:
            result.append(await sched._try_one_shot(review.attempts[aid], DispatchSpec(ledger, {})))  # noqa: SLF001

        async def _trip_while_preparing() -> None:
            await preparing.wait()
            to = oneshot.OneShotOutcome(settled=False, escalate=True, reason="timeout", stop=None)
            for _ in range(3):
                sched._one_shot.record_outcome("discovery", to)  # noqa: SLF001
            tripped.set()

        with anyio.fail_after(3.0):
            async with anyio.create_task_group() as tg:
                tg.start_soon(_run_try)
                tg.start_soon(_trip_while_preparing)
        assert (result, http_calls[0], review.attempts[aid].dispatch.framing_token, review.log) == (
            [False], 0, "tok-keep", [])
        await sched._one_shot.aclose()  # noqa: SLF001


def _fast_sched(rev: Review, diff: Path, batches: list[tuple[str, ...]], fast: Sequence[str],
                calls: int = 24) -> Schedule:
    sched, fs = _make_schedule(rev, diff, batches, tool_calls=calls), set(fast)
    f_bk, p_bk = create_backend("claude", model="fast-m"), create_backend("claude", model="prim-m")
    sched.backends |= {"discovery": p_bk, "discovery_fast": f_bk, "challenge": p_bk,
                       "challenge_fast": f_bk, "cross_assignment": p_bk}
    triage = {t: TargetTriage(0.1 if t in fs else 3.0, "mechanical", 0.1, 0.1 if t in fs else 0.9) for t in rev.targets}
    chal = s1t.ChallengeTriagePlan({u: s1t.ClaimTriage(1, 0.0, 0.05) for u in fs}, search_max=0.15)
    sched.system1 = System1Hooks(None, hints=ReviewPrefetchHints(target_triages=triage), challenge=chal)
    return sched


async def test_fast_discovery_failover(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, fake_clock: FakeClock) -> None:
    """Pooled discovery_fast fails over, handles partial/full admit, wall expiry, and one_shot chain."""
    async def _run(name: str, files: Sequence[str], reads: int = 1, admit: int = 0,
                   cfg: tuple[Any, ...] = ()) -> tuple[Any, ...]:
        batches, calls, one_shot, on_fast = cfg or (None, 24, None, None)
        with _temp_review(tmp_path / name, name, files) as (rev, df):
            sched = _fast_sched(rev, df, batches or [tuple(files)], files[:1] if batches else files, calls)
            if one_shot is not None:
                sched.plan = replace(sched.plan, prepared=oneshot.PreparedAcceleration(one_shot=one_shot))
            def _disc(b: HostToolBinding, val: dict[str, Any], _i: int) -> dict[str, Any]:
                if rev_agent.calls[-1]["backend"] is sched.backends["discovery_fast"]:
                    _ = on_fast and on_fast()
                    for idx in range(reads):
                        b.admit(f"rd-{idx}", "read", None)
                    if admit:
                        rows = val["targets"][:admit]
                        b.admit("a1", "review_admit", {"targets": rows, "claims": []})
                        b.call("a1", "review_admit", {"targets": rows, "claims": []})
                    raise UnsubmittedTurn("prose only")
                return val
            install(monkeypatch, rev_agent := Reviewer(claimed=lambda _: False, hooks={"discovery": _disc}))
            async with (rec := make_recorder(tmp_path / f"rec_{name}")):
                await sched.run(rec)
            fc = [c for c in rev_agent.calls if c["backend"] is sched.backends["discovery_fast"]]
            pc = [c for c in rev_agent.calls if c["backend"] is sched.backends["discovery"]]
            return (fc, pc, rev, seal(rev, sched.settings, projection_valid=True, requested=frozenset(),
                    immutable_input=None), [e["event"] for e in read_trajectory(rec.path)["extra"]["phase_events"]])

    fc, pc, _, s1, evs = await _run("pool", ["a.py", "b.py"], 2, 0, ([("a.py",), ("b.py",)], 16, None, None))
    assert (len(fc), s1.terminal_result.analysis_state, s1.host_stops, "fast_tier_failover" in evs,
            any(a.route == "discovery_fast_escalated" for a in s1.attempts), s1.terminal_result.targets["reviewed"],
            any("a.py" in c["work"]["work"]["targets"]["ids"] for c in pc)) == (1, "complete", [], True, True, 2, True)
    files = [f"f{i:02d}.py" for i in range(18)]
    for cnt, exp_p, exp_st in ((10, 1, "complete"), (18, 0, "incomplete")):
        fc, pc, _, sx, evx = await _run(f"admit_{cnt}", files, 0, cnt)
        assert (len(fc), len(pc), sx.terminal_result.analysis_state, sx.terminal_result.targets["reviewed"],
                sx.host_stops, "fast_tier_failover" in evx,
                pc[0]["work"]["work"]["targets"]["ids"] if pc else files[10:]) == (
            1, exp_p, exp_st, 18, [], cnt == 10, files[10:])
    fc, pc, rev_e, _, _ = await _run("exp", ["a.py"], 0, 0, (None, 24, None, lambda: fake_clock.advance(125.0)))
    assert (len(fc), len(pc), rev_e.log[0].stop and rev_e.log[0].stop.code) == (
        1, 0, ReasonCode.HOST_WALL_BUDGET_EXHAUSTION)
    msg = {"index": 0, "finish_reason": "stop", "message": {"role": "assistant", "content": "{bad"}}
    os_cfg = OneShotConfig(endpoint_url="https://x/v1", model="os-m", provider="deepseek", api_key="k",
                           transport=httpx.MockTransport(lambda _r: httpx.Response(200, json={"choices": [msg]})))
    fc, pc, _, sd, _ = await _run("chain", ["a.py"], 1, 0, (None, 12, os_cfg, None))
    assert (len(fc), len(pc), sd.terminal_result.analysis_state, [a.route for a in sd.attempts],
            pc[0]["prompt"].split(" ", 1)[0] == fc[0]["prompt"].split(" ", 1)[0]) == (
        1, 1, "complete", ["one_shot_escalated", "discovery_fast_escalated", None], True)


async def test_challenge_fast_failover(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """challenge_fast failover restores uncapped limit/limit_owner and pooled reserve across budget paths."""
    async def _chal(case: str) -> None:
        with _temp_review(tmp_path / case, case, ["a.py"]) as (rev, df):
            await _admit_discovery(rev, ["a.py"], [_claim("Bug", "a.py", _ref(rev, "a.py"))])
            uid, sib, seen = next(iter(rev.claims)), list[int | None](), list[tuple[Any, ...]]()
            p_par = BudgetLedger("committed:challenge", deadline=clock.monotonic() + 120.0, limit=14, start_floor=1)
            ch_a, ch_b = p_par.carve_pool("committed:challenge", 2, minimum=3) or []
            sched = _fast_sched(rev, df, [("a.py",)], [uid], 40)
            def _hook(b: HostToolBinding, val: dict[str, Any], _i: int) -> dict[str, Any]:
                is_fast = rev_agent.calls[-1]["backend"] is sched.backends["challenge_fast"]
                seen.append((is_fast, b.budget.limit, b.budget.remaining_tool_calls, b.budget.limit_owner.owner))
                if case == "pool":
                    sib.append(ch_b.remaining_tool_calls)
                if is_fast:
                    b.admit("rd-0", "read", None)
                    raise UnsubmittedTurn("prose only")
                for idx in range(FAST_CHALLENGE_CALL_CAP + 2):
                    b.admit(f"p-{idx}", "read", None)
                return val
            install(monkeypatch, rev_agent := Reviewer(hooks={"challenge": _hook}))
            if case == "pool":
                monkeypatch.setattr(sched.system1, "fast_challenge_allocation", staticmethod(lambda _b, _f: 2))
                await sched._dispatch_multi(rev.plan("challenge", claims=[{uid: 1}])[0],  # noqa: SLF001
                                            cap.DispatchSpec(p_par, {}, budget=ch_a))
            else:
                await sched._challenge(None)  # noqa: SLF001
            ch_a.release()
            ch_b.release()
            assert (sib, seen, rev.claims[uid].disposition) == (
                ([12, 11], [(True, 2, 2, "committed:challenge"), (False, None, 11, "committed:challenge")], "confirmed")
                if case == "pool" else ([], [(True, FAST_CHALLENGE_CALL_CAP, FAST_CHALLENGE_CALL_CAP,
                                              "committed:challenge"), (False, None, 40, "committed")], "confirmed"))

    await _chal("chal")
    await _chal("pool")


async def test_fast_route_breaker_disables_sibling_routes_and_primary_seals_missing_output(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Threshold fast UnsubmittedTurn disables discovery_fast and challenge_fast; primary retries once cleanly."""
    def _s1_handler(req: httpx.Request) -> httpx.Response:
        body = json.loads(req.content)
        qkeys = set(body["questions"])
        search = 0.85 if body["state"].get("title") == "Full bug" else 0.05
        answers = {
            "non_behavioral": {"type": "noul", "noul": 0.1}, "cross_file_contract": {"type": "noul", "noul": 0.1},
            "risk_tier": {"type": "choice", "choice": "mechanical"}, "defect_risk": {"type": "score", "score": 0.1},
            "obviously_invalid": {"type": "noul", "noul": 0.05}, "needs_repo_search": {"type": "noul", "noul": search},
            "severity": {"type": "choice", "choice": "high"}, "cross_boundary_needed": {"type": "noul", "noul": 0.9},
            "coupled_boundary": {"type": "noul", "noul": 0.1}, "is_duplicate": {"type": "noul", "noul": 0.05},
            "prompt_injection_attempt": {"type": "noul", "noul": 0.01},
        }
        return httpx.Response(200, json={"model": "s1", "usage": {"input_tokens": 1, "output_tokens": 0},
                                         "answers": {k: answers[k] for k in qkeys}})

    files = ["a.py", "b.py", "c.py"]
    with _temp_review(tmp_path / "fast_brk", "fast_brk", files) as (rev, df):
        sched = _fast_sched(rev, df, [(f,) for f in files], files, calls=40)
        fast_bk = ScriptedBackend(events=[UnsubmittedTurn("prose")], model="fast-m", supports_host_tools=True,
                                  supports_review_instructions=True, fanout_concurrency=1)
        prim_chal_calls, sleeps = [0], list[str]()

        async def _prim_resp(_cwd: Path, prompt: str, *_args: object) -> list[Any]:
            work = assignment_of(prompt)
            if work["kind"] == "challenge":
                prim_chal_calls[0] += 1
                return [UnsubmittedTurn("prim prose")]
            tids = work["work"]["targets"]["ids"]
            claims = ([_claim("Fast bug", "c.py", _ref(rev, "c.py"), desc=("Fast.", "F().", "Crash.")),
                       _claim("Full bug", "c.py", _ref(rev, "c.py"), desc=("Full.", "G().", "Hang."))]
                      if tids == ["c.py"] else [])
            val = {"targets": [{"target_id": t, "status": "reviewed", "reason": "Ok.", "evidence_refs": []}
                               for t in tids], "claims": claims}
            binding = rev.attempts[work["work"]["attempt_id"]].bound()
            async with binding.attempt(HostToolEndpoint):
                binding.admit("sub-1", "structured_output", val, terminal=True)
                binding.submit("sub-1", val)
                binding.native_settled = True
            return [ResultEvent(structured_output=None, continuation=None)]

        prim_bk = ScriptedBackend(responder=_prim_resp, model="prim-m", supports_host_tools=True,
                                  supports_review_instructions=True, fanout_concurrency=1,
                                  retry_policy=RetryPolicy(attempts=3, base_delay_s=5.0, max_delay_s=10.0))
        sched.backends |= {"discovery": prim_bk, "discovery_fast": fast_bk, "challenge": prim_bk,
                           "challenge_fast": fast_bk, "cross_assignment": prim_bk}
        s1_client = System1Client(System1Config(client=ClientConfig(enabled=True, api_key="k")),
                                  transport=httpx.MockTransport(_s1_handler))
        sched.system1 = System1Hooks(
            s1_client, triages={t: TargetTriage(0.1, "mechanical", 0.1, 0.1) for t in files})
        sched._gate = cap.PriorityLimiter(1)  # noqa: SLF001
        monkeypatch.setattr(anyio, "sleep", lambda d: _spy_aret(sleeps, str(d), None))
        async with (rec := make_recorder(tmp_path / "rec_brk")):
            await sched.run(rec)
        events = read_trajectory(rec.path)["extra"]["phase_events"]
        disabled = [e for e in events if e["event"] == "fast_route_disabled"]
        sealed = seal(rev, sched.settings, projection_valid=True, requested=frozenset(), immutable_input=None)
        routes = [a.route for a in sealed.attempts]
        fast_uid = next(u for u, c in rev.claims.items() if c.title == "Fast bug")
        fast_chal_ok = (sched.system1.challenge is not None
                        and sched.system1.challenge.is_fast_challenge_group({fast_uid: 1}))
        assert (fast_chal_ok, [len(a.claims) for a in sealed.attempts if a.kind == "challenge"], fast_bk.call_count,
                prim_chal_calls[0], sleeps, any(e["event"] == "retry_backoff" for e in events), len(disabled),
                disabled[0]["metadata"], next(a.route for a in sealed.attempts if list(a.targets) == ["c.py"]),
                routes.count("discovery_fast_escalated"), "challenge_fast" in routes,
                None if sealed.terminal_result.cause is None else sealed.terminal_result.cause.code,
                ReasonCode.MISSING_OUTPUT.value in sealed.terminal_result.reason_codes) == (
            True, [2, 2], 2, 4, [], False, 1,
            {"route": "discovery_fast", "backend_type": "ScriptedBackend", "model": "fast-m",
             "threshold": FAST_MISSING_OUTPUT_THRESHOLD},
            "discovery", 2, False, ReasonCode.MISSING_OUTPUT, True)


async def test_single_batch_incremental_claim_overlaps_challenge_and_keeps_one_shot(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Single-batch discovery admits claims mid-flight to overlap challenge while keeping one-shot eligible."""
    seed_feature_branch(
        repo := tmp_path / "single_batch_stream",
        base={"a.py": "def f(x: int) -> int:\n    return x + 1\n",
              "b.py": "def g(x: int) -> int:\n    return x + 2\n"},
        feature={"a.py": "def f(x: int) -> int:\n    return x / 0\n",
                 "b.py": "def g(x: int) -> int:\n    return x + 3\n"},
    )
    chal_entered, seen = anyio.Event(), dict[str, bool]()

    async def disc_hook(b: HostToolBinding, val: dict[str, Any], _: int) -> dict[str, Any]:
        seen["disc_admit"] = "review_admit" in b.host_tools
        b.admit("admit-1", "review_admit", None)
        b.call("admit-1", "review_admit", {"targets": [], "claims": val["claims"]})
        with anyio.fail_after(5.0):
            await chal_entered.wait()
        return {"targets": val["targets"], "claims": []}

    def chal_hook(b: HostToolBinding, val: dict[str, Any], _: int) -> dict[str, Any]:
        seen["chal_admit"] = "review_admit" in b.host_tools
        chal_entered.set()
        return val

    reviewer = Reviewer(claimed=lambda p: p == "a.py", hooks={"discovery": disc_hook, "challenge": chal_hook})
    install(monkeypatch, reviewer)
    sealed = sealed_of(await run_committed_review(request_for(repo, profile=_profile(60))))
    dispatches = [e["metadata"] for e in root_trajectory(repo)["extra"]["phase_events"]
                  if e["event"] == "work_dispatch"]
    assert (seen, sealed["settings"]["assignment_policy"]["decomposed"],
            sealed["terminal_result"]["analysis_state"], len(sealed["findings"]),
            [(d["kind"], d["incremental_admission"]) for d in dispatches]) == (
        {"disc_admit": True, "chal_admit": False}, False, "complete", 1,
        [("discovery", True), ("challenge", False)])
    prompts = {c["kind"]: c["prompt"] for c in reviewer.calls}
    assert "Do not wait until all targets are checked" in prompts["discovery"]
    assert "Do not wait until all targets are checked" not in prompts["challenge"]

    seed_feature_branch(
        os_repo := tmp_path / "single_batch_oneshot",
        base={"a.py": "def f(x: int) -> int:\n    return x + 1\n"},
        feature={"a.py": "def f(x: int) -> int:\n    return x + 2\n"},
    )
    os_cfg = OneShotConfig(
        endpoint_url="https://x/v1", model="os-m", provider="deepseek", api_key="k",
        transport=httpx.MockTransport(lambda _r: _oneshot_http_response(
            {"targets": [{"target_id": "a.py", "status": "reviewed", "reason": "", "evidence_refs": []}],
             "claims": []})))
    os_sealed = sealed_of(await run_committed_review(request_for(os_repo, profile=_profile(60), one_shot=os_cfg)))
    os_dispatches = [e["metadata"] for e in root_trajectory(os_repo)["extra"]["phase_events"]
                     if e["event"] == "work_dispatch"]
    assert (os_sealed["terminal_result"]["analysis_state"],
            [(d["route"], d["incremental_admission"]) for d in os_dispatches]) == (
        "complete", [("one_shot", False)])

    _assert_retained_claim_continuations(tmp_path)


def _assert_retained_claim_continuations(tmp_path: Path) -> None:
    with _temp_review(tmp_path / "cont_claim", "cont_claim", ["a.py", "b.py"]) as (rev, _):
        (aid,) = rev.plan("discovery", [["a.py", "b.py"]])
        b, _ = rev.open(aid, budget=BudgetLedger("d", limit=10, deadline=clock.monotonic() + 30.0),
                        reserves=None, incremental=True)
        b.state = Open()
        b.admit("ad1", "review_admit", None)
        b.call("ad1", "review_admit", {"targets": [], "claims": [_claim("Early", "a.py", _ref(rev, "a.py"))]})
        cont_id = rev.continue_attempt(aid, targets=["a.py", "b.py"])
        retained = cast("dict[str, Any]", rev.context(cont_id)["retained_conclusions"])
        assert ([c["title"] for c in retained["claims"]],
                len(cast("list[dict[str, Any]]", rev.admitted(cont_id)["claims"]))) == (["Early"], 1)
        rev.open(cont_id, budget=BudgetLedger("d2", limit=10, deadline=clock.monotonic() + 30.0),
                 reserves=None, incremental=False)[0].fail(
            HostToolFatal("cap", code="native_capacity", preacceptance=True))
        rev.close(cont_id)
        assert (rev.attempts[cont_id].progress, rev.chain_progress(cont_id),
                cap.capacity_stopped(rev, cont_id)) == (0, 1, True)
        assert cap.follow_up_groups(
            rev, System1Hooks(None, {}), set(), attempt_ids=[cont_id]) == [(["a.py"], True), (["b.py"], True)]
        _assert_followup_and_challenge_continuations(rev)


def _assert_followup_and_challenge_continuations(rev: Review) -> None:
    (fu_id,) = rev.plan("follow_up", [["b.py"]])
    fb, _ = rev.open(fu_id, budget=BudgetLedger("f", limit=10, deadline=clock.monotonic() + 30.0),
                     reserves=None, incremental=True)
    fb.state = Open()
    fb.admit("ad2", "review_admit", None)
    fb.call("ad2", "review_admit", {"targets": [], "claims": [
        _claim("Follow", "b.py", _ref(rev, "b.py")),
        _claim("Third", "b.py", _ref(rev, "b.py"), desc=("Alt.", "Run.", "Crash."))]})
    fu_cont = rev.continue_attempt(fu_id, targets=["b.py"])
    fu_retained = cast("dict[str, Any]", rev.context(fu_cont)["retained_conclusions"])
    assert ([c["title"] for c in fu_retained["claims"]],
            [c["title"] for c in cast("list[dict[str, Any]]", rev.admitted(fu_cont)["claims"])]) == (
        ["Early", "Follow", "Third"], ["Follow", "Third"])
    rev.close(fu_cont)
    assert cap.capacity_stopped(rev, fu_cont) is False
    assert cap.follow_up_groups(rev, System1Hooks(None, {}), set(), attempt_ids=[fu_cont]) == [(["b.py"], True)]
    pending_uid = next(uid for uid, c in rev.claims.items() if c.title == "Early")
    follow_uid = next(uid for uid, c in rev.claims.items() if c.title == "Follow")
    third_uid = next(uid for uid, c in rev.claims.items() if c.title == "Third")
    (ch_id,) = rev.plan("challenge", claims=[{pending_uid: 1, follow_uid: 1, third_uid: 1}])
    cb, _ = rev.open(ch_id, budget=BudgetLedger("c", limit=10, deadline=clock.monotonic() + 30.0),
                     reserves=None, incremental=True)
    cb.state = Open()
    cb.admit("ad3", "review_admit", None)
    cb.call("ad3", "review_admit", {"verdicts": [
        {"uid": pending_uid, "revision": 1, "verdict": "unresolved", "grounds": "Need more.",
         "duplicate_of": None, "evidence_refs": [_ref(rev, "a.py")]},
        {"uid": follow_uid, "revision": 1, "verdict": "confirmed", "grounds": "Real bug.",
         "duplicate_of": None, "evidence_refs": [_ref(rev, "b.py")]}], "claims": []})
    ch_cont = rev.continue_attempt(ch_id, claims={pending_uid: 1, third_uid: 1})
    rev.close(ch_cont)
    assert rev.admitted(ch_cont)["verdicts"] == [follow_uid]
    assert (rev.attempts[ch_cont].progress, rev.chain_progress(ch_cont)) == (0, 1)
    assert cap.retryable_claims(rev, [ch_id]) == ({(third_uid, 1)}, set())
    lead = review_dispatch_prompt._dispatch_lead("challenge", incremental=True, one_shot=False)  # noqa: SLF001
    assert ", admit batches with review_admit" in lead
    assert "Do not wait until all targets are checked" not in lead

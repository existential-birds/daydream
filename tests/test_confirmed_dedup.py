"""Behavioral contracts for confirmed-set dedup, side-aware triage, and inline cross-assignment."""
from __future__ import annotations

import json
from typing import TYPE_CHECKING, Any, Literal

import httpx
import pytest

from daydream import clock, review_system1_hooks as hooks, system1 as s1, system1_triage as tri
from daydream.committed_review import CommittedReviewRequest, run_committed_review
from daydream.committed_review_model import HOST_DEDUP_ATTEMPT, Claim, ClaimPayload, ConfirmedVerdict, LineRange
from daydream.host_tools import HostToolEndpoint, HostToolRejected
from daydream.review_budget import BudgetLedger
from daydream.review_dispatch_prompt import compose_first_message
from daydream.review_engine import ClaimProvenance
from daydream.review_stage_inputs import BATCH_MAX_BYTES
from daydream.run_spec import ModelChoice, RunSpec
from tests.harness.git_helpers import git, seed_feature_branch
from tests.harness.review_agent import Reviewer, install, lookup
from tests.harness.review_helpers import open_review as _open_review, review_from_repo as _review_from_repo
from tests.harness.system1 import GUARD_OK as _GUARD_OK, s1_client as _s1_client

if TYPE_CHECKING:
    from pathlib import Path

    from daydream.committed_review_model import Settings
    from daydream.host_tools import HostToolBinding
    from daydream.review_engine import Review
def _add_confirmed(  # noqa: PLR0913 -- explicit test fixture claim fields
    review: Review, idx: int, *, file: str = 'a.py', line: int | None = 2,
    severity: Literal['high', 'medium', 'low'] = 'high', claim: str = 'Division by zero fails.',
    trigger: str = 'Call f(0).', consequence: str = 'Crash.', attempt_id: str = 'attempt:10',
    side: Literal['old', 'new', 'diff'] = 'new', start: int = 1, end: int = 3, rule_id: str | None = None,) -> str:
    uid = f'{review.run_id}:claim:{idx}'
    base_ref = review.targets[file].source_options[0]
    ref = base_ref.model_copy(update={'side': side, 'source_range': LineRange(start=start, end=end)})
    payload = ClaimPayload(file=file, line=line, severity=severity, claim=claim, trigger=trigger, \
     consequence=consequence, grounds='Diff.', evidence_refs=[ref], rule_id=rule_id)
    verdict = ConfirmedVerdict(uid=uid, revision=1, grounds='Verified.', attempt_id=attempt_id, evidence_refs=[ref])
    review.claims[uid] = Claim(uid=uid, item_uid=f'{review.run_id}:item:{idx}', id=idx, revision=1, \
     title=f'Bug {idx}', payload=payload, disposition='confirmed', attempt_id='attempt:1', revised_by='attempt:1', \
     verdicts=[verdict])
    return uid
async def _assert_admission_invariants(review: Review, ledger: BudgetLedger, dup_uid: str, keeper_uid: str) -> None:
    prov = ClaimProvenance()
    revised = review.claims[dup_uid].model_copy(update={'revision': 2, 'disposition': 'unresolved'})
    assert prov.candidate(review.claims[dup_uid], survived=False)['subsumed_by'] == [keeper_uid]
    assert prov.candidate(revised, survived=False)['subsumed_by'] == []
    review.mark_confirmed_duplicate(keeper_uid, duplicate_of=keeper_uid, grounds='self')
    review.mark_confirmed_duplicate(keeper_uid, duplicate_of=dup_uid, grounds='non-confirmed keeper')
    assert review.claims[keeper_uid].disposition == 'confirmed'
    with pytest.raises(ValueError, match='undecided targets'):
        review.plan('discovery', [('a.py', 'a.py')])
    d_id, = review.plan('discovery', [('a.py',)])
    with pytest.raises(ValueError, match='continuation takes only'):
        review.continue_attempt(d_id, ['a.py', 'a.py'])
    review.close(d_id)
    ch_id, = review.plan('challenge', claims=[{}])
    b, _ = review.open(ch_id, budget=ledger, reserves={}, incremental=False)
    async with b.attempt(HostToolEndpoint):
        payload = {'verdicts': [{'uid': keeper_uid, 'revision': 1, 'verdict': 'confirmed', 'duplicate_of': None, \
         'grounds': 'Duplicate judge.', 'evidence_refs': []}], 'claims': []}
        b.admit('v1', 'structured_output', payload, terminal=True)
        with pytest.raises(HostToolRejected, match='no longer unresolved'):
            b.submit('v1', payload)
    review.close(ch_id)
async def test_confirmed_dedup_text_guards_and_admission_invariants(tmp_path: Path) -> None:
    pad = '    # pad\n    # pad2\n    # pad3\n'
    with _open_review(tmp_path, 'dedup', {'a.py': f'def f(x: int) -> int:\n    return x + 1\n{pad}'}, {'a.py': \
     f'def f(x: int) -> int:\n    return x / 0\n{pad}'}) as review:
        c1 = _add_confirmed(review, 1, severity='medium', attempt_id='attempt:10')
        c2 = _add_confirmed(review, 2, severity='high', attempt_id='attempt:11', claim='Division   by zero fails.')
        c3 = _add_confirmed(review, 3, severity='low', attempt_id='attempt:11')
        c4 = _add_confirmed(review, 4, attempt_id='attempt:12', side='old')
        c5 = _add_confirmed(review, 5, attempt_id='attempt:13', rule_id='no-div0')
        c6 = _add_confirmed(review, 6, attempt_id='attempt:14', line=5, start=4, end=5)
        c7 = _add_confirmed(review, 7, attempt_id='attempt:15', claim='Null pointer dereference on config.', \
         trigger='Missing cfg.', consequence='AttributeError.')
        auth: dict[str, Any] = {'claim': 'Missing auth check on route.', 'trigger': 'Guest call.', \
         'consequence': 'Leak.'}
        c8 = _add_confirmed(review, 8, line=None, attempt_id='attempt:16', start=1, end=3, **auth)
        c9 = _add_confirmed(review, 9, line=None, attempt_id='attempt:17', start=2, end=4, **auth)
        c10 = _add_confirmed(review, 10, line=None, attempt_id='attempt:18', side='old', start=1, end=3, **auth)
        distinct = [('Incorrect validation.', 'Empty username passed.', 'Bypasses login check.'), \
         ('Incorrect validation.', 'Negative amount passed.', 'Credits balance infinitely.'), \
         ('Boundary check uses <= instead of <.', 'Pass limit 1.', 'Returns 1 instead of error.'), \
         ('Boundary check uses >= instead of >.', 'Pass limit 2.', 'Returns 2 instead of error.')]
        kept_extra = {_add_confirmed(review, idx, attempt_id=f'attempt:{19 + idx}', claim=cl, trigger=tr, \
         consequence=co) for idx, (cl, tr, co) in enumerate(distinct, start=11)}
        ledger = BudgetLedger('dedup', limit=4, deadline=clock.monotonic() + 30.0)
        await hooks.System1Hooks(None).dedup_confirmed_claims(review, ledger)
        assert {c.uid for c in review.findings()} == {c2, c3, c4, c5, c6, c7, c8, c10} | kept_extra
        assert (review.claims[c1].disposition, review.claims[c1].verdicts[-1].attempt_id) == (
            'duplicate', HOST_DEDUP_ATTEMPT)
        assert (review.claims[c9].disposition, review.claims[c9].verdicts[-1].attempt_id) == (
            'duplicate', HOST_DEDUP_ATTEMPT)
        await _assert_admission_invariants(review, ledger, c1, c2)
async def test_confirmed_dedup_system1_semantic_cap_and_fail_closed(tmp_path: Path) -> None:
    with _open_review(tmp_path, 's1_dedup', {'a.py': 'x = 1\n'}, {'a.py': 'x = 2\n'}) as review:
        c1 = _add_confirmed(review, 1, attempt_id='attempt:10', claim='Token expiry not validated.')
        c2 = _add_confirmed(review, 2, attempt_id='attempt:11', claim='Expired JWT accepted without check.', \
         trigger='Old bearer.', consequence='Auth bypass.')
        _add_confirmed(review, 3, attempt_id='attempt:12', side='old', claim='Legacy parser drop.')
        _add_confirmed(review, 4, attempt_id='attempt:13', rule_id='sec-jwt', claim='Rule-backed JWT check.')
        seen: list[dict[str, Any]] = []
        def handler(req: httpx.Request) -> httpx.Response:
            seen.append(json.loads(req.content)['state'])
            return httpx.Response(200, json={'model': 's1-test', 'answers': {'is_duplicate': {'type': 'noul', 'noul': \
             0.95}, **_GUARD_OK}, 'usage': {'input_tokens': 10, 'output_tokens': 2}})
        s1_hooks = hooks.System1Hooks(_s1_client(handler))
        expired = BudgetLedger('exp', limit=4, deadline=clock.monotonic() - 1.0)
        await s1_hooks.dedup_confirmed_claims(review, expired)
        assert (len(seen), review.claims[c2].disposition) == (0, 'confirmed')
        live = BudgetLedger('live', limit=4, deadline=clock.monotonic() + 30.0)
        await s1_hooks.dedup_confirmed_claims(review, live)
        assert (len(seen), seen[0]['claim_a']['evidence_sides'], review.claims[c1].disposition,
                review.claims[c2].disposition) == (1, ['new'], 'confirmed', 'duplicate')
        assert (review.claims[c2].verdicts[-1].attempt_id,
                'semantic duplicate' in review.claims[c2].verdicts[-1].grounds) == (HOST_DEDUP_ATTEMPT, True)
        seen.clear()
        review.claims.clear()
        for idx, tag in enumerate(('alpha', 'bravo', 'charlie', 'delta', 'echo', 'foxtrot', 'golf'), start=1):
            _add_confirmed(review, idx, attempt_id=f'attempt:{20 + idx}', claim=f'Unrelated {tag} parser failure.', \
             trigger=f'Send {tag} frame.', consequence=f'Corrupts {tag} state.')
        await s1_hooks.dedup_confirmed_claims(review, live)
        assert len(seen) == tri.MAX_DUPLICATE_PAIRS
def test_claim_brief_evidence_sides_and_cross_batch_edges() -> None:
    """Triage state omits evidence_refs; duplicate briefs emit evidence_sides; cross-batch edges skip co-located."""
    ref_file = {"path": "a.py", "side": "new"}
    ref_other = {"path": "b.py", "side": "old"}
    c_new = tri.ClaimView.model_validate({"uid": "c1", "revision": 1, "title": "A", "payload": {
        "file": "a.py", "line": 2, "claim": "Bug A", "trigger": "T", "evidence_refs": [ref_file, ref_other]}})
    c_fallback = tri.ClaimView.model_validate({"uid": "c2", "revision": 1, "title": "B", "payload": {
        "file": "a.py", "line": 2, "claim": "Bug B", "trigger": "T", "evidence_refs": [ref_other]}})
    c_empty = tri.ClaimView.model_validate({"uid": "c3", "revision": 1, "title": "C", "payload": {
        "file": "a.py", "line": 2, "claim": "Bug C", "trigger": "T", "evidence_refs": [{"path": "a.py", "side": ""}]}})
    triage_state = tri.build_claim_triage_state(c_new.model_dump(), cited_diff="+x=1")
    assert "evidence_refs" not in triage_state
    pair_state, _ = tri.duplicate_pair_item(c_new, c_fallback)
    assert isinstance(pair_state, dict)
    assert (pair_state["claim_a"]["evidence_sides"], pair_state["claim_b"]["evidence_sides"]) == (["new"], ["old"])
    empty_state, _ = tri.duplicate_pair_item(c_empty, c_new)
    assert isinstance(empty_state, dict)
    assert "evidence_sides" not in empty_state["claim_a"]
    edges = tri.find_cross_batch_edges(
        [["a.py", "b.py"], ["a.py", "b.py"], ["c.py"]],
        {"a.py": {"a.py", "b.py", "c.py"}, "b.py": {"a.py"}})
    assert edges == {(0, 2): [("a.py", "c.py")], (1, 2): [("a.py", "c.py")]}
async def test_fits_inline_batch_and_cross_assignment_preinlined_targets(tmp_path: Path) -> None:
    base: dict[str, str | bytes] = {f'f{i}.py': f'X = {i}\n' for i in range(5)}
    with _open_review(tmp_path, 'inline_cross', base, {f'f{i}.py': f'X = {i + 10}\n' for i in range(5)}) as review:
        five = [f'f{i}.py' for i in range(5)]
        assert (review.inputs.fits_inline_batch(five[:4]), review.inputs.fits_inline_batch(five)) == (True, False)
        big = {**review.inputs.diffs, 'f0.py': 'x' * (BATCH_MAX_BYTES + 1)}
        oversized = type(review.inputs)(review.inputs.canonical, review.inputs.text, review.inputs.targets, big, \
         review.inputs.captured)
        assert not oversized.fits_inline_batch(['f0.py'])
        settings: Settings = {'strategies': {'discovery': 'Check.', 'challenge': 'Verify.'}, 'navigation': {}}
        s1_hooks, _marker = (hooks.System1Hooks(None), 'Supplied target, as review_source returns it:')
        for label, targets, supply, expected in (('fits', five[:2], True, True), ('supply_false', five[:2], False, \
         False), ('too_many', five, True, False), ('empty', [], True, False)):
            aid, = review.plan('cross_assignment', [targets])
            _, prompt = await compose_first_message(review, settings, s1_hooks, review.attempts[aid], f'TOK-{label}', \
             review.inputs.diffs, supply=supply, incremental=False)
            assert (_marker in prompt) is expected, label
            review.close(aid)


async def test_prior_claim_duplicate_pairs_round_robin(tmp_path: Path) -> None:
    """Cross-wave duplicate-pair triage round-robins across all prior claims so none is starved."""
    repo = tmp_path / "prior_rr"
    seen: list[tuple[str, str]] = []

    def handler(req: httpx.Request) -> httpx.Response:
        body = json.loads(req.content)
        if "is_duplicate" in body.get("questions", {}):
            seen.append((body["state"]["claim_a"]["title"], body["state"]["claim_b"]["title"]))
            answer: dict[str, Any] = {"is_duplicate": {"type": "noul", "noul": 0.05}, **_GUARD_OK}
        else:
            answer = {"obviously_invalid": {"type": "noul", "noul": 0.05},
                      "needs_repo_search": {"type": "noul", "noul": 0.5},
                      "severity": {"type": "choice", "choice": "medium"}, **_GUARD_OK}
        return httpx.Response(200, json={"model": "s1-test", "answers": answer,
                                         "usage": {"input_tokens": 5, "output_tokens": 2}})

    with _open_review(tmp_path, "prior_rr", {"a.py": "x = 1\n"}, {"a.py": "x = 2\n"}) as review:
        cur = [{"uid": f"n{i}", "revision": 1, "title": f"N{i}",
                "payload": {"file": "a.py", "line": i, "claim": f"c{i}", "trigger": "t"}} for i in range(8)]
        prior = [{"uid": f"p{i}", "revision": 1, "title": f"P{i}",
                  "payload": {"file": "a.py", "line": 10 + i, "claim": f"p{i}", "trigger": "t"}} for i in range(3)]
        await tri.prepare_challenge_triage(client=_s1_client(handler), repo=repo, pending_claims=cur,
                                           diff_by_file=review.inputs.diffs, prior_claims=prior)
        assert len(seen) == tri.MAX_DUPLICATE_PAIRS
        assert sum(1 for a, _ in seen if a.startswith("P")) == 8
        assert sum(1 for a, _ in seen if a.startswith("N")) == 8
        assert {a for a, _ in seen if a.startswith("P")} == {"P0", "P1", "P2"}


async def test_system1_confirmed_dedup_skips_without_same_file_pairs(tmp_path: Path) -> None:
    base: dict[str, str | bytes] = {"a.py": "x = 1\n", "b.py": "y = 1\n"}
    with _open_review(tmp_path, "nopair", base, {**base, "a.py": "x = 2\n", "b.py": "y = 2\n"}) as review:
        _add_confirmed(review, 1, file="a.py", attempt_id="attempt:10", claim="Token expired.", trigger="Use old.",
                       consequence="Auth bypass.")
        _add_confirmed(review, 2, file="b.py", attempt_id="attempt:11", claim="Null pointer.", trigger="Missing.",
                       consequence="Crash.")
        client = _s1_client(lambda _request: pytest.fail("unexpected System 1 call"))
        await hooks.System1Hooks(client).dedup_confirmed_claims(
            review, BudgetLedger("dedup", limit=4, deadline=clock.monotonic() + 30.0))
        assert len(review.findings()) == 2


async def test_scheduler_runs_confirmed_dedup_after_challenge(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Schedule._challenge invokes dedup_confirmed_claims after separate challenge attempts confirm duplicates."""
    seed_feature_branch(repo := tmp_path / "sched_dedup",
                        base={"a.py": "def f(x: int) -> int:\n    return x + 1\n"},
                        feature={"a.py": "def f(x: int) -> int:\n    return x / 0\n"})
    monkeypatch.setenv("DAYDREAM_SYSTEM1_ENABLED", "1")
    monkeypatch.setenv("OPENROUTER_API_KEY", "sk-or-test")
    monkeypatch.setenv("DAYDREAM_SYSTEM1_FAST_ARBITER_MODEL", "pi-fast-chal")

    def _handler(req: httpx.Request) -> httpx.Response:
        body = json.loads(req.content)
        q = set(body.get("questions", {}))
        if "obviously_invalid" in q:
            fast = body["state"]["title"] == "Fast bug"
            ans = {"obviously_invalid": {"type": "noul", "noul": 0.05},
                   "needs_repo_search": {"type": "noul", "noul": 0.05 if fast else 0.85},
                   "severity": {"type": "choice", "choice": "high"}, **_GUARD_OK}
        elif "is_duplicate" in q:
            ans = {"is_duplicate": {"type": "noul", "noul": 0.10}, **_GUARD_OK}
        else:
            ans = {"non_behavioral": {"type": "noul", "noul": 0.05},
                   "cross_file_contract": {"type": "noul", "noul": 0.1},
                   "risk_tier": {"type": "choice", "choice": "high_critical"},
                   "defect_risk": {"type": "score", "score": 3.5}, **_GUARD_OK}
        return httpx.Response(200, json={"model": "s1-test", "answers": ans,
                                         "usage": {"input_tokens": 10, "output_tokens": 2}})

    orig = s1.System1Client
    monkeypatch.setattr("daydream.system1.System1Client",
                        lambda cfg: orig(cfg, transport=httpx.MockTransport(_handler)))

    def _disc(binding: HostToolBinding, value: dict[str, Any], _i: int) -> dict[str, Any]:
        sid = lookup(binding, "a.py")["source_options"][-1]["source_id"]
        ref = [{"source_id": sid, "basis": "supplied_diff", "source_range": None}]
        value["claims"] = [
            {"uid": "", "revision": 0, "title": title, "payload": {
                "claim": f"Division by {spacing}zero in f.", "trigger": "Call f(0).",
                "consequence": "ZeroDivisionError crashes.", "grounds": "Diff.", "file": "a.py", "line": 2,
                "severity": sev, "evidence_refs": ref}}
            for title, spacing, sev in (("Fast bug", "", "high"), ("Full bug", "  ", "medium"))]
        return value

    reviewer = Reviewer(hooks={"discovery": _disc})
    install(monkeypatch, reviewer)
    result = await run_committed_review(CommittedReviewRequest(
        repo, git(repo, "rev-parse", "main"), spec=RunSpec(models=ModelChoice(backend="pi", model="pi-full"))))
    sealed: dict[str, Any] = result.to_dict()
    assert (result.complete, len(sealed["findings"])) == (True, 1)
    by_title = {c["title"]: c for c in sealed["claims"]}
    assert (by_title["Fast bug"]["disposition"], by_title["Full bug"]["disposition"]) == ("confirmed", "duplicate")
    assert by_title["Full bug"]["verdicts"][-1]["attempt_id"] == HOST_DEDUP_ATTEMPT


async def test_semantic_dedup_range_guard_and_interleaved_cross_wave_pairs(tmp_path: Path) -> None:
    """Semantic confirmed dedup enforces range overlap, and cross-wave pairs never starve behind intra-wave pairs."""
    base: dict[str, str | bytes] = {"a.py": "\n".join(f"x_{i} = {i}" for i in range(1, 60)) + "\n"}
    feature: dict[str, str | bytes] = {
        "a.py": "x_1 = 99\n" + "\n".join(f"x_{i} = {i}" for i in range(2, 60)) + "\n"}
    repo = tmp_path / "guards"
    with _open_review(tmp_path, "guards", base, feature) as review:
        _add_confirmed(review, 1, line=2, start=1, end=3, attempt_id="challenge:1", claim="Bug at top.")
        _add_confirmed(review, 2, line=50, start=49, end=51, attempt_id="challenge:2", claim="Bug at bottom.")
        seen_pairs: list[tuple[str, str]] = []

        def _handler(req: httpx.Request) -> httpx.Response:
            body = json.loads(req.content)
            if "is_duplicate" in body.get("questions", {}):
                seen_pairs.append((body["state"]["claim_a"]["title"], body["state"]["claim_b"]["title"]))
                ans: dict[str, Any] = {"is_duplicate": {"type": "noul", "noul": 0.99}, **_GUARD_OK}
            else:
                ans = {"obviously_invalid": {"type": "noul", "noul": 0.05},
                       "needs_repo_search": {"type": "noul", "noul": 0.5},
                       "severity": {"type": "choice", "choice": "medium"}, **_GUARD_OK}
            return httpx.Response(200, json={"model": "s1-test", "answers": ans,
                                             "usage": {"input_tokens": 5, "output_tokens": 2}})

        client = _s1_client(_handler)
        await hooks.System1Hooks(client=client).dedup_confirmed_claims(review, BudgetLedger("root", limit=10))
        assert seen_pairs == []
        assert [c.disposition for c in review.claims.values()] == ["confirmed", "confirmed"]

        # 7 current-wave claims (21 intra combos) + 2 prior claims: cross-wave pairs are interleaved within cap 16.
        cur = [{"uid": f"n{i}", "revision": 1, "title": f"N{i}",
                "payload": {"file": "a.py", "line": i, "claim": f"c{i}", "trigger": "t"}} for i in range(7)]
        prior = [{"uid": f"p{i}", "revision": 1, "title": f"P{i}",
                  "payload": {"file": "a.py", "line": 100 + i, "claim": f"p{i}", "trigger": "t"}} for i in range(2)]
        await tri.prepare_challenge_triage(client=client, repo=repo, pending_claims=cur,
                                           diff_by_file=review.inputs.diffs, prior_claims=prior)
        assert len(seen_pairs) == tri.MAX_DUPLICATE_PAIRS
        assert sum(1 for a, _ in seen_pairs if a.startswith("P")) == 8
        assert sum(1 for a, _ in seen_pairs if a.startswith("N")) == 8

        # Semantic confirmed dedup round-robins keepers so keepers[0] cannot starve later duplicate pairs.
        review.claims.clear()
        seen_pairs.clear()
        for i in range(1, 19):
            _add_confirmed(review, i, line=2, start=1, end=3, attempt_id=f"challenge:{i}",
                           claim=f"Alpha{i} mismatch.", trigger=f"Trig{i}.", consequence=f"Cons{i}.")
        await hooks.System1Hooks(client=client).dedup_confirmed_claims(review, BudgetLedger("root", limit=10))
        assert len(seen_pairs) == tri.MAX_DUPLICATE_PAIRS
        assert any(a != "Bug 1" for a, _ in seen_pairs)
        assert ("Bug 2", "Bug 3") in seen_pairs
        # Transitive union-find collapses all 17 connected keepers (Bug 1..17) into Bug 1; only Bug 1 and Bug 18 remain.
        assert sorted(c.title for c in review.findings()) == ["Bug 1", "Bug 18"]


async def test_confirmed_dedup_matches_pre_rename_old_side_evidence(tmp_path: Path) -> None:
    """Renamed files match old-side refs by pre-rename path for both side compatibility and range overlap."""
    repo = tmp_path / "rename_dedup"
    seed_feature_branch(
        repo,
        base={"old.py": "def f(x: int) -> int:\n    return x + 1\n    # pad\n"},
        feature={"new.py": "def f(x: int) -> int:\n    return x + 2\n    # pad\n"},
    )
    git(repo, "rm", "old.py")
    git(repo, "commit", "--amend", "--no-edit")
    review, _ = _review_from_repo(repo, tmp_path / "rename_state")
    try:
        opts = review.targets["new.py"].source_options
        old_ref = next(o for o in opts if o.side == "old").model_copy(
            update={"source_range": LineRange(start=1, end=2)})
        new_ref = next(o for o in opts if o.side == "new").model_copy(
            update={"source_range": LineRange(start=1, end=2)})
        assert old_ref.path == "old.py"
        for idx, (aid, refs) in enumerate((("c:1", [old_ref, new_ref]), ("c:2", [old_ref])), start=1):
            uid = f"{review.run_id}:claim:{idx}"
            payload = ClaimPayload(file="new.py", line=None, severity="high", claim="Same old-side defect.",
                                   trigger="Call f.", consequence="Wrong.", grounds="Old.", evidence_refs=[*refs])
            verdict = ConfirmedVerdict(uid=uid, revision=1, grounds="ok", attempt_id=aid, evidence_refs=[*refs])
            review.claims[uid] = Claim(uid=uid, item_uid=f"i:{idx}", id=idx, revision=1, title=f"R{idx}",
                                       payload=payload, disposition="confirmed", attempt_id="d:1", revised_by="d:1",
                                       verdicts=[verdict])
        await hooks.System1Hooks(client=None).dedup_confirmed_claims(review, BudgetLedger("root", limit=10))
        assert [c.title for c in review.findings()] == ["R1"]
    finally:
        if review.inputs.captured is not None:
            review.inputs.captured.close()


async def test_bridge_guards_and_prior_round_robin_in_triage_and_dedup(tmp_path: Path) -> None:
    """Same-attempt bridge cannot merge same-attempt claims, revised bridge drops stale cluster, priors round-robin."""
    base: dict[str, str | bytes] = {"a.py": "x = 1\n"}
    with _open_review(tmp_path, "bridges", base, {"a.py": "x = 2\n"}) as review:
        # 1. A (att:1) and B (att:1) both match bridge C (att:2): C merges into A, B remains confirmed.
        _add_confirmed(review, 1, attempt_id="att:1", claim="Alpha1.", trigger="T1.", consequence="C1.")
        _add_confirmed(review, 2, attempt_id="att:1", claim="Beta2.", trigger="T2.", consequence="C2.")
        _add_confirmed(review, 3, attempt_id="att:2", claim="Gamma3.", trigger="T3.", consequence="C3.")
        seen: list[tuple[str, str]] = []

        def _handler(req: httpx.Request) -> httpx.Response:
            body = json.loads(req.content)
            if "is_duplicate" in body.get("questions", {}):
                seen.append((body["state"]["claim_a"]["title"], body["state"]["claim_b"]["title"]))
                ans: dict[str, Any] = {"is_duplicate": {"type": "noul", "noul": 0.99}, **_GUARD_OK}
            else:
                ans = {"obviously_invalid": {"type": "noul", "noul": 0.05},
                       "needs_repo_search": {"type": "noul", "noul": 0.5},
                       "severity": {"type": "choice", "choice": "medium"}, **_GUARD_OK}
            return httpx.Response(200, json={"model": "s1-test", "answers": ans,
                                             "usage": {"input_tokens": 5, "output_tokens": 2}})

        client = _s1_client(_handler)
        h = hooks.System1Hooks(client=client)
        await h.dedup_confirmed_claims(review, BudgetLedger("root", limit=10))
        assert sorted(c.title for c in review.findings()) == ["Bug 1", "Bug 2"]

        # 1b. Reverse order: higher-ranked C (att:2) ahead of A & B (att:1) absorbs at most one in both text & S1.
        for use_s1, items in (
            (False, (("Same defect.", "Shared trigger.", "Shared crash."),) * 3),
            (True, (("Alpha1.", "T1.", "C1."), ("Beta2.", "T2.", "C2."), ("Gamma3.", "T3.", "C3."))),
        ):
            review.claims.clear()
            for idx, (att, (cl, tr, co)) in enumerate(zip(("att:2", "att:1", "att:1"), items, strict=True), start=1):
                _add_confirmed(review, idx, attempt_id=att, claim=cl, trigger=tr, consequence=co)
            await hooks.System1Hooks(client=client if use_s1 else None).dedup_confirmed_claims(
                review, BudgetLedger("root", limit=10))
            assert sorted(c.title for c in review.findings()) == ["Bug 1", "Bug 3"]

        # 2. Revised bridge B drops edges (A, B) and (B, C) so A and C are not falsely kept clustered.
        settings: dict[str, Any] = {}
        t1 = tri.ClaimTriage(1, 0.05, 0.5, "medium")
        h.challenge = tri.ChallengeTriagePlan(
            {"A": t1, "B": t1, "C": t1}, (("A", "B", "C"),), 0.15, (("A", "B"), ("B", "C")),
        )
        fresh = tri.ChallengeTriagePlan({"B": tri.ClaimTriage(2, 0.05, 0.5, "medium")}, (), 0.15, ())
        h._apply_challenge_triage(review, [], fresh, "s1", s1.GateThresholds(), settings)  # noqa: SLF001
        assert h.challenge.duplicate_clusters == ()

        # 3. Cross-wave pairing round-robins across all prior claims (P0, P1, P2) with 8 new claims.
        seen.clear()
        cur = [{"uid": f"n{i}", "revision": 1, "title": f"N{i}",
                "payload": {"file": "a.py", "line": i, "claim": f"c{i}", "trigger": "t"}} for i in range(8)]
        prior = [{"uid": f"p{i}", "revision": 1, "title": f"P{i}",
                  "payload": {"file": "a.py", "line": 10 + i, "claim": f"p{i}", "trigger": "t"}} for i in range(3)]
        await tri.prepare_challenge_triage(client=client, repo=tmp_path / "bridges", pending_claims=cur,
                                           diff_by_file=review.inputs.diffs, prior_claims=prior)
        assert {a for a, _ in seen if a.startswith("P")} == {"P0", "P1", "P2"}

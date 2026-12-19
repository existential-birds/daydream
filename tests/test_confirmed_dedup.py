"""Behavioral contracts for confirmed-set dedup, side-aware triage, and inline cross-assignment."""
from __future__ import annotations

import json
from typing import TYPE_CHECKING, Any, Literal

import httpx
import pytest

from daydream import clock, review_system1_hooks as hooks, system1_triage as tri
from daydream.committed_review_model import HOST_DEDUP_ATTEMPT, Claim, ClaimPayload, ConfirmedVerdict, LineRange
from daydream.host_tools import HostToolEndpoint, HostToolRejected
from daydream.review_budget import BudgetLedger
from daydream.review_dispatch_prompt import compose_first_message
from daydream.review_engine import ClaimProvenance
from daydream.review_stage_inputs import BATCH_MAX_BYTES
from tests.harness.review_helpers import open_review as _open_review
from tests.harness.system1 import GUARD_OK as _GUARD_OK, s1_client as _s1_client

if TYPE_CHECKING:
    from pathlib import Path

    from daydream.committed_review_model import Settings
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
        _add_confirmed(review, 9, line=None, attempt_id='attempt:17', start=2, end=4, **auth)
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

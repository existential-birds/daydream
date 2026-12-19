"""Deterministic contract tests for decomposition policy, ordering, and solo capacity retry."""
from __future__ import annotations

from types import SimpleNamespace

from daydream.review_capacity import MIN_WORK_CALLS, ScheduleBudgets, follow_up_groups
from daydream.review_system1_hooks import System1Hooks


def test_decomposition_policy_ordering_and_solo_capacity_retry() -> None:
    carve = ScheduleBudgets.carve
    assert not carve(started=0.0, deadline=120.0, tool_calls=60, batch_count=1).decompose
    assert all(carve(started=0.0, deadline=120.0, tool_calls=60, batch_count=n).decompose for n in (2, 3, 4))
    assert carve(started=0.0, deadline=120.0, tool_calls=20, batch_count=4).decompose
    tight = carve(started=0.0, deadline=120.0, tool_calls=18, batch_count=4)
    limit = tight.investigation.limit
    assert (not tight.decompose, limit is not None,
        limit is not None and limit - tight.cross_calls < MIN_WORK_CALLS * 4) == (True, True, True)
    fake = SimpleNamespace(targets={'big.py': SimpleNamespace(file='src/big.py'), 'auth.py': \
     SimpleNamespace(file='auth/tokens.py'), 'small.py': SimpleNamespace(file='src/small.py')}, \
     inputs=SimpleNamespace(diffs={'big.py': 'x' * 500, 'auth.py': 'x' * 10, 'small.py': 'x' * 20}))
    ordered = System1Hooks(None, {}).order_batches([('small.py',), ('big.py',), ('auth.py',)], fake)  # type: ignore[arg-type]
    assert ordered == [['auth.py'], ['big.py'], ['small.py']]
    fatal = SimpleNamespace(fatal_error=SimpleNamespace(code='native_capacity'))
    fake = SimpleNamespace(attempts={'a1': SimpleNamespace(attempt_id='a1', kind='discovery', targets=('t1',), \
     progress=False, binding=fatal)}, closed_attempts={'a1', 'a2'}, decisions={}, owners={}, targets={'t1': object()})
    followed, unsupplied = (set[str](), set[str]())
    hooks = System1Hooks(None, {})
    assert follow_up_groups(fake, hooks, followed, unsupplied) == [(['t1'], False)]  # type: ignore[arg-type]
    unsupplied.add('t1')
    fake.attempts['a2'] = SimpleNamespace(attempt_id='a2', kind='follow_up', targets=('t1',), progress=False, \
     binding=fatal)
    assert follow_up_groups(fake, hooks, followed, unsupplied) == []  # type: ignore[arg-type]

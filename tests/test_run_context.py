from __future__ import annotations

import pytest

from daydream import run_context as rc
from daydream.agent import console
from tests.harness.backend import ScriptedBackend


def test_backend_registration_and_run_policy(monkeypatch: pytest.MonkeyPatch) -> None:
    first = rc.resolve_run_context()
    backend, sibling = ScriptedBackend(), ScriptedBackend()
    with first.backend_registration(backend), first.backend_registration(sibling):
        assert [id(b) for b in first.active_backends()] == [id(backend), id(sibling)]
    assert rc.active_backends() == ()

    class Interrupt(dict[object, object]):
        def __setitem__(self, key: object, value: object) -> None:
            raise KeyboardInterrupt

    monkeypatch.setattr(rc, "_active_registrations", Interrupt())
    with pytest.raises(KeyboardInterrupt), first.backend_registration(ScriptedBackend()):
        pass
    assert rc.active_backends() == ()
    monkeypatch.setattr("builtins.input", lambda: "interactive-answer")
    logged = rc.RunContext(rc.InteractionPolicy(log_mode=True, quiet=True, interactive=False))
    plain = rc.RunContext(rc.InteractionPolicy(assume="yes"))
    assert logged.choice("q", default="d", safe_default="safe-default", console=console) == "safe-default"
    with rc.bind_run_context(plain):
        assert rc.resolve_run_context().choice(
            "q", default="d", safe_default="safe-default", console=console) == "interactive-answer"
    assert rc.current_run_context() is None

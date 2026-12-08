"""Posting with GitHub App credentials aborts before minting when owner/repo is undeterminable."""
from __future__ import annotations

from typing import TYPE_CHECKING

from daydream.run_spec import PRCommentMode, Presentation, RunSpec
from daydream.runner import run
from tests.harness.stub_backend import StubBackend

if TYPE_CHECKING:
    from collections.abc import Callable
    from pathlib import Path

    import pytest

    from tests.harness.fake_gh import FakeGitHubClient


async def test_posting_aborts_when_owner_repo_undeterminable(
    feature_branch_repo: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str],
    fake_gh: FakeGitHubClient,
    make_spec: Callable[..., RunSpec],
) -> None:
    """A posting run without a resolvable remote aborts instead of falling back to ambient auth.

    A report-only review of the same checkout needs no installation token and never posts.
    """
    monkeypatch.setenv("DAYDREAM_APP_ID", "12345")
    monkeypatch.setenv("DAYDREAM_APP_PRIVATE_KEY", "-----BEGIN RSA PRIVATE KEY-----\nx\n-----END RSA PRIVATE KEY-----")
    spec = make_spec(feature_branch_repo, PRCommentMode(), presentation=Presentation(quiet=False, cleanup=False))
    assert await run(spec) == 1
    assert "Cannot determine owner/repo" in capsys.readouterr().out
    assert fake_gh.records == []
    monkeypatch.setattr("daydream.run_session.create_backend", lambda *_a, **_k: StubBackend(feature_branch_repo))
    assert await run(make_spec(feature_branch_repo)) == 0
    assert fake_gh.calls("POST") == []

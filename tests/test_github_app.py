"""App credential resolution, repository-scoped installation tokens and manifest conversion."""

from __future__ import annotations

import threading
from typing import TYPE_CHECKING

import pytest

from daydream.git.github import bearer_token
from daydream.git.models import AppInstallationAuth, EnvTokenAuth, GitError, RepoId
from daydream.github_app import (
    AppCredentials,
    GitHubAppError,
    GitHubExecutionInput,
    GitHubIdentity,
    ResolvedGitHubSession,
    exchange_manifest_code,
    get_app_metadata,
    resolve_credentials,
    resolve_run_identity,
)
from tests.harness.git_helpers import generate_rsa_pem

if TYPE_CHECKING:
    from pathlib import Path

    from tests.harness.fake_gh import FakeGitHubClient

_TEST_PEM = generate_rsa_pem()
_APP_ENV = {"DAYDREAM_APP_ID": "12345", "DAYDREAM_APP_PRIVATE_KEY": _TEST_PEM}
_TOKENS = "app/installations/999/access_tokens"
_CONVERSION = "app-manifests/abc123/conversions"


def test_app_credentials_fail_closed_and_hide_secrets(fake_gh: FakeGitHubClient, tmp_path: Path) -> None:
    """Partial config, unmatched installations and GitHub failures abort typed; secrets never reach repr."""
    for env in ({"DAYDREAM_APP_PRIVATE_KEY": "x"}, {"DAYDREAM_APP_ID": "not-an-int", "DAYDREAM_APP_PRIVATE_KEY": "x"}):
        with pytest.raises(ValueError, match="DAYDREAM_APP_ID"):
            resolve_credentials(env)
    assert "private-key-secret" not in repr(AppCredentials(app_id=1, private_key="private-key-secret"))
    sessions = [
        ResolvedGitHubSession(
            GitHubIdentity("app[bot]"), GitHubExecutionInput(EnvTokenAuth(token=f"ghs_{name}_secret"))
        )
        for name in ("first", "second")
    ]
    assert sessions[0] == sessions[1]
    assert "secret" not in repr(sessions[0]) + repr(sessions[0].execution)

    fake_gh.set_response("GET", "app/installations", [{"id": 1, "account": {"login": "other"}}])
    with pytest.raises(GitHubAppError) as excinfo:
        resolve_run_identity(tmp_path, "myorg/myrepo", is_posting=True, base_environment=_APP_ENV)
    assert str(excinfo.value) == "App token resolution failed"
    assert excinfo.value.__cause__ is None
    fake_gh.set_response("GET", "app", {"__error__": "HTTP 401: Bad credentials"})
    with pytest.raises(GitHubAppError, match="HTTP 401"):
        get_app_metadata(AppCredentials(app_id=42, private_key=_TEST_PEM))
    # A malformed conversion names the missing field, never the response's private key.
    for payload, match in [
        ({"pem": "PEM-SECRET", "slug": "b"}, "id$"),
        ({"id": 42}, "pem$"),
        ({"__error__": "HTTP 404"}, "404"),
    ]:
        fake_gh.set_response("POST", _CONVERSION, payload)
        with pytest.raises(GitHubAppError, match=match) as failure:
            exchange_manifest_code("abc123")
        assert "PEM-SECRET" not in str(failure.value)
    fake_gh.set_response("POST", _CONVERSION, {"id": 42, "pem": "PEM", "slug": "acme-bot"})
    assert exchange_manifest_code("abc123") == (AppCredentials(app_id=42, private_key="PEM"), "acme-bot")


def test_installation_token_is_repository_scoped_and_refreshed_once(fake_gh: FakeGitHubClient, tmp_path: Path) -> None:
    """App calls carry the JWT; the run token names one repository and remints before expiry. A failed
    refresh is cause-free and leaks no response text."""
    fake_gh.set_response("GET", "app/installations", [
        {"id": 1, "account": {"login": "other"}},
        {"id": 999, "account": {"login": "MyOrg"}, "app_slug": "daydream-bot"},
    ])
    fake_gh.set_response("POST", _TOKENS, {"token": "ghs_expired", "expires_at": "1970-01-01T00:00:00Z"})
    session = resolve_run_identity(
        tmp_path, "myorg/myrepo", is_posting=True, base_environment={**_APP_ENV, "GH_REPO": "conflicting/repository"}
    )
    auth = session.execution.auth
    assert isinstance(auth, AppInstallationAuth)
    assert auth.repository == RepoId(owner="myorg", name="myrepo")
    assert session.identity == GitHubIdentity("daydream-bot[bot]")
    minted = fake_gh.calls("POST", _TOKENS)
    assert [call.payload for call in minted] == [{"repositories": ["myrepo"]}]
    assert all(call.token is not None and call.token.startswith("ey") for call in fake_gh.calls("GET") + minted)
    fake_gh.set_response("POST", _TOKENS, {"token": "ghs_fresh", "expires_at": "9999-01-01T00:00:00Z"})
    assert [bearer_token(auth), bearer_token(auth)] == ["ghs_fresh", "ghs_fresh"]
    assert len(fake_gh.calls("POST", _TOKENS)) == 2

    expiring = AppInstallationAuth.model_validate(auth.model_dump())  # fresh, never-minted token state
    fake_gh.set_response("POST", _TOKENS, {"__error__": "HTTP 500: leaked ghs_secret_value"})
    with pytest.raises(GitError) as excinfo:
        bearer_token(expiring)
    assert "ghs_secret_value" not in str(excinfo.value)
    assert excinfo.value.__cause__ is None


def test_concurrent_refresh_reuses_the_exchange_in_flight() -> None:
    """A request that enters while another is mid-exchange reuses that refresh instead of minting again."""
    auth = AppInstallationAuth(
        app_id=1, private_key="k", installation_id=2, repository=RepoId(owner="o", name="r"), identity="i"
    )
    second_entered, tokens = threading.Event(), list[str]()

    def entered() -> float:
        second_entered.set()
        return 0.0

    def second_exchange() -> tuple[str, float]:
        pytest.fail("the waiting request must reuse the refresh in flight")

    second = threading.Thread(target=lambda: tokens.append(auth.token(second_exchange, now=entered(), skew=60)))

    def first_exchange() -> tuple[str, float]:
        second.start()
        assert second_entered.wait(timeout=30)
        return "ghs_fresh", 10_000.0

    tokens.append(auth.token(first_exchange, now=0.0, skew=60))
    second.join(timeout=30)
    assert tokens == ["ghs_fresh", "ghs_fresh"]


def test_read_only_sessions_validate_app_config_but_never_mint(fake_gh: FakeGitHubClient, tmp_path: Path) -> None:
    """Partial App config fails even read-only; complete config uses the supplied ambient token instead."""
    with pytest.raises(GitHubAppError, match="DAYDREAM_APP_PRIVATE_KEY"):
        resolve_run_identity(tmp_path, None, is_posting=False, base_environment={"DAYDREAM_APP_ID": "12345"})
    fake_gh.set_response("GET", "user", {"login": "octocat"})
    session = resolve_run_identity(
        tmp_path, "acme/widgets", is_posting=False, base_environment={**_APP_ENV, "GH_TOKEN": "ambient"}
    )
    assert session.execution.auth == EnvTokenAuth(token="ambient")
    assert session.identity == GitHubIdentity("octocat")
    assert [(call.endpoint, call.token) for call in fake_gh.calls("GET")] == [("user", "ambient")]
    assert fake_gh.calls("POST") == []

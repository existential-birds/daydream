"""App credential resolution, repository-scoped installation tokens and manifest conversion."""

from __future__ import annotations

import threading
from pathlib import Path
from typing import TYPE_CHECKING

import httpx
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
from tests.harness.rsa import generate_rsa_pem

if TYPE_CHECKING:
    from tests.harness.fake_gh import FakeGh

_TEST_PEM = generate_rsa_pem()
_APP_ENV = {"DAYDREAM_APP_ID": "12345", "DAYDREAM_APP_PRIVATE_KEY": _TEST_PEM}
_TOKENS = "app/installations/999/access_tokens"


def test_app_credentials_fail_closed_and_hide_secrets(fake_gh: FakeGh, monkeypatch: pytest.MonkeyPatch) -> None:
    """Partial config, unmatched installations and GitHub failures abort typed; secrets never reach repr."""
    for env, match in [({"DAYDREAM_APP_PRIVATE_KEY": "x"}, "DAYDREAM_APP_ID"),
                       ({"DAYDREAM_APP_ID": "not-an-int", "DAYDREAM_APP_PRIVATE_KEY": "x"}, "DAYDREAM_APP_ID")]:
        with pytest.raises(ValueError, match=match):
            resolve_credentials(env)
    assert "private-key-secret" not in repr(AppCredentials(app_id=1, private_key="private-key-secret"))
    sessions = [ResolvedGitHubSession(GitHubIdentity("app[bot]"), GitHubExecutionInput(
        EnvTokenAuth(token=f"ghs_{name}_secret"))) for name in ("first", "second")]
    assert sessions[0] == sessions[1] and "secret" not in repr(sessions[0]) + repr(sessions[0].execution)

    fake_gh.serve_installations([{"id": 1, "account": {"login": "other"}}])
    with pytest.raises(GitHubAppError) as excinfo:
        resolve_run_identity(Path("/tmp"), "myorg/myrepo", is_posting=True, base_environment=_APP_ENV)
    assert str(excinfo.value) == "App token resolution failed" and excinfo.value.__cause__ is None
    fake_gh.set_response("GET", "app", {"__error__": "HTTP 401: Bad credentials"})
    with pytest.raises(GitHubAppError, match="HTTP 401"):
        get_app_metadata(AppCredentials(app_id=42, private_key=_TEST_PEM))
    for payload, match in [({"pem": "x", "slug": "acme-bot"}, "id"), ({"id": 42, "slug": "acme-bot"}, "pem"),
                           ({"__error__": "HTTP 404"}, "HTTP 404")]:
        fake_gh.set_response("POST", "app-manifests/abc123/conversions", payload)
        with pytest.raises(GitHubAppError, match=match):
            exchange_manifest_code("abc123")
    fake_gh.set_response("POST", "app-manifests/abc123/conversions", {"id": 42, "pem": "PEM", "slug": "acme-bot"})
    assert exchange_manifest_code("abc123") == (AppCredentials(app_id=42, private_key="PEM"), "acme-bot")


def test_installation_token_is_repository_scoped_and_refreshed_once_under_contention(
    fake_gh: FakeGh, tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """App calls carry the JWT; the run token names one repository and remints once before expiry, even when
    two requests race the refresh. A failed refresh is cause-free and keeps no stale credential."""
    expired = {"token": "ghs_expired", "expires_at": "1970-01-01T00:00:00Z"}
    fresh = {"token": "ghs_fresh", "expires_at": "9999-01-01T00:00:00Z"}
    fake_gh.serve_installations([{"id": 1, "account": {"login": "other"}},
                                 {"id": 999, "account": {"login": "MyOrg"}, "app_slug": "daydream-bot"}])
    fake_gh.set_response("POST", _TOKENS, expired)
    session = resolve_run_identity(tmp_path, "myorg/myrepo", is_posting=True,
                                   base_environment={**_APP_ENV, "GH_REPO": "conflicting/repository"})
    auth = session.execution.auth
    assert isinstance(auth, AppInstallationAuth) and auth.repository == RepoId(owner="myorg", name="myrepo")
    assert session.identity == GitHubIdentity("daydream-bot[bot]")
    minted = fake_gh.calls("POST", _TOKENS)
    assert [call.payload for call in minted] == [{"repositories": ["myrepo"]}]
    assert all(call.token is not None and call.token.startswith("ey") for call in fake_gh.calls("GET") + minted)

    # The second request reaches the lock while the first is mid-exchange; it must reuse that refresh.
    fake_gh.set_response("POST", _TOKENS, fresh)
    second_waiting = threading.Event()

    def exchange_while_second_arrives(request: httpx.Request) -> httpx.Response:
        second.start()
        assert second_waiting.wait(timeout=30)
        response = fake_gh.handle(request)
        assert isinstance(response, httpx.Response)
        return response

    monkeypatch.setattr("daydream.git.github.TRANSPORT", httpx.MockTransport(exchange_while_second_arrives))
    real_lock = auth._lock

    class SignallingLock:
        def __enter__(self) -> bool:
            if threading.current_thread() is second:
                second_waiting.set()
            return real_lock.__enter__()

        def __exit__(self, *args: object) -> None:
            real_lock.release()

    auth._lock = SignallingLock()  # type: ignore[assignment]
    tokens: list[str] = []
    second = threading.Thread(target=lambda: tokens.append(bearer_token(auth)))
    tokens.append(bearer_token(auth))
    second.join(timeout=30)
    assert tokens == ["ghs_fresh", "ghs_fresh"] and len(fake_gh.calls("POST", _TOKENS)) == 2

    auth._expires_at = 0.0
    monkeypatch.setattr("daydream.git.github.TRANSPORT", fake_gh.transport())
    fake_gh.set_response("POST", _TOKENS, {"__error__": "HTTP 500: leaked ghs_secret_value"})
    with pytest.raises(GitError) as excinfo:
        bearer_token(auth)
    assert "ghs_secret_value" not in str(excinfo.value) and excinfo.value.__cause__ is None


def test_read_only_sessions_validate_app_config_but_never_mint(fake_gh: FakeGh, tmp_path: Path) -> None:
    """Partial App config fails even read-only; complete config uses the supplied ambient token instead."""
    with pytest.raises(GitHubAppError, match="DAYDREAM_APP_PRIVATE_KEY"):
        resolve_run_identity(tmp_path, None, is_posting=False, base_environment={"DAYDREAM_APP_ID": "12345"})
    fake_gh.set_response("GET", "user", {"login": "octocat"})
    session = resolve_run_identity(tmp_path, "acme/widgets", is_posting=False,
                                   base_environment={**_APP_ENV, "GH_TOKEN": "ambient"})
    assert session.execution.auth == EnvTokenAuth(token="ambient")
    assert session.identity == GitHubIdentity("octocat")
    assert [(call.endpoint, call.token) for call in fake_gh.calls("GET")] == [("user", "ambient")]
    assert fake_gh.calls("POST") == []

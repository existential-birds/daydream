from __future__ import annotations

from typing import TYPE_CHECKING

import pytest

from daydream import github_app as app
from daydream.git.models import EnvTokenAuth
from daydream.github_app import AppCredentials, GitHubAppError
from tests.harness.git_helpers import generate_rsa_pem

if TYPE_CHECKING:
    from pathlib import Path

    from tests.harness.fake_gh import FakeGitHubClient

_TEST_PEM = generate_rsa_pem()
_APP_ENV = {"DAYDREAM_APP_ID": "12345", "DAYDREAM_APP_PRIVATE_KEY": _TEST_PEM}
_CONVERSION = "app-manifests/abc123/conversions"


def test_app_credentials_and_read_only_sessions(fake_gh: FakeGitHubClient, tmp_path: Path) -> None:
    for env in ({"DAYDREAM_APP_PRIVATE_KEY": "x"}, {"DAYDREAM_APP_ID": "not-an-int", "DAYDREAM_APP_PRIVATE_KEY": "x"}):
        with pytest.raises(ValueError, match="DAYDREAM_APP_ID"):
            app.resolve_credentials(env)
    assert "private-key-secret" not in repr(AppCredentials(app_id=1, private_key="private-key-secret"))
    fake_gh.set_response("GET", "app/installations", [{"id": 1, "account": {"login": "other"}}])
    with pytest.raises(GitHubAppError) as excinfo:
        app.resolve_run_identity(tmp_path, "myorg/myrepo", is_posting=True, base_environment=_APP_ENV)
    assert (str(excinfo.value), excinfo.value.__cause__) == ("App token resolution failed", None)
    fake_gh.set_response("GET", "app", {"__error__": "HTTP 401: Bad credentials"})
    with pytest.raises(GitHubAppError, match="HTTP 401"):
        app.get_app_metadata(AppCredentials(app_id=42, private_key=_TEST_PEM))
    for payload, match in [({"pem": "PEM-SECRET", "slug": "b"}, "id$"), ({"id": 42}, "pem$"),
                           ({"__error__": "HTTP 404"}, "404")]:
        fake_gh.set_response("POST", _CONVERSION, payload)
        with pytest.raises(GitHubAppError, match=match) as failure:
            app.exchange_manifest_code("abc123")
        assert "PEM-SECRET" not in str(failure.value)
    fake_gh.set_response("POST", _CONVERSION, {"id": 42, "pem": "PEM", "slug": "acme-bot"})
    assert app.exchange_manifest_code("abc123") == (AppCredentials(app_id=42, private_key="PEM"), "acme-bot")
    with pytest.raises(GitHubAppError, match="DAYDREAM_APP_PRIVATE_KEY"):
        app.resolve_run_identity(tmp_path, None, is_posting=False, base_environment={"DAYDREAM_APP_ID": "12345"})
    fake_gh.set_response("GET", "user", {"login": "octocat"})
    session = app.resolve_run_identity(tmp_path, "acme/widgets", is_posting=False,
                                       base_environment={**_APP_ENV, "GH_TOKEN": "ambient"})
    assert (session.execution.auth, session.identity, fake_gh.calls("GET")[-1].endpoint,
            len(fake_gh.calls("POST"))) == (EnvTokenAuth(token="ambient"), app.GitHubIdentity("octocat"), "user", 4)

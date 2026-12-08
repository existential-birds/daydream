"""Real Git/gh setup tests; only the live browser and manifest code exchange are replaced."""

import html
import json
import re
import urllib.request
from typing import TYPE_CHECKING

import pytest

import daydream
from daydream import bot_setup, config, github_app
from daydream.git.repo import GitRepo
from daydream.github_app import APP_ID_ENV, APP_PRIVATE_KEY_ENV, AppCredentials, GitHubAppError
from daydream.templates import render_workflow, workflow_template_files
from tests.harness.git_helpers import commit as _commit, git as _git
from tests.harness.rsa import generate_rsa_pem
from tests.harness.scripts import cli_main

if TYPE_CHECKING:
    from pathlib import Path

    from tests.harness.fake_gh import FakeGitHubClient

# The running release's tag lookup and the commit it resolves to.
_RELEASE_TAG = f"repos/existential-birds/daydream/commits/refs/tags/v{daydream.__version__}"
_RELEASE_COMMIT = "0123456789abcdef0123456789abcdef01234567"


def _install_workflows(
    repo: Path,
    *,
    drift: tuple[str, str, str] | None = None,
    commit: str = _RELEASE_COMMIT,
    push: bool = True,
) -> Path:
    """Commit and optionally push packaged workflows pinned to ``commit``, with one anchor-checked drift."""
    workflows_dir = repo / ".github/workflows"
    workflows_dir.mkdir(parents=True)
    for template in workflow_template_files():
        content = render_workflow(template, commit)
        if drift is not None and template.name == drift[0]:
            assert drift[1] in content, f"{template.name}: anchor no longer present"
            content = content.replace(drift[1], drift[2], 1)
        (workflows_dir / template.name).write_text(content)
    _git(repo, "add", ".github/workflows")
    _commit(repo, "add workflows")
    if push:
        _git(repo, "push", "origin", "main")
    return workflows_dir


def test_manifest_handshake_exchanges_callback_code_unchanged_or_cancels(monkeypatch: pytest.MonkeyPatch) -> None:
    """The served manifest requests the packaged permissions and events; the callback code reaches the
    exchange unchanged, and a callback without a code (user declined) never exchanges.
    """
    exchanged: list[str] = []
    pages: list[str] = []
    no_proxy = urllib.request.build_opener(urllib.request.ProxyHandler({}))

    def _exchange(code: str) -> tuple[AppCredentials, str]:
        exchanged.append(code)
        return AppCredentials(7, "-----BEGIN-----\n"), "acme-bot"

    def _browser(callback_query: str) -> object:
        def _open(url: str) -> bool:
            pages.append(no_proxy.open(url).read().decode())
            pages.append(no_proxy.open(f"{url}callback{callback_query}").read().decode())
            return True

        return _open

    monkeypatch.setattr("daydream.github_app.exchange_manifest_code", _exchange)
    monkeypatch.setattr("daydream.github_app.webbrowser.open", _browser("?code=codeXYZ"))
    assert github_app.register_app_via_manifest(org="acme") == (AppCredentials(7, "-----BEGIN-----\n"), "acme-bot")
    assert exchanged == ["codeXYZ"]
    assert "action='https://github.com/organizations/acme/settings/apps/new'" in pages[0]
    form_value = re.search(r"name='manifest' value='([^']*)'", pages[0])
    assert form_value is not None
    manifest = json.loads(html.unescape(form_value[1]))
    assert manifest["default_events"] == ["issue_comment", "workflow_run"]
    assert manifest["default_permissions"]["issues"] == "write"
    assert manifest["public"] is False
    assert "App created" in pages[1]

    monkeypatch.setattr("daydream.github_app.webbrowser.open", _browser(""))

    with pytest.raises(GitHubAppError, match="cancelled"):
        github_app.register_app_via_manifest(org=None)
    assert exchanged == ["codeXYZ"]
    assert "cancelled" in pages[3]


def test_land_workflows_is_a_noop_when_all_present(fake_gh: FakeGitHubClient, repo_with_origin: Path) -> None:
    """Matching templates return None without creating a branch or PR."""
    _install_workflows(repo_with_origin, push=False)
    default = GitRepo(repo_with_origin).default_branch()

    assert bot_setup.land_workflows(repo_with_origin, branch="daydream/setup-bot", commit=_RELEASE_COMMIT) is None
    assert GitRepo(repo_with_origin).current_branch() == default
    assert not GitRepo(repo_with_origin).ref_exists("origin/daydream/setup-bot")
    assert fake_gh.calls("POST") == []


def test_verify_reports_missing_elements_then_passes_when_repaired(
    fake_gh: FakeGitHubClient,
    repo_with_origin: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """The read-only doctor names each missing element and its remediation until external repair.

    Workflows from another Daydream release match their own pin's rendering without a release lookup.
    """
    monkeypatch.setattr(bot_setup, "run_setup", lambda *_a, **_kw: pytest.fail("--verify must remain read-only"))
    fake_gh.set_response("secrets", value=["DAYDREAM_APP_ID", "ANTHROPIC_API_KEY"])
    fake_gh.set_response("variables", value=[])
    fake_gh.set_response("GET", "app/installations", [{"account": {"login": "o"}}])
    fake_gh.set_response("GET", "/app", value={"permissions": dict(config.APP_PERMISSIONS), "slug": "acme-bot"})

    assert cli_main(["setup", str(repo_with_origin), "--repo", "o/r", "--verify"]) == 1
    incomplete = " ".join(capsys.readouterr().out.replace("║", " ").split())
    assert "Missing secret(s): DAYDREAM_APP_PRIVATE_KEY" in incomplete
    assert "gh secret set <NAME> --repo o/r" in incomplete
    assert "Missing variable DAYDREAM_BOT_HANDLE" in incomplete
    assert "gh variable set DAYDREAM_BOT_HANDLE --repo o/r" in incomplete
    assert "Skipped: no local App credentials" in incomplete
    assert "Missing workflow file(s):" in incomplete
    assert all(name in incomplete for name in ("daydream-review.yml", "daydream-command.yml", "daydream-post.yml"))
    assert "Out of date workflow file(s)" not in incomplete

    _install_workflows(repo_with_origin, commit="f" * 40)
    fake_gh.set_response("secrets", value=list(config.SETUP_SECRET_NAMES))
    fake_gh.set_response("variables", value=[config.BOT_HANDLE_VAR])
    monkeypatch.setenv(APP_ID_ENV, "7")
    monkeypatch.setenv(APP_PRIVATE_KEY_ENV, generate_rsa_pem())
    checks = bot_setup.run_verify(repo_with_origin, scope=bot_setup.RepoScope("o/r"))
    assert all(check.status == "passed" for check in checks)
    assert checks[-1] == bot_setup.Check(
        "workflows", "passed", "All workflow files match the packaged templates on 'main'."
    )
    assert fake_gh.calls("GET", "/app/installations")
    assert fake_gh.calls("GET", _RELEASE_TAG) == []
    assert fake_gh.secret_set_calls() == []
    assert fake_gh.variable_set_calls() == []


@pytest.mark.parametrize(
    ("target", "old", "new"),
    [
        pytest.param("daydream-review.yml", "ANTHROPIC_API_KEY", "OPENAI_API_KEY", id="customized"),
        pytest.param("daydream-post.yml", _RELEASE_COMMIT, "DAYDREAM_RELEASE_COMMIT", id="unpinned"),
    ],
)
@pytest.mark.usefixtures("fake_gh")
def test_verify_fails_any_workflow_differing_from_its_template(
    repo_with_origin: Path, target: str, old: str, new: str
) -> None:
    """Customized and unpinned workflows are out of date; only exact template renderings pass."""
    _install_workflows(repo_with_origin, drift=(target, old, new))

    checks = bot_setup.run_verify(repo_with_origin, scope=bot_setup.OrgScope("o"))
    assert not bot_setup.print_verify_result(checks)
    workflows = checks[-1]
    assert workflows.status == "failed"
    assert workflows.detail.startswith(
        f"Workflow check failed on 'main': Out of date workflow file(s): .github/workflows/{target} — run"
    )


def test_land_workflows_warns_before_overwriting_customized_workflow(
    fake_gh: FakeGitHubClient,
    repo_with_origin: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """land_workflows warns that customization is unsupported before replacing it."""
    workflows_dir = _install_workflows(
        repo_with_origin,
        drift=("daydream-review.yml", "ANTHROPIC_API_KEY", "OPENAI_API_KEY"),
        push=False,
    )
    warnings: list[str] = []
    monkeypatch.setattr("daydream.bot_setup.print_warning", lambda _console, msg: warnings.append(msg))
    fake_gh.set_response("POST", "repos/o/r/pulls", {"html_url": "https://github.com/o/r/pull/5"})

    review_template = next(t for t in workflow_template_files() if t.name == "daydream-review.yml")
    url = bot_setup.land_workflows(
        repo_with_origin, branch="daydream/setup-bot", commit=_RELEASE_COMMIT, repository="o/r"
    )

    assert url == "https://github.com/o/r/pull/5"
    assert any("daydream-review.yml" in w and "intentionally unsupported" in w for w in warnings)
    assert (workflows_dir / "daydream-review.yml").read_text() == render_workflow(review_template, _RELEASE_COMMIT)


def test_setup_verb_full_auto_deposits_secrets_and_opens_pr(
    fake_gh: FakeGitHubClient,
    repo_with_origin: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """Run the setup CLI with real Git/gh and a minted PEM; replace only the browser exchange.

    Without ANTHROPIC_API_KEY on a TTY, the key is read hidden and deposited stripped.
    """
    pem = generate_rsa_pem()
    registered: list[str | None] = []

    def _register(*, org: str | None) -> tuple[AppCredentials, str]:
        registered.append(org)
        return AppCredentials(7, pem), "acme-bot"

    monkeypatch.setattr("daydream.bot_setup.register_app_via_manifest", _register)
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    monkeypatch.setattr("daydream.bot_setup.sys.stdin.isatty", lambda: True)
    monkeypatch.setattr("daydream.bot_setup.getpass.getpass", lambda _prompt: "  sk-ant-typed  ")
    # App already installed on the owner → the Install-click wait is satisfied.
    fake_gh.set_response("GET", "app/installations", [{"account": {"login": "o"}}])
    fake_gh.set_response("POST", "repos/o/r/pulls", {"html_url": "https://github.com/o/r/pull/5"})

    # A build whose version has no release tag refuses before registering or depositing anything.
    assert cli_main(["setup", str(repo_with_origin), "--repo", "o/r"]) == 1
    refused = " ".join(capsys.readouterr().out.replace("║", " ").split())
    assert f"Could not resolve Daydream release tag v{daydream.__version__}" in refused
    assert "run setup from a released Daydream" in refused
    assert registered == []
    assert fake_gh.secret_set_calls() == []

    fake_gh.set_response("GET", _RELEASE_TAG, value={"sha": _RELEASE_COMMIT})
    code = cli_main(["setup", str(repo_with_origin), "--repo", "o/r"])

    assert code == 0
    assert registered == [None]
    secrets = {c.name: c.stdin for c in fake_gh.secret_set_calls()}
    assert secrets.keys() == set(config.SETUP_SECRET_NAMES)
    assert secrets["ANTHROPIC_API_KEY"] == "sk-ant-typed"
    variable = fake_gh.variable_set_calls()[-1]
    assert variable.name == config.BOT_HANDLE_VAR
    assert (variable.repo, variable.stdin) == ("o/r", "acme-bot")
    wf = repo_with_origin / ".github/workflows"
    # Producer and poster install the release that ran setup, at its tag's commit.
    assert {p.name: re.findall(r"existential-birds/daydream@(\S+)", p.read_text()) for p in wf.glob("*.yml")} == {
        "daydream-review.yml": [_RELEASE_COMMIT],
        "daydream-post.yml": [_RELEASE_COMMIT],
        "daydream-command.yml": [],
    }
    # The bot goes live on merge: a reviewable PR was opened on a non-default branch.
    assert [call.payload["head"] for call in fake_gh.calls("POST", "repos/o/r/pulls")] == ["daydream/setup-bot"]
    assert GitRepo(repo_with_origin).ref_exists("origin/daydream/setup-bot")
    assert GitRepo(repo_with_origin).current_branch() != GitRepo(repo_with_origin).default_branch()
    assert "https://github.com/o/r/pull/5" in capsys.readouterr().out


def test_setup_fails_cleanly_when_key_absent_and_noninteractive(
    fake_gh: FakeGitHubClient,
    repo_with_origin: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A missing key with non-TTY input must fail before registration or secret deposit."""
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    monkeypatch.setattr("daydream.bot_setup.sys.stdin.isatty", lambda: False)
    monkeypatch.setattr("daydream.bot_setup.getpass.getpass", lambda *_: pytest.fail("non-TTY setup must not prompt"))
    monkeypatch.setattr(
        "daydream.bot_setup.register_app_via_manifest",
        lambda **_: pytest.fail("registration must not run before the key pre-flight passes"),
    )

    assert cli_main(["setup", str(repo_with_origin), "--repo", "o/r"]) == 1
    assert fake_gh.secret_set_calls() == []

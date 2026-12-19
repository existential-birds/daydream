"""Real Git/gh setup tests; only the live browser and manifest code exchange are replaced."""
from __future__ import annotations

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
from tests.harness.git_helpers import commit as _commit, generate_rsa_pem, git as _git
from tests.harness.specs import cli_main

if TYPE_CHECKING:
    from pathlib import Path

    from tests.harness.fake_gh import FakeGitHubClient
_RELEASE_TAG = f"repos/existential-birds/daydream/commits/refs/tags/v{daydream.__version__}"
_RELEASE_COMMIT = "0123456789abcdef0123456789abcdef01234567"
def _install_workflows(repo: Path, *, drift: tuple[str, str, str] | None = None, commit: str = _RELEASE_COMMIT,
                       push: bool = True) -> Path:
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
    exchanged, pages = [], []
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
    assert "action='https://github.com/organizations/acme/settings/apps/new'" in pages[0]
    form_value = re.search(r"name='manifest' value='([^']*)'", pages[0])
    assert form_value is not None
    manifest = json.loads(html.unescape(form_value[1]))
    assert (exchanged, manifest["default_events"], manifest["default_permissions"]["issues"],
            "App created" in pages[1]) == (["codeXYZ"], ["issue_comment", "workflow_run"], "write", True)
    assert manifest["public"] is False
    monkeypatch.setattr("daydream.github_app.webbrowser.open", _browser(""))
    with pytest.raises(GitHubAppError, match="cancelled"):
        github_app.register_app_via_manifest(org=None)
    assert (exchanged, "cancelled" in pages[3]) == (["codeXYZ"], True)
def test_verify_reports_missing_elements_then_passes_when_repaired(
    fake_gh: FakeGitHubClient, repo_with_origin: Path, monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    monkeypatch.setattr(bot_setup, "run_setup", lambda *_a, **_kw: pytest.fail("--verify must remain read-only"))
    fake_gh.set_response("secrets", value=["DAYDREAM_APP_ID", "ANTHROPIC_API_KEY"])
    fake_gh.set_response("variables", value=[])
    fake_gh.set_response("GET", "app/installations", [{"account": {"login": "o"}}])
    fake_gh.set_response("GET", "/app", value={"permissions": dict(config.APP_PERMISSIONS), "slug": "acme-bot"})
    assert cli_main(["setup", str(repo_with_origin), "--repo", "o/r", "--verify"]) == 1
    incomplete = " ".join(capsys.readouterr().out.replace("║", " ").split())
    assert all(p in incomplete for p in (
        "Missing secret(s): DAYDREAM_APP_PRIVATE_KEY", "gh secret set <NAME> --repo o/r",
        "Missing variable DAYDREAM_BOT_HANDLE", "gh variable set DAYDREAM_BOT_HANDLE --repo o/r",
        "Skipped: no local App credentials", "Missing workflow file(s):", "daydream-review.yml",
        "daydream-command.yml", "daydream-post.yml"))
    assert "Out of date workflow file(s)" not in incomplete
    _install_workflows(repo_with_origin, commit="f" * 40)
    fake_gh.set_response("secrets", value=list(config.SETUP_SECRET_NAMES))
    fake_gh.set_response("variables", value=[config.BOT_HANDLE_VAR])
    monkeypatch.setenv(APP_ID_ENV, "7")
    monkeypatch.setenv(APP_PRIVATE_KEY_ENV, generate_rsa_pem())
    checks = bot_setup.run_verify(repo_with_origin, scope=bot_setup.RepoScope("o/r"))
    assert all(c.status == "passed" for c in checks)
    assert (checks[-1], fake_gh.calls("GET", "/app/installations") != [], fake_gh.calls("GET", _RELEASE_TAG),
            fake_gh.secret_set_calls(), fake_gh.variable_set_calls()) == (
        bot_setup.Check("workflows", "passed", "All workflow files match the packaged templates on 'main'."),
        True, [], [], [])
@pytest.mark.parametrize(("target", "old", "new"), [
    pytest.param("daydream-review.yml", "ANTHROPIC_API_KEY", "OPENAI_API_KEY", id="customized"),
    pytest.param("daydream-post.yml", _RELEASE_COMMIT, "DAYDREAM_RELEASE_COMMIT", id="unpinned")])
@pytest.mark.usefixtures("fake_gh")
def test_verify_fails_any_workflow_differing_from_its_template(
    repo_with_origin: Path, target: str, old: str, new: str,
) -> None:
    _install_workflows(repo_with_origin, drift=(target, old, new))
    checks = bot_setup.run_verify(repo_with_origin, scope=bot_setup.OrgScope("o"))
    assert not bot_setup.print_verify_result(checks)
    assert (checks[-1].status, checks[-1].detail.startswith(
        f"Workflow check failed on 'main': Out of date workflow file(s): .github/workflows/{target} — run")) == (
        "failed", True)
def test_land_workflows_skips_matching_files_and_warns_before_overwriting_a_customized_one(
    fake_gh: FakeGitHubClient, repo_with_origin: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    workflows_dir = _install_workflows(repo_with_origin, push=False)
    git = GitRepo(repo_with_origin)
    default = git.default_branch()
    assert bot_setup.land_workflows(repo_with_origin, branch="daydream/setup-bot", commit=_RELEASE_COMMIT) is None
    assert (git.current_branch(), git.ref_exists("origin/daydream/setup-bot"), fake_gh.calls("POST")) == (
        default, False, [])
    review = workflows_dir / "daydream-review.yml"
    review.write_text(review.read_text().replace("ANTHROPIC_API_KEY", "OPENAI_API_KEY", 1))
    _git(repo_with_origin, "commit", "-qam", "customize review")
    warnings: list[str] = []
    monkeypatch.setattr("daydream.bot_setup.print_warning", lambda _console, msg: warnings.append(msg))
    fake_gh.set_response("POST", "repos/o/r/pulls", {"html_url": "https://github.com/o/r/pull/5"})
    review_template = next(t for t in workflow_template_files() if t.name == "daydream-review.yml")
    url = bot_setup.land_workflows(repo_with_origin, branch="daydream/setup-bot", commit=_RELEASE_COMMIT,
                                   repository="o/r")
    assert (url, review.read_text() == render_workflow(review_template, _RELEASE_COMMIT),
            any("daydream-review.yml" in w and "intentionally unsupported" in w for w in warnings)) == (
        "https://github.com/o/r/pull/5", True, True)
def test_setup_verb_full_auto_deposits_secrets_and_opens_pr(
    fake_gh: FakeGitHubClient, repo_with_origin: Path, monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    pem, registered = generate_rsa_pem(), []
    def _register(*, org: str | None) -> tuple[AppCredentials, str]:
        registered.append(org)
        return AppCredentials(7, pem), "acme-bot"
    monkeypatch.setattr("daydream.bot_setup.register_app_via_manifest", _register)
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    monkeypatch.setattr("daydream.bot_setup.sys.stdin.isatty", lambda: False)
    monkeypatch.setattr("daydream.bot_setup.getpass.getpass", lambda *_: pytest.fail("non-TTY setup must not prompt"))
    assert cli_main(["setup", str(repo_with_origin), "--repo", "o/r"]) == 1
    assert "ANTHROPIC_API_KEY missing" in capsys.readouterr().out
    monkeypatch.setattr("daydream.bot_setup.sys.stdin.isatty", lambda: True)
    monkeypatch.setattr("daydream.bot_setup.getpass.getpass", lambda _prompt: "  sk-ant-typed  ")
    fake_gh.set_response("GET", "app/installations", [{"account": {"login": "o"}}])
    fake_gh.set_response("POST", "repos/o/r/pulls", {"html_url": "https://github.com/o/r/pull/5"})
    assert cli_main(["setup", str(repo_with_origin), "--repo", "o/r"]) == 1
    refused = " ".join(capsys.readouterr().out.replace("║", " ").split())
    assert (f"Could not resolve Daydream release tag v{daydream.__version__}" in refused,
            "run setup from a released Daydream" in refused, registered, fake_gh.secret_set_calls()) == (
        True, True, [], [])
    fake_gh.set_response("GET", _RELEASE_TAG, value={"sha": _RELEASE_COMMIT})
    assert cli_main(["setup", str(repo_with_origin), "--repo", "o/r"]) == 0
    secrets = {c.name: c.stdin for c in fake_gh.secret_set_calls()}
    variable = fake_gh.variable_set_calls()[-1]
    assert (registered, secrets.keys() == set(config.SETUP_SECRET_NAMES), secrets["ANTHROPIC_API_KEY"],
            variable.name, variable.repo, variable.stdin) == ([None], True, "sk-ant-typed", config.BOT_HANDLE_VAR,
                                                              "o/r", "acme-bot")
    wf = repo_with_origin / ".github/workflows"
    assert {p.name: re.findall(r"existential-birds/daydream@(\S+)", p.read_text()) for p in wf.glob("*.yml")} == {
        "daydream-review.yml": [_RELEASE_COMMIT], "daydream-post.yml": [_RELEASE_COMMIT], "daydream-command.yml": []}
    assert ([c.payload["head"] for c in fake_gh.calls("POST", "repos/o/r/pulls")], "https://github.com/o/r/pull/5"
            in capsys.readouterr().out, GitRepo(repo_with_origin).ref_exists("origin/daydream/setup-bot"),
            GitRepo(repo_with_origin).current_branch() != GitRepo(repo_with_origin).default_branch()) == (
        ["daydream/setup-bot"], True, True, True)

"""Real Git/gh setup tests; only the live browser exchange is replaced."""
import re
from typing import TYPE_CHECKING

import pytest

import daydream
from daydream import bot_manifest, bot_setup, config
from daydream.git.repo import GitRepo
from daydream.github_app import APP_ID_ENV, APP_PRIVATE_KEY_ENV, AppCredentials, GitHubAppError
from daydream.templates import render_workflow, workflow_template_files
from tests.harness.fake_gh import FakeGh
from tests.harness.git_helpers import commit as _commit, git as _git
from tests.harness.rsa import generate_rsa_pem
from tests.harness.scripts import cli_main

if TYPE_CHECKING:
    from pathlib import Path

# The running release's tag lookup and the commit it resolves to.
_RELEASE_TAG = f"repos/existential-birds/daydream/commits/refs/tags/v{daydream.__version__}"
_RELEASE_COMMIT = "0123456789abcdef0123456789abcdef01234567"


def _install_workflows(
    repo: Path, *, drift: tuple[str, str, str] | None = None, unique: bool = True, message: str = "add workflows",
    push: bool = True,
) -> Path:
    """Commit and optionally push packaged workflows, with one anchor-checked drift.

    ``unique=False`` permits a repeated token but still replaces only its first occurrence.
    """
    workflows_dir = repo / ".github/workflows"
    workflows_dir.mkdir(parents=True)
    for template in workflow_template_files():
        content = render_workflow(template, _RELEASE_COMMIT)
        if drift is not None and template.name == drift[0]:
            if unique:
                assert content.count(drift[1]) == 1, f"{template.name}: anchor no longer present"
            else:
                assert drift[1] in content, f"{template.name}: anchor no longer present"
            content = content.replace(drift[1], drift[2], 1)
        (workflows_dir / template.name).write_text(content)
    _git(repo, "add", ".github/workflows")
    _commit(repo, message)
    if push:
        _git(repo, "push", "origin", "main")
    return workflows_dir


def test_app_manifest_and_callback_listener_exchange_code_unchanged_or_cancel(monkeypatch: pytest.MonkeyPatch) -> None:
    """The manifest requests issue write; the callback code reaches the exchange unchanged.

    A missing code (user declined) never exchanges.
    """
    manifest = bot_manifest._manifest_payload(redirect_url="http://localhost:8080/callback",)
    assert manifest["default_events"] == ["issue_comment", "workflow_run"]
    assert isinstance(manifest["default_permissions"], dict) and manifest["default_permissions"]["issues"] == "write"
    captured: dict[str, object] = {}

    def fake_exchange(code: str) -> tuple[AppCredentials, str]:
        captured.update(code=code)
        return AppCredentials(7, "-----BEGIN-----\n"), "acme-bot"

    monkeypatch.setattr("daydream.bot_manifest.exchange_manifest_code", fake_exchange)
    listener = bot_manifest._ManifestListener(org=None)
    creds, actual_slug = listener._handle_code("codeXYZ")
    assert captured == {"code": "codeXYZ"}
    assert creds.app_id == 7
    assert creds.private_key == "-----BEGIN-----\n"
    assert actual_slug == "acme-bot"
    captured.clear()
    with pytest.raises(GitHubAppError, match="App registration was cancelled"):
        listener._handle_code("")
    with pytest.raises(GitHubAppError, match="App registration was cancelled"):
        listener._handle_code(None)
    assert captured == {}



def test_land_workflows_idempotent_returns_sentinel_when_all_present(fake_gh: FakeGh, repo_with_origin: Path) -> None:
    """Matching templates produce a no-op sentinel distinct from a PR URL, without creating either."""
    wf = repo_with_origin / ".github/workflows"
    wf.mkdir(parents=True)

    for template in workflow_template_files():
        (wf / template.name).write_text(render_workflow(template, _RELEASE_COMMIT))

    default = GitRepo(repo_with_origin).default_branch()
    result = bot_setup.land_workflows(repo_with_origin, branch="daydream/setup-bot", commit=_RELEASE_COMMIT)

    assert result == bot_setup.WORKFLOWS_ALREADY_INSTALLED
    # Sentinel must be distinguishable from a PR URL; no branch/PR side effects.
    assert not result.startswith("http")
    assert GitRepo(repo_with_origin).current_branch() == default
    assert not GitRepo(repo_with_origin).ref_exists("origin/daydream/setup-bot")



def test_verify_healthy_install_passes_all_checks(
    fake_gh: FakeGh, repo_with_origin: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str],
) -> None:
    """The real doctor reports each incomplete installation stage until external repair.

    Workflows pinned to the running release's tag commit match; another release reads them as customized.
    """
    pem = generate_rsa_pem()
    monkeypatch.setattr(bot_setup, "run_setup", lambda *a, **kw: pytest.fail("--verify must remain read-only"))

    fake_gh.set_response("GET", _RELEASE_TAG, value={"sha": _RELEASE_COMMIT})
    fake_gh.serve_secret_list(["DAYDREAM_APP_ID", "ANTHROPIC_API_KEY"])
    fake_gh.serve_variable_list([])
    fake_gh.serve_installations([{"account": {"login": "o"}}])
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

    _install_workflows(repo_with_origin, message="add workflows")
    fake_gh.serve_variable_list([config.BOT_HANDLE_VAR])
    assert cli_main(["setup", str(repo_with_origin), "--repo", "o/r", "--verify"]) == 1
    remaining = " ".join(capsys.readouterr().out.replace("║", " ").split())
    assert "Missing secret(s): DAYDREAM_APP_PRIVATE_KEY" in remaining
    assert "Missing variable" not in remaining
    assert "Missing workflow file(s)" not in remaining

    fake_gh.serve_secret_list(list(config.SETUP_SECRET_NAMES))
    monkeypatch.setenv(APP_ID_ENV, "7")
    monkeypatch.setenv(APP_PRIVATE_KEY_ENV, pem)
    result = bot_setup.run_verify(repo_with_origin, scope=bot_setup.Scope(repo="o/r"))
    assert result.ok is True
    assert all(c.passed for c in result.checks)
    assert result.checks[-1].detail == "All workflow files match on 'main'."
    assert fake_gh.calls("GET", "/app/installations")
    assert fake_gh.secret_set_calls() == []
    assert fake_gh.variable_set_calls() == []

    monkeypatch.setattr(daydream, "__version__", "0.1.0")
    fake_gh.set_response(
        "GET", "repos/existential-birds/daydream/commits/refs/tags/v0.1.0", value={"sha": "f" * 40},
    )
    other_release = bot_setup.run_verify(repo_with_origin, scope=bot_setup.Scope(repo="o/r"))
    assert other_release.ok is True
    assert other_release.checks[-1].detail == (
        "Workflow file(s) on 'main' are customized variants: .github/workflows/daydream-post.yml, "
        ".github/workflows/daydream-review.yml. Customization is intentionally unsupported — `daydream setup` "
        "replaces them with the packaged templates."
    )

@pytest.mark.parametrize(("target", "old", "new"),
    [pytest.param("daydream-review.yml",
            "        type: choice\n        options: [review, sequence, flowchart]\n",
            "        type: string\n",
            id="unbounded-command-input",
        ), pytest.param("daydream-command.yml",
            '            -f approved_head_sha="$HEAD_SHA" \\\n',
            "", id="head-binding-removed",
        ),
    ],
)
def test_verify_rejects_workflow_that_loosens_the_command_contract(
    fake_gh: FakeGh, repo_with_origin: Path, target: str, old: str, new: str
) -> None:
    """Reject automatic PR review, an unbounded command selector, and missing approved-head binding."""

    fake_gh.set_response("GET", _RELEASE_TAG, value={"sha": _RELEASE_COMMIT})
    _install_workflows(repo_with_origin, drift=(target, old, new), message="add loosened workflows")

    result = bot_setup.run_verify(repo_with_origin, scope=bot_setup.Scope(repo="o/r"))
    workflows_check = next(check for check in result.checks if check.name == "workflows")
    assert result.ok is False
    assert workflows_check.passed is False
    assert f"Out of date workflow file(s): .github/workflows/{target}" in workflows_check.detail
    assert "Missing workflow file(s)" not in workflows_check.detail

def test_verify_accepts_customized_workflow_with_intact_gate(fake_gh: FakeGh, repo_with_origin: Path) -> None:
    """A divergent-but-gated workflow (e.g. a different backend) passes with a warning."""
    fake_gh.serve_secret_list(list(config.SETUP_SECRET_NAMES))
    fake_gh.serve_variable_list([config.BOT_HANDLE_VAR])
    fake_gh.set_response("GET", _RELEASE_TAG, value={"sha": _RELEASE_COMMIT})

    _install_workflows(repo_with_origin,
        # Backend-variant customization: the gate (approved_head_sha input,
        # no pull_request trigger) is intact, credential/backend swapped.
        drift=("daydream-review.yml", "ANTHROPIC_API_KEY", "OPENAI_API_KEY"), unique=False,
        message="add customized workflows",
    )

    result = bot_setup.run_verify(repo_with_origin, scope=bot_setup.Scope(repo="o/r"))
    workflows_check = next(check for check in result.checks if check.name == "workflows")
    assert result.ok is True
    assert workflows_check.passed is True
    assert "daydream-review.yml" in workflows_check.detail
    assert "intentionally unsupported" in workflows_check.detail
    # Automatic pull_request review is never an intact gate, whatever else is customized.
    review = (repo_with_origin / ".github/workflows/daydream-review.yml").read_text()
    assert bot_setup._workflow_contract_intact("daydream-review.yml", review)
    assert not bot_setup._workflow_contract_intact(
        "daydream-review.yml", review.replace("on:\n", "on:\n  pull_request:\n", 1))

def test_land_workflows_warns_before_overwriting_customized_workflow(
    fake_gh: FakeGh, repo_with_origin: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """land_workflows warns that customization is unsupported before replacing it."""

    workflows_dir = _install_workflows(
        repo_with_origin, drift=("daydream-review.yml", "ANTHROPIC_API_KEY", "OPENAI_API_KEY"), unique=False,
        message="add customized workflows", push=False,
    )

    warnings: list[str] = []
    monkeypatch.setattr("daydream.bot_setup.print_warning", lambda console, msg: warnings.append(msg))
    fake_gh.set_response("pr-create", value="https://github.com/o/r/pull/5")
    fake_gh.set_response("pr-list", value=[])

    review_template = next(t for t in workflow_template_files() if t.name == "daydream-review.yml")
    url = bot_setup.land_workflows(repo_with_origin, branch="daydream/setup-bot", commit=_RELEASE_COMMIT,
                                   repository="o/r")

    assert url != bot_setup.WORKFLOWS_ALREADY_INSTALLED
    assert any("daydream-review.yml" in w and "intentionally unsupported" in w for w in warnings)
    # The customization was replaced by the packaged template on the branch.
    assert (workflows_dir / "daydream-review.yml").read_text() == render_workflow(review_template, _RELEASE_COMMIT)




def test_setup_verb_full_auto_deposits_secrets_and_opens_pr(
    fake_gh: FakeGh, repo_with_origin: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str],
) -> None:
    """Run the setup CLI with real Git/gh and a minted PEM; replace only the browser exchange."""
    pem = generate_rsa_pem()
    registered: list[str | None] = []

    def _register(*, org: str | None = None) -> tuple[AppCredentials, str]:
        registered.append(org)
        return AppCredentials(7, pem), "acme-bot"

    monkeypatch.setattr("daydream.bot_setup.register_app_via_manifest", _register)
    monkeypatch.setenv("ANTHROPIC_API_KEY", "sk-ant")
    # App already installed on the owner → the Install-click wait is satisfied.
    fake_gh.serve_installations([{"account": {"login": "o"}}])
    fake_gh.set_response("pr-list", value=[])
    fake_gh.set_response("pr-create", value="https://github.com/o/r/pull/5")

    # A build whose version has no release tag refuses before registering or depositing anything.
    assert cli_main(["setup", str(repo_with_origin), "--repo", "o/r"]) == 1
    refused = " ".join(capsys.readouterr().out.replace("║", " ").split())
    assert f"Could not resolve Daydream release tag v{daydream.__version__}" in refused
    assert "run setup from a released Daydream" in refused
    assert registered == [] and fake_gh.secret_set_calls() == []

    fake_gh.set_response("GET", _RELEASE_TAG, value={"sha": _RELEASE_COMMIT})
    code = cli_main(["setup", str(repo_with_origin), "--repo", "o/r"])

    assert code == 0 and registered == [None]
    assert {c.name for c in fake_gh.secret_set_calls()} == set(config.SETUP_SECRET_NAMES)
    variable = fake_gh.variable_set_calls()[-1]
    assert variable.name == config.BOT_HANDLE_VAR
    assert (variable.repo, variable.stdin) == ("o/r", "acme-bot")
    wf = repo_with_origin / ".github/workflows"
    # Producer and poster install the release that ran setup, at its tag's commit.
    assert {p.name: re.findall(r"existential-birds/daydream@(\S+)", p.read_text()) for p in wf.glob("*.yml")} == {
        "daydream-review.yml": [_RELEASE_COMMIT], "daydream-post.yml": [_RELEASE_COMMIT], "daydream-command.yml": [],
    }
    # The bot goes live on merge: a reviewable PR was opened on a non-default branch.
    assert [call.payload["head"] for call in fake_gh.calls("POST", "repos/o/r/pulls")] == ["daydream/setup-bot"]
    assert GitRepo(repo_with_origin).ref_exists("origin/daydream/setup-bot")
    assert GitRepo(repo_with_origin).current_branch() != GitRepo(repo_with_origin).default_branch()
    assert "https://github.com/o/r/pull/5" in capsys.readouterr().out

def test_setup_fails_cleanly_when_key_absent_and_noninteractive(
    fake_gh: FakeGh, repo_with_origin: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A missing key with non-TTY input must fail before registration or secret deposit."""
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    monkeypatch.setattr("daydream.bot_setup.sys.stdin.isatty", lambda: False)
    monkeypatch.setattr("daydream.bot_setup.getpass.getpass", lambda *_: pytest.fail("non-TTY setup must not prompt"))
    register_called = False

    def _fail_register(*, org: str | None = None) -> tuple[AppCredentials, str]:
        nonlocal register_called
        register_called = True
        raise AssertionError("registration must not run before the key pre-flight passes")

    monkeypatch.setattr("daydream.bot_setup.register_app_via_manifest", _fail_register)

    code = cli_main(["setup", str(repo_with_origin), "--repo", "o/r"])

    assert code == 1
    assert register_called is False
    assert fake_gh.secret_set_calls() == []


def test_prompt_for_anthropic_key_reads_hidden_input_and_bot_handle_falls_back(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """On a TTY the seam returns the hidden-entered key, stripped; an org scope names the bot owner."""
    monkeypatch.setattr("daydream.bot_setup.sys.stdin.isatty", lambda: True)
    monkeypatch.setattr("daydream.bot_setup.getpass.getpass", lambda prompt="": "  sk-ant-typed  ")
    assert bot_setup._prompt_for_anthropic_key() == "sk-ant-typed"
    assert bot_setup._bot_handle_for(None, bot_setup.Scope(org="acme-org")) == "acme-org"

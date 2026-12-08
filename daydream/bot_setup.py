"""Register, configure, and verify the self-hosted review bot behind ``daydream setup``."""

from __future__ import annotations

import getpass
import os
import re
import shutil
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import assert_never

import daydream
from daydream import config
from daydream.agent import console
from daydream.git.github import GitHubClient, open_pull_requests, repository_from_git, set_secret
from daydream.git.models import GitError, GitHubHTTPError, RepoId
from daydream.git.repo import GitRepo
from daydream.github_app import (
    APP_ID_ENV,
    APP_PRIVATE_KEY_ENV,
    AppCredentials,
    GitHubAppError,
    get_app_metadata,
    installations,
    register_app_via_manifest,
    resolve_credentials,
)
from daydream.review_publish.models import DAYDREAM_REPO_URL
from daydream.templates import render_workflow, workflow_template_files
from daydream.ui import print_error, print_info, print_success, print_warning

_SETUP_BRANCH = "daydream/setup-bot"
_WORKFLOWS_DIR = ".github/workflows"
_PR_TITLE = "Add Daydream review-bot workflows"
_PR_BODY = (
    "Adds the Daydream self-hosted review-bot GitHub Actions workflows.\n\n"
    "These workflows run code review in your own Actions runners under your GitHub App identity. "
    "Review the setup guide (`docs/self-hosted-bot-setup.md`, including its *Security model*) before merging.\n\n"
    "After merging, a trusted maintainer can request a head-bound review by commenting `@<bot> review`."
)
_NO_CREDS = f"Skipped: no local App credentials ({APP_ID_ENV}/{APP_PRIVATE_KEY_ENV})"
_LEVELS = {"none": 0, "read": 1, "write": 2, "admin": 3}

@dataclass(frozen=True)
class RepoScope:
    """Repository-level Actions secrets and variables; ``repo`` is an ``owner/repo`` slug."""

    repo: str

    @property
    def path(self) -> str:
        return f"repos/{self.repo}"

    @property
    def owner(self) -> str:
        return self.repo.partition("/")[0]


@dataclass(frozen=True)
class OrgScope:
    """Organization-level Actions secrets and variables."""

    org: str

    @property
    def path(self) -> str:
        return f"orgs/{self.org}"

    @property
    def owner(self) -> str:
        return self.org


Scope = RepoScope | OrgScope


def _names(scope: Scope, kind: str) -> set[str]:
    """Actions secret or variable names at ``scope``; values never leave GitHub."""
    rows = GitHubClient().paginate(f"/{scope.path}/actions/{kind}", envelope=kind)
    return {row["name"] for row in rows if isinstance(row, dict) and isinstance(row.get("name"), str)}


def _installed_on(owner: str, creds: AppCredentials) -> bool:
    """Read App installations under JWT authentication; GitError propagates."""
    return owner in {(inst.get("account") or {}).get("login") for inst in installations(creds)}


def _release_commit() -> str:
    """Resolve this release's ``v<version>`` tag to the full commit SHA installed workflows pin."""
    tag, slug = f"v{daydream.__version__}", DAYDREAM_REPO_URL.removeprefix("https://github.com/")
    endpoint = f"repos/{slug}/commits/refs/tags/{tag}"
    try:
        commit = GitHubClient().get(endpoint)
    except GitError as exc:
        raise GitError(
            f"Could not resolve Daydream release tag {tag} on {slug} to a commit: {exc}. Setup pins the bot "
            "workflows to the commit of the release that runs it, so a development build without a release tag "
            "cannot install them: run setup from a released Daydream (check out a release tag before "
            "`uv tool install`)."
        ) from exc
    sha = commit.get("sha") if isinstance(commit, dict) else None
    if not isinstance(sha, str) or not re.fullmatch(r"[0-9a-f]{40}", sha):
        raise GitError(f"GitHub {endpoint} returned no full commit SHA")
    return sha


def land_workflows(repo_dir: Path, *, branch: str, commit: str, repository: str | None = None) -> str | None:
    """Commit changed packaged workflows pinned to ``commit`` on ``branch``; return the PR URL, or None if all match.

    Customized files are replaced with a warning. The PR opens on ``repository``, else the checkout's repository.
    """
    copied: list[Path] = []
    for template in workflow_template_files():
        target, content = repo_dir / _WORKFLOWS_DIR / template.name, render_workflow(template, commit)
        if target.exists() and target.read_text() == content:
            continue
        if target.exists():
            print_warning(console, f"{_WORKFLOWS_DIR}/{template.name} is a customized workflow — customization is "
                          "intentionally unsupported and it will be replaced by the packaged template.")
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(content)
        copied.append(Path(_WORKFLOWS_DIR) / template.name)
    if not copied:
        return None
    git = GitRepo(repo_dir)
    repo_id = RepoId.parse(repository) if repository is not None else repository_from_git(repo_dir)
    if repo_id is None:
        raise GitError("Cannot determine the GitHub repository of this checkout to open the workflow PR")
    base = git.default_branch()
    (git.checkout_branch if git.branch_exists(branch) else git.create_branch)(branch)
    git.stage_paths(copied)
    git.commit_staged(_PR_TITLE)
    git.push_branch(branch)
    client = GitHubClient()
    if existing := open_pull_requests(client, repo_id, branch):
        return existing[0].html_url
    pull = {"head": branch, "base": base, "title": _PR_TITLE, "body": _PR_BODY}
    return str(client.post(f"/repos/{repo_id.slug}/pulls", pull)["html_url"])


@dataclass(frozen=True)
class _CheckResult:
    name: str
    detail: str


class CheckPassed(_CheckResult):
    """A required condition holds."""


class CheckFailed(_CheckResult):
    """A required condition fails; ``detail`` names the remediation."""


class CheckSkipped(_CheckResult):
    """An optional check could not run; it never fails verification."""


Check = CheckPassed | CheckFailed | CheckSkipped


def _check_app(scope: Scope, creds: AppCredentials | None) -> Check:
    if creds is None:
        return CheckSkipped("app_installed", f"{_NO_CREDS} to read installations.")
    try:
        if _installed_on(scope.owner, creds):
            return CheckPassed("app_installed", f"App is installed on '{scope.owner}'.")
    except GitError as exc:
        return CheckFailed("app_installed", f"Could not read App installations: {exc}. Confirm the App credentials.")
    return CheckFailed(
        "app_installed",
        f"App is not installed on '{scope.owner}'. Install it via "
        "https://github.com/settings/installations (or the org's settings).",
    )


def _check_secrets(scope: Scope) -> Check:
    try:
        secrets, variables = _names(scope, "secrets"), _names(scope, "variables")
    except GitError as exc:
        return CheckFailed("secrets", f"Could not list secrets/variables: {exc}. Confirm gh is authenticated.")
    flag = f"--repo {scope.repo}" if isinstance(scope, RepoScope) else f"--org {scope.org}"
    problems: list[str] = []
    if missing := [name for name in config.SETUP_SECRET_NAMES if name not in secrets]:
        problems.append(f"Missing secret(s): {', '.join(missing)} — set via `gh secret set <NAME> {flag}`.")
    if config.BOT_HANDLE_VAR not in variables:
        problems.append(
            f"Missing variable {config.BOT_HANDLE_VAR} — set via `gh variable set {config.BOT_HANDLE_VAR} {flag}`."
        )
    if problems:
        return CheckFailed("secrets", " ".join(problems))
    return CheckPassed("secrets", f"All {len(config.SETUP_SECRET_NAMES)} secrets and {config.BOT_HANDLE_VAR} are set.")


def _check_permissions(creds: AppCredentials | None) -> Check:
    if creds is None:
        return CheckSkipped("permissions", f"{_NO_CREDS} to read App permissions.")
    try:
        granted = get_app_metadata(creds).get("permissions") or {}
    except GitHubAppError as exc:
        return CheckFailed("permissions", f"Could not read App permissions: {exc}. Confirm the App credentials.")
    missing = [
        f"{name}={level}"
        for name, level in config.APP_PERMISSIONS.items()
        if _LEVELS.get(granted.get(name, "none"), 0) < _LEVELS[level]
    ]
    if not missing:
        return CheckPassed("permissions", "App grants all required permissions.")
    return CheckFailed(
        "permissions",
        f"App is missing required permission(s): {', '.join(missing)}. Update the "
        "App's permissions in its GitHub settings and re-accept the install.",
    )


def _check_workflows(repo_dir: Path) -> Check:
    """Compare each default-branch workflow byte-for-byte with its template rendered at the file's own pin.

    Any edit fails; a file another Daydream release installed passes while its template is unchanged.
    """
    git = GitRepo(repo_dir)
    try:
        base = git.default_branch()
    except GitError as exc:
        return CheckFailed("workflows", f"Could not resolve the default branch: {exc}.")
    missing, outdated = [], []
    for template in workflow_template_files():
        path = f"{_WORKFLOWS_DIR}/{template.name}"
        try:
            installed = git.show(f"origin/{base}", path)
        except GitError:
            missing.append(path)
            continue
        pin = re.search(rb"/daydream@([0-9a-f]{40})", installed)
        if installed != render_workflow(template, pin[1].decode() if pin else "").encode():
            outdated.append(path)
    problems = [
        f"{label}: {', '.join(paths)}"
        for label, paths in (("Missing workflow file(s)", missing), ("Out of date workflow file(s)", outdated))
        if paths
    ]
    if problems:
        return CheckFailed(
            "workflows",
            f"Workflow check failed on '{base}': {'; '.join(problems)} — run "
            "`daydream setup` (or merge the setup PR) to install the packaged versions.",
        )
    return CheckPassed("workflows", f"All workflow files match the packaged templates on '{base}'.")


def run_verify(repo_dir: Path, *, scope: Scope) -> tuple[Check, ...]:
    """Read installation, secret/variable, permission and workflow state; never mutates."""
    creds = resolve_credentials()
    return _check_app(scope, creds), _check_secrets(scope), _check_permissions(creds), _check_workflows(repo_dir)


def print_verify_result(checks: tuple[Check, ...]) -> bool:
    """Render each check and return whether none failed."""
    ok = True
    for check in checks:
        match check:
            case CheckPassed(name=name, detail=detail):
                print_success(console, f"[{name}] {detail}")
            case CheckSkipped(name=name, detail=detail):
                print_info(console, f"[{name}] {detail}")
            case CheckFailed(name=name, detail=detail):
                ok = False
                print_error(console, f"[{name}] check failed", detail)
            case _:
                assert_never(check)
    if ok:
        print_success(console, "All required checks passed; the bot is configured.")
    else:
        print_warning(console, "Setup is incomplete; address the failed checks above.")
    return ok


def _prompt_for_anthropic_key() -> str | None:
    """Read a hidden, stripped key on a TTY; return None for cancellation or non-TTY input."""
    if not sys.stdin.isatty():
        return None
    print_info(console, "ANTHROPIC_API_KEY is not set. Enter it now — it will be stored as an Actions secret.")
    try:
        return getpass.getpass("ANTHROPIC_API_KEY (input hidden): ").strip() or None
    except (EOFError, KeyboardInterrupt):
        return None


def _app_credentials(scope: Scope, *, force: bool) -> tuple[AppCredentials, str | None] | None:
    """Reuse local credentials when the target already holds them, else register a new App."""
    if force or not set(config.SETUP_SECRET_NAMES) <= _names(scope, "secrets"):
        registered = register_app_via_manifest(org=scope.org if isinstance(scope, OrgScope) else None)
        print_success(console, f"Registered GitHub App '{registered[1]}'.")
        return registered
    print_info(console, "App credentials already deposited; skipping registration (use --force to re-register).")
    if (creds := resolve_credentials()) is None:
        print_error(
            console,
            "Cannot reuse credentials",
            f"Secrets exist at the target but {APP_ID_ENV}/"
            f"{APP_PRIVATE_KEY_ENV} are not set locally to confirm the install. Re-run with --force, or "
            "export them.",
        )
        return None
    try:
        return creds, get_app_metadata(creds).get("slug") or None
    except GitHubAppError:
        return creds, None


def _confirm_installation(scope: Scope, creds: AppCredentials) -> bool:
    """Check installation, wait once for the manual Install click if needed, then re-check."""
    if _installed_on(scope.owner, creds):
        return True
    url = (
        f"https://github.com/organizations/{scope.org}/settings/installations"
        if isinstance(scope, OrgScope)
        else "https://github.com/settings/installations"
    )
    print_info(console, f"Install the new App on '{scope.owner}' to finish: {url}")
    input("Press Enter once you have installed the App on the target...")
    return _installed_on(scope.owner, creds)


def _deposit(repo_dir: Path, scope: Scope, creds: AppCredentials, *, anthropic_key: str, bot_handle: str) -> None:
    """Overwrite the setup secrets (values on ``gh`` stdin, never logged) and upsert the bot handle."""
    values = {
        "DAYDREAM_APP_ID": str(creds.app_id),
        "DAYDREAM_APP_PRIVATE_KEY": creds.private_key,
        "ANTHROPIC_API_KEY": anthropic_key,
    }
    variable = {
        "name": config.BOT_HANDLE_VAR,
        "value": bot_handle,
        **({"visibility": "all"} if isinstance(scope, OrgScope) else {}),
    }
    existing = _names(scope, "secrets")
    if already := [name for name in config.SETUP_SECRET_NAMES if name in existing]:
        print_info(console, f"Overwriting existing secrets: {', '.join(already)}")
    for name in config.SETUP_SECRET_NAMES:
        set_secret(repo_dir, name, values[name], scope=scope.path)
    client = GitHubClient()
    try:
        client.post(f"/{scope.path}/actions/variables", variable)
    except GitHubHTTPError as exc:
        if exc.status != 409:
            raise
        client.post(f"/{scope.path}/actions/variables/{config.BOT_HANDLE_VAR}", variable, method="PATCH")


def run_setup(target_dir: Path, *, scope: Scope, force: bool) -> int:
    """Resolve the API key, register/reuse the App, confirm installation, deposit secrets and open the PR.

    The release commit resolves before registration, so a build without a release tag changes nothing.
    Return 1 for recoverable preflight/installation failures; registration, deposit and Git errors propagate.
    """
    if shutil.which("gh") is None:
        print_error(
            console,
            "gh not found",
            "The GitHub CLI (`gh`) must be installed and authenticated. See https://cli.github.com/.",
        )
        return 1
    if not (key := os.environ.get("ANTHROPIC_API_KEY") or _prompt_for_anthropic_key()):
        print_error(
            console,
            "ANTHROPIC_API_KEY missing",
            "Set ANTHROPIC_API_KEY in the environment before running "
            "setup, or run interactively to be prompted for it.",
        )
        return 1
    commit = _release_commit()
    if (app := _app_credentials(scope, force=force)) is None:
        return 1
    creds, slug = app
    if not _confirm_installation(scope, creds):
        print_error(
            console,
            "App not installed",
            f"The App is still not installed on '{scope.owner}'. Install it, then re-run setup.",
        )
        return 1
    _deposit(target_dir, scope, creds, anthropic_key=key, bot_handle=slug or scope.owner)
    print_success(console, "Deposited App credentials and bot handle as Actions secrets/variables.")
    repository = scope.repo if isinstance(scope, RepoScope) else None
    if (pr_url := land_workflows(target_dir, branch=_SETUP_BRANCH, commit=commit, repository=repository)) is None:
        print_info(console, "Workflow files already present on this repository; nothing to land.")
    else:
        print_success(console, f"Opened workflow PR: {pr_url}")
        print_info(console, "Merge the PR, then request reviews with a trusted `@<bot> review` comment.")
    return 0

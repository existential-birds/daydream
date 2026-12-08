"""Resolve operator GitHub App credentials into a repository-scoped, refreshable run credential.

App JWTs authenticate installation lookup, manifest conversion and metadata reads; the run itself
uses an installation token scoped to the one repository it posts to. Display identity stays
separate from the credential, which never mutates process-global state.
"""

from __future__ import annotations

import html
import json
import os
import threading
import webbrowser
from dataclasses import dataclass, field
from http.server import BaseHTTPRequestHandler, HTTPServer
from typing import TYPE_CHECKING
from urllib.parse import parse_qs, urlparse

import jwt as pyjwt
from pydantic import Field, ValidationError

from daydream import config
from daydream.git.github import GHModel, GHUser, GitHubClient, bearer_token, mint_jwt, resolve_repository
from daydream.git.models import AppInstallationAuth, EnvTokenAuth, GhCliTokenAuth, GitError, GitHubAuth

if TYPE_CHECKING:
    from collections.abc import Mapping
    from pathlib import Path

APP_ID_ENV = "DAYDREAM_APP_ID"
APP_PRIVATE_KEY_ENV = "DAYDREAM_APP_PRIVATE_KEY"
#: Daydream's own repository, which the App manifest names and setup resolves release tags against.
DAYDREAM_REPO = "existential-birds/daydream"


class GitHubAppError(Exception):
    """Credential configuration, repository resolution, or App-token failure requiring a run abort."""


@dataclass(frozen=True)
class AppCredentials:
    """Numeric App id and secret PEM-encoded RSA signing key."""

    app_id: int
    private_key: str = field(repr=False)

    def client(self) -> GitHubClient:
        """A client authenticated as the App itself (a fresh RS256 JWT)."""
        return GitHubClient(bearer=mint_jwt(self.app_id, self.private_key))


@dataclass(frozen=True)
class GitHubIdentity:
    """The non-secret GitHub login displayed for a run."""

    login: str


@dataclass(frozen=True)
class GitHubExecutionInput:
    """The run's GitHub credential; ``None`` follows the live environment (``GH_TOKEN`` or ``gh`` login)."""

    auth: GitHubAuth | None = field(default=None, repr=False, compare=False)


@dataclass(frozen=True)
class ResolvedGitHubSession:
    """One resolved display identity and its separate execution input."""

    identity: GitHubIdentity
    execution: GitHubExecutionInput = field(repr=False, compare=False)


class _Account(GHModel):
    login: str | None = None


class Installation(GHModel):
    """One App installation and the account it is installed on."""

    id: int | None = None
    account: _Account = _Account()
    app_slug: str | None = None


class AppMetadata(GHModel):
    """The App's own slug and granted permissions."""

    slug: str | None = None
    permissions: dict[str, str] = Field(default_factory=dict)


class _ManifestConversion(GHModel):
    id: int
    pem: str = Field(min_length=1)
    slug: str | None = None


def resolve_credentials(environment: Mapping[str, str] | None = None) -> AppCredentials | None:
    """Read both App environment variables, returning None only when both are absent.

    Partial configuration or a noninteger App id raises ValueError naming the field.
    """
    source = os.environ if environment is None else environment
    app_id, private_key = source.get(APP_ID_ENV), source.get(APP_PRIVATE_KEY_ENV)
    if app_id is None or private_key is None:
        if app_id is private_key:
            return None
        missing, present = (APP_ID_ENV, APP_PRIVATE_KEY_ENV) if app_id is None else (APP_PRIVATE_KEY_ENV, APP_ID_ENV)
        raise ValueError(f"{missing} is required when {present} is set")
    try:
        return AppCredentials(app_id=int(app_id), private_key=private_key)
    except ValueError as exc:
        raise ValueError(f"{APP_ID_ENV} must be an integer, got {app_id!r}") from exc


def installations(creds: AppCredentials) -> list[Installation]:
    """Every installation of the App; transport failures raise GitError."""
    return [Installation.model_validate(row) for row in creds.client().paginate("/app/installations")]


def find_installation(creds: AppCredentials, owner: str) -> tuple[int, str]:
    """The installation id and ``"{slug}[bot]"`` identity for ``owner``; absence raises ValueError."""
    for entry in installations(creds):
        if (entry.account.login or "").lower() == owner.lower():
            if entry.id is None:
                raise ValueError(f"installation for {owner!r} is missing an integer id")
            return entry.id, f"{entry.app_slug}[bot]" if entry.app_slug else "unknown"
    raise ValueError(f"no App installation found for owner {owner!r}")


def exchange_manifest_code(code: str) -> tuple[AppCredentials, str]:
    """Exchange the manifest callback code for App id, key and slug; failures raise GitHubAppError."""
    try:
        payload = _ManifestConversion.model_validate(GitHubClient().post(f"/app-manifests/{code}/conversions"))
    except GitError as exc:
        raise GitHubAppError(f"failed to exchange App manifest code: {exc}") from exc
    except ValidationError as exc:  # field names only: the input carries the private key
        fields = ", ".join(str(error["loc"][0]) for error in exc.errors() if error["loc"]) or "object"
        raise GitHubAppError(f"App manifest conversion response is missing or invalid: {fields}") from None
    return AppCredentials(app_id=payload.id, private_key=payload.pem), payload.slug or "unknown"


def get_app_metadata(creds: AppCredentials) -> AppMetadata:
    """Read ``/app`` as the App; transport or malformed responses raise GitHubAppError."""
    try:
        return AppMetadata.model_validate(creds.client().get("/app"))
    except (GitError, pyjwt.PyJWTError, ValueError) as exc:
        raise GitHubAppError(f"failed to read App metadata: {exc}") from exc


def resolve_user_identity(auth: GitHubAuth | None = None) -> str:
    """The active user login; identity display is cosmetic, so any failure is ``unknown``."""
    try:
        return GHUser.model_validate(GitHubClient(auth).get("/user")).login or "unknown"
    except Exception:  # noqa: BLE001 - identity display is cosmetic; never abort a run
        return "unknown"


def _inherited_auth(environment: Mapping[str, str] | None) -> GitHubAuth | None:
    """The supplied environment's token (or the ``gh`` login); ``None`` follows the live environment."""
    if environment is None:
        return None
    token = environment.get("GH_TOKEN") or environment.get("GITHUB_TOKEN")
    return EnvTokenAuth(token=token) if token else GhCliTokenAuth()


def resolve_run_identity(
    target_dir: Path,
    pr_repo: str | None,
    *,
    is_posting: bool,
    base_environment: Mapping[str, str] | None = None,
) -> ResolvedGitHubSession:
    """Validate credential configuration even for read-only runs.

    Read-only or App-less sessions use the live environment (or the supplied one). Posting with App
    credentials requires a local github.com owner/repo and mints a token scoped to it; failures abort.
    """
    environment = os.environ if base_environment is None else base_environment
    try:
        credentials = resolve_credentials(environment)
    except ValueError as exc:
        raise GitHubAppError(str(exc)) from exc
    if credentials is None or not is_posting:
        inherited = _inherited_auth(base_environment)
        return ResolvedGitHubSession(GitHubIdentity(resolve_user_identity(inherited)), GitHubExecutionInput(inherited))
    repository = resolve_repository(target_dir, pr_repo, environment=environment)
    if repository is None:
        raise GitHubAppError("Cannot determine owner/repo locally for installation token minting")
    try:
        installation_id, identity = find_installation(credentials, repository.owner)
        auth = AppInstallationAuth(
            app_id=credentials.app_id,
            private_key=credentials.private_key,
            installation_id=installation_id,
            repository=repository,
            identity=identity,
        )
        bearer_token(auth)
    except GitError, ValueError, TypeError, pyjwt.PyJWTError:
        raise GitHubAppError("App token resolution failed") from None
    return ResolvedGitHubSession(GitHubIdentity(identity), GitHubExecutionInput(auth))


def _manifest_page(action: str, redirect_url: str) -> str:
    """A self-submitting form posting the private App manifest to GitHub's App-creation page."""
    manifest = {
        "name": "Daydream Review Bot",
        "url": f"https://github.com/{DAYDREAM_REPO}",
        "public": False,
        "redirect_url": redirect_url,
        "default_permissions": dict(config.APP_PERMISSIONS),
        "default_events": ["issue_comment", "workflow_run"],
    }
    return (
        "<body onload='document.forms[0].submit()'><p>Redirecting to GitHub&hellip;</p>"
        f"<form action='{html.escape(action, quote=True)}' method='post'><input "
        f"type='hidden' name='manifest' value='{html.escape(json.dumps(manifest))}'>"
        "<noscript><button type='submit'>Continue</button></noscript></form></body>"
    )


def register_app_via_manifest(*, org: str | None) -> tuple[AppCredentials, str]:
    """Register a private App through a one-shot localhost manifest handshake bounded at five minutes.

    A callback without a code (the user declined) raises GitHubAppError without an exchange.
    """
    action = f"https://github.com/{f'organizations/{org}/' if org else ''}settings/apps/new"
    outcome: list[tuple[AppCredentials, str] | GitHubAppError] = []
    done = threading.Event()

    class _Handler(BaseHTTPRequestHandler):
        def log_message(self, *_args: object) -> None:  # silence the stdlib access log
            return

        def do_GET(self) -> None:
            parsed = urlparse(self.path)
            if parsed.path != "/callback":
                return self._html(_manifest_page(action, f"http://localhost:{port}/callback"))
            code = parse_qs(parsed.query).get("code", [""])[0]
            try:
                outcome.append(exchange_manifest_code(code) if code else GitHubAppError("Registration was cancelled"))
            except GitHubAppError as exc:
                outcome.append(exc)
            cancelled = isinstance(outcome[0], GitHubAppError)
            self._html(
                f"<p>Daydream: {'App registration was cancelled' if cancelled else 'App created'}. "
                "Return to the terminal.</p>"
            )
            done.set()
            return None

        def _html(self, body: str) -> None:
            self.send_response(200)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.end_headers()
            self.wfile.write(f"<!DOCTYPE html><html>{body}</html>".encode())

    server = HTTPServer(("localhost", 0), _Handler)
    port = server.server_port
    thread = threading.Thread(target=server.serve_forever, kwargs={"poll_interval": 0.05}, daemon=True)
    thread.start()
    try:
        webbrowser.open(f"http://localhost:{port}/")
        done.wait(timeout=300)
    finally:
        server.shutdown()
        thread.join(timeout=5)
    result = outcome[0] if outcome else GitHubAppError("Registration was cancelled")
    if isinstance(result, GitHubAppError):
        raise result
    return result

"""GitHub REST and GraphQL over httpx: one client, typed responses, and App installation tokens.

``gh`` runs only for ``gh auth token`` and ``gh secret set``. Repository provenance resolves
locally: explicit slug, ``GH_REPO``, then Git's ``gh-resolved`` remote, ``upstream`` and ``origin``.
"""

from __future__ import annotations

import os
import re
import subprocess
import time
from contextlib import contextmanager
from email.utils import parsedate_to_datetime
from typing import TYPE_CHECKING, Annotated, Literal, assert_never

import httpx
import jwt as pyjwt
from pydantic import BaseModel, BeforeValidator, ConfigDict, Field, JsonValue, TypeAdapter, ValidationError

from daydream.clock import parse_iso_timestamp
from daydream.git.models import (
    AppInstallationAuth,
    EnvTokenAuth,
    GhCliTokenAuth,
    GitError,
    GitHubAuth,
    GitHubHTTPError,
    GitHubPageLimits,
    GitHubRequestBudget,
    GitTimeoutError,
    RateLimitError,
    RepoId,
)
from daydream.git.repo import GitRepo
from daydream.redaction import redact_text

if TYPE_CHECKING:
    from collections.abc import Iterator, Mapping
    from pathlib import Path

JSON = "application/vnd.github+json"
_HEADERS = {"X-GitHub-Api-Version": "2022-11-28", "User-Agent": "daydream"}
_LINK_NEXT_RE = re.compile(r'<([^>]+)>;\s*rel="next"')
# Tests install an ``httpx.MockTransport`` here; production uses httpx's default transport.
TRANSPORT: httpx.BaseTransport | httpx.AsyncBaseTransport | None = None
_JSON: TypeAdapter[JsonValue] = TypeAdapter(JsonValue)
_ROWS = TypeAdapter(list[dict[str, JsonValue]])


class GHModel(BaseModel):
    """A GitHub response object: unknown fields are ignored, known ones are validated."""

    model_config = ConfigDict(extra="ignore", frozen=True)


class GHUser(GHModel):
    login: str


class GHRepository(GHModel):
    full_name: str


class GHBranch(GHModel):
    ref: str
    sha: str
    repo: GHRepository | None = None


class GHPullRequest(GHModel):
    number: int
    body: str | None = None
    state: str
    html_url: str
    head: GHBranch
    base: GHBranch


class GHReviewResponse(GHModel):
    id: int
    html_url: str | None = None
    body: str | None = None
    commit_id: str | None = None
    user: GHUser | None = None


class _InstallationToken(GHModel):
    token: str = Field(min_length=1)
    expires_at: str


class _Message(GHModel):
    message: str = ""


class GHComparison(GHModel):
    status: str


class GHIssue(GHModel):
    number: int
    title: str
    body: Annotated[str, BeforeValidator(lambda value: value or "")] = ""
    html_url: str
    state: str


class _Envelope(GHModel):
    total_count: Annotated[int, Field(ge=0, strict=True)]


def default_auth(environment: Mapping[str, str] | None = None) -> GitHubAuth:
    """The environment's token (``GH_TOKEN``, ``GITHUB_TOKEN``), else the ``gh`` CLI login."""
    env = os.environ if environment is None else environment
    token = env.get("GH_TOKEN") or env.get("GITHUB_TOKEN")
    return EnvTokenAuth(token=token) if token else GhCliTokenAuth()


def mint_jwt(app_id: int, private_key: str) -> str:
    """An RS256 App JWT, backdated a minute and valid for ten."""
    issued = int(time.time()) - 60
    return pyjwt.encode({"iss": str(app_id), "iat": issued, "exp": issued + 600}, private_key, algorithm="RS256")


def _gh_cli_token() -> str:
    proc = subprocess.run(["gh", "auth", "token"], capture_output=True, text=True, timeout=30, check=False)
    if proc.returncode != 0 or not proc.stdout.strip():
        raise GitError("no GitHub credential: set GH_TOKEN or run `gh auth login`")
    return proc.stdout.strip()


def _exchange(auth: AppInstallationAuth) -> tuple[str, float]:
    """Mint an installation token scoped to exactly one repository, with GitHub's expiry."""
    try:
        minted = _InstallationToken.model_validate(GitHubClient(bearer=mint_jwt(auth.app_id, auth.private_key)).post(
            f"/app/installations/{auth.installation_id}/access_tokens", {"repositories": [auth.repository.name]}))
        return minted.token, parse_iso_timestamp(minted.expires_at).timestamp()
    except (GitError, ValueError, pyjwt.PyJWTError):
        raise GitError("failed to refresh GitHub App installation token") from None


def bearer_token(auth: GitHubAuth) -> str:
    """The current bearer for one request; App tokens refresh before expiry under their lock."""
    match auth:
        case EnvTokenAuth():
            return auth.token
        case GhCliTokenAuth():
            return auth.token(_gh_cli_token)
        case AppInstallationAuth():
            return auth.token(lambda: _exchange(auth), now=time.time(), skew=300)
        case _:
            assert_never(auth)


def _retry_after(response: httpx.Response) -> float | None:
    if value := response.headers.get("retry-after"):
        try:
            return float(value)
        except ValueError:
            return max(0.0, parsedate_to_datetime(value).timestamp() - time.time())
    reset = response.headers.get("x-ratelimit-reset")
    return None if reset is None else max(0.0, float(reset) - time.time())


def _raise_for(response: httpx.Response, what: str) -> None:
    if response.is_success:
        return
    try:
        detail = _Message.model_validate_json(response.content).message
    except ValueError:
        detail = response.text[:200]
    message = redact_text(f"GitHub {what} failed: HTTP {response.status_code}: {detail}")
    if response.status_code == 429 or (response.status_code == 403 and (
            response.headers.get("x-ratelimit-remaining") == "0" or "rate limit" in detail.lower())):
        raise RateLimitError(message, status=response.status_code, retry_after=_retry_after(response))
    raise GitHubHTTPError(message, status=response.status_code)


@contextmanager
def _transport_errors(what: str, timeout: str = "") -> Iterator[None]:
    try:
        yield
    except httpx.TimeoutException as exc:
        raise GitTimeoutError(f"GitHub {what} timed out{timeout}") from exc
    except httpx.HTTPError as exc:
        raise GitError(f"GitHub {what} failed: {type(exc).__name__}") from exc


class GitHubClient:
    """Authenticated GitHub requests; reads retry timeouts, writes are never replayed."""

    def __init__(self, auth: GitHubAuth | None = None, *, bearer: str | None = None,
                 base_url: str | None = None, timeout: float = 60) -> None:
        self.auth, self._bearer, self.timeout = auth, bearer, timeout
        host = os.environ.get("GH_HOST", "github.com").lower()
        self.base_url = base_url or ("https://api.github.com" if host == "github.com" else f"https://{host}/api/v3")

    def url(self, path: str, params: Mapping[str, str | int] | None = None) -> httpx.URL:
        """An absolute API URL; ``params`` merge into (never replace) a query already in ``path``."""
        url = httpx.URL(path if path.startswith("https://") else f"{self.base_url}/{path.lstrip('/')}")
        return url.copy_merge_params(params) if params else url

    def _headers(self, accept: str) -> dict[str, str]:
        token = self._bearer if self._bearer is not None else bearer_token(self.auth or default_auth())
        return {**_HEADERS, "Accept": accept, "Authorization": f"Bearer {token}"}

    def request(self, method: str, path: str, *, body: object = None, accept: str = JSON,
                params: Mapping[str, str | int] | None = None) -> httpx.Response:
        url, retries = self.url(path, params), 2 if method == "GET" else 0
        transport = TRANSPORT if isinstance(TRANSPORT, httpx.BaseTransport) else None
        with httpx.Client(transport=transport, timeout=self.timeout) as http:
            for attempt in range(retries + 1):
                try:
                    with _transport_errors(f"{method} {path}"):
                        response = http.request(method, url, json=body, headers=self._headers(accept))
                except GitTimeoutError:
                    if attempt == retries:
                        raise
                    continue
                _raise_for(response, f"{method} {path}")
                return response
        raise AssertionError("unreachable")

    def get(self, path: str, **params: str | int) -> JsonValue:
        return _JSON.validate_json(self.request("GET", path, params=params or None).content)

    def text(self, path: str) -> str:
        return self.request("GET", path, accept="application/vnd.github.diff").text

    def post(self, path: str, body: object = None, *, method: str = "POST") -> JsonValue:
        response = self.request(method, path, body=body)
        return _JSON.validate_json(response.content) if response.content else None

    def paginate(self, path: str, *, envelope: str | None = None, **params: str | int) -> list[JsonValue]:
        """Every page of a list endpoint (or an object's ``envelope`` list), following ``Link: rel="next"``."""
        rows: list[JsonValue] = []
        url: str | None = path
        query: Mapping[str, str | int] | None = {"per_page": 100, **params}
        while url is not None:
            response = self.request("GET", url, params=query)
            page = _JSON.validate_json(response.content)
            if envelope is not None and isinstance(page, dict):
                page = page.get(envelope)
            if not isinstance(page, list):
                raise GitError(f"GitHub {path} returned a non-list page")
            rows.extend(page)
            link = _LINK_NEXT_RE.search(response.headers.get("link", ""))
            url, query = (link[1] if link else None), None
        return rows

    def graphql(self, query: str, variables: Mapping[str, object]) -> dict[str, JsonValue]:
        """One GraphQL request; response-level errors raise like transport errors."""
        data = self.post("/graphql", {"query": query, "variables": dict(variables)})
        if not isinstance(data, dict) or data.get("errors"):
            raise GitError("GitHub GraphQL request returned errors")
        return data

    async def aget(self, path: str, *, budget: GitHubRequestBudget,
                   params: Mapping[str, str | int] | None = None) -> JsonValue:
        """One read under a shared absolute deadline; an expired budget never sends."""
        timeout = budget.next_timeout()
        headers = self._headers(JSON)
        transport = TRANSPORT if isinstance(TRANSPORT, httpx.AsyncBaseTransport) else None
        async with httpx.AsyncClient(transport=transport, timeout=timeout) as http:
            with _transport_errors(f"GET {path}", f" after {timeout:g}s"):
                response = await http.get(self.url(path, params), headers=headers)
        _raise_for(response, f"GET {path}")
        return _JSON.validate_json(response.content)

    async def bounded_pages(self, path: str, *, envelope: str | None, limits: GitHubPageLimits,
                            budget: GitHubRequestBudget) -> list[dict[str, JsonValue]]:
        """Collect a manually paged list, failing closed instead of truncating silently."""
        if limits.per_page <= 0 or limits.max_pages <= 0:
            raise GitError("GitHub pagination limits must be positive")
        rows: list[dict[str, JsonValue]] = []
        for page in range(1, limits.max_pages + 1):
            value = await self.aget(path, budget=budget, params={"per_page": limits.per_page, "page": page})
            items, total = _page(value, envelope, path, limits)
            rows.extend(items)
            if _listing_ended(len(rows), total, path, short_page=len(items) < limits.per_page):
                return rows
        raise GitError(f"GitHub {path} exceeded pagination limit")


def _listing_ended(collected: int, total: int | None, path: str, *, short_page: bool) -> bool:
    """Whether a bounded listing ended: at its declared total, or at a short page when it declares none."""
    if total is None:
        return short_page
    if collected > total:
        raise GitError(f"GitHub {path} returned an invalid page shape")
    if collected < total and short_page:
        raise GitError(f"GitHub {path} returned an incomplete page")
    return collected == total


def _page(value: JsonValue, envelope: str | None, path: str,
          limits: GitHubPageLimits) -> tuple[list[dict[str, JsonValue]], int | None]:
    """One bounded page's rows and, for an envelope, its declared total."""
    shape, total = f"GitHub {path} returned an invalid page shape", None
    if envelope is not None:
        total = _parse(_Envelope, value, shape).total_count
        if total > limits.per_page * limits.max_pages:
            raise GitError(f"GitHub {path} exceeded pagination limit")
        value = value.get(envelope) if isinstance(value, dict) else None
    rows = _parse(_ROWS, value, shape, strict=True)
    if len(rows) > limits.per_page:
        raise GitError(shape)
    return rows, total


def _parse[T](kind: type[T] | TypeAdapter[T], value: object, message: str, *, strict: bool = False) -> T:
    """Validate a GitHub value, turning any shape failure into ``GitError(message)``."""
    try:
        return (kind if isinstance(kind, TypeAdapter) else TypeAdapter(kind)).validate_python(value, strict=strict)
    except ValidationError as exc:
        raise GitError(message) from exc


def pull_request(client: GitHubClient, repo: RepoId, number: int) -> GHPullRequest | None:
    """One PR, or None when GitHub proves it absent (HTTP 404)."""
    try:
        return _parse(GHPullRequest, client.get(f"/repos/{repo.slug}/pulls/{number}"),
                      "GitHub returned a malformed pull request")
    except GitHubHTTPError as exc:
        if exc.status == 404:
            return None
        raise


def open_pull_requests(client: GitHubClient, repo: RepoId, branch: str) -> list[GHPullRequest]:
    """Open PRs whose head ref is ``branch`` from any owner (REST filters heads only by owner)."""
    pulls = _parse(list[GHPullRequest], client.paginate(f"/repos/{repo.slug}/pulls", state="open"),
                   "GitHub returned a malformed pull request")
    return [pull for pull in pulls if pull.head.ref == branch]


def list_issues(client: GitHubClient, repo: RepoId, *, state: Literal["open", "closed", "all"]) -> list[GHIssue]:
    """Every issue in ``state``, strictly validated; pull requests listed by the issues API are excluded."""
    rows = _parse(_ROWS, client.paginate(f"/repos/{repo.slug}/issues", state=state),
                  "GitHub issue lookup returned a non-object row", strict=True)
    return _parse(list[GHIssue], [row for row in rows if row.get("pull_request") is None],
                  "GitHub returned a malformed issue row")


def create_issue(client: GitHubClient, repo: RepoId, *, title: str, body: str) -> GHIssue:
    created = client.post(f"/repos/{repo.slug}/issues", {"title": title, "body": body})
    return _parse(GHIssue, created, "GitHub returned a malformed issue")


def set_secret(target_dir: Path, name: str, value: str, *, scope: str) -> None:
    """Set an Actions secret at ``repos/o/r`` or ``orgs/o`` through ``gh``, which encrypts it; stdin carries it."""
    kind, _, target = scope.partition("/")
    proc = subprocess.run(["gh", "secret", "set", name, "--org" if kind == "orgs" else "--repo", target],
                          cwd=target_dir, input=value, capture_output=True, text=True, timeout=60, check=False)
    if proc.returncode != 0:
        raise GitError(f"gh secret set {name} failed: {redact_text(proc.stderr.strip())}")


def repository_from_git(target_dir: Path, environment: Mapping[str, str] | None = None) -> RepoId | None:
    """The base repository gh would select: ``GH_REPO``, a ``gh-resolved`` remote, ``upstream``, ``origin``.

    The first configured source decides; an invalid or non-github.com source never falls back.
    """
    env = os.environ if environment is None else environment
    if "GH_REPO" in env:
        selected = env["GH_REPO"]
        return (RepoId.from_github_url(selected, ssh=False) if selected.startswith("https://")
                else RepoId.parse(selected.removeprefix("github.com/")))
    git = GitRepo(target_dir)
    for line in git.read("config", "--get-regexp", r"^remote\..*\.gh-resolved$").splitlines():
        key, _, value = line.partition(" ")
        if value not in ("", "base"):
            return RepoId.parse(value)
        url = git.remote_url(key.removeprefix("remote.").removesuffix(".gh-resolved"))
        return None if url is None else RepoId.from_github_url(url, ssh=True)
    url = git.remote_url("upstream") or git.remote_url("origin")
    return None if url is None else RepoId.from_github_url(url, ssh=True)


def resolve_repository(target_dir: Path, explicit: str | None = None, *,
                       environment: Mapping[str, str] | None = None) -> RepoId | None:
    """Unambiguous github.com identity for provenance and App scoping, without API access."""
    env = os.environ if environment is None else environment
    if env.get("GH_HOST", "github.com").lower() != "github.com":
        return None
    return RepoId.parse(explicit) if explicit is not None else repository_from_git(target_dir, env)

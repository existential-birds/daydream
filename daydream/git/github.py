"""GitHub REST and GraphQL over httpx: one client, typed responses, and App installation tokens.

No GitHub API traffic shells out. ``gh`` is used only for ``gh auth token`` (the interactive
credential fallback) and ``gh secret set`` (which owns secret encryption). Repository
provenance resolves locally: explicit slug, ``GH_REPO``, then Git's ``gh-resolved`` remote,
``upstream`` and ``origin``.
"""

from __future__ import annotations

import os
import re
import subprocess
import time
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
    from collections.abc import Mapping
    from pathlib import Path

API_URL = "https://api.github.com"
JSON = "application/vnd.github+json"
DIFF = "application/vnd.github.diff"
_HEADERS = {"X-GitHub-Api-Version": "2022-11-28", "User-Agent": "daydream"}
_REFRESH_SKEW_SECONDS = 300
_READ_RETRIES = 2
_LINK_NEXT_RE = re.compile(r'<([^>]+)>;\s*rel="next"')
# Tests install an ``httpx.MockTransport`` here; production uses httpx's default transport.
TRANSPORT: httpx.BaseTransport | httpx.AsyncBaseTransport | None = None
_JSON: TypeAdapter[JsonValue] = TypeAdapter(JsonValue)
_OBJECT = TypeAdapter(dict[str, JsonValue])
_ROWS = TypeAdapter(list[dict[str, JsonValue]])
_TOTAL = TypeAdapter(Annotated[int, Field(ge=0, strict=True)])


class GHModel(BaseModel):
    """A GitHub response object: unknown fields are ignored, known ones are validated."""

    model_config = ConfigDict(extra="ignore", frozen=True)


class GHUser(GHModel):
    login: str


class GHRepository(GHModel):
    name: str
    full_name: str
    owner: GHUser | None = None


class GHBranch(GHModel):
    ref: str
    sha: str
    repo: GHRepository | None = None
    user: GHUser | None = None


class GHPullRequest(GHModel):
    number: int
    title: str = ""
    body: str | None = None
    state: str
    merged_at: str | None = None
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


# --- authentication ----------------------------------------------------------------------


def default_auth(environment: Mapping[str, str] | None = None) -> GitHubAuth:
    """The session's ambient credential: an environment token, else the ``gh`` CLI login."""
    env = os.environ if environment is None else environment
    token = env.get("GH_TOKEN") or env.get("GITHUB_TOKEN")
    return EnvTokenAuth(token=token) if token else GhCliTokenAuth()


def mint_jwt(app_id: int, private_key: str) -> str:
    """An RS256 App JWT, backdated a minute and valid for ten."""
    issued = int(time.time()) - 60
    return pyjwt.encode({"iss": str(app_id), "iat": issued, "exp": issued + 600}, private_key, algorithm="RS256")


def exchange_installation_token(app_id: int, private_key: str, installation_id: int,
                                repository: RepoId) -> tuple[str, float]:
    """Mint a token scoped to exactly one repository, with GitHub's expiry."""
    client = GitHubClient(bearer=mint_jwt(app_id, private_key))
    minted = _InstallationToken.model_validate(client.post(f"/app/installations/{installation_id}/access_tokens",
                                                            {"repositories": [repository.name]}))
    return minted.token, parse_iso_timestamp(minted.expires_at).timestamp()


def _gh_cli_token() -> str:
    proc = subprocess.run(["gh", "auth", "token"], capture_output=True, text=True, timeout=30, check=False)
    if proc.returncode != 0 or not proc.stdout.strip():
        raise GitError("no GitHub credential: set GH_TOKEN or run `gh auth login`")
    return proc.stdout.strip()


def bearer_token(auth: GitHubAuth) -> str:
    """The current bearer for one request; App tokens refresh before expiry under their lock."""
    match auth:
        case EnvTokenAuth():
            return auth.token
        case GhCliTokenAuth():
            return auth.token(_gh_cli_token)
        case AppInstallationAuth():
            def exchange() -> tuple[str, float]:
                try:
                    return exchange_installation_token(auth.app_id, auth.private_key, auth.installation_id,
                                                       auth.repository)
                except (GitError, ValueError, pyjwt.PyJWTError):
                    raise GitError("failed to refresh GitHub App installation token") from None
            return auth.token(exchange, now=time.time(), skew=_REFRESH_SKEW_SECONDS)
        case _:
            assert_never(auth)


# --- client ------------------------------------------------------------------------------


def _retry_after(response: httpx.Response) -> float | None:
    if value := response.headers.get("retry-after"):
        try:
            return float(value)
        except ValueError:
            return max(0.0, parsedate_to_datetime(value).timestamp() - time.time())
    if reset := response.headers.get("x-ratelimit-reset"):
        return max(0.0, float(reset) - time.time())
    return None


def _raise_for(response: httpx.Response, what: str) -> None:
    if response.is_success:
        return
    try:
        detail = _Message.model_validate_json(response.content).message
    except ValueError:
        detail = response.text[:200]
    message = redact_text(f"GitHub {what} failed: HTTP {response.status_code}: {detail}")
    limited = response.status_code == 429 or (
        response.status_code == 403 and (response.headers.get("x-ratelimit-remaining") == "0"
                                         or "rate limit" in detail.lower()))
    if limited:
        raise RateLimitError(message, status=response.status_code, retry_after=_retry_after(response))
    raise GitHubHTTPError(message, status=response.status_code)


def _next_link(response: httpx.Response) -> str | None:
    match = _LINK_NEXT_RE.search(response.headers.get("link", ""))
    return match.group(1) if match else None


def api_url(environment: Mapping[str, str] | None = None) -> str:
    host = (os.environ if environment is None else environment).get("GH_HOST", "github.com").lower()
    return API_URL if host == "github.com" else f"https://{host}/api/v3"


class GitHubClient:
    """Authenticated GitHub requests; reads retry timeouts, writes are never replayed."""

    def __init__(self, auth: GitHubAuth | None = None, *, bearer: str | None = None,
                 base_url: str | None = None, timeout: float = 60) -> None:
        self.auth, self._bearer = auth, bearer
        self.base_url, self.timeout = base_url or api_url(), timeout

    def url(self, path: str, params: Mapping[str, str | int] | None = None) -> httpx.URL:
        """An absolute API URL; ``params`` merge into (never replace) a query already in ``path``."""
        url = httpx.URL(path if path.startswith("https://") else f"{self.base_url}/{path.lstrip('/')}")
        return url.copy_merge_params(params) if params else url

    def _headers(self, accept: str) -> dict[str, str]:
        token = self._bearer if self._bearer is not None else bearer_token(self.auth or default_auth())
        return {**_HEADERS, "Accept": accept, "Authorization": f"Bearer {token}"}

    def request(self, method: str, path: str, *, body: object = None, accept: str = JSON,
                params: Mapping[str, str | int] | None = None) -> httpx.Response:
        url = self.url(path, params)
        retries = _READ_RETRIES if method == "GET" else 0
        transport = TRANSPORT if isinstance(TRANSPORT, httpx.BaseTransport) else None
        with httpx.Client(transport=transport, timeout=self.timeout) as http:
            for attempt in range(retries + 1):
                try:
                    response = http.request(method, url, json=body, headers=self._headers(accept))
                except httpx.TimeoutException as exc:
                    if attempt == retries:
                        raise GitTimeoutError(f"GitHub {method} {path} timed out") from exc
                    continue
                except httpx.HTTPError as exc:
                    raise GitError(f"GitHub {method} {path} failed: {type(exc).__name__}") from exc
                _raise_for(response, f"{method} {path}")
                return response
        raise AssertionError("unreachable")

    def get(self, path: str, **params: str | int) -> JsonValue:
        return _JSON.validate_json(self.request("GET", path, params=params or None).content)

    def text(self, path: str, accept: str = DIFF) -> str:
        return self.request("GET", path, accept=accept).text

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
            url, query = _next_link(response), None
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
            try:
                response = await http.get(self.url(path, params), headers=headers)
            except httpx.TimeoutException as exc:
                raise GitTimeoutError(f"GitHub GET {path} timed out after {timeout:g}s") from exc
            except httpx.HTTPError as exc:
                raise GitError(f"GitHub GET {path} failed: {type(exc).__name__}") from exc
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
            items, total = _page_rows(value, envelope, path, limits)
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


def _validate[T](adapter: TypeAdapter[T], value: object, message: str) -> T:
    try:
        return adapter.validate_python(value, strict=True)
    except ValidationError:
        raise GitError(message) from None


def _page_rows(value: JsonValue, envelope: str | None, path: str,
               limits: GitHubPageLimits) -> tuple[list[dict[str, JsonValue]], int | None]:
    """One bounded page's rows and, for an envelope, its declared total."""
    shape, total = f"GitHub {path} returned an invalid page shape", None
    if envelope is not None:
        body = _validate(_OBJECT, value, shape)
        total, value = _validate(_TOTAL, body.get("total_count"), shape), body.get(envelope)
        if total > limits.per_page * limits.max_pages:
            raise GitError(f"GitHub {path} exceeded pagination limit")
    rows = _validate(_ROWS, value, shape)
    if len(rows) > limits.per_page:
        raise GitError(shape)
    return rows, total


# --- repository operations ---------------------------------------------------------------


def _models[M: GHModel](model: type[M], rows: list[JsonValue], what: str) -> list[M]:
    try:
        return [model.model_validate(row) for row in rows]
    except ValidationError as exc:
        raise GitError(f"GitHub returned a malformed {what}") from exc


def pull_request(client: GitHubClient, repo: RepoId, number: int) -> GHPullRequest | None:
    """One PR, or None when GitHub proves it absent (HTTP 404)."""
    try:
        return _models(GHPullRequest, [client.get(f"/repos/{repo.slug}/pulls/{number}")], "pull request")[0]
    except GitHubHTTPError as exc:
        if exc.status == 404:
            return None
        raise


def open_pull_requests(client: GitHubClient, repo: RepoId, branch: str) -> list[GHPullRequest]:
    """Open PRs whose head ref is ``branch`` from any owner (REST filters heads only by owner)."""
    pulls = _models(GHPullRequest, client.paginate(f"/repos/{repo.slug}/pulls", state="open"), "pull request")
    return [pull for pull in pulls if pull.head.ref == branch]


def list_issues(client: GitHubClient, repo: RepoId, *, state: Literal["open", "closed", "all"]) -> list[GHIssue]:
    """Every issue in ``state``, strictly validated; pull requests listed by the issues API are excluded."""
    rows = _validate(_ROWS, client.paginate(f"/repos/{repo.slug}/issues", state=state),
                     "GitHub issue lookup returned a non-object row")
    return _models(GHIssue, [row for row in rows if row.get("pull_request") is None], "issue row")


def create_issue(client: GitHubClient, repo: RepoId, *, title: str, body: str) -> GHIssue:
    created = client.post(f"/repos/{repo.slug}/issues", {"title": title, "body": body})
    return _models(GHIssue, [created], "issue")[0]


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
    for remote in ("upstream", "origin"):
        url = git.remote_url(remote)
        if url is not None:
            return RepoId.from_github_url(url, ssh=True)
    return None


def resolve_repository(target_dir: Path, explicit: str | None = None, *,
                       environment: Mapping[str, str] | None = None) -> RepoId | None:
    """Unambiguous github.com identity for provenance and App scoping, without API access."""
    env = os.environ if environment is None else environment
    if env.get("GH_HOST", "github.com").lower() != "github.com":
        return None
    return RepoId.parse(explicit) if explicit is not None else repository_from_git(target_dir, env)

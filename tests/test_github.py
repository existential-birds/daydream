"""The GitHub transport: error mapping, retries, pagination and bounded reads."""

from __future__ import annotations

import base64
from typing import TYPE_CHECKING

import httpx
import pytest

from daydream.git.github import GitHubClient, file_at_ref
from daydream.git.models import (
    DeadlineExpired,
    EnvTokenAuth,
    GitError,
    GitHubHTTPError,
    GitHubPageLimits,
    GitHubRequestBudget,
    GitTimeoutError,
    PathAbsentError,
    RateLimitError,
    RepoId,
)

if TYPE_CHECKING:
    from tests.harness.fake_gh import FakeGh


def _budget() -> GitHubRequestBudget:
    return GitHubRequestBudget(deadline=float("inf"), per_request_seconds=10.0, monotonic=lambda: 0.0)


def test_client_maps_failures_retries_only_reads_and_follows_links(monkeypatch: pytest.MonkeyPatch) -> None:
    """Statuses stay typed, rate limits carry Retry-After, secrets are redacted, timeouts replay only reads,
    and pagination follows ``Link: rel="next"``."""
    seen: list[str] = []
    timeouts = {"GET": 1, "POST": 1}

    def handle(request: httpx.Request) -> httpx.Response:
        seen.append(f"{request.method} {request.url.path}?{request.url.query.decode()}")
        assert request.headers["authorization"] == "Bearer ghs_token"
        if request.url.path.startswith("/slow") and timeouts[request.method]:
            timeouts[request.method] -= 1
            raise httpx.ReadTimeout("slow", request=request)
        if request.url.path == "/limited":
            return httpx.Response(403, json={"message": "API rate limit exceeded"},
                                  headers={"retry-after": "7", "x-ratelimit-remaining": "0"})
        if request.url.path == "/missing":
            return httpx.Response(404, json={"message": "Not Found ghp_" + "a" * 36})
        if request.url.query == b"per_page=100":
            return httpx.Response(200, json=[1], headers={"link": '<https://api.github.com/list?page=2>; rel="next"'})
        return httpx.Response(200, json=[2] if request.url.path == "/list" else {})

    monkeypatch.setattr("daydream.git.github.TRANSPORT", httpx.MockTransport(handle))
    client = GitHubClient(EnvTokenAuth(token="ghs_token"))
    with pytest.raises(RateLimitError) as limited:
        client.get("limited")
    assert (limited.value.status, limited.value.retry_after) == (403, 7.0)
    with pytest.raises(GitHubHTTPError) as missing:
        client.get("missing")
    assert missing.value.status == 404
    assert "ghp_" not in str(missing.value)
    assert client.get("slow") == {}
    with pytest.raises(GitTimeoutError):
        client.post("slow", {"body": "never replayed"})
    assert client.paginate("list") == [1, 2]
    assert seen.count("GET /slow?") == 2
    assert seen.count("POST /slow?") == 1
    assert seen[-2:] == ["GET /list?per_page=100", "GET /list?page=2"]


async def test_bounded_reads_fail_closed_at_shape_and_limit_boundaries(fake_gh: FakeGh) -> None:
    """Pagination limits, envelopes, capacity, budgets and absence are never read as a complete or empty answer."""
    client = GitHubClient()
    with pytest.raises(GitError, match="pagination limits must be positive"):
        await client.bounded_pages("repos/a/w/statuses", envelope=None, limits=GitHubPageLimits(max_pages=0),
                                   budget=_budget())
    with pytest.raises(DeadlineExpired):
        await client.aget("user", budget=GitHubRequestBudget(deadline=0.0, per_request_seconds=1.0,
                                                             monotonic=lambda: 1.0))
    assert fake_gh.requests() == []

    for index, (response, expected_error) in enumerate([
        ({"total_count": 2, "workflows": [{"id": 1}]}, "incomplete"),
        ({"total_count": 1001, "workflows": []}, "pagination limit"),
        ([], "shape"), ({"workflows": "wrong"}, "shape"),
    ]):
        endpoint = f"repos/acme/widgets{index}/actions/workflows"
        fake_gh.set_response("GET", endpoint, response)
        with pytest.raises(GitError, match=expected_error):
            await client.bounded_pages(endpoint, envelope="workflows", limits=GitHubPageLimits(), budget=_budget())
        assert len(fake_gh.requests()) == index + 1

    endpoint = "repos/acme/widgets/commits/" + "f" * 40 + "/statuses"
    for page in (1, 2):
        fake_gh.set_response("GET", f"{endpoint}?per_page=2&page={page}", [{"id": 2 * page - 1}, {"id": 2 * page}])
    with pytest.raises(GitError, match="pagination limit"):
        await client.bounded_pages(endpoint, envelope=None, limits=GitHubPageLimits(per_page=2, max_pages=2),
                                   budget=_budget())
    assert len(fake_gh.requests()) == 6

    protection = "repos/acme/widgets/branches/main/protection/required_status_checks"
    for response, error, status in [({"__error__": "Branch not protected (HTTP 404)"}, GitHubHTTPError, 404),
                                    ({"__error__": "API rate limit exceeded (HTTP 403)"}, RateLimitError, 403)]:
        fake_gh.set_response("GET", protection, response)
        with pytest.raises(GitHubHTTPError) as excinfo:
            await client.aget(protection, budget=_budget())
        assert type(excinfo.value) is error
        assert excinfo.value.status == status


def test_file_at_ref_validates_before_requests_and_reads_past_the_inline_ceiling(fake_gh: FakeGh) -> None:
    """Ref and model-derived path become endpoint text only once valid; a route name is percent-encoded,
    an oversized file is read through its blob, and only 404 proves absence."""
    client, repo, sha = GitHubClient(), RepoId.require("o/r"), "a" * 40
    for ref, path in [("main", "a.py"), (sha, "../../etc/passwd")]:
        with pytest.raises(GitError):
            file_at_ref(client, repo, ref, path)
    assert fake_gh.requests() == []

    contents = "repos/o/r/contents/routes/users.%24id/%5Bslug%5D/%2Bpage.ts"
    fake_gh.set_response("GET", contents, {"type": "file", "sha": "c" * 40, "encoding": "none"})
    fake_gh.set_response("GET", "repos/o/r/git/blobs/" + "c" * 40,
                         {"encoding": "base64", "content": base64.b64encode(b"large file\n").decode()})
    assert file_at_ref(client, repo, sha, "routes/users.$id/[slug]/+page.ts") == b"large file\n"
    assert next((call.endpoint, call.query) for call in fake_gh.calls("GET")) == (contents, f"ref={sha}")
    fake_gh.set_response("GET", "repos/o/r/contents/gone.py", None)
    with pytest.raises(PathAbsentError):
        file_at_ref(client, repo, sha, "gone.py")

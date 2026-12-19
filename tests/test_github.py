from __future__ import annotations

from typing import TYPE_CHECKING

import httpx
import pytest

from daydream.git import github as gh, models as gm

if TYPE_CHECKING:
    from tests.harness.fake_gh import FakeGitHubClient


def _budget() -> gm.GitHubRequestBudget:
    return gm.GitHubRequestBudget(deadline=float("inf"), per_request_seconds=10.0, monotonic=lambda: 0.0)


def test_request_represents_an_empty_retry_loop_as_unreachable(monkeypatch: pytest.MonkeyPatch) -> None:
    client, check = gh.GitHubClient(gm.EnvTokenAuth(token="ghs_token")), pytest.raises(
        AssertionError, match="unreachable")
    monkeypatch.setattr("builtins.range", lambda *_args: [])
    with check:
        client.get("x")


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
    client = gh.GitHubClient(gm.EnvTokenAuth(token="ghs_token"))
    with pytest.raises(gm.RateLimitError) as limited:
        client.get("limited")
    assert (limited.value.status, limited.value.retry_after) == (403, 7.0)
    with pytest.raises(gm.GitHubHTTPError) as missing:
        client.get("missing")
    assert missing.value.status == 404
    assert "ghp_" not in str(missing.value)
    assert client.get("slow") == {}
    with pytest.raises(gm.GitTimeoutError):
        client.post("slow", {"body": "never replayed"})
    assert (seen.count("GET /slow?"), seen.count("POST /slow?")) == (2, 1)
    assert client.paginate("list") == [1, 2]
    assert seen[-2:] == ["GET /list?per_page=100", "GET /list?page=2"]
    timeouts["GET"] = 3
    with pytest.raises(gm.GitTimeoutError):
        client.get("slow")


async def test_bounded_reads_fail_closed_at_shape_and_limit_boundaries(fake_gh: FakeGitHubClient) -> None:
    """Pagination limits, envelopes, capacity, budgets and absence are never read as a complete or empty answer."""
    client = gh.GitHubClient()
    with pytest.raises(gm.GitError, match="pagination limits must be positive"):
        await client.bounded_pages("repos/a/w/statuses", envelope=None, limits=gm.GitHubPageLimits(max_pages=0),
                                   budget=_budget())
    with pytest.raises(gm.DeadlineExpired):
        await client.aget("user", budget=gm.GitHubRequestBudget(
            deadline=0.0, per_request_seconds=1.0, monotonic=lambda: 1.0))
    assert fake_gh.records == []
    for index, (response, expected_error) in enumerate([
        ({"total_count": 2, "workflows": [{"id": 1}]}, "incomplete"),
        ({"total_count": 1001, "workflows": []}, "pagination limit"),
        ([], "shape"), ({"workflows": "wrong"}, "shape"),
    ]):
        endpoint = f"repos/acme/widgets{index}/actions/workflows"
        fake_gh.set_response("GET", endpoint, response)
        with pytest.raises(gm.GitError, match=expected_error):
            await client.bounded_pages(endpoint, envelope="workflows", limits=gm.GitHubPageLimits(),
                                       budget=_budget())
        assert len(fake_gh.records) == index + 1
    endpoint = "repos/acme/widgets/commits/" + "f" * 40 + "/statuses"
    for page in (1, 2):
        fake_gh.set_response("GET", f"{endpoint}?per_page=2&page={page}", [{"id": 2 * page - 1}, {"id": 2 * page}])
    with pytest.raises(gm.GitError, match="pagination limit"):
        await client.bounded_pages(endpoint, envelope=None, limits=gm.GitHubPageLimits(per_page=2, max_pages=2),
                                   budget=_budget())
    assert len(fake_gh.records) == 6

    # The async read maps statuses through the same typed errors as the sync client.
    protection = "repos/acme/widgets/branches/main/protection/required_status_checks"
    fake_gh.set_response("GET", protection, {"__error__": "Branch not protected (HTTP 404)"})
    with pytest.raises(gm.GitHubHTTPError) as excinfo:
        await client.aget(protection, budget=_budget())
    assert excinfo.value.status == 404

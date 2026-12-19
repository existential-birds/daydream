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


async def test_client_maps_failures_and_bounded_reads(fake_gh: FakeGitHubClient) -> None:
    seen: list[str] = []
    timeouts = {"GET": 1, "POST": 1}

    def handle(request: httpx.Request) -> httpx.Response:
        seen.append(f"{request.method} {request.url.path}?{request.url.query.decode()}")
        if request.url.path.startswith("/slow") and timeouts[request.method]:
            timeouts[request.method] -= 1
            raise httpx.ReadTimeout("slow", request=request)
        return httpx.Response(200, json={})

    transport, gh.TRANSPORT = gh.TRANSPORT, httpx.MockTransport(handle)
    client = gh.GitHubClient(gm.EnvTokenAuth(token="ghs_token"))
    assert client.get("slow") == {}
    with pytest.raises(gm.GitTimeoutError):
        client.post("slow", {"body": "never replayed"})
    assert (seen.count("GET /slow?"), seen.count("POST /slow?")) == (2, 1)
    timeouts["GET"] = 3
    with pytest.raises(gm.GitTimeoutError):
        client.get("slow")
    gh.TRANSPORT = transport
    with pytest.raises(gm.GitError, match="pagination limits must be positive"):
        await client.bounded_pages("repos/a/w/statuses", envelope=None, limits=gm.GitHubPageLimits(max_pages=0),
                                   budget=_budget())
    with pytest.raises(gm.DeadlineExpired):
        await client.aget("user", budget=gm.GitHubRequestBudget(
            deadline=0.0, per_request_seconds=1.0, monotonic=lambda: 1.0))
    assert fake_gh.records == []
    for index, (response, error) in enumerate([
            ({"total_count": 2, "workflows": [{"id": 1}]}, "incomplete"),
            ({"total_count": 1001, "workflows": []}, "pagination limit"),
            ([], "shape"), ({"workflows": "wrong"}, "shape")]):
        endpoint = f"repos/acme/widgets{index}/actions/workflows"
        fake_gh.set_response("GET", endpoint, response)
        with pytest.raises(gm.GitError, match=error):
            await client.bounded_pages(endpoint, envelope="workflows", limits=gm.GitHubPageLimits(),
                                       budget=_budget())
    endpoint = "repos/acme/widgets/commits/" + "f" * 40 + "/statuses"
    for page in (1, 2):
        fake_gh.set_response("GET", f"{endpoint}?per_page=2&page={page}", [{"id": 2 * page - 1}, {"id": 2 * page}])
    with pytest.raises(gm.GitError, match="pagination limit"):
        await client.bounded_pages(endpoint, envelope=None, limits=gm.GitHubPageLimits(per_page=2, max_pages=2),
                                   budget=_budget())
    assert len(fake_gh.records) == 6

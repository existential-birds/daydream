"""Real-process tests for bounded asynchronous GitHub API reads."""

from __future__ import annotations

import asyncio
import os
import subprocess
import threading
from collections.abc import Callable
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from daydream import git_ops
from daydream.git_ops import process as git_process
from tests.harness.fake_gh import FakeGh, read_blocking_pids
from tests.harness.processes import fd_count, wait_for_fd_baseline, wait_for_process_group_gone


def _budget(
    *, seconds: float = 300.0, per_request: float = 60.0, monotonic: Callable[[], float] = lambda: 0.0,
) -> git_ops.GitHubRequestBudget:
    now = monotonic()
    return git_ops.GitHubRequestBudget(deadline=now + seconds, per_request_seconds=per_request, monotonic=monotonic)


class _BlockingAuth:
    def __init__(self, loop: asyncio.AbstractEventLoop) -> None:
        self._loop = loop
        self.started = asyncio.Event()
        self.release = threading.Event()
        self.finished = threading.Event()

    def environment_for_request(self) -> None:
        self._loop.call_soon_threadsafe(self.started.set)
        try:
            assert self.release.wait(timeout=30)
        finally:
            self.finished.set()


def _trigger_wait_for_timeout(
    monkeypatch: pytest.MonkeyPatch, trigger: asyncio.Event, *, on_call: int = 1,
) -> list[float | None]:
    real_wait_for = asyncio.wait_for
    seen_timeouts: list[float | None] = []
    calls = 0

    async def patched_wait_for(awaitable: Any, timeout: float | None) -> Any:
        nonlocal calls
        calls += 1
        if calls != on_call:
            return await real_wait_for(awaitable, timeout=timeout)
        seen_timeouts.append(timeout)
        inner = asyncio.ensure_future(awaitable)
        try:
            await real_wait_for(trigger.wait(), timeout=30)
        finally:
            inner.cancel()
            await asyncio.gather(inner, return_exceptions=True)
        raise TimeoutError

    monkeypatch.setattr(git_process, "asyncio", SimpleNamespace(
        create_subprocess_exec=asyncio.create_subprocess_exec,
        subprocess=asyncio.subprocess,
        to_thread=asyncio.to_thread,
        wait_for=patched_wait_for,
    ))
    return seen_timeouts


def _page_endpoint(endpoint: str, page: int, *, per_page: int = 100) -> str:
    separator = "&" if "?" in endpoint else "?"
    return f"{endpoint}{separator}per_page={per_page}&page={page}"


def _forbid_spawn(monkeypatch: pytest.MonkeyPatch, message: str) -> list[Any]:
    """Patch the ``gh`` subprocess seam to reject any spawn with *message*. Returns the observation list; an empty
    list proves the path under test never reached the process boundary."""
    spawn_calls: list[Any] = []
    async def create_process(*args: Any, **kwargs: Any) -> Any:
        spawn_calls.append((args, kwargs))
        raise AssertionError(message)
    monkeypatch.setattr("daydream.git_ops.process.asyncio.create_subprocess_exec", create_process)
    return spawn_calls


async def test_sync_and_async_requests_share_one_session_refresh(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path,
) -> None:
    """Concurrent sync/async requests share one refresh while independent sessions and snapshots stay isolated."""
    monkeypatch.setenv("GITHUB_TOKEN", "ambient-token-must-not-merge")
    captured: list[dict[str, str] | None] = []
    refresh_calls = other_refreshes = 0

    class CompletedProcess:
        returncode = 0
        async def communicate(self) -> tuple[bytes, bytes]:
            return b"{}", b""

    loop = asyncio.get_running_loop()
    in_refresh = asyncio.Event()
    release_refresh = threading.Event()

    def refresh() -> tuple[git_ops.StaticGitHubAuth, float]:
        nonlocal refresh_calls
        refresh_calls += 1
        if refresh_calls == 1:
            loop.call_soon_threadsafe(in_refresh.set)
            assert release_refresh.wait(timeout=15)
        else:
            release_refresh.set()
        return (
            git_ops.StaticGitHubAuth({"PATH": "/tools", "GH_TOKEN": "ghs_shared_fresh_token_1234567890"}), float("inf"),
        )

    def refresh_other() -> tuple[git_ops.StaticGitHubAuth, float]:
        nonlocal other_refreshes
        other_refreshes += 1
        return (
            git_ops.StaticGitHubAuth({"PATH": "/other/tools", "GH_TOKEN": "ghs_other_fresh_token_1234567890"}),
            float("inf"),
        )

    def run_process(*args: Any, **kwargs: Any) -> subprocess.CompletedProcess[str]:
        captured.append(kwargs["env"])
        return subprocess.CompletedProcess(args[0], 0, "{}", "")

    async def create_process(*_args: Any, **kwargs: Any) -> CompletedProcess:
        captured.append(kwargs["env"])
        return CompletedProcess()

    auth = git_ops.RefreshingGitHubAuth(
        git_ops.StaticGitHubAuth({"PATH": "/tools", "GH_TOKEN": "ghs_shared_expired_token_1234567890"}), expires_at=0,
        refresh=refresh,
    )
    real_lock = auth._lock
    lock_entries = 0

    class _ContendedLock:
        def __enter__(self) -> bool:
            nonlocal lock_entries
            lock_entries += 1
            if lock_entries == 2:
                release_refresh.set()
            return real_lock.__enter__()

        def __exit__(self, *args: Any) -> None:
            real_lock.__exit__(*args)

    monkeypatch.setattr(auth, "_lock", _ContendedLock())
    other = git_ops.RefreshingGitHubAuth(
        git_ops.StaticGitHubAuth({"PATH": "/other/tools", "GH_TOKEN": "ghs_other_expired_token_1234567890"}),
        expires_at=0, refresh=refresh_other,
    )
    source = {"PATH": "/tools", "GH_TOKEN": "ghs_static_token_1234567890"}
    static = git_ops.StaticGitHubAuth(source)
    source["GH_TOKEN"] = "mutated"
    monkeypatch.setattr(subprocess, "run", run_process)
    monkeypatch.setattr(git_process, "asyncio", SimpleNamespace(
        create_subprocess_exec=create_process,
        subprocess=asyncio.subprocess,
        to_thread=asyncio.to_thread,
        wait_for=asyncio.wait_for,
    ))

    async def async_after_refresh_enters() -> Any:
        await asyncio.wait_for(in_refresh.wait(), timeout=15)
        return await git_process._run_gh_async(tmp_path, ["api", "/user"], auth=auth, budget=_budget())

    try:
        await asyncio.gather(
            asyncio.to_thread(git_process._run_gh, tmp_path, ["api", "/user"], auth=auth),
            async_after_refresh_enters(),
            git_process._run_gh_async(tmp_path, ["api", "/user"], auth=other, budget=_budget()),
            asyncio.to_thread(git_process._run_gh, tmp_path, ["api", "/user"], auth=static),
        )
    finally:
        release_refresh.set()
    assert refresh_calls == 1 and other_refreshes == 1
    assert len(captured) == 4
    assert captured.count({"PATH": "/tools", "GH_TOKEN": "ghs_shared_fresh_token_1234567890"}) == 2
    assert captured.count({"PATH": "/other/tools", "GH_TOKEN": "ghs_other_fresh_token_1234567890"}) == 1
    assert captured.count({"PATH": "/tools", "GH_TOKEN": "ghs_static_token_1234567890"}) == 1
    assert "ghs_static_token" not in repr(static)
    await git_process._run_gh_async(tmp_path, ["api", "/user"], auth=git_ops.INHERIT_GITHUB_AUTH, budget=_budget())
    assert captured[-1] is None


async def test_async_gh_requests_never_spawn_after_auth_or_budget_failure(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path,
) -> None:
    """Expired budgets, slow or cancelled auth resolution and spawn failures never reach a running gh request."""
    auth_calls = 0
    class Auth:
        def environment_for_request(self) -> None:
            nonlocal auth_calls
            auth_calls += 1
    spawn_calls = _forbid_spawn(monkeypatch, "a failed auth or budget must not spawn gh")
    budget = git_ops.GitHubRequestBudget(deadline=0.0, per_request_seconds=1.0, monotonic=lambda: 1.0)
    with pytest.raises(git_ops.DeadlineExpired):
        await git_process._run_gh_async(tmp_path, ["api", "/user"], auth=Auth(), budget=budget)
    assert auth_calls == 0
    times = iter((0.0, 2.0))
    budget = git_ops.GitHubRequestBudget(deadline=1.0, per_request_seconds=1.0, monotonic=lambda: next(times))
    with pytest.raises(git_ops.DeadlineExpired):
        await git_process._run_gh_async(tmp_path, ["api", "/user"], auth=git_ops.INHERIT_GITHUB_AUTH, budget=budget)

    loop = asyncio.get_running_loop()
    cancel_auth, timeout_auth = _BlockingAuth(loop), _BlockingAuth(loop)
    task = asyncio.create_task(
        git_process._run_gh_async(tmp_path, ["api", "/user"], auth=cancel_auth, budget=_budget())
    )
    try:
        await asyncio.wait_for(cancel_auth.started.wait(), timeout=15)
        heartbeat = asyncio.Event()
        loop.call_soon(heartbeat.set)
        await asyncio.wait_for(heartbeat.wait(), timeout=15)
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task

        with monkeypatch.context() as mp:
            seen_timeouts = _trigger_wait_for_timeout(mp, timeout_auth.started)
            with pytest.raises(git_ops.GitTimeoutError, match="authentication timed out") as timed_out:
                await git_process._run_gh_async(
                    tmp_path, ["api", "Authorization: Bearer secret-value"], auth=timeout_auth,
                    budget=_budget(seconds=2, per_request=0.05),
                )
        assert seen_timeouts == [0.05]
        assert "secret-value" not in str(timed_out.value) and timed_out.value.__cause__ is None
    finally:
        for blocker in (cancel_auth, timeout_auth):
            blocker.release.set()
            if blocker.started.is_set():
                assert await asyncio.to_thread(blocker.finished.wait, 15)
    assert spawn_calls == []

    async def missing_gh(*_args: Any, **_kwargs: Any) -> Any:
        raise FileNotFoundError("gh executable is absent")
    monkeypatch.setattr("daydream.git_ops.process.asyncio.create_subprocess_exec", missing_gh)
    with pytest.raises(git_ops.GitError, match="FileNotFoundError: gh executable is absent"):
        await git_process._run_gh_async(tmp_path, ["api", "/user"], budget=_budget())


async def test_bounded_github_reads_fail_closed_at_shape_and_limit_boundaries(fake_gh: FakeGh, tmp_path: Path) -> None:
    """Pagination limits, envelopes, capacity and absence are never read as a complete or empty answer."""
    with pytest.raises(git_ops.GitError, match="pagination limits must be positive"):
        await git_ops.gh_api_bounded_pages(
            tmp_path, "repos/acme/widgets/statuses", envelope=None,
            limits=git_ops.GitHubPageLimits(per_page=100, max_pages=0), budget=_budget(),
        )
    assert fake_gh.process_calls() == []

    calls = 0
    for index, (response, expected_error) in enumerate([
        ({"total_count": 2, "workflows": [{"id": 1}]}, "incomplete"),
        ({"total_count": 1001, "workflows": []}, "pagination limit"),  # rejected before a second call
        ([], "shape"), ({"workflows": "wrong"}, "shape"),
    ]):
        endpoint = f"repos/acme/widgets{index}/actions/workflows"
        fake_gh.set_response("GET", _page_endpoint(endpoint, 1), response)
        with pytest.raises(git_ops.GitError, match=expected_error):
            await git_ops.gh_api_bounded_pages(
                tmp_path, endpoint, envelope="workflows", limits=git_ops.GitHubPageLimits(), budget=_budget(),
            )
        calls += 1
        assert len(fake_gh.process_calls()) == calls

    max_pages = 2
    endpoint = "repos/acme/widgets/commits/" + "f" * 40 + "/statuses"
    for page in range(1, max_pages + 1):
        fake_gh.set_response(
            "GET", _page_endpoint(endpoint, page, per_page=2), [{"id": page * 2 - 1}, {"id": page * 2}],
        )
    with pytest.raises(git_ops.GitError, match="pagination limit"):
        await git_ops.gh_api_bounded_pages(
            tmp_path, endpoint, envelope=None, limits=git_ops.GitHubPageLimits(per_page=2, max_pages=max_pages),
            budget=_budget(),
        )
    assert len(fake_gh.process_calls()) == calls + max_pages

    protection = "repos/acme/widgets/branches/main/protection/required_status_checks"
    fake_gh.set_response("GET", protection, {"__error__": "gh: Branch not protected (HTTP 404)"})
    assert await git_ops.gh_classic_required_checks(tmp_path, "acme", "widgets", "main", budget=_budget()) is None
    for response, error in [
        ({"__error__": "API rate limit exceeded (HTTP 403)"}, git_ops.RateLimitError), ([], git_ops.GitError),
    ]:
        fake_gh.set_response("GET", protection, response)
        with pytest.raises(error):
            await git_ops.gh_classic_required_checks(tmp_path, "acme", "widgets", "main", budget=_budget())
    fake_gh.set_response("GET", "repos/acme/widgets/pulls/7", [])
    with pytest.raises(git_ops.GitError):
        await git_ops.gh_pr_ci_snapshot(tmp_path, "acme", "widgets", 7, budget=_budget())


async def test_timed_out_request_kills_reaps_its_process_group_and_closes_fds(
    fake_gh: FakeGh, tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A per-request timeout kills the whole gh process group, reaps it and leaks no descriptors."""
    baseline = fd_count()
    endpoint = "repos/acme/widgets/commits/" + "f" * 40 + "/statuses"
    pid_fifo = tmp_path / "timeout-pids.fifo"
    os.mkfifo(pid_fifo, 0o600)
    fake_gh.serve_blocking_process("GET " + _page_endpoint(endpoint, 1), pid_file=pid_fifo)

    trigger_timeout = asyncio.Event()
    _trigger_wait_for_timeout(monkeypatch, trigger_timeout, on_call=2)
    request = asyncio.create_task(git_ops.gh_api_bounded_pages(
        tmp_path, endpoint, envelope=None, limits=git_ops.GitHubPageLimits(), budget=_budget(),
    ))
    try:
        pids = await read_blocking_pids(pid_fifo)
    except BaseException:
        request.cancel()
        await asyncio.gather(request, return_exceptions=True)
        raise
    trigger_timeout.set()
    with pytest.raises(git_ops.GitTimeoutError, match="timed out"):
        await request
    await wait_for_process_group_gone(pids["direct"])
    assert pids["direct"] != pids["grandchild"]
    await wait_for_fd_baseline(baseline)
    assert len(fake_gh.process_calls()) == 1

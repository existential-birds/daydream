"""Remote CI harness: a real pre-push hook hands the pushed SHA (via FIFO) to a seeder thread, then blocks
until that SHA's identity and evidence are served; ``NoCIRemote`` serves a landed push whose PR has no CI."""

from __future__ import annotations

import os
import re
import select
import shlex
from concurrent.futures import Future, ThreadPoolExecutor
from typing import TYPE_CHECKING, NamedTuple

import anyio

from daydream import remote_ci
from tests.harness.git_helpers import git

if TYPE_CHECKING:
    from collections.abc import Callable
    from pathlib import Path

    import pytest

    from daydream.git.models import GitHubAuth
    from tests.harness.fake_gh import FakeGitHubClient

_SHA_LINE = re.compile(rb"(?m)^([0-9a-f]{40})$")
PR_NUMBER = 7
BASE_REPOSITORY = "base-user/project"
HEAD_REPOSITORY = "fork-user/project"
_REAL_WAIT = remote_ci.wait
_LIMITS = remote_ci.Limits(poll_s=30, discovery_s=60, completion_s=120, request_s=60)


def seed_pr_identity(fake_gh: FakeGitHubClient, *, head_sha: str, branch: str = "feature") -> None:
    fake_gh.monkeypatch.setenv("GH_REPO", BASE_REPOSITORY)
    fake_gh.serve_pull(BASE_REPOSITORY, PR_NUMBER, head=(branch, head_sha), head_repo=HEAD_REPOSITORY)


def serve_no_ci_policy(fake_gh: FakeGitHubClient, base: str = BASE_REPOSITORY) -> None:
    fake_gh.set_response("GET", f"repos/{base}/rules/branches/main?per_page=100&page=1", [])
    fake_gh.set_response("GET", f"repos/{base}/branches/main/protection/required_status_checks", None)
    fake_gh.set_response("GET", f"repos/{base}/actions/workflows?per_page=100&page=1",
                         {"total_count": 0, "workflows": []})


def serve_commit_ci(fake_gh: FakeGitHubClient, base: str, sha: str, checks: list[dict[str, object]]) -> None:
    commit = f"repos/{base}/commits/{sha}"
    fake_gh.set_response("GET", f"{commit}/check-runs?filter=latest&per_page=100&page=1",
                         {"total_count": len(checks), "check_runs": checks})
    fake_gh.set_response("GET", f"{commit}/statuses?per_page=100&page=1", [])


async def virtual_wait(target: remote_ci.RemoteCITarget, *, auth: GitHubAuth | None,
                       publish: Callable[[remote_ci.RemoteCIOutcome], None],
                       limits: remote_ci.Limits = _LIMITS, **_: object) -> remote_ci.RemoteCIOutcome:
    """The real waiter on a virtual clock that only its sleeps advance."""
    now = [0.0]

    async def advance(delay: float) -> None:
        now[0] += delay
        await anyio.lowlevel.checkpoint()
    return await _REAL_WAIT(target, auth=auth, publish=publish, limits=limits, clock=lambda: now[0], sleep=advance)


class _Seeder(NamedTuple):
    future: Future[None]
    stop_w: int
    pushed_shas: list[str]
    fds: tuple[int, ...]


def _start_seeder(project: Path, fake_gh: FakeGitHubClient, hook_marker: Path,
                  on_pushed: Callable[[str], None] | None) -> _Seeder:
    """Install the FIFO pre-push hook; without *on_pushed* the PR read blocks until cancelled."""
    sha_fifo, ready_fifo = (hook_marker.with_name(f"{hook_marker.name} {name}.fifo") for name in ("sha", "ready"))
    for fifo in (sha_fifo, ready_fifo):
        os.mkfifo(fifo, 0o600)
    sha_fd, ready_fd = os.open(sha_fifo, os.O_RDWR | os.O_NONBLOCK), os.open(ready_fifo, os.O_RDWR)
    stop_r, stop_w = os.pipe()
    hook = project / ".git" / "hooks" / "pre-push"
    assert not hook.exists(), f"refusing to replace existing pre-push hook: {hook}"
    hook.write_text("#!/bin/sh\nread local_ref local_sha remote_ref remote_sha\n"
                    f"printf '%s\\n' ran > {shlex.quote(str(hook_marker))}\n"
                    f"printf '%s\\n' \"$local_sha\" > {shlex.quote(str(sha_fifo))}\n"
                    f"read _ < {shlex.quote(str(ready_fifo))}\n")
    hook.chmod(0o755)
    pushed_shas: list[str] = []

    def seed() -> None:
        received = b""
        try:
            while not (match := _SHA_LINE.search(received)):
                if sha_fd not in select.select([sha_fd, stop_r], [], [])[0]:
                    return
                received += os.read(sha_fd, 4096)
            pushed_shas.append(sha := match.group(1).decode())
            if on_pushed is not None:
                on_pushed(sha)
            else:
                fake_gh.serve_blocking("GET", f"repos/{BASE_REPOSITORY}/pulls/{PR_NUMBER}")
        finally:
            os.write(ready_fd, b"ready\n")  # never leave the hook blocked, even when seeding failed
    executor = ThreadPoolExecutor(max_workers=1)
    future = executor.submit(seed)
    executor.shutdown(wait=False)
    return _Seeder(future, stop_w, pushed_shas, (sha_fd, ready_fd, stop_r))


class NoCIRemote:
    """Route a GitHub-shaped remote to a real bare repo, serve no-CI evidence, and wait on a virtual clock."""

    pr_number = PR_NUMBER
    base_repository = BASE_REPOSITORY

    def __init__(self, fake_gh: FakeGitHubClient, monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
        self._fake_gh, self._tmp_path, self._seeders = fake_gh, tmp_path, list[_Seeder]()
        monkeypatch.setattr(remote_ci, "wait", virtual_wait)

    def connect(self, repo: Path, bare: Path, *, pr_branch: str | None = None, block: bool = False) -> None:
        """``block`` holds the post-push PR read open until the run is cancelled."""
        raw_remote = f"https://github.com/{HEAD_REPOSITORY}.git"
        git(repo, "config", f"url.{bare.resolve().as_uri()}.insteadOf", raw_remote)
        git(repo, "remote", "set-url" if "origin" in git(repo, "remote").splitlines() else "add", "origin", raw_remote)
        branch = pr_branch or git(repo, "branch", "--show-current")
        seed_pr_identity(self._fake_gh, branch=branch, head_sha=git(repo, "rev-parse", "HEAD"))
        serve_no_ci_policy(self._fake_gh)

        def seed_pushed(head_sha: str) -> None:
            pull = self._fake_gh.serve_pull(BASE_REPOSITORY, PR_NUMBER, head=(branch, head_sha),
                                            head_repo=HEAD_REPOSITORY)  # served by reference, so updates apply
            pull.update(merge_commit_sha=None, base={**pull["base"], "repo": {"full_name": BASE_REPOSITORY}})
            serve_commit_ci(self._fake_gh, BASE_REPOSITORY, head_sha, [])
        marker = self._tmp_path / f"remote-ci-{len(self._seeders)}"
        self._seeders.append(_start_seeder(repo, self._fake_gh, marker, None if block else seed_pushed))

    def finish(self) -> None:
        """Stop each seeder and re-raise its failure in the owning test."""
        for seeder in self._seeders:
            os.close(seeder.stop_w)
            try:
                seeder.future.result(timeout=15)
            finally:
                for fd in seeder.fds:
                    os.close(fd)
            assert seeder.pushed_shas, "real push never reached the pre-push hook"

"""Real-Git/Fake-GitHub harness for the remote-CI evidence paths.

The real pre-push hook publishes the pushed SHA over a FIFO and blocks until a seeder thread
has served that SHA's identity and evidence. ``NoCIRemote`` is the fixture-facing wrapper for
"a push that lands and whose PR has no configured CI"; the cancellation test drives
:func:`start_remote_ci_fake` directly.
"""

from __future__ import annotations

import os
import re
import select
import shlex
from concurrent.futures import Future, ThreadPoolExecutor
from typing import TYPE_CHECKING, NamedTuple

import anyio

from daydream.remote_ci import wait as remote_wait
from tests.harness.git_helpers import git

if TYPE_CHECKING:
    from collections.abc import Callable
    from pathlib import Path

    import pytest

    from daydream import remote_ci
    from daydream.git.models import GitHubAuth
    from tests.harness.fake_gh import FakeGitHubClient

_SHA_LINE = re.compile(rb"(?m)^([0-9a-f]{40})$")
PR_NUMBER = 7
BASE_REPOSITORY = "base-user/project"
HEAD_REPOSITORY = "fork-user/project"


def _read_pushed_sha(sha_fd: int, stop_fd: int) -> str | None:
    """Wait until the pre-push hook writes a full SHA line, or ``None`` once stop is signalled."""
    received = b""
    while True:
        readable, _, _ = select.select([sha_fd, stop_fd], [], [])
        if sha_fd not in readable:
            return None
        received += os.read(sha_fd, 4096)
        if match := _SHA_LINE.search(received):
            return match.group(1).decode()


def seed_pr_identity(fake_gh: FakeGitHubClient, *, head_sha: str, branch: str = "feature") -> None:
    """Publish the selected base repository and its PR naming ``head_sha``."""
    fake_gh.monkeypatch.setenv("GH_REPO", BASE_REPOSITORY)
    fake_gh.serve_pull(BASE_REPOSITORY, PR_NUMBER, head=(branch, head_sha), head_repo=HEAD_REPOSITORY)


def serve_no_ci_policy(fake_gh: FakeGitHubClient) -> None:
    """Publish an unprotected ``main`` with no rulesets and no workflows: the policy read once per wait."""
    fake_gh.set_response("GET", f"repos/{BASE_REPOSITORY}/rules/branches/main?per_page=100&page=1", [])
    fake_gh.set_response("GET", f"repos/{BASE_REPOSITORY}/branches/main/protection/required_status_checks", None)
    fake_gh.set_response("GET", f"repos/{BASE_REPOSITORY}/actions/workflows?per_page=100&page=1",
                         {"total_count": 0, "workflows": []})


def serve_no_ci_evidence(fake_gh: FakeGitHubClient, *, branch: str, head_sha: str) -> None:
    """Publish the exact-SHA REST catalog proving the PR has no configured CI."""
    head = {"ref": branch, "sha": head_sha, "repo": {"name": "project", "full_name": HEAD_REPOSITORY}}
    fake_gh.set_response("GET", f"repos/{BASE_REPOSITORY}/pulls/{PR_NUMBER}", {
        "number": PR_NUMBER, "html_url": f"https://github.com/{BASE_REPOSITORY}/pull/{PR_NUMBER}", "state": "open",
        "base": {"ref": "main", "sha": "0" * 40, "repo": {"name": "project", "full_name": BASE_REPOSITORY}},
        "head": head, "merge_commit_sha": None})
    serve_no_ci_policy(fake_gh)
    commit = f"repos/{BASE_REPOSITORY}/commits/{head_sha}"
    fake_gh.set_response("GET", f"{commit}/check-runs?filter=latest&per_page=100&page=1",
                         {"total_count": 0, "check_runs": []})
    fake_gh.set_response("GET", f"{commit}/statuses?per_page=100&page=1", [])


class RemoteCISeeder(NamedTuple):
    """A running seeder plus the state its owning test asserts on."""

    future: Future[None]
    stop_w: int
    pushed_shas: list[str]
    fds: tuple[int, ...]


def start_remote_ci_fake(
    project: Path, fake_gh: FakeGitHubClient, hook_marker: Path, *, on_pushed: Callable[[str], None] | None = None,
) -> RemoteCISeeder:
    """Install a pre-push hook that hands the pushed SHA to a seeder thread over POSIX FIFOs.

    *on_pushed* seeds the caller's evidence for that SHA; without it the PR read
    blocks until cancelled (``fake_gh.blocked`` marks it in flight).
    """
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
        try:
            if (sha := _read_pushed_sha(sha_fd, stop_r)) is None:
                return
            pushed_shas.append(sha)
            if on_pushed is not None:
                on_pushed(sha)
            else:
                fake_gh.serve_blocking("GET", f"repos/{BASE_REPOSITORY}/pulls/{PR_NUMBER}")
        finally:
            os.write(ready_fd, b"ready\n")  # never leave the hook blocked, even when seeding failed

    executor = ThreadPoolExecutor(max_workers=1)
    future = executor.submit(seed)
    executor.shutdown(wait=False)
    return RemoteCISeeder(future, stop_w, pushed_shas, (sha_fd, ready_fd, stop_r))


def finish_remote_ci_fake(seeder: RemoteCISeeder) -> None:
    """Stop the seeder and re-raise its failure before its owning test releases fixture state."""
    os.close(seeder.stop_w)
    try:
        seeder.future.result(timeout=15)
    finally:
        for fd in seeder.fds:
            os.close(fd)


def _virtual_remote_ci_clock(monkeypatch: pytest.MonkeyPatch) -> None:
    """Drive ``remote_ci.wait.wait`` on a virtual monotonic clock with zero wall-clock sleeps and short spans."""
    real_wait = remote_wait.wait
    limits = remote_wait.Limits(poll_s=30, discovery_s=60, completion_s=120, request_s=60)

    async def wait(target: remote_ci.RemoteCITarget, *, auth: GitHubAuth | None,
                   publish: Callable[[remote_ci.RemoteCIOutcome], None], **_: object) -> remote_ci.RemoteCIOutcome:
        now = [0.0]

        async def advance(delay: float) -> None:
            now[0] += delay
            await anyio.sleep(0)

        return await real_wait(target, auth=auth, publish=publish, limits=limits, clock=lambda: now[0], sleep=advance)

    monkeypatch.setattr(remote_wait, "wait", wait)


class NoCIRemote:
    """Route a GitHub-shaped remote to a real bare repo and serve no-CI evidence."""

    pr_number = PR_NUMBER
    base_repository = BASE_REPOSITORY
    head_repository = HEAD_REPOSITORY

    def __init__(self, fake_gh: FakeGitHubClient, monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
        self._fake_gh, self._tmp_path, self._seeders = fake_gh, tmp_path, list[RemoteCISeeder]()
        _virtual_remote_ci_clock(monkeypatch)

    def connect(self, repo: Path, bare: Path, *, remote: str = "origin", pr_branch: str | None = None) -> None:
        """Connect *remote* through a GitHub URL and seed exact-SHA no-CI state for a PR naming *pr_branch*."""
        raw_remote = f"https://github.com/{self.head_repository}.git"
        git(repo, "config", f"url.{bare.resolve().as_uri()}.insteadOf", raw_remote)
        git(repo, "remote", "set-url" if remote in git(repo, "remote").splitlines() else "add", remote, raw_remote)
        branch = pr_branch or git(repo, "branch", "--show-current")
        seed_pr_identity(self._fake_gh, branch=branch, head_sha=git(repo, "rev-parse", "HEAD"))

        def seed_pushed(head_sha: str) -> None:
            seed_pr_identity(self._fake_gh, branch=branch, head_sha=head_sha)
            serve_no_ci_evidence(self._fake_gh, branch=branch, head_sha=head_sha)

        marker = self._tmp_path / f"remote-ci-{len(self._seeders)}"
        self._seeders.append(start_remote_ci_fake(repo, self._fake_gh, marker, on_pushed=seed_pushed))

    def finish(self) -> None:
        """Join each seeder and surface its failure in the owning test."""
        for seeder in self._seeders:
            finish_remote_ci_fake(seeder)
            assert seeder.pushed_shas, "real push never reached the pre-push hook"

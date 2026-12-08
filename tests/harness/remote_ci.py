"""Real-Git/Fake-GitHub harness for remote CI: a real pre-push hook hands the pushed SHA to a seeder thread.

The hook writes the SHA to a FIFO and blocks until the seeder has served that SHA's identity and
evidence. ``NoCIRemote`` serves "a push that lands and whose PR has no configured CI".
"""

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


def seed_pr_identity(fake_gh: FakeGitHubClient, *, head_sha: str, branch: str = "feature") -> None:
    """Select the base repository and serve its PR naming ``head_sha``."""
    fake_gh.monkeypatch.setenv("GH_REPO", BASE_REPOSITORY)
    fake_gh.serve_pull(BASE_REPOSITORY, PR_NUMBER, head=(branch, head_sha), head_repo=HEAD_REPOSITORY)


def serve_no_ci_policy(fake_gh: FakeGitHubClient, base: str = BASE_REPOSITORY) -> None:
    """An unprotected ``main`` with no rulesets and no workflows."""
    fake_gh.set_response("GET", f"repos/{base}/rules/branches/main?per_page=100&page=1", [])
    fake_gh.set_response("GET", f"repos/{base}/branches/main/protection/required_status_checks", None)
    fake_gh.set_response("GET", f"repos/{base}/actions/workflows?per_page=100&page=1",
                         {"total_count": 0, "workflows": []})


def serve_commit_ci(fake_gh: FakeGitHubClient, base: str, sha: str, checks: list[dict[str, object]]) -> None:
    """Serve ``checks`` and no statuses for exactly ``sha``."""
    commit = f"repos/{base}/commits/{sha}"
    fake_gh.set_response("GET", f"{commit}/check-runs?filter=latest&per_page=100&page=1",
                         {"total_count": len(checks), "check_runs": checks})
    fake_gh.set_response("GET", f"{commit}/statuses?per_page=100&page=1", [])


class RemoteCISeeder(NamedTuple):
    future: Future[None]
    stop_w: int
    pushed_shas: list[str]
    fds: tuple[int, ...]


def start_remote_ci_fake(project: Path, fake_gh: FakeGitHubClient, hook_marker: Path, *,
                         on_pushed: Callable[[str], None] | None = None) -> RemoteCISeeder:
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
    return RemoteCISeeder(future, stop_w, pushed_shas, (sha_fd, ready_fd, stop_r))


def finish_remote_ci_fake(seeder: RemoteCISeeder) -> None:
    """Stop the seeder and re-raise its failure before its owning test releases fixture state."""
    os.close(seeder.stop_w)
    try:
        seeder.future.result(timeout=15)
    finally:
        for fd in seeder.fds:
            os.close(fd)


class NoCIRemote:
    """Route a GitHub-shaped remote to a real bare repo, serve no-CI evidence, and wait on a virtual clock."""

    pr_number = PR_NUMBER
    base_repository = BASE_REPOSITORY

    def __init__(self, fake_gh: FakeGitHubClient, monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
        self._fake_gh, self._tmp_path, self._seeders = fake_gh, tmp_path, list[RemoteCISeeder]()
        real_wait, limits = remote_ci.wait, remote_ci.Limits(poll_s=30, discovery_s=60, completion_s=120, request_s=60)

        async def wait(target: remote_ci.RemoteCITarget, *, auth: GitHubAuth | None,
                       publish: Callable[[remote_ci.RemoteCIOutcome], None], **_: object) -> remote_ci.RemoteCIOutcome:
            now = [0.0]

            async def advance(delay: float) -> None:
                now[0] += delay
                await anyio.sleep(0)

            return await real_wait(target, auth=auth, publish=publish, limits=limits, clock=lambda: now[0],
                                   sleep=advance)

        monkeypatch.setattr(remote_ci, "wait", wait)

    def connect(self, repo: Path, bare: Path, *, pr_branch: str | None = None) -> None:
        """Connect ``origin`` through a GitHub URL and seed exact-SHA no-CI state for a PR naming *pr_branch*."""
        raw_remote = f"https://github.com/{HEAD_REPOSITORY}.git"
        git(repo, "config", f"url.{bare.resolve().as_uri()}.insteadOf", raw_remote)
        git(repo, "remote", "set-url" if "origin" in git(repo, "remote").splitlines() else "add", "origin", raw_remote)
        branch = pr_branch or git(repo, "branch", "--show-current")
        seed_pr_identity(self._fake_gh, branch=branch, head_sha=git(repo, "rev-parse", "HEAD"))

        def seed_pushed(head_sha: str) -> None:
            seed_pr_identity(self._fake_gh, branch=branch, head_sha=head_sha)
            self._fake_gh.set_response("GET", f"repos/{BASE_REPOSITORY}/pulls/{PR_NUMBER}", {
                "number": PR_NUMBER, "html_url": f"https://github.com/{BASE_REPOSITORY}/pull/{PR_NUMBER}",
                "state": "open", "merge_commit_sha": None,
                "base": {"ref": "main", "sha": "0" * 40, "repo": {"name": "project", "full_name": BASE_REPOSITORY}},
                "head": {"ref": branch, "sha": head_sha, "repo": {"name": "project", "full_name": HEAD_REPOSITORY}}})
            serve_no_ci_policy(self._fake_gh)
            serve_commit_ci(self._fake_gh, BASE_REPOSITORY, head_sha, [])

        marker = self._tmp_path / f"remote-ci-{len(self._seeders)}"
        self._seeders.append(start_remote_ci_fake(repo, self._fake_gh, marker, on_pushed=seed_pushed))

    def finish(self) -> None:
        """Join each seeder and surface its failure in the owning test."""
        for seeder in self._seeders:
            finish_remote_ci_fake(seeder)
            assert seeder.pushed_shas, "real push never reached the pre-push hook"

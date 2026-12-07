"""Real-Git/Fake-GitHub harness for the remote-CI evidence paths.

This module owns every fake-GitHub identity/evidence response the remote-CI tests
need, plus the one pre-push-hook seeder that publishes them for the *pushed* SHA.
``NoCIRemote`` is the fixture-facing convenience wrapper for "a push that lands
and whose PR has no configured CI"; the cancellation test drives
:func:`start_remote_ci_fake` directly.
"""

from __future__ import annotations

import os
import re
import select
import shlex
import threading
from collections.abc import Awaitable, Callable
from pathlib import Path
from typing import NamedTuple

import anyio
import pytest

from daydream import remote_ci
from tests.harness.fake_gh import FakeGh
from tests.harness.git_helpers import git

_FULL_SHA_RE = re.compile(r"[0-9a-f]{40}\Z")

# The single fixture PR identity every remote-CI test serves.
PR_NUMBER = 7
BASE_REPOSITORY = "base-user/project"
HEAD_REPOSITORY = "fork-user/project"


def _read_pushed_sha(sha_fd: int, stop_fd: int) -> str | None:
    """Wait via select() until the pre-push hook writes a 40-char SHA or stop is signalled."""
    buf = bytearray()
    while True:
        readable, _, _ = select.select([sha_fd, stop_fd], [], [])
        if sha_fd in readable:
            while True:
                try:
                    chunk = os.read(sha_fd, 256)
                except BlockingIOError:
                    break
                if not chunk:
                    return None
                buf.extend(chunk)
                while b"\n" in buf:
                    line, _, rest = buf.partition(b"\n")
                    buf[:] = rest
                    candidate = line.decode("utf-8").strip()
                    if _FULL_SHA_RE.fullmatch(candidate) is not None:
                        return candidate
        if stop_fd in readable:
            return None


def write_pre_push_sha_hook(project: Path, *, sha_fifo: Path, ready_fifo: Path, marker: Path | None = None,) -> None:
    """Install a pre-push hook that publishes the pushed SHA to *sha_fifo* and blocks on *ready_fifo*."""
    hook = project / ".git" / "hooks" / "pre-push"
    if hook.exists():
        raise AssertionError(f"refusing to replace existing pre-push hook: {hook}")
    marker_line = f"printf '%s\\n' ran > {shlex.quote(str(marker))}\n" if marker else ""
    hook.write_text(
        "#!/bin/sh\n"
        "read local_ref local_sha remote_ref remote_sha\n"
        f"{marker_line}"
        f"printf '%s\\n' \"$local_sha\" > {shlex.quote(str(sha_fifo))}\n"
        f"read _ < {shlex.quote(str(ready_fifo))}\n"
    )
    hook.chmod(0o755)


def seed_pr_identity(fake_gh: FakeGh, *, head_sha: str, branch: str = "feature", title: str = "Fix") -> None:
    """Publish P04 identity for *head_sha*: the repo view plus the PR view."""
    fake_gh.set_response("repo-view", value=BASE_REPOSITORY)
    fake_gh.serve_pr_view(
        {
            "number": PR_NUMBER, "title": title, "body": "", "state": "OPEN", "headRefName": branch,
            "baseRefName": "main", "headRefOid": head_sha,
            "url": f"https://github.com/{BASE_REPOSITORY}/pull/{PR_NUMBER}",
            "headRepository": {"nameWithOwner": HEAD_REPOSITORY}, "headRepositoryOwner": {"login": "fork-user"},
        }
    )


def serve_no_ci_evidence(fake_gh: FakeGh, *, branch: str, head_sha: str) -> None:
    """Publish the exact-SHA REST catalog proving PR 7 has no configured CI."""
    fake_gh.set_response("GET", f"repos/{BASE_REPOSITORY}/pulls/{PR_NUMBER}", {
            "number": PR_NUMBER, "html_url": f"https://github.com/{BASE_REPOSITORY}/pull/{PR_NUMBER}", "state": "open",
            "base": {"ref": "main", "repo": {"full_name": BASE_REPOSITORY}},
            "head": {"ref": branch, "sha": head_sha, "repo": {"full_name": HEAD_REPOSITORY}},
            "merge_commit_sha": None,
        }
    )
    fake_gh.set_response("GET", f"repos/{BASE_REPOSITORY}/rules/branches/main?per_page=100&page=1", [])
    fake_gh.set_response(
        "GET", f"repos/{BASE_REPOSITORY}/branches/main/protection/required_status_checks",
        {"strict": False, "contexts": [], "checks": []},
    )
    fake_gh.set_response("GET", f"repos/{BASE_REPOSITORY}/actions/workflows?per_page=100&page=1",
        {"total_count": 0, "workflows": []},
    )
    fake_gh.set_response(
        "GET", f"repos/{BASE_REPOSITORY}/commits/{head_sha}/check-runs?filter=latest&per_page=100&page=1",
        {"total_count": 0, "check_runs": []},
    )
    fake_gh.set_response("GET", f"repos/{BASE_REPOSITORY}/commits/{head_sha}/statuses?per_page=100&page=1", [])


class RemoteCISeeder(NamedTuple):
    """A running seeder thread plus the state its owning test asserts on."""

    thread: threading.Thread
    errors: list[BaseException]
    stop_w: int
    pushed_shas: list[str]
    fds: tuple[int, ...]


def start_remote_ci_fake(
    project: Path, fake_gh: FakeGh, hook_marker: Path, *, on_pushed: Callable[[str], None] | None = None,
) -> RemoteCISeeder:
    """Let the real pre-push hook publish the new SHA to the external fake over POSIX FIFOs.

    *on_pushed* seeds the caller's evidence for that SHA; without it the PR read
    becomes a gh process that never returns and writes its PIDs to a FIFO.
    """
    sha_fifo = hook_marker.with_name(hook_marker.name + " sha.fifo")
    ready_fifo = hook_marker.with_name(hook_marker.name + " ready.fifo")
    os.mkfifo(sha_fifo, 0o600)
    os.mkfifo(ready_fifo, 0o600)
    pid_fifo: Path | None = None
    if on_pushed is None:
        pid_fifo = hook_marker.with_name(hook_marker.name + " pids")
        os.mkfifo(pid_fifo, 0o600)
    sha_fd = os.open(sha_fifo, os.O_RDWR | os.O_NONBLOCK)
    ready_fd = os.open(ready_fifo, os.O_RDWR)
    stop_r, stop_w = os.pipe()
    write_pre_push_sha_hook(project, sha_fifo=sha_fifo, ready_fifo=ready_fifo, marker=hook_marker)
    errors: list[BaseException] = []
    pushed_shas: list[str] = []

    def seed() -> None:
        try:
            sha = _read_pushed_sha(sha_fd, stop_r)
            if sha is None:
                return
            pushed_shas.append(sha)
            if on_pushed is not None:
                on_pushed(sha)
            else:
                assert pid_fifo is not None
                fake_gh.serve_blocking_process(f"GET repos/{BASE_REPOSITORY}/pulls/{PR_NUMBER}", pid_file=pid_fifo)
            os.write(ready_fd, b"ready\n")
        except BaseException as exc:  # thread failures are re-raised by the test
            errors.append(exc)
            os.write(ready_fd, b"failed\n")

    thread = threading.Thread(target=seed, daemon=True)
    thread.start()
    return RemoteCISeeder(thread, errors, stop_w, pushed_shas, (sha_fd, ready_fd, stop_r))


def finish_remote_ci_fake(seeder: RemoteCISeeder) -> None:
    """Stop and join a seeder before its owning test releases fixture state."""
    os.close(seeder.stop_w)
    seeder.thread.join(timeout=15)
    for fd in seeder.fds:
        os.close(fd)
    assert not seeder.thread.is_alive(), "remote-CI seeding thread did not stop"
    assert seeder.errors == []


def _virtual_remote_ci_clock(monkeypatch: pytest.MonkeyPatch) -> None:
    """Advance ``wait_for_remote_ci`` on a virtual monotonic clock with zero wall-clock sleeps."""
    real_wait = remote_ci.wait_for_remote_ci

    async def wait(
        target: remote_ci.RemoteCITarget,
        *,
        fetcher: remote_ci.RemoteCIFetcher,
        limits: remote_ci.RemoteCILimits = remote_ci.DEFAULT_LIMITS,
        monotonic: Callable[[], float] = anyio.current_time,
        monotonic_started_at: float | None = None,
        sleep: Callable[[float], Awaitable[None]] = anyio.sleep,
        on_snapshot: Callable[[remote_ci.RemoteCIVerdict], None],
    ) -> remote_ci.RemoteCIVerdict:
        del monotonic, sleep
        now = 0.0 if monotonic_started_at is None else monotonic_started_at

        async def advance(delay: float) -> None:
            nonlocal now
            now += delay
            await anyio.sleep(0)

        return await real_wait(
            target, fetcher=fetcher, limits=limits, monotonic=lambda: now,
            monotonic_started_at=now, sleep=advance, on_snapshot=on_snapshot,
        )

    monkeypatch.setattr(remote_ci, "wait_for_remote_ci", wait)


class NoCIRemote:
    """Route a GitHub-shaped remote to a real bare repo and serve no-CI evidence."""

    pr_number = PR_NUMBER
    base_repository = BASE_REPOSITORY
    head_repository = HEAD_REPOSITORY

    def __init__(self, fake_gh: FakeGh, monkeypatch: pytest.MonkeyPatch, tmp_path: Path,) -> None:
        self._fake_gh = fake_gh
        self._tmp_path = tmp_path
        self._seeders: list[RemoteCISeeder] = []
        monkeypatch.setattr(remote_ci, "DEFAULT_LIMITS",
            remote_ci.RemoteCILimits(poll_seconds=30, discovery_seconds=60, completion_seconds=120,
                                     request_seconds=60),
        )
        _virtual_remote_ci_clock(monkeypatch)

    def connect(self, repo: Path, bare: Path, *, remote: str = "origin") -> None:
        """Connect *remote* through a GitHub URL and seed exact-SHA no-CI state."""
        raw_remote = f"https://github.com/{self.head_repository}.git"
        git(repo, "config", f"url.{bare.resolve().as_uri()}.insteadOf", raw_remote)
        git(repo, "remote", "set-url" if remote in git(repo, "remote").splitlines() else "add", remote, raw_remote)
        branch = git(repo, "branch", "--show-current")
        seed_pr_identity(self._fake_gh, branch=branch, head_sha=git(repo, "rev-parse", "HEAD"), title="Fixture PR")

        def seed_pushed(head_sha: str) -> None:
            seed_pr_identity(self._fake_gh, branch=branch, head_sha=head_sha, title="Fixture PR")
            serve_no_ci_evidence(self._fake_gh, branch=branch, head_sha=head_sha)

        marker = self._tmp_path / f"remote-ci-{len(self._seeders)}"
        self._seeders.append(start_remote_ci_fake(repo, self._fake_gh, marker, on_pushed=seed_pushed))

    def finish(self) -> None:
        """Join each seeding thread and surface its failure in the owning test."""
        for seeder in self._seeders:
            finish_remote_ci_fake(seeder)
            assert seeder.pushed_shas, "real push never reached the pre-push hook"

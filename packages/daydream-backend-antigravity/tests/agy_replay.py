"""Replay recorded ``agy`` stream-json through the driver's spawn seam.

Each backend instance first launches ``agy --version`` and then one process per
invocation, so every replay scripts both launches. The per-run directory is removed at
teardown; its files are captured when the invocation's process is spawned.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING

from daydream.backends import driver
from tests.harness.fake_cli_process import FakeCliProcess, FakeCliSpawner

if TYPE_CHECKING:
    import pytest

FIXTURES_DIR = Path(__file__).parent / "fixtures"


def fixture_lines(name: str) -> list[str]:
    return (FIXTURES_DIR / name).read_text().strip().split("\n")


@dataclass
class AgyReplay:
    """What the adapter launched, and each invocation's run directory as agy would have read it."""

    spawner: FakeCliSpawner
    run_dirs: list[Path] = field(default_factory=list)
    run_files: list[dict[str, str]] = field(default_factory=list)

    @property
    def invocations(self) -> list[tuple[str, ...]]:
        """Argv of every launch but the version checks."""
        return [argv for argv in self.spawner.argvs if "--version" not in argv]


def install_agy(
    monkeypatch: pytest.MonkeyPatch, *invocations: list[str], version: str = "1.5.15", exit_code: int = 0,
    stderr_lines: list[str] | None = None, hang: bool = False, stderr_held_open: bool = False,
) -> AgyReplay:
    """Script one version check followed by one launch per given stdout transcript."""
    replay = AgyReplay(FakeCliSpawner())
    scripts = [([version], False, 0), *((lines, hang, exit_code) for lines in invocations)]

    async def spawn(*args: str, **kwargs: object) -> FakeCliProcess:
        assert args[0] == "agy"
        if "--add-dir" in args:
            root = Path(args[args.index("--add-dir") + 1])
            replay.run_dirs.append(root)
            replay.run_files.append({path.relative_to(root).as_posix(): path.read_text()
                                     for path in sorted(root.rglob("*")) if path.is_file()})
        lines, hangs, code = scripts[len(replay.spawner.argvs)]
        replay.spawner.argvs.append(args)
        replay.spawner.kwargs.append(dict(kwargs))
        replay.spawner.entered.set()
        version_check = "--version" in args
        process = FakeCliProcess(lines, hang=hangs, exit_code=code,
                                 stderr_lines=None if version_check else stderr_lines,
                                 stderr_held_open=stderr_held_open and not version_check)
        replay.spawner.procs.append(process)
        return process

    monkeypatch.setattr("daydream.backends.driver.asyncio.create_subprocess_exec", spawn)
    return replay


def stall_when_blocked(monkeypatch: pytest.MonkeyPatch) -> None:
    """Expire the idle window as soon as a scripted child's stdout is drained but still open."""
    original = driver.CliProcess._readline  # noqa: SLF001 - the one deterministic idle-expiry seam

    async def readline(self: driver.CliProcess, stdout: object, timeout_s: float | None) -> bytes:
        buffered = getattr(stdout, "_buffer", b"")
        if timeout_s is not None and not buffered and not getattr(stdout, "at_eof", lambda: True)():
            raise driver.StreamStalledError(self.cli, timeout_s)
        return await original(self, stdout, timeout_s)  # type: ignore[arg-type]

    monkeypatch.setattr(driver.CliProcess, "_readline", readline)

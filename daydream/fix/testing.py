"""Resolve the canonical test recipe and run it on the host as typed, tree-bound evidence.

Passing requires exit status zero without timeout. Output is capped and redacted; a
timeout kills the whole process group, and the post-exit pipe drain is bounded.
"""

from __future__ import annotations

import asyncio
import codecs
import contextlib
import hashlib
import json
import os
import shlex
import shutil
import tomllib
from dataclasses import dataclass
from typing import TYPE_CHECKING

from daydream.evidence.lifecycle import phase_scope
from daydream.evidence.models import DaydreamPhase
from daydream.fix.models import (
    ExecutionKey,
    PackageFacts,
    ResolvedCommand,
    TestBlocked,
    TestCommand,
    TestFailed,
    TestPassed,
    TestRecipe,
    TestRun,
    UnresolvedCommand,
)
from daydream.git.models import GitError
from daydream.git.repo import GitRepo
from daydream.process_teardown import ProcessCleanupTimeout, terminate_process
from daydream.redaction import redact_structured_text

if TYPE_CHECKING:
    from collections.abc import Callable
    from pathlib import Path

    from daydream.fix.models import CommandSource, UnresolvedReason
    from daydream.repo_config import TestConfig

# Values shorter than this are not secret-shaped (``SHLVL=1``) and collide with ordinary output.
_MIN_REDACTED_ENV_VALUE_LENGTH = 8
_OUTPUT_LIMIT_CHARS = 512 * 1024
_DRAIN_S = 5.0
_MANIFESTS = ("pyproject.toml", "setup.cfg", "setup.py")
_LOCKFILES = (("uv.lock", "uv"), ("poetry.lock", "poetry"), ("Pipfile.lock", "pipenv"), ("requirements.txt", "pip"))
TAIL_LINES = 100


def _argv(raw: str | None) -> tuple[str, ...] | UnresolvedReason:
    if not raw:
        return "missing"
    if not raw.strip():
        return "blank"
    try:
        argv = tuple(shlex.split(raw))
    except ValueError:
        return "malformed"
    return argv if argv and argv[0].strip() and not any("\0" in arg for arg in argv) else "empty-argv"


def resolve_command(raw: str | None, source: CommandSource, *, cwd: Path) -> TestCommand:
    """Parse configured text into argv and check host executability without running anything."""
    argv = _argv(raw)
    if isinstance(argv, str):
        return UnresolvedCommand(reason=argv, source=source)
    if not _executable(argv[0], cwd):
        return UnresolvedCommand(reason="unavailable", source=source)
    return ResolvedCommand(argv=argv, source=source)


def _executable(name: str, cwd: Path) -> bool:
    """A path-bearing name must be an executable file; a bare name must be on PATH as seen from ``cwd``."""
    if "/" in name:
        path = cwd / name
        return path.is_file() and os.access(path, os.X_OK)
    # Relative PATH entries resolve from the suite cwd, as exec does.
    search = os.pathsep.join(str(cwd / part) for part in os.get_exec_path())
    return shutil.which(name, path=search) is not None


def _interpreter(root: Path) -> str | None:
    """``.python-version`` first, then the manifest's ``requires-python``."""
    try:
        if (root / ".python-version").exists():
            return (root / ".python-version").read_text(encoding="utf-8").strip() or None
        if (root / "pyproject.toml").exists():
            value = tomllib.loads((root / "pyproject.toml").read_text(encoding="utf-8")).get(
                "project", {}).get("requires-python")
            return value.strip() if isinstance(value, str) and value.strip() else None
    except (OSError, ValueError):  # TOMLDecodeError and UnicodeDecodeError are ValueErrors
        return None
    return None


def package_facts(root: Path) -> PackageFacts:
    """Hash the present manifests, the first lockfile and the Python pin; unreadable input voids the digest."""
    lock = next(((name, runner) for name, runner in _LOCKFILES if (root / name).exists()), None)
    names = sorted({*(name for name in _MANIFESTS if (root / name).exists()),
                    *(() if lock is None else (lock[0],)),
                    *((".python-version",) if (root / ".python-version").exists() else ())})
    runner = None if lock is None else lock[1]
    entries: dict[str, str] = {}
    for name in names:
        try:
            entries[name] = hashlib.sha256(name.encode() + b"\0" + (root / name).read_bytes()).hexdigest()
        except OSError:
            return PackageFacts(runner=runner, interpreter=_interpreter(root), config_digest=None)
    digest = hashlib.sha256(json.dumps(entries, sort_keys=True, separators=(",", ":")).encode()).hexdigest()
    return PackageFacts(runner=runner, interpreter=_interpreter(root), config_digest=digest)


def resolve_recipe(cli_command: str | None, config: TestConfig, *, repo: Path) -> TestRecipe:
    """A truthy CLI command outranks ``[test] command``; an unresolved command can never run."""
    command = (resolve_command(cli_command, "cli", cwd=repo) if cli_command
               else resolve_command(config.command, "config", cwd=repo))
    return TestRecipe(command=command, package=package_facts(repo),
                      required_suites=tuple(config.required_suites), wall_s=config.wall_s)


def recipe_prompt(prompt: str, recipe: TestRecipe) -> str:
    """Append the host-resolved recipe facts a fix or verify turn may rely on."""
    command = (" ".join(recipe.command.argv) if isinstance(recipe.command, ResolvedCommand)
               else "unresolved (no test command is configured)")
    suites = ", ".join(recipe.required_suites) or "none declared"
    return (f"{prompt}\n\nTEST RECIPE (host-resolved facts for this run):\n"
            f"- Authoritative command: `{command}`\n"
            f"- Runner: `{recipe.package.runner or 'unresolved'}`\n"
            f"- Interpreter: `{recipe.package.interpreter or 'unresolved'}`\n"
            f"- Declared required suites: {suites}\n"
            "A passed targeted check (a `-k` selector, a single file) never satisfies a declared required "
            "suite; only a passing run of the authoritative command does. Turns still do not install "
            "dependencies, download packages, or repair the environment.")


def tail(output: str) -> tuple[str, bool]:
    """The last ``TAIL_LINES`` lines and whether earlier lines were dropped."""
    lines = output.splitlines()
    return ("\n".join(lines[-TAIL_LINES:]), True) if len(lines) > TAIL_LINES else (output, False)


def redact_test_output(output: str, env: dict[str, str] | None = None) -> str:
    """Scrub structured secrets and secret-shaped environment values; fail closed if any survives."""
    redacted = redact_structured_text(output)
    values = [value for value in (os.environ if env is None else env).values()
              if len(value) >= _MIN_REDACTED_ENV_VALUE_LENGTH and value in redacted]
    for value in values:
        redacted = redacted.replace(value, "[REDACTED_ENV_VAR]")
    return "[REDACTION_FAILED]" if any(value in redacted for value in values) else redacted


@dataclass(frozen=True)
class Execution:
    """One bounded host command: exit status, timeout, capped output."""

    exit_status: int
    timed_out: bool
    output: str
    truncated: bool

    @property
    def passed(self) -> bool:
        return self.exit_status == 0 and not self.timed_out


async def _pump(stream: asyncio.StreamReader | None, chunks: list[str]) -> bool:
    """Decode one pipe into the shared capped buffer; return whether output was dropped."""
    if stream is None:
        return False
    decoder, dropped = codecs.getincrementaldecoder("utf-8")(errors="replace"), False
    while True:
        data = await stream.read(64 * 1024)
        text = decoder.decode(data, final=not data)
        room = _OUTPUT_LIMIT_CHARS - sum(map(len, chunks))
        dropped = dropped or len(text) > room
        if text[:room]:
            chunks.append(text[:room])
        if not data:
            return dropped


async def run_command(argv: tuple[str, ...], *, cwd: Path, wall_s: float) -> Execution:
    """Run argv in its own process group under a wall budget; spawn errors propagate."""
    env = dict(os.environ)
    async with phase_scope(DaydreamPhase.TEST_EXECUTION, host=True) as phase:
        proc = await asyncio.create_subprocess_exec(*argv, cwd=str(cwd), env=env, stdout=asyncio.subprocess.PIPE,
                                                    stderr=asyncio.subprocess.PIPE, start_new_session=True)
        chunks: list[str] = []
        pumps = asyncio.gather(_pump(proc.stdout, chunks), _pump(proc.stderr, chunks))
        timed_out = False
        try:
            status = await asyncio.wait_for(proc.wait(), wall_s)
        except TimeoutError:
            timed_out = True
            with contextlib.suppress(ProcessCleanupTimeout):  # still a timed-out run, not a spawn failure
                await terminate_process(proc)
            status = -1 if proc.returncode is None else proc.returncode
        except BaseException:
            await terminate_process(proc)
            raise
        # Descendants may hold the pipes open past the child's exit, so the drain is bounded too.
        try:
            dropped = any(await asyncio.wait_for(pumps, timeout=_DRAIN_S))
        except TimeoutError:
            dropped = True
        if timed_out:
            phase.stop_reason = "timed_out"
        return Execution(status, timed_out, redact_test_output("".join(chunks), env), dropped)


def head_sha(repo: Path) -> str:
    """HEAD, or empty for an unborn checkout, so identities still compare."""
    try:
        return GitRepo(repo).head_sha()
    except GitError:
        return ""


async def run_suite(repo: Path, recipe: TestRecipe, *, session_id: str, tree_key: Callable[[], str]) -> TestRun:
    """Run the canonical command once and bind the outcome to the tree it ran over."""
    before = tree_key()
    command = recipe.command
    if isinstance(command, ResolvedCommand):
        command = resolve_command(shlex.join(command.argv), command.source, cwd=repo)
    if isinstance(command, UnresolvedCommand):
        return TestBlocked(command=command, tree_key=before)
    key = ExecutionKey(session_id=session_id, argv=command.argv, package=recipe.package, tree_key=before,
                       head_sha=head_sha(repo))
    try:
        result = await run_command(command.argv, cwd=repo, wall_s=recipe.wall_s)
    except (OSError, ValueError):
        return TestBlocked(command=UnresolvedCommand(reason="spawn-failed", source=command.source), tree_key=before)
    after = tree_key()
    if result.passed:
        return TestPassed(key=key, output_tree_key=after, truncated=result.truncated)
    return TestFailed(key=key, output_tree_key=after, output=result.output,
                      outcome="timed-out" if result.timed_out else "truncated" if result.truncated else "failed")

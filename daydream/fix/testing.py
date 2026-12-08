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

    from daydream.fix.models import CommandSource
    from daydream.repo_config import TestConfig

# Values shorter than this are not secret-shaped (``SHLVL=1``) and collide with ordinary output.
_MIN_REDACTED_ENV_VALUE_LENGTH = 8
_OUTPUT_LIMIT_CHARS = 512 * 1024
_DRAIN_S = 5.0
_LOCKFILES = (("uv.lock", "uv"), ("poetry.lock", "poetry"), ("Pipfile.lock", "pipenv"), ("requirements.txt", "pip"))
TAIL_LINES = 100


def resolve_command(raw: str | None, source: CommandSource, *, cwd: Path) -> TestCommand:
    """Parse configured text into argv and check host executability without running anything."""
    if not raw or not raw.strip():
        return UnresolvedCommand(reason="blank" if raw else "missing", source=source)
    try:
        argv = tuple(shlex.split(raw))
    except ValueError:
        return UnresolvedCommand(reason="malformed", source=source)
    if not argv or not argv[0].strip() or any("\0" in arg for arg in argv):
        return UnresolvedCommand(reason="empty-argv", source=source)
    # A path-bearing name must be an executable file; a bare name is searched on PATH as seen from ``cwd``.
    found = (os.access(cwd / argv[0], os.X_OK) and (cwd / argv[0]).is_file() if "/" in argv[0] else
             shutil.which(argv[0], path=os.pathsep.join(str(cwd / part) for part in os.get_exec_path())) is not None)
    return ResolvedCommand(argv=argv, source=source) if found else UnresolvedCommand(reason="unavailable",
                                                                                     source=source)


def _interpreter(root: Path) -> str | None:
    """``.python-version`` first, then the manifest's ``requires-python``; unreadable input is unknown."""
    try:
        if (root / ".python-version").exists():
            return (root / ".python-version").read_text(encoding="utf-8").strip() or None
        project = tomllib.loads((root / "pyproject.toml").read_text(encoding="utf-8")).get("project", {})
    except (OSError, ValueError):  # TOMLDecodeError and UnicodeDecodeError are ValueErrors
        return None
    value = project.get("requires-python")
    return value.strip() or None if isinstance(value, str) else None


def package_facts(root: Path) -> PackageFacts:
    """Hash the present manifests, the first lockfile and the Python pin; unreadable input voids the digest."""
    lock = next(((name, runner) for name, runner in _LOCKFILES if (root / name).exists()), (None, None))
    names = sorted(name for name in {"pyproject.toml", "setup.cfg", "setup.py", ".python-version", lock[0]}
                   if name is not None and (root / name).exists())
    try:
        entries = {name: hashlib.sha256(name.encode() + b"\0" + (root / name).read_bytes()).hexdigest()
                   for name in names}
        digest: str | None = hashlib.sha256(json.dumps(entries, sort_keys=True).encode()).hexdigest()
    except OSError:
        digest = None
    return PackageFacts(runner=lock[1], interpreter=_interpreter(root), config_digest=digest)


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
    return (f"{prompt}\n\nTEST RECIPE (host-resolved facts for this run):\n"
            f"- Authoritative command: `{command}`\n"
            f"- Runner: `{recipe.package.runner or 'unresolved'}`\n"
            f"- Interpreter: `{recipe.package.interpreter or 'unresolved'}`\n"
            f"- Declared required suites: {', '.join(recipe.required_suites) or 'none declared'}\n"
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
    decoder, dropped, data = codecs.getincrementaldecoder("utf-8")(errors="replace"), False, b"-"
    while stream is not None and data:
        data = await stream.read(64 * 1024)
        text = decoder.decode(data, final=not data)
        room = _OUTPUT_LIMIT_CHARS - sum(map(len, chunks))
        dropped = dropped or len(text) > room
        chunks.append(text[:room])
    return dropped


async def run_command(argv: tuple[str, ...], *, cwd: Path, wall_s: float) -> Execution:
    """Run argv in its own process group under a wall budget; spawn errors propagate."""
    env = dict(os.environ)
    async with phase_scope(DaydreamPhase.TEST_EXECUTION, host=True) as phase:
        proc = await asyncio.create_subprocess_exec(*argv, cwd=str(cwd), env=env, stdout=asyncio.subprocess.PIPE,
                                                    stderr=asyncio.subprocess.PIPE, start_new_session=True)
        chunks: list[str] = []
        pumps = asyncio.gather(_pump(proc.stdout, chunks), _pump(proc.stderr, chunks))
        try:
            status, timed_out = await asyncio.wait_for(proc.wait(), wall_s), False
        except TimeoutError:
            timed_out, phase.stop_reason = True, "timed_out"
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
        return Execution(status, timed_out, redact_test_output("".join(chunks), env), dropped)


def head_sha(repo: Path) -> str:
    """HEAD, or empty for an unborn checkout, so identities still compare."""
    try:
        return GitRepo(repo).head_sha()
    except GitError:
        return ""


async def run_suite(repo: Path, recipe: TestRecipe, *, session_id: str, tree_key: Callable[[], str]) -> TestRun:
    """Run the canonical command once and bind the outcome to the tree it ran over."""
    before, command = tree_key(), recipe.command
    if isinstance(command, UnresolvedCommand):
        return TestBlocked(command=command, tree_key=before)
    key = ExecutionKey(session_id=session_id, argv=command.argv, package=recipe.package, tree_key=before,
                       head_sha=head_sha(repo))
    try:
        result = await run_command(command.argv, cwd=repo, wall_s=recipe.wall_s)
    except (OSError, ValueError):
        return TestBlocked(command=UnresolvedCommand(reason="spawn-failed", source=command.source), tree_key=before)
    if result.passed:
        return TestPassed(key=key, output_tree_key=tree_key(), truncated=result.truncated)
    return TestFailed(key=key, output_tree_key=tree_key(), output=result.output,
                      outcome="timed-out" if result.timed_out else "truncated" if result.truncated else "failed")

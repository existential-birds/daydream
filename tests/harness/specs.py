"""Build and drive run requests, sessions, deep runs and CLI invocations for tests."""

from __future__ import annotations

import importlib
import shlex
import sys
from dataclasses import replace
from io import StringIO
from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal, TypedDict, Unpack

from rich.console import Console

import daydream.agent as agent_mod
from daydream.deep.review_state import DeepMode, DeepRun, ImportGraph, ReviewInput
from daydream.observability.spans import step_scope
from daydream.repo_config import RepoConfig
from daydream.review_profile import ResolvedProfile, build_default_profile
from daydream.run_session import BackendPool, GitHubTarget, RunSession
from daydream.run_spec import (
    FixLoopMode,
    LocalReviewMode,
    ModelPolicy,
    Presentation,
    RunMode,
    RunSpec,
    Unattended,
)

if TYPE_CHECKING:
    from collections.abc import Awaitable, Callable

    import pytest

    from daydream.artifacts.session import ArtifactSession
    from daydream.workspace import WorkContext

PASSING_TEST_COMMAND = f"{sys.executable} -c pass"


def make_spec(
    target: Path | str | None = None, mode: RunMode | None = None,
    **overrides: Any,  # noqa: ANN401 - forwarded to dataclasses.replace, which types each field
) -> RunSpec:
    """An unattended request that assumes "yes" and keeps its output; ``overrides`` replace RunSpec fields."""
    selected = mode if mode is not None else LocalReviewMode()
    if isinstance(selected, FixLoopMode) and selected.test_command is None:
        selected = replace(selected, test_command=PASSING_TEST_COMMAND)
    spec = RunSpec(mode=selected, target=None if target is None else Path(target), interaction=Unattended("yes"),
                   presentation=Presentation(cleanup=False))
    return replace(spec, **overrides)


def make_session(
    work: WorkContext, *, spec: RunSpec | None = None, repo: RepoConfig | None = None,
    profile: ResolvedProfile | None = None, target: GitHubTarget | None = None,
    artifacts: ArtifactSession | None = None,
) -> RunSession:
    """A session over ``work``; without ``artifacts`` it is a standalone run writing the checkout."""
    spec = spec if spec is not None else make_spec(work.repo, FixLoopMode())
    repo = repo if repo is not None else RepoConfig()
    return RunSession(
        spec=spec, repo=repo, work=work,
        profile=profile if profile is not None else ResolvedProfile(build_default_profile(), "default"),
        backends=BackendPool(ModelPolicy(spec.models, repo)),
        target=target if target is not None else GitHubTarget(), artifacts=artifacts,
    )


def make_deep_run(
    session: RunSession, *, dd: Path | None = None, diff: str = "", mode: DeepMode = "loop",
    changed_files: tuple[str, ...] = (), findings_out: Path | None = None,
) -> DeepRun:
    """A deep run whose frozen input is ``diff``; ``dd`` defaults to the checkout's ``.daydream/deep``."""
    root = session.work.repo
    dd = dd if dd is not None else root / ".daydream" / "deep"
    dd.mkdir(parents=True, exist_ok=True)
    diff_path = dd.parent / "diff.patch"
    diff_path.write_text(diff)
    review_input = ReviewInput(
        mode=mode, snapshot_diff=diff, diff_path=diff_path,
        changed_files=changed_files, graph=ImportGraph(complete=True), dd=dd, findings_out=findings_out,
    )
    return DeepRun(session=session, input=review_input)


def install_review_probe(
    monkeypatch: pytest.MonkeyPatch, name: str, probe: Callable[[DeepRun], Awaitable[int]],
) -> None:
    """Run ``probe`` in place of planning and the review program, inside step span ``name``.

    The real runner still owns the workspace, artifact session, recorder, tracing and
    finalization, so a probe can drive exact ``run_agent`` turns through all of them."""
    async def execute(run: DeepRun) -> int:
        with step_scope(name) as observed:
            exit_code = await probe(run)
            observed.finish(exit_code)
            return exit_code

    async def planned(*_args: object) -> bool:
        return True

    monkeypatch.setattr("daydream.deep.orchestrator._plan", planned)
    monkeypatch.setattr("daydream.deep.orchestrator._execute_review", execute)


def cli_main(argv: list[str]) -> int:
    """Drive ``cli.main`` with ``argv`` and return its exit code."""
    saved, sys.argv = sys.argv, ["daydream", *argv]
    try:
        importlib.import_module("daydream.cli").main()  # lazy: keeps the CLI graph out of collection
    except SystemExit as exc:
        return int(exc.code or 0)
    finally:
        sys.argv = saved
    raise AssertionError("cli.main() must exit via sys.exit")


def collapse_panel_text(capsys: pytest.CaptureFixture[str]) -> str:
    """Captured stdout without rich panel borders and wrapping: the sentence the operator reads."""
    return " ".join(capsys.readouterr().out.translate({ord(char): " " for char in "│╭╮╰╯─║╔╗╚╝═"}).split())


def host_test_command(directory: Path, *, mode: Literal["pass", "first", "all"] = "pass",
                      output: str | None = None) -> str:
    """A real suite counting runs in ``directory/suite-count.txt``; first/all modes exit nonzero.

    Keep ``directory`` outside the target worktree so instrumentation cannot change the validated tree."""
    directory.mkdir(parents=True, exist_ok=True)
    counter, script = directory / "suite-count.txt", directory / "suite.py"
    script.write_text(
        "from pathlib import Path\nimport sys\n"
        f"counter = Path({str(counter)!r})\n"
        "count = int(counter.read_text()) + 1 if counter.exists() else 1\n"
        "counter.write_text(str(count))\n"
        f"failed = {mode == 'all'!r} or ({mode == 'first'!r} and count == 1)\n"
        f"print({output!r} if {output is not None!r} else ('1 failed' if failed else '2 passed'))\n"
        "sys.exit(1 if failed else 0)\n"
    )
    return shlex.join([sys.executable, str(script)])


class _ConsoleOptions(TypedDict, total=False):
    force_terminal: bool
    no_color: bool
    width: int
    record: bool
    color_system: Literal["auto", "standard", "256", "truecolor", "windows"]


def capture_agent_console(monkeypatch: pytest.MonkeyPatch, **options: Unpack[_ConsoleOptions]) -> tuple[Console,
                                                                                                         StringIO]:
    """Point the shared agent console at a buffer for this test only.

    Modules bind ``daydream.agent.console`` at import, so configure the object in place rather than replace it."""
    output = StringIO()
    for name, value in vars(Console(file=output, **options)).items():
        monkeypatch.setattr(agent_mod.console, name, value)
    return agent_mod.console, output

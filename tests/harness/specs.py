"""Build and drive run requests, sessions, deep runs and CLI invocations for tests."""

from __future__ import annotations

import importlib
import shlex
import sys
from dataclasses import replace
from io import StringIO
from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal

from rich.console import Console

import daydream.agent as agent_mod
from daydream.deep.review_state import DeepRun, ReviewInput
from daydream.observability.spans import step_scope
from daydream.repo_config import RepoConfig
from daydream.review_profile import ResolvedProfile, build_default_profile
from daydream.run_session import BackendPool, GitHubTarget, RunSession
from daydream.run_spec import FixLoopMode, LocalReviewMode, ModelPolicy, Presentation, RunMode, RunSpec, Unattended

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
    spec, repo = spec or make_spec(work.repo, FixLoopMode()), repo or RepoConfig()
    return RunSession(spec=spec, repo=repo, work=work, target=target or GitHubTarget(), artifacts=artifacts,
                      profile=profile or ResolvedProfile(build_default_profile(), "default"),
                      backends=BackendPool(ModelPolicy(spec.models, repo)))


def make_deep_run(session: RunSession) -> DeepRun:
    """A loop run over an empty frozen diff in the checkout's ``.daydream/deep``."""
    (dd := session.work.repo / ".daydream" / "deep").mkdir(parents=True, exist_ok=True)
    (diff_path := dd.parent / "diff.patch").write_text("")
    review = ReviewInput(mode="loop", snapshot_diff="", diff_path=diff_path, changed_files=(), dd=dd)
    return DeepRun(session=session, input=review)


def install_review_probe(
    monkeypatch: pytest.MonkeyPatch, name: str, probe: Callable[[DeepRun], Awaitable[int]],
) -> None:
    """Run ``probe`` in place of planning and the review program, inside step span ``name``."""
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


def host_test_command(directory: Path, *, mode: Literal["pass", "first", "all"] = "pass") -> str:
    """A real suite counting runs in ``directory/suite-count.txt`` (keep it outside the target worktree)."""
    directory.mkdir(parents=True, exist_ok=True)
    counter, script = directory / "suite-count.txt", directory / "suite.py"
    script.write_text(
        "from pathlib import Path\nimport sys\n"
        f"counter = Path({str(counter)!r})\n"
        "count = int(counter.read_text()) + 1 if counter.exists() else 1\n"
        "counter.write_text(str(count))\n"
        f"failed = {mode == 'all'!r} or ({mode == 'first'!r} and count == 1)\n"
        "print('1 failed' if failed else '2 passed')\n"
        "sys.exit(1 if failed else 0)\n"
    )
    return shlex.join([sys.executable, str(script)])


def capture_agent_console(monkeypatch: pytest.MonkeyPatch, *, force_terminal: bool | None = None, record: bool = False,
                          width: int | None = None) -> tuple[Console, StringIO]:
    """Point the shared agent console, which modules bind at import, at a buffer for this test only."""
    output = StringIO()
    for name, value in vars(Console(file=output, force_terminal=force_terminal, record=record, width=width)).items():
        monkeypatch.setattr(agent_mod.console, name, value)
    return agent_mod.console, output

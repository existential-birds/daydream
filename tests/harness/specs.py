"""Build run requests, sessions and deep runs for tests without the runner."""

from __future__ import annotations

import sys
from dataclasses import replace
from pathlib import Path
from typing import TYPE_CHECKING, Any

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

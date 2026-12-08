"""Fix Gate Cleanup And Precision."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest

from daydream.config import REVIEW_OUTPUT_FILE
from daydream.git.models import GitTimeoutError
from daydream.git.repo import GitRepo
from tests.test_deep_orchestrator import (
    _force_interactive,
    _install_stub_backend,
    _run_deep,
    _silence,
)


def test_closed_stdin_resolves_a_gate_prompt_to_its_safe_default(monkeypatch: pytest.MonkeyPatch) -> None:
    """EOF at an interactive gate (closed stdin) is caught and resolves to the default, never a crash."""
    from io import StringIO

    from rich.console import Console

    from daydream.run_context import resolve_run_context

    answers: list[Any] = [EOFError("simulated closed stdin"), "", "y"]

    def scripted_input(*_a: Any, **_kw: Any) -> str:
        answer = answers.pop(0)
        if isinstance(answer, BaseException):
            raise answer
        return str(answer)

    monkeypatch.setattr("builtins.input", scripted_input)
    output = StringIO()
    console = Console(file=output, width=200)
    context = resolve_run_context()
    choices = [context.choice("Apply fixes?", default="n", safe_default="n", console=console) for _ in range(3)]
    assert choices == ["n", "n", "y"]
    assert "stdin closed (EOF)" in output.getvalue()


async def test_cleanup_removes_the_review_report_only_when_enabled(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Explicit cleanup flags win; otherwise the run policy decides, and unattended runs keep the report."""
    from dataclasses import replace

    from daydream.deep.orchestrator import _perform_cleanup
    from daydream.run_context import InteractionPolicy, RunContext, bind_run_context
    from daydream.run_spec import FixLoopMode, Presentation
    from tests.harness.git_helpers import commit, git, init_repo, work_context
    from tests.harness.specs import make_deep_run, make_session, make_spec

    repo = tmp_path / "cleanup"
    init_repo(repo)
    (repo / "a.py").write_text("A = 1\n")
    git(repo, "add", "a.py")
    commit(repo, "base")
    ctx = make_deep_run(make_session(work_context(repo, run_id="session-current"),
                                     spec=make_spec(repo, FixLoopMode())))
    report = ctx.session.work.repo / REVIEW_OUTPUT_FILE
    for cleanup, assume, kept in ((False, "yes", True), (None, None, True), (None, "yes", False), (True, None, False)):
        report.write_text("review\n")
        ctx.session = replace(ctx.session, spec=replace(ctx.session.spec, presentation=Presentation(cleanup=cleanup)))
        with bind_run_context(RunContext(InteractionPolicy(assume=assume, interactive=False))):
            await _perform_cleanup(ctx)
        assert report.exists() is kept, (cleanup, assume)


@pytest.mark.usefixtures("fake_gh")
async def test_deep_run_reports_persistent_git_timeout_distinctly(
    multi_stack_target: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    _silence(monkeypatch)
    _force_interactive(monkeypatch)
    _install_stub_backend(monkeypatch, multi_stack_target)


    def always_timeout(*args: Any, **kwargs: Any) -> str:
        raise GitTimeoutError("git diff main...HEAD timed out after 30s (3 attempts)")

    monkeypatch.setattr(GitRepo, "diff", always_timeout)

    errors: list[tuple[str, str]] = []
    monkeypatch.setattr(
        "daydream.deep.orchestrator.print_error", lambda console, title, msg, *a, **_kw: errors.append((title, msg)),
    )

    exit_code = await _run_deep(multi_stack_target)

    # Aborts with the timeout-specific title, NOT the misleading base-branch error.
    assert exit_code == 1
    titles = [t for t, _ in errors]
    assert "Git Timeout" in titles, f"expected a distinct Git Timeout error, got {errors!r}"
    assert "Git Error" not in titles, f"a timeout was misreported as the generic base-branch error: {errors!r}"

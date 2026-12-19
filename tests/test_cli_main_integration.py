"""Exercise the real CLI entrypoint, event-loop ownership and exit codes."""
import sys
from typing import TYPE_CHECKING, NoReturn

import pytest

from daydream import cli
from tests.harness.git_helpers import git
from tests.harness.stub_backend import force_interactive, install_stub_backend, silence

if TYPE_CHECKING:
    from collections.abc import Callable
    from pathlib import Path
def cli_main_run(monkeypatch: pytest.MonkeyPatch, repo: Path, trajectory: Path, *flags: str) -> int | str | None:
    cap = () if "--capture-data" in flags else ("--no-capture-data",)
    return _cli_main_exit(monkeypatch, str(repo), "--non-interactive", "--trajectory", str(trajectory), *cap, *flags)
def _silence_all(monkeypatch: pytest.MonkeyPatch) -> None:
    silence(monkeypatch)
    monkeypatch.setattr("daydream.github_app.resolve_user_identity", lambda *_a, **_k: "unknown")
    monkeypatch.setattr("daydream.runner.print_phase_hero", lambda *_a, **_kw: None)
def _cli_main_exit(monkeypatch: pytest.MonkeyPatch, *argv: str) -> int | str | None:
    monkeypatch.setattr(sys, "argv", ["daydream", *argv])
    with pytest.raises(SystemExit) as exc:
        cli.main()
    return exc.value.code
def _denied_observability(*_a: object, **_k: object) -> NoReturn:
    raise RuntimeError("observability boom")
@pytest.mark.usefixtures("fake_gh")
def test_cli_main_only_fix_selects_fixing(
    git_repo: Path, tiny_diff_target: Path, monkeypatch: pytest.MonkeyPatch, mute_side_effects: Callable[..., None],
    capsys: pytest.CaptureFixture[str], tmp_path: Path,
) -> None:
    _silence_all(monkeypatch)
    force_interactive(monkeypatch)
    routes = ("src/routes/[slug]/+page.ts", "app/routes/users.$userId.tsx")
    for route in routes:
        (tiny_diff_target / route).parent.mkdir(parents=True)
        (tiny_diff_target / route).write_text("export const a = 1;\n")
    git(tiny_diff_target, "add", ".")
    git(tiny_diff_target, "commit", "-m", "add routes")
    stub = install_stub_backend(monkeypatch, tiny_diff_target)
    stub.fix_edit_line = "# fixed by the selected loop\n"
    stub.review_claims = [{"title": "Sample issue", "file": "api.py", "line": 1},
                          *({"title": f"Route issue in {route}", "file": route, "line": 1} for route in routes)]
    mute_side_effects()
    asked: list[str] = []
    def answer(_c: object, message: str, *_a: object) -> str:
        asked.append(message)
        return "y"
    monkeypatch.setattr("daydream.run_context._prompt_user", answer)
    (tiny_diff_target / ".daydream.toml").write_text(f"[test]\ncommand = '{sys.executable} -c pass'\n")
    target = (str(tiny_diff_target),)
    monkeypatch.chdir(tiny_diff_target / "src/routes")
    code = _cli_main_exit(monkeypatch)
    assert (code, "### 1. Sample issue" in (tiny_diff_target / ".review-output.md").read_text(),
            [question for question in asked if "Apply fixes" in question],
            git(tiny_diff_target, "status", "--porcelain", "--untracked-files=no")) == (0, True, [], "")
    capsys.readouterr()
    assert _cli_main_exit(monkeypatch, *target, "--yes") == 2
    assert "add --fix" in capsys.readouterr().err
    assert _cli_main_exit(monkeypatch, *target, "--fix", "--yes") == 0
    assert all("# fixed by the selected loop" in (tiny_diff_target / path).read_text() for path in ("api.py", *routes))
    empty = (str(git_repo),)
    capsys.readouterr()
    assert (_cli_main_exit(monkeypatch, *empty), "No diff found" in capsys.readouterr().out) == (0, True)
    monkeypatch.setattr("daydream.cli.print_error", lambda *_a, **_kw: None)
    assert _cli_main_exit(monkeypatch, *empty, "--fix", "--yes") == 1
    git(git_repo, "checkout", "-b", "unchanged")
    assert (_cli_main_exit(monkeypatch,*empty,"--fix","--yes"),"No diff found"in capsys.readouterr().out)==(0,True)
    (outside := tmp_path / "outside").mkdir()
    monkeypatch.setenv("GIT_CEILING_DIRECTORIES", str(tmp_path))
    monkeypatch.chdir(outside)
    errors: list[str] = []
    monkeypatch.setattr("daydream.runner.print_error", lambda _c, _title, message: errors.append(message))
    prompts = len(asked)
    assert (_cli_main_exit(monkeypatch), errors, len(asked)) == (
        1, [f"no TARGET given and '{outside}' is not inside a Git repository; "
            "run daydream from a repository or pass its directory"], prompts)
def test_cli_main_pre_config_failure_diagnoses_only_with_a_real_verbose_token(
    git_repo: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str],
) -> None:
    silence(monkeypatch)
    monkeypatch.setattr("daydream.commands.review._resolve_cli_observability", _denied_observability)
    target = str(git_repo)
    for argv, verbose in ((["--verbose", target], True), (["review", "--verbose", target], True), ([target], False),
                          ([target, "--", "--verbose"], False)):
        code = _cli_main_exit(monkeypatch, *argv)
        _, err = capsys.readouterr()
        assert (code, "RuntimeError" in err, "observability boom" in err) == (
            (1 if verbose or argv == [target] else 2), verbose, verbose), argv

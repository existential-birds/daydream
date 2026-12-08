"""The fix loop end to end: readiness, confinement, healing, regression routing, commit, push and remote CI."""

from __future__ import annotations

import json
import shlex
import sys
from dataclasses import replace
from typing import TYPE_CHECKING, Any

import pytest

from daydream import config
from daydream.config import REVIEW_OUTPUT_FILE
from daydream.fix.dispatch import SCOPE_REQUEST_BEGIN, SCOPE_REQUEST_END
from daydream.fix.models import FixItem, FixVerdict
from daydream.git.models import GitError
from daydream.run_spec import FixLoopMode, Interactive, PinnedPRTarget, PinnedRepo
from daydream.runner import run
from tests.harness.execution import host_test_command
from tests.harness.fake_clock import FakeClock
from tests.harness.git_helpers import git
from tests.harness.specs import make_spec
from tests.test_deep_orchestrator import (
    Mute,
    _add_bare_remote,
    _build_scope_creep_target,
    _ExtraEditBackend,
    _fix_prompts,
    _force_interactive,
    _install_stub_backend,
    _migration_project,
    _silence,
)

if TYPE_CHECKING:
    from pathlib import Path

    from tests.harness.remote_ci import NoCIRemote

pytestmark = pytest.mark.usefixtures("fake_gh")


def _artifact(repo: Path, name: str) -> dict[str, Any]:
    payload: dict[str, Any] = json.loads((repo / ".daydream" / "deep" / name).read_text())
    return payload


def _kinds(repo: Path) -> tuple[list[str], list[str], str]:
    verdict = _artifact(repo, "test-verdict.json")
    return [r["kind"] for r in verdict["runs"]], [r["kind"] for r in verdict["repairs"]], verdict["outcome"]


def _events(repo: Path) -> set[tuple[str, str]]:
    return {(event["action"], event["path"]) for event in _artifact(repo, "fix-footprint.json")["events"]}


def _spy_commits(monkeypatch: pytest.MonkeyPatch) -> list[object]:
    commits: list[object] = []

    async def spy(*args: object, **_kwargs: object) -> None:
        commits.append(args)

    monkeypatch.setattr("daydream.fix.finalize.commit_push", spy)
    return commits


def _ask(monkeypatch: pytest.MonkeyPatch, answer: str = "y") -> Interactive:
    """Answer every interactive prompt; ``Choice`` menus take ``answer``, yes/no gates take ``y``."""
    _force_interactive(monkeypatch)
    monkeypatch.setattr("daydream.run_context._prompt_user",
                        lambda _console, message, *_a, **_k: answer if "Choice" in message else "y")
    return Interactive()


async def _fix(target: Path, command: str | None, interaction: Interactive | None = None, **spec: object) -> int:
    # make_spec supplies a passing suite by default; the run gets exactly ``command``.
    spec_ = make_spec(target, FixLoopMode(), interaction=interaction or Interactive("yes"), **spec)
    return await run(replace(spec_, mode=FixLoopMode(test_command=command)))


@pytest.mark.parametrize(("pr_branch", "ci"), [(None, "no_ci"), ("someone-else", "unavailable")])
async def test_fix_commits_only_the_confined_retained_tree_then_verifies_exact_sha_ci(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, mute_side_effects: Mute, no_ci_remote: NoCIRemote,
    pr_branch: str | None, ci: str,
) -> None:
    """An out-of-scope edit is restored, the tested tree is committed and pushed, and CI binds only to that PR head."""
    target = _build_scope_creep_target(tmp_path, "scope_creep_residual")
    no_ci_remote.connect(target, _add_bare_remote(target), pr_branch=pr_branch)
    unrelated = (target / "unrelated.py").read_text()
    _silence(monkeypatch)
    _force_interactive(monkeypatch)
    mute_side_effects(heal=False, commit=False)
    stub = _ExtraEditBackend(target, target / "unrelated.py", "\n# scope creep\n")
    stub.fix_edit_line = "\n# daydream fix\n"
    monkeypatch.setattr("daydream.run_session.create_backend", lambda *_a, **_k: stub)
    suite = tmp_path / "suite"

    assert await _fix(target, host_test_command(suite), git=PinnedPRTarget(number=no_ci_remote.pr_number),
                      github=PinnedRepo(no_ci_remote.base_repository)) == (ci != "no_ci")
    assert (target / "unrelated.py").read_text() == unrelated
    assert git(target, "show", "--name-only", "--format=", "HEAD").split() == ["api.py"]
    assert "# daydream fix" in git(target, "show", "HEAD:api.py")
    outcomes = _artifact(target, "fix-outcomes.json")
    assert [verdict["verdict"] for verdict in outcomes["outcomes"].values()] == ["resolved"]
    assert outcomes["recommendations"][0]["verdict"] == "consistent"
    assert outcomes["recommended_capture"]["capture_point"] == "post_test"
    assert {("restore", "unrelated.py"), ("stage", "api.py")} <= _events(target)
    verdict = _artifact(target, "test-verdict.json")
    assert (verdict["outcome"], [run["kind"] for run in verdict["runs"]]) == ("passed", ["passed"])
    assert verdict["runs"][0]["key"]["argv"][-1] == str(suite / "suite.py")
    pushed = git(target, "rev-parse", "HEAD")
    assert (_artifact(target, "push-verdict.json")["status"], _artifact(target, "push-verdict.json")["sha"]) == (
        "succeeded", pushed)
    remote = _artifact(target, "remote-ci-verdict.json")
    if ci == "unavailable":
        assert (remote["status"], remote["target"]) == ("unavailable", None)
        assert "head ref" in remote["diagnostic"]
        return
    assert (remote["status"], remote["target"]["pushed_sha"]) == ("no_ci", pushed)
    assert "Checks actually executed by the recorded host runner" in (target / REVIEW_OUTPUT_FILE).read_text()


@pytest.mark.parametrize(("blocker", "code"), [("no-test-command", 1), ("staged-index", 1), ("declined", 0)])
async def test_fix_preflight_stops_before_any_verifier_or_fixer(
    tiny_diff_target: Path, monkeypatch: pytest.MonkeyPatch, mute_side_effects: Mute, blocker: str, code: int,
) -> None:
    """A missing suite is configuration evidence; a non-empty index or a declined gate leaves the cycle untouched."""
    _silence(monkeypatch)
    mute_side_effects()
    stub = _install_stub_backend(monkeypatch, tiny_diff_target)
    suite = tiny_diff_target.parent / "suite"
    head = git(tiny_diff_target, "rev-parse", "HEAD")
    if blocker == "staged-index":
        (tiny_diff_target / "App.tsx").write_text("// owner staged\n")
        git(tiny_diff_target, "add", "App.tsx")
    staged = git(tiny_diff_target, "diff", "--cached")
    interaction = None
    if blocker == "declined":
        _force_interactive(monkeypatch)
        monkeypatch.setattr("daydream.run_context._prompt_user", lambda *_a, **_k: "n")
        interaction = Interactive()

    command = None if blocker == "no-test-command" else host_test_command(suite)
    assert await _fix(tiny_diff_target, command, interaction) == code
    assert _fix_prompts(stub) == []
    assert not any("recommendation-verifier" in call["prompt"].lower() for call in stub.calls)
    assert git(tiny_diff_target, "diff", "--cached") == staged
    assert (git(tiny_diff_target, "rev-parse", "HEAD"), (suite / "suite-count.txt").exists()) == (head, False)
    verdict_path = tiny_diff_target / ".daydream" / "deep" / "test-verdict.json"
    assert verdict_path.exists() == (blocker == "no-test-command")
    if blocker == "no-test-command":
        verdict = json.loads(verdict_path.read_text())
        assert (verdict["outcome"], verdict["runs"][0]["command"]["reason"]) == ("blocked", "missing")


async def test_heal_restores_existing_generated_output_and_keeps_new_generated_files(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, mute_side_effects: Mute,
) -> None:
    """A repair turn's edit to a historical migration is restored before the rerun; a new migration is approved."""
    project, migration = _migration_project(tmp_path, "heal_migration_repo")
    original = migration.read_bytes()
    monkeypatch.setattr("daydream.run_context._prompt_user", lambda *_a, **_kw: "y")
    mute_side_effects(heal=False)
    stub = _install_stub_backend(monkeypatch, project)
    stub.heal_fix_generated = "migrations/0001_init.sql"
    stub.heal_fix_new_generated = "migrations/0002_add_x.sql"

    assert await _fix(project, host_test_command(tmp_path / "suite", mode="first")) == 0
    assert migration.read_bytes() == original
    assert (project / "migrations" / "0002_add_x.sql").read_text() == "-- new healing migration\n"
    events = _artifact(project, "fix-footprint.json")["events"]
    assert any((event["action"], event["path"], event["phase"]) == ("restore", "migrations/0001_init.sql",
                                                                     "test_heal") for event in events)
    assert ("approve_generated", "migrations/0002_add_x.sql") in _events(project)
    assert _kinds(project)[:2] == (["failed", "passed"], ["done"])


async def test_a_regressed_verdict_reruns_bounded_rounds_then_blocks_tests_and_commit(
    tiny_diff_target: Path, monkeypatch: pytest.MonkeyPatch, mute_side_effects: Mute,
) -> None:
    """Regressions stay actionable for exactly three rounds and never reach the suite or the commit."""
    _silence(monkeypatch)
    mute_side_effects(commit=False)
    commits = _spy_commits(monkeypatch)

    async def regressed(_backend: object, _repo: object, items: list[FixItem], **_kw: object) -> list[FixVerdict]:
        return [FixVerdict(verdict="regressed", issue_id=item.id, reason="new instance") for item in items]

    monkeypatch.setattr("daydream.fix.verify.verify_fixes", regressed)
    stub = _install_stub_backend(monkeypatch, tiny_diff_target)
    suite = tiny_diff_target.parent / "suite"

    assert await _fix(tiny_diff_target, host_test_command(suite)) == 1
    assert len(_fix_prompts(stub)) == 3
    assert "Previous round fix-verify verdict: regressed" in _fix_prompts(stub)[-1]
    assert (commits, (suite / "suite-count.txt").exists()) == ([], False)
    assert [v["verdict"] for v in _artifact(tiny_diff_target, "fix-outcomes.json")["outcomes"].values()] == [
        "regressed"]


def _mutating_suite(directory: Path) -> str:
    """A suite that edits the authorized App.tsx and passes once, then fails on every rerun."""
    directory.mkdir(parents=True, exist_ok=True)
    script = directory / "suite.py"
    script.write_text(
        "from pathlib import Path\nimport sys\n"
        f"counter = Path({str(directory / 'suite-count.txt')!r})\n"
        "count = int(counter.read_text()) + 1 if counter.exists() else 1\n"
        "counter.write_text(str(count))\n"
        "if count == 1:\n    Path('App.tsx').write_text(Path('App.tsx').read_text() + '// suite edit\\n')\n"
        "sys.exit(0 if count == 1 else 1)\n")
    return shlex.join([sys.executable, str(script)])


@pytest.mark.parametrize(("case", "runs", "outcome"), [
    pytest.param("heal-ignore", ["failed"], "ignored", id="unrepaired-red-suite-ignored"),
    pytest.param("retest-assumed", ["passed", "failed"], "failed", id="tree-changing-suite-red-rerun"),
    pytest.param("retest-ignore", ["passed", "failed"], "ignored", id="tree-changing-suite-fresh-ignore"),
])
async def test_red_validation_commits_only_after_a_fresh_unrepaired_ignore(
    tiny_diff_target: Path, monkeypatch: pytest.MonkeyPatch, mute_side_effects: Mute, case: str,
    runs: list[str], outcome: str,
) -> None:
    """A red suite, or a pass that no longer describes the tree it left, proceeds only on an explicit ignore."""
    _silence(monkeypatch)
    mute_side_effects(heal=False, commit=False)
    commits = _spy_commits(monkeypatch)
    _install_stub_backend(monkeypatch, tiny_diff_target)
    suite = tiny_diff_target.parent / "suite"
    command = host_test_command(suite, mode="all") if case == "heal-ignore" else _mutating_suite(suite)

    interaction = None if case == "retest-assumed" else _ask(monkeypatch, "3")
    assert await _fix(tiny_diff_target, command, interaction) == (outcome != "ignored")
    assert _kinds(tiny_diff_target)[::2] == (runs, outcome)
    assert _artifact(tiny_diff_target, "test-verdict.json")["passed"] is False
    assert (suite / "suite-count.txt").read_text() == str(len(runs))
    assert len(commits) == (outcome == "ignored")
    assert (_artifact(tiny_diff_target, "fix-outcomes.json")["stabilization"] is None) == (outcome == "ignored")


async def test_a_budget_cut_repair_turn_gets_one_validated_rerun_and_may_widen_scope(
    tiny_diff_target: Path, monkeypatch: pytest.MonkeyPatch, mute_side_effects: Mute,
) -> None:
    """The host budget, not the model, ends the turn; its confined edits and scope request get one rerun."""
    _silence(monkeypatch)
    fake = FakeClock(monotonic_value=100.0).install(monkeypatch)
    mute_side_effects(heal=False)
    stub = _install_stub_backend(monkeypatch, tiny_diff_target)
    request = json.dumps({"paths": ["docs/notes.md"], "evidence": {"docs/notes.md": "the fixture lives here"}})
    stub.heal_fix_partial = f"diagnosis\n{SCOPE_REQUEST_BEGIN}\n{request}\n{SCOPE_REQUEST_END}\n"
    stub.runaway_fix_tick = lambda: fake.advance(config.DEFAULT_WALL_BUDGET_S + 1)

    assert await _fix(tiny_diff_target, host_test_command(tiny_diff_target.parent / "suite", mode="first")) == 0
    assert _kinds(tiny_diff_target)[:2] == (["failed", "passed"], ["budget_cut"])
    assert _artifact(tiny_diff_target, "test-verdict.json")["repairs"][0]["record"]["requested_paths"] == [
        "docs/notes.md"]
    events = _artifact(tiny_diff_target, "fix-footprint.json")["events"]
    assert any((event["action"], event["path"], event["reason"]) == (
        "approve_scope", "docs/notes.md", "the fixture lives here") for event in events)


@pytest.mark.parametrize("broken", ["daydream.fix.loop.fix_round", "daydream.fix.loop.confine",
                                    "daydream.fix.verify.verify_fixes"])
async def test_a_failing_fix_step_stops_before_the_suite_and_the_commit(
    tiny_diff_target: Path, monkeypatch: pytest.MonkeyPatch, mute_side_effects: Mute, broken: str,
) -> None:
    """A dispatch, confinement or verifier failure ends the run without testing or committing anything."""
    _silence(monkeypatch)
    mute_side_effects(commit=False)

    def explode(*_args: object, **_kwargs: object) -> None:
        raise GitError("injected step failure")

    monkeypatch.setattr(broken, explode)
    _install_stub_backend(monkeypatch, tiny_diff_target)
    suite = tiny_diff_target.parent / "suite"
    head = git(tiny_diff_target, "rev-parse", "HEAD")

    assert await _fix(tiny_diff_target, host_test_command(suite)) == 1
    assert (git(tiny_diff_target, "rev-parse", "HEAD"), (suite / "suite-count.txt").exists()) == (head, False)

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
from daydream.fix.models import FixRetargeted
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


def _artifact(repo: Path, name: str) -> dict[str, Any]:
    payload: dict[str, Any] = json.loads((repo / ".daydream" / "deep" / name).read_text())
    return payload


def _verifier_turns(calls: list[dict[str, Any]]) -> int:
    return sum("you are the recommendation-verifier agent" in call["prompt"].lower() for call in calls)


@pytest.mark.usefixtures("fake_gh")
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

    exit_code = await run(make_spec(
        target, FixLoopMode(test_command=host_test_command(suite)), interaction=Interactive("yes"),
        git=PinnedPRTarget(number=no_ci_remote.pr_number), github=PinnedRepo(no_ci_remote.base_repository)))

    assert exit_code == (ci != "no_ci")
    assert (target / "unrelated.py").read_text() == unrelated
    assert git(target, "show", "--name-only", "--format=", "HEAD").split() == ["api.py"]
    assert "# daydream fix" in git(target, "show", "HEAD:api.py")
    outcomes = _artifact(target, "fix-outcomes.json")
    assert [verdict["verdict"] for verdict in outcomes["outcomes"].values()] == ["resolved"]
    assert outcomes["recommendations"][0]["verdict"] == "consistent"
    assert outcomes["recommended_capture"]["capture_point"] == "post_test"
    events = _artifact(target, "fix-footprint.json")["events"]
    assert {"restore", "stage"} <= {event["action"] for event in events}
    assert any(event["path"] == "unrelated.py" and event["action"] == "restore" for event in events)
    verdict = _artifact(target, "test-verdict.json")
    assert (verdict["outcome"], [run["kind"] for run in verdict["runs"]]) == ("passed", ["passed"])
    pushed = git(target, "rev-parse", "HEAD")
    assert verdict["runs"][0]["key"]["argv"][-1] == str(suite / "suite.py")
    push = _artifact(target, "push-verdict.json")
    assert (push["status"], push["sha"]) == ("succeeded", pushed)
    remote = _artifact(target, "remote-ci-verdict.json")
    if ci == "unavailable":
        assert (remote["status"], remote["target"]) == ("unavailable", None)
        assert "head ref" in remote["diagnostic"]
        return
    assert (remote["status"], remote["target"]["pushed_sha"]) == ("no_ci", pushed)
    assert "Checks actually executed by the recorded host runner" in (target / REVIEW_OUTPUT_FILE).read_text()


@pytest.mark.usefixtures("fake_gh")
@pytest.mark.parametrize(("blocker", "code"), [("no-test-command", 1), ("staged-index", 1), ("declined", 0)])
async def test_fix_preflight_stops_before_any_verifier_or_fixer(
    tiny_diff_target: Path, monkeypatch: pytest.MonkeyPatch, mute_side_effects: Mute, blocker: str, code: int,
) -> None:
    """A missing suite is configuration evidence; a non-empty index or a declined gate leaves the cycle untouched."""
    _silence(monkeypatch)
    mute_side_effects()
    stub = _install_stub_backend(monkeypatch, tiny_diff_target)
    command = None if blocker == "no-test-command" else host_test_command(tiny_diff_target.parent / "suite")
    head = git(tiny_diff_target, "rev-parse", "HEAD")
    if blocker == "staged-index":
        (tiny_diff_target / "App.tsx").write_text("// owner staged\n")
        git(tiny_diff_target, "add", "App.tsx")
    staged = git(tiny_diff_target, "diff", "--cached")

    interaction = Interactive("yes")
    if blocker == "declined":
        _force_interactive(monkeypatch)
        monkeypatch.setattr("daydream.run_context._prompt_user", lambda *_a, **_k: "n")
        interaction = Interactive()
    spec = make_spec(tiny_diff_target, FixLoopMode(), interaction=interaction)
    # The harness supplies a passing suite by default; this request genuinely names none.
    exit_code = await run(replace(spec, mode=FixLoopMode(test_command=command)))

    assert exit_code == code
    assert (_verifier_turns(stub.calls), _fix_prompts(stub)) == (0, [])
    assert git(tiny_diff_target, "diff", "--cached") == staged
    assert (git(tiny_diff_target, "rev-parse", "HEAD"), (tiny_diff_target.parent / "suite" / "suite-count.txt")
            .exists()) == (head, False)
    verdict_path = tiny_diff_target / ".daydream" / "deep" / "test-verdict.json"
    if blocker == "no-test-command":
        verdict = json.loads(verdict_path.read_text())
        assert (verdict["outcome"], verdict["runs"][0]["command"]["reason"]) == ("blocked", "missing")
    else:
        assert not verdict_path.exists()


@pytest.mark.usefixtures("fake_gh")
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
    suite = tmp_path / "suite"

    exit_code = await run(make_spec(project, FixLoopMode(test_command=host_test_command(suite, mode="first")),
                                    interaction=Interactive("yes")))

    assert exit_code == 0
    assert migration.read_bytes() == original
    assert (project / "migrations" / "0002_add_x.sql").read_text() == "-- new healing migration\n"
    events = _artifact(project, "fix-footprint.json")["events"]
    assert any((event["action"], event["path"], event["phase"]) == ("restore", "migrations/0001_init.sql",
                                                                     "test_heal") for event in events)
    assert any((event["action"], event["path"]) == ("approve_generated", "migrations/0002_add_x.sql")
               for event in events)
    verdict = _artifact(project, "test-verdict.json")
    assert ([run["kind"] for run in verdict["runs"]], [repair["kind"] for repair in verdict["repairs"]]) == (
        ["failed", "passed"], ["done"])


@pytest.mark.usefixtures("fake_gh")
async def test_a_regressed_verdict_reruns_bounded_rounds_then_blocks_tests_and_commit(
    tiny_diff_target: Path, monkeypatch: pytest.MonkeyPatch, mute_side_effects: Mute,
) -> None:
    """Regressions stay actionable for exactly three rounds and never reach the suite or the commit."""
    _silence(monkeypatch)
    commits: list[object] = []

    async def spy_commit(*args: object, **_kwargs: object) -> None:
        commits.append(args)

    mute_side_effects(commit=False)
    monkeypatch.setattr("daydream.fix.finalize.commit_push", spy_commit)

    async def regressed(_backend: object, _repo: object, items: list[dict[str, Any]], **_kw: object) -> list[Any]:
        return [FixRetargeted(verdict="regressed", issue_id=item["id"], reason="new instance", path=None)
                for item in items]

    monkeypatch.setattr("daydream.fix.run.verify_fixes", regressed)
    stub = _install_stub_backend(monkeypatch, tiny_diff_target)
    suite = tiny_diff_target.parent / "suite"

    exit_code = await run(make_spec(tiny_diff_target, FixLoopMode(test_command=host_test_command(suite)),
                                    interaction=Interactive("yes")))

    assert exit_code == 1
    assert len(_fix_prompts(stub)) == 3
    assert "Previous round fix-verify verdict: regressed" in _fix_prompts(stub)[-1]
    assert (commits, (suite / "suite-count.txt").exists()) == ([], False)
    assert [v["verdict"] for v in _artifact(tiny_diff_target, "fix-outcomes.json")["outcomes"].values()] == [
        "regressed"]


@pytest.mark.usefixtures("fake_gh")
async def test_operator_ignore_records_the_red_suite_and_commits_nothing(
    tiny_diff_target: Path, monkeypatch: pytest.MonkeyPatch, mute_side_effects: Mute,
) -> None:
    """An explicit ignore of an unrepaired red suite proceeds, recording the failed host run as such."""
    _force_interactive(monkeypatch)
    monkeypatch.setattr("daydream.run_context._prompt_user",
                        lambda _console, message, *_a, **_k: "3" if "Choice" in message else "y")
    mute_side_effects(heal=False, commit=False)
    _install_stub_backend(monkeypatch, tiny_diff_target)
    suite = tiny_diff_target.parent / "suite"
    head = git(tiny_diff_target, "rev-parse", "HEAD")

    exit_code = await run(make_spec(tiny_diff_target, FixLoopMode(test_command=host_test_command(suite, mode="all")),
                                    interaction=Interactive()))

    assert exit_code == 0
    verdict = _artifact(tiny_diff_target, "test-verdict.json")
    assert (verdict["outcome"], verdict["passed"], [run["kind"] for run in verdict["runs"]]) == (
        "ignored", False, ["failed"])
    assert ((suite / "suite-count.txt").read_text(), git(tiny_diff_target, "rev-parse", "HEAD")) == ("1", head)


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


@pytest.mark.usefixtures("fake_gh")
@pytest.mark.parametrize(("answer", "code", "outcome"), [("assumed", 1, "failed"), ("fresh-ignore", 0, "ignored")])
async def test_a_suite_that_changes_the_tree_must_pass_again_before_commit(
    tiny_diff_target: Path, monkeypatch: pytest.MonkeyPatch, mute_side_effects: Mute, answer: str, code: int,
    outcome: str,
) -> None:
    """The passing run no longer describes the tree it left; a red rerun blocks unless freshly overridden."""
    commits: list[object] = []

    async def spy_commit(*args: object, **_kwargs: object) -> None:
        commits.append(args)

    _silence(monkeypatch)
    mute_side_effects(heal=False, commit=False)
    monkeypatch.setattr("daydream.fix.finalize.commit_push", spy_commit)
    interaction = Interactive("yes")
    if answer == "fresh-ignore":
        _force_interactive(monkeypatch)
        monkeypatch.setattr("daydream.run_context._prompt_user", lambda *_a, **_k: "y")
        interaction = Interactive()
    _install_stub_backend(monkeypatch, tiny_diff_target)
    command = _mutating_suite(tiny_diff_target.parent / "suite")

    exit_code = await run(make_spec(tiny_diff_target, FixLoopMode(test_command=command), interaction=interaction))

    assert exit_code == code
    verdict = _artifact(tiny_diff_target, "test-verdict.json")
    assert ([run["kind"] for run in verdict["runs"]], verdict["outcome"]) == (["passed", "failed"], outcome)
    assert len(commits) == (outcome == "ignored")
    stabilization = _artifact(tiny_diff_target, "fix-outcomes.json")["stabilization"]
    assert (stabilization is None) == (outcome == "ignored")


@pytest.mark.usefixtures("fake_gh")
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
    suite = tiny_diff_target.parent / "suite"

    exit_code = await run(make_spec(tiny_diff_target, FixLoopMode(test_command=host_test_command(suite, mode="first")),
                                    interaction=Interactive("yes")))

    assert exit_code == 0
    verdict = _artifact(tiny_diff_target, "test-verdict.json")
    assert ([run["kind"] for run in verdict["runs"]], [repair["kind"] for repair in verdict["repairs"]]) == (
        ["failed", "passed"], ["budget_cut"])
    assert verdict["repairs"][0]["record"]["requested_paths"] == ["docs/notes.md"]
    events = _artifact(tiny_diff_target, "fix-footprint.json")["events"]
    assert any((event["action"], event["path"], event["reason"]) == (
        "approve_scope", "docs/notes.md", "the fixture lives here") for event in events)


@pytest.mark.usefixtures("fake_gh")
@pytest.mark.parametrize("broken", ["daydream.fix.loop.fix_round", "daydream.fix.loop.confine",
                                    "daydream.fix.run.verify_fixes"])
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

    exit_code = await run(make_spec(tiny_diff_target, FixLoopMode(test_command=host_test_command(suite)),
                                    interaction=Interactive("yes")))

    assert exit_code == 1
    assert (git(tiny_diff_target, "rev-parse", "HEAD"), (suite / "suite-count.txt").exists()) == (head, False)

"""The fix loop end to end: readiness, confinement, healing, regression routing, commit, push and remote CI."""
from __future__ import annotations

import json
import shlex
import sys
from dataclasses import replace
from typing import TYPE_CHECKING, Any

import pytest

from daydream import config
from daydream.fix.dispatch import SCOPE_REQUEST_BEGIN, SCOPE_REQUEST_END
from daydream.fix.models import FixItem, FixVerdict
from daydream.git.models import GitError
from daydream.run_spec import FixLoopMode, Interactive, PinnedPRTarget, PinnedRepo
from daydream.runner import run
from tests.harness.fake_clock import FakeClock
from tests.harness.git_helpers import bare_remote, git, seed_feature_branch
from tests.harness.specs import host_test_command, make_spec
from tests.harness.stub_backend import StubBackend, force_interactive, install_stub_backend, silence

if TYPE_CHECKING:
    from collections.abc import Callable
    from pathlib import Path

    from tests.harness.remote_ci import NoCIRemote
    Mute = Callable[..., None]
pytestmark = pytest.mark.usefixtures("fake_gh")
def _fix_prompts(stub: StubBackend) -> list[str]:
    return [c["prompt"] for c in stub.calls if c["prompt"].startswith(("Fix this issue", "Fix these"))]
def _artifact(repo: Path, name: str) -> dict[str, Any]:
    payload: dict[str, Any] = json.loads((repo / ".daydream" / "deep" / name).read_text())
    return payload
def _kinds(repo: Path) -> tuple[list[str], list[str], str]:
    v = _artifact(repo, "test-verdict.json")
    return [r["kind"] for r in v["runs"]], [r["kind"] for r in v["repairs"]], v["outcome"]
def _events(repo: Path, *fields: str) -> set[tuple[str, ...]]:
    return {(e["action"], e["path"], *(e[f] for f in fields)) for e in _artifact(repo, "fix-footprint.json")["events"]}
def _spy_commits(monkeypatch: pytest.MonkeyPatch) -> list[object]:
    commits: list[object] = []
    async def spy(*args: object, **_kwargs: object) -> None:
        commits.append(args)
    monkeypatch.setattr("daydream.fix.finalize.commit_push", spy)
    return commits
async def _fix(target: Path, command: str | None, interaction: Interactive | None = None) -> int:
    spec = make_spec(target, FixLoopMode(), interaction=interaction or Interactive("yes"))
    return await run(replace(spec, mode=FixLoopMode(test_command=command)))
@pytest.mark.parametrize(("blocker", "code"), [("no-test-command", 1), ("staged-index", 1), ("declined", 0)])
async def test_fix_preflight_stops_before_any_verifier_or_fixer(
    tiny_diff_target: Path, monkeypatch: pytest.MonkeyPatch, mute_side_effects: Mute, blocker: str, code: int,
) -> None:
    silence(monkeypatch)
    mute_side_effects()
    stub = install_stub_backend(monkeypatch, tiny_diff_target)
    suite, head = tiny_diff_target.parent / "suite", git(tiny_diff_target, "rev-parse", "HEAD")
    if blocker == "staged-index":
        (tiny_diff_target / "App.tsx").write_text("// owner staged\n")
        git(tiny_diff_target, "add", "App.tsx")
    staged, interaction = git(tiny_diff_target, "diff", "--cached"), None
    if blocker == "declined":
        force_interactive(monkeypatch)
        monkeypatch.setattr("daydream.run_context._prompt_user", lambda *_a, **_k: "n")
        interaction = Interactive()
    assert await _fix(tiny_diff_target, None if blocker == "no-test-command" else host_test_command(suite),
                      interaction) == code
    assert (_fix_prompts(stub), any("recommendation-verifier" in c["prompt"].lower() for c in stub.calls),
            git(tiny_diff_target, "diff", "--cached") == staged, git(tiny_diff_target, "rev-parse", "HEAD"),
            (suite / "suite-count.txt").exists(),
            (tiny_diff_target / ".daydream/deep/test-verdict.json").exists() == (blocker == "no-test-command")) == (
        [], False, True, head, False, True)
    if blocker == "no-test-command":
        v = _artifact(tiny_diff_target, "test-verdict.json")
        assert (v["outcome"], v["runs"][0]["command"]["reason"]) == ("blocked", "missing")
async def test_heal_restores_existing_generated_output_and_keeps_new_generated_files(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, mute_side_effects: Mute,
) -> None:
    project, migration = tmp_path / "heal_migration_repo", tmp_path / "heal_migration_repo/migrations/0001_init.sql"
    seed_feature_branch(project, base={"api.py": "A = 1\n", "migrations/0001_init.sql": "SELECT 1;\n"},
                        feature={"api.py": "A = 2\n", "migrations/0001_init.sql": "SELECT 1;\nSELECT 2;\n"})
    original = migration.read_bytes()
    monkeypatch.setattr("daydream.run_context._prompt_user", lambda *_a, **_kw: "y")
    mute_side_effects(heal=False)
    stub = install_stub_backend(monkeypatch, project)
    stub.heal_fix_generated, stub.heal_fix_new_generated = "migrations/0001_init.sql", "migrations/0002_add_x.sql"
    assert await _fix(project, host_test_command(tmp_path / "suite", mode="first")) == 0
    assert (migration.read_bytes(), (project / "migrations/0002_add_x.sql").read_text(),
            ("restore", "migrations/0001_init.sql", "test_heal") in _events(project, "phase"),
            ("approve_generated", "migrations/0002_add_x.sql") in _events(project), _kinds(project)[:2]) == (
        original, "-- new healing migration\n", True, True, (["failed", "passed"], ["done"]))
    (repair,) = [c for c in stub.calls if "Analyze the failures and fix them" in c["prompt"]]
    assert (repair["read_only"],
            all(v in repair["prompt"].lower() for v in ("generated", "migration", "lockfile update"))) == (False, True)
def _mutating_suite(directory: Path) -> str:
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
    pytest.param("heal-assumed", ["failed", "failed"], "failed", id="repaired-red-suite-fails"),
    pytest.param("retest-assumed", ["passed", "failed"], "failed", id="tree-changing-suite-red-rerun"),
    pytest.param("retest-ignore", ["passed", "failed"], "ignored", id="tree-changing-suite-fresh-ignore")])
async def test_red_validation_commits_only_after_a_fresh_unrepaired_ignore(
    tiny_diff_target: Path, monkeypatch: pytest.MonkeyPatch, mute_side_effects: Mute, case: str,
    runs: list[str], outcome: str,
) -> None:
    silence(monkeypatch)
    mute_side_effects(heal=False, commit=False)
    commits = _spy_commits(monkeypatch)
    install_stub_backend(monkeypatch, tiny_diff_target)
    suite = tiny_diff_target.parent / "suite"
    command = host_test_command(suite, mode="all") if case.startswith("heal") else _mutating_suite(suite)
    interaction = None
    if not case.endswith("assumed"):
        force_interactive(monkeypatch)
        monkeypatch.setattr("daydream.run_context._prompt_user",
                            lambda _c, message, *_a: "3" if "Choice" in message else "y")
        interaction = Interactive()
    assert await _fix(tiny_diff_target, command, interaction) == (outcome != "ignored")
    v = _artifact(tiny_diff_target, "test-verdict.json")
    stab = _artifact(tiny_diff_target, "fix-outcomes.json")["stabilization"] is None
    assert (_kinds(tiny_diff_target)[::2], v["passed"], (suite / "suite-count.txt").read_text(), len(commits),
            stab == (case != "retest-assumed")) == (
        (runs, outcome), False, str(len(runs)), outcome == "ignored", True)
async def test_remote_ci_fails_closed_when_the_pr_head_ref_differs_from_the_push(
    tiny_diff_target: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, mute_side_effects: Mute,
    no_ci_remote: NoCIRemote,
) -> None:
    silence(monkeypatch)
    mute_side_effects(heal=False, commit=False)
    install_stub_backend(monkeypatch, tiny_diff_target).fix_edit_line = "\n// daydream fix\n"
    no_ci_remote.connect(tiny_diff_target, bare_remote(tmp_path / "origin.git"), pr_branch="someone-else")
    assert await run(make_spec(tiny_diff_target, FixLoopMode(test_command=host_test_command(tmp_path / "suite")),
                               git=PinnedPRTarget(number=no_ci_remote.pr_number),
                               github=PinnedRepo(no_ci_remote.base_repository))) == 1
    remote = _artifact(tiny_diff_target, "remote-ci-verdict.json")
    assert (remote["status"], remote["target"], "head ref" in remote["diagnostic"],
            _artifact(tiny_diff_target, "push-verdict.json")["sha"]) == (
        "unavailable", None, True, git(tiny_diff_target, "rev-parse", "HEAD"))
async def test_a_budget_cut_repair_turn_gets_one_validated_rerun_and_may_widen_scope(
    tiny_diff_target: Path, monkeypatch: pytest.MonkeyPatch, mute_side_effects: Mute,
) -> None:
    silence(monkeypatch)
    fake = FakeClock(monotonic_value=100.0).install(monkeypatch)
    mute_side_effects(heal=False)
    stub = install_stub_backend(monkeypatch, tiny_diff_target)
    request = json.dumps({"paths": ["docs/notes.md"], "evidence": {"docs/notes.md": "the fixture lives here"}})
    stub.heal_fix_partial = f"diagnosis\n{SCOPE_REQUEST_BEGIN}\n{request}\n{SCOPE_REQUEST_END}\n"
    stub.runaway_fix_tick = lambda: fake.advance(config.DEFAULT_WALL_BUDGET_S + 1)
    assert await _fix(tiny_diff_target, host_test_command(tiny_diff_target.parent / "suite", mode="first")) == 0
    assert (_kinds(tiny_diff_target)[:2], _artifact(tiny_diff_target, "test-verdict.json")["repairs"][0]["record"]
            ["requested_paths"], ("approve_scope", "docs/notes.md", "the fixture lives here")
            in _events(tiny_diff_target, "reason")) == ((["failed", "passed"], ["budget_cut"]), ["docs/notes.md"], True)
@pytest.mark.parametrize("broken", ["daydream.fix.loop.fix_round", "daydream.fix.loop.confine",
                                    "daydream.fix.verify.verify_fixes", "regressed"])
async def test_a_failing_or_regressed_fix_step_stops_before_the_suite_and_the_commit(
    tiny_diff_target: Path, monkeypatch: pytest.MonkeyPatch, mute_side_effects: Mute, broken: str,
) -> None:
    silence(monkeypatch)
    mute_side_effects(commit=False)
    commits = _spy_commits(monkeypatch)
    async def regressed(_backend: object, _repo: object, items: list[FixItem], **_kw: object) -> list[FixVerdict]:
        return [FixVerdict(verdict="regressed", issue_id=item.id, reason="new instance") for item in items]
    def explode(*_args: object, **_kwargs: object) -> None:
        raise GitError("injected step failure")
    monkeypatch.setattr("daydream.fix.verify.verify_fixes" if broken == "regressed" else broken,
                        regressed if broken == "regressed" else explode)
    stub = install_stub_backend(monkeypatch, tiny_diff_target)
    suite, head = tiny_diff_target.parent / "suite", git(tiny_diff_target, "rev-parse", "HEAD")
    assert await _fix(tiny_diff_target, host_test_command(suite)) == 1
    assert (git(tiny_diff_target, "rev-parse", "HEAD"), (suite / "suite-count.txt").exists(), commits) == (
        head, False, [])
    if broken == "regressed":
        prompts = _fix_prompts(stub)
        assert (len(prompts), "Previous round fix-verify verdict: regressed" in prompts[-1],
                [v["verdict"] for v in _artifact(tiny_diff_target, "fix-outcomes.json")["outcomes"].values()]) == (
            3, True, ["regressed"])

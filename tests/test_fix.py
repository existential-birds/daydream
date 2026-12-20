"""Contracts of the fix-loop package: test recipes and runs, footprint, confinement, heal, verify and commit."""
from __future__ import annotations

import errno
import json
import shlex
import shutil
import stat
import sys
from pathlib import Path
from types import SimpleNamespace
from typing import TYPE_CHECKING, Any, cast

import pytest

from daydream.file_group_budget import FileGroupBudget
from daydream.fix import finalize as cp, models as fm
from daydream.fix.confine import AuthorizedFixFootprint, FixCycle, FixFootprintEvent, confine
from daydream.fix.dispatch import FixIsolationRound
from daydream.fix.heal import Healer, classify_repair
from daydream.fix.testing import redact_test_output, resolve_command, resolve_recipe, run_suite
from daydream.fix.verify import CheckClaimUnavailable, verify_fixes
from daydream.git import worktree_state
from daydream.git.models import GitError
from daydream.git.repo import GitRepo
from daydream.repo_config import TestConfig
from daydream.repository_paths import InvalidRepositoryFilePath
from daydream.review_budget import ReasonCode, StopRecord
from daydream.run_context import InteractionPolicy, RunContext, bind_run_context
from tests.harness.fake_clock import FakeClock
from tests.harness.git_helpers import bare_remote, commit, git, init_repo, work_context, write_and_stage

if TYPE_CHECKING:
    from collections.abc import Callable
_FACTS = fm.PackageFacts(runner=None, interpreter=None, config_digest="d" * 64)
def _recipe(*argv: str) -> fm.TestRecipe:
    return fm.TestRecipe(command=fm.ResolvedCommand(argv=argv or (sys.executable, "-c", "pass"), source="cli"),
                         package=_FACTS, wall_s=30.0)
def _item(uid: str, file: str, *related: str, number: int = 1) -> fm.FixItem:
    return fm.FixItem(id=number, item_uid=uid, description=f"Fix {file}", file=file, related_files=related or None)
def _seed(repo: Path, files: dict[str, bytes]) -> None:
    write_and_stage(repo, dict[str, str | bytes](files))
    commit(repo, "seed")
def _hook(repo: Path, name: str, body: str) -> None:
    path = repo / ".git" / "hooks" / name
    path.write_text(f"#!/bin/sh\n{body}")
    path.chmod(0o755)
def _feature_remote(repo: Path, tmp_path: Path) -> Path:
    git(repo, "checkout", "-q", "-b", "feature")
    return bare_remote(tmp_path / "remote.git")
def _cycle(repo: Path, reviewed: set[str], items: list[fm.FixItem] | None = None) -> FixCycle:
    return FixCycle.open(work_context(repo, run_id="run"), "session", reviewed=reviewed, items=items or [])
def _raises(fn: Callable[[], object], match: str | None = None, kind: type[Exception] = GitError) -> None:
    with pytest.raises(kind, match=match):
        fn()
def test_command_resolution_names_each_miss_and_cli_outranks_config(tmp_path: Path) -> None:
    for raw, reason in ((None, "missing"), ("   ", "blank"), ("'unclosed", "malformed"), ("''", "empty-argv"),
                        ("daydream-no-such-runner -x", "unavailable")):
        assert getattr(resolve_command(raw, "config", cwd=tmp_path), "reason", None) == reason
    (tmp_path / "pyproject.toml").write_text('[project]\nrequires-python = ">=3.14"\n')
    config, cli_arg = TestConfig(command="./run-tests", required_suites=["unit"]), shlex.join([sys.executable, "-V"])
    cli, configured = resolve_recipe(cli_arg, config, repo=tmp_path), resolve_recipe(None, config, repo=tmp_path)
    (tmp_path / "uv.lock").mkdir()
    (tmp_path / ".python-version").write_bytes(b"\xff\xfe")
    package = resolve_recipe(None, config, repo=tmp_path).package
    assert cli.command == fm.ResolvedCommand(argv=(sys.executable, "-V"), source="cli")
    assert configured.command == fm.UnresolvedCommand(reason="unavailable", source="config")
    assert "test execution is blocked" in configured.command.message
    assert (cli.command.argv, cli.required_suites, cli.package.interpreter, configured.command.reason,
            package.runner, package.config_digest, package.interpreter) == (
        (sys.executable, "-V"), ("unit",), ">=3.14", "unavailable", "uv", None, None)
async def test_run_suite_binds_each_outcome_to_its_tree_and_reuse_needs_complete_unchanged_evidence(
    git_repo: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("DAYDREAM_TEST_API_TOKEN", "sk-live-suite-secret-9f8e7d")
    keys = iter(["before", "before", "before", "after"])
    passed = await run_suite(git_repo, _recipe(), session_id="s", tree_key=lambda: next(keys))
    changed = await run_suite(git_repo, _recipe(), session_id="s", tree_key=lambda: next(keys))
    truncated = await run_suite(git_repo, _recipe(sys.executable, "-c", "import sys; sys.stdout.write('x' * 600000)"),
                                session_id="s", tree_key=lambda: "t")
    leak = "import os; print(os.environ['DAYDREAM_TEST_API_TOKEN']); raise SystemExit(3)"
    failed = await run_suite(git_repo, _recipe(sys.executable, "-c", leak), session_id="s", tree_key=lambda: "t")
    blocked = await run_suite(git_repo, _recipe(str(git_repo / "missing")), session_id="s", tree_key=lambda: "t")
    unresolved = fm.TestRecipe(command=fm.UnresolvedCommand(reason="missing", source="config"), package=_FACTS,
                               wall_s=1)
    unresolved_blocked = await run_suite(git_repo, unresolved, session_id="s", tree_key=lambda: "t")
    assert isinstance(passed, fm.TestPassed)
    assert isinstance(changed, fm.TestPassed)
    assert isinstance(truncated, fm.TestPassed)
    assert isinstance(failed, fm.TestFailed)
    assert isinstance(blocked, fm.TestBlocked)
    assert (isinstance(passed, fm.TestPassed), passed.reusable_key == passed.key, passed.key.tree_key,
            changed.reusable_key, truncated.truncated, isinstance(failed, fm.TestFailed), "sk-live" in failed.output,
            "output" in failed.model_dump(), redact_test_output("REDACTED", env={"STUCK": "REDACTED"}),
            blocked.command.reason, isinstance(unresolved_blocked, fm.TestBlocked)) == (
        True, True, "before", None, True, True, False, False, "[REDACTION_FAILED]", "spawn-failed", True)
    assert (passed.key.head_sha, truncated.reusable_key, failed.outcome) == (
        GitRepo(git_repo).head_sha(), None, "failed")
    assert "sk-live-suite-secret-9f8e7d" not in failed.output
    assert "[REDACTED" in failed.output
    assert blocked == fm.TestBlocked(command=fm.UnresolvedCommand(reason="spawn-failed", source="cli"), tree_key="t")
@pytest.mark.parametrize("reviewed_path", ["plain.py", "odd\n$name[1].txt", "native-\udcff.py"])
def test_footprint_authorizes_git_spelled_reviewed_primary_and_related_paths_only(
    git_repo: Path, reviewed_path: str,
) -> None:
    try:
        _seed(git_repo, {reviewed_path: b"r\n", "a.py": b"a\n", "b.py": b"b\n", "c.py": b"c\n"})
    except OSError as exc:
        if exc.errno == errno.EILSEQ:
            return
        raise
    items = [_item("item:a", "a.py", "./b.py"), _item("item:c", "c.py")]
    footprint = _cycle(git_repo, {reviewed_path}, items).footprint
    allowed_before = set(footprint.run_allowed_paths)
    event = FixFootprintEvent(action="approve_scope", path="./d.py", origin="scope_request", phase="test_heal",
                              reason="needed")
    retargets = [footprint.accept_retarget(git_repo, "item:a", p, round_number=2) for p in
                 ("b.py", "c.py", "../escape.py")]
    footprint.widen(git_repo, event)
    footprint.widen(git_repo, event)
    assert (footprint.policy_revision, "d.py" in footprint.run_allowed_paths) == (2, True)
    audit = json.loads(json.dumps(footprint.audit_payload("run", {})))
    assert (allowed_before, footprint.group_paths(items[:1]), retargets, footprint.policy_revision) == (
        {reviewed_path, "a.py", "b.py", "c.py"}, frozenset({"a.py", "b.py"}), ["b.py", None, None], 2)
    assert [event.path for event in footprint.events if event.action == "rejected_retarget"] == ["c.py", "a.py"]
    assert [event.sequence for event in footprint.events] == list(range(1, len(footprint.events) + 1))
    assert (audit["run_allowed_paths"][-1], audit["events"][0]["path_kind"]) == (reviewed_path, "git")
    for reviewed, bad in (({"/outside"}, []), (set(), [_item("x", "../a.py")]), (set(), items + items[:1])):
        with pytest.raises(InvalidRepositoryFilePath):
            _cycle(git_repo, reviewed, bad)
def test_enforce_footprint_restores_outside_edits_and_protected_untracked_state_exactly(git_repo: Path) -> None:
    _seed(git_repo, {"allowed.txt": b"base\n", "outside.txt": b"outside base\n"})
    scratch, link = git_repo / "scratch.bin", git_repo / "scratch-link"
    scratch.write_bytes(b"\x00user-bytes\xff")
    scratch.chmod(0o640)
    link.symlink_to("original-target")
    cycle = _cycle(git_repo, {"allowed.txt"})
    (git_repo / "allowed.txt").write_bytes(b"authorized\n")
    scratch.unlink()
    scratch.symlink_to("wrong-target")
    link.unlink()
    link.write_bytes(b"wrong type")
    (git_repo / "outside.txt").write_bytes(b"unrelated\n")
    residual = git_repo / "odd\n$(ignored).txt"
    residual.write_bytes(b"remove me")
    assert confine(cycle, phase="fix", round_number=1)
    assert ((git_repo / "allowed.txt").read_bytes(), scratch.read_bytes(), stat.S_IMODE(scratch.stat().st_mode),
            link.readlink(), (git_repo / "outside.txt").read_bytes(), residual.exists(), cycle.capture().paths,
            confine(cycle, phase="fix", round_number=2)) == (
        b"authorized\n", b"\x00user-bytes\xff", 0o640, Path("original-target"), b"outside base\n", False,
        frozenset({"allowed.txt"}), False)
    assert {("restore", "scratch.bin"), ("restore", "scratch-link"), ("restore", "outside.txt"),
            ("remove", "odd\n$(ignored).txt")} <= {(event.action, event.path) for event in cycle.footprint.events}
    git(git_repo, "add", "scratch.bin")
    _raises(lambda: confine(cycle, phase="fix", round_number=3), "outside the authorized run footprint")
    assert scratch.read_bytes() == b"\x00user-bytes\xff"
def test_restore_generated_restores_existing_output_and_manifests_but_approves_new_output(git_repo: Path) -> None:
    originals = {"migrations/0001_init.sql": b"-- original\n", "src/client.py": b"# @generated\nA = 1\n",
                 "Cargo.lock": b"# lock\n", "Cargo.toml": b"[package]\n", "src/app.py": b"app = 1\n"}
    _seed(git_repo, originals)
    cycle = _cycle(git_repo, set(originals))
    for name in originals:
        (git_repo / name).write_bytes(b"REPAIR = True\n")
    (git_repo / "migrations/0002_new.sql").write_bytes(b"-- new migration\n")
    (git_repo / ".daydream").mkdir()
    (git_repo / ".daydream/scratch.sql").write_bytes(b"-- private\n")
    assert confine(cycle, phase="test_heal", round_number=None)
    assert ([e.path for e in cycle.footprint.events if e.action == "restore"],
            {n: (git_repo / n).read_bytes() for n in originals} == {**originals, "src/app.py": b"REPAIR = True\n"},
            "migrations/0002_new.sql" in cycle.footprint.run_allowed_paths, cycle.footprint.policy_revision) == (
        ["Cargo.lock", "Cargo.toml", "migrations/0001_init.sql", "src/client.py"], True, True, 2)
def test_symlink_substitution_after_authorization_is_never_read_restored_or_staged(
    git_repo: Path, tmp_path: Path,
) -> None:
    _seed(git_repo, {"allowed.txt": b"base\n"})
    outside = tmp_path / "outside"
    outside.mkdir()
    (outside / "allowed.txt").write_bytes(b"outside")
    (git_repo / "nested").symlink_to(outside, target_is_directory=True)
    (git_repo / "allowed.txt").unlink()
    (git_repo / "allowed.txt").symlink_to("base.txt")
    for path in ("nested/allowed.txt", "allowed.txt"):
        with pytest.raises(GitError, match="not confined"):
            worktree_state.snapshot_worktree_paths(git_repo, frozenset({path}))
        with pytest.raises(GitError, match="not confined"):
            worktree_state.restore_worktree_paths_from_ref(git_repo, "HEAD", frozenset({path}))
        with pytest.raises(GitError, match="not confined"):
            GitRepo(git_repo).stage_paths([Path(path)])
    assert (outside / "allowed.txt").read_bytes() == b"outside"
def test_gitlinks_dirty_ones_are_untouchable_and_a_moved_pre_run_checkout_is_restored(git_repo: Path) -> None:
    nested = git_repo / "dependency"
    init_repo(nested)
    _seed(nested, {"source.py": b"value = 1\n"})
    git(git_repo, "add", "dependency")
    commit(git_repo, "record dependency")
    snapshot = worktree_state.WorktreeRollbackSnapshot(
        ref="HEAD", index=worktree_state.snapshot_index(git_repo),
        path_states=worktree_state.snapshot_worktree_paths(git_repo, ["dependency"]),
        untracked=worktree_state.snapshot_untracked_paths(git_repo))
    (nested / "source.py").write_bytes(b"owner dirty bytes\n")
    write_and_stage(git_repo, "agent-staged.txt", b"agent index mutation\n")
    _raises(lambda: worktree_state.snapshot_worktree_paths(git_repo, ["dependency"]), "dirty gitlink")
    _raises(lambda: worktree_state.restore_group_from_snapshot(git_repo, snapshot, ["dependency"]), "dirty gitlink")
    assert (nested / "source.py").read_bytes() == b"owner dirty bytes\n"
    assert worktree_state.snapshot_index(git_repo) == snapshot.index
    git(git_repo, "reset", "-q")
    (git_repo / "agent-staged.txt").unlink()
    git(nested, "checkout", "--", ".")
    indexed = git(nested, "rev-parse", "HEAD")
    _seed(nested, {"source.py": b"value = 2\n"})
    protected, cycle = git(nested, "rev-parse", "HEAD"), _cycle(git_repo, set())
    git(nested, "checkout", "-q", "--detach", indexed)
    assert confine(cycle, phase="terminal", round_number=None)
    assert (git(nested, "rev-parse", "HEAD"), any(e.path == "dependency" and "gitlink" in e.reason
                                                 for e in cycle.footprint.events)) == (protected, True)
def test_isolation_round_undoes_parent_writes_through_any_path_type_then_imports_only_the_assigned_fix(
    multi_stack_target: Path, tmp_path: Path,
) -> None:
    target, outside = multi_stack_target, tmp_path / "external.txt"
    _seed(target, {"pkg/owner.py": b"owner source\n", ".gitignore": b"owner.env\nhidden.py\n", "gone/removed.py": b"x"})
    shutil.rmtree(target / "gone")
    (target / "owner.env").write_bytes(b"private ignored owner bytes\x00")
    outside.write_text("external owner content\n")
    (target / "owner-link").symlink_to(outside)
    originals = {n: (target / n).read_bytes() for n in ("README.md", "api.py")}
    (target / "README.md").write_text("owner staged edit\n")
    git(target, "add", "README.md")
    (target / "README.md").write_bytes(originals["README.md"])
    index_before = worktree_state.snapshot_raw_index(target)
    with FixIsolationRound(work_context(target, run_id="isolation"),
                           AuthorizedFixFootprint.build(target, {"api.py", "App.tsx", "README.md"},
                                                        [_item("item:1", "App.tsx")])) as iso:
        sibling, baseline = iso.create_group(frozenset({"App.tsx"}))
        (sibling.repo / "App.tsx").write_text("// retained assigned fix\n")
        (sibling.repo / "api.py").write_text("unassigned sibling write\n")
        iso.retain_group(sibling.repo, frozenset({"App.tsx"}), baseline)
        (target / "README.md").unlink()
        (target / "README.md").symlink_to(outside)
        shutil.rmtree(target / "pkg")
        (target / "pkg").symlink_to(tmp_path)
        (target / "api.py").write_text("hidden unauthorized write\n")
        (target / "api.py").chmod(0o600)
        (target / "owner.env").write_text("overwritten ignored owner file\n")
        (target / "hidden.py").write_text("new ignored source\n")
        git(target, "add", "App.tsx")
    assert (worktree_state.snapshot_raw_index(target) == index_before,
            {n: (target / n).read_bytes() for n in originals} == originals, (target / "api.py").stat().st_mode & 0o777,
            (target / "pkg/owner.py").read_text(), (target / "owner.env").read_bytes(), (target / "hidden.py").exists(),
            (target / "gone").exists(), outside.read_text(), (target / "App.tsx").read_text()) == (
        True, True, 0o644, "owner source\n", b"private ignored owner bytes\x00", False, False,
        "external owner content\n", "// retained assigned fix\n")
    assert (target / "owner-link").is_symlink()
    assert {event.path for event in iso.footprint.events if event.reason.startswith("discarded")} == {"api.py"}
def _failed(output: str = "1 failed") -> fm.TestFailed:
    key = fm.ExecutionKey(session_id="s", argv=("pytest",), package=_FACTS, tree_key="t", head_sha="h")
    return fm.TestFailed(key=key, output_tree_key="t", outcome="failed", output=output)
_RECORD = fm.RepairRecord(turn=1, stop_code=None, backend="stub", model="m", elapsed_s=0.0, input_tree_key="t",
                          output_tree_key="t", changed_paths=("a.py",))
_DONE, _CUT = fm.RepairTurn(kind="done", record=_RECORD), fm.RepairTurn(kind="budget_cut", record=_RECORD)
_ABORTED = fm.RepairTurn(kind="aborted", record=_RECORD, reason="confinement failed: GitError")
@pytest.mark.parametrize(("policy", "script", "outcome"), [
    (InteractionPolicy(assume="yes"), ([], ["fail", "fail"], [_DONE]), "failed"),
    (InteractionPolicy(), (["2", "2"], ["fail", "fail"], [_CUT, _CUT]), "failed"),
    (InteractionPolicy(), (["1", "2"], ["fail", "fail", "pass"], [_CUT]), "passed"),
    (InteractionPolicy(), (["2"], ["fail"], [_ABORTED]), "failed"),
    (InteractionPolicy(), (["2", "3"], ["fail", "fail"], [_DONE]), "failed"),
    (InteractionPolicy(), (["3"], ["fail"], []), "ignored"),
    (InteractionPolicy(assume="yes"), ([], ["env"], []), "failed"),
    (InteractionPolicy(assume="yes"), ([], ["blocked"], []), "blocked")],
    ids=["yes-one-repair", "second-budget-cut-aborts", "retry-then-budget-cut-rerun", "aborted-turn-never-reruns",
         "no-ignore-after-repair", "unrepaired-ignore", "environmental-skips-repair", "blocked"])
async def test_heal_loop_bounds_repairs_and_only_passes_on_a_green_suite(
    git_repo: Path, monkeypatch: pytest.MonkeyPatch, policy: InteractionPolicy,
    script: tuple[list[str], list[str], list[fm.RepairTurn]], outcome: str,
) -> None:
    results = {"fail": _failed(), "env": _failed("ECONNREFUSED"), "pass": fm.TestPassed(key=_failed().key,
               output_tree_key="t"), "blocked": fm.TestBlocked(
                   command=fm.UnresolvedCommand(reason="missing", source="config"), tree_key="t")}
    answers, runs, turns = script
    scripted, replies, scripted_turns = iter(runs), iter(answers), iter(turns)
    async def suite(*_args: object, **_kwargs: object) -> object:
        return results[next(scripted)]
    async def repair(_self: Healer, _run: fm.TestFailed) -> object:
        return next(scripted_turns)
    monkeypatch.setattr("daydream.fix.heal.run_suite", suite)
    monkeypatch.setattr(Healer, "repair", repair)
    monkeypatch.setattr("daydream.run_context._prompt_user", lambda *_args: next(replies))
    cycle: Any = SimpleNamespace(work=SimpleNamespace(repo=git_repo), session_id="s", tree_key=lambda: "t")
    handoff = fm.FixArtifact.HANDOFF.at(git_repo.parent / "deep")
    dummy = cast("Any", object())
    with bind_run_context(RunContext(policy)):
        result = await Healer(cycle=cycle, recipe=_recipe(), backend=dummy, items=[], handoff=handoff).run()
    assert (result.outcome, len(result.repairs), len(result.runs), next(scripted, None), next(scripted_turns, None),
            handoff.exists()) == (outcome, len(turns), len(runs), None, None, outcome == "failed")
    if outcome == "failed":
        assert "the heal loop aborted" in handoff.read_text()
        assert handoff.read_text().count("changed a.py") == len(turns)
def test_group_budget_items_outrank_wall_time_and_deadline_tracks_clock(monkeypatch: pytest.MonkeyPatch) -> None:
    budget = FileGroupBudget(max_wall_seconds=0.0, max_serial_items=1)
    budget.record_item()
    assert budget.check() == "group_serial_item_limit"
    fake = FakeClock(monotonic_value=1_000.0).install(monkeypatch)
    budget = FileGroupBudget(max_wall_seconds=600.0, max_serial_items=6)
    assert (budget.deadline, budget.remaining(), budget.check()) == (1_600.0, 600.0, None)
    fake.advance(601.0)
    assert (budget.check(), budget.remaining()) == ("group_wall_budget_exceeded", 0.0)
def test_repair_classification_lets_only_budget_cuts_continue() -> None:
    budget = {ReasonCode.HOST_WALL_BUDGET_EXHAUSTION, ReasonCode.HOST_TOOL_BUDGET_EXHAUSTION}
    other = next(code for code in ReasonCode if code not in budget)
    kinds = [classify_repair(_RECORD, None, None).kind,
             *(classify_repair(_RECORD, StopRecord(code=c, owner="test-repair"), None).kind for c in budget),
             classify_repair(_RECORD, StopRecord(code=other, owner="test-repair"), None).kind]
    aborted = classify_repair(_RECORD, None, "GitError: restore failed")
    assert (kinds, aborted.kind, aborted.reason) == (
        ["done", "budget_cut", "budget_cut", "aborted"], "aborted", "confinement failed: GitError: restore failed")
async def test_fix_verdicts_default_to_unresolved_and_check_claims_need_declared_host_evidence(
    git_repo: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    claim = {"path": None, "reason": "r", "check_command": None, "check_kind": None, "check_only": False}
    (git_repo / "Makefile").write_text("lint:\n\ttrue\n")
    replies = iter([
        {"verdicts": [{**claim, "issue_id": 1, "verdict": "resolved"}, {"issue_id": 2, "verdict": "bogus"},
                      {**claim, "issue_id": 3, "verdict": "regressed", "path": " a.py ", "check_only": True}]},
        json.dumps({"verdicts": [{**claim, "issue_id": 1, "verdict": "regressed", "check_command": "make lint",
                                  "check_kind": "lint", "path": "a.py"}]}), "not json",
        {"verdicts": [{**claim, "issue_id": 1, "verdict": "regressed", "check_command": "rm -rf ."}]},
        {"verdicts": [{**claim, "issue_id": 1, "verdict": "regressed", "check_kind": "typecheck"}]}])
    async def ask(*_args: object, **_kwargs: object) -> object:
        return SimpleNamespace(output=next(replies))
    monkeypatch.setattr("daydream.fix.verify.agent.run_agent", ask)
    items = [fm.FixItem(id=n, item_uid=f"u{n}", file="a.py", description=f"d{n}") for n in (1, 2, 3)]
    backend = cast("Any", object())
    verdicts = await verify_fixes(backend, git_repo, items, patch="", pass_number=1, recipe=_recipe())
    confirmed = await verify_fixes(backend, git_repo, items[:1], patch="x", pass_number=2, recipe=_recipe())
    malformed = await verify_fixes(backend, git_repo, items[:1], patch="", pass_number=3, recipe=_recipe())
    assert ([(v.verdict, v.reason[:12]) for v in verdicts],
            [(v.verdict, v.path, len(v.checks)) for v in confirmed]) == (
        [("resolved", "r"), ("unresolved", "no verifier "), ("unresolved", "Unsupported ")],
        [("regressed", "a.py", 1)])
    assert [(check.command, check.passed) for check in verdicts[2].checks] == [
        ((sys.executable, "-c", "pass"), True)]
    assert malformed[0].reason == "no verifier verdict"
    for match in ("not repository-declared", "typecheck check unavailable"):
        with pytest.raises(CheckClaimUnavailable, match=match):
            await verify_fixes(backend, git_repo, items[:1], patch="", pass_number=4, recipe=_recipe())
    assert await verify_fixes(backend, git_repo, [], patch="", pass_number=5, recipe=_recipe()) == []
@pytest.mark.parametrize("hook", [
    pytest.param("printf 'hook edit\\n' >> app.py\n", id="worktree-edit"),
    pytest.param("printf 'x\\n' > extra.txt\ngit add extra.txt\n", id="staged-leftover")])
async def test_tree_guard_blocks_push_when_a_commit_hook_disturbs_the_validated_tree(git_repo: Path, hook: str) -> None:
    _seed(git_repo, {"app.py": b"before\n"})
    cycle = _cycle(git_repo, {"app.py"})
    (git_repo / "app.py").write_text("after\n")
    tree = cycle.capture()
    (git_repo / "app.py").write_text("drift\n")
    _raises(lambda: cp.TreeGuard.stage(cycle, tree), "Worktree changed after retained-tree verification")
    (git_repo / "app.py").write_text("after\n")
    guard = cp.TreeGuard.stage(cycle, tree)
    _hook(git_repo, "post-commit", f"set -eu\n{hook}")
    GitRepo(git_repo).commit_staged(cp.commit_message([_item("u", "app.py")], "run-1"))
    _raises(lambda: guard.verify("post-commit"), "post-commit validation failed; push blocked")
async def test_commit_push_validates_then_rejects_a_remote_changed_by_the_pre_push_hook(
    git_repo: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    remote = _feature_remote(git_repo, tmp_path)
    original, replacement = "https://github.com/fork-user/widgets.git", "https://github.com/other/widgets.git"
    for url in (original, replacement):
        git(git_repo, "config", "--add", f"url.{remote.resolve().as_uri()}.insteadOf", url)
    git(git_repo, "remote", "add", "origin", original)
    _hook(git_repo, "pre-push", f"git config remote.origin.url {shlex.quote(replacement)}\n")
    cycle = _cycle(git_repo, {"app.py"})
    (git_repo / "app.py").write_text("x = 1\n")
    tree = cycle.capture()
    stale = fm.ExecutionKey(session_id="session", argv=(sys.executable, "-c", "pass"), package=_FACTS, tree_key="old",
                            head_sha=cycle.base.stable_head)
    cycle.test_evidence = fm.TestPassed(key=stale, output_tree_key="old")
    reported: list[str] = []
    monkeypatch.setattr("daydream.ui.print_info", lambda _c, message, *_a: reported.append(message))
    item = fm.FixItem(id=1, item_uid="u", file="app.py", description="Set x")
    with bind_run_context(RunContext(InteractionPolicy(assume="yes"))), pytest.raises(cp.PushAttemptError) as caught:
        await cp.commit_push(cycle, tree, _recipe(), [item])
    message = git(git_repo, "log", "-1", "--format=%B")
    assert (reported, caught.value.receipt.pushed_repository,
            git(remote, "rev-parse", "refs/heads/feature") == caught.value.receipt.sha, message.splitlines()[:3],
            "Daydream-Run: run" in message,
            len(cp.commit_message([item.model_copy(update={"description": "W" * 200})], "r").splitlines()[0]) < 72,
            cp.commit_message([], "r").startswith("fix: apply automated review fixes\n")) == (
        ["Evidence reuse (pre-push): ran real validation (tree_key)"], "fork-user/widgets", True,
        ["fix: set x", "", "- app.py: Set x"], True, True, True)
@pytest.mark.parametrize("gate", ["declined-commit", "pre-push"])
async def test_commit_push_never_lands_or_pushes_on_a_red_validation_suite(
    git_repo: Path, tmp_path: Path, gate: str,
) -> None:
    remote = _feature_remote(git_repo, tmp_path)
    git(git_repo, "remote", "add", "origin", str(remote))
    _hook(git_repo, "pre-push", "exit 0\n")
    head = git(git_repo, "rev-parse", "HEAD")
    cycle = _cycle(git_repo, {"app.py"})
    (git_repo / "app.py").write_text("x = 1\n")
    with (bind_run_context(RunContext(InteractionPolicy(assume="no" if gate == "declined-commit" else "yes"))),
          pytest.raises(RuntimeError, match=f"{gate} validation failed")):
        await cp.commit_push(cycle, cycle.capture(), _recipe(sys.executable, "-c", "raise SystemExit(1)"),
                             [_item("u", "app.py")])
    assert git(remote, "for-each-ref") == ""
    assert (git(git_repo, "rev-parse", "HEAD") == head) == (gate == "declined-commit")

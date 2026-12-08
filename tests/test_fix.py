"""Contracts of the fix-loop package: test recipes and runs, footprint, confinement, heal, verify and commit."""

from __future__ import annotations

import json
import shlex
import stat
import sys
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from daydream.fix import commit_push as cp
from daydream.fix.confine import FixCycle, enforce_footprint, restore_generated
from daydream.fix.dispatch import group_items
from daydream.fix.footprint import AuthorizedFixFootprint, FixFootprintEvent
from daydream.fix.heal import Healer, classify_repair
from daydream.fix.models import (
    ExecutionKey,
    FixArtifact,
    FixResolved,
    FixUnresolved,
    PackageFacts,
    RepairAborted,
    RepairBudgetCut,
    RepairRecord,
    RepairTurnDone,
    ResolvedCommand,
    TestBlocked,
    TestFailed,
    TestPassed,
    TestRecipe,
    UnresolvedCommand,
)
from daydream.fix.testing import redact_test_output, resolve_command, resolve_recipe, run_suite
from daydream.fix.verify import CheckClaimUnavailable, verify_fixes
from daydream.git import worktree_state
from daydream.git.models import GitError
from daydream.git.repo import GitRepo
from daydream.repo_config import TestConfig
from daydream.repository_paths import InvalidRepositoryFilePath, git_observed_path_is_confined
from daydream.review_budget import ReasonCode, StopRecord
from daydream.run_context import InteractionPolicy, RunContext, bind_run_context
from tests.harness.git_helpers import commit, git, init_repo, work_context, write_and_stage

_FACTS = PackageFacts(runner=None, interpreter=None, config_digest="d" * 64)


def _recipe(*argv: str) -> TestRecipe:
    return TestRecipe(command=ResolvedCommand(argv=argv or (sys.executable, "-c", "pass"), source="cli"),
                      package=_FACTS, wall_s=30.0)


def _seed(repo: Path, files: dict[str, bytes]) -> None:
    for name, content in files.items():
        path = repo / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(content)
    git(repo, "add", ".")
    commit(repo, "seed")


def _cycle(repo: Path, reviewed: set[str], items: list[dict[str, Any]] | None = None) -> FixCycle:
    return FixCycle.open(work_context(repo, run_id="run"), "session", reviewed=reviewed, items=items or [])


# --- testing.py ---------------------------------------------------------------


def test_command_resolution_names_each_miss_and_cli_outranks_config(tmp_path: Path) -> None:
    """A configuration miss is a named, unrunnable command, never a failing suite."""
    reasons = {raw: resolve_command(raw, "config", cwd=tmp_path) for raw in
               (None, "   ", "'unclosed", "daydream-no-such-runner -x")}
    assert {raw: getattr(command, "reason", None) for raw, command in reasons.items()} == {
        None: "missing", "   ": "blank", "'unclosed": "malformed", "daydream-no-such-runner -x": "unavailable"}
    config = TestConfig(command="daydream-no-such-runner", required_suites=["unit"])
    cli = resolve_recipe(shlex.join([sys.executable, "-V"]), config, repo=tmp_path)
    assert cli.command == ResolvedCommand(argv=(sys.executable, "-V"), source="cli")
    assert cli.required_suites == ("unit",)
    configured = resolve_recipe(None, config, repo=tmp_path).command
    assert configured == UnresolvedCommand(reason="unavailable", source="config")
    assert "test execution is blocked" in configured.message
    # Unreadable package configuration voids the digest, so no run under it is reusable; undecodable
    # interpreter metadata is unknown, never a crash.
    (tmp_path / "uv.lock").mkdir()
    (tmp_path / ".python-version").write_bytes(b"\xff\xfe")
    package = resolve_recipe(None, config, repo=tmp_path).package
    assert (package.config_digest, package.interpreter) == (None, None)


async def test_run_suite_binds_each_outcome_to_its_tree_and_reuse_needs_complete_unchanged_evidence(
    git_repo: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Pass/fail carry the exact key and redacted output; changed trees, truncation and spawn errors never reuse."""
    monkeypatch.setenv("DAYDREAM_TEST_API_TOKEN", "sk-live-suite-secret-9f8e7d")
    keys = iter(["before", "before", "before", "after"])
    passed = await run_suite(git_repo, _recipe(), session_id="s", tree_key=lambda: next(keys))
    assert isinstance(passed, TestPassed)
    assert passed.reusable_key == passed.key
    assert (passed.key.session_id, passed.key.tree_key, passed.key.head_sha) == (
        "s", "before", GitRepo(git_repo).head_sha())
    changed = await run_suite(git_repo, _recipe(), session_id="s", tree_key=lambda: next(keys))
    assert isinstance(changed, TestPassed)
    assert changed.reusable_key is None
    flood = _recipe(sys.executable, "-c", "import sys; sys.stdout.write('x' * 600000)")
    truncated = await run_suite(git_repo, flood, session_id="s", tree_key=lambda: "t")
    assert isinstance(truncated, TestPassed)
    assert truncated.truncated
    assert truncated.reusable_key is None
    leak = "import os; print(os.environ['DAYDREAM_TEST_API_TOKEN']); raise SystemExit(3)"
    failed = await run_suite(git_repo, _recipe(sys.executable, "-c", leak), session_id="s", tree_key=lambda: "t")
    assert isinstance(failed, TestFailed)
    assert failed.outcome == "failed"
    assert "sk-live-suite-secret-9f8e7d" not in failed.output
    assert "[REDACTED" in failed.output
    assert "output" not in failed.model_dump()
    assert redact_test_output("REDACTED", env={"STUCK": "REDACTED"}) == "[REDACTION_FAILED]"

    async def refuse(*_args: object, **_kwargs: object) -> None:
        raise OSError("exec format error")

    monkeypatch.setattr("daydream.fix.testing.run_command", refuse)
    blocked = await run_suite(git_repo, _recipe(), session_id="s", tree_key=lambda: "t")
    assert blocked == TestBlocked(command=UnresolvedCommand(reason="spawn-failed", source="cli"), tree_key="t")


# --- footprint.py --------------------------------------------------------------


def test_footprint_authorizes_reviewed_primary_and_related_paths_only(git_repo: Path) -> None:
    """Retargets stay inside an item's paths, widening counts once, and unconfined input fails closed."""
    _seed(git_repo, {"a.py": b"a\n", "b.py": b"b\n", "c.py": b"c\n"})
    items: list[dict[str, Any]] = [{"item_uid": "item:a", "file": "a.py", "related_files": ["./b.py"]},
             {"item_uid": "item:c", "file": "c.py"}]
    footprint = AuthorizedFixFootprint.build(git_repo, {"base.txt"}, items)
    assert footprint.run_allowed_paths == {"base.txt", "a.py", "b.py", "c.py"}
    assert footprint.group_paths(items[:1]) == {"a.py", "b.py"}
    assert footprint.accept_retarget(git_repo, "item:a", "b.py", round_number=2) == "b.py"
    assert footprint.accept_retarget(git_repo, "item:a", "c.py", round_number=2) is None
    assert footprint.accept_retarget(git_repo, "item:a", "../escape.py", round_number=2) is None
    rejected = [(event.path, event.reason) for event in footprint.events if event.action == "rejected_retarget"]
    assert [path for path, _ in rejected] == ["c.py", "a.py"]
    event = FixFootprintEvent(action="approve_scope", path="./d.py", origin="scope_request", phase="test_heal",
                              reason="needed")
    footprint.widen(git_repo, event)
    footprint.widen(git_repo, event)
    assert (footprint.policy_revision, "d.py" in footprint.run_allowed_paths) == (2, True)
    assert [event.sequence for event in footprint.events] == list(range(1, len(footprint.events) + 1))
    with pytest.raises(InvalidRepositoryFilePath):
        AuthorizedFixFootprint.build(git_repo, {"/outside"}, [])
    with pytest.raises(InvalidRepositoryFilePath):
        AuthorizedFixFootprint.build(git_repo, set(), [{"item_uid": "x", "file": "a.py", "related_files": "b.py"}])


def test_footprint_keeps_git_observed_names_verbatim(git_repo: Path) -> None:
    """Control characters, globs and non-UTF-8 bytes in reviewed names are authorized as Git spells them."""
    for reviewed_path in ("odd\n$name[1].txt", "native-\udcff.py"):
        _seed(git_repo, {reviewed_path: b"before\n", "normal.py": b"before\n"})
        assert git_observed_path_is_confined(git_repo, reviewed_path)
        (git_repo / reviewed_path).write_bytes(b"reviewed\n")
        reviewed = set(GitRepo(git_repo).confined_changed_paths("HEAD"))
        assert reviewed == {reviewed_path}
        named = {"item_uid": "item:named", "file": reviewed_path}
        footprint = AuthorizedFixFootprint.build(git_repo, reviewed, [named])
        primary = next(event for event in footprint.events if event.item_uid == "item:named")
        assert (primary.path, primary.path_kind) == (reviewed_path, "git")
        assert json.loads(json.dumps(footprint.audit_payload("run", {})))["run_allowed_paths"] == [reviewed_path]
        git(git_repo, "checkout", "--", ".")


# --- confine.py ----------------------------------------------------------------


def test_enforce_footprint_restores_outside_edits_and_protected_untracked_state_exactly(git_repo: Path) -> None:
    """Out-of-scope edits and new residue go; pre-existing owner files come back byte- and mode-exact."""
    _seed(git_repo, {"allowed.txt": b"base\n", "outside.txt": b"outside base\n"})
    scratch = git_repo / "scratch.bin"
    scratch.write_bytes(b"\x00user-bytes\xff")
    scratch.chmod(0o640)
    link = git_repo / "scratch-link"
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

    assert enforce_footprint(cycle, phase="fix", round_number=1)
    assert (git_repo / "allowed.txt").read_bytes() == b"authorized\n"
    assert scratch.read_bytes() == b"\x00user-bytes\xff"
    assert stat.S_IMODE(scratch.stat().st_mode) == 0o640
    assert link.is_symlink()
    assert link.readlink() == Path("original-target")
    assert (git_repo / "outside.txt").read_bytes() == b"outside base\n"
    assert not residual.exists()
    recorded = {(event.action, event.path) for event in cycle.footprint.events}
    assert {("restore", "scratch.bin"), ("restore", "scratch-link"), ("restore", "outside.txt"),
            ("remove", "odd\n$(ignored).txt")} <= recorded
    assert cycle.capture().paths == {"allowed.txt"}
    assert not enforce_footprint(cycle, phase="fix", round_number=2)
    git(git_repo, "add", "scratch.bin")  # staging protected untracked bytes fails closed without deleting them
    with pytest.raises(GitError, match="outside the authorized run footprint"):
        enforce_footprint(cycle, phase="fix", round_number=3)
    assert scratch.read_bytes() == b"\x00user-bytes\xff"


def test_restore_generated_restores_existing_output_and_manifests_but_approves_new_output(git_repo: Path) -> None:
    """Edits to committed generated files and paired manifests are undone; new generated output is authorized."""
    originals = {"migrations/0001_init.sql": b"-- original\n", "src/client.py": b"# @generated\nA = 1\n",
                 "Cargo.lock": b"# lock\n", "Cargo.toml": b"[package]\n", "src/app.py": b"app = 1\n"}
    _seed(git_repo, originals)
    cycle = _cycle(git_repo, set(originals))
    for name in originals:
        (git_repo / name).write_bytes(b"REPAIR = True\n")
    (git_repo / "migrations/0002_new.sql").write_bytes(b"-- new migration\n")

    restored = restore_generated(cycle, phase="test_heal", round_number=None)
    assert restored == ["Cargo.lock", "Cargo.toml", "migrations/0001_init.sql", "src/client.py"]
    assert {name: (git_repo / name).read_bytes() for name in originals} == {
        **originals, "src/app.py": b"REPAIR = True\n"}
    assert "migrations/0002_new.sql" in cycle.footprint.run_allowed_paths
    assert cycle.footprint.policy_revision == 2


def test_symlink_substitution_after_authorization_is_never_read_restored_or_staged(
    git_repo: Path, tmp_path: Path,
) -> None:
    """A parent or leaf replaced by a symlink after authorization fails before any I/O through it."""
    _seed(git_repo, {"allowed.txt": b"base\n"})
    outside = tmp_path / "outside"
    outside.mkdir()
    (outside / "allowed.txt").write_bytes(b"outside")
    (git_repo / "nested").symlink_to(outside, target_is_directory=True)
    (git_repo / "allowed.txt").unlink()
    (git_repo / "allowed.txt").symlink_to("base.txt")
    for paths in ({"nested/allowed.txt"}, {"allowed.txt"}):
        with pytest.raises(GitError, match="not confined"):
            worktree_state.snapshot_worktree_paths(git_repo, frozenset(paths))
        with pytest.raises(GitError, match="not confined"):
            worktree_state.restore_worktree_paths_from_ref(git_repo, "HEAD", frozenset(paths))
        with pytest.raises(GitError, match="not confined"):
            GitRepo(git_repo).stage_paths([Path(next(iter(paths)))])
    assert (outside / "allowed.txt").read_bytes() == b"outside"


def _add_gitlink(repo: Path) -> Path:
    nested = repo / "dependency"
    init_repo(nested)
    _seed(nested, {"source.py": b"value = 1\n"})
    git(repo, "add", "dependency")
    commit(repo, "record dependency")
    return nested


def test_gitlinks_dirty_ones_are_untouchable_and_a_moved_pre_run_checkout_is_restored(git_repo: Path) -> None:
    """A dirty nested tree is never snapshotted or rolled back; a run-moved owner checkout comes back."""
    nested = _add_gitlink(git_repo)
    snapshot = worktree_state.WorktreeRollbackSnapshot(
        ref="HEAD", index=worktree_state.snapshot_index(git_repo),
        path_states=worktree_state.snapshot_worktree_paths(git_repo, ["dependency"]),
        untracked=worktree_state.snapshot_untracked_paths(git_repo))
    (nested / "source.py").write_bytes(b"owner dirty bytes\n")
    with pytest.raises(GitError, match="dirty gitlink"):
        worktree_state.snapshot_worktree_paths(git_repo, ["dependency"])
    write_and_stage(git_repo, "agent-staged.txt", b"agent index mutation\n")
    with pytest.raises(GitError, match="dirty gitlink"):
        worktree_state.restore_group_from_snapshot(git_repo, snapshot, ["dependency"])
    assert (nested / "source.py").read_bytes() == b"owner dirty bytes\n"
    assert worktree_state.snapshot_index(git_repo) == snapshot.index
    git(git_repo, "reset", "-q")
    (git_repo / "agent-staged.txt").unlink()

    git(nested, "checkout", "--", ".")
    indexed = git(nested, "rev-parse", "HEAD")
    _seed(nested, {"source.py": b"value = 2\n"})
    protected = git(nested, "rev-parse", "HEAD")
    cycle = _cycle(git_repo, set())
    git(nested, "checkout", "-q", "--detach", indexed)
    assert enforce_footprint(cycle, phase="terminal", round_number=None)
    assert git(nested, "rev-parse", "HEAD") == protected
    assert any(event.path == "dependency" and "gitlink" in event.reason for event in cycle.footprint.events)


# --- dispatch.py ---------------------------------------------------------------


def test_group_items_unions_overlapping_footprints_transitively_in_severity_order(git_repo: Path) -> None:
    """Items sharing any authorized path, directly or through a chain, are fixed by one writer."""
    _seed(git_repo, dict.fromkeys(("a.py", "b.py", "c.py", "d.py"), b"x\n"))
    items: list[dict[str, Any]] = [{"item_uid": "1", "file": "a.py"}, {"item_uid": "2", "file": "d.py"},
             {"item_uid": "3", "file": "c.py", "related_files": ["b.py"]},
             {"item_uid": "4", "file": "b.py", "related_files": ["a.py"]}]
    footprint = AuthorizedFixFootprint.build(git_repo, set(), items)
    groups = [[item["item_uid"] for item in group] for group in group_items(items, footprint)]
    assert groups == [["1", "3", "4"], ["2"]]


# --- heal.py -------------------------------------------------------------------


def _failed(output: str = "1 failed") -> TestFailed:
    key = ExecutionKey(session_id="s", argv=("pytest",), package=_FACTS, tree_key="t", head_sha="h")
    return TestFailed(key=key, output_tree_key="t", outcome="failed", output=output)


def _record() -> RepairRecord:
    return RepairRecord(turn=1, stop_code=None, backend="stub", model="m", elapsed_s=0.0, input_tree_key="t",
                        output_tree_key="t", changed_paths=("a.py",))


_DONE, _CUT = RepairTurnDone(record=_record()), RepairBudgetCut(record=_record())
_ABORTED = RepairAborted(record=_record(), reason="confinement failed: GitError")


@pytest.mark.parametrize(("policy", "script", "outcome"), [
    pytest.param(InteractionPolicy(assume="yes"), ([], ["fail", "fail"], [_DONE]), "failed", id="yes-one-repair"),
    pytest.param(InteractionPolicy(), (["2", "2"], ["fail", "fail"], [_CUT, _CUT]), "failed",
                 id="second-budget-cut-aborts"),
    pytest.param(InteractionPolicy(), (["2"], ["fail", "pass"], [_CUT]), "passed", id="budget-cut-rerun"),
    pytest.param(InteractionPolicy(), (["2"], ["fail"], [_ABORTED]), "failed", id="aborted-turn-never-reruns"),
    pytest.param(InteractionPolicy(), (["2", "3"], ["fail", "fail"], [_DONE]), "failed", id="no-ignore-after-repair"),
    pytest.param(InteractionPolicy(), (["3"], ["fail"], []), "ignored", id="unrepaired-ignore"),
    pytest.param(InteractionPolicy(assume="yes"), ([], ["env"], []), "failed", id="environmental-skips-repair"),
    pytest.param(InteractionPolicy(assume="yes"), ([], ["blocked"], []), "blocked", id="blocked"),
])
async def test_heal_loop_bounds_repairs_and_only_passes_on_a_green_suite(
    git_repo: Path, monkeypatch: pytest.MonkeyPatch, policy: InteractionPolicy,
    script: tuple[list[str], list[str], list[Any]], outcome: str,
) -> None:
    """``--yes`` repairs once, a budget cut earns one rerun, and a repaired tree never proceeds on ignore."""
    results = {"fail": _failed(), "env": _failed("ECONNREFUSED"),
               "pass": TestPassed(key=_failed().key, output_tree_key="t"),
               "blocked": TestBlocked(command=UnresolvedCommand(reason="missing", source="config"), tree_key="t")}
    answers, runs, turns = script
    repairs = len(turns)
    scripted, replies, scripted_turns = iter(runs), iter(answers), iter(turns)

    async def suite(*_args: object, **_kwargs: object) -> object:
        return results[next(scripted)]

    async def repair(_self: Healer, _run: TestFailed) -> object:
        return next(scripted_turns)

    monkeypatch.setattr("daydream.fix.heal.run_suite", suite)
    monkeypatch.setattr(Healer, "repair", repair)
    monkeypatch.setattr("daydream.run_context._prompt_user", lambda *_args: next(replies))
    cycle: Any = SimpleNamespace(work=SimpleNamespace(repo=git_repo), session_id="s", tree_key=lambda: "t")
    backend: Any = object()
    handoff = FixArtifact.HANDOFF.at(git_repo.parent / "deep")
    with bind_run_context(RunContext(policy)):
        result = await Healer(cycle=cycle, recipe=_recipe(), backend=backend, items=[], handoff=handoff).run()
    assert (result.outcome, len(result.repairs), len(result.runs)) == (outcome, repairs, len(runs))
    assert next(scripted, None) is None
    assert next(scripted_turns, None) is None
    assert handoff.exists() == (outcome == "failed")
    if outcome == "failed":
        text = handoff.read_text()
        assert "the heal loop aborted" in text
        assert text.count("changed a.py") == repairs


def test_repair_classification_lets_only_budget_cuts_continue() -> None:
    """The host, not the model, decides: confinement failures and non-budget stops abort."""
    record = _record()
    assert isinstance(classify_repair(record, None, None), RepairTurnDone)
    for code in (ReasonCode.HOST_WALL_BUDGET_EXHAUSTION, ReasonCode.HOST_TOOL_BUDGET_EXHAUSTION):
        assert isinstance(classify_repair(record, StopRecord(code=code, owner="test-repair"), None), RepairBudgetCut)
    other = next(code for code in ReasonCode if code not in {
        ReasonCode.HOST_WALL_BUDGET_EXHAUSTION, ReasonCode.HOST_TOOL_BUDGET_EXHAUSTION})
    assert isinstance(classify_repair(record, StopRecord(code=other, owner="test-repair"), None), RepairAborted)
    aborted = classify_repair(record, None, "GitError: restore failed")
    assert isinstance(aborted, RepairAborted)
    assert "confinement failed" in aborted.reason


# --- verify.py -----------------------------------------------------------------


async def test_fix_verdicts_default_to_unresolved_and_check_claims_need_declared_host_evidence(
    git_repo: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Omitted or malformed verdicts stay actionable; a refuted check-only regression is not a regression."""
    claim = {"path": None, "reason": "r", "check_command": None, "check_kind": None, "check_only": False}
    replies = iter([
        {"verdicts": [{**claim, "issue_id": 1, "verdict": "resolved"}, {"issue_id": 2, "verdict": "bogus"},
                      {**claim, "issue_id": 3, "verdict": "regressed", "path": "a.py", "check_only": True}]},
        {"verdicts": [{**claim, "issue_id": 1, "verdict": "regressed", "check_command": "rm -rf ."}]},
    ])

    async def ask(*_args: object) -> object:
        return next(replies)

    monkeypatch.setattr("daydream.fix.verify._ask", ask)
    items = [{"id": number, "file": "a.py", "description": f"d{number}"} for number in (1, 2, 3)]
    backend: Any = object()
    verdicts = await verify_fixes(backend, git_repo, items, patch="", pass_number=1, recipe=_recipe())
    assert [type(verdict) for verdict in verdicts] == [FixResolved, FixUnresolved, FixUnresolved]
    assert verdicts[1].reason == "no verifier verdict"
    refuted = verdicts[2]
    assert isinstance(refuted, FixUnresolved)
    assert refuted.check_evidence is not None
    assert refuted.check_evidence["status"] == "passed"
    assert "Unsupported regression claim" in refuted.reason
    with pytest.raises(CheckClaimUnavailable, match="not repository-declared"):
        await verify_fixes(backend, git_repo, items[:1], patch="", pass_number=2, recipe=_recipe())


# --- commit_push.py --------------------------------------------------------------


@pytest.mark.parametrize("hook", [
    pytest.param("printf 'hook edit\\n' >> app.py\n", id="worktree-edit"),
    pytest.param("printf 'x\\n' > extra.txt\ngit add extra.txt\n", id="staged-leftover"),
])
async def test_tree_guard_blocks_push_when_a_commit_hook_disturbs_the_validated_tree(git_repo: Path, hook: str) -> None:
    """Only the staged retained tree may land: any hook-made change after commit blocks the push."""
    _seed(git_repo, {"app.py": b"before\n"})
    cycle = _cycle(git_repo, {"app.py"})
    (git_repo / "app.py").write_text("after\n")
    tree = cycle.capture()
    (git_repo / "app.py").write_text("drift\n")
    with pytest.raises(GitError, match="Worktree changed after retained-tree verification"):
        cp.TreeGuard.stage(cycle, tree)
    (git_repo / "app.py").write_text("after\n")
    guard = cp.TreeGuard.stage(cycle, tree)
    hook_path = git_repo / ".git" / "hooks" / "post-commit"
    hook_path.write_text(f"#!/bin/sh\nset -eu\n{hook}")
    hook_path.chmod(0o755)
    GitRepo(git_repo).commit_staged(cp.commit_message([{"file": "app.py", "description": "Fix it"}], "run-1"))
    assert git(git_repo, "diff-tree", "--no-commit-id", "--name-only", "-r", "HEAD") == "app.py"
    with pytest.raises(GitError, match="post-commit validation failed; push blocked"):
        guard.verify("post-commit")


async def test_commit_push_validates_then_rejects_a_remote_changed_by_the_pre_push_hook(
    git_repo: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Stale evidence reruns the suite, the user's hook runs, and a moved remote fails with the attempted receipt."""
    remote = tmp_path / "remote.git"
    git(tmp_path, "init", "--bare", "-q", str(remote))
    git(git_repo, "checkout", "-q", "-b", "feature")
    original, replacement = "https://github.com/fork-user/widgets.git", "https://github.com/other/widgets.git"
    for url in (original, replacement):
        git(git_repo, "config", "--add", f"url.{remote.resolve().as_uri()}.insteadOf", url)
    git(git_repo, "remote", "add", "origin", original)
    hook = git_repo / ".git" / "hooks" / "pre-push"
    hook.write_text(f"#!/bin/sh\ngit config remote.origin.url {shlex.quote(replacement)}\n")
    hook.chmod(0o755)
    cycle = _cycle(git_repo, {"app.py"})
    (git_repo / "app.py").write_text("x = 1\n")
    tree = cycle.capture()
    stale = ExecutionKey(session_id="session", argv=(sys.executable, "-c", "pass"), package=_FACTS, tree_key="old",
                         head_sha=cycle.base.stable_head)
    cycle.test_evidence = TestPassed(key=stale, output_tree_key="old")
    reported: list[str] = []
    monkeypatch.setattr("daydream.ui.print_info", lambda _console, message, *_a: reported.append(message))
    with bind_run_context(RunContext(InteractionPolicy(assume="yes"))), pytest.raises(cp.PushAttemptError) as caught:
        await cp.commit_push(cycle, tree, _recipe(), [{"file": "app.py", "description": "Set x"}])
    assert "Evidence reuse (pre-push): ran real validation (tree_key)" in reported
    assert caught.value.receipt.pushed_repository == "fork-user/widgets"
    assert git(remote, "rev-parse", "refs/heads/feature") == caught.value.receipt.sha
    message = git(git_repo, "log", "-1", "--format=%B")
    subject = message.splitlines()[0]
    assert subject == "fix: set x"
    assert "Daydream-Run: run" in message
    assert "Daydream-Version: " in message
    long_subject = cp.commit_message([{"file": "a", "description": "W" * 200}], "r").splitlines()[0]
    assert len(long_subject) < 72


@pytest.mark.parametrize("gate", ["declined-commit", "pre-push"])
async def test_commit_push_never_lands_or_pushes_on_a_red_validation_suite(
    git_repo: Path, tmp_path: Path, gate: str,
) -> None:
    """Without matching green evidence the suite reruns; red stops a declined commit and blocks the push."""
    remote = tmp_path / "remote.git"
    git(tmp_path, "init", "--bare", "-q", str(remote))
    git(git_repo, "checkout", "-q", "-b", "feature")
    git(git_repo, "remote", "add", "origin", str(remote))
    hook = git_repo / ".git" / "hooks" / "pre-push"
    hook.write_text("#!/bin/sh\nexit 0\n")
    hook.chmod(0o755)
    head = git(git_repo, "rev-parse", "HEAD")
    cycle = _cycle(git_repo, {"app.py"})
    (git_repo / "app.py").write_text("x = 1\n")
    red = _recipe(sys.executable, "-c", "raise SystemExit(1)")
    assume = "no" if gate == "declined-commit" else "yes"
    with (bind_run_context(RunContext(InteractionPolicy(assume=assume))),
          pytest.raises(RuntimeError, match=f"{gate} validation failed")):
        await cp.commit_push(cycle, cycle.capture(), red, [{"file": "app.py", "description": "Set x"}])
    assert git(remote, "for-each-ref") == ""
    assert (git(git_repo, "rev-parse", "HEAD") == head) == (gate == "declined-commit")

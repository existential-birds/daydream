"""Shared helpers for focused deep-orchestrator test modules."""

from __future__ import annotations

import json
from collections.abc import Iterator
from dataclasses import replace
from pathlib import Path
from typing import TYPE_CHECKING, Any

import pytest

from daydream.deep.fix_state import FixCycleState, capture_retained_tree
from daydream.deep.review_state import TerminalReview
from daydream.fix_footprint import AuthorizedFixFootprint
from daydream.git import worktree_state
from daydream.git.repo import GitRepo
from daydream.run_session import GitHubTarget
from daydream.run_spec import FixLoopMode
from tests.harness.git_helpers import (
    commit as _commit,
    git as _git,
    init_repo as _init_repo,
    work_context,
)
from tests.harness.specs import make_deep_run, make_session, make_spec
from tests.test_deep_orchestrator import (
    _merge_item,
)

if TYPE_CHECKING:
    from daydream.deep.review_state import DeepRun


def _capture_warnings(monkeypatch: pytest.MonkeyPatch, module_attr: str) -> list[str]:
    """Route ``module_attr``'s ``print_warning`` into a list and return it."""
    warnings: list[str] = []
    monkeypatch.setattr(module_attr, lambda console, msg, *a, **k: warnings.append(msg))
    return warnings


def _iter_run_payloads(run_root: Path, traj: Path) -> Iterator[dict[str, Any]]:
    """Yield every parsed JSON object under *run_root* plus the *traj* file.

    Non-dict or unparseable files are skipped.
    """
    for tf in list(run_root.rglob("*.json")) + ([traj] if traj.exists() else []):
        try:
            payload = json.loads(tf.read_text())
        except (json.JSONDecodeError, OSError):
            continue
        if isinstance(payload, dict):
            yield payload


def _scan_trajectory_extra(run_root: Path, traj: Path, key: str, *, phase: str | None = None) -> list[str]:
    """Collect truthy extra values from main and fork trajectories, optionally filtering phase."""
    values: list[str] = []
    for payload in _iter_run_payloads(run_root, traj):
        for step in payload.get("steps", []):
            extra = step.get("extra") or {}
            if phase is not None and extra.get("daydream_phase") != phase:
                continue
            value = extra.get(key)
            if value:
                values.append(value)
    return values


def _scan_phase_events(run_root: Path, traj: Path, event: str) -> list[dict[str, Any]]:
    """Collect ``extra['phase_events']`` entries of a given ``event`` across all run JSONs.

    The group-budget marker lives in ``Trajectory.extra['phase_events']`` (not
    step ``extra``), and the fix work runs in a forked sibling trajectory, so scan
    every ``*.json`` beneath ``run_root`` plus the top-level ``traj``.
    """
    found: list[dict[str, Any]] = []
    for payload in _iter_run_payloads(run_root, traj):
        for ev in (payload.get("extra") or {}).get("phase_events", []):
            if isinstance(ev, dict) and ev.get("event") == event:
                found.append(ev)
    return found


def _direct_fix_context(repo: Path, items: list[dict[str, Any]], *, changed_files: set[str]) -> DeepRun:
    """Build the smallest standalone real-Git deep run for fix-boundary unit tests."""
    session = make_session(work_context(repo, run_id="session-current"), spec=make_spec(repo, FixLoopMode()))
    run = make_deep_run(session, changed_files=tuple(sorted(changed_files)))
    run.review.terminal = TerminalReview(result={}, items=items)
    return run


def _direct_fix_state(ctx: DeepRun, items: list[dict[str, Any]], reviewed: set[str]) -> FixCycleState:
    repo = ctx.session.work.repo
    footprint = AuthorizedFixFootprint.build(repo, reviewed, items)
    state = FixCycleState(session_id="session-current", stable_ref=GitRepo(repo).head_sha(),
        stable_head=GitRepo(repo).head_sha(), initial_index=worktree_state.snapshot_index(repo),
        preexisting_untracked=worktree_state.snapshot_untracked_paths(repo, include_runtime_artifacts=False),
        preexisting_gitlinks=worktree_state.snapshot_worktree_gitlinks(repo), footprint=footprint,
    )
    ctx.fix.cycle_state = state
    ctx.fix.items = items
    return state


def _base_repo(tmp_path: Path, name: str) -> Path:
    """Init ``tmp_path/name`` with a single committed ``a.py`` base file."""
    repo = tmp_path / name
    _init_repo(repo)
    (repo / "a.py").write_text("A = 1\n")
    _git(repo, "add", "a.py")
    _commit(repo, "base")
    return repo


def _remote_identity_context(
    tmp_path: Path, fake_gh: Any, *, head_repository: str | None, configured_repository: str = "base-user/project",
    base_ref: str = "main", configured_pr: int = 7,
) -> tuple[Any, str]:

    repo = _base_repo(tmp_path, "remote-identity")
    _git(repo, "checkout", "-b", "feature")
    (repo / "a.py").write_text("A = 2\n")
    _git(repo, "add", "a.py")
    _commit(repo, "feature")
    sha = GitRepo(repo).head_sha()
    head_row = None
    head_owner = None
    if head_repository is not None:
        owner, name = head_repository.split("/", 1)
        head_row = {"name": name, "nameWithOwner": head_repository}
        head_owner = {"login": owner}
    fake_gh.set_response("repo-view", value="base-user/project")
    fake_gh.serve_pr_view({
            "number": 7, "title": "Fix", "body": "", "state": "OPEN", "headRefName": "feature", "baseRefName": base_ref,
            "headRefOid": sha, "url": "https://github.com/base-user/project/pull/7", "headRepository": head_row,
            "headRepositoryOwner": head_owner,
        }
    )
    ctx = _direct_fix_context(repo, [], changed_files=set())
    ctx.session = replace(ctx.session, target=GitHubTarget(repo=configured_repository, pr_number=configured_pr))
    return ctx, sha


def _finalization_fixture(tmp_path: Path) -> tuple[Any, Any, Any]:
    repo = _base_repo(tmp_path, "finalization")
    items = [{**_merge_item(1, "a.py", "high"), "item_uid": "item:a", "related_files": []}]
    ctx = _direct_fix_context(repo, items, changed_files={"a.py"})
    state = _direct_fix_state(ctx, items, {"a.py"})
    (repo / "a.py").write_text("A = 2\n")
    snapshot = capture_retained_tree(ctx.session.work, state)
    return ctx, state, snapshot

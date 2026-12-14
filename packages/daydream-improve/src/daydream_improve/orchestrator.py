"""The ``daydream improve`` command, its two flow modes, and the run: recon → audit → vet → select → plans.

``run_improve`` binds the run to an independent audit snapshot, proves every model phase's backend is
confined to it (Claude's deny-by-default snapshot-root guard, no Bash), then calls the steps in order.
A step returns ``Stop`` to end the run; step exceptions propagate unchanged.
"""

from __future__ import annotations

import argparse
import logging
import tempfile
from contextlib import asynccontextmanager
from dataclasses import dataclass, replace
from pathlib import Path
from typing import TYPE_CHECKING, ClassVar

from daydream.agent import console
from daydream.artifacts.session import artifact_dir_for
from daydream.backends import AuditIsolationError
from daydream.commands import review
from daydream.config import DEFAULT_CLAUDE_MODEL, DEFAULT_CODEX_MODEL
from daydream.evidence.models import DaydreamRunFlow
from daydream.evidence.recorder import current_session_id
from daydream.git.models import GitError, SnapshotPreparationError
from daydream.git.repo import GitRepo
from daydream.git.worktree_state import IndependentSnapshot, writable_copy
from daydream.observability.spans import step_scope
from daydream.run_artifacts import open_recorder
from daydream.run_session import Stop
from daydream.run_spec import FlowMode, PhaseTable, RunSpec
from daydream.ui import print_error, print_info, print_success
from daydream.workspace import AuditWorkspace
from daydream_improve.audit import step_audit, step_vet
from daydream_improve.models import EFFORT_TIERS
from daydream_improve.plans import load_index, save_index, step_select, step_write_plans
from daydream_improve.publish import step_publish
from daydream_improve.recon import step_recon
from daydream_improve.report import render_report
from daydream_improve.state import ImproveState

if TYPE_CHECKING:
    from collections.abc import AsyncIterator, Awaitable, Callable

    from daydream.repo_config import RepoConfig
    from daydream.run_artifacts import RunArtifacts
    from daydream.run_session import RunSession

_logger = logging.getLogger(__name__)
MODEL_PHASES = ("recon", "audit", "vet", "plan_write")
# Plan authoring uses max effort because later executors depend on the plan alone.
_EFFORT: PhaseTable = {backend: {"recon": "low", "audit": "high", "vet": "xhigh", "plan_write": "max"}
                       for backend in ("claude", "codex", "pi")}
_MODELS: PhaseTable = {
    "claude": {"recon": "claude-sonnet-5-5", "audit": "claude-sonnet-5-5", "vet": DEFAULT_CLAUDE_MODEL,
               "plan_write": DEFAULT_CLAUDE_MODEL},
    "codex": dict.fromkeys(MODEL_PHASES, DEFAULT_CODEX_MODEL),
}


class _ImproveMode(FlowMode):
    flow: ClassVar[str] = DaydreamRunFlow.IMPROVE.value
    allow_unborn: ClassVar[bool] = True
    models_in_snapshot: ClassVar[bool] = True
    model_defaults: ClassVar[PhaseTable] = _MODELS
    effort_defaults: ClassVar[PhaseTable] = _EFFORT

    def posts_to_github(self, repo: RepoConfig) -> bool:
        return repo.improve.github.publish_issues

    async def run(self, session: RunSession, run_artifacts: RunArtifacts) -> int:
        assert isinstance(self, ImproveAuditMode | ImprovePlanMode)
        return await run_improve(session, self, run_artifacts)


@dataclass(frozen=True)
class ImproveAuditMode(_ImproveMode):
    """``daydream improve``: audit the repository (or the branch, with ``focus="branch"``)."""

    effort: str = "standard"
    focus: str | None = None
    scope: str | None = None


@dataclass(frozen=True)
class ImprovePlanMode(_ImproveMode):
    """``daydream improve plan DESCRIPTION``: investigate one requested change and plan it."""

    description: str
    effort: str = "standard"
    scope: str | None = None


def preflight_audit_isolation(session: RunSession) -> None:
    """Prove every model phase's backend is bound to the audit snapshot before any model call."""
    audit = session.audit_workspace
    if audit is None:
        raise AuditIsolationError(session.models.backend("recon"), "wrong_root", phase="recon")
    expected = audit.repo.resolve(strict=True)
    for phase in MODEL_PHASES:
        try:
            bound = session.backend_for(phase).capabilities.audit_root
        except AuditIsolationError as exc:
            raise AuditIsolationError(exc.backend_name, exc.reason, phase=phase) from exc
        if bound is None:
            raise AuditIsolationError(session.models.backend(phase), "missing_capability", phase=phase)
        try:
            confined = bound.resolve(strict=True) == expected
        except (OSError, RuntimeError, ValueError):
            confined = False
        if not confined:
            raise AuditIsolationError(session.models.backend(phase), "wrong_root", phase=phase)


async def step_report(state: ImproveState) -> Stop | None:
    """Persist the plan index (rejections included) and the operator report; surface the exit code."""
    save_index(state)
    (state.improve_dir / "report.md").write_text(render_report(state, run_id=current_session_id()), encoding="utf-8")
    if state.exit_code:
        print_error(console, "Improve planning or issue publishing failed",
                    "see .daydream/improve/report.md and plan-write-diagnostics.json")
        return Stop(state.exit_code)
    print_success(console, "Description plan complete." if state.description is not None else
                  f"Improve audit complete: {len(state.recon.services)} services, {len(state.recon.stacks)} stacks, "
                  f"{len(state.result.findings)} vetted findings.")
    return None


type _Step = Callable[[ImproveState], Awaitable[Stop | None]]
_AUDIT_STEPS: tuple[tuple[str, _Step], ...] = (("recon", step_recon), ("audit", step_audit), ("vet", step_vet),
                                              ("select-plans", step_select))
_CLOSING_STEPS: tuple[tuple[str, _Step], ...] = (("write-plans", step_write_plans), ("publish-improve-issues",
                                                step_publish), ("improve-report", step_report))
_STEP_PHASES = {"write-plans": "plan_write", "publish-improve-issues": "recon", "improve-report": "recon"}


async def _run_steps(state: ImproveState, steps: tuple[tuple[str, _Step], ...]) -> int:
    for name, step in steps:
        phase = _STEP_PHASES.get(name, name)
        with step_scope(name, phase=phase) as observed:
            signal = await step(state)
            observed.finish(signal.exit_code if isinstance(signal, Stop) else 0)
        if signal is not None:
            return signal.exit_code
    return 0


def _isolated(state: ImproveState) -> bool:
    """Run the audit-isolation preflight, reporting a refused backend."""
    try:
        preflight_audit_isolation(state.session)
    except AuditIsolationError as exc:
        print_error(console, "Improve Audit Isolation",
                    f"Phase {exc.phase or 'unknown'!r} selected backend {exc.backend_name!r}, which cannot "
                    f"provide strict audit isolation ({exc.reason}). Use backend 'claude' for every improve "
                    "model phase.")
        return False
    return True


@asynccontextmanager
async def open_audit_workspace(
    source: Path, *, run_id: str, branch_base_ref: str | None = None, expected_head_sha: str | None = None,
) -> AsyncIterator[AuditWorkspace]:
    """Open an outside-source snapshot of tracked state with independent objects, index and refs.

    This isolates Git storage, not host filesystem access: the backend enforces the tool-root
    boundary. ``branch_base_ref`` and ``expected_head_sha`` come together; the source's
    remote-preferred diff base is resolved before cloning and both commits are attested in the
    clone. The temporary directory is removed on every exit; a cleanup failure surfaces only
    when no primary error is active, otherwise it is logged.
    """
    if (branch_base_ref is None) != (expected_head_sha is None):
        raise SnapshotPreparationError("audit snapshot branch-base inputs must be paired")
    source = source.resolve(strict=True)
    GitRepo(source).assert_is_worktree()
    temporary = tempfile.TemporaryDirectory(prefix=f"daydream-audit-{run_id}-")
    try:
        base_sha = None if branch_base_ref is None or expected_head_sha is None else _source_branch_base(
            GitRepo(source), branch_base_ref, expected_head_sha)
        snapshot = _outside_snapshot(source, Path(temporary.name).resolve())
        if base_sha is not None and expected_head_sha is not None:
            _attest_snapshot(GitRepo(snapshot.repo), base_sha, expected_head_sha)
        yield AuditWorkspace(repo=snapshot.repo, outward_symlinks=snapshot.outward_symlinks, branch_base_sha=base_sha)
    except BaseException:
        _cleanup(temporary, primary=True)
        raise
    _cleanup(temporary, primary=False)


def _cleanup(temporary: tempfile.TemporaryDirectory[str], *, primary: bool) -> None:
    try:
        temporary.cleanup()
    except Exception as exc:
        if not primary:
            raise GitError(f"audit snapshot cleanup failed: {type(exc).__name__}") from exc
        _logger.warning("audit snapshot cleanup failed during primary error: %s", type(exc).__name__)


def _outside_snapshot(source: Path, root: Path) -> IndependentSnapshot:
    if source.is_relative_to(root) or root.is_relative_to(source):
        raise SnapshotPreparationError("audit temporary directory must be outside source")
    return writable_copy(source, root / "repo", include_untracked=False)


def _source_branch_base(git: GitRepo, base_ref: str, expected_head: str) -> str:
    try:
        base = git.resolve_diff_merge_base(base_ref, expected_head) if git.head_sha() == expected_head else None
    except GitError as exc:
        raise SnapshotPreparationError("cannot resolve branch-focus diff merge-base") from exc
    if base is None:
        raise SnapshotPreparationError("source HEAD changed after workspace resolution")
    return base


def _attest_snapshot(git: GitRepo, base_sha: str, expected_head: str) -> None:
    try:
        head_matches = git.head_sha() == expected_head
        present = git.sha(base_sha) is not None
        ancestor = present and git.is_ancestor(base_sha, expected_head)
    except GitError as exc:
        raise SnapshotPreparationError("cannot verify branch-focus commits in audit snapshot") from exc
    if not head_matches:
        raise SnapshotPreparationError("audit snapshot HEAD does not match the recorded source HEAD")
    if not present:
        raise SnapshotPreparationError("branch-focus diff base object is missing from audit snapshot")
    if not ancestor:
        raise SnapshotPreparationError("branch-focus diff base is not an ancestor of audit snapshot HEAD")


async def run_improve(session: RunSession, mode: ImproveAuditMode | ImprovePlanMode,
                      run_artifacts: RunArtifacts) -> int:
    """Audit the repository, or plan one described change, inside an independent snapshot."""
    auditing = isinstance(mode, ImproveAuditMode)
    focus, description = (mode.focus, None) if isinstance(mode, ImproveAuditMode) else (None, mode.description)
    work, branch = session.work, focus == "branch"
    if work.is_unborn and (branch or not auditing):
        print_error(console, "Unborn Improve Unsupported", "--focus branch and improve plan need a commit anchor; "
                                                           "create the initial commit first.")
        return 1
    directory = artifact_dir_for(work.repo, session=run_artifacts.session, allow_standalone=False) / "improve"
    directory.mkdir(parents=True, exist_ok=True)
    base = work.base_branch if branch else None
    # The standalone snapshot gives Improve independent Git storage; the root-bound backend
    # capability is the separate filesystem-tool boundary. Neither is an OS sandbox.
    async with open_recorder(session, run_artifacts, DaydreamRunFlow.IMPROVE), open_audit_workspace(
        work.repo, run_id=work.run_id, branch_base_ref=base, expected_head_sha=work.head_sha if base else None,
    ) as audit:
        state = ImproveState(session=replace(session, audit_workspace=audit), improve_dir=directory,
                             tier=EFFORT_TIERS[mode.effort], effort=mode.effort, scope=mode.scope, focus=focus,
                             description=description)
        state.result.index = load_index(state.plans_dir)
        if not _isolated(state):
            return 1
        publishing = "enabled" if state.publish_issues else "disabled"
        for line in (f"Target directory: {work.repo}", f"Effort: {mode.effort}", f"Focus: {state.focus or 'all'}",
                     f"GitHub issue publishing: {publishing}", f"Model: {state.session.backend_for('recon').model}",
                     f"GitHub identity: {session.target.identity}"):
            print_info(console, line)
        steps = _AUDIT_STEPS if auditing else _AUDIT_STEPS[:1]
        return await _run_steps(state, (*steps, *_CLOSING_STEPS))


def _parser(*, plan: bool, full_help: bool = False) -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="daydream improve" + (" plan" if plan else ""), description=(
        "Investigate one requested change and write its implementation plan." if plan
        else "Audit a repository and write prioritized advisory artifacts."))
    review.add_help_all(parser, lambda: _parser(plan=plan, full_help=True))
    if plan:
        parser.add_argument("description", metavar="DESCRIPTION", help="Change to investigate and plan")
    parser.add_argument("target", metavar="TARGET", help="Repository to audit")
    parser.add_argument("--effort", choices=sorted(EFFORT_TIERS), default="standard", help=(
        "Audit breadth: quick = correctness/security/tests/tech-debt, serial, HIGH-confidence findings capped near "
        "six; standard (default) = all eight categories in parallel; deep = all eight searched very thoroughly, "
        "including labeled LOW-confidence investigate items. Model and reasoning effort stay per-phase "
        "(see [tool.daydream.phases.<phase>])"))
    if not plan:
        parser.add_argument("--focus", choices=["security", "performance", "tests", "branch"],
                            help="Narrow the audit: a single category, or 'branch' for the diff against the base")
    parser.add_argument("--scope", metavar="SERVICE_OR_GLOB", help=(
        "Restrict the audit to one service, a glob over service roots, or a named group from "
        "[tool.daydream.improve.service_groups]"))
    review.add_shared_arguments(parser, full_help=full_help)
    return parser


def command(argv: list[str]) -> RunSpec:
    """The ``daydream.commands`` entry point: parse ``improve [plan DESCRIPTION] TARGET`` into a run request."""
    plan = bool(argv) and argv[0] == "plan"
    parser = _parser(plan=plan)
    args = parser.parse_args(argv[1:] if plan else argv)
    mode = ImprovePlanMode(description=args.description, effort=args.effort, scope=args.scope) if plan \
        else ImproveAuditMode(effort=args.effort, focus=args.focus, scope=args.scope)
    return review.spec_from_args(parser, args, mode)

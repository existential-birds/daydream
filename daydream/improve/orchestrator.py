"""Typed Improve orchestrator: recon, audit, vet, selection, planning, publication, report.

``run_improve`` binds the run to an independent audit snapshot, proves every model
phase's backend is confined to it, then calls the steps in order. A step returns
``Stop`` to end the run; step exceptions propagate unchanged.
"""

from __future__ import annotations

from collections.abc import Awaitable, Callable
from dataclasses import replace
from pathlib import Path
from typing import TYPE_CHECKING, assert_never

from daydream.agent import console
from daydream.backends import AUDIT_ROOT_ISOLATION, AuditIsolationError, AuditIsolationReason
from daydream.config import EFFORT_TIERS
from daydream.improve.artifacts import improve_dir
from daydream.improve.audit import _step_audit, _step_vet
from daydream.improve.issue_publication import _step_publish_issues
from daydream.improve.planning import _step_select, _step_write_plans
from daydream.improve.recon import _step_recon
from daydream.improve.reporting import _step_report
from daydream.improve.state import ImproveRun
from daydream.observability.spans import step_scope
from daydream.run_artifacts import _open_recorder
from daydream.run_session import Stop
from daydream.run_spec import ImproveAuditMode, ImproveMode, ImprovePlanMode
from daydream.trajectory import DaydreamRunFlow
from daydream.ui import print_error, print_info
from daydream.workspace import open_audit_workspace

if TYPE_CHECKING:
    from daydream.backends import Backend
    from daydream.run_artifacts import _RunArtifacts
    from daydream.run_session import RunSession

type _Step = Callable[[ImproveRun], Awaitable[Stop | None]]
# (span name, step, span phase key when it differs from the name)
type _NamedStep = tuple[str, _Step, str | None]

_MODEL_PHASES: tuple[str, ...] = ("recon", "audit", "vet", "plan_write")

_RECON_STEP: _NamedStep = ("recon", _step_recon, None)
_AUDIT_STEPS: tuple[_NamedStep, ...] = (
    ("audit", _step_audit, None),
    ("vet", _step_vet, None),
    ("select-plans", _step_select, None),
)
_CLOSING_STEPS: tuple[_NamedStep, ...] = (
    ("write-plans", _step_write_plans, "plan_write"),
    ("publish-improve-issues", _step_publish_issues, "recon"),
    ("improve-report", _step_report, "recon"),
)


def _unborn_refusal(mode: ImproveMode) -> str | None:
    """Explain why a commit-anchored mode cannot run on an unborn checkout."""
    match mode:
        case ImproveAuditMode(focus="branch"):
            return ("--focus branch requires a commit anchor; create the initial commit "
                    "or run improve without branch focus.")
        case ImproveAuditMode():
            return None
        case ImprovePlanMode():
            return "improve plan requires a planned-at commit; create the initial commit before requesting a plan."
        case unreachable:
            assert_never(unreachable)


def _isolation_gap(backend: Backend, expected_root: Path) -> AuditIsolationReason | None:
    """Name how a backend fails to confine its tools to the audit root, if it does."""
    marker = object()
    capability = getattr(backend, "audit_root_isolation", marker)
    if capability is marker:
        return "missing_capability"
    if capability != AUDIT_ROOT_ISOLATION:
        return "wrong_capability"
    bound_root = getattr(backend, "audit_root", None)
    try:
        resolved = bound_root.resolve(strict=True) if isinstance(bound_root, Path) else None
    except (OSError, RuntimeError, ValueError):
        resolved = None
    return None if resolved == expected_root else "wrong_root"


def preflight_audit_isolation(session: RunSession) -> None:
    """Prove every Improve model phase's backend is bound to the audit snapshot before any model call."""
    audit = session.audit_workspace
    if audit is None:
        raise AuditIsolationError(session.models.backend("recon"), "wrong_root", phase="recon")
    expected_root = audit.repo.resolve(strict=True)
    for phase in _MODEL_PHASES:
        try:
            backend = session.backend_for(phase)
        except AuditIsolationError as exc:
            raise AuditIsolationError(exc.backend_name, exc.reason, phase=phase) from exc
        reason = _isolation_gap(backend, expected_root)
        if reason is not None:
            raise AuditIsolationError(session.models.backend(phase), reason, phase=phase)


def _print_preamble(run: ImproveRun) -> None:
    session = run.session
    console.print()
    print_info(console, f"Target directory: {session.work.repo}")
    print_info(console, f"Effort: {run.mode.effort}")
    print_info(console, f"Focus: {run.focus or 'all'}")
    print_info(console, f"GitHub issue publishing: {'enabled' if run.publish_issues else 'disabled'}")
    print_info(console, f"Model: {session.backend_for('recon').model}")
    print_info(console, f"GitHub identity: {session.target.identity}")
    console.print()


async def _step(run: ImproveRun, name: str, step: _Step, phase: str | None) -> Stop | None:
    """Run one step inside its observability span."""
    with step_scope(name, phase=phase or name) as observed:
        result = await step(run)
        observed.finish(result.exit_code if isinstance(result, Stop) else 0)
        return result


def _steps_for(mode: ImproveMode) -> tuple[_NamedStep, ...]:
    """Only an audit runs audit, vet and selection; a plan run writes its one described plan."""
    match mode:
        case ImproveAuditMode():
            return (_RECON_STEP, *_AUDIT_STEPS, *_CLOSING_STEPS)
        case ImprovePlanMode():
            return (_RECON_STEP, *_CLOSING_STEPS)
        case unreachable:
            assert_never(unreachable)


async def _run_steps(run: ImproveRun) -> int:
    for name, step, phase in _steps_for(run.mode):
        signal = await _step(run, name, step, phase)
        if signal is not None:
            return signal.exit_code
    return 0


async def _run_in_snapshot(run: ImproveRun) -> int:
    try:
        preflight_audit_isolation(run.session)
    except AuditIsolationError as exc:
        print_error(
            console, "Improve Audit Isolation",
            f"Phase {exc.phase or 'unknown'!r} selected backend {exc.backend_name!r}, "
            f"which cannot provide strict audit isolation ({exc.reason}). "
            "Use backend 'claude' for every improve model phase.",
        )
        return 1
    _print_preamble(run)
    return await _run_steps(run)


async def run_improve(session: RunSession, mode: ImproveMode, run_artifacts: _RunArtifacts) -> int:
    """Audit the repository or plan one described change inside an independent snapshot; return the exit code.

    ``mode`` is ``session.spec.mode``, already narrowed by the runner's dispatch."""
    work = session.work
    refusal = _unborn_refusal(mode) if work.is_unborn else None
    if refusal is not None:
        print_error(console, "Unborn Improve Unsupported", refusal)
        return 1
    directory = improve_dir(work.repo, session=run_artifacts.session)
    tier = EFFORT_TIERS[mode.effort]
    branch_base_ref = work.base_branch if isinstance(mode, ImproveAuditMode) and mode.focus == "branch" else None
    # The standalone snapshot gives Improve independent Git storage; the root-bound
    # backend capability is the separate filesystem-tool boundary. Neither is an OS sandbox.
    async with _open_recorder(session, run_artifacts, DaydreamRunFlow.IMPROVE), open_audit_workspace(
        work.repo, run_id=work.run_id, branch_base_ref=branch_base_ref,
        expected_head_sha=work.head_sha if branch_base_ref is not None else None,
    ) as audit:
        run = ImproveRun(session=replace(session, audit_workspace=audit), mode=mode, improve_dir=directory, tier=tier)
        return await _run_in_snapshot(run)

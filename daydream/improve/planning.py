"""Operator selection and incremental, deterministic plan-writer fan-out."""

from __future__ import annotations

import json
from pathlib import Path
from typing import TYPE_CHECKING, Any

import anyio

from daydream.agent import console
from daydream.backends import effective_fanout_concurrency
from daydream.config import (
    PLAN_WRITE_MAX_CONCURRENCY,
)
from daydream.evidence.lifecycle import maybe_fork
from daydream.evidence.models import DaydreamPhase
from daydream.evidence.recorder import current_session_id, get_current_recorder
from daydream.git.models import GitError
from daydream.git.repo import GitRepo
from daydream.improve import artifacts
from daydream.improve.authoring import author_plan, failed_plan_result
from daydream.improve.plan_diagnostics import (
    _attempt_diagnostic,
    record_plan_write_diagnostics,
)
from daydream.improve.plans import (
    PlanWriteSession,
)
from daydream.improve.prompts import build_plan_writer_prompt
from daydream.improve.reanchor import (
    prune_stale_reanchor_worktrees,
)
from daydream.improve.render import plan_slug
from daydream.review_publish.models import compute_fingerprint
from daydream.run_context import resolve_run_context
from daydream.run_session import Stop
from daydream.ui import print_info, print_success, print_warning

if TYPE_CHECKING:
    from daydream.improve.state import ImproveRun


from daydream.improve.reporting import (
    _findings_table,
)


def _parse_selection(raw: str, *, total: int) -> list[int] | None:
    """Parse comma-separated numbers and inclusive ranges."""
    if not raw.strip():
        return []
    selected: list[int] = []
    try:
        for part in raw.split(","):
            token = part.strip()
            if not token:
                return None
            numbers: range | tuple[int, ...]
            if "-" in token:
                bounds = [piece.strip() for piece in token.split("-", 1)]
                start, end = (int(piece) for piece in bounds)
                if start > end:
                    return None
                numbers = range(start, end + 1)
            else:
                numbers = (int(token),)
            for number in numbers:
                if number < 1 or number > total:
                    return None
                if number not in selected:
                    selected.append(number)
    except ValueError:
        return None
    return selected


async def _step_select(run: ImproveRun) -> Stop | None:
    """Persist the user's plan selection or the silent unattended default."""
    default_findings = run.vet.defects
    run_context = resolve_run_context()
    interactive = run_context.policy.interactive
    publish_all = not interactive and run.publish_issues
    # Unattended publishing plans every defect; otherwise the top five are the default.
    default_numbers = list(range(1, (len(default_findings) if publish_all else min(5, len(default_findings))) + 1))
    mode = (
        "automatic-publishing"
        if publish_all
        else ("non-interactive-default" if not interactive else "interactive")
    )
    selected_numbers = default_numbers

    if not default_findings:
        print_success(console, "No vetted defect findings -- done.")
    elif interactive:
        default_text = f"1-{len(default_numbers)}" if len(default_numbers) > 1 else "1"
        table_prompt = (
            "Choose findings to turn into plans (comma-separated numbers or ranges).\n\n"
            f"{_findings_table(default_findings)}"
        )
        for prompt in (table_prompt, "Invalid selection; try once more"):
            raw = run_context.choice(
                prompt, default=default_text, safe_default=default_text, console=console,
            )
            parsed = _parse_selection(raw, total=len(default_findings))
            if parsed is not None:
                selected_numbers = parsed
                break

    selected_findings = [default_findings[number - 1] for number in selected_numbers]
    selected = [finding["fingerprint"] for finding in selected_findings]
    run.plans.selected = selected_findings
    run.plans.selection_mode = mode
    artifacts.write_artifact(
        run.improve_dir / "selected.json",
        {"mode": mode, "selected": selected},
        phase=DaydreamPhase.PLAN_WRITE,
    )
    return None


def _description_finding(description: str) -> dict[str, Any]:
    """Represent a user-requested change as one plan-writer input."""
    return {
        "title": description,
        "category": "requested",
        "path": "",
        "line": None,
        "body": (
            "Investigate the repository and write a single implementation "
            f"plan for this requested change: {description}"
        ),
        "impact": "MED",
        "effort": "M",
        "risk": "MED",
        "confidence": "HIGH",
        "evidence": [],
        "maintenance_signals": [],
        "change_shape": "unknown",
        "reuse_target": None,
        "fingerprint": compute_fingerprint(
            "",
            description,
            "User-requested improve plan",
        ),
    }


async def _step_write_plans(run: ImproveRun) -> None:
    """Write selected findings as host-stamped, reconciling handoff plans."""
    work, plans = run.session.work, run.plans
    if run.description is not None:
        plans.selected, plans.selection_mode = [_description_finding(run.description)], "description"
    selected = plans.selected
    if work.is_unborn:
        diagnostics = [
            _attempt_diagnostic(
                finding=finding,
                attempt=None,
                received=None,
                disposition="blocked",
                stage="plan-accounting",
                errors=("UNBORN_PLAN_ANCHOR_UNAVAILABLE@/planned_at",),
            )
            for finding in selected
        ]
        result = {
            "written": [],
            "skipped": [],
            "failed": [
                {
                    **finding,
                    "errors": ["UNBORN_PLAN_ANCHOR_UNAVAILABLE"],
                }
                for finding in selected
            ],
            "diagnostics": diagnostics,
        }
        record_plan_write_diagnostics(
            (run.improve_dir / artifacts.PLAN_WRITE_DIAGNOSTICS_FILENAME),
            diagnostics,
            artifact_provenance=artifacts._artifact_provenance(
                phase=DaydreamPhase.PLAN_WRITE
            ),
        )
        plans.write, plans.exit_code = result, 1 if selected else 0
        return
    assert work.head_sha is not None
    prune_stale_reanchor_worktrees(work.repo, private_workspace_owner=run.session.owner)
    backend = run.session.backend_for("plan_write")
    recorder = get_current_recorder()
    limiter = anyio.CapacityLimiter(
        effective_fanout_concurrency(PLAN_WRITE_MAX_CONCURRENCY, backend)
    )
    authoring_diagnostics: list[tuple[int, dict[str, Any]]] = []
    plans_dir = work.repo / "daydream_plans"
    planned_at: str
    try:
        planned_at = GitRepo(work.repo).head_sha()
    except GitError:
        planned_at = work.head_sha

    session = PlanWriteSession(
        plans_dir,
        planned_at=planned_at,
        non_interactive_default=(plans.selection_mode in {"non-interactive-default", "automatic-publishing"}),
        run_session_id=current_session_id(),
        private_workspace_owner=run.session.owner,
    )
    # Numbers are claimed here, in selection order, before any writer runs, so
    # a plan's number never depends on which writer finishes first.
    reservations = session.reserve(selected)
    total = sum(1 for reservation in reservations if reservation.number is not None)
    landed = 0

    def _land(index: int, record: dict[str, Any]) -> None:
        """Persist one writer's result and report the movement."""
        nonlocal landed
        outcome = session.commit(reservations[index], record)
        if reservations[index].number is None:
            return
        landed += 1
        if outcome.status == "written" and outcome.number is not None:
            path = outcome.path or ""
            landing = (
                path if Path(path).is_absolute() else f"daydream_plans/{path}"
            )
            print_success(
                console,
                f"Plan {outcome.number:03d} written to {landing} "
                f"({landed}/{total}).",
            )
        else:
            print_info(
                console,
                f"No plan file written for {outcome.title} "
                f"({landed}/{total}).",
            )

    async with anyio.create_task_group() as task_group:
        for selection_index, finding in enumerate(selected):
            if reservations[selection_index].number is None:
                _land(selection_index, {"finding": finding})
                continue
            descriptor = (
                f"plan-{plan_slug(finding.get('title'))}-"
                f"{selection_index + 1:03d}"
            )
            attempt = {
                "descriptor": descriptor,
                "backend": type(backend).__name__,
                "model": getattr(backend, "model", "unknown-model"),
            }
            try:
                prompt = build_plan_writer_prompt(
                    finding=finding,
                    recon_summary=json.dumps(run.recon.facts, sort_keys=True),
                    verification_commands=[record["command"] for record in run.recon.facts.get("commands", [])],
                    cwd=run.audit_repo,
                )
            except Exception:  # noqa: BLE001 - isolate each plan safely
                _land(selection_index, failed_plan_result(finding, attempt, ("PROMPT_CONSTRUCTION_FAILED",)))
                continue

            async def _task(
                current: dict[str, Any] = finding,
                current_index: int = selection_index,
                task_prompt: str = prompt,
                task_descriptor: str = descriptor,
                task_attempt: dict[str, Any] = attempt,
            ) -> None:
                async with limiter:
                    async with maybe_fork(recorder, task_descriptor):
                        try:
                            record = await author_plan(
                                run, backend, finding=current, prompt=task_prompt, attempt=task_attempt,
                                record_retry=lambda diagnostic: authoring_diagnostics.append(
                                    (current_index, diagnostic)
                                ),
                            )
                        except Exception as exc:  # noqa: BLE001 - isolate each plan safely
                            category = getattr(exc, "category", "UNKNOWN")
                            stable_category = (
                                category
                                if category
                                in {
                                    "RATE_LIMIT",
                                    "TIMEOUT",
                                    "STREAM_DROP",
                                    "PROCESS_EXIT",
                                    "AUTH_CONFIG",
                                    "UNKNOWN",
                                }
                                else "UNKNOWN"
                            )
                            record = failed_plan_result(current, task_attempt, (stable_category,))
                # Each writer's plan reaches disk here, while its slower
                # siblings are still running.
                _land(current_index, record)

            task_group.start_soon(_task)

    result = session.finish()
    record_plan_write_diagnostics(
        (run.improve_dir / artifacts.PLAN_WRITE_DIAGNOSTICS_FILENAME),
        [
            *(
                entry
                for _, entry in sorted(
                    authoring_diagnostics,
                    key=lambda item: item[0],
                )
            ),
            *result["diagnostics"],
        ],
        artifact_provenance=artifacts._artifact_provenance(
            phase=DaydreamPhase.PLAN_WRITE
        ),
    )
    plans.write = result
    plans.exit_code = 1 if result["failed"] and not result["written"] else 0
    if result["skipped"]:
        print_warning(
            console,
            f"Skipped {len(result['skipped'])} already planned or rejected finding(s).",
        )
    if result["failed"]:
        for diagnostic in result["diagnostics"]:
            if diagnostic["disposition"] != "blocked":
                continue
            reasons = ", ".join(
                f"{error['code']} at {error['pointer']}"
                + (f" ({error['detail']})" if error.get("detail") else "")
                for error in diagnostic["errors"]
            )
            print_warning(
                console,
                "Plan blocked for "
                f"{diagnostic['finding']['title']}: {reasons}.",
            )
        print_warning(
            console,
            f"Plan writing failed for {len(result['failed'])} finding(s).",
        )

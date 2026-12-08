"""Authorized fix cycles, retained-tree evidence, test, commit, CI, and cleanup."""

from __future__ import annotations

import copy
import time
from dataclasses import replace
from typing import TYPE_CHECKING, Any, Literal

from daydream.agent import console
from daydream.artifacts.session import artifact_dir_for, review_output_path_for
from daydream.clock import now_iso
from daydream.config import REVIEW_OUTPUT_FILE
from daydream.deep import fix_state
from daydream.deep.artifacts import DeepArtifact
from daydream.deep.fix_state import EvidenceKey, FixCycleState
from daydream.deep.quality_gate import QualityGateThresholds, _evaluate_quality_gate, capture_quality
from daydream.deep.records import stamp_item_uids
from daydream.deep.repair_coordinator import continue_repair_job, repair_job_id
from daydream.deep.repair_job import RepairJobPolicy
from daydream.deep.review_state import DeepRun
from daydream.deep.verify import phase_fix_verify, phase_verify_recommendations
from daydream.evidence.lifecycle import phase_scope
from daydream.evidence.models import DaydreamPhase
from daydream.evidence.recorder import current_session_id, get_current_recorder
from daydream.fix_footprint import AuthorizedFixFootprint
from daydream.git.models import GitError
from daydream.git.repo import GitRepo
from daydream.git.worktree_state import snapshot_untracked_paths, snapshot_worktree_gitlinks
from daydream.json_utils import atomic_write_json
from daydream.phases import (
    FIX_VERIFY_ACTIONABLE_VERDICTS,
    FIX_VERIFY_RETARGETABLE_VERDICTS,
    PushAttemptError,
    PushReceipt,
    RepairAttemptEvidence,
    TestAndHealResult,
    TestAttemptEvidence,
    phase_commit_push,
    phase_fix_parallel,
    phase_test_and_heal,
    phase_test_once,
    require_empty_staged_index,
)
from daydream.phases.test_evidence import test_command_fact
from daydream.redaction import redact_structured_text
from daydream.run_context import resolve_run_context
from daydream.run_session import BreakLoop, Stop
from daydream.severity import severity_sorted
from daydream.test_execution import TestCommandDiagnostic
from daydream.ui import (
    format_verdict_join,
    print_error,
    print_fix_complete,
    print_success,
    print_warning,
)

if TYPE_CHECKING:
    from pathlib import Path


def _attach_verdicts(items: list[dict[str, Any]], payload: dict[str, Any]) -> list[dict[str, Any]]:
    """Attach advisory verifier fields in place by canonical id/issue_id.

    Normalization must make item ids unique. Unmatched items remain unchanged;
    return the same list.
    """
    verdict_lookup: dict[int, dict[str, Any]] = {}
    for entry in payload["verdicts"]:
        assumptions = entry.get("unverified_assumptions")
        verdict_lookup[entry["issue_id"]] = {
            "verdict": entry.get("verdict", ""),
            "evidence": entry.get("evidence", ""),
            "unverified_assumptions": assumptions if isinstance(assumptions, list) else [],
        }
    for item in items:
        match = verdict_lookup.get(item["id"])
        if match is not None:
            item["verifier_verdict"] = match["verdict"]
            item["evidence"] = match["evidence"]
            item["unverified_assumptions"] = match["unverified_assumptions"]
    return items


def _record_fix_preflight_rejection(dd: Path, items: list[dict[str, Any]]) -> None:
    """Record an admitted cycle's blocked items without reflecting unsafe paths."""
    failures = {
        item["item_uid"]: "fix_preflight_rejected: fix cycle did not start"
        for item in items
    }
    try:
        atomic_write_json(DeepArtifact.FIX_FAILURES.at(dd), failures, sort_keys=True)
    except OSError as exc:
        print_error(console, "Fix preflight failure audit failed", str(exc))


def _artifact_dir(ctx: DeepRun) -> Path:
    """Resolve the active private artifact directory for this run."""
    return artifact_dir_for(
        ctx.session.work.repo,
        session=ctx.session.artifacts,
        allow_standalone=ctx.session.allow_standalone_artifacts,
    )


async def _step_fix_gate(ctx: DeepRun) -> Stop | None:
    """Fix-apply gate; on accept, load and severity-sort the canonical items."""
    # Fix-apply gate across the two interaction axes. ``--yes`` auto-applies;
    # an unattended run with no assumption declines (safe_default=False) so a
    # piped/CI run never mutates without intent; otherwise prompt.
    decision = resolve_run_context().confirm(
        safe_default=False, question="Apply fixes now? [y/N]", default="n", console=console)
    if not decision:
        report = review_output_path_for(ctx.session.work.repo, session=ctx.session.artifacts,
                                        allow_standalone=ctx.session.allow_standalone_artifacts)
        print_success(console, f"Report written to {report}. Exiting.")
        return Stop(0)

    # A rejected index preflight must preserve prior artifacts as well as
    # source bytes. Only an admitted run may start a new evidence session.
    try:
        initial_index = require_empty_staged_index(ctx.session.work)
    except (OSError, GitError) as exc:
        print_error(console, "Fix preflight failed", str(exc))
        return Stop(1)

    # An accepted gate starts a new evidence session. No prior run's success,
    # patch, or policy audit may be inherited if this run later stops early.
    dd: Path = ctx.input.dd
    stale_paths = (
        DeepArtifact.FIX_FOOTPRINT.at(dd),
        DeepArtifact.FIX_OUTCOMES.at(dd),
        DeepArtifact.TEST_VERDICT.at(dd),
        DeepArtifact.RECOMMENDED_CAPTURE.at(dd),
        DeepArtifact.GENERATED_FILE_VIOLATIONS.at(dd),
        DeepArtifact.FIX_FAILURES.at(dd),
        DeepArtifact.FIX_LEFTOVER_UNTRACKED.at(dd),
        DeepArtifact.STABILIZATION_FAILED.at(dd),
        _artifact_dir(ctx) / "recommended.patch",
    )
    try:
        for stale in stale_paths:
            stale.unlink(missing_ok=True)
    except OSError as exc:
        print_error(console, "Fix preflight failed", str(exc))
        return Stop(1)

    # The fix loop annotates its own copy of the sealed, validated canonical items.
    assert ctx.review.terminal is not None, "the fix gate follows the sealed review"
    items = copy.deepcopy(ctx.review.terminal.items)
    stamp_item_uids(items)
    if not items:
        print_success(console, "No actionable items -- done.")
        return Stop(0)

    # Command readiness belongs before verification and mutation: a missing
    # suite is configuration evidence, never permission to start a fix cycle.
    command = test_command_fact(ctx.session.test_policy, ctx.fix.test_recipe, repo=ctx.session.work.repo)
    if command.diagnostic is not None:
        return _no_execution_stop(ctx, command.diagnostic)


    try:
        repo = ctx.session.work.repo
        stable_head = GitRepo(repo).head_sha()
        stable_ref = GitRepo(repo).stash_create() or stable_head
        preexisting_untracked = snapshot_untracked_paths(repo, include_runtime_artifacts=False)
        preexisting_gitlinks = snapshot_worktree_gitlinks(repo)
        # Authorize canonical primary/related paths even outside the diff, without
        # widening each fixer to every reviewed file.
        footprint = AuthorizedFixFootprint.build(ctx.session.work.repo, set(ctx.input.changed_files), items)
    except (OSError, ValueError, GitError) as exc:
        _record_fix_preflight_rejection(dd, items)
        print_error(console, "Fix preflight failed", str(exc))
        return Stop(1)

    session_id = current_session_id() or ctx.session.work.run_id
    state = FixCycleState(
        session_id=session_id,
        stable_ref=stable_ref,
        stable_head=stable_head,
        initial_index=initial_index,
        preexisting_untracked=preexisting_untracked,
        preexisting_gitlinks=preexisting_gitlinks,
        footprint=footprint,
    )
    ctx.fix.cycle_state = state
    try:
        initial_key = EvidenceKey(fix_state._capture_full_delta_key(ctx.session.work, state), footprint.policy_revision)
        fix_state._write_footprint_audit(ctx, state, initial_key)
    except (OSError, GitError) as exc:
        _record_fix_preflight_rejection(dd, items)
        print_error(console, "Fix preflight failed", str(exc))
        return Stop(1)

    # Severity-ordered (high before medium before low), stable within a
    # tier so equal-severity items keep their canonical merge order.
    ctx.fix.items = severity_sorted(items)
    return None


async def _step_verify(ctx: DeepRun) -> None:
    """Recommendation verification (#83) + verdict join rendering."""
    dd = ctx.input.dd
    items: list[dict[str, Any]] = ctx.fix.items

    # Accepted fix gates verify recommendations; declined gates
    # produce neither a verifier call nor its artifact.
    async with phase_scope(DaydreamPhase.VERIFY):
        verdicts_payload = await phase_verify_recommendations(
            ctx.session.backend_for("verify"),
            ctx.session.work,
            items,
            deep_dir=dd,
            strategy=ctx.session.strategy("verification"),
            recipe=ctx.fix.test_recipe,
        )

    # Attach verifier verdicts to items by `id` (advisory; phase_fix reads them).
    items = _attach_verdicts(items, verdicts_payload)
    ctx.fix.items = items
    console.print(format_verdict_join(items))


FIX_ROUNDS = 3
MAX_POST_TEST_STABILIZATION_PASSES = 2
ACTIONABLE_VERDICTS = frozenset(FIX_VERIFY_ACTIONABLE_VERDICTS)
RETARGETABLE_VERDICTS = frozenset(FIX_VERIFY_RETARGETABLE_VERDICTS)


def _round_dispatch_items(ctx: DeepRun, canonical: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Copy the canonical items selected for this fix round.

    The first round dispatches all findings. Later rounds retain only actionable
    verdicts and carry their reasons into prompts. Retargeting is confined to the
    authorized edit set and cannot widen it; canonical items remain unchanged.
    """
    round_number, outcomes, state = ctx.fix.iteration, ctx.fix.outcomes, ctx.fix.cycle
    assert round_number is not None, "fix rounds are numbered by the fix loop"
    if round_number == 1:
        initial_dispatch = [dict(i) for i in canonical]
        for item in initial_dispatch:
            state.last_fix_target_by_uid[item["item_uid"]] = item["file"]
        return initial_dispatch
    dispatched: list[dict[str, Any]] = []
    for item in canonical:
        uid = item["item_uid"]
        outcome = outcomes.get(uid)
        if not outcome or outcome.get("verdict") not in ACTIONABLE_VERDICTS:
            continue
        copy = dict(item)
        if outcome.get("verdict") in RETARGETABLE_VERDICTS:
            accepted = state.footprint.accept_retarget(
                ctx.session.work.repo,
                uid,
                outcome.get("path"),
                phase="fix",
                round_number=round_number,
            )
            if accepted is not None:
                copy["file"] = accepted
                copy["fix_verify_path"] = accepted
        copy["fix_verify_verdict"] = outcome.get("verdict")
        copy["fix_verify_reason"] = outcome.get("reason") or ""
        state.last_fix_target_by_uid[uid] = copy["file"]
        dispatched.append(copy)
    return dispatched


def _confinement_stop(
    ctx: DeepRun,
    state: FixCycleState,
    phase: str,
    round_number: int | None,
    message: str,
    error: str | None = None,
    *,
    warning: bool = False,
) -> Stop:
    """Restore protected state, report the terminal failure, and stop the flow."""
    confinement_error = fix_state._enforce_terminal_confinement(
        ctx,
        state,
        phase=phase,
        round_number=round_number,
    )
    if warning:
        print_warning(console, message)
    elif error is not None:
        print_error(console, message, error)
    if confinement_error is not None:
        label = (
            "Test failure confinement failed"
            if phase == "test_failure"
            else "Fix failure confinement failed"
        )
        print_error(console, label, confinement_error)
    return Stop(1)


def _stabilization_stop(
    ctx: DeepRun,
    state: FixCycleState,
    reason: str,
    *,
    round_number: int | None,
) -> Stop:
    """Fail closed after finalization while still restoring and auditing scope."""
    confinement_error = fix_state._enforce_terminal_confinement(
        ctx,
        state,
        phase="post_test_failure",
        round_number=round_number,
    )
    if confinement_error is not None:
        reason = f"{reason}; confinement failed: {confinement_error}"
    try:
        fix_state._persist_stabilization_failure(ctx, state, reason)
    except OSError as exc:
        print_error(console, "Stabilization failure audit failed", str(exc))
    return Stop(1)


async def _step_fix(ctx: DeepRun) -> Stop | None:
    """Run one policy-bound fix round using its own complete rollback point."""
    state, round_number = ctx.fix.cycle, ctx.fix.iteration
    assert round_number is not None, "fix rounds are numbered by the fix loop"
    items = _round_dispatch_items(ctx, ctx.fix.items)
    try:
        round_snapshot = fix_state._round_rollback_snapshot(state, ctx.session.work)
    except Exception as exc:
        print_error(console, "Fix snapshot failed", str(exc))
        return Stop(1)
    fix_config = ctx.session.repo.fix
    quality_enabled = fix_config.quality_gate.enabled
    reviewed_python = {path for path in ctx.input.changed_files if path.endswith(".py")}
    if quality_enabled:
        quality_before, quality_unavailable = await capture_quality(
            _artifact_dir(ctx),
            ctx.session.work.repo,
            reviewed_python,
        )
    else:
        quality_before, quality_unavailable = None, None
    async with phase_scope(DaydreamPhase.FIX):
        try:
            failures = await phase_fix_parallel(
                ctx.session.backend_for("fix"),
                ctx.session.work,
                items,
                group_max_wall_s=fix_config.group_max_wall_s,
                group_max_serial_items=fix_config.group_max_serial_items,
                footprint=state.footprint,
                round_snapshot=round_snapshot,
                file_scope_issues=ctx.session.file_scope_issues,
                auth=ctx.session.github.auth,
                repository=ctx.session.target.repo,
                recipe=ctx.fix.test_recipe,
            )
        except Exception as exc:
            return _confinement_stop(ctx, state, "fix_failure", round_number, "Fix failed", str(exc))
    budget_prefix = "file_group_budget_exceeded:"
    exception_failures = {
        path: reason
        for path, reason in failures.items()
        if not reason.startswith(budget_prefix)
    }
    failures_artifact = DeepArtifact.FIX_FAILURES.at(ctx.input.dd)
    try:
        if failures:
            atomic_write_json(failures_artifact, failures, sort_keys=True)
        else:
            failures_artifact.unlink(missing_ok=True)
    except Exception as exc:
        return _confinement_stop(ctx, state, "fix_failure", round_number, "Fix failure audit failed", str(exc))
    if exception_failures:
        confinement_error = fix_state._enforce_terminal_confinement(
            ctx,
            state,
            phase="fix_failure",
            round_number=round_number,
        )
        artifact_errors: list[str] = []
        try:
            leftover = sorted(set(snapshot_untracked_paths(ctx.session.work.repo, include_runtime_artifacts=False))
                              - set(state.preexisting_untracked))
            if leftover:
                atomic_write_json(DeepArtifact.FIX_LEFTOVER_UNTRACKED.at(ctx.input.dd), leftover)
        except Exception as exc:
            artifact_errors.append(str(exc))
        print_warning(
            console,
            "Failed fix groups were restored; this run will not commit successful "
            "sibling-group edits: " + ", ".join(sorted(exception_failures)),
        )
        if confinement_error is not None:
            print_error(console, "Fix failure confinement failed", confinement_error)
        if artifact_errors:
            print_error(console, "Fix failure audit failed", "; ".join(artifact_errors))
        return Stop(1)
    try:
        fix_state._strict_scope_and_scrub(
            ctx,
            state,
            phase="fix",
            round_number=round_number,
        )
        snapshot = fix_state.capture_retained_tree(ctx.session.work, state)
    except Exception as exc:
        return _confinement_stop(
            ctx, state, "fix_failure", round_number, "Fix scope enforcement failed", str(exc)
        )
    ctx.fix.round_snapshot = snapshot
    try:
        await _evaluate_quality_gate(
            enabled=quality_enabled,
            thresholds=QualityGateThresholds.from_config(fix_config.quality_gate),
            daydream_dir=_artifact_dir(ctx),
            code_workspace=ctx.session.work.repo,
            dd=ctx.input.dd,
            rounds=ctx.fix.quality_rounds,
            candidates={path for path in snapshot.paths if path.endswith(".py")}
            | {item["file"] for item in ctx.fix.items if item["file"].endswith(".py")},
            before=quality_before,
            before_unavailable_reason=quality_unavailable,
            iteration=round_number,
        )
    except Exception as exc:
        return _confinement_stop(
            ctx, state, "fix_failure", round_number, "Fix quality evaluation failed", str(exc)
        )
    return None


async def verify_retained_tree(
    ctx: DeepRun,
    snapshot: fix_state.RetainedTreeSnapshot,
    items: list[dict[str, Any]],
    *,
    pass_number: int,
) -> dict[str, dict[str, Any]]:
    """Verify all canonical findings and join numeric wire ids to durable uids."""
    async with phase_scope(DaydreamPhase.VERIFY):
        verdicts = await phase_fix_verify(
            ctx.session.backend_for("verify"),
            ctx.session.work,
            items,
            snapshot.verifier_patch,
            round_number=pass_number,
            recipe=ctx.fix.test_recipe,
        )
    by_id = {item["id"]: item for item in items}
    state = ctx.fix.cycle
    outcomes: dict[str, dict[str, Any]] = {}
    for verdict in verdicts:
        item = by_id.get(verdict.get("issue_id"))
        if item is None:
            continue
        stored = dict(verdict)
        stored["issue_id"] = item["id"]
        uid = item["item_uid"]
        if stored.get("verdict") == "resolved":
            target = state.last_fix_target_by_uid.get(uid)
            if target is not None:
                stored["path"] = target
        outcomes[uid] = stored
    return outcomes


def _persist_fix_outcomes_current(
    ctx: DeepRun,
    state: FixCycleState,
    key: EvidenceKey,
    outcomes: dict[str, dict[str, Any]],
) -> None:
    atomic_write_json(
        DeepArtifact.FIX_OUTCOMES.at(ctx.input.dd),
        {
            "session_id": state.session_id,
            "evidence_key": fix_state._evidence_payload(key),
            "outcomes": outcomes,
        },
        sort_keys=True,
    )


async def _step_fix_verify(ctx: DeepRun) -> BreakLoop | Stop | None:
    state, snapshot, round_number = ctx.fix.cycle, ctx.fix.round_snapshot, ctx.fix.iteration
    assert snapshot is not None, "every fix round captures its retained tree"
    assert round_number is not None, "fix rounds are numbered by the fix loop"
    try:
        outcomes = await verify_retained_tree(
            ctx, snapshot, ctx.fix.items, pass_number=round_number
        )
        key = EvidenceKey(snapshot.tree_key, state.footprint.policy_revision)
        state.latest_retained = snapshot
        state.verifier_key = key
        ctx.fix.outcomes = outcomes
        _persist_fix_outcomes_current(ctx, state, key, outcomes)
        fix_state._write_footprint_audit(ctx, state, key)
    except Exception as exc:
        return _confinement_stop(ctx, state, "fix_verify_failure", round_number, "Fix verification failed", str(exc))
    actionable = _actionable_verdicts(outcomes)
    if actionable and round_number < FIX_ROUNDS:
        return None
    _render_fix_outcome_summary(ctx.fix.items, outcomes)
    if "regressed" in actionable:
        print_error(
            console, "Fix verification failed",
            "The retained changes introduce a regression; commit and push blocked.",
        )
        return Stop(1)
    if actionable:
        print_warning(
            console,
            f"Fix attempts exhausted with {len(actionable)} finding(s) still unresolved; "
            "continuing to validate the retained changes before commit and push.",
        )
    return BreakLoop()


def _actionable_verdicts(outcomes: dict[str, dict[str, Any]]) -> list[str]:
    """Verdicts that schedule re-dispatch in a later round (issue #744)."""
    return [
        v["verdict"]
        for v in outcomes.values()
        if v.get("verdict") in ACTIONABLE_VERDICTS
    ]


def _render_fix_outcome_summary(
    items: list[dict[str, Any]],
    outcomes: dict[str, dict[str, Any]],
) -> None:
    """Render final verdicts with the last dispatch round's numbering.

    Previously resolved findings absent from that round remain in the durable
    fix-outcomes artifact but are omitted from these terminal lines.
    """
    if not outcomes:
        return
    numbering_by_uid = {item["item_uid"]: num for num, item in enumerate(items, start=1)}
    total = len(items)
    for outcome_key, verdict in outcomes.items():
        num = numbering_by_uid.get(outcome_key)
        if num is None:
            continue
        print_fix_complete(console, num, total, outcome=verdict.get("verdict"))


def _test_attempt_payload(attempt: TestAttemptEvidence) -> dict[str, Any]:
    payload: dict[str, Any] = {
        "session_id": attempt.session_id,
        "kind": attempt.kind,
        "command": list(attempt.command) if attempt.command is not None else None,
        "command_source": attempt.command_source,
        "passed": attempt.passed,
        "input_tree_key": attempt.input_tree_key,
        "output_tree_key": attempt.output_tree_key,
    }
    if attempt.identity is not None:
        payload["identity"] = attempt.identity.payload()
    if attempt.diagnostic is not None:
        payload["diagnostic"] = attempt.diagnostic.payload()
    return payload


def _persist_test_verdict(
    ctx: DeepRun,
    state: FixCycleState | None,
    *,
    passed: bool,
    ignored: bool,
    attempts: list[TestAttemptEvidence],
    repairs: list[RepairAttemptEvidence] | None = None,
    diagnostic: TestCommandDiagnostic | None = None,
) -> None:
    from daydream.remote_ci import local_host_facts

    atomic_write_json(
        DeepArtifact.TEST_VERDICT.at(ctx.input.dd),
        {
            "session_id": state.session_id if state is not None else current_session_id() or ctx.session.work.run_id,
            "status": "no-execution" if diagnostic is not None else "executed",
            "diagnostic": diagnostic.payload() if diagnostic is not None else None,
            "passed": passed,
            "ignored": ignored,
            "retries": max(0, len(attempts) - 1),
            "attempts": [_test_attempt_payload(attempt) for attempt in attempts],
            # Always present, never omitted: a consumer must not have to tell
            # "no repair happened" from "this writer predates repair records".
            "repairs": [repair.payload() for repair in (repairs or ())],
            "local_host": local_host_facts(),
        },
        sort_keys=True,
    )


def _no_execution_stop(
    ctx: DeepRun,
    diagnostic: TestCommandDiagnostic,
    state: FixCycleState | None = None,
    *,
    attempts: list[TestAttemptEvidence] | None = None,
    repairs: list[RepairAttemptEvidence] | None = None,
) -> Stop:
    """Record a configuration stop without repairing or finalizing any tree."""
    if state is not None:
        state.latest_test_evidence = None
        state.latest_retained = None
    if attempts is None:
        attempts = [TestAttemptEvidence(
            session_id=state.session_id if state is not None else current_session_id() or ctx.session.work.run_id,
            kind="no-execution",
            command=None,
            passed=False,
            input_tree_key="",
            output_tree_key="",
            command_source=diagnostic.source,
            diagnostic=diagnostic,
        )]
    _persist_test_verdict(
        ctx, state, passed=False, ignored=False, attempts=attempts, repairs=repairs, diagnostic=diagnostic,
    )
    print_error(console, "Test command configuration prevents execution", diagnostic.message)
    return Stop(1)


def _authorize_final_red_override() -> bool:
    """Require a fresh interactive decision for a changed-tree red retest."""
    run_context = resolve_run_context()
    # An assumed answer never overrides a red retest; unattended runs keep the safe default.
    if run_context.policy.assume is not None:
        return False
    return run_context.confirm(
        safe_default=False,
        question="Final no-heal validation is still red. Ignore and continue? [y/N]",
        default="n",
        console=console,
    )


async def finalize_retained_tree_after_test(
    ctx: DeepRun, result: TestAndHealResult
) -> Stop | None:
    """Strictly stabilize post-heal state in at most two guard passes."""
    state = ctx.fix.cycle
    attempts = list(result.attempts)
    if result.diagnostic is not None:
        return _no_execution_stop(ctx, result.diagnostic, state, attempts=attempts, repairs=list(result.repairs))
    command = test_command_fact(ctx.session.test_policy, ctx.fix.test_recipe, repo=ctx.session.work.repo)
    if command.diagnostic is not None:
        return _no_execution_stop(ctx, command.diagnostic, state, attempts=attempts, repairs=list(result.repairs))
    if not attempts:
        return _stabilization_stop(
            ctx, state, "test produced no evidence", round_number=None
        )
    evidence = attempts[-1]
    ignored = result.ignored

    def _stop(reason: str) -> Stop:
        return _stabilization_stop(ctx, state, reason, round_number=pass_number)

    for pass_number in range(1, MAX_POST_TEST_STABILIZATION_PASSES + 1):
        try:
            mutated = fix_state._strict_scope_and_scrub(
                ctx,
                state,
                phase="post_test",
                round_number=pass_number,
            )
            snapshot = fix_state.capture_retained_tree(ctx.session.work, state)
            key = EvidenceKey(snapshot.tree_key, state.footprint.policy_revision)
            fix_state._write_footprint_audit(ctx, state, key)
        except Exception as exc:
            return _stop(f"guard/capture/audit failed: {exc}")

        if state.verifier_key != key:
            prior_outcomes = ctx.fix.outcomes or {}
            try:
                outcomes = await verify_retained_tree(
                    ctx, snapshot, ctx.fix.items, pass_number=pass_number
                )
                _persist_fix_outcomes_current(ctx, state, key, outcomes)
            except Exception as exc:
                return _stop(f"final verifier failed: {exc}")
            state.verifier_key = key
            ctx.fix.outcomes = outcomes
            if any(
                outcome.get("verdict") == "regressed"
                or (
                    outcome.get("verdict") in ACTIONABLE_VERDICTS
                    and prior_outcomes.get(uid, {}).get("verdict")
                    not in {"unresolved", "wrong_target"}
                )
                for uid, outcome in outcomes.items()
            ):
                return _stop("final verifier remains actionable")

        matching_test = (
            evidence.session_id == state.session_id
            and evidence.input_tree_key == snapshot.tree_key
            and evidence.output_tree_key == snapshot.tree_key
            and evidence.command_source != "admitted"
        )
        ran_test = False
        if not matching_test and pass_number == 1:
            try:
                evidence, _ = await phase_test_once(
                    ctx.session.work,
                    config=ctx.session.test_policy,
                    session_id=state.session_id,
                    capture_tree_key=lambda: fix_state._capture_full_delta_key(ctx.session.work, state),
                    recipe=ctx.fix.test_recipe,
                )
            except Exception as exc:
                return _stop(f"final test failed to run: {exc}")
            attempts.append(evidence)
            if evidence.diagnostic is not None:
                return _no_execution_stop(
                    ctx, evidence.diagnostic, state, attempts=attempts, repairs=list(result.repairs),
                )
            ignored = False if evidence.passed else _authorize_final_red_override()
            ran_test = True
            # This extra pass runs no repair turn of its own, but it rewrites the
            # same verdict file: the heal loop's records are re-emitted rather
            # than erased, because a consumer must never read "no repair" out of
            # a pass that merely did not need one.
            _persist_test_verdict(
                ctx,
                state,
                passed=evidence.passed,
                ignored=ignored,
                attempts=attempts,
                repairs=list(result.repairs),
            )

        if pass_number == 1 and (mutated or ran_test):
            continue
        stable_test = (
            evidence.input_tree_key == snapshot.tree_key
            and evidence.output_tree_key == snapshot.tree_key
            and (evidence.passed or ignored)
        )
        if mutated or state.verifier_key != key or not stable_test:
            return _stop("post-test tree did not stabilize")

        try:
            patch_path = _artifact_dir(ctx) / "recommended.patch"
            patch_path.parent.mkdir(parents=True, exist_ok=True)
            patch_path.write_bytes(snapshot.recommended_patch)
            atomic_write_json(
                DeepArtifact.RECOMMENDED_CAPTURE.at(ctx.input.dd),
                {
                    "session_id": state.session_id,
                    "capture_point": "post_test",
                    "tree_key": snapshot.tree_key,
                    "evidence_key": fix_state._evidence_payload(key),
                },
                sort_keys=True,
            )
        except OSError as exc:
            return _stop(f"recommended capture failed: {exc}")
        state.latest_retained = snapshot
        # The finalized tree and the evidence that validated it are one
        # fact: only the attempt whose before/after tree key equals the
        # retained tree key may become the reuse offer (issue #1408).
        state.latest_test_evidence = evidence
        return None

    return _stabilization_stop(
        ctx,
        state,
        "post-test pass bound exhausted",
        round_number=MAX_POST_TEST_STABILIZATION_PASSES,
    )


async def _step_test(ctx: DeepRun) -> Stop | None:
    """Run typed, identity-bound tests and strictly finalize the retained tree."""
    state = ctx.fix.cycle
    command = test_command_fact(ctx.session.test_policy, ctx.fix.test_recipe, repo=ctx.session.work.repo)
    if command.diagnostic is not None:
        return _no_execution_stop(ctx, command.diagnostic, state)
    async with phase_scope(DaydreamPhase.TEST):
        try:
            # Two resolutions, deliberately: test execution and summarization run on
            # the TEST backend, while the heal turn is a fix turn and runs on the FIX
            # backend, so repair gets the fix configuration (and the repair record
            # names the instance that actually served it).
            test_backend = ctx.session.backend_for("test")
            repair_backend = ctx.session.backend_for("fix")
            fix_config = ctx.session.repo.fix

            def _capture_tree_key() -> str:
                return fix_state._capture_full_delta_key(ctx.session.work, state)

            def _confine_after_repair() -> None:
                # Requirement 12: full confinement runs after every repair outcome,
                # before the rerun. It reuses the one implementation terminal
                # stabilization already runs, so this only moves the enforcement
                # point earlier; `finalize_retained_tree_after_test` is untouched and
                # still owns the final pass. The mutated-tree report is the caller's
                # to consume, not this seam's.
                fix_state._strict_scope_and_scrub(ctx, state, phase="test_heal", round_number=None)

            async def _run_execution() -> TestAndHealResult:
                """One bounded test-and-heal execution, from the same production phase.

                The coordinator re-dispatches through this exact closure, so a
                continued repair job is the same phase call with a fresh execution
                context — never a second implementation of the heal loop.
                """
                return await phase_test_and_heal(
                    test_backend,
                    ctx.session.work,
                    feedback_items=ctx.fix.items,
                    config=ctx.session.test_policy,
                    session_id=state.session_id,
                    capture_tree_key=_capture_tree_key,
                    footprint=state.footprint,
                    repair_backend=repair_backend,
                    confinement=_confine_after_repair,
                    artifact_session=ctx.session.artifacts,
                    allow_standalone=ctx.session.allow_standalone_artifacts,
                    recipe=ctx.fix.test_recipe,
                )

            started = time.monotonic()
            result = await _run_execution()
            first_elapsed_s = time.monotonic() - started
            if result.diagnostic is not None:
                return _no_execution_stop(
                    ctx, result.diagnostic, state, attempts=list(result.attempts), repairs=list(result.repairs),
                )
            # The repair job owns continuation: it decides whether this run's
            # execution owes another one, restores captured work first, and is the
            # only thing that dispatches a second execution.
            continuation = await continue_repair_job(
                work=ctx.session.work,
                deep_dir_path=ctx.input.dd,
                job_id=repair_job_id(state.session_id),
                footprint=state.footprint,
                capture_tree_key=_capture_tree_key,
                first=result,
                dispatch=_run_execution,
                policy=RepairJobPolicy(execution_s=fix_config.repair_execution_wall_s,
                                       job_total_s=fix_config.repair_job_wall_s,
                                       max_executions=fix_config.repair_max_executions),
                first_elapsed_s=first_elapsed_s,
                granted_allowance_s=fix_config.repair_grant_job_wall_s,
            )
            if continuation.result is not None and continuation.result is not result:
                # Evidence from every execution of this job, not just the last one:
                # a verdict that erased the interrupted turn would report a green
                # run that in fact went through one.
                result = TestAndHealResult(
                    passed=continuation.result.passed,
                    retries=result.retries + continuation.result.retries,
                    proceed=continuation.result.proceed,
                    ignored=continuation.result.ignored,
                    attempts=(*result.attempts, *continuation.result.attempts),
                    repairs=(*result.repairs, *continuation.result.repairs),
                    diagnostic=continuation.result.diagnostic,
                )
            if result.diagnostic is not None:
                return _no_execution_stop(
                    ctx, result.diagnostic, state, attempts=list(result.attempts), repairs=list(result.repairs),
                )
            job = continuation.job
            if job is not None and job.cannot_report_green:
                # Fail closed, at the only place a verdict is produced: the
                # coordinator may hand back a caller's passing result verbatim
                # next to a job that never completed, and a job that is not
                # `completed` is structurally barred both from reporting a
                # passing verdict and from authorizing a commit — so the run is
                # stopped here, before the retained tree is committed and pushed.
                if result.passed:
                    result = replace(result, passed=False)
                if result.proceed:
                    result = replace(result, proceed=False)
                print_warning(
                    console,
                    f"Repair job {job.job_id} is {job.state.value}; "
                    "not reporting a passing verdict and not authorizing a commit.",
                )
            _persist_test_verdict(ctx, state, passed=result.passed, ignored=result.ignored,
                                  attempts=list(result.attempts), repairs=list(result.repairs))
            # The concise reason codes also land on the enclosing step's telemetry,
            # so a scan can tell an interrupted repair from a completed one
            # without reading the artifact back.
            recorder = get_current_recorder()
            for repair in result.repairs:
                code = repair.reason_code
                if recorder is not None:
                    # Names and counts only; the converged public reason is metadata, not a lifecycle code.
                    recorder.emit_phase_event(DaydreamPhase.TEST, "repair_outcome", metadata={
                        "execution_id": repair.execution_id, "outcome": repair.outcome.value,
                        "repair_reason_code": code.value if code is not None else None,
                        "changed_paths": list(repair.changed_paths)})
        except Exception as exc:
            return _confinement_stop(ctx, state, "test_failure", None, "Test evidence failed", str(exc))
    if not result.proceed:
        return _confinement_stop(ctx, state, "test_failure", None, "Tests failed after fix attempt.", warning=True)
    return await finalize_retained_tree_after_test(ctx, result)


def _persist_push_verdict(
    ctx: DeepRun,
    receipt: PushReceipt,
    *,
    status: Literal["succeeded", "failed"],
    started_at: str,
    diagnostic: str | None = None,
) -> None:
    """Replace the current session's exact push-attempt outcome atomically."""
    state = ctx.fix.cycle
    payload: dict[str, object] = {
        "schema_version": 1,
        "session_id": state.session_id,
        "status": status,
        "remote": receipt.remote,
        "branch": receipt.branch,
        "pushed_sha": receipt.sha,
        "pushed_repository": receipt.pushed_repository,
        "started_at": started_at,
        "updated_at": now_iso(),
    }
    if diagnostic is not None:
        payload["diagnostic"] = redact_structured_text(diagnostic)[:2_000]
    atomic_write_json(
        DeepArtifact.PUSH_VERDICT.at(ctx.input.dd),
        payload,
        indent=2,
        sort_keys=True,
        trailing_newline=True,
    )


async def _step_commit(ctx: DeepRun) -> Stop | None:
    """Stage the finalized retained paths once, then commit and push them."""
    state = ctx.fix.cycle
    snapshot = state.latest_retained
    assert snapshot is not None, "the test step finalizes the retained tree before commit"
    key = EvidenceKey(snapshot.tree_key, state.footprint.policy_revision)
    try:
        for path in sorted(snapshot.paths):
            state.footprint.record_git_event(
                action="stage",
                path=path,
                origin="staging",
                phase="commit",
                round_number=None,
                reason="final retained path selected for the validated index",
            )
        fix_state._write_footprint_audit(ctx, state, key)
    except Exception as exc:
        print_error(console, "Commit/Push Failed", str(exc))
        return Stop(1)
    started_at = now_iso()
    try:
        receipt = await phase_commit_push(
            ctx.session.work,
            config=ctx.session.test_policy,
            items=[item for item in ctx.fix.items
                   if ctx.fix.outcomes.get(item["item_uid"], {}).get("verdict") == "resolved"],
            retained_paths=snapshot.paths,
            retained_states=snapshot.states,
            initial_index=state.initial_index,
            recipe=ctx.fix.test_recipe,
            evidence=state.latest_test_evidence,
            retained_tree_key=snapshot.tree_key,
        )
    except PushAttemptError as exc:
        try:
            _persist_push_verdict(
                ctx,
                exc.receipt,
                status="failed",
                started_at=started_at,
                diagnostic=str(exc),
            )
        except Exception as artifact_exc:
            print_error(console, "Push verdict persistence failed", str(artifact_exc))
        print_error(console, "Commit/Push Failed", str(exc))
        return Stop(1)
    except Exception as exc:
        print_error(console, "Commit/Push Failed", str(exc))
        return Stop(1)
    if receipt is not None:
        try:
            _persist_push_verdict(
                ctx,
                receipt,
                status="succeeded",
                started_at=started_at,
            )
        except Exception as exc:
            print_error(console, "Push verdict persistence failed", str(exc))
            return Stop(1)
        ctx.fix.push_receipt = receipt
    return None


async def _perform_cleanup(ctx: DeepRun) -> None:
    """Remove review output on successful exits when cleanup is enabled.

    Explicit flags win; otherwise --yes accepts, unattended runs retain it, and
    interactive runs prompt. Early Stop(0) honors cleanup; failures keep evidence.
    """
    target_dir = ctx.session.work.repo
    cleanup = ctx.session.spec.presentation.cleanup
    enabled = cleanup if cleanup is not None else resolve_run_context().confirm(
        safe_default=False, question="Cleanup review output after completion? [y/N]", default="n", console=console,
    )
    if not enabled:
        return
    review_output_path = review_output_path_for(
        target_dir,
        session=ctx.session.artifacts,
        allow_standalone=ctx.session.allow_standalone_artifacts,
    )
    if review_output_path.exists():
        review_output_path.unlink()
        print_success(console, f"Cleaned up {REVIEW_OUTPUT_FILE}")

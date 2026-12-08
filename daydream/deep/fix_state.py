"""Accepted fix-cycle baselines, retained-tree capture, and mutation confinement."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from daydream.config import REVIEW_OUTPUT_FILE
from daydream.deep.artifacts import DeepArtifact
from daydream.deep.review_state import DeepRun
from daydream.deep.scope_issues import (
    ScopeEnforcementResult,
    enforce_authorized_fix_footprint,
)
from daydream.fix_footprint import AuthorizedFixFootprint
from daydream.generated_files import is_generated_file, related_manifest_paths
from daydream.git.models import GitError, GitPathState
from daydream.git.repo import GitRepo
from daydream.git.worktree_state import (
    IndexSnapshot,
    WorktreeRollbackSnapshot,
    build_recommended_patch_strict,
    restore_worktree_paths_from_ref,
    snapshot_index,
    snapshot_untracked_paths,
    snapshot_worktree_delta,
    snapshot_worktree_paths,
    tree_key,
)
from daydream.json_utils import atomic_write_json
from daydream.phases import TestAttemptEvidence
from daydream.quote_scrub import scrub_smart_quotes_changed_files
from daydream.workspace import WorkContext


@dataclass(frozen=True)
class EvidenceKey:
    """Tree and policy identity required by verifier evidence."""

    tree_key: str
    policy_revision: int


@dataclass(frozen=True)
class RetainedTreeSnapshot:
    """Authorized retained patch plus full observed-tree identity."""

    paths: frozenset[str]
    states: tuple[GitPathState, ...]
    tree_key: str
    verifier_patch: str
    recommended_patch: bytes


@dataclass
class FixCycleState:
    """One accepted fix gate's stable policy, baseline, and evidence."""

    session_id: str
    stable_ref: str
    stable_head: str
    initial_index: IndexSnapshot
    preexisting_untracked: dict[str, GitPathState]
    preexisting_gitlinks: tuple[GitPathState, ...]
    footprint: AuthorizedFixFootprint
    latest_retained: RetainedTreeSnapshot | None = None
    latest_test_evidence: TestAttemptEvidence | None = None
    verifier_key: EvidenceKey | None = None
    last_fix_target_by_uid: dict[str, str] = field(default_factory=dict)


def _capture_full_delta_key(work: WorkContext, state: FixCycleState) -> str:
    return tree_key(
        snapshot_worktree_delta(
            work.repo,
            state.stable_ref,
            preexisting_untracked=state.preexisting_untracked,
            preexisting_gitlinks=state.preexisting_gitlinks,
        )
    )


def capture_retained_tree(work: WorkContext, state: FixCycleState) -> RetainedTreeSnapshot:
    """Capture the authorized HEAD delta while keying the run-relative tree.

    ``stable_ref`` includes pre-gate tracked edits so it remains the authority
    for mutation attribution, rollback, and test identity.  Commit selection is
    deliberately relative to the original HEAD: authorized reviewed edits that
    predate the gate are part of the result even when no fixer touches them.
    Pre-existing untracked owner files remain protected even when a finding
    names them; authorization cannot silently enroll that private draft in a
    commit. New related files created after the gate are still retained.
    """
    changed = set(GitRepo(work.repo).confined_changed_paths(state.stable_head))
    paths = frozenset(
        (changed & set(state.footprint.run_allowed_paths)) - set(state.preexisting_untracked)
    )
    states = snapshot_worktree_paths(work.repo, paths)
    tree_key = _capture_full_delta_key(work, state)
    recommended = build_recommended_patch_strict(
        work.repo, state.stable_head, paths
    )
    return RetainedTreeSnapshot(
        paths=paths,
        states=states,
        tree_key=tree_key,
        verifier_patch=recommended.decode("utf-8", errors="replace"),
        recommended_patch=recommended,
    )


def _evidence_payload(key: EvidenceKey) -> dict[str, Any]:
    return {"tree_key": key.tree_key, "policy_revision": key.policy_revision}


def _write_footprint_audit(ctx: DeepRun, state: FixCycleState, key: EvidenceKey) -> None:
    atomic_write_json(
        DeepArtifact.FIX_FOOTPRINT.at(ctx.input.dd),
        state.footprint.audit_payload(state.session_id, evidence_key=_evidence_payload(key)),
    )


def _persist_stabilization_failure(ctx: DeepRun, state: FixCycleState, reason: str) -> None:
    atomic_write_json(
        DeepArtifact.STABILIZATION_FAILED.at(ctx.input.dd),
        {"session_id": state.session_id, "reason": reason},
    )


def _round_rollback_snapshot(state: FixCycleState, work: WorkContext) -> WorktreeRollbackSnapshot:
    """Capture one exact rollback point for all authorized group paths."""
    return WorktreeRollbackSnapshot(
        ref=state.stable_ref,
        index=snapshot_index(work.repo),
        path_states=snapshot_worktree_paths(
            work.repo, state.footprint.run_allowed_paths
        ),
        untracked=snapshot_untracked_paths(
            work.repo, include_runtime_artifacts=False
        ),
    )


def _enforce_footprint(
    ctx: DeepRun,
    state: FixCycleState,
    *,
    phase: str,
    round_number: int | None,
) -> ScopeEnforcementResult:
    """Restore unauthorized state and return the enforced footprint result."""
    return enforce_authorized_fix_footprint(
        ctx.session.work,
        state.stable_ref,
        state.footprint,
        preexisting_untracked=state.preexisting_untracked,
        preexisting_gitlinks=state.preexisting_gitlinks,
        phase=phase,
        round_number=round_number,
        file_scope_issues=ctx.session.file_scope_issues,
        auth=ctx.session.github.auth,
        repository=ctx.session.target.repo,
    )


def _strict_scope_and_scrub(
    ctx: DeepRun,
    state: FixCycleState,
    *,
    phase: str,
    round_number: int | None,
) -> bool:
    """Apply the run-wide guard and quote scrub, returning whether bytes changed."""

    before = _capture_full_delta_key(ctx.session.work, state)
    generated_restores: list[str] = []
    for path in GitRepo(ctx.session.work.repo).confined_changed_paths(state.stable_ref):
        if path.startswith(".daydream/") or path == REVIEW_OUTPUT_FILE:
            continue
        try:
            baseline = GitRepo(ctx.session.work.repo).show(state.stable_ref, path)
        except GitError:
            absolute = ctx.session.work.repo / path
            try:
                current = absolute.read_bytes()
            except OSError:
                current = None
            if current is not None and is_generated_file(path, current):
                state.footprint.authorize_widened_path(
                    ctx.session.work.repo,
                    path,
                    action="approve_generated",
                    origin="generated",
                    phase=phase,
                    round_number=round_number,
                    reason="new generated output approved by generated-file policy",
                )
            continue
        if is_generated_file(path, baseline):
            generated_restores.append(path)
            generated_restores.extend(related_manifest_paths(path))
    if generated_restores:
        restore_paths = sorted(set(generated_restores))
        restore_worktree_paths_from_ref(
            ctx.session.work.repo, state.stable_ref, restore_paths
        )
        for path in restore_paths:
            state.footprint.record_git_event(
                action="restore",
                path=path,
                origin="guard",
                phase=phase,
                round_number=round_number,
                reason="restored an edit to existing generated output or its manifest",
            )
        atomic_write_json(
            DeepArtifact.GENERATED_FILE_VIOLATIONS.at(ctx.input.dd),
            {
                "session_id": state.session_id,
                "violations": restore_paths,
                "phase": phase,
                "round_number": round_number,
            },
            sort_keys=True,
        )
    enforced = _enforce_footprint(ctx, state, phase=phase, round_number=round_number)
    scrub_smart_quotes_changed_files(
        ctx.session.work.repo,
        sorted(enforced.retained_paths),
        pre_fix_ref=state.stable_ref,
    )
    after = _capture_full_delta_key(ctx.session.work, state)
    return bool(generated_restores) or enforced.mutated or before != after


def _enforce_terminal_confinement(
    ctx: DeepRun,
    state: FixCycleState,
    *,
    phase: str,
    round_number: int | None,
) -> str | None:
    """Restore all out-of-run/protected state and durably audit a failed exit."""
    try:
        _enforce_footprint(ctx, state, phase=phase, round_number=round_number)
        key = EvidenceKey(
            _capture_full_delta_key(ctx.session.work, state),
            state.footprint.policy_revision,
        )
        _write_footprint_audit(ctx, state, key)
    except Exception as exc:
        return str(exc)
    return None

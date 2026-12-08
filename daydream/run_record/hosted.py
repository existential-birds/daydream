"""Hosted committed-review run records: one envelope built from the sealed review, streamed to a staging file."""

from __future__ import annotations

import hashlib
from typing import TYPE_CHECKING, Any

from daydream.diff_parser import changed_files
from daydream.git.repo import GitRepo
from daydream.run_record.capture import documents, evidence, provenance, record, repository, trajectory_section
from daydream.run_record.stream import write_run_record_stream

if TYPE_CHECKING:
    from pathlib import Path

    from daydream.committed_review_model import SealedReview
    from daydream.committed_review_telemetry import ClaimProvenance
    from daydream.evidence.documents import RunWriteSnapshot
    from daydream.immutable_review import ImmutableReviewInput
    from daydream.run_record.capture import ManifestRunIdentity
    from daydream.run_record.model import Outcome, Record
    from daydream.run_session import RunSession

_MATERIALIZATION_KEYS = (
    "kind",
    "head_sha",
    "requested_base_sha",
    "comparison_base_sha",
    "head_tree_sha",
    "comparison_tree_sha",
    "review_diff_key",
    "bundle_sha256",
)


def stage_hosted_run_record(
    dst: Path,
    *,
    run_id: str,
    sealed: SealedReview,
    diff: str,
    target_dir: Path,
    session: RunSession,
    identity: ManifestRunIdentity | None,
    selected: RunWriteSnapshot | None,
    is_partial: bool,
    capture_validation_error: BaseException | None = None,
    immutable_input: ImmutableReviewInput | None = None,
    cancellation: BaseException | None = None,
    unsupported: BaseException | None = None,
    claim_provenance: ClaimProvenance | None = None,
) -> bool:
    """Stream a hosted committed-review record to ``dst``; return whether its trajectory documents are inside.

    A partial run whose documents fail to stream degrades to a ``failed`` trajectory section.
    """
    envelope = hosted_run_record_envelope(
        run_id=run_id,
        sealed=sealed,
        diff=diff,
        target_dir=target_dir,
        session=session,
        identity=identity,
        selected=selected,
        capture_validation_error=capture_validation_error,
        immutable_input=immutable_input,
        cancellation=cancellation,
        unsupported=unsupported,
        is_partial=is_partial,
        claim_provenance=claim_provenance,
    )
    if selected is None:
        write_run_record_stream(dst, envelope)
        return False
    try:
        write_run_record_stream(dst, envelope, documents(selected, run_id))
    except ValueError, OSError:
        if not is_partial:
            raise
        write_run_record_stream(
            dst,
            {
                **envelope,
                "trajectories": {"status": "failed", "value": None, "reason": "partial_evidence_unavailable"},
                "completeness": {**envelope["completeness"], "trajectory": "failed"},
            },
        )
        return False
    return True


def _hosted_outcome(
    sealed: SealedReview,
    *,
    selected: RunWriteSnapshot | None,
    capture_validation_error: BaseException | None,
    cancellation: BaseException | None,
    unsupported: BaseException | None,
) -> Outcome:
    terminal = sealed.terminal_result
    if cancellation is not None or terminal.pipeline_state == "cancelled":
        return "interrupted"
    if (
        unsupported is not None
        or "failed" in (terminal.pipeline_state, terminal.analysis_state)
        or selected is None
        or capture_validation_error is not None
    ):
        return "failed"
    return "success"


def _hosted_task(session: RunSession, sealed: SealedReview, diff: str) -> dict[str, Any]:
    revision = sealed.subject
    return {
        "analyzed_revision": {
            "head_sha": revision.head_sha,
            "merge_base_sha": revision.merge_base_sha,
            "diff_key": revision.diff_key,
        },
        "diff": diff,
        "diff_sha256": hashlib.sha256(diff.encode()).hexdigest(),
        "changed_files": changed_files(diff),
        "input_scope": "committed",
        "dirty_tracked": None,
        "untracked_files_included": False,
        "repository": repository(session, session.target.repo),
        "pr": {"number": session.target.pr_number, "repo": session.target.repo},
    }


def _bind_immutable_input(
    task: dict[str, Any], immutable_input: ImmutableReviewInput, sealed: SealedReview
) -> dict[str, Any]:
    """Point ``task`` at the immutable input's origin and return that input's provenance."""
    frozen = immutable_input.to_dict()
    origin, built = frozen["provenance"], frozen["materialization"]
    task["analyzed_revision"]["pr_base_sha"] = origin["requested_base_sha"]
    task |= {
        "repository": {"repo_slug": origin["repository"], "remote_url": None, "host": None},
        "pr": {"number": origin["pr_number"], "repo": origin["repository"]},
        "dirty_tracked": False,
    }
    return {
        "schema_version": frozen["schema_version"],
        "envelope_sha256": hashlib.sha256(immutable_input.json_text.encode("utf-8")).hexdigest(),
        **{key: built[key] for key in _MATERIALIZATION_KEYS},
        "repository": origin["repository"],
        "pr_number": origin["pr_number"],
        **{f"original_{key}": origin[key] for key in ("head_sha", "requested_base_sha", "comparison_base_sha")},
        "historical_context": sealed.settings.get("historical_context"),
    }


def hosted_run_record_envelope(
    *,
    run_id: str,
    sealed: SealedReview,
    diff: str,
    target_dir: Path,
    session: RunSession,
    identity: ManifestRunIdentity | None,
    selected: RunWriteSnapshot | None,
    is_partial: bool,
    capture_validation_error: BaseException | None = None,
    immutable_input: ImmutableReviewInput | None = None,
    cancellation: BaseException | None = None,
    unsupported: BaseException | None = None,
    claim_provenance: ClaimProvenance | None = None,
) -> Record:
    """Line 1 of a hosted committed-review record."""
    from daydream.committed_review_telemetry import hosted_findings_value  # noqa: PLC0415
    from daydream.findings import classify_committed_findings  # noqa: PLC0415

    task = _hosted_task(session, sealed, diff)
    immutable = None if immutable_input is None else _bind_immutable_input(task, immutable_input, sealed)
    git = session.work.captured_source.git if session.work.captured_source is not None else GitRepo(target_dir)
    items = classify_committed_findings(git, sealed, snapshot_diff=diff)
    trajectory = "unproduced" if selected is None else "partial" if is_partial else "complete"
    outcome = _hosted_outcome(
        sealed,
        selected=selected,
        capture_validation_error=capture_validation_error,
        cancellation=cancellation,
        unsupported=unsupported,
    )
    return record(
        session,
        run_id=run_id,
        selected=selected,
        outcome=outcome,
        provenance=provenance(
            session,
            identity,
            flow="committed-review",
            phases=("review", "arbiter"),
            hosted_policy=sealed.settings.get("hosted_policy"),
            immutable_input=immutable,
        ),
        completeness={"artifact_acquisition": "complete", "trajectory": trajectory, "terminal_review": "available"},
        original_task=evidence(task),
        final_state=evidence({"head_sha": sealed.subject.head_sha}),
        recommended_patch=evidence(None),
        verification=evidence(None),
        trajectories=trajectory_section(selected, trajectory, failed=capture_validation_error is not None),
        findings=evidence(hosted_findings_value(items, sealed, claim_provenance)),
    )

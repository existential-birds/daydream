"""Hosted committed-review run records: one envelope built from the sealed review, streamed to a staging file."""

from __future__ import annotations

import hashlib
from dataclasses import dataclass
from typing import TYPE_CHECKING, Literal, get_args

from daydream.diff_parser import changed_files
from daydream.git.repo import GitRepo
from daydream.run_record.capture import documents, evidence, provenance, record, repository, trajectory_section
from daydream.run_record.stream import write_run_record_stream

if TYPE_CHECKING:
    from pathlib import Path

    from pydantic import JsonValue

    from daydream.committed_review_model import SealedReview
    from daydream.committed_review_telemetry import ClaimProvenance
    from daydream.evidence.documents import RunWriteSnapshot
    from daydream.immutable_review import ImmutableReviewInput
    from daydream.run_record.capture import ManifestRunIdentity
    from daydream.run_record.model import JsonObject, Outcome
    from daydream.run_session import RunSession

type MaterializationKey = Literal["kind", "head_sha", "requested_base_sha", "comparison_base_sha", "head_tree_sha",
                                  "comparison_tree_sha", "review_diff_key", "bundle_sha256"]
_MATERIALIZATION_KEYS: tuple[MaterializationKey, ...] = get_args(MaterializationKey.__value__)


@dataclass(frozen=True)
class HostedRun:
    """One sealed committed review and the faults that ended it, as its run record reports them."""

    sealed: SealedReview
    diff: str
    session: RunSession
    identity: ManifestRunIdentity | None
    selected: RunWriteSnapshot | None
    immutable_input: ImmutableReviewInput | None = None
    claim_provenance: ClaimProvenance | None = None
    cancelled: bool = False
    unsupported: bool = False
    capture_failed: bool = False

    @property
    def is_partial(self) -> bool:
        """Whether the run's evidence stops short of a complete sealed trajectory."""
        return (self.cancelled or self.unsupported or self.capture_failed or self.selected is None
                or self.selected.status == "partial" or self.sealed.terminal_result.pipeline_state == "cancelled")

    @property
    def outcome(self) -> Outcome:
        terminal = self.sealed.terminal_result
        if self.cancelled or terminal.pipeline_state == "cancelled":
            return "interrupted"
        if self.unsupported or self.capture_failed or self.selected is None or "failed" in (
                terminal.pipeline_state, terminal.analysis_state):
            return "failed"
        return "success"


def stage_hosted_run_record(dst: Path, run: HostedRun) -> bool:
    """Stream a hosted committed-review record to ``dst``; return whether its trajectory documents are inside.

    A partial run whose documents fail to stream degrades to a ``failed`` trajectory section.
    """
    envelope = hosted_run_record_envelope(run)
    if run.selected is None:
        write_run_record_stream(dst, envelope)
        return False
    try:
        write_run_record_stream(dst, envelope, documents(run.selected, run.sealed.run_id))
    except ValueError, OSError:
        if not run.is_partial:
            raise
        completeness = envelope["completeness"]
        assert isinstance(completeness, dict)
        write_run_record_stream(dst, {
            **envelope, "trajectories": {"status": "failed", "value": None, "reason": "partial_evidence_unavailable"},
            "completeness": {**completeness, "trajectory": "failed"}})
        return False
    return True


def _task(run: HostedRun) -> tuple[JsonObject, JsonValue]:
    """The reviewed input, pointed at the immutable input's origin when present, and that input's provenance."""
    session, revision, diff = run.session, run.sealed.subject, run.diff
    analyzed: JsonObject = {"head_sha": revision.head_sha, "merge_base_sha": revision.merge_base_sha,
                            "diff_key": revision.diff_key}
    task: JsonObject = {
        "analyzed_revision": analyzed, "diff": diff, "diff_sha256": hashlib.sha256(diff.encode()).hexdigest(),
        "changed_files": list(changed_files(diff)), "input_scope": "committed", "dirty_tracked": None,
        "untracked_files_included": False, "repository": repository(session, session.target.repo),
        "pr": {"number": session.target.pr_number, "repo": session.target.repo},
    }
    if run.immutable_input is None:
        return task, None
    frozen = run.immutable_input.to_dict()
    origin, built = frozen["provenance"], frozen["materialization"]
    analyzed["pr_base_sha"] = origin["requested_base_sha"]
    task |= {"repository": {"repo_slug": origin["repository"], "remote_url": None, "host": None},
             "pr": {"number": origin["pr_number"], "repo": origin["repository"]}, "dirty_tracked": False}
    return task, {
        "schema_version": frozen["schema_version"],
        "envelope_sha256": hashlib.sha256(run.immutable_input.json_text.encode("utf-8")).hexdigest(),
        **{key: built[key] for key in _MATERIALIZATION_KEYS},
        "repository": origin["repository"], "pr_number": origin["pr_number"],
        **{f"original_{key}": origin[key] for key in ("head_sha", "requested_base_sha", "comparison_base_sha")},
        "historical_context": run.sealed.settings.get("historical_context"),
    }


def hosted_run_record_envelope(run: HostedRun) -> JsonObject:
    """Line 1 of a hosted committed-review record."""
    from daydream.committed_review_telemetry import hosted_findings_value  # noqa: PLC0415
    from daydream.findings import classify_committed_findings  # noqa: PLC0415

    session, sealed, selected = run.session, run.sealed, run.selected
    task, immutable = _task(run)
    captured = session.work.captured_source
    items = classify_committed_findings(captured.git if captured is not None else GitRepo(session.work.repo),
                                        sealed, snapshot_diff=run.diff)
    trajectory = "unproduced" if selected is None else "partial" if run.is_partial else "complete"
    run_provenance = provenance(session, run.identity, flow="committed-review", phases=("review", "arbiter"),
                                hosted_policy=sealed.settings.get("hosted_policy"), immutable_input=immutable)
    return record(
        session, run_id=sealed.run_id, selected=selected, outcome=run.outcome, provenance=run_provenance,
        completeness={"artifact_acquisition": "complete", "trajectory": trajectory, "terminal_review": "available"},
        original_task=evidence(task), final_state=evidence({"head_sha": sealed.subject.head_sha}),
        recommended_patch=evidence(None), verification=evidence(None),
        trajectories=trajectory_section(selected, trajectory, failed=run.capture_failed),
        findings=evidence(hosted_findings_value(items, sealed, run.claim_provenance)),
    )

"""Serialize exposed run evidence directly from the joined immutable boundary."""

from __future__ import annotations

import hashlib
import json
from collections.abc import Callable
from dataclasses import asdict
from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal
from urllib.parse import urlparse

from daydream.artifacts.models import ArtifactTreeSnapshot, ArtifactVisibilityError
from daydream.clock import now_iso_utc
from daydream.committed_review_telemetry import ClaimProvenance, hosted_findings_value
from daydream.deep.records import item_source_uids
from daydream.diff_parser import changed_files
from daydream.git.models import GitError, RepoProvenance
from daydream.git.repo import GitRepo
from daydream.observability.runtime import current_run_trace_id
from daydream.producer_provenance import apply_telemetry_provenance, resolve_record_trace_id
from daydream.review_publish.models import ReviewFinding
from daydream.run_spec import flow_label

if TYPE_CHECKING:
    from daydream.artifacts.session import ArtifactSession
    from daydream.committed_review_model import SealedReview
    from daydream.evidence.documents import RunWriteSnapshot
    from daydream.immutable_review import ImmutableReviewInput
    from daydream.run_artifacts import ManifestRunIdentity, _RunArtifacts
    from daydream.run_session import RunSession


def _remote_identity(remote: str) -> tuple[str | None, str | None]:
    """A remote's github.com ``owner/name`` (else None) and its credential-free canonical URL."""
    provenance = RepoProvenance.from_remote_url(remote)
    if provenance is None:
        return None, None
    return (None if provenance.repository is None else provenance.repository.slug), provenance.url


def retain_original_task(
    run_artifacts: _RunArtifacts, *, session: RunSession, analyzed_revision: dict[str, Any], diff: str,
) -> None:
    """Retain producer endpoints and complete input before any model work."""
    work, target = session.work, session.target
    remote = work.source_git.remote_url()
    slug, canonical = _remote_identity(remote) if remote else (None, None)
    captured = work.captured_source
    local = captured is not None and captured.source_id is not None
    dirty_tracked: bool | None = None
    if captured is None:
        try:
            dirty_tracked = GitRepo(work.repo).has_worktree_edits()
        except GitError:
            pass
    # An accepted capture has its own index. Live checkout status after that
    # boundary cannot attest whether accepted working bytes were dirty.
    run_artifacts.capture.original_task = {
        "analyzed_revision": analyzed_revision,
        "diff": diff,
        "diff_sha256": hashlib.sha256(diff.encode()).hexdigest(),
        "repository": {"repo_slug": slug, "remote_url": canonical,
                       "host": urlparse(canonical).hostname if canonical else None},
        "pr": {"number": target.pr_number if work.review_pr is None else work.review_pr.number,
               "repo": target.repo if work.review_pr is None else f'{work.review_pr.owner}/{work.review_pr.repo}'},
        "changed_files": changed_files(diff),
        "input_scope": ("captured_working" if local else "committed" if captured is not None
                        else "committed_and_tracked_worktree"),
        "dirty_tracked": dirty_tracked,
        "untracked_files_included": local,
    }


def collect_verification(deep: Path, read_json: Callable[[Path], Any]) -> dict[str, Any]:
    """Read existing verification artifacts; callers own acquisition diagnostics.

    This never executes checks or refreshes remote CI. Model verdicts remain raw
    claims, distinct from the host execution attempts and their bound identities.
    """
    verification_names = {"fix-outcomes.json", "test-verdict.json", "fix-footprint.json", "push-verdict.json",
                          "remote-ci-verdict.json"}
    return {path.name: payload for path in sorted(deep.glob("*.json"))
            if path.name in verification_names and (payload := read_json(path)) is not None}


def _recommended_capture(verification: dict[str, Any]) -> object:
    """The post-test capture identity the fix outcomes record for ``recommended.patch``."""
    outcomes = verification.get("fix-outcomes.json")
    return outcomes.get("recommended_capture") if isinstance(outcomes, dict) else None


def capture_run_record(
    *, artifacts: ArtifactTreeSnapshot, artifact_session: ArtifactSession, selected: RunWriteSnapshot | None,
    original_task: dict[str, Any] | None, identity: ManifestRunIdentity | None,
    session: RunSession, outcome: Literal["success", "failed", "interrupted"],
    forbidden_store_roots: tuple[Path, ...] = (),
) -> None:
    """Commit one raw run, without archive reconstruction or trace readback.

    Evidence documents stream into the store one checked read at a time, as their exact OTLP/JSON lines."""
    from daydream.dataset import RUN_SCHEMA_VERSION, LocalRecordStore, portable_evidence_document

    work = session.work
    store_path = session.spec.evidence.store_path or Path.home() / ".daydream" / "dataset"
    resolved_store = store_path.resolve()
    for owned_root in (work.source, work.repo, artifacts.root.parent, *forbidden_store_roots):
        resolved_owned = owned_root.resolve()
        if resolved_store.is_relative_to(resolved_owned) or resolved_owned.is_relative_to(resolved_store):
            raise ValueError("dataset store overlaps a run-owned namespace")

    root = artifacts.root / ".daydream"
    deep = root / "deep"
    review_sources = selected is not None and identity is not None and identity.phases.merge
    acquisition_failures: dict[str, Any] = {}

    def read_json(path: Path) -> Any:
        try:
            text = path.read_text(encoding="utf-8")
        except (OSError, UnicodeError) as exc:
            acquisition_failures[path.name] = {"status": "failed", "reason": type(exc).__name__}
            return None
        try:
            return json.loads(text)
        except (ValueError, RecursionError):
            acquisition_failures[path.name] = {"status": "failed", "reason": "malformed_json", "raw_text": text}
            return None

    merged_path = deep / "merged-items.json"
    merged = read_json(merged_path) if review_sources and merged_path.is_file() else None
    items = merged.get("items") if isinstance(merged, dict) else None
    if merged is not None and not isinstance(items, list):
        acquisition_failures[merged_path.name] = {"status": "failed", "reason": "malformed_shape", "raw_json": merged}
        merged = None
    items = items if isinstance(items, list) else []
    canonical_items = []
    for item in items:
        finding = ReviewFinding.from_item(item) if isinstance(item, dict) else None
        if finding is None or not isinstance(item.get("item_uid"), str) or not item["item_uid"]:
            acquisition_failures[merged_path.name] = {
                "status": "failed", "reason": "malformed_shape", "raw_json": merged,
            }
            continue
        canonical_items.append({**item, "body": finding.body, "source_uids": item_source_uids(item),
                                "fingerprint": finding.fingerprint})
    coverage_path = deep / "review-coverage.json"
    coverage = read_json(coverage_path) if review_sources and coverage_path.is_file() else None
    verification = collect_verification(deep, read_json) if review_sources else {}
    patch_path = root / "recommended.patch"
    patch = patch_path.read_text(encoding="utf-8") if review_sources and patch_path.is_file() else None
    try:
        code_workspace = artifact_session.code_workspace
        final_head = (work.head_sha if work.captured_source is not None else
                      code_workspace.run(GitRepo(code_workspace.path).head_sha))
    except (ArtifactVisibilityError, GitError):
        final_head = None
    provenance: dict[str, Any] = {
        "repository_context": {"branch": work.head_branch, "base_branch": work.base_branch,
                               "source_path": str(work.source)},
        "effective_configuration": None if identity is None else asdict(identity),
        "flow": flow_label(session.spec.mode),
        **({"profile": _profile_metadata(session)} if identity is not None else {}),
        "resolved_phases": session.models.phase_settings(("review", "arbiter", "verify", "fix", "test")),
        "file_configuration": session.repo.model_dump(mode="json", by_alias=True),
        "collection_diagnostics": acquisition_failures,
    }
    apply_telemetry_provenance(provenance, telemetry := session.spec.evidence.telemetry)
    def evidence(value: Any, *, failed: bool = False, absent: str = "unproduced") -> dict[str, Any]:
        return {"status": "available" if value is not None else "failed" if failed else absent, "value": value}

    documents = None if selected is None else (
        portable_evidence_document(document.validated(artifacts.session_id)[0],
                                   trajectory_id=document.trajectory_id, session_id=artifacts.session_id)
        for document in selected.documents
    )
    LocalRecordStore(store_path).commit_run({"schema_version": RUN_SCHEMA_VERSION,
        "run_id": artifacts.session_id, "captured_at": selected.cutoff_at if selected else now_iso_utc(),
        "trace_id": resolve_record_trace_id(current_run_trace_id(), telemetry),
        "outcome": outcome, "original_task": evidence(original_task, absent="unavailable"),
        "final_state": evidence({"head_sha": final_head, **(
            {'source_id': work.captured_source.source_id}
            if work.captured_source is not None and work.captured_source.source_id is not None else {})}),
        "recommended_patch": evidence({
            "patch": patch, "sha256": hashlib.sha256(patch.encode()).hexdigest(),
            "capture": _recommended_capture(verification),
        } if patch is not None else None),
        "trajectories": evidence({"root_trajectory_id": selected.root_trajectory_id,
            "status": selected.status, "cutoff_at": selected.cutoff_at} if selected is not None else None),
        "findings": evidence({"items": canonical_items, "terminal_coverage": coverage}
            if merged is not None or coverage is not None else None,
            failed="merged-items.json" in acquisition_failures),
        "verification": evidence(verification or None, failed="fix-outcomes.json" in acquisition_failures),
        "provenance": provenance,
        "completeness": {"artifact_acquisition": "failed" if acquisition_failures else "complete",
            "trajectory": "unproduced" if selected is None else selected.status,
            "terminal_review": "unproduced" if coverage is None else "available"},
    }, documents)


def _profile_metadata(session: RunSession) -> dict[str, Any]:
    """The resolved review profile's identity as recorded in run provenance."""
    profile = session.profile
    return {"profile_schema_version": profile.profile.schema_version, "profile_name": profile.name,
            "profile_source_kind": profile.source_kind, "profile_digest": profile.digest}


def build_hosted_run_record_envelope(
    *,
    run_id: str,
    sealed: SealedReview,
    diff: str,
    target_dir: Path,
    session: RunSession,
    identity: ManifestRunIdentity | None,
    selected: RunWriteSnapshot | None,
    capture_validation_error: BaseException | None = None,
    immutable_input: ImmutableReviewInput | None = None,
    cancellation: BaseException | None = None,
    unsupported: BaseException | None = None,
    is_partial: bool,
    claim_provenance: ClaimProvenance | None = None,
) -> dict[str, Any]:
    """Build line 1 of a hosted committed-review ``daydream.run.v6`` record."""
    work = session.work
    from daydream.dataset import RUN_SCHEMA_VERSION
    from daydream.findings import classify_committed_findings
    from daydream.git.repo import GitRepo

    terminal = sealed.terminal_result.model_dump(mode="json")
    if cancellation is not None or terminal["pipeline_state"] == "cancelled":
        outcome: Literal["success", "failed", "interrupted"] = "interrupted"
    elif (
        unsupported is not None
        or terminal["pipeline_state"] == "failed"
        or terminal["analysis_state"] == "failed"
        or selected is None
        or capture_validation_error is not None
    ):
        outcome = "failed"
    else:
        outcome = "success"

    revision = sealed.subject.model_dump(mode="json")
    analyzed_revision: dict[str, Any] = {
        "head_sha": revision["head_sha"],
        "merge_base_sha": revision["merge_base_sha"],
        "diff_key": revision["diff_key"],
    }
    imm_dict = None if immutable_input is None else immutable_input.to_dict()
    if imm_dict is not None:
        imm_prov = imm_dict["provenance"]
        imm_mat = imm_dict["materialization"]
        analyzed_revision["pr_base_sha"] = imm_prov["requested_base_sha"]
        repository = {
            "repo_slug": imm_prov["repository"],
            "remote_url": None,
            "host": None,
        }
        pr_info: dict[str, Any] = {
            "number": imm_prov["pr_number"],
            "repo": imm_prov["repository"],
        }
    else:
        remote = work.source_git.remote_url()
        slug, canonical = _remote_identity(remote) if remote else (session.target.repo, None)
        repository = {
            "repo_slug": slug,
            "remote_url": canonical,
            "host": urlparse(canonical).hostname if canonical else None,
        }
        pr_info = {
            "number": session.target.pr_number,
            "repo": session.target.repo,
        }

    original_task = {
        "status": "available",
        "value": {
            "analyzed_revision": analyzed_revision,
            "diff": diff,
            "diff_sha256": hashlib.sha256(diff.encode()).hexdigest(),
            "repository": repository,
            "pr": pr_info,
            "changed_files": changed_files(diff),
            "input_scope": "committed",
            "dirty_tracked": False if imm_dict is not None else None,
            "untracked_files_included": False,
        },
        "reason": None,
    }

    if selected is not None:
        trajectories: dict[str, Any] = {
            "status": "available",
            "value": {
                "root_trajectory_id": selected.root_trajectory_id,
                "status": "partial" if is_partial else "complete",
                "cutoff_at": selected.cutoff_at,
            },
            "reason": None,
        }
    else:
        trajectories = {
            "status": "failed" if capture_validation_error is not None else "unproduced",
            "value": None,
            "reason": None,
        }

    git = work.captured_source.git if work.captured_source is not None else GitRepo(target_dir)
    canonical_items = classify_committed_findings(git, sealed, snapshot_diff=diff)

    profile_meta = _profile_metadata(session)

    imm_provenance: dict[str, Any] | None = None
    if imm_dict is not None:
        assert immutable_input is not None
        imm_prov = imm_dict["provenance"]
        imm_mat = imm_dict["materialization"]
        imm_provenance = {
            "schema_version": imm_dict["schema_version"],
            "envelope_sha256": hashlib.sha256(immutable_input.json_text.encode("utf-8")).hexdigest(),
            "kind": imm_mat["kind"],
            "repository": imm_prov["repository"],
            "pr_number": imm_prov["pr_number"],
            "head_sha": imm_mat["head_sha"],
            "requested_base_sha": imm_mat["requested_base_sha"],
            "comparison_base_sha": imm_mat["comparison_base_sha"],
            "head_tree_sha": imm_mat["head_tree_sha"],
            "comparison_tree_sha": imm_mat["comparison_tree_sha"],
            "review_diff_key": imm_mat["review_diff_key"],
            "bundle_sha256": imm_mat["bundle_sha256"],
            "original_head_sha": imm_prov["head_sha"],
            "original_requested_base_sha": imm_prov["requested_base_sha"],
            "original_comparison_base_sha": imm_prov["comparison_base_sha"],
            "historical_context": sealed.settings.get("historical_context"),
        }

    telemetry = session.spec.evidence.telemetry
    provenance: dict[str, Any] = {
        "repository_context": {"branch": work.head_branch, "base_branch": work.base_branch,
                               "source_path": str(work.source)},
        "effective_configuration": None if identity is None else asdict(identity),
        "flow": "committed-review",
        "profile": profile_meta,
        "resolved_phases": session.models.phase_settings(("review", "arbiter")),
        "hosted_policy": sealed.settings.get("hosted_policy"),
        "immutable_input": imm_provenance,
        "collection_diagnostics": {},
    }
    apply_telemetry_provenance(provenance, telemetry)
    findings_value = hosted_findings_value(canonical_items, sealed, claim_provenance)

    return {
        "schema_version": RUN_SCHEMA_VERSION,
        "run_id": run_id,
        "captured_at": selected.cutoff_at if selected is not None else now_iso_utc(),
        "trace_id": resolve_record_trace_id(current_run_trace_id(), telemetry),
        "outcome": outcome,
        "original_task": original_task,
        "final_state": {"status": "available", "value": {"head_sha": revision["head_sha"]}, "reason": None},
        "recommended_patch": {"status": "unproduced", "value": None, "reason": None},
        "trajectories": trajectories,
        "findings": {"status": "available", "value": findings_value, "reason": None},
        "verification": {"status": "unproduced", "value": None, "reason": None},
        "provenance": provenance,
        "completeness": {
            "artifact_acquisition": "complete",
            "trajectory": "unproduced" if selected is None else ("partial" if is_partial else "complete"),
            "terminal_review": "available",
        },
    }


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
    capture_validation_error: BaseException | None = None,
    immutable_input: ImmutableReviewInput | None = None,
    cancellation: BaseException | None = None,
    unsupported: BaseException | None = None,
    is_partial: bool,
    claim_provenance: ClaimProvenance | None = None,
) -> bool:
    """Stream a hosted ``daydream.run.v6`` JSONL record to ``dst`` without LocalRecordStore or Hub.

    Returns ``True`` when ``selected.documents`` were streamed into the record, or ``False`` when
    ``selected is None`` or a partial run degraded to ``trajectories.status = "failed"``.
    """
    from daydream.dataset import portable_evidence_document, write_run_record_stream

    envelope = build_hosted_run_record_envelope(
        run_id=run_id, sealed=sealed, diff=diff, target_dir=target_dir, session=session, identity=identity,
        selected=selected, capture_validation_error=capture_validation_error, immutable_input=immutable_input,
        cancellation=cancellation, unsupported=unsupported, is_partial=is_partial, claim_provenance=claim_provenance,
    )
    if selected is None:
        write_run_record_stream(dst, envelope, None, max_record_bytes=None)
        return False

    documents = (
        portable_evidence_document(
            document.validated(run_id)[0],
            trajectory_id=document.trajectory_id,
            session_id=run_id,
        )
        for document in selected.documents
    )
    if not is_partial:
        write_run_record_stream(dst, envelope, documents, max_record_bytes=None)
        return True

    try:
        write_run_record_stream(dst, envelope, documents, max_record_bytes=None)
    except (ValueError, OSError):
        degraded = {
            **envelope,
            "trajectories": {
                "status": "failed",
                "value": None,
                "reason": "partial_evidence_unavailable",
            },
            "completeness": {
                **envelope["completeness"],
                "trajectory": "failed",
            },
        }
        write_run_record_stream(dst, degraded, None, max_record_bytes=None)
        return False
    return True


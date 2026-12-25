"""Capture: build a run record from a run's frozen boundary, with its producer provenance, and commit or stage it.

Local runs commit into the run-shard store; hosted committed reviews stream one record to a staging file.
Each fallible producer field reports ``unknown`` rather than fabricating a value or aborting capture.
"""

from __future__ import annotations

import hashlib
import json
import os
from contextlib import suppress
from dataclasses import asdict, dataclass
from importlib.metadata import distribution
from pathlib import Path
from typing import TYPE_CHECKING, Literal, get_args
from urllib.parse import urlparse

import daydream
from daydream.artifacts.storage import ArtifactVisibilityError
from daydream.clock import now_iso_utc
from daydream.config import DISTRIBUTION_NAME
from daydream.diff_parser import changed_files
from daydream.evidence.models import plain_json
from daydream.git.models import GitError, RepoProvenance
from daydream.git.repo import GitRepo
from daydream.observability.runtime import current_run_trace_id
from daydream.redaction import redact_structured_text
from daydream.run_record.model import RUN_SCHEMA_VERSION, JsonObject, Outcome, portable_evidence_document
from daydream.run_record.stream import CommitResult, commit_run, write_run_record_stream

if TYPE_CHECKING:
    from collections.abc import Callable, Iterator, Mapping

    from pydantic import JsonValue

    from daydream.artifacts.session import ArtifactSession, ArtifactTreeSnapshot
    from daydream.committed_review_model import SealedReview
    from daydream.evidence.journal import RunWriteSnapshot
    from daydream.review_engine import ClaimProvenance
    from daydream.review_result import ImmutableReviewInput
    from daydream.run_session import RunSession
    from daydream.run_spec import ProducerProvenanceOverride, RunTelemetryIdentity


def _install_source() -> str:  # editable, git, package or unknown; never raises
    try:
        direct_url = distribution(DISTRIBUTION_NAME).read_text("direct_url.json")
        if direct_url is None:
            return "package"
        info = json.loads(direct_url)
        return "editable" if (info.get("dir_info") or {}).get("editable") else "git" if info.get("vcs_info") else (
            "unknown")
    except Exception:  # noqa: BLE001 - an unknown install source never fails capture
        return "unknown"


def capture_producer_provenance(overrides: ProducerProvenanceOverride | None = None) -> dict[str, JsonValue]:
    """Describe the Daydream executable that produced a record, separately from the reviewed repository."""
    repo = GitRepo(Path(daydream.__file__).parent)
    try:
        commit = (overrides and overrides.commit) or repo.head_sha()
    except GitError:
        commit = "unknown"
    try:
        dirty: bool | str = bool(repo.status_porcelain())
    except GitError:
        dirty = "unknown"
    return {
        "version": daydream.__version__,
        "install_source": redact_structured_text((overrides and overrides.install_source) or _install_source()),
        "commit": redact_structured_text(commit), "dirty": dirty,
        "container_digest": redact_structured_text(os.environ.get("DAYDREAM_IMAGE_DIGEST") or "unknown"),
        **({} if overrides is None else overrides.model_dump(include={"wheel_sha256", "runtime_sha256"},
                                                             exclude_none=True)),
    }


def _labels(telemetry: RunTelemetryIdentity) -> dict[str, str]:
    return {key: redact_structured_text(value) for key, value in
            (("attempt_id", telemetry.attempt_id), ("job_id", telemetry.job_id)) if value is not None}


def telemetry_provenance(telemetry: RunTelemetryIdentity | None) -> dict[str, JsonValue]:
    """Redacted producer and optional attempt/job/trace identity for the line-1 run-envelope provenance."""
    fields: dict[str, JsonValue] = {
        "producer": capture_producer_provenance(None if telemetry is None else telemetry.producer)}
    if telemetry is not None:
        fields.update(_labels(telemetry))
        if telemetry.trace_id is not None:
            fields["external_trace_id"] = telemetry.trace_id
    return fields


def open_telemetry_fields(
    telemetry: RunTelemetryIdentity | None, *, is_root: bool,
) -> tuple[dict[str, str], dict[str, JsonValue]]:
    """Return ``(resource_attrs, open_extra)`` for OTLP evidence headers and open records."""
    if telemetry is None:
        return {}, {}
    labels = _labels(telemetry)
    extra: dict[str, JsonValue] = {**labels}
    if telemetry.effective_trace_id is not None:
        extra["trace_id"] = telemetry.effective_trace_id
    if is_root:
        extra["producer"] = capture_producer_provenance(telemetry.producer)
    return {f"daydream.{key.removesuffix('_id')}.id": value for key, value in labels.items()}, extra


@dataclass(frozen=True)
class RunPhaseCapabilities:
    merge: bool
    fix: bool
    test: bool
    push: bool
    remote_ci: bool


@dataclass(frozen=True)
class RunProfileIdentity:
    schema_version: int
    name: str
    source_kind: str
    digest: str


@dataclass(frozen=True)
class ManifestRunIdentity:
    """Effective non-recorder identity recorded as a run's effective configuration."""

    backend: str
    review_backend: str | None
    review_model: str | None
    fix_backend: str | None
    test_backend: str | None
    review_only: bool
    profile: RunProfileIdentity
    phases: RunPhaseCapabilities


def repository(session: RunSession, no_remote_slug: str | None = None) -> JsonObject:
    remote = session.work.source_git.remote_url()
    provenance = RepoProvenance.from_remote_url(remote) if remote else None
    if provenance is None:
        return {"repo_slug": None if remote else no_remote_slug, "remote_url": None, "host": None}
    slug = None if provenance.repository is None else provenance.repository.slug
    return {"repo_slug": slug, "remote_url": provenance.url, "host": urlparse(provenance.url).hostname}


def original_task_value(session: RunSession, *, analyzed_revision: Mapping[str, object], diff: str,
                        ) -> dict[str, object]:
    """The complete reviewed input, retained before any model work."""
    work, target, captured, pr = session.work, session.target, session.work.captured_source, session.work.review_pr
    local = captured is not None and captured.source_id is not None
    dirty_tracked: bool | None = None
    if captured is None:  # an accepted capture has its own index; live status cannot attest its bytes
        with suppress(GitError):
            dirty_tracked = GitRepo(work.repo).has_worktree_edits()
    scope = "captured_working" if local else "committed" if captured is not None else "committed_and_tracked_worktree"
    return {
        "analyzed_revision": analyzed_revision, "diff": diff, "diff_sha256": hashlib.sha256(diff.encode()).hexdigest(),
        "repository": repository(session),
        "pr": {"number": target.pr_number, "repo": target.repo} if pr is None
        else {"number": pr.number, "repo": f"{pr.owner}/{pr.repo}"},
        "changed_files": list(changed_files(diff)), "input_scope": scope, "dirty_tracked": dirty_tracked,
        "untracked_files_included": local,
    }


def evidence(value: JsonValue, *, failed: bool = False, absent: str = "unproduced") -> JsonObject:
    return {"status": "available" if value is not None else "failed" if failed else absent, "value": value}


def provenance(
    session: RunSession, identity: ManifestRunIdentity | None, *, flow: str, phases: tuple[str, ...],
    **extra: JsonValue,
) -> JsonObject:
    work, profile = session.work, session.profile
    return {
        "repository_context": {"branch": work.head_branch, "base_branch": work.base_branch,
                               "source_path": str(work.source)},
        "effective_configuration": None if identity is None else plain_json(asdict(identity)),
        "flow": flow,
        "profile": {"profile_schema_version": profile.profile.schema_version, "profile_name": profile.name,
                    "profile_source_kind": profile.source_kind, "profile_digest": profile.digest},
        "resolved_phases": plain_json(session.models.phase_settings(phases)),
        "collection_diagnostics": {},
        **extra,
        **telemetry_provenance(session.spec.evidence.telemetry),
    }


def record(session: RunSession, *, run_id: str, selected: RunWriteSnapshot | None, outcome: Outcome,
           **sections: JsonValue) -> JsonObject:
    telemetry = session.spec.evidence.telemetry
    return {
        "schema_version": RUN_SCHEMA_VERSION, "run_id": run_id,
        "captured_at": selected.cutoff_at if selected is not None else now_iso_utc(),
        "trace_id": current_run_trace_id() or (None if telemetry is None else telemetry.effective_trace_id),
        "outcome": outcome, **sections,
    }


def documents(selected: RunWriteSnapshot | None, run_id: str) -> Iterator[JsonObject] | None:
    if selected is None:
        return None
    return (portable_evidence_document(document.validated(run_id)[0], trajectory_id=document.trajectory_id,
                                       session_id=run_id) for document in selected.documents)


def trajectory_section(selected: RunWriteSnapshot | None, status: str | None = None, *,
                       failed: bool = False) -> JsonObject:
    return evidence(None if selected is None else {
        "root_trajectory_id": selected.root_trajectory_id, "status": status or selected.status,
        "cutoff_at": selected.cutoff_at}, failed=failed)


_VERIFICATION_NAMES = frozenset(
    {"fix-outcomes.json", "test-verdict.json", "fix-footprint.json", "push-verdict.json", "remote-ci-verdict.json"})


def collect_verification(deep: Path, read_json: Callable[[Path], JsonValue]) -> JsonObject:
    """Read existing verification artifacts as raw claims; this never executes checks or refreshes remote CI."""
    return {path.name: payload for path in sorted(deep.glob("*.json"))
            if path.name in _VERIFICATION_NAMES and (payload := read_json(path)) is not None}


class _ArtifactReader:  # reads a run's review artifacts, recording each acquisition failure by file name
    def __init__(self, root: Path) -> None:
        self.deep, self.patch_path = root / "deep", root / "recommended.patch"
        self.failures: JsonObject = {}

    def read_json(self, path: Path) -> JsonValue:
        try:
            text = path.read_text(encoding="utf-8")
        except (OSError, UnicodeError) as exc:
            self.failures[path.name] = {"status": "failed", "reason": type(exc).__name__}
            return None
        try:
            value: JsonValue = json.loads(text)
        except ValueError, RecursionError:
            self.failures[path.name] = {"status": "failed", "reason": "malformed_json", "raw_text": text}
            return None
        return value

    def optional(self, path: Path) -> JsonValue:
        return self.read_json(path) if path.is_file() else None

    def findings(self) -> list[JsonValue] | None:
        """Canonical merged findings, or ``None`` when absent or malformed (recorded as a failure)."""
        from daydream.review_publish.models import ReviewFinding  # noqa: PLC0415
        from daydream.review_result import item_source_uids  # noqa: PLC0415

        merged = self.optional(self.deep / "merged-items.json")
        if merged is None:
            return None
        items = merged.get("items") if isinstance(merged, dict) else None
        malformed: JsonObject = {"status": "failed", "reason": "malformed_shape", "raw_json": merged}
        if not isinstance(items, list):
            self.failures["merged-items.json"] = malformed
            return None
        canonical: list[JsonValue] = []
        for item in items:
            finding = ReviewFinding.from_item(item) if isinstance(item, dict) else None
            uid = item.get("item_uid") if isinstance(item, dict) else None
            if finding is None or not isinstance(item, dict) or not isinstance(uid, str) or not uid:
                self.failures["merged-items.json"] = malformed
                continue
            canonical.append({**item, "body": finding.body, "source_uids": list(item_source_uids(item)),
                              "fingerprint": finding.fingerprint})
        return canonical

    @staticmethod
    def _is_no_diff(coverage: JsonValue) -> bool:
        phases = coverage.get("phases") if isinstance(coverage, dict) else None
        entry = phases.get("no_diff") if isinstance(phases, dict) else None
        return isinstance(entry, dict) and entry.get("status") == "complete"

    def sections(self) -> tuple[JsonObject, bool]:
        """The findings, verification and recommended-patch sections, and whether terminal coverage exists."""
        items, coverage = self.findings(), self.optional(self.deep / "review-coverage.json")
        verification = collect_verification(self.deep, self.read_json)
        recommended: JsonValue = None
        if self.patch_path.is_file():
            patch = self.patch_path.read_text(encoding="utf-8")
            outcomes = verification.get("fix-outcomes.json")
            recommended = {"patch": patch, "sha256": hashlib.sha256(patch.encode()).hexdigest(),
                           "capture": outcomes.get("recommended_capture") if isinstance(outcomes, dict) else None}
        invalid_projection = isinstance(coverage, dict) and coverage.get("projection_valid") is False
        missing_items = (items is None and isinstance(coverage, dict)
                         and coverage.get("projection_valid") is True and not self._is_no_diff(coverage))
        if invalid_projection:
            self.failures.setdefault("merged-items.json", {"status": "failed", "reason": "invalid_projection"})
        elif missing_items:
            self.failures.setdefault("merged-items.json", {"status": "failed", "reason": "missing_artifact"})
        findings = None if invalid_projection or missing_items or (items is None and coverage is None) else {
            "items": items or [], "terminal_coverage": coverage}
        return {
            "recommended_patch": evidence(recommended),
            "findings": evidence(findings, failed="merged-items.json" in self.failures),
            "verification": evidence(verification or None, failed="fix-outcomes.json" in self.failures),
        }, coverage is not None


def default_store_path() -> Path:
    return Path.home() / ".daydream" / "dataset"


def _final_state(session: RunSession, artifact_session: ArtifactSession) -> JsonObject:
    work, captured = session.work, session.work.captured_source
    try:
        workspace = artifact_session.code_workspace
        head = work.head_sha if captured is not None else workspace.run(GitRepo(workspace.path).head_sha)
    except ArtifactVisibilityError, GitError:
        head = None
    source = {} if captured is None or captured.source_id is None else {"source_id": captured.source_id}
    return evidence({"head_sha": head, **source})


def capture_run_record(
    *, artifacts: ArtifactTreeSnapshot, artifact_session: ArtifactSession, original_task: Mapping[str, object] | None,
    identity: ManifestRunIdentity | None, session: RunSession, outcome: Outcome,
) -> CommitResult:
    """Commit one raw run into the local store, streaming each evidence document as one checked read.

    The frozen tree's retained trajectories are the selected evidence; the store must not overlap
    the run's source, repository, artifact tree or private workspace owner."""
    from daydream.run_spec import flow_label  # noqa: PLC0415

    work, selected = session.work, artifacts.trajectories
    store = (session.spec.evidence.store_path or default_store_path()).resolve()
    if any(store.is_relative_to(owned.resolve()) or owned.resolve().is_relative_to(store)
           for owned in (work.source, work.repo, artifacts.root.parent, artifact_session.owner.root)):
        raise ValueError("dataset store overlaps a run-owned namespace")
    reader = _ArtifactReader(artifacts.root / ".daydream")
    review_sources = selected is not None and identity is not None and identity.phases.merge
    sections, terminal = reader.sections() if review_sources else ({
        name: evidence(None) for name in ("recommended_patch", "findings", "verification")}, False)
    run_provenance = provenance(
        session, identity, flow=flow_label(session.spec.mode), phases=("review", "arbiter", "verify", "fix", "test"),
        file_configuration=session.repo.model_dump(mode="json", by_alias=True), collection_diagnostics=reader.failures)
    if identity is None:
        del run_provenance["profile"]
    completeness: JsonObject = {
        "artifact_acquisition": "failed" if reader.failures else "complete",
        "trajectory": "unproduced" if selected is None else selected.status,
        "terminal_review": "available" if terminal else "unproduced",
    }
    run = record(session, run_id=artifacts.session_id, selected=selected, outcome=outcome, **sections,
                 provenance=run_provenance, completeness=completeness,
                 original_task=evidence(None if original_task is None else plain_json(original_task),
                                        absent="unavailable"),
                 final_state=_final_state(session, artifact_session), trajectories=trajectory_section(selected))
    return commit_run(store, run, documents(selected, artifacts.session_id))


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
    """Stream a hosted record to ``dst``; return whether its trajectory documents are inside.

    A partial run whose documents fail to stream degrades to a ``failed`` trajectory section."""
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


def _hosted_task(run: HostedRun) -> tuple[JsonObject, JsonValue]:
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
    from daydream.findings import classify_committed_findings  # noqa: PLC0415
    from daydream.review_engine import hosted_findings_value  # noqa: PLC0415

    session, sealed, selected = run.session, run.sealed, run.selected
    task, immutable = _hosted_task(run)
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

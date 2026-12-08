"""Capture: build a run record from a run's frozen boundary and commit or stage it."""

from __future__ import annotations

import hashlib
import json
from contextlib import suppress
from dataclasses import asdict, dataclass
from typing import TYPE_CHECKING, Any
from urllib.parse import urlparse

from daydream.artifacts.models import ArtifactTreeSnapshot, ArtifactVisibilityError
from daydream.clock import now_iso_utc
from daydream.diff_parser import changed_files
from daydream.git.models import GitError, RepoProvenance
from daydream.git.repo import GitRepo
from daydream.observability.runtime import current_run_trace_id
from daydream.producer_provenance import apply_telemetry_provenance, resolve_record_trace_id

if TYPE_CHECKING:
    from collections.abc import Callable, Iterator
    from pathlib import Path

    from daydream.artifacts.session import ArtifactSession
    from daydream.evidence.documents import RunWriteSnapshot
    from daydream.run_session import RunSession
from daydream.run_record.model import RUN_SCHEMA_VERSION, Outcome, Record, portable_evidence_document
from daydream.run_record.store import CommitResult, commit_run, default_store_path


@dataclass(frozen=True)
class RunPhaseCapabilities:
    """Phases the resolved run can execute."""

    merge: bool
    fix: bool
    test: bool
    push: bool
    remote_ci: bool


@dataclass(frozen=True)
class RunProfileIdentity:
    """Resolved review-profile identity."""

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


def repository(session: RunSession, no_remote_slug: str | None = None) -> dict[str, str | None]:
    remote = session.work.source_git.remote_url()
    provenance = RepoProvenance.from_remote_url(remote) if remote else None
    if provenance is None:
        return {"repo_slug": None if remote else no_remote_slug, "remote_url": None, "host": None}
    slug = None if provenance.repository is None else provenance.repository.slug
    return {"repo_slug": slug, "remote_url": provenance.url, "host": urlparse(provenance.url).hostname}


def original_task_value(session: RunSession, *, analyzed_revision: dict[str, Any], diff: str) -> dict[str, Any]:
    """The complete reviewed input, retained before any model work."""
    work, target = session.work, session.target
    captured = work.captured_source
    local = captured is not None and captured.source_id is not None
    dirty_tracked: bool | None = None
    if captured is None:  # an accepted capture has its own index; live status cannot attest its bytes
        with suppress(GitError):
            dirty_tracked = GitRepo(work.repo).has_worktree_edits()
    pr = work.review_pr
    return {
        "analyzed_revision": analyzed_revision,
        "diff": diff,
        "diff_sha256": hashlib.sha256(diff.encode()).hexdigest(),
        "repository": repository(session),
        "pr": {"number": target.pr_number, "repo": target.repo}
        if pr is None
        else {"number": pr.number, "repo": f"{pr.owner}/{pr.repo}"},
        "changed_files": changed_files(diff),
        "input_scope": "captured_working"
        if local
        else "committed"
        if captured is not None
        else "committed_and_tracked_worktree",
        "dirty_tracked": dirty_tracked,
        "untracked_files_included": local,
    }


def evidence(value: object, *, failed: bool = False, absent: str = "unproduced") -> dict[str, Any]:
    return {"status": "available" if value is not None else "failed" if failed else absent, "value": value}


def provenance(
    session: RunSession, identity: ManifestRunIdentity | None, *, flow: str, phases: tuple[str, ...], **extra: object
) -> dict[str, Any]:
    work, profile = session.work, session.profile
    provenance: dict[str, Any] = {
        "repository_context": {
            "branch": work.head_branch,
            "base_branch": work.base_branch,
            "source_path": str(work.source),
        },
        "effective_configuration": None if identity is None else asdict(identity),
        "flow": flow,
        "profile": {
            "profile_schema_version": profile.profile.schema_version,
            "profile_name": profile.name,
            "profile_source_kind": profile.source_kind,
            "profile_digest": profile.digest,
        },
        "resolved_phases": session.models.phase_settings(phases),
        "collection_diagnostics": {},
        **extra,
    }
    apply_telemetry_provenance(provenance, session.spec.evidence.telemetry)
    return provenance


def record(
    session: RunSession,
    *,
    run_id: str,
    selected: RunWriteSnapshot | None,
    outcome: Outcome,
    provenance: dict[str, Any],
    completeness: dict[str, Any],
    **sections: dict[str, Any],
) -> Record:
    return {
        "schema_version": RUN_SCHEMA_VERSION,
        "run_id": run_id,
        "captured_at": selected.cutoff_at if selected is not None else now_iso_utc(),
        "trace_id": resolve_record_trace_id(current_run_trace_id(), session.spec.evidence.telemetry),
        "outcome": outcome,
        **sections,
        "provenance": provenance,
        "completeness": completeness,
    }


def documents(selected: RunWriteSnapshot | None, run_id: str) -> Iterator[dict[str, Any]] | None:
    return (
        None
        if selected is None
        else (
            portable_evidence_document(
                document.validated(run_id)[0], trajectory_id=document.trajectory_id, session_id=run_id
            )
            for document in selected.documents
        )
    )


def collect_verification(deep: Path, read_json: Callable[[Path], Any]) -> dict[str, Any]:
    """Read existing verification artifacts; callers own acquisition diagnostics.

    This never executes checks or refreshes remote CI. Model verdicts remain raw
    claims, distinct from the host execution attempts and their bound identities.
    """
    return {
        path.name: payload
        for path in sorted(deep.glob("*.json"))
        if path.name in _VERIFICATION_NAMES and (payload := read_json(path)) is not None
    }


_VERIFICATION_NAMES = frozenset(
    {"fix-outcomes.json", "test-verdict.json", "fix-footprint.json", "push-verdict.json", "remote-ci-verdict.json"}
)


def _review_findings(
    deep: Path,
    read_json: Callable[[Path], object],
    failures: dict[str, Any],
) -> list[dict[str, Any]] | None:
    """Canonical merged findings, or ``None`` when absent or malformed (recorded in ``failures``)."""
    from daydream.item_identity import item_source_uids  # noqa: PLC0415
    from daydream.review_publish.models import ReviewFinding  # noqa: PLC0415

    path = deep / "merged-items.json"
    merged = read_json(path) if path.is_file() else None
    items = merged.get("items") if isinstance(merged, dict) else None
    if merged is not None and not isinstance(items, list):
        failures[path.name] = {"status": "failed", "reason": "malformed_shape", "raw_json": merged}
        return None
    canonical = []
    for item in items or []:
        finding = ReviewFinding.from_item(item) if isinstance(item, dict) else None
        if finding is None or not isinstance(item.get("item_uid"), str) or not item["item_uid"]:
            failures[path.name] = {"status": "failed", "reason": "malformed_shape", "raw_json": merged}
            continue
        canonical.append(
            {**item, "body": finding.body, "source_uids": item_source_uids(item), "fingerprint": finding.fingerprint}
        )
    return None if merged is None else canonical


class _ArtifactReader:
    """Reads a run's review artifacts, recording each acquisition failure by file name."""

    def __init__(self) -> None:
        self.failures: dict[str, Any] = {}

    def read_json(self, path: Path) -> object:
        try:
            text = path.read_text(encoding="utf-8")
        except (OSError, UnicodeError) as exc:
            self.failures[path.name] = {"status": "failed", "reason": type(exc).__name__}
            return None
        try:
            return json.loads(text)
        except ValueError, RecursionError:
            self.failures[path.name] = {"status": "failed", "reason": "malformed_json", "raw_text": text}
            return None

    def sections(self, root: Path, *, review_sources: bool) -> dict[str, dict[str, Any]]:
        """The findings, verification and recommended-patch sections, plus terminal-review completeness."""
        deep, patch_path = root / "deep", root / "recommended.patch"
        items = _review_findings(deep, self.read_json, self.failures) if review_sources else None
        coverage_path = deep / "review-coverage.json"
        coverage = self.read_json(coverage_path) if review_sources and coverage_path.is_file() else None
        verification = collect_verification(deep, self.read_json) if review_sources else {}
        patch = patch_path.read_text(encoding="utf-8") if review_sources and patch_path.is_file() else None
        recommended = None
        if patch is not None:
            digest = hashlib.sha256(patch.encode()).hexdigest()
            outcomes = verification.get("fix-outcomes.json")
            capture = outcomes.get("recommended_capture") if isinstance(outcomes, dict) else None
            recommended = {"patch": patch, "sha256": digest, "capture": capture}
        findings = None if items is None and coverage is None else {"items": items or [], "terminal_coverage": coverage}
        return {
            "recommended_patch": evidence(recommended),
            "findings": evidence(findings, failed="merged-items.json" in self.failures),
            "verification": evidence(verification or None, failed="fix-outcomes.json" in self.failures),
            "terminal_review": {"status": "unproduced" if coverage is None else "available"},
        }


def _store_root(session: RunSession, artifacts: ArtifactTreeSnapshot, forbidden: tuple[Path, ...]) -> Path:
    work = session.work
    store = (session.spec.evidence.store_path or default_store_path()).resolve()
    for owned in (work.source, work.repo, artifacts.root.parent, *forbidden):
        if store.is_relative_to(owned.resolve()) or owned.resolve().is_relative_to(store):
            raise ValueError("dataset store overlaps a run-owned namespace")
    return store


def _final_state(session: RunSession, artifact_session: ArtifactSession) -> dict[str, Any]:
    work = session.work
    try:
        workspace = artifact_session.code_workspace
        head = work.head_sha if work.captured_source is not None else workspace.run(GitRepo(workspace.path).head_sha)
    except ArtifactVisibilityError, GitError:
        head = None
    source_id = None if work.captured_source is None else work.captured_source.source_id
    return evidence({"head_sha": head, **({} if source_id is None else {"source_id": source_id})})


def trajectory_section(
    selected: RunWriteSnapshot | None, status: str | None = None, *, failed: bool = False
) -> dict[str, Any]:
    """The trajectories section naming the selected root trajectory and its cutoff."""
    value = None
    if selected is not None:
        value = {
            "root_trajectory_id": selected.root_trajectory_id,
            "status": status or selected.status,
            "cutoff_at": selected.cutoff_at,
        }
    return evidence(value, failed=failed)


def capture_run_record(
    *,
    artifacts: ArtifactTreeSnapshot,
    artifact_session: ArtifactSession,
    selected: RunWriteSnapshot | None,
    original_task: dict[str, Any] | None,
    identity: ManifestRunIdentity | None,
    session: RunSession,
    outcome: Outcome,
    forbidden_store_roots: tuple[Path, ...] = (),
) -> CommitResult:
    """Commit one raw run into the local store, streaming each evidence document as one checked read."""
    from daydream.run_spec import flow_label  # noqa: PLC0415

    store = _store_root(session, artifacts, forbidden_store_roots)
    review_sources = selected is not None and identity is not None and identity.phases.merge
    reader = _ArtifactReader()
    sections = reader.sections(artifacts.root / ".daydream", review_sources=review_sources)
    terminal_review = sections.pop("terminal_review")["status"]
    run_provenance = provenance(
        session,
        identity,
        flow=flow_label(session.spec.mode),
        phases=("review", "arbiter", "verify", "fix", "test"),
        file_configuration=session.repo.model_dump(mode="json", by_alias=True),
        collection_diagnostics=reader.failures,
    )
    if identity is None:
        del run_provenance["profile"]
    completeness = {
        "artifact_acquisition": "failed" if reader.failures else "complete",
        "trajectory": "unproduced" if selected is None else selected.status,
        "terminal_review": terminal_review,
    }
    run = record(
        session,
        run_id=artifacts.session_id,
        selected=selected,
        outcome=outcome,
        provenance=run_provenance,
        completeness=completeness,
        original_task=evidence(original_task, absent="unavailable"),
        final_state=_final_state(session, artifact_session),
        trajectories=trajectory_section(selected),
        **sections,
    )
    return commit_run(store, run, documents(selected, artifacts.session_id))

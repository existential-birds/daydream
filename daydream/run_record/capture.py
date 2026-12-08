"""Capture: build a run record from a run's frozen boundary and commit or stage it."""

from __future__ import annotations

import hashlib
import json
from contextlib import suppress
from dataclasses import asdict, dataclass
from typing import TYPE_CHECKING
from urllib.parse import urlparse

from daydream.artifacts.storage import ArtifactVisibilityError
from daydream.clock import now_iso_utc
from daydream.diff_parser import changed_files
from daydream.evidence.models import plain_json
from daydream.git.models import GitError, RepoProvenance
from daydream.git.repo import GitRepo
from daydream.observability.runtime import current_run_trace_id
from daydream.producer_provenance import telemetry_provenance
from daydream.run_record.model import RUN_SCHEMA_VERSION, JsonObject, Outcome, portable_evidence_document
from daydream.run_record.store import CommitResult, commit_run, default_store_path

if TYPE_CHECKING:
    from collections.abc import Callable, Iterator, Mapping
    from pathlib import Path

    from pydantic import JsonValue

    from daydream.artifacts.session import ArtifactSession, ArtifactTreeSnapshot
    from daydream.evidence.documents import RunWriteSnapshot
    from daydream.run_session import RunSession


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
        "trace_id": current_run_trace_id() or (None if telemetry is None else telemetry.trace_id),
        "outcome": outcome, **sections,
    }


def documents(selected: RunWriteSnapshot | None, run_id: str) -> Iterator[JsonObject] | None:
    if selected is None:
        return None
    return (portable_evidence_document(document.validated(run_id)[0], trajectory_id=document.trajectory_id,
                                       session_id=run_id) for document in selected.documents)


_VERIFICATION_NAMES = frozenset(
    {"fix-outcomes.json", "test-verdict.json", "fix-footprint.json", "push-verdict.json", "remote-ci-verdict.json"})


def collect_verification(deep: Path, read_json: Callable[[Path], JsonValue]) -> JsonObject:
    """Read existing verification artifacts; callers own acquisition diagnostics.

    This never executes checks or refreshes remote CI. Model verdicts remain raw
    claims, distinct from the host execution attempts and their bound identities.
    """
    return {path.name: payload for path in sorted(deep.glob("*.json"))
            if path.name in _VERIFICATION_NAMES and (payload := read_json(path)) is not None}


class _ArtifactReader:
    """Reads a run's review artifacts, recording each acquisition failure by file name."""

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
        from daydream.item_identity import item_source_uids  # noqa: PLC0415
        from daydream.review_publish.models import ReviewFinding  # noqa: PLC0415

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
        findings = None if items is None and coverage is None else {"items": items or [], "terminal_coverage": coverage}
        return {
            "recommended_patch": evidence(recommended),
            "findings": evidence(findings, failed="merged-items.json" in self.failures),
            "verification": evidence(verification or None, failed="fix-outcomes.json" in self.failures),
        }, coverage is not None


def _store_root(session: RunSession, artifacts: ArtifactTreeSnapshot, artifact_session: ArtifactSession) -> Path:
    work = session.work
    store = (session.spec.evidence.store_path or default_store_path()).resolve()
    for owned in (work.source, work.repo, artifacts.root.parent, artifact_session.owner.root):
        if store.is_relative_to(owned.resolve()) or owned.resolve().is_relative_to(store):
            raise ValueError("dataset store overlaps a run-owned namespace")
    return store


def _final_state(session: RunSession, artifact_session: ArtifactSession) -> JsonObject:
    work, captured = session.work, session.work.captured_source
    try:
        workspace = artifact_session.code_workspace
        head = work.head_sha if captured is not None else workspace.run(GitRepo(workspace.path).head_sha)
    except ArtifactVisibilityError, GitError:
        head = None
    source = {} if captured is None or captured.source_id is None else {"source_id": captured.source_id}
    return evidence({"head_sha": head, **source})


def trajectory_section(selected: RunWriteSnapshot | None, status: str | None = None, *,
                       failed: bool = False) -> JsonObject:
    """The trajectories section naming the selected root trajectory and its cutoff."""
    return evidence(None if selected is None else {
        "root_trajectory_id": selected.root_trajectory_id, "status": status or selected.status,
        "cutoff_at": selected.cutoff_at}, failed=failed)


def capture_run_record(
    *, artifacts: ArtifactTreeSnapshot, artifact_session: ArtifactSession, original_task: Mapping[str, object] | None,
    identity: ManifestRunIdentity | None, session: RunSession, outcome: Outcome,
) -> CommitResult:
    """Commit one raw run into the local store, streaming each evidence document as one checked read.

    The frozen tree's retained trajectories are the selected evidence; the store must not overlap
    the run's source, repository, artifact tree or private workspace owner."""
    from daydream.run_spec import flow_label  # noqa: PLC0415

    store, selected = _store_root(session, artifacts, artifact_session), artifacts.trajectories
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

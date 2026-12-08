"""Capture run identity, own recorder writes, and finalize immutable evidence."""

from __future__ import annotations

import os
import shutil
from collections.abc import Callable
from dataclasses import dataclass, field, replace
from functools import partial
from pathlib import Path
from typing import TYPE_CHECKING, Literal

from daydream.agent import console
from daydream.artifacts.models import (
    ArtifactTreeSnapshot,
    ArtifactVisibilityError,
    DumpBundle,
    PrivateWorkspaceOwner,
    TrajectoryOutputRoute,
)
from daydream.artifacts.session import ArtifactSession
from daydream.backends import BackendExecutionInput, PiSettings
from daydream.config import DEFAULT_PI_MODEL
from daydream.evidence.documents import RunWriteSnapshot, TrajectoryDocumentReference
from daydream.evidence.models import DaydreamRunFlow, run_document_path
from daydream.evidence.recorder import EvidenceRecorder
from daydream.observability.spans import associate_run_trajectory
from daydream.producer_provenance import open_telemetry_fields
from daydream.run_bundle import write_run_bundle
from daydream.run_spec import FindingsExportMode, LocalReviewMode
from daydream.ui import print_error

if TYPE_CHECKING:
    from daydream.run_session import RunSession


class _RunSnapshotCaptureError(RuntimeError):
    """A recorder callback supplied malformed run-wide immutable evidence."""


@dataclass
class _RunWriteCapture:
    """Synchronous, non-raising retention boundary for P07 write snapshots."""

    session_id: str
    run_flow: DaydreamRunFlow | None = None
    partial: RunWriteSnapshot | None = None
    final: RunWriteSnapshot | None = None
    validation_error: _RunSnapshotCaptureError | None = None
    manifest_identity: ManifestRunIdentity | None = None
    original_task: dict[str, object] | None = None

    def retain(self, recorder: EvidenceRecorder, snapshot: RunWriteSnapshot) -> None:
        try:
            if recorder.session_id != self.session_id:
                raise _RunSnapshotCaptureError("recorder session identity mismatch")
            if self.run_flow is not None and recorder.run_flow is not self.run_flow:
                raise _RunSnapshotCaptureError("recorder run flow identity mismatch")
            snapshot.validate(self.session_id)
            self.run_flow = recorder.run_flow
            if snapshot.status == "complete":
                self.final = snapshot
                self.validation_error = None
            else:
                self.partial = snapshot
        except Exception as exc:
            self.validation_error = (
                exc if isinstance(exc, _RunSnapshotCaptureError)
                else _RunSnapshotCaptureError(f"snapshot validation failed ({type(exc).__name__})")
            )


@dataclass(frozen=True)
class _RunArtifacts:
    """One outer host session and its pre-model registered output routes."""

    session: ArtifactSession
    owner: PrivateWorkspaceOwner
    trajectory: TrajectoryOutputRoute
    capture: _RunWriteCapture
    execution_input: BackendExecutionInput | None = field(default=None, kw_only=True, repr=False, compare=False)
    outcomes: _FinalizationOutcomes = field(default_factory=lambda: _FinalizationOutcomes(), init=False)

    def write_trajectory_document(
        self, document: TrajectoryDocumentReference, status: Literal["complete", "partial"]
    ) -> None:
        """Write through the host sink and retain a closed failure disposition."""
        try:
            self.session.write_trajectory_document(self.trajectory, document, status)
        except Exception as exc:
            self.capture.validation_error = _RunSnapshotCaptureError(
                f"trajectory {status} output failed ({type(exc).__name__})"
            )
            raise


@dataclass
class _FinalizationOutcomes:
    """Independent host receipts, retained even when a later stage raises."""

    capture: str = "not requested"
    upload: str = "not requested"
    bundle: str = "not requested"
    publication: str = "not attempted"

    @property
    def successful(self) -> bool:
        return "failed" not in (self.capture, self.upload, self.bundle, self.publication)

    def report(self, progress: Callable[[str], None]) -> None:
        for name, status in (("Local JSONL capture", self.capture), ("Configured upload", self.upload),
                             ("Run bundle", self.bundle), ("Public publication", self.publication)):
            progress(f"{name}: {status}")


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


# Representative trajectory phase and statically owned phases per flow kind.
_NO_EDITS = RunPhaseCapabilities(merge=False, fix=False, test=False, push=False, remote_ci=False)
_FLOW_PHASES: dict[DaydreamRunFlow, tuple[str, RunPhaseCapabilities]] = {
    DaydreamRunFlow.DEEP: ("review", RunPhaseCapabilities(merge=True, fix=True, test=True, push=True, remote_ci=True)),
    DaydreamRunFlow.TTT: ("review", replace(_NO_EDITS, merge=True)),
    DaydreamRunFlow.PR: ("review", replace(_NO_EDITS, fix=True)),
    DaydreamRunFlow.IMPROVE: ("recon", _NO_EDITS),
    DaydreamRunFlow.DIAGRAM: ("diagram", _NO_EDITS),
    DaydreamRunFlow.COMMITTED_REVIEW: ("review", _NO_EDITS),
    DaydreamRunFlow.CUSTOM: ("review", _NO_EDITS),
}


def _open_recorder(
    session: RunSession, run_artifacts: _RunArtifacts, flow_kind: DaydreamRunFlow,
    *, immutable_input: dict[str, object] | None = None,
) -> EvidenceRecorder:
    """Open every flow's recorder inside the run's artifact session, freezing its manifest identity once.

    Flows must use this factory so dump-artifacts and strict finalization retain their snapshots.
    """
    session_id = run_artifacts.session.session_id
    work = session.work
    if (
        work.source != run_artifacts.owner.source
        or work.source != run_artifacts.session.source
        or session_id != run_artifacts.capture.session_id
    ):
        raise ArtifactVisibilityError("recorder artifact identity mismatch")
    if run_artifacts.capture.manifest_identity is not None:
        raise ArtifactVisibilityError("manifest run identity was already captured")
    identity = capture_manifest_run_identity(
        session, flow_kind, execution_input=run_artifacts.execution_input,
    )
    run_artifacts.capture.manifest_identity = identity
    models = session.models
    representative, phases = _FLOW_PHASES[flow_kind]
    recorder = EvidenceRecorder(
        # The root evidence document stays private; an explicit output receives a copy.
        path=run_document_path(run_artifacts.trajectory.run_dir),
        run_flow=flow_kind,
        target_dir=work.source,
        artifact_run_dir=run_artifacts.trajectory.run_dir,
        document_writer=run_artifacts.write_trajectory_document if run_artifacts.trajectory.explicit else None,
        agent_model_name=identity.review_model or models.model(representative) or "",
        session_id=session_id,
        explicit_path=session.spec.evidence.trajectory_path is not None,
        on_write=run_artifacts.capture.retain,
        # Empty names mean the flow does not own the phase and are omitted on serialization.
        identity={"backend": models.backend(representative), "review_backend": models.backend(representative),
                  "fix_backend": models.backend("fix") if phases.fix else "",
                  "test_backend": models.backend("test") if phases.test else "",
                  "pr_number": session.target.pr_number, "pr_repo": session.target.repo,
                  "immutable_input": immutable_input,
                  **open_telemetry_fields(session.spec.evidence.telemetry, is_root=True)[1]},
    )
    recorder.allow_configured_model_upgrade = True  # the configured review model yields to the native one
    profile = session.profile
    recorder.record_profile(schema_version=profile.profile.schema_version, name=profile.name,
                            source_kind=profile.source_kind, digest=profile.digest)
    associate_run_trajectory(recorder.session_id, pr_repo=session.target.repo, pr_number=session.target.pr_number)
    return recorder


def capture_manifest_run_identity(
    session: RunSession, flow_kind: DaydreamRunFlow, *, execution_input: BackendExecutionInput | None = None,
) -> ManifestRunIdentity:
    """Freeze run identity from the resolved model policy before model execution."""
    models = session.models
    phases = _FLOW_PHASES[flow_kind][1]
    review_backend: str | None = None
    review_model: str | None = None
    if flow_kind not in (DaydreamRunFlow.DIAGRAM, DaydreamRunFlow.IMPROVE):
        review_backend, review_model = models.backend("review"), models.model("review")
        if review_model is None and review_backend == "pi":
            from daydream.backends.pi import configured_pi_model

            execution = execution_input or BackendExecutionInput.from_environment(os.environ, backend="pi")
            settings = execution.settings
            agent_dir = settings.agent_dir if isinstance(settings, PiSettings) else None
            review_model = configured_pi_model(session.work.repo, agent_dir) or DEFAULT_PI_MODEL
    profile = session.profile
    return ManifestRunIdentity(
        backend=models.default_backend(),
        review_backend=review_backend,
        review_model=review_model,
        fix_backend=models.backend("fix") if phases.fix else None,
        test_backend=models.backend("test") if phases.test else None,
        review_only=flow_kind is DaydreamRunFlow.TTT and isinstance(
            session.spec.mode, LocalReviewMode | FindingsExportMode),
        profile=RunProfileIdentity(
            schema_version=profile.profile.schema_version, name=profile.name,
            source_kind=profile.source_kind, digest=profile.digest,
        ),
        phases=phases,
    )


def _finalize_run_artifacts(
    run_artifacts: _RunArtifacts, *, selected: RunWriteSnapshot | None, session: RunSession,
    successful: bool, interrupted: bool = False,
    progress: Callable[[str], None],
) -> _FinalizationOutcomes:
    """Freeze once, publish the joined runtime outputs, then collect optional data with the final outcome."""
    outcomes = run_artifacts.outcomes
    evidence = session.spec.evidence
    if evidence.capture:
        outcomes.capture = "not attempted"
        if evidence.hub_repo:
            outcomes.upload = "not attempted"
    if isinstance(run_artifacts.session.bundle, DumpBundle):
        outcomes.bundle = "not attempted"
    progress("Freezing run evidence")
    # The record and its upload follow every step that can still fail the run, so its outcome is final.
    if selected is None:
        snapshot = run_artifacts.session.freeze_unproduced()
        capture = partial(_capture_dataset, run_artifacts, snapshot=snapshot, selected=None, session=session,
                          interrupted=interrupted, progress=progress)
        try:
            progress("Restoring run outputs")
            outcomes.publication = "failed"
            run_artifacts.session.finalize(snapshot, action="rollback")
            outcomes.publication = "restored prior outputs"
        except Exception:
            capture(successful=False)
            raise
        capture(successful=successful)
        return outcomes
    run_flow = run_artifacts.capture.run_flow
    if run_flow is None:
        raise ArtifactVisibilityError("run flow provenance was not retained")
    if run_artifacts.capture.manifest_identity is None:
        raise ArtifactVisibilityError("manifest run identity was not captured")
    snapshot = run_artifacts.session.freeze(selected)
    if snapshot.trajectories is None:
        raise ArtifactVisibilityError("frozen run snapshot was not retained")
    dropped_children = len(snapshot.trajectories.documents) != len(selected.documents)
    selected = snapshot.trajectories
    capture = partial(_capture_dataset, run_artifacts, snapshot=snapshot, selected=selected, session=session,
                      interrupted=interrupted, progress=progress, dropped_children=dropped_children)
    try:
        if isinstance(run_artifacts.session.bundle, DumpBundle):
            _bundle_dump(run_artifacts, snapshot, selected, run_flow, progress)
        progress("Publishing run outputs")
        outcomes.publication = "failed"
        run_artifacts.session.finalize(snapshot, action="publish")
        outcomes.publication = "installed"
    except Exception:
        capture(successful=False)
        raise
    capture(successful=successful)
    return outcomes


def _bundle_dump(
    run_artifacts: _RunArtifacts, snapshot: ArtifactTreeSnapshot,
    selected: RunWriteSnapshot, run_flow: DaydreamRunFlow, progress: Callable[[str], None],
) -> None:
    """Assemble the dump into its private stage, which publication merges into the destination.

    Integrity failures stop publication; any other failure discards the stage, never publishing it partially.
    """
    stage = run_artifacts.session.bundle_stage(snapshot)
    run_artifacts.outcomes.bundle = "failed"
    progress("Assembling run bundle")
    try:
        write_run_bundle(stage, artifacts=snapshot, trajectories=selected, run_flow=run_flow)
    except ArtifactVisibilityError:
        raise
    except Exception as exc:
        # Exception text can include credentials, repository content, or private runtime paths.
        print_error(console, "Data Collection", f"Run bundle failed ({type(exc).__name__}).")
        shutil.rmtree(stage)
    else:
        run_artifacts.outcomes.bundle = "retained"


def _capture_dataset(
    run_artifacts: _RunArtifacts, *, snapshot: ArtifactTreeSnapshot, selected: RunWriteSnapshot | None,
    session: RunSession, successful: bool, interrupted: bool,
    progress: Callable[[str], None], dropped_children: bool = False,
) -> None:
    """Keep dataset failures optional while retaining frozen integrity gates.

    A run whose freeze dropped a completed child has incomplete trajectory
    evidence, so it is never captured as a record."""
    evidence = session.spec.evidence
    if not evidence.capture:
        return
    from daydream.dataset_capture import capture_run_record

    outcomes = run_artifacts.outcomes
    outcomes.capture = "failed"
    progress("Capturing run data")
    if dropped_children:
        print_error(console, "Data Collection", "Run evidence lost a completed child trajectory; nothing was captured.")
        return
    try:
        capture_run_record(
            artifacts=snapshot, artifact_session=run_artifacts.session, selected=selected,
            original_task=run_artifacts.capture.original_task,
            identity=run_artifacts.capture.manifest_identity, session=session,
            outcome="interrupted" if interrupted else "success" if successful else "failed",
            forbidden_store_roots=(run_artifacts.owner.root,),
        )
    except Exception as exc:
        print_error(console, "Data Collection", f"Run evidence could not be persisted ({type(exc).__name__}).")
    else:
        outcomes.capture = "retained"
        if evidence.hub_repo:
            outcomes.upload = "failed"
            progress("Uploading run data")
            try:
                from daydream.dataset import LocalRecordStore
                from daydream.dataset_hub import DatasetUploader

                store = LocalRecordStore(evidence.store_path or Path.home() / ".daydream" / "dataset")
                status = DatasetUploader(store, evidence.hub_repo).upload()
                if status.failed or status.error:
                    print_error(console, "Data Collection",
                                "Upload left some queued records unpublished; they remain in the local queue.")
                else:
                    outcomes.upload = "uploaded"
            except Exception as exc:
                print_error(console, "Data Collection", f"Run evidence upload failed ({type(exc).__name__}).")


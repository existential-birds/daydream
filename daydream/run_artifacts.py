"""Capture run identity, own recorder writes, and finalize immutable evidence and the ``--dump-artifacts`` bundle."""

from __future__ import annotations

import os
import shutil
from dataclasses import dataclass, field, replace
from typing import TYPE_CHECKING, Literal

from daydream.agent import console
from daydream.artifacts.models import ArtifactVisibilityError, DumpBundle, OutputLabel
from daydream.backends import BackendExecutionInput, PiSettings
from daydream.config import DEFAULT_PI_MODEL, REVIEW_OUTPUT_FILE
from daydream.evidence.models import DOCUMENT_SUFFIX, DaydreamRunFlow, run_document_path, sibling_document_path
from daydream.evidence.recorder import EvidenceRecorder
from daydream.observability.spans import associate_run_trajectory
from daydream.producer_provenance import open_telemetry_fields
from daydream.run_record.capture import (
    ManifestRunIdentity,
    RunPhaseCapabilities,
    RunProfileIdentity,
    capture_run_record,
)
from daydream.run_spec import FindingsExportMode, LocalReviewMode
from daydream.ui import print_error

if TYPE_CHECKING:
    from collections.abc import Callable, Mapping
    from pathlib import Path

    from daydream.artifacts.models import ArtifactTreeSnapshot, PrivateWorkspaceOwner, TrajectoryOutputRoute
    from daydream.artifacts.session import ArtifactSession
    from daydream.evidence.documents import RunWriteSnapshot, TrajectoryDocumentReference
    from daydream.run_record.model import Outcome
    from daydream.run_session import RunSession


class RunSnapshotCaptureError(RuntimeError):
    """Malformed run-wide immutable evidence."""


@dataclass
class RunWriteCapture:
    """Synchronous, non-raising retention boundary for recorder write snapshots."""

    session_id: str
    partial: RunWriteSnapshot | None = None
    final: RunWriteSnapshot | None = None
    validation_error: RunSnapshotCaptureError | None = None
    manifest_identity: ManifestRunIdentity | None = None
    original_task: dict[str, object] | None = None

    def retain(self, recorder: EvidenceRecorder, snapshot: RunWriteSnapshot) -> None:
        """Keep a validated snapshot; an ordinary validation failure is retained, never raised."""
        if recorder.session_id != self.session_id:
            self.validation_error = RunSnapshotCaptureError("recorder session identity mismatch")
            return
        try:
            snapshot.validate(self.session_id)
        except Exception as exc:  # noqa: BLE001 - any validation failure is a closed disposition
            self.validation_error = RunSnapshotCaptureError(f"snapshot validation failed ({type(exc).__name__})")
            return
        if snapshot.status == "complete":
            self.final, self.validation_error = snapshot, None
        else:
            self.partial = snapshot

    @property
    def selected(self) -> RunWriteSnapshot | None:
        """The valid final snapshot, else the latest partial one."""
        return self.final if self.validation_error is None and self.final is not None else self.partial


@dataclass
class FinalizationOutcomes:
    """Independent host receipts, retained even when a later stage raises."""

    capture: str = "not requested"
    bundle: str = "not requested"
    publication: str = "not attempted"

    @property
    def successful(self) -> bool:
        return "failed" not in (self.capture, self.bundle, self.publication)

    def report(self, progress: Callable[[str], None]) -> None:
        progress(f"Local JSONL capture: {self.capture}")
        progress(f"Run bundle: {self.bundle}")
        progress(f"Public publication: {self.publication}")


@dataclass(frozen=True)
class RunArtifacts:
    """One outer host session and its pre-model registered output routes."""

    session: ArtifactSession
    owner: PrivateWorkspaceOwner
    trajectory: TrajectoryOutputRoute
    capture: RunWriteCapture
    execution_input: BackendExecutionInput | None = field(default=None, kw_only=True, repr=False, compare=False)
    outcomes: FinalizationOutcomes = field(default_factory=FinalizationOutcomes, init=False)

    def write_trajectory_document(
        self, document: TrajectoryDocumentReference, status: Literal["complete", "partial"]
    ) -> None:
        """Write through the host sink and retain a closed failure disposition."""
        try:
            self.session.write_trajectory_document(self.trajectory, document, status)
        except Exception as exc:
            self.capture.validation_error = RunSnapshotCaptureError(
                f"trajectory {status} output failed ({type(exc).__name__})")
            raise

# Representative trajectory phase and statically owned phases per flow kind.
_NO_EDITS = RunPhaseCapabilities(merge=False, fix=False, test=False, push=False, remote_ci=False)
_FLOW_PHASES: dict[DaydreamRunFlow, tuple[str, RunPhaseCapabilities]] = {
    DaydreamRunFlow.DEEP: ("review", RunPhaseCapabilities(merge=True, fix=True, test=True, push=True, remote_ci=True)),
    DaydreamRunFlow.TTT: ("review", replace(_NO_EDITS, merge=True)),
    DaydreamRunFlow.PR: ("review", replace(_NO_EDITS, fix=True)),
    DaydreamRunFlow.IMPROVE: ("recon", _NO_EDITS),
    DaydreamRunFlow.COMMITTED_REVIEW: ("review", _NO_EDITS),
    DaydreamRunFlow.CUSTOM: ("review", _NO_EDITS),
}


def open_recorder(
    session: RunSession, run_artifacts: RunArtifacts, flow_kind: DaydreamRunFlow,
    *, immutable_input: Mapping[str, object] | None = None,
) -> EvidenceRecorder:
    """Open every flow's recorder inside the run's artifact session, freezing its manifest identity once.

    Flows must use this factory so dump-artifacts and strict finalization retain their snapshots.
    """
    session_id, work, capture = run_artifacts.session.session_id, session.work, run_artifacts.capture
    if not work.source == run_artifacts.owner.source == run_artifacts.session.source or (
            session_id != capture.session_id):
        raise ArtifactVisibilityError("recorder artifact identity mismatch")
    if capture.manifest_identity is not None:
        raise ArtifactVisibilityError("manifest run identity was already captured")
    identity = capture.manifest_identity = capture_manifest_run_identity(
        session, flow_kind, execution_input=run_artifacts.execution_input)
    models, target = session.models, session.target
    representative, phases = _FLOW_PHASES[flow_kind]
    recorder = EvidenceRecorder(
        # The root evidence document stays private; an explicit output receives a copy.
        path=run_document_path(run_artifacts.trajectory.run_dir), run_flow=flow_kind, target_dir=work.source,
        artifact_run_dir=run_artifacts.trajectory.run_dir,
        document_writer=run_artifacts.write_trajectory_document if run_artifacts.trajectory.explicit else None,
        agent_model_name=identity.review_model or models.model(representative) or "", session_id=session_id,
        explicit_path=session.spec.evidence.trajectory_path is not None, on_write=capture.retain,
        # Empty names mean the flow does not own the phase and are omitted on serialization.
        identity={"backend": models.backend(representative), "review_backend": models.backend(representative),
                  "fix_backend": models.backend("fix") if phases.fix else "",
                  "test_backend": models.backend("test") if phases.test else "",
                  "pr_number": target.pr_number, "pr_repo": target.repo, "immutable_input": immutable_input,
                  **open_telemetry_fields(session.spec.evidence.telemetry, is_root=True)[1]},
    )
    recorder.allow_configured_model_upgrade = True  # the configured review model yields to the native one
    profile = session.profile
    recorder.record_profile(schema_version=profile.profile.schema_version, name=profile.name,
                            source_kind=profile.source_kind, digest=profile.digest)
    associate_run_trajectory(recorder.session_id, pr_repo=target.repo, pr_number=target.pr_number)
    return recorder


def _review_model(session: RunSession, execution_input: BackendExecutionInput | None) -> str | None:
    """The configured review model; Pi without one resolves its own settings, then the packaged default."""
    models = session.models
    model = models.model("review")
    if model is not None or models.backend("review") != "pi":
        return model
    from daydream.backends.pi import configured_pi_model  # noqa: PLC0415 - adapters load lazily

    settings = (execution_input or BackendExecutionInput.from_environment(os.environ, backend="pi")).settings
    agent_dir = settings.agent_dir if isinstance(settings, PiSettings) else None
    return configured_pi_model(session.work.repo, agent_dir) or DEFAULT_PI_MODEL


def capture_manifest_run_identity(
    session: RunSession, flow_kind: DaydreamRunFlow, *, execution_input: BackendExecutionInput | None = None,
) -> ManifestRunIdentity:
    """Freeze run identity from the resolved model policy before model execution."""
    models, profile = session.models, session.profile
    phases = _FLOW_PHASES[flow_kind][1]
    reviews = flow_kind is not DaydreamRunFlow.IMPROVE
    return ManifestRunIdentity(
        backend=models.default_backend(),
        review_backend=models.backend("review") if reviews else None,
        review_model=_review_model(session, execution_input) if reviews else None,
        fix_backend=models.backend("fix") if phases.fix else None,
        test_backend=models.backend("test") if phases.test else None,
        review_only=flow_kind is DaydreamRunFlow.TTT and isinstance(
            session.spec.mode, LocalReviewMode | FindingsExportMode),
        profile=RunProfileIdentity(schema_version=profile.profile.schema_version, name=profile.name,
                                   source_kind=profile.source_kind, digest=profile.digest),
        phases=phases,
    )


def finalize_run_artifacts(
    run_artifacts: RunArtifacts, *, selected: RunWriteSnapshot | None, session: RunSession,
    successful: bool, interrupted: bool, progress: Callable[[str], None],
) -> FinalizationOutcomes:
    """Freeze once, publish the joined outputs, then capture the record with the final outcome.

    The record follows every step that can still fail the run, so its outcome is final. Without a
    selected snapshot the run produced nothing and its prior public outputs are restored.
    """
    outcomes, artifacts, capture = run_artifacts.outcomes, run_artifacts.session, session.spec.evidence.capture
    dump = isinstance(artifacts.bundle, DumpBundle)
    outcomes.capture = "not attempted" if capture else outcomes.capture
    outcomes.bundle = "not attempted" if dump else outcomes.bundle
    progress("Freezing run evidence")
    snapshot, selected, dropped = _freeze(run_artifacts, selected)

    def collect(*, ok: bool) -> None:
        if capture:
            outcome: Outcome = "interrupted" if interrupted else "success" if ok else "failed"
            _capture_dataset(run_artifacts, snapshot, session, outcome, dropped=dropped, progress=progress)

    try:
        _publish(run_artifacts, snapshot, selected, progress, dump=dump)
    except Exception:
        collect(ok=False)
        raise
    collect(ok=successful)
    return outcomes


def _publish(run_artifacts: RunArtifacts, snapshot: ArtifactTreeSnapshot, selected: RunWriteSnapshot | None,
             progress: Callable[[str], None], *, dump: bool) -> None:
    """Assemble any dump, then install the produced outputs or restore the prior ones."""
    produced = selected is not None
    if dump and selected is not None:
        _bundle_dump(run_artifacts, snapshot, selected, progress)
    progress("Publishing run outputs" if produced else "Restoring run outputs")
    run_artifacts.outcomes.publication = "failed"
    run_artifacts.session.finalize(snapshot, action="publish" if produced else "rollback")
    run_artifacts.outcomes.publication = "installed" if produced else "restored prior outputs"


def _freeze(run_artifacts: RunArtifacts, selected: RunWriteSnapshot | None,
            ) -> tuple[ArtifactTreeSnapshot, RunWriteSnapshot | None, bool]:
    """Freeze the tree and retained evidence; report whether the freeze dropped a completed child."""
    if selected is None:
        return run_artifacts.session.freeze_unproduced(), None, False
    if run_artifacts.capture.manifest_identity is None:
        raise ArtifactVisibilityError("manifest run identity was not captured")
    snapshot = run_artifacts.session.freeze(selected)
    if snapshot.trajectories is None:
        raise ArtifactVisibilityError("frozen run snapshot was not retained")
    return snapshot, snapshot.trajectories, len(snapshot.trajectories.documents) != len(selected.documents)


def _bundle_dump(run_artifacts: RunArtifacts, snapshot: ArtifactTreeSnapshot, selected: RunWriteSnapshot,
                 progress: Callable[[str], None]) -> None:
    """Assemble the dump into its private stage; integrity failures stop publication, others discard the stage."""
    stage = run_artifacts.session.bundle_stage(snapshot)
    run_artifacts.outcomes.bundle = "failed"
    progress("Assembling run bundle")
    try:
        write_run_bundle(stage, artifacts=snapshot, trajectories=selected)
    except ArtifactVisibilityError:
        raise
    except Exception as exc:  # noqa: BLE001 - the bundle is optional; its stage is discarded
        # Exception text can include credentials, repository content, or private runtime paths.
        print_error(console, "Data Collection", f"Run bundle failed ({type(exc).__name__}).")
        shutil.rmtree(stage)
    else:
        run_artifacts.outcomes.bundle = "retained"


def _capture_dataset(run_artifacts: RunArtifacts, snapshot: ArtifactTreeSnapshot, session: RunSession,
                     outcome: Outcome, *, dropped: bool, progress: Callable[[str], None]) -> None:
    """Optional capture behind frozen integrity gates; a freeze that dropped a completed child is never captured."""
    run_artifacts.outcomes.capture = "failed"
    progress("Capturing run data")
    if dropped:
        print_error(console, "Data Collection", "Run evidence lost a completed child trajectory; nothing was captured.")
        return
    try:
        capture_run_record(artifacts=snapshot, artifact_session=run_artifacts.session,
                           original_task=run_artifacts.capture.original_task,
                           identity=run_artifacts.capture.manifest_identity, session=session, outcome=outcome)
    except Exception as exc:  # noqa: BLE001 - capture is optional
        print_error(console, "Data Collection", f"Run evidence could not be persisted ({type(exc).__name__}).")
    else:
        run_artifacts.outcomes.capture = "retained"


def write_run_bundle(run_dir: Path, *, artifacts: ArtifactTreeSnapshot, trajectories: RunWriteSnapshot) -> None:
    """Copy checked evidence documents and frozen run outputs into ``run_dir``; missing optional outputs are skipped.

    The registered findings destination is read from its private write path, never a reconstructed public path.
    """
    try:
        project_documents(trajectories, run_dir, session_id=artifacts.session_id)
    except (ValueError, UnicodeError) as exc:
        raise ArtifactVisibilityError("frozen trajectory projection failed") from exc
    root = artifacts.root
    findings = [route.write_path for route in artifacts.destinations if route.label is OutputLabel.FINDINGS_OUTPUT]
    if len(findings) > 1 or not all(path.is_relative_to(root) for path in findings):
        raise ArtifactVisibilityError("frozen artifact destination is malformed")
    if (root / ".daydream/deep").is_dir():
        shutil.copytree(root / ".daydream/deep", run_dir / "deep", dirs_exist_ok=True)
    # Corpus harvest needs the findings fingerprints to join per-finding supervision.
    for source, name in ((root / ".daydream/diff.patch", "diff.patch"), (root / REVIEW_OUTPUT_FILE, "review-output.md"),
                         (root / ".daydream/recommended.patch", "recommended.patch"),
                         *((path, "findings.json") for path in findings)):
        if source.is_file():
            shutil.copy2(source, run_dir / name)


def project_documents(write_snapshot: RunWriteSnapshot, run_dir: Path, *, session_id: str) -> None:
    """Write each frozen document's checked bytes under the run layout; a changed file or shared destination fails."""
    seen: set[Path] = set()
    for document in write_snapshot.documents:
        raw, _ = document.validated(session_id)
        if document.trajectory_id == write_snapshot.root_trajectory_id:
            destination = run_document_path(run_dir)
        elif document.path.name.endswith(DOCUMENT_SUFFIX):
            destination = sibling_document_path(run_dir, document.path.name)
        else:
            raise ValueError("invalid frozen trajectory document path")
        if destination in seen:
            raise ValueError("duplicate frozen trajectory destination")
        seen.add(destination)
        destination.parent.mkdir(parents=True, exist_ok=True)
        destination.write_bytes(raw)

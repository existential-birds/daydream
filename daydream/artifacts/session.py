"""Run-scoped artifact session (docs/runtime.md#artifacts-and-recovery).

A run writes into an empty private ``runs/<run id>/`` tree. Only an in-place run whose
models work in the checkout parks the public roots, recorded in ``parked`` so a
crashed run returns them at the next open. Freeze checks each evidence prefix in
place; finalization unparks, then publishes by atomic file replacement and one
directory rename, or rolls back by unparking alone: explicit outputs are untouched
until publication succeeds."""

from __future__ import annotations

import os
from contextlib import asynccontextmanager
from contextvars import ContextVar
from dataclasses import replace
from pathlib import Path
from typing import TYPE_CHECKING, Literal

import anyio
from rich.console import Console

from daydream.artifacts import fs, retention
from daydream.artifacts.models import (
    DAYDREAM,
    PUBLIC_ROOTS,
    REVIEW_OUTPUT,
    ActiveState,
    ArtifactTreeSnapshot,
    ArtifactVisibilityError,
    BundleDestination,
    ClosedState,
    DumpBundle,
    FinalizeAction,
    FinalizedState,
    FrozenState,
    HostedOutputDir,
    NoBundle,
    OutputLabel,
    PrivateOnly,
    PrivateWorkspaceOwner,
    PublicationTarget,
    PublicCheckoutTarget,
    RoutedDestination,
    SessionState,
    TrajectoryOutputRoute,
)
from daydream.artifacts.workspace_owner import (
    CodeWorkspace,
    acquire_workspace_lock,
    park_public_roots,
    release_workspace_lock,
    unpark_public_roots,
    validate_private_workspace_owner,
)
from daydream.config import DEFAULT_RETAINED_RUNS
from daydream.git.models import GitError
from daydream.git.repo import RUNTIME_ARTIFACTS, GitRepo
from daydream.trajectory import (
    TrajectoryDocumentIntegrityError,
    partial_document_path,
    run_directory,
    run_document_path,
)
from daydream.ui import print_warning

if TYPE_CHECKING:
    from collections.abc import AsyncIterator

    from daydream.git.snapshot import IsolatedRepo
    from daydream.trajectory import RunWriteSnapshot, TrajectoryDocumentReference, TrajectoryDocumentSnapshot

_SESSION: ContextVar[ArtifactSession | None] = ContextVar("daydream_artifact_session", default=None)


def _warn(message: str) -> None:
    print_warning(Console(stderr=True), message)


class ArtifactSession:
    """Held workspace lock and strict live-path router for one run."""

    def __init__(
        self, repo: Path, owner: PrivateWorkspaceOwner, session_id: str,
        publication: PublicationTarget, bundle: BundleDestination,
    ) -> None:
        self.owner, self.source, self.session_id = owner, owner.source, session_id
        self.source_git = GitRepo(owner.source)
        self.publication, self.bundle = publication, bundle
        self.source_code, self.code_workspace = CodeWorkspace(owner.source), CodeWorkspace(repo)
        self.repo = fs.absolute_lexical(repo)
        self.run_root = owner.runs / session_id
        self.daydream_dir, self.review_output = self.run_root / DAYDREAM, self.run_root / REVIEW_OUTPUT
        self.otel_trace = self.run_root / "otel-trace.jsonl"
        self.state: SessionState = ActiveState()
        self._destinations: list[RoutedDestination] = []
        self._claimed: list[Path] = []
        self._trajectory: TrajectoryOutputRoute | None = None
        self._lock: int | None = None

    @property
    def destinations(self) -> tuple[RoutedDestination, ...]:
        return tuple(self._destinations)

    def _open(self) -> None:
        try:
            collisions = self.source_git.tracked_path_collisions(*RUNTIME_ARTIFACTS)
        except GitError as exc:
            raise ArtifactVisibilityError("could not validate artifact Git ownership") from exc
        if collisions:
            raise ArtifactVisibilityError("tracked artifact collision blocks the run")
        if isinstance(self.bundle, DumpBundle):
            self._claimed.append(self._admit(self.bundle.path, leaf="directory"))
        self._lock = acquire_workspace_lock(self.owner, self.session_id)
        try:
            unpark_public_roots(self.owner)
            fs.refuse_symlinks(self.source / DAYDREAM, leaf="directory")
            fs.refuse_symlinks(self.source / REVIEW_OUTPUT, leaf="file")
            self._create_run_root()
            self._prepare_target()
        except BaseException:
            release_workspace_lock(self._lock)
            self._lock = None
            raise

    def _create_run_root(self) -> None:
        fs.create_private_directory(self.owner.runs)
        if os.path.lexists(self.run_root) or os.path.lexists(self.source / DAYDREAM / "runs" / self.session_id):
            raise ArtifactVisibilityError("artifact session id already exists")
        fs.create_private_directory(self.daydream_dir)

    def _prepare_target(self) -> None:
        match self.publication:
            case PublicCheckoutTarget(hide_during_run=True):
                park_public_roots(self.owner)
            case HostedOutputDir(path=path):
                fs.refuse_symlinks(path, leaf="directory")
                try:
                    path.mkdir(mode=0o700)
                except FileExistsError as exc:
                    raise ArtifactVisibilityError("hosted output directory must be initially absent") from exc
            case PublicCheckoutTarget() | PrivateOnly():
                pass

    def _require_active(self) -> None:
        if not isinstance(self.state, ActiveState):
            raise ArtifactVisibilityError("artifact session is frozen and no longer writable")

    def _route_repo(self, repo: Path) -> None:
        self._require_active()
        if fs.absolute_lexical(repo) != self.repo:
            raise ArtifactVisibilityError("requested repo does not match active artifact session")
        self.code_workspace.validate()

    def _admit(self, requested: Path, *, leaf: fs.LeafKind) -> Path:
        """Admit one explicit destination outside private, Git and public storage and every earlier claim."""
        if not requested.is_absolute():
            raise ArtifactVisibilityError("artifact destination must be absolute")
        declared = fs.projection_path(fs.absolute_lexical(requested))
        fs.refuse_symlinks(declared, leaf=leaf)
        protected = [
            self.owner.root, self.owner.git_common_dir, *(self.source / name for name in (".git", *PUBLIC_ROOTS)),
        ]
        if self.repo != self.source:
            protected.append(self.repo)
        if declared == self.source or any(fs.overlaps(declared, path) for path in (*protected, *self._claimed)):
            raise ArtifactVisibilityError(f"artifact destination {declared} overlaps protected storage or an output")
        if self.source in declared.parents:
            try:
                tracked = self.source_git.tracked_path_collisions(declared.relative_to(self.source).as_posix())
            except GitError as exc:
                raise ArtifactVisibilityError("could not validate artifact destination ownership") from exc
            if tracked:
                raise ArtifactVisibilityError("tracked artifact destination collision")
        return declared

    def _explicit(self, declared: Path, label: OutputLabel, *, live: bool) -> RoutedDestination:
        write_path = declared if live else self.run_root / ".explicit" / f"{len(self._claimed):04d}" / declared.name
        route = RoutedDestination(label, declared, write_path, live)
        self._claimed.append(declared)
        self._destinations.append(route)
        return route

    def register_destination(self, requested: Path) -> RoutedDestination:
        """Register one explicit findings output, written privately and published at finalization."""
        self._require_active()
        return self._explicit(self._admit(requested, leaf="file"), OutputLabel.FINDINGS_OUTPUT, live=False)

    def register_trajectory_output(self, requested: Path | None) -> TrajectoryOutputRoute:
        """Register the root trajectory and its partial as one route; an external pair updates live."""
        self._require_active()
        if self._trajectory is not None:
            raise ArtifactVisibilityError("paired trajectory output is already registered")
        run_dir = run_directory(self.daydream_dir, self.session_id)
        root_document = run_document_path(run_dir)
        declared = root_document if requested is None else fs.absolute_lexical(requested)
        public = self.source / DAYDREAM
        if isinstance(self.publication, PublicCheckoutTarget) and declared.is_relative_to(public):
            declared = self.daydream_dir / declared.relative_to(public)
        if declared.is_relative_to(self.daydream_dir):
            # Inside the run's own .daydream tree, publication carries the pair with the rest.
            fs.refuse_symlinks(declared, leaf="file")
            full = RoutedDestination(OutputLabel.EXPLICIT_TRAJECTORY, declared, declared)
            partial_path = partial_document_path(declared)
            pair = full, RoutedDestination(OutputLabel.EXPLICIT_TRAJECTORY_PARTIAL, partial_path, partial_path)
        else:
            full_path = self._admit(declared, leaf="file")
            partial_path = self._admit(partial_document_path(full_path), leaf="file")
            live = self.source not in full_path.parents
            pair = (self._explicit(full_path, OutputLabel.EXPLICIT_TRAJECTORY, live=live),
                    self._explicit(partial_path, OutputLabel.EXPLICIT_TRAJECTORY_PARTIAL, live=live))
        route = TrajectoryOutputRoute(run_dir, *pair, explicit=pair[0].write_path != root_document)
        self._trajectory = route
        return route

    def write_trajectory_document(
        self, route: TrajectoryOutputRoute, document: TrajectoryDocumentSnapshot,
        status: Literal["complete", "partial"],
    ) -> None:
        """Atomically replace one explicit trajectory output with the root document's accepted prefix."""
        self._require_active()
        if route is not self._trajectory or not route.explicit or document.trajectory_id != self.session_id:
            raise ArtifactVisibilityError("trajectory output route identity mismatch")
        selected = route.full if status == "complete" else route.partial
        fs.write_private_bytes(selected.write_path, document.read_bytes())

    def write_review_input(self, repo: Path, relative: Path, text: str) -> Path:
        """Atomically generate a host-named review input inside the owning session."""
        self._route_repo(repo)
        if relative.is_absolute() or not relative.parts or ".." in relative.parts:
            raise ArtifactVisibilityError("review input name is unsafe")
        path = self.daydream_dir / "deep" / "stage-inputs" / relative
        fs.write_private_bytes(path, text.encode("utf-8"))
        return path

    def _project(self, path: Path, repo: Path, *, durable: bool) -> Path:
        self._route_repo(repo)
        declared = fs.projection_path(path)
        pairs = [(route.write_path, route.requested) for route in self._destinations if not route.live]
        if isinstance(self.publication, PublicCheckoutTarget):
            pairs += [(self.daydream_dir, self.source / DAYDREAM), (self.review_output, self.source / REVIEW_OUTPUT)]
        for live, published in pairs:
            origin, target = (live, published) if durable else (published, live)
            if declared == origin or origin in declared.parents:
                return target / declared.relative_to(origin)
        raise ArtifactVisibilityError("path is not owned by a registered artifact destination")

    def durable_path_for(self, path: Path, *, repo: Path) -> Path:
        """Project one registered live write path to its durable destination."""
        return self._project(path, repo, durable=True)

    def live_path_for(self, path: Path, *, repo: Path) -> Path:
        """Project one registered durable destination to its live write path."""
        return self._project(path, repo, durable=False)

    def _intact(self, document: TrajectoryDocumentReference) -> bool:
        if not document.private_path.is_relative_to(self.run_root):
            raise ArtifactVisibilityError("run snapshot document path is outside its private run")
        try:
            document.validated(self.session_id)
        except TrajectoryDocumentIntegrityError as exc:
            if document.trajectory_id == self.session_id:
                raise ArtifactVisibilityError(f"run snapshot root {exc}") from exc
            _warn("A completed child trajectory file is missing or changed; leaving it in place "
                  f"and excluding it from frozen run evidence ({type(exc).__name__}).")
            return False
        except ValueError as exc:
            raise ArtifactVisibilityError(f"run snapshot document {exc}") from exc
        return True

    def freeze(self, run_snapshot: RunWriteSnapshot) -> ArtifactTreeSnapshot:
        """Check each evidence prefix once in place, drop changed children, and stop session writes."""
        self._require_active()
        try:
            run_snapshot.validate(self.session_id)
        except (ValueError, UnicodeError) as exc:
            raise ArtifactVisibilityError(f"run snapshot {exc}") from exc
        retained = tuple(document for document in run_snapshot.documents if self._intact(document))
        return self._freeze(replace(run_snapshot, documents=retained))

    def freeze_unproduced(self) -> ArtifactTreeSnapshot:
        """Freeze a supported run that exited before producing a recorder document."""
        self._require_active()
        if self._trajectory is None:
            raise ArtifactVisibilityError("unproduced run has no registered trajectory route")
        return self._freeze(None)

    def _freeze(self, trajectories: RunWriteSnapshot | None) -> ArtifactTreeSnapshot:
        snapshot = ArtifactTreeSnapshot(self.session_id, self.run_root, self.destinations, trajectories)
        self.state = FrozenState(snapshot)
        return snapshot

    def _require_frozen(self, snapshot: ArtifactTreeSnapshot) -> None:
        if not (isinstance(self.state, FrozenState) and self.state.snapshot is snapshot):
            raise ArtifactVisibilityError("artifact session is not ready for frozen finalization")

    def bundle_stage(self, snapshot: ArtifactTreeSnapshot) -> Path:
        """Create the private stage the run bundle is assembled in; finalization merges it."""
        self._require_frozen(snapshot)
        if not isinstance(self.bundle, DumpBundle):
            raise ArtifactVisibilityError("no run bundle destination was registered")
        stage = self.run_root / "bundle"
        stage.mkdir(mode=0o700)
        return stage

    def finalize(self, snapshot: ArtifactTreeSnapshot, *, action: FinalizeAction) -> None:
        """Return any parked tree, then publish every output or (``rollback``) leave them untouched."""
        self._require_frozen(snapshot)
        # Never install into a missing or replaced checkout.
        self.source_code.validate()
        unpark_public_roots(self.owner)
        if action == "publish":
            try:
                self._publish()
            except OSError as exc:
                raise ArtifactVisibilityError(f"artifact publication failed ({type(exc).__name__})") from exc
        self.state = FinalizedState(action)

    def _publish(self) -> None:
        if isinstance(self.publication, PublicCheckoutTarget):
            evidence = self.daydream_dir / "runs" / self.session_id
            fs.overlay_tree(self.daydream_dir, self.source / DAYDREAM, skip=self.daydream_dir / "runs")
            if evidence.is_dir():
                fs.publish_new_tree(evidence, self.source / DAYDREAM / "runs" / self.session_id)
            if self.review_output.is_file():
                fs.publish_file(self.review_output, self.source / REVIEW_OUTPUT)
        for route in self._destinations:
            if not route.live and route.write_path.is_file():
                fs.publish_file(route.write_path, route.requested)
        stage = self.run_root / "bundle"
        if isinstance(self.bundle, DumpBundle) and stage.is_dir():
            fs.overlay_tree(stage, self.bundle.path)

    def _retain(self, retained: int) -> None:
        public = isinstance(self.publication, PublicCheckoutTarget)
        for runs in (self.owner.runs, *([self.source / DAYDREAM / "runs"] if public else [])):
            if retention.prune_runs(runs, current=self.session_id, retained=retained):
                _warn(f"Some finished run directories under {runs} could not be cleaned; they were left in place.")

    def close(self, retained_runs: int) -> None:
        """Roll back an unfinalized run, bound finished runs under the still-held lock, then release it."""
        try:
            if not isinstance(self.state, FinalizedState | ClosedState):
                self.source_code.validate()
                unpark_public_roots(self.owner)
            self._retain(retained_runs)
        finally:
            self.state = ClosedState()
            if self._lock is not None:
                release_workspace_lock(self._lock)
                self._lock = None


def _open_session(
    checkout: Path | IsolatedRepo, session_id: str, owner: PrivateWorkspaceOwner,
    publication: PublicationTarget, bundle: BundleDestination,
) -> ArtifactSession:
    if not session_id or session_id in (".", "..") or any(char in session_id for char in "\0/\\"):
        raise ArtifactVisibilityError("artifact session id is invalid")
    source_git = None
    if isinstance(checkout, Path):
        validate_private_workspace_owner(owner, source=owner.source, repo=checkout)
        repo = checkout
    else:
        repo = checkout.root
        # A prepared immutable tree is its owner's source; every other capture lives in the owner's worktrees.
        source_git = checkout.git if repo == owner.source else None
        validate_private_workspace_owner(owner, source=owner.source, git=source_git)
        if source_git is None and not repo.is_relative_to(owner.worktrees):
            raise ArtifactVisibilityError("captured review source is outside its private workspace owner")
        checkout.validate()
    session = ArtifactSession(repo, owner, session_id, publication, bundle)
    session.source_git = source_git or session.source_git
    session._open()  # noqa: SLF001 - the opener owns the session's lock lifecycle
    return session


@asynccontextmanager
async def open_artifact_session(
    checkout: Path | IsolatedRepo, *, session_id: str, owner: PrivateWorkspaceOwner,
    publication: PublicationTarget, bundle: BundleDestination | None = None,
    retained_runs: int = DEFAULT_RETAINED_RUNS,
) -> AsyncIterator[ArtifactSession]:
    """Open one run's artifact session for models working in *checkout*, holding its lock until it closes."""
    with anyio.CancelScope(shield=True):
        session = await anyio.to_thread.run_sync(
            _open_session, checkout, session_id, owner, publication, NoBundle() if bundle is None else bundle)
    token = _SESSION.set(session)
    try:
        yield session
    except BaseException as primary:
        try:
            with anyio.CancelScope(shield=True):
                await anyio.to_thread.run_sync(session.close, retained_runs)
        except Exception as recovery_error:  # noqa: BLE001 - the body's failure stays primary
            primary.add_note(f"artifact recovery retained a closed conflict ({type(recovery_error).__name__})")
        raise
    else:
        with anyio.CancelScope(shield=True):
            await anyio.to_thread.run_sync(session.close, retained_runs)
    finally:
        _SESSION.reset(token)


def _routing_session(repo: Path, session: ArtifactSession | None, *, allow_standalone: bool) -> ArtifactSession | None:
    """Admit one session under the shared strict or standalone routing policy."""
    if session is None:
        if not allow_standalone:
            raise ArtifactVisibilityError("an explicit artifact session is required for strict artifact routing")
        session = _SESSION.get()
    if session is not None:
        session._route_repo(repo)  # noqa: SLF001 - module-owned routing policy
    return session


def artifact_dir_for(repo: Path, *, session: ArtifactSession | None = None, allow_standalone: bool = False) -> Path:
    """Routed ``.daydream`` path: the session's private tree, or (affirmed standalone) ``repo/.daydream``."""
    session = _routing_session(repo, session, allow_standalone=allow_standalone)
    return repo / DAYDREAM if session is None else session.daydream_dir


def review_output_path_for(
    repo: Path, *, session: ArtifactSession | None = None, allow_standalone: bool = False,
) -> Path:
    """Routed ``.review-output.md`` path for *repo* (see :func:`artifact_dir_for`)."""
    session = _routing_session(repo, session, allow_standalone=allow_standalone)
    return repo / REVIEW_OUTPUT if session is None else session.review_output


def artifact_session_active() -> bool:
    """Whether the current task is bound to one live artifact session."""
    return _SESSION.get() is not None


def assert_model_cwd_clean(cwd: Path) -> None:
    """Refuse a model cwd holding generated roots or overlapping a live external output."""
    declared = fs.absolute_lexical(cwd)
    session = _SESSION.get()
    routes = () if session is None else session.destinations
    if any(route.live and fs.overlaps(declared, route.requested) for route in routes):
        raise ArtifactVisibilityError("model cwd overlaps a live external artifact destination")
    if any(os.path.lexists(declared / name) for name in PUBLIC_ROOTS):
        raise ArtifactVisibilityError("model cwd contains generated Daydream artifacts")

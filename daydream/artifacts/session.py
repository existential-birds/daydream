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
from dataclasses import dataclass, replace
from enum import StrEnum
from pathlib import Path
from typing import TYPE_CHECKING, Literal

import anyio
from rich.console import Console

from daydream.artifacts import storage as fs
from daydream.artifacts.storage import (
    DAYDREAM,
    PUBLIC_ROOTS,
    REVIEW_OUTPUT,
    ArtifactVisibilityError,
    CodeWorkspace,
    PrivateWorkspaceOwner,
)
from daydream.config import DEFAULT_RETAINED_RUNS
from daydream.evidence.documents import TrajectoryDocumentIntegrityError
from daydream.evidence.models import partial_document_path, run_directory, run_document_path
from daydream.git.models import GitError
from daydream.git.repo import RUNTIME_ARTIFACTS, GitRepo
from daydream.ui import print_warning

if TYPE_CHECKING:
    from collections.abc import AsyncIterator

    from daydream.evidence.documents import RunWriteSnapshot, TrajectoryDocumentReference
    from daydream.git.snapshot import IsolatedRepo

_SESSION: ContextVar[ArtifactSession | None] = ContextVar("daydream_artifact_session", default=None)


class OutputLabel(StrEnum):
    """Closed classes of operator-requested output registered before model execution."""

    EXPLICIT_TRAJECTORY = "explicit_trajectory"
    EXPLICIT_TRAJECTORY_PARTIAL = "explicit_trajectory_partial"
    FINDINGS_OUTPUT = "findings_output"


@dataclass(frozen=True)
class RoutedDestination:
    """One registered output: the run writes ``write_path``; ``live`` outputs are written in place."""

    label: OutputLabel
    requested: Path
    write_path: Path
    live: bool = False


@dataclass(frozen=True)
class TrajectoryOutputRoute:
    """The run's private evidence directory and its paired root outputs; only an explicit pair gets copies."""

    run_dir: Path
    full: RoutedDestination
    partial: RoutedDestination
    explicit: bool = False


@dataclass(frozen=True)
class ArtifactTreeSnapshot:
    """A run tree frozen in place; ``trajectories`` holds the documents freeze retained (``None``: no recorder)."""

    session_id: str
    root: Path
    destinations: tuple[RoutedDestination, ...]
    trajectories: RunWriteSnapshot | None = None


@dataclass(frozen=True)
class PublicCheckoutTarget:
    """Publish ``.daydream/`` and ``.review-output.md`` into the checkout, parking them while a model works there."""

    hide_during_run: bool


@dataclass(frozen=True)
class HostedOutputDir:
    """Deliver only registered outputs, under one initially absent hosted directory."""

    path: Path


@dataclass(frozen=True)
class PrivateOnly:
    """Keep every output private; publish only registered explicit outputs."""


type PublicationTarget = PublicCheckoutTarget | HostedOutputDir | PrivateOnly
type FinalizeAction = Literal["publish", "rollback"]


def _warn(message: str) -> None:
    print_warning(Console(stderr=True), message)


class ArtifactSession:
    """Held workspace lock and strict live-path router for one run; ``bundle`` receives ``--dump-artifacts``.

    ``state`` moves active -> frozen (evidence checked, only bundling and finalization remain)
    -> finalized (published or rolled back) -> closed (lock released).
    """

    def __init__(self, repo: Path, owner: PrivateWorkspaceOwner, session_id: str,
                 publication: PublicationTarget, bundle: Path | None, source_git: GitRepo | None) -> None:
        self.owner, self.source, self.session_id = owner, owner.source, session_id
        self.source_git = source_git or GitRepo(owner.source)
        self.publication, self.bundle = publication, bundle
        self.source_code, self.code_workspace = CodeWorkspace(owner.source), CodeWorkspace(repo)
        self.repo = fs.absolute_lexical(repo)
        self.run_root = owner.runs / session_id
        self.daydream_dir, self.review_output = self.run_root / DAYDREAM, self.run_root / REVIEW_OUTPUT
        self.state: Literal["active", "frozen", "finalized", "closed"] = "active"
        self._frozen: ArtifactTreeSnapshot | None = None
        self._destinations: list[RoutedDestination] = []
        self._claimed: list[Path] = []
        self._trajectory: TrajectoryOutputRoute | None = None
        self._lock: int | None = None

    @property
    def destinations(self) -> tuple[RoutedDestination, ...]:
        return tuple(self._destinations)

    def _open(self) -> None:
        if self._tracked(*RUNTIME_ARTIFACTS):
            raise ArtifactVisibilityError("tracked artifact collision blocks the run")
        if self.bundle is not None:
            self._claimed.append(self._admit(self.bundle, leaf="directory"))
        self._lock = fs.acquire_workspace_lock(self.owner, self.session_id)
        try:
            self._prepare()
        except BaseException:
            fs.release_workspace_lock(self._lock)
            self._lock = None
            raise

    def _prepare(self) -> None:
        fs.unpark_public_roots(self.owner)
        fs.refuse_symlinks(self.source / DAYDREAM, leaf="directory")
        fs.refuse_symlinks(self.source / REVIEW_OUTPUT, leaf="file")
        fs.create_private_directory(self.owner.runs)
        if os.path.lexists(self.run_root) or os.path.lexists(self.source / DAYDREAM / "runs" / self.session_id):
            raise ArtifactVisibilityError("artifact session id already exists")
        fs.create_private_directory(self.daydream_dir)
        match self.publication:
            case PublicCheckoutTarget(hide_during_run=True):
                fs.park_public_roots(self.owner)
            case HostedOutputDir(path=path):
                fs.refuse_symlinks(path, leaf="directory")
                try:
                    path.mkdir(mode=0o700)
                except FileExistsError as exc:
                    raise ArtifactVisibilityError("hosted output directory must be initially absent") from exc
            case PublicCheckoutTarget() | PrivateOnly():
                pass

    def _tracked(self, *paths: str) -> bool:
        try:
            return bool(self.source_git.tracked_path_collisions(*paths))
        except GitError as exc:
            raise ArtifactVisibilityError("could not validate artifact Git ownership") from exc

    def _require_active(self) -> None:
        if self.state != "active":
            raise ArtifactVisibilityError("artifact session is frozen and no longer writable")

    def route_repo(self, repo: Path) -> None:
        """Admit *repo* as this active session's checkout."""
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
        protected = [self.owner.root, self.owner.git_common_dir, *self._claimed,
                     *(self.source / name for name in (".git", *PUBLIC_ROOTS)),
                     *([self.repo] if self.repo != self.source else [])]
        if declared == self.source or any(fs.overlaps(declared, path) for path in protected):
            raise ArtifactVisibilityError(f"artifact destination {declared} overlaps protected storage or an output")
        if self.source in declared.parents and self._tracked(declared.relative_to(self.source).as_posix()):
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
            partial = partial_document_path(declared)
            pair = (RoutedDestination(OutputLabel.EXPLICIT_TRAJECTORY, declared, declared),
                    RoutedDestination(OutputLabel.EXPLICIT_TRAJECTORY_PARTIAL, partial, partial))
        else:
            full = self._admit(declared, leaf="file")
            partial = self._admit(partial_document_path(full), leaf="file")
            live = self.source not in full.parents
            pair = (self._explicit(full, OutputLabel.EXPLICIT_TRAJECTORY, live=live),
                    self._explicit(partial, OutputLabel.EXPLICIT_TRAJECTORY_PARTIAL, live=live))
        self._trajectory = TrajectoryOutputRoute(run_dir, *pair, explicit=pair[0].write_path != root_document)
        return self._trajectory

    def write_trajectory_document(self, route: TrajectoryOutputRoute, document: TrajectoryDocumentReference,
                                  status: Literal["complete", "partial"]) -> None:
        """Atomically replace one explicit trajectory output with the root document's accepted prefix."""
        self._require_active()
        if route is not self._trajectory or not route.explicit or document.trajectory_id != self.session_id:
            raise ArtifactVisibilityError("trajectory output route identity mismatch")
        fs.write_private_bytes((route.full if status == "complete" else route.partial).write_path,
                               document.read_bytes())

    def write_review_input(self, repo: Path, relative: Path, text: str) -> Path:
        """Atomically generate a host-named review input inside the owning session."""
        self.route_repo(repo)
        if relative.is_absolute() or not relative.parts or ".." in relative.parts:
            raise ArtifactVisibilityError("review input name is unsafe")
        path = self.daydream_dir / "deep" / "stage-inputs" / relative
        fs.write_private_bytes(path, text.encode("utf-8"))
        return path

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
        self._frozen = ArtifactTreeSnapshot(self.session_id, self.run_root, self.destinations, trajectories)
        self.state = "frozen"
        return self._frozen

    def _require_frozen(self, snapshot: ArtifactTreeSnapshot) -> None:
        if self.state != "frozen" or self._frozen is not snapshot:
            raise ArtifactVisibilityError("artifact session is not ready for frozen finalization")

    def bundle_stage(self, snapshot: ArtifactTreeSnapshot) -> Path:
        """Create the private stage the run bundle is assembled in; finalization merges it."""
        self._require_frozen(snapshot)
        if self.bundle is None:
            raise ArtifactVisibilityError("no run bundle destination was registered")
        (stage := self.run_root / "bundle").mkdir(mode=0o700)
        return stage

    def finalize(self, snapshot: ArtifactTreeSnapshot, *, action: FinalizeAction) -> None:
        """Return any parked tree, then publish every output or (``rollback``) leave them untouched."""
        self._require_frozen(snapshot)
        self.source_code.validate()  # never install into a missing or replaced checkout
        fs.unpark_public_roots(self.owner)
        if action == "publish":
            try:
                self._publish()
            except OSError as exc:
                raise ArtifactVisibilityError(f"artifact publication failed ({type(exc).__name__})") from exc
        self.state = "finalized"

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
        if self.bundle is not None and (self.run_root / "bundle").is_dir():
            fs.overlay_tree(self.run_root / "bundle", self.bundle)

    def close(self, retained_runs: int) -> None:
        """Roll back an unfinalized run, bound finished runs under the still-held lock, then release it."""
        try:
            if self.state in ("active", "frozen"):
                self.source_code.validate()
                fs.unpark_public_roots(self.owner)
            public = isinstance(self.publication, PublicCheckoutTarget)
            for runs in (self.owner.runs, *([self.source / DAYDREAM / "runs"] if public else [])):
                if fs.prune_runs(runs, current=self.session_id, retained=retained_runs):
                    _warn(f"Some finished run directories under {runs} could not be cleaned; they were left in place.")
        finally:
            self.state = "closed"
            if self._lock is not None:
                fs.release_workspace_lock(self._lock)
                self._lock = None


def _open_session(checkout: Path | IsolatedRepo, session_id: str, owner: PrivateWorkspaceOwner,
                  publication: PublicationTarget, bundle: Path | None) -> ArtifactSession:
    if not session_id or session_id in (".", "..") or any(char in session_id for char in "\0/\\"):
        raise ArtifactVisibilityError("artifact session id is invalid")
    source_git = None
    if isinstance(checkout, Path):
        fs.validate_private_workspace_owner(owner, source=owner.source, repo=checkout)
        repo = checkout
    else:
        repo = checkout.root
        # A prepared immutable tree is its owner's source; every other capture lives in the owner's worktrees.
        source_git = checkout.git if repo == owner.source else None
        fs.validate_private_workspace_owner(owner, source=owner.source, git=source_git)
        if source_git is None and not repo.is_relative_to(owner.worktrees):
            raise ArtifactVisibilityError("captured review source is outside its private workspace owner")
        checkout.validate()
    session = ArtifactSession(repo, owner, session_id, publication, bundle, source_git)
    session._open()  # noqa: SLF001 - the opener owns the session's lock lifecycle
    return session


@asynccontextmanager
async def open_artifact_session(
    checkout: Path | IsolatedRepo, *, session_id: str, owner: PrivateWorkspaceOwner,
    publication: PublicationTarget, bundle: Path | None = None, retained_runs: int = DEFAULT_RETAINED_RUNS,
) -> AsyncIterator[ArtifactSession]:
    """Open one run's artifact session for models working in *checkout*, holding its lock until it closes."""
    with anyio.CancelScope(shield=True):
        session = await anyio.to_thread.run_sync(_open_session, checkout, session_id, owner, publication, bundle)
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


def artifact_dir_for(repo: Path, *, session: ArtifactSession | None = None, allow_standalone: bool = False,
                     name: str = DAYDREAM) -> Path:
    """Routed ``.daydream`` (or ``name=REVIEW_OUTPUT``) path: the session's private tree, or (affirmed
    standalone, with no task-bound session) ``repo/<name>``."""
    if session is None and not allow_standalone:
        raise ArtifactVisibilityError("an explicit artifact session is required for strict artifact routing")
    session = session or _SESSION.get()
    if session is None:
        return repo / name
    session.route_repo(repo)
    return session.run_root / name


def review_output_path_for(repo: Path, *, session: ArtifactSession | None = None,
                           allow_standalone: bool = False) -> Path:
    """Routed ``.review-output.md`` path for *repo* (see :func:`artifact_dir_for`)."""
    return artifact_dir_for(repo, session=session, allow_standalone=allow_standalone, name=REVIEW_OUTPUT)


def artifact_session_active() -> bool:
    """Whether the current task is bound to one live artifact session."""
    return _SESSION.get() is not None


def assert_model_cwd_clean(cwd: Path) -> None:
    """Refuse a model cwd holding generated roots or overlapping a live external output."""
    declared = fs.absolute_lexical(cwd)
    session = _SESSION.get()
    routes = session.destinations if session else ()
    if any(route.live and fs.overlaps(declared, route.requested) for route in routes):
        raise ArtifactVisibilityError("model cwd overlaps a live external artifact destination")
    if any(os.path.lexists(declared / name) for name in PUBLIC_ROOTS):
        raise ArtifactVisibilityError("model cwd contains generated Daydream artifacts")

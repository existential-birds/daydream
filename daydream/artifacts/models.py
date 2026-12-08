"""Artifact vocabulary: errors, private owner, output routes, publication targets and session states."""

from __future__ import annotations

from dataclasses import dataclass
from enum import StrEnum
from typing import TYPE_CHECKING, Literal

if TYPE_CHECKING:
    from pathlib import Path

    from daydream.evidence.documents import RunWriteSnapshot

DAYDREAM = ".daydream"
REVIEW_OUTPUT = ".review-output.md"
#: Public roots a hidden in-place run parks, in park order.
PUBLIC_ROOTS = (DAYDREAM, REVIEW_OUTPUT)


class ArtifactVisibilityError(RuntimeError):
    """A run artifact namespace could not be opened or used safely."""


class ArtifactSourceUnavailableError(ArtifactVisibilityError):
    """An expected held checkout is missing or inaccessible, with its OS cause."""


@dataclass(frozen=True)
class PrivateWorkspaceOwner:
    """One checkout's private root: ``<base>/workspaces/<sha256(source, git common dir)>``."""

    source: Path
    git_common_dir: Path
    workspace_key: str
    root: Path

    @property
    def runs(self) -> Path:
        return self.root / "runs"

    @property
    def worktrees(self) -> Path:
        return self.root / "worktrees"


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


@dataclass(frozen=True)
class DumpBundle:
    """Merge the ``--dump-artifacts`` run bundle into ``path``, preserving unrelated files."""

    path: Path


@dataclass(frozen=True)
class NoBundle:
    """No run bundle was requested."""


type BundleDestination = DumpBundle | NoBundle
type FinalizeAction = Literal["publish", "rollback"]


@dataclass(frozen=True)
class ActiveState:
    """The run may write through the session."""


@dataclass(frozen=True)
class FrozenState:
    """Evidence is checked in place; only bundling and finalization remain."""

    snapshot: ArtifactTreeSnapshot


@dataclass(frozen=True)
class FinalizedState:
    """Outputs were published or the parked public tree returned."""

    action: FinalizeAction


@dataclass(frozen=True)
class ClosedState:
    """The workspace lock is released."""


type SessionState = ActiveState | FrozenState | FinalizedState | ClosedState

"""What one run was asked to do: a frozen ``RunSpec`` of tagged unions.

Each ``RunMode`` names one CLI verb, so illegal flag combinations are
unrepresentable instead of rejected case by case. ``ModelPolicy`` owns
backend/model/effort precedence: CLI global > ``[phases.<name>]`` > file global
> the backend's packaged table.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Literal, assert_never

from daydream.config import PHASE_DEFAULT_EFFORT, PHASE_DEFAULT_MODELS
from daydream.producer_provenance import RunTelemetryIdentity
from daydream.repo_config import PhaseSettings, RepoConfig

if TYPE_CHECKING:
    from collections.abc import Iterable
    from pathlib import Path

    from daydream.observability.config import ObservabilityConfig
    from daydream.review_profile import ResolvedProfile

type Assume = Literal["yes", "no"]
type DiagramKind = Literal["auto", "sequence", "flowchart", "both"]
type ImproveEffort = Literal["quick", "standard", "deep"]
type ImproveFocus = Literal["security", "performance", "tests", "branch"]


@dataclass(frozen=True)
class Interactive:
    """Prompt on a TTY unless CI is set; ``assume`` pre-answers yes/no gates."""

    assume: Assume | None = None


@dataclass(frozen=True)
class Unattended:
    """Never prompt: each gate takes ``assume`` or its safe default."""

    assume: Assume | None = None


type InteractionMode = Interactive | Unattended


@dataclass(frozen=True, kw_only=True)
class LocalCheckout:
    """Review the checkout in place, or in an ephemeral worktree when ``worktree``."""

    base: str | None = None
    worktree: bool = False


@dataclass(frozen=True, kw_only=True)
class BranchTarget:
    """Review ``origin/<branch>`` in an ephemeral worktree."""

    branch: str
    base: str | None = None


@dataclass(frozen=True, kw_only=True)
class PinnedPRTarget:
    """Bind the run to PR ``number``, reviewing its ``branch`` (or, with ``worktree``, HEAD) in a worktree."""

    number: int
    branch: str | None = None
    base: str | None = None
    worktree: bool = False


type GitTarget = LocalCheckout | BranchTarget | PinnedPRTarget


@dataclass(frozen=True)
class DumpBundle:
    """Merge the finalized run bundle into ``directory``."""

    directory: Path


@dataclass(frozen=True)
class NoArchive:
    """Keep run evidence in private storage only."""


type ArchiveMode = DumpBundle | NoArchive


@dataclass(frozen=True)
class PinnedRepo:
    """Record and publish against ``owner/repo``, never discovering another."""

    slug: str


@dataclass(frozen=True)
class DiscoverRepo:
    """After session authentication, ask gh for the base repository and the branch's open PR (the CLI)."""


@dataclass(frozen=True)
class LocalRepo:
    """Resolve provenance from the local checkout only, without remote discovery (embedders)."""


type RepoProvenance = PinnedRepo | DiscoverRepo | LocalRepo


@dataclass(frozen=True)
class LocalReviewMode:
    """Review and write a report (the default)."""


@dataclass(frozen=True)
class PRCommentMode:
    """Review and post the findings to the target PR."""


@dataclass(frozen=True)
class FindingsExportMode:
    """Review and write a commit-bound findings artifact for ``post-findings``."""

    path: Path


@dataclass(frozen=True)
class FixLoopMode:
    """Review, then fix, test, commit and push behind the fix gate; ``copy`` adds ignored files to the worktree."""

    test_command: str | None = None
    copy: tuple[Path, ...] = ()


@dataclass(frozen=True)
class DiagramOnlyMode:
    """Generate grounded diagrams only; post them, or export them to ``findings_out``."""

    kind: DiagramKind = "auto"
    findings_out: Path | None = None


@dataclass(frozen=True, kw_only=True)
class ImproveAuditMode:
    """Audit the repository and write improvement plans."""

    effort: ImproveEffort = "standard"
    focus: ImproveFocus | None = None
    scope: str | None = None


@dataclass(frozen=True, kw_only=True)
class ImprovePlanMode:
    """Write one plan for an operator-described improvement."""

    description: str
    effort: ImproveEffort = "standard"
    scope: str | None = None


type ReviewMode = LocalReviewMode | PRCommentMode | FindingsExportMode | FixLoopMode
type ImproveMode = ImproveAuditMode | ImprovePlanMode
type RunMode = ReviewMode | DiagramOnlyMode | ImproveMode


@dataclass(frozen=True)
class FrozenAuthorDescription:
    """Supplied author context bound to a frozen source revision by an embedder."""

    head_sha: str
    description: str

    def for_head(self, head_sha: str | None) -> str:
        """Return the description, refusing an analyzed revision other than the one it was frozen for."""
        if self.head_sha != head_sha:
            raise ValueError("frozen author description does not match analyzed HEAD")
        return self.description


@dataclass(frozen=True, kw_only=True)
class ModelChoice:
    """CLI-global backend, model and effort; ``None`` defers to repository policy."""

    backend: str | None = None
    model: str | None = None
    reasoning_effort: str | None = None


@dataclass(frozen=True, kw_only=True)
class ReviewOptions:
    """Review modifiers; ``None`` switches defer to repository policy."""

    ignore_paths: tuple[str, ...] = ()
    approved_head_sha: str | None = None
    author: FrozenAuthorDescription | None = None
    profile_path: Path | None = None
    profile: ResolvedProfile | None = None
    diagram: DiagramKind | Literal["off"] | None = None
    change_summary: bool | None = None
    risk: bool | None = None
    approve_on_clean: bool = False
    file_scope_issues: bool | None = None


@dataclass(frozen=True, kw_only=True)
class EvidenceOptions:
    """Operator evidence routes; ``capture=None`` captures only when a Hub destination is configured."""

    observability: ObservabilityConfig | None = None
    trajectory_path: Path | None = None
    capture: bool | None = None
    store_path: Path | None = None
    hub_repo: str | None = None
    telemetry: RunTelemetryIdentity | None = None

    def __post_init__(self) -> None:
        if self.telemetry is not None and not isinstance(self.telemetry, RunTelemetryIdentity):
            raise TypeError("EvidenceOptions.telemetry must be a RunTelemetryIdentity or None")


@dataclass(frozen=True, kw_only=True)
class Presentation:
    """Terminal presentation: ``quiet`` hides agent tool output, ``log_mode`` emits plain text."""

    quiet: bool = True
    log_mode: bool = False
    cleanup: bool | None = None


@dataclass(frozen=True, kw_only=True)
class RunSpec:
    """One run's immutable request."""

    mode: RunMode = field(default_factory=LocalReviewMode)
    target: Path | None = None
    git: GitTarget = field(default_factory=LocalCheckout)
    interaction: InteractionMode = field(default_factory=Interactive)
    models: ModelChoice = field(default_factory=ModelChoice)
    review: ReviewOptions = field(default_factory=ReviewOptions)
    evidence: EvidenceOptions = field(default_factory=EvidenceOptions)
    archive: ArchiveMode = field(default_factory=NoArchive)
    presentation: Presentation = field(default_factory=Presentation)
    github: RepoProvenance = field(default_factory=LocalRepo)

    @property
    def findings_out(self) -> Path | None:
        """The commit-bound findings artifact this run writes, if any."""
        match self.mode:
            case FindingsExportMode(path=path) | DiagramOnlyMode(findings_out=path):
                return path
            case LocalReviewMode() | PRCommentMode() | FixLoopMode() | ImproveAuditMode() | ImprovePlanMode():
                return None
            case unreachable:
                assert_never(unreachable)

    @property
    def pinned_pr(self) -> int | None:
        """The PR number the operator pinned, if any."""
        return self.git.number if isinstance(self.git, PinnedPRTarget) else None

    @property
    def branch(self) -> str | None:
        """The remote branch selected for an ephemeral worktree, if any."""
        return None if isinstance(self.git, LocalCheckout) else self.git.branch


def is_improve(mode: RunMode) -> bool:
    """Whether the mode runs the Improve audit or plan flow."""
    return isinstance(mode, ImproveAuditMode | ImprovePlanMode)


@dataclass(frozen=True)
class ModelPolicy:
    """Resolve each phase's backend, model and effort from CLI globals and repository policy."""

    choice: ModelChoice
    repo: RepoConfig

    def _phase(self, phase: str) -> PhaseSettings:
        return self.repo.phases.get(phase, PhaseSettings())

    def default_backend(self) -> str:
        """The general backend, never a phase override: recorded identity stays distinct from review provenance."""
        return self.choice.backend or self.repo.backend or "claude"

    def backend(self, phase: str) -> str:
        """CLI global > file phase > file global > Claude."""
        return self.choice.backend or self._phase(phase).backend or self.repo.backend or "claude"

    def model(self, phase: str) -> str | None:
        """CLI global > file phase > file global > the resolved backend's packaged table."""
        return (self.choice.model or self._phase(phase).model or self.repo.model
                or PHASE_DEFAULT_MODELS.get(self.backend(phase), {}).get(phase))

    def reasoning_effort(self, phase: str) -> str | None:
        """As ``model``; ``None`` leaves the backend's ambient default (e.g. Codex config) intact."""
        return (self.choice.reasoning_effort or self._phase(phase).reasoning_effort or self.repo.reasoning_effort
                or PHASE_DEFAULT_EFFORT.get(self.backend(phase), {}).get(phase))

    def phase_settings(self, phases: Iterable[str]) -> dict[str, dict[str, str | None]]:
        """Each phase's resolved settings as handed to the backend, not what a provider served."""
        return {phase: {"backend": self.backend(phase), "model": self.model(phase),
                        "reasoning_effort": self.reasoning_effort(phase)} for phase in phases}

    def selectable_backends(self) -> set[str]:
        """Every adapter a phase of this run can select, so a broken SDK fails before any work."""
        phases = ("review", "fix", "test", *self.repo.phases)
        return {self.default_backend(), *(self.backend(phase) for phase in phases)}


def flow_label(mode: RunMode) -> str:
    """The recorded flow name for ``mode``: ``deep``, ``diagram`` or ``improve``."""
    if isinstance(mode, DiagramOnlyMode):
        return "diagram"
    return "improve" if is_improve(mode) else "deep"

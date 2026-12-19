"""What one run was asked to do: a frozen ``RunSpec`` of tagged unions.

Each ``RunMode`` names one CLI verb, so illegal flag combinations are
unrepresentable instead of rejected case by case. A ``FlowMode`` is a mode whose
orchestrator ships in another package. ``ModelPolicy`` owns backend/model/effort
precedence: CLI global > ``[phases.<name>]`` > file global > the packaged table.
"""

from __future__ import annotations

import re
import unicodedata
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Annotated, ClassVar, Literal, Never

from pydantic import AfterValidator, BaseModel, ConfigDict, StringConstraints, model_validator

from daydream.config import PHASE_DEFAULT_EFFORT, PHASE_DEFAULT_MODELS
from daydream.repo_config import PhaseSettings, RepoConfig

if TYPE_CHECKING:
    from collections.abc import Iterable, Mapping
    from pathlib import Path

    from daydream.observability.config import ObservabilityConfig
    from daydream.review_profile import ResolvedProfile

type Assume = Literal["yes", "no"]
# Backend name -> phase name -> packaged default model or reasoning effort.
type PhaseTable = Mapping[str, Mapping[str, str]]


@dataclass(frozen=True)
class Interactive:
    """Prompt on a TTY unless CI is set; ``assume`` pre-answers yes/no gates."""

    assume: Assume | None = None


@dataclass(frozen=True)
class Unattended:
    """Never prompt: each gate takes ``assume`` or its safe default."""

    assume: Assume | None = None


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


@dataclass(frozen=True)
class PinnedRepo:
    """Record and publish against ``owner/repo``, never discovering another."""

    slug: str


@dataclass(frozen=True)
class DiscoverRepo:
    """After session authentication, ask GitHub for the base repository and the branch's open PR (the CLI)."""


@dataclass(frozen=True)
class LocalRepo:
    """Resolve provenance from the local checkout only, without remote discovery.

    Embedders choose it; the CLI chooses it for a pinned local review. A run that does not post resolves no
    GitHub identity either, so it needs no credentials and makes no GitHub call.
    """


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
    """Review, then fix, test, commit and push behind the fix gate."""

    test_command: str | None = None


class FlowMode[SessionT = Never, ArtifactsT = Never](ABC):
    """A mode whose orchestrator ships in another package; the runner still owns its workspace and evidence.

    ``run`` receives the runner's ``RunSession`` and ``RunArtifacts`` (typed ``Never`` here to avoid an
    import cycle). ``allow_unborn`` admits an unborn checkout; ``models_in_snapshot`` keeps the public
    checkout visible because every model turn runs in the flow's own snapshot; the tables replace core defaults.
    """

    flow: ClassVar[str]
    allow_unborn: ClassVar[bool] = False
    models_in_snapshot: ClassVar[bool] = False
    model_defaults: ClassVar[PhaseTable] = {}
    effort_defaults: ClassVar[PhaseTable] = {}

    def posts_to_github(self, repo: RepoConfig) -> bool:  # noqa: ARG002 - flows may consult repository policy
        """Whether the run may write to GitHub, which decides whether an App session mints a token."""
        return False

    @abstractmethod
    async def run(self, session: SessionT, run_artifacts: ArtifactsT) -> int: ...


type ReviewMode = LocalReviewMode | PRCommentMode | FindingsExportMode | FixLoopMode
type RunMode = ReviewMode | FlowMode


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
    """Review modifiers; ``None`` switches defer to repository policy.

    ``expected_diff_key`` is the SHA-256 of the diff a pinned local review must analyse.
    """

    ignore_paths: tuple[str, ...] = ()
    approved_head_sha: str | None = None
    expected_diff_key: str | None = None
    author: FrozenAuthorDescription | None = None
    profile_path: Path | None = None
    profile: ResolvedProfile | None = None
    change_summary: bool | None = None
    risk: bool | None = None
    approve_on_clean: bool = False


def _label(value: str) -> str:
    if value != value.strip() or any(unicodedata.category(ch) in {"Cc", "Cf", "Cs", "Zl", "Zp"} for ch in value):
        raise ValueError("labels must be non-blank without surrounding whitespace, control or bidi characters")
    return value


def _nonzero(value: str) -> str:
    if set(value) == {"0"}:
        raise ValueError("trace_id must be a non-zero 32-hex OTel trace ID")
    return value


_TRACEPARENT_PATTERN = r"^00-[0-9a-f]{32}-[0-9a-f]{16}-[0-9a-f]{2}$"
_TRACEPARENT = re.compile(_TRACEPARENT_PATTERN)


def _valid_traceparent(value: str) -> str:
    if _TRACEPARENT.fullmatch(value) is None:
        raise ValueError("traceparent must be a lowercase W3C version 00 traceparent")
    _, trace_id, span_id, _flags = value.split("-")
    if trace_id == "0" * 32:
        raise ValueError("traceparent trace ID must be a non-zero 32-hex OTel trace ID")
    if span_id == "0" * 16:
        raise ValueError("traceparent parent span ID must be a non-zero 16-hex OTel span ID")
    return value


Label = Annotated[str, StringConstraints(min_length=1, max_length=256), AfterValidator(_label)]
Sha256Hex = Annotated[str, StringConstraints(pattern=r"^[0-9a-fA-F]{64}$", to_lower=True)]
TraceParent = Annotated[str, StringConstraints(pattern=_TRACEPARENT_PATTERN), AfterValidator(_valid_traceparent)]


class ProducerProvenanceOverride(BaseModel):
    """Explicit executable identity overrides for cloud or packaged runtimes."""

    model_config = ConfigDict(extra="forbid", frozen=True, strict=True)
    commit: Label | None = None
    wheel_sha256: Sha256Hex | None = None
    runtime_sha256: Sha256Hex | None = None
    install_source: Label | None = None


class RunTelemetryIdentity(BaseModel):
    """Caller-supplied cloud/job telemetry identity correlated across evidence and the line-1 run envelope."""

    model_config = ConfigDict(extra="forbid", frozen=True, strict=True)
    attempt_id: Label | None = None
    job_id: Label | None = None
    trace_id: Annotated[str, StringConstraints(pattern=r"^[0-9a-fA-F]{32}$", to_lower=True),
                        AfterValidator(_nonzero)] | None = None
    traceparent: TraceParent | None = None
    producer: ProducerProvenanceOverride | None = None

    @model_validator(mode="after")
    def _trace_ids_agree(self) -> RunTelemetryIdentity:
        if (self.trace_id is not None and self.traceparent is not None
                and self.trace_id != self.traceparent.split("-")[1]):
            raise ValueError("trace_id conflicts with traceparent trace ID")
        return self

    @property
    def effective_trace_id(self) -> str | None:
        """The explicit trace ID, else the validated traceparent trace ID."""
        if self.trace_id is not None:
            return self.trace_id
        return None if self.traceparent is None else self.traceparent.split("-")[1]


def effective_telemetry(
    declared: RunTelemetryIdentity | None, planned: RunTelemetryIdentity | None,
) -> RunTelemetryIdentity | None:
    """Resolve hosted and planned telemetry identities, refusing conflicting explicit values."""
    if declared is not None and planned is not None and declared != planned:
        raise ValueError("conflicting telemetry identities on hosted_policy and spec.evidence")
    return declared or planned


@dataclass(frozen=True, kw_only=True)
class EvidenceOptions:
    """Operator evidence routes; ``capture`` commits the run record to the local store at ``store_path``.

    ``result_path`` receives the result file (``run_result.ReviewResult``).
    """

    observability: ObservabilityConfig | None = None
    trajectory_path: Path | None = None
    result_path: Path | None = None
    capture: bool = False
    store_path: Path | None = None
    telemetry: RunTelemetryIdentity | None = None

    def __post_init__(self) -> None:
        if self.telemetry is not None and not isinstance(self.telemetry, RunTelemetryIdentity):
            raise TypeError("EvidenceOptions.telemetry must be a RunTelemetryIdentity or None")


@dataclass(frozen=True, kw_only=True)
class Presentation:
    """Terminal presentation: ``quiet`` hides agent tool output, ``log_mode`` emits plain text."""

    quiet: bool = True
    log_mode: bool = False


@dataclass(frozen=True, kw_only=True)
class RunSpec:
    """One run's immutable request."""

    mode: RunMode = field(default_factory=LocalReviewMode)
    target: Path | None = None
    git: GitTarget = field(default_factory=LocalCheckout)
    interaction: Interactive | Unattended = field(default_factory=Interactive)
    models: ModelChoice = field(default_factory=ModelChoice)
    review: ReviewOptions = field(default_factory=ReviewOptions)
    evidence: EvidenceOptions = field(default_factory=EvidenceOptions)
    archive: DumpBundle | NoArchive = field(default_factory=NoArchive)
    presentation: Presentation = field(default_factory=Presentation)
    github: PinnedRepo | DiscoverRepo | LocalRepo = field(default_factory=LocalRepo)

    @property
    def findings_out(self) -> Path | None:
        return self.mode.path if isinstance(self.mode, FindingsExportMode) else None

    @property
    def pinned_pr(self) -> int | None:
        return self.git.number if isinstance(self.git, PinnedPRTarget) else None

    @property
    def branch(self) -> str | None:
        """The remote branch selected for an ephemeral worktree."""
        return None if isinstance(self.git, LocalCheckout) else self.git.branch

    @property
    def worktree(self) -> bool:
        """Whether the operator forced an ephemeral worktree without naming a branch."""
        return not isinstance(self.git, BranchTarget) and self.git.worktree


@dataclass(frozen=True)
class ModelPolicy:
    """Resolve each phase's backend, model and effort from CLI globals and repository policy."""

    choice: ModelChoice
    repo: RepoConfig
    model_table: PhaseTable = field(default_factory=lambda: PHASE_DEFAULT_MODELS)
    effort_table: PhaseTable = field(default_factory=lambda: PHASE_DEFAULT_EFFORT)

    @classmethod
    def for_run(cls, spec: RunSpec, repo: RepoConfig) -> ModelPolicy:
        """The run's policy; a flow mode's packaged tables replace the core defaults."""
        if isinstance(spec.mode, FlowMode):
            return cls(spec.models, repo, spec.mode.model_defaults, spec.mode.effort_defaults)
        return cls(spec.models, repo)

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
                or self.model_table.get(self.backend(phase), {}).get(phase))

    def reasoning_effort(self, phase: str) -> str | None:
        """As ``model``; ``None`` leaves the backend's ambient default (e.g. Codex config) intact."""
        return (self.choice.reasoning_effort or self._phase(phase).reasoning_effort or self.repo.reasoning_effort
                or self.effort_table.get(self.backend(phase), {}).get(phase))

    def phase_settings(self, phases: Iterable[str]) -> dict[str, dict[str, str | None]]:
        """Each phase's resolved settings as handed to the backend, not what a provider served."""
        return {phase: {"backend": self.backend(phase), "model": self.model(phase),
                        "reasoning_effort": self.reasoning_effort(phase)} for phase in phases}

    def selectable_backends(self) -> set[str]:
        """Every adapter a phase of this run can select, so a broken SDK fails before any work."""
        phases = ("review", "fix", "test", *self.repo.phases)
        return {self.default_backend(), *(self.backend(phase) for phase in phases)}


def flow_label(mode: RunMode) -> str:
    """The recorded flow name for ``mode``: ``deep`` or the flow mode's own label."""
    return mode.flow if isinstance(mode, FlowMode) else "deep"

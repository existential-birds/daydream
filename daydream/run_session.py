"""The resolved run: spec, repository policy, workspace and run-owned capabilities.

The runner builds one ``RunSession`` after it owns the workspace, artifact
session and GitHub identity, then hands it to the selected orchestrator. GitHub
execution input is a capability excluded from repr; never copy it into artifacts.
A session without an artifact session is a standalone run that writes to the
public checkout, which callers must construct deliberately.
"""

from __future__ import annotations

from contextlib import suppress
from dataclasses import dataclass, field
from types import MappingProxyType
from typing import TYPE_CHECKING, assert_never

from daydream import git_ops, github_app
from daydream.backends import Backend, BackendExecutionInput, create_backend, is_adapter_instance
from daydream.git_ops import GitError
from daydream.github_app import GitHubExecutionInput
from daydream.review_profile import Pipeline, ResolvedProfile, build_default_profile
from daydream.run_spec import (
    DiagramOnlyMode,
    DiscoverRepo,
    FindingsExportMode,
    FixLoopMode,
    ImproveAuditMode,
    ImprovePlanMode,
    LocalReviewMode,
    ModelPolicy,
    PinnedRepo,
    PRCommentMode,
    RunSpec,
    is_improve,
)
from daydream.test_execution import TestPolicy

if TYPE_CHECKING:
    from collections.abc import Mapping
    from pathlib import Path

    from daydream.artifacts.models import PrivateWorkspaceOwner
    from daydream.artifacts.session import ArtifactSession
    from daydream.repo_config import RepoConfig
    from daydream.workspace import AuditWorkspace, WorkContext

type _CacheKey = tuple[str, str | None, str | None, Path | None]


@dataclass(frozen=True)
class BackendInputs:
    """Embedded runtime inputs per backend name, with a default; omitted for ordinary CLI runs."""

    default: BackendExecutionInput
    by_backend: Mapping[str, BackendExecutionInput | None] = field(default_factory=dict)

    def __post_init__(self) -> None:
        object.__setattr__(self, "by_backend", MappingProxyType(dict(self.by_backend)))

    def for_backend(self, name: str) -> BackendExecutionInput | None:
        return self.by_backend.get(name, self.default)


@dataclass
class BackendPool:
    """Construct and cache phase backends by resolved backend, model, effort and audit root."""

    policy: ModelPolicy
    inputs: BackendInputs | None = None
    cache: dict[_CacheKey, Backend] = field(default_factory=dict, repr=False)

    def get(self, phase: str, *, cwd: Path | None = None, audit: AuditWorkspace | None = None) -> Backend:
        """Return this pool's backend for ``phase``; ``cwd`` only resolves Pi's configured default model."""
        name, model, effort = self.policy.backend(phase), self.policy.model(phase), self.policy.reasoning_effort(phase)
        audit_root = audit.repo.resolve(strict=True) if audit is not None else None
        key = (name, model, effort, audit_root)
        if key not in self.cache:
            self.cache[key] = resolve_backend(
                self.policy, phase, cwd=cwd, audit=audit,
                execution_input=None if self.inputs is None else self.inputs.for_backend(name),
            )
        return self.cache[key]

    def fresh(self) -> BackendPool:
        """An empty pool with the same policy: a bound review context never leaks into a later phase."""
        return BackendPool(self.policy, self.inputs)


def resolve_backend(
    policy: ModelPolicy, phase: str, *, cwd: Path | None = None, audit: AuditWorkspace | None = None,
    execution_input: BackendExecutionInput | None = None,
) -> Backend:
    """Construct one uncached phase backend from the resolved policy."""
    name = policy.backend(phase)
    return create_backend(
        name, policy.model(phase), reasoning_effort=policy.reasoning_effort(phase),
        audit_root=None if audit is None else audit.repo.resolve(strict=True),
        audit_outward_symlinks=frozenset() if audit is None else audit.outward_symlinks,
        cwd=cwd,
        execution_input=execution_input,
    )


@dataclass(frozen=True, kw_only=True)
class GitHubTarget:
    """Resolved GitHub provenance: repository slug, PR number and the acting login."""

    repo: str | None = None
    pr_number: int | None = None
    identity: str = "unknown"


def posts_to_github(spec: RunSpec, repo: RepoConfig) -> bool:
    """Whether the run may write to GitHub, which decides whether an App session mints a token."""
    match spec.mode:
        case PRCommentMode() | DiagramOnlyMode() | FixLoopMode():
            return True
        case LocalReviewMode() | FindingsExportMode():
            return False
        case ImproveAuditMode() | ImprovePlanMode():
            return repo.improve.github.publish_issues
        case unreachable:
            assert_never(unreachable)


def resolve_github_session(
    target_dir: Path, spec: RunSpec, repo: RepoConfig, execution: github_app.GitHubExecutionInput | None,
) -> github_app.ResolvedGitHubSession:
    """Resolve the active GitHub identity after source ownership; embedders keep their supplied auth."""
    if execution is not None:
        login = github_app.resolve_user_identity(target_dir, auth=execution.auth)
        return github_app.ResolvedGitHubSession(identity=github_app.GitHubIdentity(login), execution=execution)
    pinned = spec.github.slug if isinstance(spec.github, PinnedRepo) else None
    return github_app.resolve_run_identity(target_dir, pinned, is_posting=posts_to_github(spec, repo))


def _discovered_slug(target_dir: Path, auth: git_ops.GitHubAuth, *, discover: bool) -> str | None:
    """The local origin's repository, refined by gh's selected base repository when discovering."""
    try:
        repository = git_ops.resolve_github_repository(target_dir, base_environment=auth.environment_for_request())
        if discover:
            with suppress(GitError):
                repository = git_ops.gh_repo_view(target_dir, auth=auth) or repository
    except GitError:
        return None
    return None if repository is None else "/".join(repository)


def _branch_pr_number(target_dir: Path, auth: git_ops.GitHubAuth) -> int | None:
    """The open PR number for the checked-out branch, when gh can see one."""
    try:
        pr = git_ops.gh_pr_view(target_dir, None, auth=auth)
    except GitError:
        return None
    number = None if pr is None else pr.get("number")
    return number if isinstance(number, int) else None


def resolve_github_target(target_dir: Path, spec: RunSpec, session: github_app.ResolvedGitHubSession) -> GitHubTarget:
    """Pinned provenance wins; the CLI follows gh's selected base repository and the branch's open PR."""
    auth = session.execution.auth
    discover = isinstance(spec.github, DiscoverRepo)
    slug = spec.github.slug if isinstance(spec.github, PinnedRepo) else _discovered_slug(
        target_dir, auth, discover=discover)
    pr_number = spec.pinned_pr
    if discover and pr_number is None and spec.branch is None and not is_improve(spec.mode):
        pr_number = _branch_pr_number(target_dir, auth)
    return GitHubTarget(repo=slug, pr_number=pr_number, identity=session.identity.login)


@dataclass(kw_only=True)
class RunSession:
    """Run-owned dependencies shared by every orchestrator step."""

    spec: RunSpec
    repo: RepoConfig
    work: WorkContext
    profile: ResolvedProfile
    backends: BackendPool
    github: GitHubExecutionInput = field(default_factory=GitHubExecutionInput, repr=False, compare=False)
    target: GitHubTarget = field(default_factory=GitHubTarget)
    artifacts: ArtifactSession | None = None
    owner: PrivateWorkspaceOwner | None = None
    audit_workspace: AuditWorkspace | None = None

    @property
    def models(self) -> ModelPolicy:
        return self.backends.policy

    @property
    def allow_standalone_artifacts(self) -> bool:
        """A session without a host artifact session may write the public checkout."""
        return self.artifacts is None

    def backend_for(self, phase: str) -> Backend:
        """The cached backend for ``phase``; a Pi backend reviewing captured bytes reads that source."""
        backend = self.backends.get(phase, cwd=self.work.repo, audit=self.audit_workspace)
        if self.work.captured_source is not None and is_adapter_instance(backend, "PiBackend"):
            backend.bind_review_context(self.work.source)
        return backend

    def strategy(self, stage: str) -> str:
        """The resolved profile's strategy text, falling back per stage to the packaged default."""
        strategies = self.profile.profile.strategies
        if stage in strategies:
            return strategies[stage].content
        return build_default_profile().strategies[stage].content

    def pipeline(self) -> Pipeline:
        return self.profile.profile.pipeline

    @property
    def change_summary(self) -> bool:
        """CLI ``--summary``/``--no-summary`` over the repository default."""
        cli = self.spec.review.change_summary
        return self.repo.change_summary if cli is None else cli

    @property
    def risk(self) -> bool:
        """CLI ``--risk``/``--no-risk`` over the repository default."""
        cli = self.spec.review.risk
        return self.repo.risk if cli is None else cli

    @property
    def file_scope_issues(self) -> bool:
        """Either the CLI or the repository opts in to filing out-of-scope findings."""
        return bool(self.spec.review.file_scope_issues) or self.repo.fix.scope_issue_filing

    @property
    def test_policy(self) -> TestPolicy:
        """The CLI test command over ``[test]`` policy, with the repair execution ceiling."""
        mode = self.spec.mode
        return TestPolicy(
            cli_command=mode.test_command if isinstance(mode, FixLoopMode) else None,
            config=self.repo.test, repair_execution_wall_s=self.repo.fix.repair_execution_wall_s,
        )


@dataclass(frozen=True)
class Stop:
    """End the orchestrated run now with ``exit_code``."""

    exit_code: int


@dataclass(frozen=True)
class BreakLoop:
    """End the enclosing fix-round loop; the run continues after it."""

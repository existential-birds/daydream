"""Trusted operator policy for the bounded native Pi committed-review entry point.

This is model/tool authority, not infrastructure isolation. The immutable request
adds independently validated inert Git preparation; the legacy request retains
the operator's preparation responsibility. Pi's grant and directory checks live in
``daydream.backends.pi_hosted``.
"""

from __future__ import annotations

from dataclasses import dataclass, field, replace
from types import MappingProxyType
from typing import TYPE_CHECKING

from daydream.backends import BackendExecutionInput, PiSettings
from daydream.backends.pi_hosted import (
    HOSTED_PI_SINGLE_BATCH_TOOLS,
    HOSTED_PI_SUBMISSION_TOOLS,
    HOSTED_PI_TOOLS,
    UnsupportedHostedPolicy,
)
from daydream.producer_provenance import RunTelemetryIdentity
from daydream.review_profile import ResolvedProfile

if TYPE_CHECKING:
    from collections.abc import Mapping
    from pathlib import Path

__all__ = ["HOSTED_PI_SINGLE_BATCH_TOOLS", "HOSTED_PI_SUBMISSION_TOOLS", "HOSTED_PI_TOOLS", "HostedReviewPolicy",
           "UnsupportedHostedPolicy", "hosted_thinking"]


def hosted_thinking(execution: BackendExecutionInput) -> str:
    """The hosted Pi thinking level, ``high`` unless the operator environment selects one."""
    settings = execution.settings
    return (settings.thinking if isinstance(settings, PiSettings) else None) or "high"


@dataclass(frozen=True, kw_only=True)
class HostedReviewPolicy:
    """Operator-owned inputs; never derive these from reviewed content or ambient state.

    ``agent_dir`` is an isolated native configuration directory containing only
    approved provider/authentication configuration and inert settings. Credentials
    remain live for native refresh. ``environment`` is the complete child process
    environment, including its trusted executable PATH and credential variables.
    Host outputs and private diagnostics use disjoint operator-selected roots.
    """

    agent_dir: Path
    environment: Mapping[str, str] = field(repr=False, compare=False)
    output_dir: Path
    private_base: Path
    profile: ResolvedProfile
    trusted_prepared_source: bool = False
    backend: str = "pi"
    provider: str = "nous"
    model: str = "deepseek/deepseek-v4.1-flash-1017"
    telemetry: RunTelemetryIdentity | None = None

    def __post_init__(self) -> None:
        object.__setattr__(self, "environment", MappingProxyType(dict(self.environment)))

    def _refusal(self, source: Path) -> str | None:
        roots = (source, self.agent_dir, self.output_dir, self.private_base)
        identity: tuple[object, ...] = (self.provider, self.model)
        checks = (
            (self.trusted_prepared_source is not True,
             "Hosted review requires trusted_prepared_source=True: the operator must prepare and audit source staging "
             "before invoking this API. Legacy requests additionally require audited Git configuration, checkout "
             "hooks and filters; immutable requests use the inert Git owner."),
            (self.backend != "pi",
             "Hosted review supports only Pi; select the supported operator policy without switching harnesses."),
            (any(not isinstance(value, str) or not value.strip() for value in identity),
             "Hosted review requires nonblank operator-selected provider and model strings"),
            (any(not path.is_absolute() or path.resolve() != path for path in roots),
             "Hosted source/configuration/output/private roots must be canonical absolute paths"),
            (any(a.is_relative_to(b) or b.is_relative_to(a) for i, a in enumerate(roots) for b in roots[i + 1:]),
             "Hosted source, configuration, output and private roots must be disjoint"),
            (not self.agent_dir.is_dir(), "Hosted agent_dir must be an existing directory; prepare isolated operator "
             "configuration before review"),
            (self.output_dir.exists() or self.output_dir.is_symlink(),
             "Hosted output_dir must be initially absent; select a unique run destination"),
            (not isinstance(self.profile, ResolvedProfile),
             "Hosted review requires an explicitly resolved operator profile"),
            (not isinstance(self.telemetry, RunTelemetryIdentity | None),
             "Hosted review telemetry must be a RunTelemetryIdentity or None"),
        )
        return next((message for failed, message in checks if failed), None)

    def execution_input(self, source: Path) -> BackendExecutionInput:
        """Validate authority before source preparation and freeze native dispatch inputs."""
        refusal = self._refusal(source)
        if refusal is not None:
            raise UnsupportedHostedPolicy(refusal)
        environment = {**self.environment, "HOME": str(self.agent_dir), "PI_CODING_AGENT_DIR": str(self.agent_dir),
                       "PI_PROVIDER": self.provider}
        execution = BackendExecutionInput.from_environment(environment, backend="pi")
        assert isinstance(execution.settings, PiSettings)
        return replace(execution, settings=replace(execution.settings, hosted_read_only=True))

"""Trusted operator policy for the bounded native Pi committed-review entry point.

This is model/tool authority, not infrastructure isolation. The immutable request
adds independently validated inert Git preparation; the legacy request retains
the operator's preparation responsibility.
"""

from __future__ import annotations

import json
import stat
from dataclasses import dataclass, field, replace
from types import MappingProxyType
from typing import TYPE_CHECKING

from daydream.backends import AgentRequest, BackendExecutionInput, PiSettings
from daydream.producer_provenance import RunTelemetryIdentity
from daydream.review_profile import ResolvedProfile

if TYPE_CHECKING:
    from collections.abc import Collection, Mapping
    from pathlib import Path


HOSTED_PI_TOOLS = frozenset({"read", "find", "ls", "grep", "review_source", "review_admit", "structured_output"})
# Narrower read-only review grant when incremental review_admit batching is not active.
HOSTED_PI_SINGLE_BATCH_TOOLS = HOSTED_PI_TOOLS - {"review_admit"}
# Narrower grant for read-only structured submissions without review lookup/admission tools (e.g. change summary).
HOSTED_PI_SUBMISSION_TOOLS = HOSTED_PI_TOOLS - {"review_source", "review_admit"}
_HOSTED_PI_GRANTS: Mapping[frozenset[str], frozenset[str]] = MappingProxyType({
    frozenset({"review_source", "review_admit"}): HOSTED_PI_TOOLS,
    frozenset({"review_source"}): HOSTED_PI_SINGLE_BATCH_TOOLS,
    frozenset(): HOSTED_PI_SUBMISSION_TOOLS,
})


class UnsupportedHostedPolicy(ValueError):
    """The requested authority cannot be established before native model work."""


def hosted_pi_expected_tools(host_tool_names: Collection[str]) -> frozenset[str]:
    """Return the exact hosted Pi read-only grant for *host_tool_names*, or refuse unknown sets."""
    expected = _HOSTED_PI_GRANTS.get(frozenset(host_tool_names))
    if expected is None:
        raise UnsupportedHostedPolicy("Hosted Pi requires the exact operator read/search/submission grant")
    return expected


_LOADER_OVERRIDES = ("NODE_OPTIONS", "NODE_PATH", "LD_PRELOAD", "DYLD_INSERT_LIBRARIES", "BASH_ENV", "ENV")
_RESOURCES = ("extensions", "skills", "prompts", "themes", ".pi", ".agents", "SYSTEM.md", "APPEND_SYSTEM.md")


def hosted_thinking(execution: BackendExecutionInput) -> str:
    """The hosted Pi thinking level, ``high`` unless the operator environment selects one."""
    settings = execution.settings
    return (settings.thinking if isinstance(settings, PiSettings) else None) or "high"


def check_hosted_resources(agent_dir: Path) -> None:
    """Reject package resolution inputs before Pi's resource loader can run them.

    Pi resolves configured packages before applying --no-extensions, so an isolated,
    resource-free operator directory is required besides the CLI's native switches.
    """
    try:
        for name in ("settings.json", "models.json", "auth.json"):
            path = agent_dir / name
            if path.is_symlink() or (path.exists() and not stat.S_ISREG(path.lstat().st_mode)):
                raise UnsupportedHostedPolicy("Hosted Pi requires regular operator-owned configuration/authentication "
                                              f"files; {name} cannot be a link or special file")
        settings_path = agent_dir / "settings.json"
        settings = json.loads(settings_path.read_text(encoding="utf-8")) if settings_path.exists() else {}
        if not isinstance(settings, dict) or any(settings.get(name) for name in (
                "packages", "extensions", "skills", "prompts", "themes")):
            raise UnsupportedHostedPolicy(
                "Hosted Pi requires operator settings without packages, extensions, skills, prompts or themes")
        for name in _RESOURCES:
            if (agent_dir / name).exists() or (agent_dir / name).is_symlink():
                raise UnsupportedHostedPolicy(
                    f"Hosted Pi requires an isolated resource-free operator directory; remove {name}")
    except (OSError, UnicodeError, json.JSONDecodeError) as exc:
        raise UnsupportedHostedPolicy("Hosted Pi operator settings could not be validated") from exc


def hosted_agent_dir(settings: PiSettings, environment: Mapping[str, str], model: str | None, source: Path) -> Path:
    """The validated isolated operator directory, disjoint from the reviewed source."""
    agent_dir = settings.agent_dir
    if (agent_dir is None or not agent_dir.is_absolute()
            or any(not isinstance(value, str) or not value.strip() for value in (settings.provider, model))):
        raise UnsupportedHostedPolicy(
            "Hosted Pi requires an explicit isolated agent directory and nonblank provider/model strings")
    agent_dir = agent_dir.resolve(strict=True)
    if agent_dir.is_relative_to(source) or source.is_relative_to(agent_dir):
        raise UnsupportedHostedPolicy("Hosted Pi operator configuration and source must be disjoint")
    if any(environment.get(name) for name in _LOADER_OVERRIDES):
        raise UnsupportedHostedPolicy("Hosted Pi environment must not contain executable loader overrides")
    check_hosted_resources(agent_dir)
    return agent_dir


def check_hosted_request(request: AgentRequest, *, bound: bool) -> None:
    """A fresh, nonpersistent read-only invocation with bound native submission and the exact grant."""
    binding = request.host_tools
    if (not request.read_only or request.persist_session or binding is None
            or request.continuation is not None or not bound):
        raise UnsupportedHostedPolicy(
            "Hosted Pi requires a fresh, nonpersistent read-only invocation with bound native host submission")
    expected = hosted_pi_expected_tools(binding.host_tools)
    binding.restrict(allowed_tools=expected)
    if binding.allowed_tools != expected:
        raise UnsupportedHostedPolicy("Hosted Pi requires the exact operator read/search/submission grant")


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

    def execution_input(self, source: Path) -> BackendExecutionInput:
        """Validate authority before source preparation and freeze native dispatch inputs."""
        if self.trusted_prepared_source is not True:
            raise UnsupportedHostedPolicy(
                "Hosted review requires trusted_prepared_source=True: the operator must prepare and audit "
                "source staging before invoking this API. Legacy requests additionally require audited "
                "Git configuration, checkout hooks and filters; immutable requests use the inert Git owner."
            )
        if self.backend != "pi":
            raise UnsupportedHostedPolicy(
                "Hosted review supports only Pi; "
                "select the supported operator policy without switching harnesses."
            )
        identity_values: tuple[object, ...] = (self.provider, self.model)
        if any(not isinstance(value, str) or not value.strip() for value in identity_values):
            raise UnsupportedHostedPolicy(
                "Hosted review requires nonblank operator-selected provider and model strings")
        roots = (source, self.agent_dir, self.output_dir, self.private_base)
        if any(not path.is_absolute() or path.resolve() != path for path in roots):
            raise UnsupportedHostedPolicy(
                "Hosted source/configuration/output/private roots must be canonical absolute paths")
        if any(a.is_relative_to(b) or b.is_relative_to(a)
               for index, a in enumerate(roots) for b in roots[index + 1:]):
            raise UnsupportedHostedPolicy("Hosted source, configuration, output and private roots must be disjoint")
        if not self.agent_dir.is_dir():
            raise UnsupportedHostedPolicy(
                "Hosted agent_dir must be an existing directory; prepare isolated operator configuration before review")
        if self.output_dir.exists() or self.output_dir.is_symlink():
            raise UnsupportedHostedPolicy("Hosted output_dir must be initially absent; select a unique run destination")
        if not isinstance(self.profile, ResolvedProfile):
            raise UnsupportedHostedPolicy("Hosted review requires an explicitly resolved operator profile")
        if self.telemetry is not None and not isinstance(self.telemetry, RunTelemetryIdentity):
            raise UnsupportedHostedPolicy("Hosted review telemetry must be a RunTelemetryIdentity or None")
        environment = dict(self.environment)
        environment.update(HOME=str(self.agent_dir), PI_CODING_AGENT_DIR=str(self.agent_dir), PI_PROVIDER=self.provider)
        execution = BackendExecutionInput.from_environment(environment, backend="pi")
        assert isinstance(execution.settings, PiSettings)
        return replace(execution, settings=replace(execution.settings, hosted_read_only=True))

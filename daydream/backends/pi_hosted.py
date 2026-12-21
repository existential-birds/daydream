"""Hosted Pi read-only authority: the exact operator tool grant and an isolated native directory.

This is model/tool authority, not infrastructure isolation.
"""

from __future__ import annotations

import json
from collections.abc import Iterable, Mapping
from dataclasses import dataclass, replace
from typing import TYPE_CHECKING, Literal

from daydream.backends import BackendExecutionInput, PiSettings

if TYPE_CHECKING:
    from pathlib import Path

    from pydantic import JsonValue

    from daydream.backends import AgentRequest

# Exact grants: submissions without review tools (e.g. change summary), single-batch and incremental review.
HOSTED_PI_SUBMISSION_TOOLS = frozenset({"read", "find", "ls", "grep", "structured_output"})
HOSTED_PI_SINGLE_BATCH_TOOLS = HOSTED_PI_SUBMISSION_TOOLS | {"review_source"}
HOSTED_PI_TOOLS = HOSTED_PI_SINGLE_BATCH_TOOLS | {"review_admit"}
_GRANTS = {grant - HOSTED_PI_SUBMISSION_TOOLS: grant
           for grant in (HOSTED_PI_TOOLS, HOSTED_PI_SINGLE_BATCH_TOOLS, HOSTED_PI_SUBMISSION_TOOLS)}
_LOADER_OVERRIDES = ("NODE_OPTIONS", "NODE_PATH", "LD_PRELOAD", "DYLD_INSERT_LIBRARIES", "BASH_ENV", "ENV")
_RESOURCES = ("extensions", "skills", "prompts", "themes", ".pi", ".agents", "SYSTEM.md", "APPEND_SYSTEM.md")
_RESOURCE_SETTINGS = ("packages", "extensions", "skills", "prompts", "themes")
type HostedPhase = Literal[
    "discovery", "discovery_fast", "cross_assignment", "challenge", "challenge_fast", "change_summary", "diagram",
]
_HOSTED_PHASE_LOOKUP: dict[str, HostedPhase] = {
    name: name for name in (
        "discovery", "discovery_fast", "cross_assignment", "challenge", "challenge_fast", "change_summary", "diagram",
    )
}
HOSTED_PHASE_LABELS: dict[HostedPhase, str] = {
    "discovery": "review", "challenge": "arbiter",
    "discovery_fast": "review_fast", "challenge_fast": "arbiter_fast",
}
HOSTED_THINKING_LEVELS: frozenset[str] = frozenset({"off", "minimal", "low", "medium", "high", "xhigh", "max"})


@dataclass(frozen=True, kw_only=True)
class HostedPhaseOverride:
    """Optional per-phase hosted Pi override; omitted fields inherit the policy's primary defaults."""

    provider: str | None = None
    model: str | None = None
    thinking: str | None = None


@dataclass(frozen=True)
class ResolvedHostedPhase:
    """Validated exact Pi provider, model and thinking effort for one hosted review phase."""

    provider: str
    model: str
    thinking: str

    def to_summary(self) -> dict[str, JsonValue]:
        return {"provider": self.provider, "model": self.model, "reasoning_effort": self.thinking}


class UnsupportedHostedPolicy(ValueError):
    """The requested authority cannot be established before native model work."""


def _nonblank(value: object, message: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise UnsupportedHostedPolicy(message)
    return value


def _thinking(value: object, label: str) -> str:
    if not isinstance(value, str) or value not in HOSTED_THINKING_LEVELS:
        raise UnsupportedHostedPolicy(
            f"{label} thinking level must be one of {', '.join(sorted(HOSTED_THINKING_LEVELS))}")
    return value


def resolve_hosted_thinking(thinking: object, environment: Mapping[str, str]) -> str:
    """Validate explicit hosted thinking or ``PI_THINKING``; default to ``high`` when unset or empty."""
    raw: object = (environment.get("PI_THINKING") or "high") if thinking is None else thinking
    return _thinking(raw, "Hosted review")


def _resolve_override(phase: HostedPhase, override: object, default: ResolvedHostedPhase) -> ResolvedHostedPhase:
    if not isinstance(override, HostedPhaseOverride):
        raise UnsupportedHostedPolicy(f"Hosted review phase override for {phase!r} must be a HostedPhaseOverride")
    provider_msg = f"Hosted review phase {phase!r} requires nonblank operator-selected provider and model strings"
    provider = _nonblank(default.provider if override.provider is None else override.provider, provider_msg)
    model = _nonblank(default.model if override.model is None else override.model, provider_msg)
    thinking = _thinking(default.thinking if override.thinking is None else override.thinking,
                         f"Hosted review phase {phase!r}")
    return ResolvedHostedPhase(provider=provider, model=model, thinking=thinking)


def resolve_hosted_phases(*, provider: object, model: object, thinking: str,
                          overrides: object) -> dict[HostedPhase, ResolvedHostedPhase]:
    """Validate primary hosted identity and phase overrides; always include ``discovery`` and ``challenge``."""
    msg = "Hosted review requires nonblank operator-selected provider and model strings"
    base_provider, base_model = _nonblank(provider, msg), _nonblank(model, msg)
    if not isinstance(overrides, Mapping):
        raise UnsupportedHostedPolicy("Hosted review phase overrides must be a mapping")
    default = ResolvedHostedPhase(provider=base_provider, model=base_model, thinking=thinking)
    resolved: dict[HostedPhase, ResolvedHostedPhase] = {"discovery": default, "challenge": default}
    for key, override in overrides.items():
        phase = _HOSTED_PHASE_LOOKUP.get(key) if isinstance(key, str) else None
        if phase is None:
            raise UnsupportedHostedPolicy(f"Hosted review phase override names unknown phase {key!r}")
        resolved[phase] = _resolve_override(phase, override, default)
    return resolved


def validate_hosted_policy(*, trusted_prepared_source: object, backend: object, profile_valid: bool,
                           telemetry_valid: bool, roots: tuple[Path, Path, Path, Path]) -> None:
    """Validate hosted attestation, harness, metadata types and disjoint canonical roots."""
    _source, agent_dir, output_dir, _private = roots
    checks = (
        (trusted_prepared_source is not True,
         "Hosted review requires trusted_prepared_source=True: the operator must prepare and audit source staging "
         "before invoking this API. Legacy requests additionally require audited Git configuration, checkout "
         "hooks and filters; immutable requests use the inert Git owner."),
        (backend != "pi",
         "Hosted review supports only Pi; select the supported operator policy without switching harnesses."),
        (not profile_valid, "Hosted review requires an explicitly resolved operator profile"),
        (not telemetry_valid, "Hosted review telemetry must be a RunTelemetryIdentity or None"),
        (any(not path.is_absolute() or path.resolve() != path for path in roots),
         "Hosted source/configuration/output/private roots must be canonical absolute paths"),
        (any(a.is_relative_to(b) or b.is_relative_to(a) for i, a in enumerate(roots) for b in roots[i + 1:]),
         "Hosted source, configuration, output and private roots must be disjoint"),
        (not agent_dir.is_dir(),
         "Hosted agent_dir must be an existing directory; prepare isolated operator configuration before review"),
        (output_dir.exists() or output_dir.is_symlink(),
         "Hosted output_dir must be initially absent; select a unique run destination"),
    )
    if (refusal := next((message for failed, message in checks if failed), None)) is not None:
        raise UnsupportedHostedPolicy(refusal)


def _model_list_ids(models: object) -> set[str]:
    if models is None:
        return set()
    if not isinstance(models, list):
        raise UnsupportedHostedPolicy("Hosted Pi models.json provider models must be a list")
    ids: set[str] = set()
    for item in models:
        raw_id = item.get("id") if isinstance(item, dict) else None
        ids.add(_nonblank(raw_id, "Hosted Pi models.json model entries must declare a nonblank string id"))
    return ids


def _override_ids(overrides: object) -> set[str]:
    if overrides is None:
        return set()
    if not isinstance(overrides, dict):
        raise UnsupportedHostedPolicy("Hosted Pi models.json modelOverrides must map nonblank string ids")
    return {_nonblank(key, "Hosted Pi models.json modelOverrides must map nonblank string ids") for key in overrides}


def _provider_models(entry: object) -> set[str]:
    """Exact model IDs declared under one Pi ``models.json`` provider entry."""
    if not isinstance(entry, dict):
        raise UnsupportedHostedPolicy("Hosted Pi models.json provider entries must be JSON objects")
    return _model_list_ids(entry.get("models")) | _override_ids(entry.get("modelOverrides"))


def check_hosted_registry(agent_dir: Path, selections: Iterable[tuple[str, str]]) -> None:
    """Verify every configured hosted ``(provider, model)`` verbatim against ``agent_dir/models.json`` when present."""
    check_hosted_resources(agent_dir)
    path = agent_dir / "models.json"
    if not path.exists():
        return
    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, UnicodeError, json.JSONDecodeError) as exc:
        raise UnsupportedHostedPolicy("Hosted Pi models.json could not be validated") from exc
    providers = raw.get("providers") if isinstance(raw, dict) else None
    if not isinstance(providers, dict):
        raise UnsupportedHostedPolicy("Hosted Pi models.json must declare a providers object")
    registry = {name: _provider_models(entry) for name, entry in providers.items()}
    for provider, model in selections:
        if provider not in registry or model not in registry[provider]:
            raise UnsupportedHostedPolicy(
                f"Hosted Pi models.json does not declare exact provider/model {provider!r}/{model!r}")


def hosted_phase_execution_input(environment: Mapping[str, str], agent_dir: Path,
                                 phase: ResolvedHostedPhase) -> BackendExecutionInput:
    """Freeze one hosted Pi phase's isolated execution input without trimming identifiers."""
    env = {**environment, "HOME": str(agent_dir), "PI_CODING_AGENT_DIR": str(agent_dir),
           "PI_PROVIDER": phase.provider, "PI_THINKING": phase.thinking}
    execution = BackendExecutionInput.from_environment(env, backend="pi")
    assert isinstance(execution.settings, PiSettings)
    # The supervisor's execution deadline is fixed outside the review: credit only the wait its operator allows.
    retry = replace(execution.retry_policy, wait_credit_s=execution.retry_policy.wait_credit_s or 0.0)
    return replace(execution, retry_policy=retry, settings=replace(execution.settings, hosted_read_only=True))


def hosted_policy_settings(*, backend: str, provider: str, model: str, thinking: str,
                           resolved: Mapping[HostedPhase, ResolvedHostedPhase]) -> dict[str, JsonValue]:
    """Sealed ``settings['hosted_policy']`` record for one hosted Pi review."""
    return {
        "name": "pi-read-only-v2", "backend": backend, "provider": provider, "model": model, "thinking": thinking,
        "phases": {name: spec.to_summary() for name, spec in resolved.items()},
        "tools": [*sorted(HOSTED_PI_TOOLS)], "trusted_prepared_source": True,
    }


def resolve_hosted_fast(hosted_inputs: Mapping[str, BackendExecutionInput], model: str | None, kind: str,
                        effort: str | None) -> tuple[BackendExecutionInput, ResolvedHostedPhase]:
    """Validate an env-configured hosted fast tier against ``models.json`` and build its execution input."""
    base = kind.removesuffix("_fast")
    hosted_input = hosted_inputs.get(base)
    pi_settings = None if hosted_input is None else hosted_input.settings
    if hosted_input is None or not isinstance(pi_settings, PiSettings) or pi_settings.agent_dir is None or (
            not pi_settings.provider):
        raise UnsupportedHostedPolicy(f"Hosted review phase {kind!r} requires bound hosted base phase {base!r}")
    resolved_model = _nonblank(model, f"Hosted review phase {kind!r} requires a nonblank operator-selected model")
    resolved_effort = _thinking(effort or pi_settings.thinking or "high", f"Hosted review phase {kind!r}")
    check_hosted_registry(pi_settings.agent_dir, ((pi_settings.provider, resolved_model),))
    resolved = ResolvedHostedPhase(provider=pi_settings.provider, model=resolved_model, thinking=resolved_effort)
    return hosted_phase_execution_input(hosted_input.child_environment(), pi_settings.agent_dir, resolved), resolved


def record_hosted_phase(settings: dict[str, JsonValue], kind: str, resolved: ResolvedHostedPhase) -> None:
    hosted_policy = settings.get("hosted_policy")
    if isinstance(hosted_policy, dict) and isinstance(phases := hosted_policy.get("phases"), dict):
        phases[kind] = resolved.to_summary()


def check_hosted_resources(agent_dir: Path) -> None:
    """Reject package resolution inputs before Pi's resource loader can run them.

    Pi resolves configured packages before applying --no-extensions, so an isolated,
    resource-free operator directory is required besides the CLI's native switches.
    """
    irregular = [name for name in ("settings.json", "models.json", "auth.json")
                 if (path := agent_dir / name).is_symlink() or (path.exists() and not path.is_file())]
    if irregular:  # checked before any read: a FIFO or link must never be opened
        raise UnsupportedHostedPolicy(f"Hosted Pi requires regular operator-owned configuration/authentication files; "
                                      f"{irregular[0]} cannot be a link or special file")
    path = agent_dir / "settings.json"
    try:
        settings = json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}
    except (OSError, UnicodeError, json.JSONDecodeError) as exc:
        raise UnsupportedHostedPolicy("Hosted Pi operator settings could not be validated") from exc
    if not isinstance(settings, dict) or any(settings.get(name) for name in _RESOURCE_SETTINGS):
        raise UnsupportedHostedPolicy(
            "Hosted Pi requires operator settings without packages, extensions, skills, prompts or themes")
    leftover = [name for name in _RESOURCES if (agent_dir / name).exists() or (agent_dir / name).is_symlink()]
    if leftover:
        raise UnsupportedHostedPolicy(f"Hosted Pi requires an isolated resource-free operator directory; remove "
                                      f"{leftover[0]}")


def hosted_agent_dir(settings: PiSettings, environment: Mapping[str, str], model: str | None, source: Path) -> Path:
    """The validated isolated operator directory, disjoint from the reviewed source."""
    agent_dir = settings.agent_dir
    if agent_dir is None or not agent_dir.is_absolute() or not (settings.provider or "").strip() or not (
            model or "").strip():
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
    if not request.read_only or request.persist_session or binding is None or request.continuation or not bound:
        raise UnsupportedHostedPolicy(
            "Hosted Pi requires a fresh, nonpersistent read-only invocation with bound native host submission")
    expected = _GRANTS.get(frozenset(binding.host_tools))
    if expected is not None:
        binding.restrict(allowed_tools=expected)
    if expected is None or binding.allowed_tools != expected:
        raise UnsupportedHostedPolicy("Hosted Pi requires the exact operator read/search/submission grant")

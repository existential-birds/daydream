"""Hosted Pi read-only authority: the exact operator tool grant and an isolated native directory.

This is model/tool authority, not infrastructure isolation.
"""

from __future__ import annotations

import json
from types import MappingProxyType
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from collections.abc import Mapping
    from pathlib import Path

    from daydream.backends import AgentRequest, PiSettings

HOSTED_PI_TOOLS = frozenset({"read", "find", "ls", "grep", "review_source", "review_admit", "structured_output"})
# Narrower grant when incremental review_admit batching is not active.
HOSTED_PI_SINGLE_BATCH_TOOLS = HOSTED_PI_TOOLS - {"review_admit"}
# Narrower grant for structured submissions without review lookup/admission tools (e.g. change summary).
HOSTED_PI_SUBMISSION_TOOLS = HOSTED_PI_TOOLS - {"review_source", "review_admit"}
_GRANTS: Mapping[frozenset[str], frozenset[str]] = MappingProxyType({
    frozenset({"review_source", "review_admit"}): HOSTED_PI_TOOLS,
    frozenset({"review_source"}): HOSTED_PI_SINGLE_BATCH_TOOLS,
    frozenset(): HOSTED_PI_SUBMISSION_TOOLS,
})
_LOADER_OVERRIDES = ("NODE_OPTIONS", "NODE_PATH", "LD_PRELOAD", "DYLD_INSERT_LIBRARIES", "BASH_ENV", "ENV")
_RESOURCES = ("extensions", "skills", "prompts", "themes", ".pi", ".agents", "SYSTEM.md", "APPEND_SYSTEM.md")
_RESOURCE_SETTINGS = ("packages", "extensions", "skills", "prompts", "themes")


class UnsupportedHostedPolicy(ValueError):
    """The requested authority cannot be established before native model work."""


def check_hosted_resources(agent_dir: Path) -> None:
    """Reject package resolution inputs before Pi's resource loader can run them.

    Pi resolves configured packages before applying --no-extensions, so an isolated,
    resource-free operator directory is required besides the CLI's native switches.
    """
    try:
        refusal = _resource_refusal(agent_dir)
    except (OSError, UnicodeError, json.JSONDecodeError) as exc:
        raise UnsupportedHostedPolicy("Hosted Pi operator settings could not be validated") from exc
    if refusal is not None:
        raise UnsupportedHostedPolicy(refusal)


def _resource_refusal(agent_dir: Path) -> str | None:
    irregular = next((name for name in ("settings.json", "models.json", "auth.json") if (path := agent_dir / name)
                      .is_symlink() or (path.exists() and not path.is_file())), None)
    if irregular is not None:
        return (f"Hosted Pi requires regular operator-owned configuration/authentication files; {irregular} cannot "
                "be a link or special file")
    path = agent_dir / "settings.json"
    settings = json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}
    if not isinstance(settings, dict) or any(settings.get(name) for name in _RESOURCE_SETTINGS):
        return "Hosted Pi requires operator settings without packages, extensions, skills, prompts or themes"
    leftover = next((name for name in _RESOURCES if (agent_dir / name).exists() or (agent_dir / name).is_symlink()),
                    None)
    return leftover and f"Hosted Pi requires an isolated resource-free operator directory; remove {leftover}"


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

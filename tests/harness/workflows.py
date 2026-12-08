"""Parse GitHub workflow YAML for workflow and gate tests."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

import yaml

if TYPE_CHECKING:
    from pathlib import Path


def load_workflow(path: Path) -> dict[str, Any]:
    """Parse a workflow template into its YAML tree."""
    loaded = yaml.safe_load(path.read_text(encoding="utf-8"))
    assert isinstance(loaded, dict), f"{path.name} did not parse to a mapping"
    return loaded


def job_steps(wf: dict[str, Any], job: str) -> list[dict[str, Any]]:
    """Return the steps list for ``job``."""
    steps = wf["jobs"][job]["steps"]
    assert isinstance(steps, list)
    return steps


def workflow_triggers(wf: dict[str, Any]) -> dict[str, Any]:
    """Return the ``on:`` trigger map, normalizing PyYAML's boolean key."""
    on = next((value for key, value in wf.items() if key in ("on", True)), None)
    return on if isinstance(on, dict) else {}

"""Repository policy parsed once from ``[tool.daydream]`` and ``.daydream.toml``.

``.daydream.toml`` merges over ``pyproject.toml``'s ``[tool.daydream]`` table by
table, so a dotfile key replaces only that key. Parsing is strict: an unknown key,
a wrong type or an out-of-range value raises ``ValueError`` naming the files.
Operator destinations and credentials (tracing, Hub uploads) never come from here.
"""

from __future__ import annotations

import logging
import tomllib
from collections.abc import Mapping
from typing import TYPE_CHECKING, Annotated, Any, Literal

from pydantic import BaseModel, ConfigDict, Field, ValidationError

from daydream.config import (
    DEFAULT_DIAGRAM_MIN_BRANCH_POINTS,
    DEFAULT_DIAGRAM_MIN_CODE_FILES,
    DEFAULT_DIAGRAM_MIN_MODULES,
    DEFAULT_GROUP_MAX_SERIAL_ITEMS,
    DEFAULT_GROUP_MAX_WALL_S,
    DEFAULT_QUALITY_GATE_ENABLED,
    DEFAULT_QUALITY_GATE_EROSION_ABSOLUTE,
    DEFAULT_QUALITY_GATE_EROSION_DELTA,
    DEFAULT_QUALITY_GATE_VERBOSITY_ABSOLUTE,
    DEFAULT_QUALITY_GATE_VERBOSITY_DELTA,
    DEFAULT_REPAIR_EXECUTION_WALL_S,
    DEFAULT_REPAIR_JOB_WALL_S,
    DEFAULT_REPAIR_MAX_EXECUTIONS,
    DEFAULT_RETAINED_RUNS,
    TEST_WALL_BUDGET_S,
)

if TYPE_CHECKING:
    from pathlib import Path

logger = logging.getLogger(__name__)

type Budget = Annotated[float, Field(ge=0, allow_inf_nan=False)]
type Timeout = Annotated[float, Field(gt=0, allow_inf_nan=False)]
type Count = Annotated[int, Field(ge=0)]
type Positive = Annotated[int, Field(gt=0)]


class StrictModel(BaseModel):
    """Frozen, closed, non-coercing configuration model."""

    model_config = ConfigDict(extra="forbid", frozen=True, strict=True)


class PhaseSettings(StrictModel):
    """Backend selection for one phase (``[phases.<name>]``); unset keys fall through."""

    backend: str | None = None
    model: str | None = None
    reasoning_effort: str | None = None


class QualityGateConfig(StrictModel):
    """Post-fix quality gate thresholds (``[fix.quality_gate]``)."""

    enabled: bool = DEFAULT_QUALITY_GATE_ENABLED
    erosion_delta: Budget = DEFAULT_QUALITY_GATE_EROSION_DELTA
    verbosity_delta: Budget = DEFAULT_QUALITY_GATE_VERBOSITY_DELTA
    erosion_absolute: Budget = DEFAULT_QUALITY_GATE_EROSION_ABSOLUTE
    verbosity_absolute: Budget = DEFAULT_QUALITY_GATE_VERBOSITY_ABSOLUTE


class SupervisorConfig(StrictModel):
    """The built-in rule supervisor (``[fix.supervisor]``); ``rules`` vetoes matching tool calls."""

    mode: Literal["off", "rules"] = "off"
    deny_globs: list[str] = []
    bash_deny: list[str] = []


class FixConfig(StrictModel):
    """Fix-loop policy (``[fix]``). Zero budgets are honored: a zero group budget skips fixes."""

    scope_issue_filing: bool = False
    group_max_wall_s: Budget = DEFAULT_GROUP_MAX_WALL_S
    group_max_serial_items: Count = DEFAULT_GROUP_MAX_SERIAL_ITEMS
    repair_execution_wall_s: Budget = DEFAULT_REPAIR_EXECUTION_WALL_S
    repair_job_wall_s: Budget = DEFAULT_REPAIR_JOB_WALL_S
    repair_max_executions: Count = DEFAULT_REPAIR_MAX_EXECUTIONS
    # An operator's additional allowance for a job that ran out of time; zero grants nothing.
    repair_grant_job_wall_s: Budget = 0.0
    quality_gate: QualityGateConfig = QualityGateConfig()
    supervisor: SupervisorConfig = SupervisorConfig()


class TestConfig(StrictModel):
    """The single canonical test command (``[test]``); ``required_suites`` names what it covers."""

    __test__ = False  # not a pytest test class
    command: str | None = None
    wall_s: Timeout = TEST_WALL_BUDGET_S
    required_suites: list[str] = []


class DiagramConfig(StrictModel):
    """Grounded diagram policy (``[diagram]``); forcing a kind is CLI-only."""

    mode: Literal["auto", "off"] | None = None
    min_code_files: Positive = DEFAULT_DIAGRAM_MIN_CODE_FILES
    min_modules: Positive = DEFAULT_DIAGRAM_MIN_MODULES
    min_branch_points: Positive = DEFAULT_DIAGRAM_MIN_BRANCH_POINTS
    # Empty roots inherit Improve's roots, then layout inference.
    service_roots: list[str] = []


class ImproveGitHubConfig(StrictModel):
    """Improve issue publication requires an explicit opt-in."""

    publish_issues: bool = False


class ImproveConfig(StrictModel):
    """Improve service discovery and partition bounds (``[improve]``)."""

    service_roots: list[str] = []
    service_groups: dict[str, list[str]] = {}
    partition_max_files: Positive | None = None
    max_partition_groups: Positive | None = None
    github: ImproveGitHubConfig = ImproveGitHubConfig()


class WorkspaceConfig(StrictModel):
    """Ignored support files copied into ephemeral worktrees; ``None`` keeps the ``.env*`` defaults."""

    copy_paths: list[str] | None = Field(default=None, alias="copy")


class RepoConfig(StrictModel):
    """Merged repository policy. CLI globals outrank ``[phases.<name>]``, which outranks file globals."""

    model_config = ConfigDict(extra="forbid", frozen=True, strict=True, populate_by_name=True)

    backend: str | None = None
    model: str | None = None
    reasoning_effort: str | None = None
    phases: dict[str, PhaseSettings] = {}
    change_summary: bool = False
    risk: bool = False
    retained_runs: Positive = DEFAULT_RETAINED_RUNS
    # Only a path here; review_profile.py owns strict profile validation.
    review_profile: Annotated[str, Field(min_length=1)] | None = None
    fix: FixConfig = FixConfig()
    test: TestConfig = TestConfig()
    diagram: DiagramConfig = DiagramConfig()
    improve: ImproveConfig = ImproveConfig()
    workspace: WorkspaceConfig = WorkspaceConfig()


def load_toml_or_empty(path: Path) -> dict[str, Any]:
    """Read optional TOML for lenient callers (pricing, manifests): absent or malformed files give {}."""
    try:
        return _load_toml(path)
    except (ValueError, OSError) as exc:
        logger.warning("daydream: ignoring unreadable TOML in %s (%s)", path, exc)
        return {}


def _load_toml(path: Path) -> dict[str, Any]:
    if not path.is_file():
        return {}
    try:
        with path.open("rb") as handle:
            return tomllib.load(handle)
    except tomllib.TOMLDecodeError as exc:
        raise ValueError(f"Malformed TOML in {path.name}: {exc}") from exc


def _merge(base: Mapping[str, Any], override: Mapping[str, Any]) -> dict[str, Any]:
    """Merge tables recursively; any non-table value in ``override`` replaces the base value."""
    merged = dict(base)
    for key, value in override.items():
        current = merged.get(key)
        if isinstance(value, Mapping) and isinstance(current, Mapping):
            merged[key] = _merge(current, value)
        else:
            merged[key] = value
    return merged


def load_repo_config(root: Path) -> RepoConfig:
    """Parse ``root``'s policy once; neither file present yields the defaults."""
    tool = _load_toml(root / "pyproject.toml").get("tool", {})
    base = tool.get("daydream", {}) if isinstance(tool, dict) else {}
    settings = _merge(base if isinstance(base, dict) else {}, _load_toml(root / ".daydream.toml"))
    try:
        return RepoConfig.model_validate(settings)
    except ValidationError as exc:
        raise ValueError(f"Invalid daydream settings in .daydream.toml or [tool.daydream]: {exc}") from exc

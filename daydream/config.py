"""Shared model/effort defaults, budgets, artifact names, and rendering limits.

PHASE_DEFAULT_MODELS and PHASE_DEFAULT_EFFORT map backend names to phase-keyed values.
Flow modes supply their own phase tables, so this module holds only core defaults.
"""

from __future__ import annotations

import os
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from collections.abc import Mapping

# Installed distribution name (PyPI project name; import package and CLI stay `daydream`).
DISTRIBUTION_NAME = "daydream-review"

# Default model ids, resolved by ``create_backend`` only when no override is supplied.
DEFAULT_CLAUDE_MODEL = "claude-opus-5-5"
DEFAULT_CODEX_MODEL = "gpt-6.1-sol"
DEFAULT_PI_MODEL = "deepseek/deepseek-v4-flash-0731"
DEFAULT_SYSTEM1_MODEL = "typesafe/jev-1.13"

# Caps the 1.5-5h time tail from a single unbounded run_agent turn (issue #169).
DEFAULT_WALL_BUDGET_S = 1800.0
# Base cumulative tool calls for one review: discovery and its challenge share them (#1762).
REVIEWER_TOOL_CALL_BUDGET = 120
# Batches one base allowance covers; committed review scales its allowance by one per this
# many planned batches and holds at most this many in one conversation: docs/runtime.md.
REVIEWER_BATCHES_PER_ALLOWANCE = 4
# Target test suites get more wall time than ordinary turns while hangs stay bounded.
TEST_WALL_BUDGET_S = 3600.0
# Fixed shielded cleanup grace after deadline expiry: hanging teardown neither extends the
# budget indefinitely nor discards captured partial results.
BUDGET_CLEANUP_GRACE_S = 10.0
# The run-scoped circuit opens after consecutive retryable failures and admits one probe per
# interval, kept below maximum backoff so coordinated recovery cannot lag a single retry ladder.
RETRY_CIRCUIT_FAILURE_THRESHOLD = 3
RETRY_CIRCUIT_PROBE_INTERVAL_S = 30.0
# Cumulative fix wall time and per-finding calls per file group across all turns and retries
# ([fix] in repository policy); the group deadline is threaded into each call.
DEFAULT_GROUP_MAX_WALL_S = 600.0
DEFAULT_GROUP_MAX_SERIAL_ITEMS = 6
# Wall ceiling for one bounded repair turn after a failing test run ([fix] repair_execution_wall_s).
DEFAULT_REPAIR_EXECUTION_WALL_S = 1800.0
# Finished runs kept per workspace, the closing run included, in private storage and the checkout's
# .daydream/runs/ (retained_runs); retention is docs/runtime.md#artifacts-and-recovery.
DEFAULT_RETAINED_RUNS = 10

# Phase model fallback after explicit CLI/file resolution. Pi is absent: PiBackend honors
# Pi's own settings, then DEFAULT_PI_MODEL.
_CLAUDE_EDIT_MODEL = "claude-sonnet-5-5"
PHASE_DEFAULT_MODELS: dict[str, dict[str, str]] = {
    "claude": {"fix": _CLAUDE_EDIT_MODEL, "test": _CLAUDE_EDIT_MODEL, "verify": _CLAUDE_EDIT_MODEL,
               "review": DEFAULT_CLAUDE_MODEL, "arbiter": DEFAULT_CLAUDE_MODEL},
    "codex": dict.fromkeys(("fix", "test", "verify", "review", "arbiter"), DEFAULT_CODEX_MODEL),
}

# Lowest-precedence reasoning effort; a missing entry leaves the backend's native default.
# GPT-6.1 Sol defaults to medium for bounded review and judgment work and high for arbitration;
# xhigh needs measured benefit to justify its cost. Pi and Claude keep their native settings.
PHASE_DEFAULT_EFFORT: dict[str, dict[str, str]] = {
    "codex": {"fix": "medium", "test": "medium", "verify": "medium", "review": "medium", "arbiter": "high"},
}

REVIEW_OUTPUT_FILE = ".review-output.md"

# Bot setup names shared with workflow templates; packaging tests guard drift.
SETUP_SECRET_NAMES: tuple[str, ...] = ("DAYDREAM_APP_ID", "DAYDREAM_APP_PRIVATE_KEY", "ANTHROPIC_API_KEY")
BOT_HANDLE_VAR: str = "DAYDREAM_BOT_HANDLE"
APP_PERMISSIONS: dict[str, str] = {
    "pull_requests": "write", "issues": "write", "contents": "read", "metadata": "read", "actions": "write",
}


def system1_flag_enabled(env: Mapping[str, str] | None = None, key: str = "DAYDREAM_SYSTEM1_ENABLED") -> bool:
    """Return whether a host-owned System 1 environment flag is explicitly enabled."""
    raw = (os.environ if env is None else env).get(key)
    return raw is not None and raw.strip().lower() in {"1", "true", "yes", "on"}

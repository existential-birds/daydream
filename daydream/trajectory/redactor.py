"""Fail-closed redaction of transcript steps and request context.

Every surface is one ``daydream.redaction.redact`` call; its ``RedactOutcome``
alone decides the canonical ``redacted_surfaces`` and ``redaction_failed`` metadata.
"""

from __future__ import annotations

import copy
import json
from dataclasses import dataclass
from typing import Any

from daydream.redaction import FAILED, RedactOutcome, redact

_STEP_SURFACE_ORDER = ("message", "reasoning_content", "tool_calls", "observation")


def merge_step_redaction_extra(existing_extra: object, *, surfaces: set[str], failed: bool) -> dict[str, Any]:
    """Return a copy of *existing_extra* with canonical step redaction metadata merged."""
    extra: dict[str, Any] = copy.deepcopy(existing_extra) if isinstance(existing_extra, dict) else {}
    prior = extra.get("redacted_surfaces")
    combined = surfaces | {item for item in prior if isinstance(item, str)} if isinstance(prior, list) else surfaces
    extra["redacted"] = True
    extra["redacted_surfaces"] = [surface for surface in _STEP_SURFACE_ORDER if surface in combined]
    if failed:
        extra["redaction_failed"] = True
    return extra


def redact_step(step: dict[str, Any]) -> dict[str, Any]:
    """Return a redacted copy of one transcript step, stamping the surfaces redaction changed."""
    outcomes = {key: redact(step[key]) for key in _STEP_SURFACE_ORDER if step.get(key) is not None}
    updated = {**step, **{key: outcome.value for key, outcome in outcomes.items()}}
    if surfaces := {key for key, outcome in outcomes.items() if outcome.changed}:
        failed = any(outcome.failed for outcome in outcomes.values())
        updated["extra"] = merge_step_redaction_extra(step.get("extra"), surfaces=surfaces, failed=failed)
    elif isinstance(step.get("extra"), dict):
        updated["extra"] = copy.deepcopy(step["extra"])
    return updated


@dataclass(frozen=True)
class RedactedRequestContext:
    """Fail-closed redacted request context and canonical surface metadata."""

    system_prompt: str | None
    tools: list[dict[str, Any]] | None
    redacted: bool
    redacted_surfaces: tuple[str, ...]
    redaction_failed: bool


def _redact_tools(tools: list[dict[str, Any]]) -> RedactOutcome[Any]:
    """Normalize tools to finite JSON before redaction; any failure withholds them whole."""
    try:
        outcome = redact(json.loads(json.dumps(list(tools), sort_keys=True, allow_nan=False)))
    except (TypeError, ValueError, RecursionError):
        outcome = RedactOutcome(None, changed=True, failed=True)
    return RedactOutcome([{"_redaction": FAILED}], changed=True, failed=True) if outcome.failed else outcome


def redact_request_context(system_prompt: str | None, tools: list[dict[str, Any]] | None) -> RedactedRequestContext:
    """Redact request ``system_prompt`` and ``tools`` without raising."""
    prompt = redact(system_prompt)
    listed = redact(None) if tools is None else _redact_tools(tools)
    surfaces = tuple(name for name, outcome in (("system_prompt", prompt), ("tools", listed)) if outcome.changed)
    return RedactedRequestContext(prompt.value, listed.value, bool(surfaces), surfaces, prompt.failed or listed.failed)

"""Bounded component warning codes in local evidence and active trace spans."""

from __future__ import annotations

from contextlib import suppress
from typing import TYPE_CHECKING

from daydream.evidence.lifecycle import TRACE_EVENT
from daydream.evidence.models import (
    DaydreamPhase,
    DiagnosticWarning,
    DiagnosticWarningMetadata,
    WarningCode,
    WarningComponent,
)
from daydream.evidence.recorder import get_current_recorder
from daydream.review_budget import BUDGET_REASON_CODES

if TYPE_CHECKING:
    from daydream.review_budget import StopRecord

COMPONENT_BY_LABEL: dict[str, WarningComponent] = {
    "summary": "change_summary", "risk": "risk", "confidence": "confidence",
    "diagram": "diagram", "diagram-oneshot": "diagram", "diagram-repair": "diagram"}
COMPONENT_BY_STAGE: dict[str, WarningComponent] = {"risk": "risk", "summary": "change_summary", "diagram": "diagram"}


def emit_warning(phase: DaydreamPhase, component: WarningComponent, code: WarningCode) -> None:
    """Record one bounded component warning in local evidence and on the active trace span."""
    if (recorder := get_current_recorder()) is not None:
        with suppress(Exception):
            recorder.emit_phase_event(DiagnosticWarning(
                phase=phase, scope_id=recorder.next_id("event"),
                metadata=DiagnosticWarningMetadata(component=component, code=code)))
    if (trace := TRACE_EVENT.get()) is not None:
        with suppress(Exception):
            trace("daydream.diagnostic_warning", {"component": component, "code": code})


def warn_judge(label: str, phase: DaydreamPhase, code: WarningCode) -> None:
    if (component := COMPONENT_BY_LABEL.get(label)) is not None:
        emit_warning(phase, component, code)


def unusable_judge_code(stop: StopRecord | None) -> WarningCode:
    return "budget_exhausted" if stop is not None and stop.code in BUDGET_REASON_CODES else "no_usable_answer"

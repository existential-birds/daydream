"""Bounded component warning codes in local evidence and active trace spans."""

from __future__ import annotations

from contextlib import suppress
from typing import TYPE_CHECKING

from daydream.evidence.lifecycle import TRACE_EVENT
from daydream.evidence.recorder import get_current_recorder
from daydream.redaction import redact_structured_text
from daydream.review_budget import BUDGET_REASON_CODES

if TYPE_CHECKING:
    import logging

    from daydream.evidence.models import DaydreamPhase
    from daydream.review_budget import StopRecord

COMPONENT_BY_LABEL = {"summary": "change_summary", "risk": "risk", "confidence": "confidence",
                      "diagram": "diagram", "diagram-oneshot": "diagram", "diagram-repair": "diagram"}
COMPONENT_BY_STAGE = {"risk": "risk", "summary": "change_summary", "diagram": "diagram"}


def emit_warning(phase: DaydreamPhase, component: str, code: str) -> None:
    """Record one bounded component warning in local evidence and on the active trace span."""
    metadata = {"component": component, "code": code}
    if (recorder := get_current_recorder()) is not None:
        with suppress(Exception):
            recorder.emit_phase_event(phase, "diagnostic_warning", scope_id=recorder.next_id("event"),
                                      metadata=metadata)
    if (trace := TRACE_EVENT.get()) is not None:
        with suppress(Exception):
            trace("daydream.diagnostic_warning", metadata)


def warn_judge(label: str, phase: DaydreamPhase, code: str) -> None:
    if (component := COMPONENT_BY_LABEL.get(label)) is not None:
        emit_warning(phase, component, code)


def unusable_judge_code(stop: StopRecord | None) -> str:
    return "budget_exhausted" if stop is not None and stop.code in BUDGET_REASON_CODES else "no_usable_answer"


def log_judge_exception(log: logging.Logger, label: str, exc: BaseException) -> None:
    log.warning("Review %s judge failed (%s): %s", label, type(exc).__name__, redact_structured_text(str(exc))[:512])


def warn_unusable_judge(log: logging.Logger, label: str, phase: DaydreamPhase, stop: StopRecord,
                        *, failed: bool) -> None:
    warn_judge(label, phase, "judge_failed" if failed else unusable_judge_code(stop))
    if not failed:
        log.warning("Review %s judge returned no usable answer (stop=%s)", label, stop.code)

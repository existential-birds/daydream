"""Bounded, sanitized runtime telemetry for the committed-review summary (schema v2).

Every value is a count, timing, token/cost total or allowlisted code derived from evidence the
run retained; prompts, source text, exception messages and finding prose never enter it.
"""
from __future__ import annotations

import asyncio
import math
from collections import Counter
from typing import TYPE_CHECKING, Annotated, Literal

from pydantic import Field

from daydream import clock
from daydream.observability.spans import record_stop
from daydream.repo_config import StrictModel
from daydream.review_budget import ReasonCode

if TYPE_CHECKING:
    from collections.abc import Iterable, Mapping

    from daydream.committed_review_model import SealedReview
    from daydream.evidence.models import UsageLedger
    from daydream.evidence.recorder import EvidenceRecorder
    from daydream.review_budget import BudgetLedger, StopRecord

USAGE_KEYS = ("prompt_tokens", "cached_tokens", "completion_tokens", "reasoning_tokens", "cache_write_tokens",
              "cost_usd")
_TOKENS = ("prompt_tokens", "completion_tokens", "cached_tokens", "cache_write_tokens", "reasoning_tokens")
ONE_SHOT_ESCALATION_REASONS = ("need_more_context", "http_429", "http_5xx", "timeout", "invalid_json",
                               "host_tool_rejected", "partial_submission", "other")
_ESCALATION_REASON_SET = frozenset(ONE_SHOT_ESCALATION_REASONS)
_FALLBACK_REASONS = ("disabled", "missing_api_key", "context_limit", "timeout", "http_error", "transport_error",
                     "malformed_response")
_WARNING_COMPONENTS = ("change_summary", "diagram", "risk", "confidence", "system1")
_WARNING_CODES = ("stage_error", "judge_failed", "no_usable_answer", "budget_exhausted",
                  "system1_disabled", "system1_missing_api_key", "system1_context_limit", "system1_timeout",
                  "system1_http_error", "system1_transport_error", "system1_malformed_response")
type _Count = Annotated[int, Field(ge=0)] | None
type _NonNegInt = Annotated[int, Field(ge=0)]
type _NonNegFloat = Annotated[float, Field(ge=0, allow_inf_nan=False)]
type _OneShotReason = Literal["need_more_context", "http_429", "http_5xx", "timeout", "invalid_json",
                              "host_tool_rejected", "partial_submission", "other"]
type _FallbackReason = Literal["disabled", "missing_api_key", "context_limit", "timeout", "http_error",
                               "transport_error", "malformed_response"]
type _WarningComponent = Literal["change_summary", "diagram", "risk", "confidence", "system1"]
type _WarningCode = Literal["stage_error", "judge_failed", "no_usable_answer", "budget_exhausted",
                            "system1_disabled", "system1_missing_api_key", "system1_context_limit",
                            "system1_timeout", "system1_http_error", "system1_transport_error",
                            "system1_malformed_response"]


def bounded_escalation_reason(reason: str | None) -> str:
    """Map an observed escalation cause onto the bounded one-shot reason vocabulary."""
    return reason if reason is not None and reason in _ESCALATION_REASON_SET else "other"


def exhausted_code(ledger: BudgetLedger, *, limit: int | None = None) -> ReasonCode | None:
    """Return wall or tool-budget exhaustion when *ledger* (capped by *limit*) cannot fund another attempt."""
    remaining = ledger.remaining_tool_calls
    avail = limit if remaining is None else remaining if limit is None else min(remaining, limit)
    return ledger.refusal_code(avail=avail, start_floor=max(1, ledger.start_floor))


def stop_if_exhausted(budget: BudgetLedger, *, error: BaseException | None = None) -> StopRecord | None:
    """Record and emit ``daydream.stop`` once when an unstopped *budget* is wall- or tool-exhausted."""
    if budget.stopped is not None:
        return budget.stopped
    if (code := exhausted_code(budget)) is None:
        return None
    record_stop(stop := budget.stop(code, error=error))
    return stop


def pre_agent_stop_if(budget: BudgetLedger, exc: BaseException, *, hard: bool) -> StopRecord | None:
    """Return any recorded/exhausted stop on *budget*, or record *exc* when *hard* is True."""
    if (stop := stop_if_exhausted(budget, error=exc)) is not None:
        return stop
    return pre_agent_stop(budget, exc) if hard else None


def pre_agent_stop(budget: BudgetLedger, exc: BaseException) -> StopRecord:
    """Record a stop for *exc* on *budget* (preserving existing or exhausted stops) and emit ``daydream.stop``."""
    if (stop := budget.stopped) is not None:
        return stop
    if not isinstance(exc, asyncio.CancelledError) and (stop := stop_if_exhausted(budget, error=exc)) is not None:
        return stop
    stop = budget.stop(ReasonCode.INTERRUPTION) if isinstance(exc, asyncio.CancelledError) else budget.fail(exc)
    record_stop(stop)
    return stop


class _TelemetryTokens(StrictModel):
    prompt_tokens: _Count
    completion_tokens: _Count
    cached_tokens: _Count
    cache_write_tokens: _Count
    reasoning_tokens: _Count


class _TelemetryPhases(StrictModel):
    review: _NonNegFloat | None
    arbiter: _NonNegFloat | None


class _LatencySummary(StrictModel):
    median: _NonNegFloat | None
    max: _NonNegFloat | None


class _TelemetryTiming(StrictModel):
    total_seconds: _NonNegFloat | None
    phases: _TelemetryPhases
    retry_backoff_seconds: _NonNegFloat | None
    ttft_ns: _LatencySummary
    compactions: _Count


class _TelemetryOneShot(StrictModel):
    attempts: _Count
    settled: _Count
    escalations: _Count
    by_reason: dict[_OneShotReason, _NonNegInt]


class _TelemetrySystem1(StrictModel):
    calls: _Count
    errors: dict[_FallbackReason, _NonNegInt] | None
    latency_s: _LatencySummary
    triage_skips: _Count
    prefetch: _Count
    cross_gate: _Count
    challenge_triage: _Count


class RuntimeTelemetry(StrictModel):
    """Bounded, sanitized runtime measurements and diagnostic counts; never prose or source text."""

    tokens: _TelemetryTokens
    cost_usd: _NonNegFloat | None
    cost_source: Literal["reported", "estimated", "mixed", "none"]
    timing: _TelemetryTiming
    one_shot: _TelemetryOneShot
    system1: _TelemetrySystem1
    warnings: dict[_WarningComponent, dict[_WarningCode, _NonNegInt]] | None


def _nonneg_int(value: object) -> int | None:
    return value if type(value) is int and value >= 0 else None


def _finite_nonneg(value: object) -> float | None:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    try:
        number = float(value)
    except OverflowError:
        return None
    return number if math.isfinite(number) and number >= 0 else None


def usage_values(ledger: UsageLedger | None) -> dict[str, int | float | None]:
    """The six summary usage keys from one ledger; absent dimensions stay ``None``."""
    if ledger is None:
        return dict.fromkeys(USAGE_KEYS)
    observed = ledger.usage()
    return {
        "prompt_tokens": _nonneg_int(observed.get("prompt_tokens")),
        "cached_tokens": _nonneg_int(observed.get("cached_tokens")),
        "completion_tokens": _nonneg_int(observed.get("completion_tokens")),
        "reasoning_tokens": _nonneg_int(observed.get("reasoning_tokens")),
        "cache_write_tokens": _nonneg_int(observed.get("cache_write_tokens")),
        "cost_usd": _finite_nonneg(observed.get("cost_usd")),
    }


def _total_seconds(recorder: EvidenceRecorder | None) -> float | None:
    if recorder is None or not recorder.run_started_at:
        return None
    try:
        started = clock.parse_iso_timestamp(recorder.run_started_at)
        ended = clock.parse_iso_timestamp(recorder.run_ended_at or clock.now_iso())
        seconds = (ended - started).total_seconds()
    except (TypeError, ValueError):
        return None
    return round(max(0.0, seconds), 3) if math.isfinite(seconds) else None


def _latency_summary(values: Iterable[float]) -> dict[str, float | None]:
    observed = sorted(values)
    if not observed:
        return {"median": None, "max": None}
    middle = len(observed) // 2
    median = (observed[middle] if len(observed) % 2 else
              observed[middle - 1] + (observed[middle] - observed[middle - 1]) / 2.0)
    return {"median": _finite_nonneg(round(median, 3)), "max": _finite_nonneg(round(observed[-1], 3))}


def _retry_backoff_seconds(events: Iterable[object]) -> float | None:
    total = 0.0
    for raw in events:
        if not isinstance(raw, dict) or raw.get("event") != "retry_backoff":
            continue
        metadata = raw.get("metadata")
        if isinstance(metadata, dict) and (delay := _finite_nonneg(metadata.get("delay_s"))) is not None:
            total += delay
            if not math.isfinite(total):
                return None
    return round(total, 3)


def _ttft_summary(recorder: EvidenceRecorder | None) -> dict[str, float | None]:
    if recorder is None:
        return _latency_summary(())
    observed: list[float] = []
    for summary in recorder.invocation_summaries():
        values = summary.get("ttft_ns")
        if isinstance(values, list):
            observed.extend(value for item in values if (value := _finite_nonneg(item)) is not None)
    return _latency_summary(observed)


def _compaction_count(events: Iterable[object]) -> int:
    """Count completed successful compaction cycles; Pi emits paired start/end phase events."""
    count = 0
    for raw in events:
        if not isinstance(raw, dict) or raw.get("event") != "compaction":
            continue
        metadata = raw.get("metadata")
        if isinstance(metadata, dict) and (metadata.get("phase") == "start"
                                           or metadata.get("aborted") or metadata.get("willRetry")):
            continue
        count += 1
    return count


def _one_shot_summary(sealed: SealedReview) -> dict[str, object]:
    raw = sealed.settings.get("one_shot")
    if not isinstance(raw, dict):
        return {"attempts": None, "settled": None, "escalations": None, "by_reason": {}}
    by_reason: dict[str, int] = {}
    raw_reasons = raw.get("by_reason")
    if isinstance(raw_reasons, dict):
        for reason, count in raw_reasons.items():
            bounded = bounded_escalation_reason(reason)
            observed = _nonneg_int(count)
            if observed is not None:
                by_reason[bounded] = by_reason.get(bounded, 0) + observed
    return {"attempts": _nonneg_int(raw.get("attempts")), "settled": _nonneg_int(raw.get("settled")),
            "escalations": _nonneg_int(raw.get("escalations")), "by_reason": dict(sorted(by_reason.items()))}


def _record_system1_metadata(metadata: Mapping[str, object], errors: Counter[str], purposes: Counter[str],
                             latencies: list[float]) -> None:
    if isinstance(purpose := metadata.get("purpose"), str):
        purposes[purpose] += 1
    reason = metadata.get("reason")
    if metadata.get("outcome") == "fallback" and isinstance(reason, str) and reason in _FALLBACK_REASONS:
        errors[reason] += 1
    if (latency := _finite_nonneg(metadata.get("latency_s"))) is not None:
        latencies.append(latency)


def _system1_summary(events: Iterable[object], recorder: EvidenceRecorder | None,
                     triage_skips: int) -> dict[str, object]:
    if recorder is None:
        return {"calls": None, "errors": None, "latency_s": _latency_summary(()), "triage_skips": triage_skips,
                "prefetch": None, "cross_gate": None, "challenge_triage": None}
    calls, errors, purposes = 0, Counter[str](), Counter[str]()
    latencies: list[float] = []
    for raw in events:
        if not isinstance(raw, dict) or raw.get("event") != "system1_call":
            continue
        calls += 1
        if isinstance(metadata := raw.get("metadata"), dict):
            _record_system1_metadata(metadata, errors, purposes, latencies)
    return {"calls": calls, "errors": dict(sorted(errors.items())), "latency_s": _latency_summary(latencies),
            "triage_skips": triage_skips, "prefetch": purposes["prefetch"], "cross_gate": purposes["cross_gate"],
            "challenge_triage": purposes["challenge_triage"]}


def _warning_summary(events: Iterable[object], recorder: EvidenceRecorder | None) -> dict[str, object] | None:
    if recorder is None:
        return None
    counts: dict[str, Counter[str]] = {}
    for raw in events:
        if not isinstance(raw, dict) or raw.get("event") != "diagnostic_warning":
            continue
        metadata = raw.get("metadata")
        if not isinstance(metadata, dict):
            continue
        component, code = metadata.get("component"), metadata.get("code")
        if isinstance(component, str) and component in _WARNING_COMPONENTS \
                and isinstance(code, str) and code in _WARNING_CODES:
            counts.setdefault(component, Counter())[code] += 1
    return {component: dict(sorted(codes.items())) for component, codes in sorted(counts.items())}


def build_runtime_telemetry(sealed: SealedReview, recorder: EvidenceRecorder | None, events: Iterable[object],
                            walls: Mapping[str, float | None], triage_skips: int) -> RuntimeTelemetry:
    """Project whole-review tokens, cost, timing, one-shot, System 1 and warning telemetry."""
    root = recorder
    while root is not None and root.parent is not None:
        root = root.parent
    root_ledger = None if root is None else root.usage
    root_usage = usage_values(root_ledger)
    cost = root_usage["cost_usd"]
    sources = set() if root_ledger is None else set(root_ledger.cost_sources)
    if cost is None:
        cost_source: Literal["reported", "estimated", "mixed", "none"] = "none"
    elif {"reported", "estimated"} <= sources:
        cost_source = "mixed"
    elif "reported" in sources:
        cost_source = "reported"
    elif "estimated" in sources:
        cost_source = "estimated"
    else:
        cost_source = "none"
    observed = list(events)
    return RuntimeTelemetry.model_validate({
        "tokens": {key: root_usage[key] for key in _TOKENS},
        "cost_usd": cost,
        "cost_source": cost_source,
        "timing": {
            "total_seconds": _total_seconds(recorder),
            "phases": {"review": walls["review"], "arbiter": walls["arbiter"]},
            "retry_backoff_seconds": None if recorder is None else _retry_backoff_seconds(observed),
            "ttft_ns": _ttft_summary(recorder),
            "compactions": None if recorder is None else _compaction_count(observed),
        },
        "one_shot": _one_shot_summary(sealed),
        "system1": _system1_summary(observed, recorder, triage_skips),
        "warnings": _warning_summary(observed, recorder),
    }, strict=False)

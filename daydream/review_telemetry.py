"""Bounded, sanitized runtime telemetry for the committed-review summary (schema v2).

Every value is a count, timing, token/cost total or allowlisted code derived from evidence the
run retained; prompts, source text, exception messages and finding prose never enter it.
"""
from __future__ import annotations

import math
from collections import Counter
from typing import TYPE_CHECKING, Literal

from daydream import clock
from daydream.evidence.models import (
    Compaction,
    DiagnosticWarning,
    NonNegFloat,
    NonNegInt,
    PhaseRecord,
    RetryBackoff,
    System1Call,
    System1FallbackReason,
    WarningCode,
    WarningComponent,
    parse_compaction_flag,
)
from daydream.json_utils import nonneg_int
from daydream.repo_config import StrictModel

if TYPE_CHECKING:
    from collections.abc import Iterable, Mapping

    from daydream.committed_review_model import SealedReview
    from daydream.evidence.models import UsageLedger
    from daydream.evidence.recorder import EvidenceRecorder

USAGE_KEYS = ("prompt_tokens", "cached_tokens", "completion_tokens", "reasoning_tokens", "cache_write_tokens",
              "cost_usd")
_TOKENS = ("prompt_tokens", "completion_tokens", "cached_tokens", "cache_write_tokens", "reasoning_tokens")
ONE_SHOT_ESCALATION_REASONS = ("need_more_context", "http_429", "http_5xx", "timeout", "invalid_json",
                               "host_tool_rejected", "partial_submission", "other")
_ESCALATION_REASON_SET = frozenset(ONE_SHOT_ESCALATION_REASONS)
type _Count = NonNegInt | None
type _OneShotReason = Literal["need_more_context", "http_429", "http_5xx", "timeout", "invalid_json",
                              "host_tool_rejected", "partial_submission", "other"]


def bounded_escalation_reason(reason: str | None) -> str:
    """Map an observed escalation cause onto the bounded one-shot reason vocabulary."""
    return reason if reason is not None and reason in _ESCALATION_REASON_SET else "other"


class _TelemetryTokens(StrictModel):
    prompt_tokens: _Count
    completion_tokens: _Count
    cached_tokens: _Count
    cache_write_tokens: _Count
    reasoning_tokens: _Count


class _TelemetryPhases(StrictModel):
    review: NonNegFloat | None
    arbiter: NonNegFloat | None


class _LatencySummary(StrictModel):
    median: NonNegFloat | None
    max: NonNegFloat | None


class _TelemetryTiming(StrictModel):
    total_seconds: NonNegFloat | None
    phases: _TelemetryPhases
    retry_backoff_seconds: NonNegFloat | None
    ttft_ns: _LatencySummary
    compactions: _Count


class _TelemetryOneShot(StrictModel):
    attempts: _Count
    settled: _Count
    escalations: _Count
    by_reason: dict[_OneShotReason, NonNegInt]


class _TelemetrySystem1(StrictModel):
    calls: _Count
    errors: dict[System1FallbackReason, NonNegInt] | None
    latency_s: _LatencySummary
    triage_skips: _Count
    prefetch: _Count
    cross_gate: _Count
    challenge_triage: _Count


class RuntimeTelemetry(StrictModel):
    """Bounded, sanitized runtime measurements and diagnostic counts; never prose or source text."""

    tokens: _TelemetryTokens
    cost_usd: NonNegFloat | None
    cost_source: Literal["reported", "estimated", "mixed", "none"]
    timing: _TelemetryTiming
    one_shot: _TelemetryOneShot
    system1: _TelemetrySystem1
    warnings: dict[WarningComponent, dict[WarningCode, NonNegInt]] | None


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
        "prompt_tokens": nonneg_int(observed.get("prompt_tokens")),
        "cached_tokens": nonneg_int(observed.get("cached_tokens")),
        "completion_tokens": nonneg_int(observed.get("completion_tokens")),
        "reasoning_tokens": nonneg_int(observed.get("reasoning_tokens")),
        "cache_write_tokens": nonneg_int(observed.get("cache_write_tokens")),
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


def _retry_backoff_seconds(events: Iterable[PhaseRecord]) -> float | None:
    total = 0.0
    for event in events:
        if isinstance(event, RetryBackoff):
            total += event.metadata.delay_s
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


def _compaction_count(events: Iterable[PhaseRecord]) -> int:
    """Count completed successful compaction cycles; Pi emits paired start/end phase events."""
    return sum(1 for event in events if isinstance(event, Compaction)
               and not (event.metadata.phase == "start"
                        or parse_compaction_flag(event.metadata.aborted)
                        or parse_compaction_flag(event.metadata.willRetry)))


def _one_shot_summary(sealed: SealedReview) -> dict[str, object]:
    raw = sealed.settings.get("one_shot")
    if not isinstance(raw, dict):
        return {"attempts": None, "settled": None, "escalations": None, "by_reason": {}}
    by_reason: dict[str, int | None] = {}
    raw_reasons = raw.get("by_reason")
    if isinstance(raw_reasons, dict):
        for reason, count in raw_reasons.items():
            bounded = bounded_escalation_reason(reason)
            if (observed := nonneg_int(count)) is not None:
                prev = by_reason.get(bounded, 0)
                by_reason[bounded] = None if prev is None else nonneg_int(prev + observed)
    return {"attempts": nonneg_int(raw.get("attempts")), "settled": nonneg_int(raw.get("settled")),
            "escalations": nonneg_int(raw.get("escalations")),
            "by_reason": {k: v for k, v in sorted(by_reason.items()) if v is not None}}


def _system1_summary(events: Iterable[PhaseRecord], recorder: EvidenceRecorder | None,
                     triage_skips: int) -> dict[str, object]:
    if recorder is None:
        return {"calls": None, "errors": None, "latency_s": _latency_summary(()), "triage_skips": triage_skips,
                "prefetch": None, "cross_gate": None, "challenge_triage": None}
    calls, errors, purposes = 0, Counter[str](), Counter[str]()
    latencies: list[float] = []
    for event in events:
        if not isinstance(event, System1Call):
            continue
        calls += 1
        purposes[event.metadata.purpose] += 1
        if event.metadata.outcome == "fallback" and event.metadata.reason is not None:
            errors[event.metadata.reason] += 1
        if event.metadata.latency_s is not None:
            latencies.append(event.metadata.latency_s)
    return {"calls": calls, "errors": dict(sorted(errors.items())), "latency_s": _latency_summary(latencies),
            "triage_skips": triage_skips, "prefetch": purposes["prefetch"], "cross_gate": purposes["cross_gate"],
            "challenge_triage": purposes["challenge_triage"]}


def _warning_summary(events: Iterable[PhaseRecord], recorder: EvidenceRecorder | None) -> dict[str, object] | None:
    if recorder is None:
        return None
    counts: dict[str, Counter[str]] = {}
    for event in events:
        if isinstance(event, DiagnosticWarning):
            counts.setdefault(event.metadata.component, Counter())[event.metadata.code] += 1
    return {component: dict(sorted(codes.items())) for component, codes in sorted(counts.items())}


def build_runtime_telemetry(sealed: SealedReview, recorder: EvidenceRecorder | None, events: Iterable[PhaseRecord],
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

"""Pure step-metric reconciliation, tool timing, and generation-metadata helpers for invocations."""

from __future__ import annotations

import math
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

from daydream.redaction import FAILED, redact_value

_MAX_DURATION_MS = (2**63 - 1) / 1_000_000


def metrics_extra(*, reasoning_tokens: int | None, cache_write_tokens: int | None) -> dict[str, int] | None:
    """Build step metrics ``extra`` carrying reasoning and cache-write token subsets, preserving observed zero."""
    extra: dict[str, int] = {}
    if reasoning_tokens is not None:
        extra["reasoning_tokens"] = reasoning_tokens
    if cache_write_tokens is not None:
        extra["cache_write_tokens"] = cache_write_tokens
    return extra or None


def build_metrics(
    *,
    prompt_tokens: int | None,
    completion_tokens: int | None,
    cached_tokens: int | None,
    cost_usd: float | None,
    extra: Mapping[str, object] | None,
) -> dict[str, Any]:
    """Build a step metrics object; absent dimensions are omitted, never zeroed."""
    return {
        key: value
        for key, value in (
            ("prompt_tokens", prompt_tokens),
            ("completion_tokens", completion_tokens),
            ("cached_tokens", cached_tokens),
            ("cost_usd", cost_usd),
            ("extra", dict(extra) if extra is not None else None),
        )
        if value is not None
    }


def _add_optional[T: (int, float)](left: object, right: object, kind: type[T]) -> T | None:
    lhs = left if isinstance(left, (int, float)) and not isinstance(left, bool) else None
    rhs = right if isinstance(right, (int, float)) and not isinstance(right, bool) else None
    if lhs is None:
        return None if rhs is None else kind(rhs)
    return kind(lhs) if rhs is None else kind(lhs + rhs)


def merge_metrics(existing: Mapping[str, Any], incoming: Mapping[str, Any]) -> dict[str, Any]:
    """Sum billed turn metrics, reasoning tokens, and cache-write tokens; carry other extra fields forward."""
    merged_extra: dict[str, Any] | None = None
    existing_extra = existing.get("extra")
    incoming_extra = incoming.get("extra")
    if existing_extra is not None or incoming_extra is not None:
        left_extra = existing_extra if isinstance(existing_extra, Mapping) else {}
        right_extra = incoming_extra if isinstance(incoming_extra, Mapping) else {}
        merged_extra = {**left_extra, **right_extra}
        for key in ("reasoning_tokens", "cache_write_tokens"):
            summed = _add_optional(left_extra.get(key), right_extra.get(key), int)
            if summed is not None:
                merged_extra[key] = summed
    return build_metrics(
        prompt_tokens=_add_optional(existing.get("prompt_tokens"), incoming.get("prompt_tokens"), int),
        completion_tokens=_add_optional(existing.get("completion_tokens"), incoming.get("completion_tokens"), int),
        cached_tokens=_add_optional(existing.get("cached_tokens"), incoming.get("cached_tokens"), int),
        cost_usd=_add_optional(existing.get("cost_usd"), incoming.get("cost_usd"), float),
        extra=merged_extra,
    )


def reconcile_subset_delta(total: int | None, *, metered: int, saw_metered: bool) -> int | None:
    """Return unmetered subset residual without fabricating zero after prior metering."""
    if total is None:
        return None
    if not saw_metered:
        return total
    diff = total - metered
    return diff if diff > 0 else None


@dataclass(frozen=True)
class CostDelta:
    """Nonnegative residual ``max(0, total usage - summed turn usage)``, per dimension.

    Repairs missing usage without double-counting backends that restate totals.
    """

    prompt: int
    completion: int
    cached: int
    cost: float
    reasoning: int | None
    cache_write: int | None = None

    @property
    def nonzero(self) -> bool:
        """True when any primary residual dimension exists (delta-0 restatement folds nothing)."""
        return self.prompt != 0 or self.completion != 0 or self.cached != 0 or self.cost != 0.0

    @property
    def subset_nonzero(self) -> bool:
        """True when reasoning or cache-write tokens carry a positive residual."""
        return (self.reasoning is not None and self.reasoning > 0) or (
            self.cache_write is not None and self.cache_write > 0
        )

    def unplaced_subset_delta(self, *, placed: Mapping[str, Any] | None = None) -> CostDelta | None:
        """Return positive reasoning/cache-write residuals excluded from *placed*."""
        placed_extra = placed.get("extra") if isinstance(placed, Mapping) else None
        placed_map = placed_extra if isinstance(placed_extra, Mapping) else {}
        reasoning = (
            self.reasoning
            if self.reasoning is not None and self.reasoning > 0 and "reasoning_tokens" not in placed_map
            else None
        )
        cache_write = (
            self.cache_write
            if self.cache_write is not None and self.cache_write > 0 and "cache_write_tokens" not in placed_map
            else None
        )
        if reasoning is None and cache_write is None:
            return None
        return CostDelta(prompt=0, completion=0, cached=0, cost=0.0, reasoning=reasoning, cache_write=cache_write)

    def residual_metrics(
        self,
        *,
        cost_usd: float | None,
        include_reasoning: bool,
        include_cache_write: bool = False,
    ) -> dict[str, Any]:
        """Project residual usage; reasoning stays within completion and cache_write within prompt."""
        reasoning = (
            self.reasoning
            if include_reasoning and self.reasoning is not None and self.reasoning <= self.completion
            else None
        )
        cache_write = (
            self.cache_write
            if include_cache_write and self.cache_write is not None and self.cache_write <= self.prompt
            else None
        )
        return build_metrics(
            prompt_tokens=self.prompt,
            completion_tokens=self.completion,
            cached_tokens=self.cached,
            cost_usd=None if cost_usd is None else self.cost,
            extra=metrics_extra(reasoning_tokens=reasoning, cache_write_tokens=cache_write),
        )


def _merge_subset_key(extra: dict[str, Any], key: str, value: int | None) -> bool:
    if value is None:
        return False
    prior = extra.get(key)
    if isinstance(prior, int) and not isinstance(prior, bool):
        if value <= 0:
            return False
        extra[key] = prior + value
        return True
    extra[key] = value
    return True


def fold_cost_into_existing(
    existing: Mapping[str, Any],
    delta: CostDelta,
    *,
    cost_usd: float | None,
) -> dict[str, Any]:
    """Merge positive total-usage residuals into an open step and backfill missing keys."""
    merged: dict[str, Any] = (
        merge_metrics(existing, delta.residual_metrics(cost_usd=cost_usd, include_reasoning=False))
        if delta.nonzero
        else dict(existing)
    )
    if merged.get("cost_usd") is None and cost_usd is not None:
        merged["cost_usd"] = cost_usd
    raw_extra = merged.get("extra")
    extra_updates = dict(raw_extra) if isinstance(raw_extra, Mapping) else {}
    changed = _merge_subset_key(extra_updates, "reasoning_tokens", delta.reasoning)
    changed = _merge_subset_key(extra_updates, "cache_write_tokens", delta.cache_write) or changed
    if changed:
        merged["extra"] = extra_updates
    return merged


def fold_subset_metrics(existing: Mapping[str, Any] | None, subset: CostDelta) -> dict[str, Any]:
    """Merge subset-only residuals into *existing* metrics or build a subset-only metrics dict."""
    if existing is not None:
        return fold_cost_into_existing(existing, subset, cost_usd=None)
    return build_metrics(
        prompt_tokens=None, completion_tokens=None, cached_tokens=None, cost_usd=None,
        extra=metrics_extra(reasoning_tokens=subset.reasoning, cache_write_tokens=subset.cache_write),
    )


def valid_duration_ms(value: object) -> float | None:
    """Return *value* as a finite non-negative millisecond float within int64 ns range, else None."""
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    try:
        ms = float(value)
    except OverflowError:
        return None
    return ms if math.isfinite(ms) and 0 <= ms <= _MAX_DURATION_MS else None


def tool_duration_ns(duration_ms: object, *, started_mono_ns: int, now_mono_ns: int) -> int:
    """Convert a valid native ``duration_ms`` to nanoseconds, else fall back to monotonic elapsed ns."""
    valid_ms = valid_duration_ms(duration_ms)
    return round(valid_ms * 1_000_000) if valid_ms is not None else max(0, now_mono_ns - started_mono_ns)


def _sanitize_sampling(sampling: object) -> dict[str, Any] | None:
    if not isinstance(sampling, Mapping):
        return None
    clean = {
        str(k): v
        for k, v in sampling.items()
        if isinstance(v, (bool, int)) or (isinstance(v, float) and math.isfinite(v))
    }
    return clean or None


def _apply_generation_defaults(
    data: dict[str, Any],
    *,
    message_id: str,
    finish_reason: str | None,
    provider_name: str | None,
    duration_ms: float | None,
) -> None:
    valid_ms = valid_duration_ms(duration_ms)
    defaults: tuple[tuple[str, Any], ...] = (
        ("duration_ns", round(valid_ms * 1_000_000) if valid_ms is not None else None),
        ("finish_reason", finish_reason or None),
        ("response_id", message_id or None),
        ("provider_name", provider_name or None),
    )
    for key, value in defaults:
        if value is not None and data.get(key) is None:
            data[key] = value


def assemble_step_generation(
    raw_generation: Mapping[str, Any] | None,
    *,
    message_id: str,
    finish_reason: str | None,
    provider_name: str | None,
    duration_ms: float | None,
) -> dict[str, Any] | None:
    """Assemble and fail-closed redact ``step['extra']['generation']`` from ``TurnEndEvent``."""
    data: dict[str, Any] = dict(raw_generation) if isinstance(raw_generation, Mapping) else {}
    if "sampling" in data:
        cleaned = _sanitize_sampling(data["sampling"])
        if cleaned is not None:
            data["sampling"] = cleaned
        else:
            data.pop("sampling")
    _apply_generation_defaults(
        data, message_id=message_id, finish_reason=finish_reason,
        provider_name=provider_name, duration_ms=duration_ms,
    )
    if not data:
        return None
    redacted = redact_value(data)
    return redacted if isinstance(redacted, dict) else {"redaction_failed": FAILED}


def build_result(*, source_call_id: str | None, content: object, extra: dict[str, Any] | None) -> dict[str, Any]:
    """Build one observation result dict omitting null fields."""
    return {
        key: value
        for key, value in (("source_call_id", source_call_id), ("content", content), ("extra", extra))
        if value is not None
    }


def with_observation_result(step: dict[str, Any], result: dict[str, Any]) -> dict[str, Any]:
    """Copy a step with one more observation result."""
    observation = step.get("observation")
    results = [*(observation or {}).get("results", []), result]
    return {**step, "observation": {"results": results}}

"""Transcript step construction: fail-closed redaction, request contexts, JSON safety and metrics algebra."""

from __future__ import annotations

import copy
import hashlib
import json
import math
import time
from dataclasses import asdict, dataclass, field
from typing import TYPE_CHECKING

from daydream import clock
from daydream.backends.driver import StagedRequestEvent
from daydream.evidence.models import JsonObject, RequestContextRecord
from daydream.json_utils import canonical_json
from daydream.redaction import FAILED, RedactOutcome, redact

if TYPE_CHECKING:
    from collections.abc import Mapping

    from pydantic import JsonValue

    from daydream.backends import DiagnosticEvent, RequestEvent, ToolResultEvent, TurnEndEvent

#: Fixed-ASCII result for a call still in flight when its invocation ended; never formatted with tool data.
INCOMPLETE_CALL_CONTENT = "[interrupted: call did not complete before invocation ended]"
_STEP_SURFACES = ("message", "reasoning_content", "tool_calls", "observation")
#: Token subsets carried in step ``metrics.extra``: reasoning within completion, cache writes within prompt.
SUBSET_BOUNDS = {"reasoning_tokens": "completion_tokens", "cache_write_tokens": "prompt_tokens"}


def merge_step_redaction(extra: JsonValue, surfaces: set[str], *, failed: bool) -> JsonObject:
    """A copy of a step's *extra* with canonical redaction metadata merged."""
    merged = copy.deepcopy(extra) if isinstance(extra, dict) else {}
    prior = merged.get("redacted_surfaces")
    combined = surfaces | {item for item in prior if isinstance(item, str)} if isinstance(prior, list) else surfaces
    merged.update(redacted=True, redacted_surfaces=[surface for surface in _STEP_SURFACES if surface in combined])
    if failed:
        merged["redaction_failed"] = True
    return merged


def redact_step(step: JsonObject) -> JsonObject:
    """A redacted copy of one transcript step, stamping the surfaces redaction changed."""
    outcomes = {key: redact(step[key]) for key in _STEP_SURFACES if step.get(key) is not None}
    updated = {**step, **{key: outcome.value for key, outcome in outcomes.items()}}
    if surfaces := {key for key, outcome in outcomes.items() if outcome.changed}:
        updated["extra"] = merge_step_redaction(step.get("extra"), surfaces,
                                                failed=any(outcome.failed for outcome in outcomes.values()))
    return updated


def _sha(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _redact_tools(event: RequestEvent) -> RedactOutcome[JsonValue]:
    """Normalize tools to finite JSON before redaction; any failure withholds them whole."""
    try:
        tools = None if event.tools is None else json.loads(json.dumps(event.tools, sort_keys=True, allow_nan=False))
        paths = event.private_tool_paths if isinstance(event, StagedRequestEvent) else ()
        outcome = redact(tools, literals=paths)
    except (TypeError, ValueError, RecursionError):
        outcome = RedactOutcome(None, changed=True, failed=True)
    return RedactOutcome([{"_redaction": FAILED}], changed=True, failed=True) if outcome.failed else outcome


def request_context(event: RequestEvent) -> tuple[JsonObject, RequestContextRecord | None]:
    """The request's summary entry and its redacted, content-addressed context record."""
    controls = asdict(event.controls)
    entry: JsonObject = {"backend": controls.pop("backend"), "model": event.model_name,
                         "provider": event.provider_name, "reasoning_effort": event.reasoning_effort,
                         "controls": controls}
    if event.system_prompt is None and event.tools is None:
        return entry, None
    prompt, tools = redact(event.system_prompt), _redact_tools(event)
    surfaces: list[JsonValue] = [name for name, outcome in (("system_prompt", prompt), ("tools", tools))
                                 if outcome.changed]
    flags: JsonObject = {"redacted": True, "redacted_surfaces": surfaces} if surfaces else {}
    if surfaces and (prompt.failed or tools.failed):
        flags["redaction_failed"] = True
    tool_list = tools.value if isinstance(tools.value, list) else None
    record = RequestContextRecord(
        context_sha256=_sha(canonical_json({"system_prompt": prompt.value, "tools": tool_list})),
        system_prompt_sha256=None if prompt.value is None else _sha(prompt.value),
        tools_sha256=None if tool_list is None else _sha(canonical_json(tool_list)),
        system_prompt=prompt.value, tools=tool_list, extra=flags or None)
    entry.update(record.model_dump(include={"context_sha256", "system_prompt_sha256", "tools_sha256"}), **flags)
    return entry, record


def json_safe(value: object) -> JsonValue:
    """A JSON-shaped value; unsupported keys and values become fixed markers, never strings."""
    if value is None or isinstance(value, (str, bool, int)) or (isinstance(value, float) and math.isfinite(value)):
        return value
    if isinstance(value, list):
        return [json_safe(item) for item in value]
    if isinstance(value, dict):
        return {key if isinstance(key, str) else "[UNSUPPORTED_DIAGNOSTIC_KEY]": json_safe(item)
                for key, item in value.items()}
    return "[UNSUPPORTED_DIAGNOSTIC_VALUE]"


def metric_number(value: JsonValue) -> int | float | None:
    return value if isinstance(value, (int, float)) and not isinstance(value, bool) else None


def _extra(metrics: Mapping[str, JsonValue] | None) -> JsonObject:
    extra = (metrics or {}).get("extra")
    return dict(extra) if isinstance(extra, dict) else {}


def step_metrics(values: Mapping[str, float | None], subsets: Mapping[str, int | None] | None = None) -> JsonObject:
    """A step metrics object; absent dimensions are omitted, never zeroed, and observed zero subsets kept."""
    metrics: JsonObject = {"cost_usd" if name == "cost" else f"{name}_tokens": value
                           for name, value in values.items() if value is not None}
    extra: JsonObject = {key: value for key, value in (subsets or {}).items() if value is not None}
    if extra:
        metrics["extra"] = extra
    return metrics


def merge_metrics(existing: JsonObject | None, incoming: JsonObject) -> JsonObject:
    """Sum billed metrics and token subsets (an unobserved side takes the incoming value); carry other extras."""
    def total(left: JsonValue, right: JsonValue) -> JsonValue:
        a, b = metric_number(left), metric_number(right)
        return right if a is None or b is None else a + b

    if existing is None:
        return incoming
    merged = {key: value for key, value in existing.items() if key != "extra"}
    merged.update({key: total(existing.get(key), value) for key, value in incoming.items() if key != "extra"})
    if "extra" in existing or "extra" in incoming:
        left, right = _extra(existing), _extra(incoming)
        merged["extra"] = {**left, **right, **{key: total(left[key], right[key]) for key in SUBSET_BOUNDS
                                               if key in left and key in right}}
    return merged


def fold_subsets(metrics: Mapping[str, JsonValue] | None, subsets: Mapping[str, int | None]) -> JsonObject:
    """Fold total-usage subset residuals: a positive one adds to an observed key, any one fills a missing key."""
    merged, extra = dict(metrics or {}), _extra(metrics)
    if folded := {key: (metric_number(extra.get(key)) or 0) + value for key, value in subsets.items()
                  if value is not None and (key not in extra or value > 0)}:
        merged["extra"] = {**extra, **folded}
    return merged


def place_subsets(residual: JsonObject, subsets: Mapping[str, int | None]) -> tuple[JsonObject, dict[str, int]]:
    """Residual metrics carrying each subset that fits within its bound (reasoning in completion, cache writes
    in prompt), and the positive subsets that do not."""
    fits = {key: value for key, value in subsets.items() if value is not None
            and (bound := metric_number(residual.get(SUBSET_BOUNDS[key]))) is not None and value <= bound}
    return fold_subsets(residual, fits), {key: value for key, value in subsets.items() if value and key not in fits}


def valid_duration_ms(value: object) -> float | None:
    """*value* as finite, non-negative milliseconds within the int64 nanosecond range, else None."""
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    try:
        ms = float(value)
    except OverflowError:
        return None
    return ms if math.isfinite(ms) and 0 <= ms <= (2**63 - 1) / 1_000_000 else None


def valid_ttft_ns(value: object) -> int | None:
    """*value* as bounded, finite, non-negative integer nanoseconds, else ``None``."""
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    if isinstance(value, float) and not math.isfinite(value):
        return None
    if value < 0:
        return None
    ns = round(value) if isinstance(value, float) else value
    return ns if ns <= (2**63) - 1 else None


def step_generation(event: TurnEndEvent) -> JsonObject | None:
    """The turn's redacted ``extra.generation``: native metadata, finite sampling and host defaults."""
    data = json_safe(dict(event.generation or {}))
    assert isinstance(data, dict)
    sampling = data.pop("sampling", None)
    finite: JsonObject = {key: value for key, value in (sampling if isinstance(sampling, dict) else {}).items()
                          if isinstance(value, (bool, int, float))}
    if finite:
        data["sampling"] = finite
    duration_ms = valid_duration_ms(event.duration_ms)
    defaults: JsonObject = {"duration_ns": None if duration_ms is None else round(duration_ms * 1_000_000),
                            "finish_reason": event.finish_reason or None, "response_id": event.message_id or None,
                            "provider_name": event.provider_name or None}
    data.update({key: value for key, value in defaults.items() if value is not None and data.get(key) is None})
    redacted: JsonValue = redact(data).value if data else None
    return redacted if isinstance(redacted, dict) or redacted is None else {"redaction_failed": FAILED}


def with_result(step: JsonObject, result: JsonObject) -> JsonObject:
    observation = step.get("observation")
    results = observation.get("results") if isinstance(observation, dict) else None
    return {**step, "observation": {"results": [*(results if isinstance(results, list) else []), result]}}


def interrupted_result() -> JsonObject:
    """A null source_call_id is not a completed result."""
    return {"content": INCOMPLETE_CALL_CONTENT, "extra": {"is_error": True, "status": "interrupted"}}


@dataclass
class Turn:
    """The open assistant turn; it closes at TurnEnd, Result or invocation end."""

    model_name: str
    text: list[str] = field(default_factory=list)
    thinking: list[str] = field(default_factory=list)
    tool_calls: list[JsonValue] = field(default_factory=list)
    results: list[JsonValue] = field(default_factory=list)
    metrics: JsonObject | None = None
    extra: JsonObject = field(default_factory=dict)

    def step(self, step_id: int, extra: JsonObject) -> JsonObject:
        """The redacted agent step this turn closes into; *extra* carries labels and boundary overrides."""
        message = "".join(self.text)
        reasoning = "\n".join(self.thinking) if self.thinking else None
        active = bool(message or reasoning is not None or self.tool_calls or self.metrics is not None)
        step: JsonObject = {
            "step_id": step_id, "timestamp": clock.now_iso(), "source": "agent", "model_name": self.model_name,
            "message": message, "reasoning_content": reasoning, "tool_calls": list(self.tool_calls) or None,
            "observation": {"results": list(self.results)} if self.results else None,
            "metrics": self.metrics, "llm_call_count": int(active), "extra": {**extra, **copy.deepcopy(self.extra)}}
        return redact_step({key: value for key, value in step.items() if value is not None})


@dataclass
class InFlight:
    """A started tool: its open turn, or the index of the step that turn closed into."""

    turn: Turn | None
    span: object
    started_at: str
    started_ns: int  # monotonic clock at start: the fallback duration
    closed_index: int = -1


def diagnostic_record(event: DiagnosticEvent) -> JsonObject:
    """Redact JSON-safe step diagnostics; any failure yields a fixed marker, never raw event data."""
    try:
        redacted = redact(json_safe({"code": event.code, "message": event.message, "metadata": event.metadata}))
    except RecursionError:
        redacted = RedactOutcome(None, changed=True, failed=True)
    if isinstance(redacted.value, dict):
        return redacted.value
    return {"code": "diagnostic_redaction_failed", "message": "[DIAGNOSTIC_REDACTION_FAILED]", "metadata": {}}


def tool_result(event: ToolResultEvent, *, started_at: str, started_ns: int) -> JsonObject:
    """Outcome metadata, timing and compact details, never call arguments; a valid native ``duration_ms``
    sets ``duration_ns``, else the host's monotonic elapsed time does."""
    duration_ms = valid_duration_ms(event.duration_ms)
    optional: JsonObject = {
        "exit_code": event.exit_code, "status": event.status or None,
        "duration_ms": None if duration_ms is None else event.duration_ms, "started_at": started_at or None,
        "completed_at": event.timestamp or None, "cancelled": event.cancelled or None,
        "truncated": event.truncated or None, "details": json_safe(dict(event.details)) or None}
    extra: JsonObject = {"is_error": event.is_error, "duration_ns": max(0, time.monotonic_ns() - started_ns)
                         if duration_ms is None else round(duration_ms * 1_000_000),
                         **{key: value for key, value in optional.items() if value is not None}}
    return {**({"source_call_id": event.id} if event.id else {}), "content": event.output, "extra": extra}

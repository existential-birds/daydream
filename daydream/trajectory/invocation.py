"""Turn buffers and typed backend-event handlers for one agent invocation.

Steps are plain transcript dictionaries (the evidence ``daydream.transcript.step``
body). The invocation retains only its own steps; the recorder appends them to the
document's evidence journal once the invocation finishes.
"""

from __future__ import annotations

import hashlib
import json
import math
import threading
import time
import weakref
from dataclasses import asdict, dataclass, field
from functools import singledispatchmethod
from typing import TYPE_CHECKING, Any

from daydream import clock, ui
from daydream.backends import (
    AgentEvent,
    DiagnosticEvent,
    RequestEvent,
    ResultEvent,
    TextEvent,
    ThinkingEvent,
    ToolResultEvent,
    ToolStartEvent,
    TurnEndEvent,
    UsageEvent,
)
from daydream.backends.lifecycle import AttemptLifecycle, LifecycleCollector
from daydream.json_utils import canonical_json
from daydream.redaction import redact, redact_value as redact_value
from daydream.trajectory.billing import GENERIC_MODEL_LABELS, UsageLedger
from daydream.trajectory.redactor import (
    merge_step_redaction_extra,
    redact_request_context,
    redact_step,
)
from daydream.trajectory.step_metrics import (
    CostDelta as _CostDelta,
    assemble_step_generation as _assemble_step_generation,
    build_metrics as _metrics,
    build_result as _result,
    fold_cost_into_existing as _fold_cost_into_existing,
    fold_subset_metrics as _fold_subset_metrics,
    merge_metrics as _merge_metrics,
    metrics_extra as _metrics_extra,
    reconcile_subset_delta as _reconcile_subset_delta,
    tool_duration_ns as _tool_duration_ns,
    valid_duration_ms as _valid_duration_ms,
    with_observation_result as _with_observation_result,
)
from daydream.trajectory.types import DaydreamPhase as DaydreamPhase
from daydream.trajectory.view import REQUEST_CONTEXT_EVENT

if TYPE_CHECKING:
    from daydream.trajectory.recorder import EvidenceRecorder
_console = ui.create_console()

Step = dict[str, Any]

_SEEN_CONTEXTS_LOCK = threading.RLock()
_SEEN_CONTEXTS_BY_RECORDER: dict[int, tuple[weakref.ref[Any], set[str]]] = {}


def _is_context_seen(recorder: Any, context_key: str) -> bool:
    with _SEEN_CONTEXTS_LOCK:
        entry = _SEEN_CONTEXTS_BY_RECORDER.get(id(recorder))
        return entry is not None and entry[0]() is recorder and context_key in entry[1]


def _mark_context_seen(recorder: Any, context_key: str) -> bool:
    """Return True once per distinct *context_key* for this *recorder* instance."""
    rec_id = id(recorder)
    with _SEEN_CONTEXTS_LOCK:
        entry = _SEEN_CONTEXTS_BY_RECORDER.get(rec_id)
        if entry is not None and entry[0]() is recorder:
            seen = entry[1]
        else:
            seen = set()

            def _cleanup(dead_ref: weakref.ref[Any]) -> None:
                with _SEEN_CONTEXTS_LOCK:
                    current = _SEEN_CONTEXTS_BY_RECORDER.get(rec_id)
                    if current is not None and current[0] is dead_ref:
                        _SEEN_CONTEXTS_BY_RECORDER.pop(rec_id, None)

            _SEEN_CONTEXTS_BY_RECORDER[rec_id] = (weakref.ref(recorder, _cleanup), seen)
        if context_key in seen:
            return False
        seen.add(context_key)
        return True


# Fixed-ASCII synthetic content for the incomplete-call marker emitted by
# ``Invocation.finish()`` for tool calls still in flight. Never formatted with
# tool data, so it is redaction-stable.
INCOMPLETE_CALL_CONTENT = "[interrupted: call did not complete before invocation ended]"
_UNSUPPORTED_DIAGNOSTIC_KEY = "[UNSUPPORTED_DIAGNOSTIC_KEY]"
_UNSUPPORTED_DIAGNOSTIC_VALUE = "[UNSUPPORTED_DIAGNOSTIC_VALUE]"
_DIAGNOSTIC_REDACTION_FAILED = {
    "code": "diagnostic_redaction_failed",
    "message": "[DIAGNOSTIC_REDACTION_FAILED]",
    "metadata": {},
}


def _diagnostic_json_value(value: Any) -> Any:
    """Return a JSON-shaped diagnostic value without stringifying objects."""
    if value is None or isinstance(value, (str, bool, int)):
        return value
    if isinstance(value, float):
        return value if math.isfinite(value) else _UNSUPPORTED_DIAGNOSTIC_VALUE
    if isinstance(value, list):
        return [_diagnostic_json_value(item) for item in value]
    if isinstance(value, dict):
        normalized: dict[str, Any] = {}
        for key, item in value.items():
            normalized_key = key if isinstance(key, str) else _UNSUPPORTED_DIAGNOSTIC_KEY
            normalized[normalized_key] = _diagnostic_json_value(item)
        return normalized
    return _UNSUPPORTED_DIAGNOSTIC_VALUE


def _normalize_diagnostic_record(event: "DiagnosticEvent") -> dict[str, Any]:
    """Redact JSON-safe step diagnostics; never fall back to raw event data.

    Normalization or redaction failures produce a fixed failure marker."""
    try:
        normalized = _diagnostic_json_value({"code": event.code, "message": event.message, "metadata": event.metadata})
        redacted = redact_value(normalized)
        if not isinstance(redacted, dict):
            raise TypeError("diagnostic redactor returned a non-object")
        json.dumps(redacted, allow_nan=False)
        return redacted
    except Exception:  # noqa: BLE001 - fixed fail-closed boundary, never raw fallback
        return dict(_DIAGNOSTIC_REDACTION_FAILED, metadata={})


def _result_extra(
    event: ToolResultEvent, *, duration_ns: int, started_at: str, completed_at: str,
) -> dict[str, Any]:
    """Project tool outcome metadata, timing, and compact details; never copy result content or call args."""
    duration_ms = _valid_duration_ms(event.duration_ms)
    extra: dict[str, Any] = {
        "is_error": event.is_error,
        "duration_ns": duration_ns,
        **{
            key: value
            for key, value in (
                ("exit_code", event.exit_code),
                ("status", event.status or None),
                ("duration_ms", event.duration_ms if duration_ms is not None else None),
                ("started_at", started_at or None),
                ("completed_at", completed_at or None),
            )
            if value is not None
        },
    }
    if event.cancelled:
        extra["cancelled"] = True
    if event.truncated:
        extra["truncated"] = True
    if event.details:
        extra["details"] = dict(event.details)
    return extra


@dataclass
class Invocation:
    """Buffer one agent conversation and reconcile its billed usage.

    TurnEnd and Result close the active step; finish also closes partial turns.
    Metrics accumulate across turns. Each tool result remains attached to its
    originating step, even if TurnEnd closed that step before the result arrived.
    The in-flight map points to an open buffer or a closed step index. Recorder
    owns step IDs and parent linkage. Each closed step records the boundary that
    closed it (``turn_end``, ``result`` or ``invocation_end``) as
    ``extra.turn_boundary``."""

    recorder: "EvidenceRecorder"
    phase: DaydreamPhase
    invocation_id: str = ""
    steps: list[Step] = field(default_factory=list)
    # Per-invocation timing boundaries set by the invocation scope;
    # surfaced in the document's subtrajectory summaries.
    started_at: str = ""
    ended_at: str = ""
    _open_step_dict: dict[str, Any] | None = None
    _in_flight_tools: dict[str, dict[str, Any]] = field(default_factory=dict)
    _stop_reason: str | None = None
    _error_subtype: str | None = None
    # Per-invocation sum of the turn usage observed so far (issue #747). Total usage
    # reconciles against it (per-dimension take-max delta) instead of trusting
    # collapsed per-message digits or re-accumulating restated totals.
    _metered: UsageLedger = field(default_factory=UsageLedger)
    _metered_reasoning: int = 0
    _metered_cache_write: int = 0
    _saw_metered_reasoning: bool = False
    _saw_metered_cache_write: bool = False
    _backend_lifecycle_snapshot: AttemptLifecycle | None = None
    _backend_lifecycle_collector: LifecycleCollector | None = field(default=None, repr=False)
    _host_dispatch: dict[str, int | str] | None = None
    # The recorded FailureClass of the failed attempt this attempt retries.
    _retry_failure_class: str | None = None
    _request_records: list[tuple[dict[str, Any], tuple[str, dict[str, Any]] | None]] = field(
        default_factory=list
    )
    _metered_message_ids: set[str] = field(default_factory=set)

    def summary(self, *, partial: bool = False) -> dict[str, Any]:
        """Project invocation identity, timing, lifecycle and requests."""
        summary: dict[str, Any] = {
            "trajectory_id": self.recorder.trajectory_id,
            "invocation_id": self.invocation_id,
            "phase": self.phase.value,
            "started_at": self.started_at,
            "ended_at": None if partial else self.ended_at,
            "step_ids": [step["step_id"] for step in self.steps],
        }
        lifecycle = (
            self._backend_lifecycle_collector.snapshot()
            if partial and self._backend_lifecycle_collector is not None
            else self._backend_lifecycle_snapshot
        )
        if lifecycle is not None:
            summary["backend_lifecycle"] = lifecycle.to_dict()
        if self._host_dispatch is not None:
            summary["host_dispatch"] = dict(self._host_dispatch)
        if self._retry_failure_class is not None:
            summary["retry_failure_class"] = self._retry_failure_class
        if self._request_records:
            summary["requests"] = redact_value([entry for entry, _ in self._request_records])
        return summary

    def record_host_dispatch(self, dispatch: dict[str, int | str]) -> None:
        """Retain the host's dispatch measurement for this attempt."""
        self._host_dispatch = dispatch

    def record_retry(self, failure_class: str) -> None:
        """Retain the bounded failure class that admitted this retried attempt."""
        self._retry_failure_class = failure_class

    def observe_backend_lifecycle(self, collector: LifecycleCollector) -> None:
        """Bind only this host-owned attempt for immutable in-flight lifecycle observations."""
        self._backend_lifecycle_collector = collector

    def record_backend_lifecycle(self, snapshot: AttemptLifecycle) -> None:
        """Retain finalized attempt observations."""
        self._backend_lifecycle_snapshot = snapshot
        self._backend_lifecycle_collector = None

    def observe_user_step(self, prompt: str) -> None:
        """Append an initial user step without agent-only fields."""
        try:
            self._close_open_step("invocation_end")
            user_step: Step = {
                "step_id": self.recorder._next_step_id(),
                "timestamp": clock.now_iso(),
                "source": "user",
                "message": prompt,
                "extra": {
                    "daydream_phase": self.phase.value,
                    "daydream_run_flow": self.recorder.run_flow.value,
                },
            }
            self.steps.append(redact_step(user_step))
        except Exception as exc:  # noqa: BLE001 - recording must never crash a run (Architecture Q7)
            ui.print_warning(_console, f"Evidence recording: {type(exc).__name__}: {exc}")

    def mark_aborted(self, reason: str) -> None:
        """Stamp stop_reason on the closing step and mark the document ancestry partial.

        Open a step even before the first event so finish() can persist the reason."""
        self._stop_reason = reason
        self._ensure_open_step()
        recorder: EvidenceRecorder | None = self.recorder
        while recorder is not None:
            recorder._aborted = True
            recorder = recorder.parent

    def mark_errored(self, subtype: str) -> None:
        """Stamp error/error_subtype in the closing step's extra fields.

        Open a step even before the first event so finish() can persist the failure."""
        self._error_subtype = subtype
        self._ensure_open_step()

    def observe(self, event: "AgentEvent") -> None:
        """Record one backend event; recording failures must not interrupt agent work.

        The local catch does not suppress failures in the caller's event loop."""
        try:
            self._dispatch(event)
        except Exception as exc:  # noqa: BLE001 - recording must never crash a run (Architecture Q7)
            ui.print_warning(_console, f"Evidence recording: {type(exc).__name__}: {exc}")

    def _reconcile_total(self, event: UsageEvent) -> _CostDelta:
        """Compute the per-dimension residual against the invocation's summed turn usage."""
        metered, usage = self._metered, event.usage
        return _CostDelta(
            prompt=max(0, (usage.input_tokens or 0) - (metered.prompt or 0)),
            completion=max(0, (usage.output_tokens or 0) - (metered.completion or 0)),
            cached=max(0, (usage.cached_tokens or 0) - (metered.cached or 0)),
            cost=max(0.0, (event.cost_usd or 0.0) - (metered.cost or 0.0)),
            reasoning=_reconcile_subset_delta(
                usage.reasoning_tokens, metered=self._metered_reasoning, saw_metered=self._saw_metered_reasoning,
            ),
            cache_write=_reconcile_subset_delta(
                usage.cache_creation_tokens,
                metered=self._metered_cache_write,
                saw_metered=self._saw_metered_cache_write,
            ),
        )

    def _fold_subset_into_closed_last_step(self, subset: _CostDelta, *, mint_if_missing: bool) -> None:
        """Fold positive subset residuals into the last closed agent step (or mint one if none exists)."""
        for idx in range(len(self.steps) - 1, -1, -1):
            step = self.steps[idx]
            if step["source"] == "agent" and step.get("llm_call_count") != 0:
                self.steps[idx] = {**step, "metrics": _fold_subset_metrics(step.get("metrics"), subset)}
                return
        if mint_if_missing:
            self._ensure_open_step()["_metrics"] = _fold_subset_metrics(None, subset)

    def _fold_total(self, event: UsageEvent) -> None:
        """Add only positive total-usage residuals to step metrics and the document ledger."""
        delta, usage = self._reconcile_total(event), event.usage
        existing = self._open_step_dict["_metrics"] if self._open_step_dict is not None else None
        if existing is not None:
            assert self._open_step_dict is not None
            self._open_step_dict["_metrics"] = _fold_cost_into_existing(existing, delta, cost_usd=event.cost_usd)
        elif delta.nonzero:
            residual = delta.residual_metrics(cost_usd=event.cost_usd, include_reasoning=True, include_cache_write=True)
            self._ensure_open_step()["_metrics"] = residual
            if (unplaced := delta.unplaced_subset_delta(placed=residual)) is not None:
                self._fold_subset_into_closed_last_step(unplaced, mint_if_missing=False)
        elif delta.subset_nonzero:
            self._fold_subset_into_closed_last_step(delta, mint_if_missing=True)
        # A delta-0 restatement with no metrics-bearing step mints no phantom step.
        self._upgrade_recorded_model(event.model_name)
        # Per-dimension take-max within the invocation, summed across invocations.
        self.recorder.usage.charge(
            phase=self.phase.value,
            prompt_tokens=None if usage.input_tokens is None else delta.prompt,
            completion_tokens=None if usage.output_tokens is None else delta.completion,
            cached_tokens=None if usage.cached_tokens is None else delta.cached,
            cost_usd=None if event.cost_usd is None else delta.cost,
        )

    def _upgrade_recorded_model(self, model_name: str | None) -> None:
        """Label the open step and rewrite generic or replaced labels on already-appended steps."""
        if not model_name:
            return
        if self._open_step_dict is not None:
            self._open_step_dict["_model_name"] = model_name
        replaced = self.recorder._upgrade_model_name(model_name)
        for index, step in enumerate(self.steps):
            current = step.get("model_name") or ""
            if step["source"] == "agent" and (
                current in GENERIC_MODEL_LABELS or (replaced is not None and current == replaced)
            ):
                self.steps[index] = {**step, "model_name": model_name}

    def _repeated_message(self, event: UsageEvent) -> bool:
        """Claude repeats one provider message's usage on each of its content-block messages."""
        if not event.message_id:
            return False
        if event.message_id in self._metered_message_ids:
            if event.model_name and self._open_step_dict is not None:
                self._open_step_dict["_model_name"] = event.model_name
            return True
        self._metered_message_ids.add(event.message_id)
        return False

    @singledispatchmethod
    def _dispatch(self, event: object) -> None:
        """Ignore metadata events without a recording action."""

    @_dispatch.register
    def _observe_diagnostic(self, event: DiagnosticEvent) -> None:
        record = _normalize_diagnostic_record(event)
        self._ensure_open_step()["_backend_diagnostics"].append(record)
        if event.code == "pi_compaction":
            metadata = record["metadata"] if isinstance(record.get("metadata"), dict) else {}
            self.recorder.emit_phase_event(
                self.phase, "compaction", {**metadata, "invocation_id": self.invocation_id},
            )

    @_dispatch.register
    def _observe_text(self, event: TextEvent) -> None:
        self._ensure_open_step()["_text_chunks"].append(event.text)

    @_dispatch.register
    def _observe_thinking(self, event: ThinkingEvent) -> None:
        self._ensure_open_step()["_thinking_chunks"].append(event.text)

    @_dispatch.register
    def _observe_tool_start(self, event: ToolStartEvent) -> None:
        step = self._ensure_open_step()
        step["_tool_calls"].append({"tool_call_id": event.id, "function_name": event.name,
                                    "arguments": event.input or {}})
        # Results stay attached to their originating step, even after it closes.
        self._in_flight_tools[event.id] = {
            "open_dict": step, "closed_index": None,
            "started_at": event.timestamp, "started_mono_ns": time.monotonic_ns(),
        }

    @_dispatch.register
    def _observe_tool_result(self, event: ToolResultEvent) -> None:
        host = self._in_flight_tools.pop(event.id, None)
        if host is None:
            # Preserve unmatched evidence without emitting an invalid source_call_id.
            self._ensure_open_step()["_unmatched_tool_results"].append(event.id)
            return
        duration_ns = _tool_duration_ns(
            event.duration_ms, started_mono_ns=host["started_mono_ns"], now_mono_ns=time.monotonic_ns(),
        )
        result = _result(
            source_call_id=event.id,
            content=event.output,
            extra=_result_extra(
                event, duration_ns=duration_ns, started_at=host["started_at"], completed_at=event.timestamp,
            ),
        )
        if host["open_dict"] is not None:
            host["open_dict"]["_observation_results"].append(result)
        else:
            index = host["closed_index"]
            redacted = redact(result)
            updated_step = _with_observation_result(self.steps[index], redacted.value)
            if redacted.changed:
                updated_step = {
                    **updated_step,
                    "extra": merge_step_redaction_extra(
                        updated_step.get("extra"), surfaces={"observation"}, failed=redacted.failed
                    ),
                }
            self.steps[index] = updated_step

    def flush_request_contexts(self, *, blocking: bool = True) -> bool:
        """Persist deduplicated pending request contexts before finish or partial snapshot."""
        for index, (entry, pending) in enumerate(self._request_records):
            if pending is None:
                continue
            context_key, body = pending
            if not _is_context_seen(self.recorder, context_key):
                attrs = {"daydream.trajectory.id": self.recorder.trajectory_id,
                         "daydream.invocation.id": self.invocation_id,
                         "daydream.request.context_sha256": body["context_sha256"]}
                recorded = self.recorder._record(REQUEST_CONTEXT_EVENT, body, attrs, blocking=blocking)
                if not recorded and not blocking:
                    return False
                _mark_context_seen(self.recorder, context_key)
            self._request_records[index] = (entry, None)
        return True

    @_dispatch.register
    def _observe_request(self, event: RequestEvent) -> None:
        # request_entry keeps metadata/digests; pending_context holds redacted prompt/tools until flush.
        controls = asdict(event.controls)
        request_entry: dict[str, Any] = {
            "backend": controls.pop("backend"), "model": event.model_name, "provider": event.provider_name,
            "reasoning_effort": event.reasoning_effort, "controls": controls,
        }
        pending_context: tuple[str, dict[str, Any]] | None = None
        if event.system_prompt is not None or event.tools is not None:
            redacted = redact_request_context(event.system_prompt, event.tools)
            prompt_sha = (hashlib.sha256(redacted.system_prompt.encode("utf-8")).hexdigest()
                          if redacted.system_prompt is not None else None)
            tools_sha = (hashlib.sha256(canonical_json(redacted.tools).encode("utf-8")).hexdigest()
                         if redacted.tools is not None else None)
            ctx_sha = hashlib.sha256(canonical_json(
                {"system_prompt": redacted.system_prompt, "tools": redacted.tools}
            ).encode("utf-8")).hexdigest()
            request_entry.update(context_sha256=ctx_sha, system_prompt_sha256=prompt_sha, tools_sha256=tools_sha)
            body: dict[str, Any] = {"context_sha256": ctx_sha, "system_prompt_sha256": prompt_sha,
                                    "tools_sha256": tools_sha, "system_prompt": redacted.system_prompt,
                                    "tools": redacted.tools}
            if redacted.redacted:
                flags: dict[str, Any] = {"redacted": True, "redacted_surfaces": list(redacted.redacted_surfaces)}
                if redacted.redaction_failed:
                    flags["redaction_failed"] = True
                request_entry.update(flags)
                body["extra"] = dict(flags)
            surfaces_key = ",".join(redacted.redacted_surfaces)
            key = f"{ctx_sha}:{int(redacted.redacted)}:{surfaces_key}:{int(redacted.redaction_failed)}"
            pending_context = (key, body)
        self._request_records.append((request_entry, pending_context))

    @_dispatch.register
    def _observe_metrics(self, event: UsageEvent) -> None:
        if event.scope == "total":
            self._fold_total(event)
        else:
            self._observe_turn_usage(event)

    def _charge_metered(self, event: UsageEvent) -> None:
        """Record per-turn usage in both the invocation reconciliation ledger and document ledger."""
        usage = event.usage
        if usage.reasoning_tokens is not None:
            self._metered_reasoning += usage.reasoning_tokens
            self._saw_metered_reasoning = True
        if usage.cache_creation_tokens is not None:
            self._metered_cache_write += usage.cache_creation_tokens
            self._saw_metered_cache_write = True
        for ledger in (self._metered, self.recorder.usage):
            ledger.charge(phase=self.phase.value, prompt_tokens=usage.input_tokens,
                          completion_tokens=usage.output_tokens, cached_tokens=usage.cached_tokens,
                          cost_usd=event.cost_usd)

    def _observe_turn_usage(self, event: UsageEvent) -> None:
        if self._repeated_message(event):
            return
        target = self._open_step_dict
        if target is None and not self.steps:
            target = self._ensure_open_step()
        # Cache and reasoning tokens are subsets of input/output, never additive.
        usage = event.usage
        incoming = _metrics(
            prompt_tokens=usage.input_tokens, completion_tokens=usage.output_tokens,
            cached_tokens=usage.cached_tokens, cost_usd=event.cost_usd,
            extra=_metrics_extra(
                reasoning_tokens=usage.reasoning_tokens, cache_write_tokens=usage.cache_creation_tokens,
            ),
        )
        if target is not None:
            prior = target["_metrics"]
            target["_metrics"] = incoming if prior is None else _merge_metrics(prior, incoming)
        else:
            # Codex usage may follow TurnEnd: amend that step, without inventing one.
            self._fold_metrics_into_closed_last_step(event, incoming)
        self._upgrade_recorded_model(event.model_name)
        self._charge_metered(event)

    @_dispatch.register
    def _observe_result(self, event: ResultEvent) -> None:
        self._upgrade_recorded_model(event.model_name)
        self._close_open_step("result")

    @_dispatch.register
    def _observe_turn_end(self, event: TurnEndEvent) -> None:
        if self._open_step_dict is not None:
            if (valid_ms := _valid_duration_ms(event.duration_ms)) is not None:
                self._open_step_dict["_duration_ms"] = valid_ms
            generation = _assemble_step_generation(
                event.generation,
                message_id=event.message_id,
                finish_reason=event.finish_reason,
                provider_name=event.provider_name,
                duration_ms=event.duration_ms,
            )
            if generation is not None:
                self._open_step_dict["_generation"] = generation
        self._close_open_step("turn_end")

    def _ensure_open_step(self) -> dict[str, Any]:
        """Return the active turn buffer, opening it on the first event."""
        if self._open_step_dict is None:
            self._open_step_dict = {
                "_text_chunks": [], "_thinking_chunks": [], "_tool_calls": [], "_observation_results": [],
                "_metrics": None, "_model_name": self.recorder.agent_model_name,
                "_unmatched_tool_results": [], "_backend_diagnostics": [], "_generation": None,
            }
        return self._open_step_dict

    def _materialize_agent_step(self, d: dict[str, Any], *, step_id: int, extra_overrides: dict[str, Any]) -> Step:
        """Materialize the open-step dict *d* into a redacted agent step."""
        extra: dict[str, Any] = {
            "daydream_phase": self.phase.value,
            "daydream_run_flow": self.recorder.run_flow.value,
            **extra_overrides,
        }
        if d["_backend_diagnostics"]:
            extra["backend_diagnostics"] = list(d["_backend_diagnostics"])
        if d.get("_duration_ms") is not None:
            extra["generation_duration_ms"] = d["_duration_ms"]
        if d.get("_generation") is not None:
            extra["generation"] = dict(d["_generation"])
        message = "".join(d["_text_chunks"])
        reasoning = "\n".join(d["_thinking_chunks"]) if d["_thinking_chunks"] else None
        has_llm_activity = bool(message or reasoning is not None or d["_tool_calls"] or d["_metrics"] is not None)
        step: Step = {
            "step_id": step_id,
            "timestamp": clock.now_iso(),
            "source": "agent",
            "model_name": d["_model_name"],
            "message": message,
            "reasoning_content": reasoning,
            "tool_calls": [dict(call) for call in d["_tool_calls"]] or None,
            "observation": {"results": list(d["_observation_results"])} if d["_observation_results"] else None,
            "metrics": d["_metrics"],
            "llm_call_count": 1 if has_llm_activity else 0,
            "extra": extra,
        }
        return redact_step({key: value for key, value in step.items() if value is not None})

    def _close_open_step(self, boundary: str) -> None:
        """Redact and append the open step; repeated flushes are harmless.

        Retarget in-flight tools to the closed step index so late results keep their
        original turn. Called at TurnEnd, Result, and final invocation flush."""
        if self._open_step_dict is None:
            return
        d = self._open_step_dict
        self._open_step_dict = None

        extra_overrides: dict[str, Any] = {"turn_boundary": boundary}
        if d["_unmatched_tool_results"]:
            extra_overrides["unmatched_tool_results"] = list(d["_unmatched_tool_results"])
        if self._stop_reason is not None:
            extra_overrides["stop_reason"] = self._stop_reason
        if self._error_subtype is not None:
            extra_overrides["error"] = True
            extra_overrides["error_subtype"] = self._error_subtype

        self.steps.append(
            self._materialize_agent_step(d, step_id=self.recorder._next_step_id(), extra_overrides=extra_overrides)
        )
        closed_index = len(self.steps) - 1
        # A delayed ToolResultEvent finds its closed host through closed_index.
        for entry in self._in_flight_tools.values():
            if entry["open_dict"] is d:
                entry["open_dict"] = None
                entry["closed_index"] = closed_index

    def _fold_metrics_into_closed_last_step(self, event: Any, incoming: dict[str, Any]) -> None:
        """Add late terminal usage to the most recent closed agent step.

        Codex usage arrives after TurnEnd. Folding preserves backend step-shape parity
        and the equality between summed step usage and final usage."""
        for idx in range(len(self.steps) - 1, -1, -1):
            step = self.steps[idx]
            if step["source"] != "agent" or step.get("llm_call_count") == 0:
                continue
            metrics = incoming if step.get("metrics") is None else _merge_metrics(step["metrics"], incoming)
            updated = {**step, "metrics": metrics}
            if event.model_name:
                updated["model_name"] = event.model_name
            self.steps[idx] = updated
            return
        # Every recorded step is non-agent: mint a metrics-bearing agent step so summed
        # step usage still equals the final total instead of dropping it (#747).
        self._ensure_open_step()
        assert self._open_step_dict is not None
        self._open_step_dict["_metrics"] = incoming
        if event.model_name:
            self._open_step_dict["_model_name"] = event.model_name

    def snapshot_steps(self, *, snapshot_step_id: int | None = None) -> list[Step]:
        """Materialize flushed and open steps without changing either buffer.

        The caller supplies a unique snapshot_step_id. In-flight calls get the same
        interrupted markers as finish(), while remaining available for later events."""
        in_flight = list(self._in_flight_tools.values())
        if self._open_step_dict is None:
            steps = list(self.steps)
        else:
            d = self._open_step_dict
            extra_overrides: dict[str, Any] = {"partial_step": True}
            if d["_unmatched_tool_results"]:
                extra_overrides["unmatched_tool_results"] = list(d["_unmatched_tool_results"])
            step_id = snapshot_step_id if snapshot_step_id is not None else self.recorder._step_id_counter + 1
            steps = [*self.steps, self._materialize_agent_step(d, step_id=step_id, extra_overrides=extra_overrides)]
        # Markers land per host step in the same LIFO order finish()'s popitem loop uses.
        for host in reversed(in_flight):
            if host["closed_index"] is not None:
                steps[host["closed_index"]] = _with_observation_result(
                    steps[host["closed_index"]], self._interrupted_marker()
                )
            elif self._open_step_dict is not None and host["open_dict"] is self._open_step_dict:
                steps[-1] = _with_observation_result(steps[-1], self._interrupted_marker())
        return steps

    @staticmethod
    def _interrupted_marker() -> dict[str, Any]:
        """Fixed-ASCII interruption marker; a null source_call_id is not a completed result."""
        return _result(source_call_id=None, content=INCOMPLETE_CALL_CONTENT,
                       extra={"is_error": True, "status": "interrupted"})

    def _emit_incomplete_call_markers(self) -> None:
        """Mark remaining calls interrupted on their closed host steps (idempotent)."""
        while self._in_flight_tools:
            _, host = self._in_flight_tools.popitem()
            index = host["closed_index"]
            self.steps[index] = _with_observation_result(self.steps[index], self._interrupted_marker())

    def finish(self) -> None:
        """Close partial steps, mark unfinished calls interrupted, and flush."""
        self.flush_request_contexts()
        self._close_open_step("invocation_end")
        self._emit_incomplete_call_markers()
        self.recorder._extend_steps(self.steps)

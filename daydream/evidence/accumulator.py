"""The one reducer of an attempt's backend events: redacted transcript steps, usage and tool pairing.

:class:`AttemptAccumulator` owns the turn buffer, the attempt's :class:`UsageLedger` and the
in-flight tool map. It charges the recorder's document ledger with exactly what it charges
its own, and forwards reduced facts to a :class:`TraceSink`, so evidence steps and attempt
spans agree by construction. Recording failures never interrupt agent work.
"""

from __future__ import annotations

import copy
import time
from contextlib import asynccontextmanager, suppress
from typing import TYPE_CHECKING, Literal

import anyio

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
from daydream.backends.driver import StagedRequestEvent
from daydream.evidence.models import (
    GENERIC_MODEL_LABELS,
    Compaction,
    CompactionMetadata,
    JsonObject,
    RequestContextRecord,
    TraceSink,
    UsageLedger,
)
from daydream.evidence.steps import (
    InFlight,
    Turn,
    diagnostic_record,
    fold_subsets,
    interrupted_result,
    merge_metrics,
    merge_step_redaction,
    place_subsets,
    redact_step,
    request_context,
    step_generation,
    step_metrics,
    tool_result,
    valid_duration_ms,
    valid_ttft_ns,
    with_result,
)
from daydream.json_utils import nonneg_int
from daydream.redaction import redact

if TYPE_CHECKING:
    from collections.abc import AsyncIterator, Callable

    from pydantic import JsonValue

    from daydream.backends.driver import LifecycleCollector
    from daydream.evidence.models import DaydreamPhase
    from daydream.evidence.recorder import EvidenceRecorder
    from daydream.review_budget import AttemptLifecycle

_console = ui.create_console()
_BILLED = ("prompt", "completion", "cached", "cost")
_USAGE = (("prompt", "input_tokens"), ("completion", "output_tokens"), ("cached", "cached_tokens"),
          ("reasoning", "reasoning_tokens"), ("cache_creation", "cache_creation_tokens"))


_TRUE_TOKENS = frozenset({"true", "1", "yes", "on", "t"})
_FALSE_TOKENS = frozenset({"false", "0", "no", "off", "f"})


def _compaction_flag(value: object) -> bool | str | None:
    if isinstance(value, bool):
        return value
    if isinstance(value, str):
        lowered = value.strip().lower()
        if lowered in _TRUE_TOKENS:
            return True
        if lowered in _FALSE_TOKENS:
            return False
        return value if lowered else None
    return None


_KNOWN_COMPACTION_KEYS = frozenset({
    "invocation_id", "phase", "reason", "aborted", "willRetry", "tokensBefore", "estimatedTokensAfter",
})


def _compaction_metadata(raw: object, invocation_id: str) -> CompactionMetadata:
    data = raw if isinstance(raw, dict) else {}
    phase = data.get("phase")
    phase_label: Literal["start", "end"] | None = "start" if phase == "start" else "end" if phase == "end" else None
    raw_reason = data.get("reason")
    reason: str | bool | None = raw_reason if isinstance(raw_reason, (str, bool)) else None
    extras = {k: v for k, v in data.items() if isinstance(k, str) and k not in _KNOWN_COMPACTION_KEYS}
    return CompactionMetadata.model_validate({
        **extras,
        "invocation_id": invocation_id,
        "phase": phase_label,
        "reason": reason,
        "aborted": _compaction_flag(data.get("aborted")),
        "willRetry": _compaction_flag(data.get("willRetry")),
        "tokensBefore": nonneg_int(data.get("tokensBefore")),
        "estimatedTokensAfter": nonneg_int(data.get("estimatedTokensAfter")),
    })


class AttemptAccumulator:
    """Reduce one attempt's events into redacted steps, billed usage and tool pairing.

    TurnEnd and Result close the open turn; finish also closes a partial one. Each tool result
    stays attached to its originating step, even after that step closed. Usage repeated under one
    message id counts once; a total raises but never lowers the summed turn usage (a per-dimension
    residual). The recorder, when present, owns step ids, the document ledger and its records."""

    def __init__(self, recorder: EvidenceRecorder | None, phase: DaydreamPhase, sink: TraceSink,
                 invocation_id: str = "") -> None:
        self.recorder, self.phase, self.sink, self.invocation_id = recorder, phase, sink, invocation_id
        self.steps: list[JsonObject] = []
        self.usage = UsageLedger()
        self.started_at, self.ended_at = clock.now_iso(), ""
        self.stop_reason: str | None = None
        self.error_subtype: str | None = None
        self.request: RequestEvent | None = None
        self.result: ResultEvent | None = None
        self.total: UsageEvent | None = None
        self.message_usage: list[UsageEvent] = []
        self.turn_durations_ms: list[float] = []
        self.ttft_ns: list[int] = []
        self.generation: JsonObject = {}
        self.models: list[str] = []
        self.providers: list[str] = []
        self.finish_reason: str | None = None
        self._turn: Turn | None = None
        self._in_flight: dict[str, InFlight] = {}
        self._requests: list[tuple[JsonObject, RequestContextRecord | None]] = []
        self._metered: set[str] = set()
        self._step_ids = 0
        self._collector: LifecycleCollector | None = None
        self._lifecycle: AttemptLifecycle | None = None
        self._summary: JsonObject = {}

    @property
    def open_turns(self) -> int:
        """1 while a turn is open: a signal snapshot materializes it under the next step id."""
        return int(self._turn is not None)

    def record_host_dispatch(self, dispatch: dict[str, int | str]) -> None:
        self._summary["host_dispatch"] = dict(dispatch)
        self.sink.attributes("daydream.host_dispatch", {k: v for k, v in dispatch.items() if k != "attempt"})

    def record_retry(self, failure_class: str) -> None:
        """Retain the bounded failure class that admitted this retried attempt."""
        self._summary["retry_failure_class"] = failure_class

    def observe_backend_lifecycle(self, collector: LifecycleCollector) -> None:
        """Bind the live collector so a signal snapshot reads in-flight lifecycle observations."""
        self._collector = collector

    def record_backend_lifecycle(self, snapshot: AttemptLifecycle) -> None:
        self._lifecycle, self._collector = snapshot, None
        self.sink.attributes("daydream.backend_lifecycle", snapshot.to_dict())

    def observe_user_step(self, prompt: str) -> None:
        """Append the initial user step."""
        self._guard(self._user_step, prompt)

    def _user_step(self, prompt: str) -> None:
        self._close("invocation_end")
        self.steps.append(redact_step({"step_id": self._next_step_id(), "timestamp": clock.now_iso(),
                                       "source": "user", "message": prompt, "extra": self._labels()}))

    def abort(self, reason: str) -> None:
        """The host stopped this attempt: mark its span and its closing step."""
        self.sink.abort(reason)
        self.mark_aborted(reason)

    def mark_aborted(self, reason: str) -> None:
        """Stamp stop_reason on the closing step and mark the document ancestry partial."""
        self.stop_reason = reason
        self._open()
        recorder = self.recorder
        while recorder is not None:
            recorder.aborted, recorder = True, recorder.parent

    def mark_errored(self, subtype: str) -> None:
        self.error_subtype = subtype
        self._open()

    def observe(self, event: AgentEvent) -> None:
        """Reduce one backend event; recording failures warn and never interrupt the attempt."""
        self._guard(self._observe, event)

    def _guard[E](self, handler: Callable[[E], None], event: E) -> None:
        try:
            handler(event)
        except Exception as exc:  # noqa: BLE001 - recording must never crash a run
            ui.print_warning(_console, f"Evidence recording: {type(exc).__name__}: {exc}")

    def _observe(self, event: AgentEvent) -> None:
        model = None if isinstance(event, RequestEvent) else getattr(event, "model_name", None)
        for value, seen in ((model, self.models), (getattr(event, "provider_name", None), self.providers)):
            if value is not None and value not in seen:
                seen.append(value)
        self.finish_reason = getattr(event, "finish_reason", None) or self.finish_reason
        match event:
            case TextEvent(text=text):
                self._open().text.append(text)
            case ThinkingEvent(text=text):
                self._open().thinking.append(text)
            case DiagnosticEvent():
                self._diagnostic(event)
            case RequestEvent():
                context = request_context(event)
                if isinstance(self.request, StagedRequestEvent) and self.request.provisional:
                    self._requests.pop()
                self.request = event
                self._requests.append(context)
                self.sink.request(event)
            case _:
                self._observe_turn(event)

    def _observe_turn(self, event: AgentEvent) -> None:
        match event:
            case UsageEvent(scope="total"):
                self._total(event)
            case UsageEvent():
                self._turn_usage(event)
            case TurnEndEvent():
                self._turn_end(event)
            case ResultEvent():
                self.result = event
                self._note_model(event.model_name)
                self._close("result")
            case ToolStartEvent():
                self._tool_start(event)
            case ToolResultEvent():
                self._tool_result(event)
            case _:
                pass

    def _turn_end(self, event: TurnEndEvent) -> None:
        if (duration_ms := valid_duration_ms(event.duration_ms)) is not None:
            self.turn_durations_ms.append(duration_ms)
        if isinstance(event.generation, dict) and (ttft_ns := valid_ttft_ns(
                event.generation.get("ttft_ns"))) is not None:
            self.ttft_ns.append(ttft_ns)
        generation = step_generation(event)
        if generation is not None:
            self.generation.update({key: value for key, value in generation.items() if value is not None})
        if self._turn is not None:
            self._turn.extra.update({"generation_duration_ms": duration_ms, "generation": generation})
            self._turn.extra = {key: value for key, value in self._turn.extra.items() if value is not None}
        self._close("turn_end")

    def _diagnostic(self, event: DiagnosticEvent) -> None:
        record = diagnostic_record(event)
        diagnostics = self._open().extra.setdefault("backend_diagnostics", [])
        assert isinstance(diagnostics, list)
        diagnostics.append(record)
        self.sink.diagnostic(event)
        if event.code == "pi_compaction" and self.recorder is not None:
            # The host's invocation identity wins over the diagnostic's.
            self.recorder.emit_phase_event(Compaction(
                phase=self.phase, scope_id=self.recorder.next_id("event"),
                metadata=_compaction_metadata(record.get("metadata"), self.invocation_id)))

    def _tool_start(self, event: ToolStartEvent) -> None:
        turn = self._open()
        turn.tool_calls.append({"tool_call_id": event.id, "function_name": event.name, "arguments": event.input or {}})
        if (previous := self._in_flight.get(event.id)) is not None:
            self.sink.tool_finished(previous.span, None, "interrupted")
        self._in_flight[event.id] = InFlight(turn, self.sink.tool_started(event), event.timestamp,
                                              time.monotonic_ns())

    def _tool_result(self, event: ToolResultEvent) -> None:
        host = self._in_flight.pop(event.id, None)
        if host is None:  # preserve unmatched evidence without emitting an invalid source_call_id
            unmatched = self._open().extra.setdefault("unmatched_tool_results", [])
            assert isinstance(unmatched, list)
            unmatched.append(event.id)
            return
        self.sink.tool_finished(host.span, event,
                                "cancelled" if event.cancelled else "error" if event.is_error else "success")
        result = tool_result(event, started_at=host.started_at, started_ns=host.started_ns)
        if host.turn is not None:
            host.turn.results.append(result)
            return
        redacted = redact(result)
        step = with_result(self.steps[host.closed_index], redacted.value)
        if redacted.changed:
            step["extra"] = merge_step_redaction(step.get("extra"), {"observation"}, failed=redacted.failed)
        self.steps[host.closed_index] = step

    def _charge(self, values: dict[str, float | None], *, cost_source: str | None = None) -> None:
        """Charge this attempt and its document identically, retaining observed cost provenance."""
        for ledger in (self.usage, *(() if self.recorder is None else (self.recorder.usage,))):
            ledger.charge(self.phase.value, cost_source=cost_source, **values)

    def _turn_usage(self, event: UsageEvent) -> None:
        if event.message_id and event.message_id in self._metered:
            # Claude repeats one provider message's usage on each of its content-block messages.
            if event.model_name and self._turn is not None:
                self._turn.model_name = event.model_name
            return
        self._metered.add(event.message_id)
        self.message_usage.append(event)
        values = {name: getattr(event.usage, key) for name, key in _USAGE} | {"cost": event.cost_usd}
        incoming = step_metrics({key: values[key] for key in _BILLED}, {
            "reasoning_tokens": event.usage.reasoning_tokens, "cache_write_tokens": event.usage.cache_creation_tokens})
        if self._turn is not None or not self.steps:
            self._open().metrics = merge_metrics(self._open().metrics, incoming)
        else:
            self._fold_into_last_step(lambda metrics: merge_metrics(metrics, incoming), event.model_name)
        self._note_model(event.model_name)
        self._charge(values, cost_source=event.cost_source)

    def _total(self, event: UsageEvent) -> None:
        """Charge the positive residual of the total over this attempt's charges; unknown dimensions stay absent.

        A subset's whole total counts until a turn metered it; afterwards only a positive excess does."""
        self.total = event
        observed = {name: getattr(event.usage, key) for name, key in _USAGE} | {"cost": event.cost_usd}
        residual = {name: None if value is None else max(0, value - (getattr(self.usage, name) or 0))
                    for name, value in observed.items()}
        counted = {key: observed[name] if getattr(self.usage, name) is None else residual[name] or None
                   for key, name in (("reasoning_tokens", "reasoning"), ("cache_write_tokens", "cache_creation"))}
        subsets = {key: None if value is None else int(value) for key, value in counted.items()}
        self._place_total(event, {key: residual[key] for key in _BILLED}, subsets)
        self._note_model(event.model_name)
        self._charge(residual, cost_source=event.cost_source)

    def _place_total(self, event: UsageEvent, billed: dict[str, float | None], subsets: dict[str, int | None]) -> None:
        """Put a total's billed residual and token subsets on the open turn, a minted turn or the last step."""
        delta, turn = step_metrics(billed), self._turn
        if turn is not None and turn.metrics is not None:
            metrics = merge_metrics(turn.metrics, delta) if any(billed.values()) else dict(turn.metrics)
            if metrics.get("cost_usd") is None and event.cost_usd is not None:
                metrics["cost_usd"] = event.cost_usd
            turn.metrics = fold_subsets(metrics, subsets)
        elif any(billed.values()):
            # No metrics-bearing turn is open: mint one holding the residual and the subsets that fit within it.
            self._open().metrics, unplaced = place_subsets(delta, subsets)
            if unplaced:
                self._fold_into_last_step(lambda metrics: fold_subsets(metrics, unplaced), mint=False)
        elif positive := {key: value for key, value in subsets.items() if value}:
            self._fold_into_last_step(lambda metrics: fold_subsets(metrics, positive))

    def _fold_into_last_step(self, amend: Callable[[JsonObject | None], JsonObject],
                             model_name: str | None = None, *, mint: bool = True) -> None:
        """Amend the last closed agent step's metrics (Codex usage follows TurnEnd), or mint a turn when none exists."""
        index = next((index for index in range(len(self.steps) - 1, -1, -1) if self.steps[index]["source"] == "agent"
                      and self.steps[index].get("llm_call_count") != 0), None)
        if index is not None:
            step, metrics = self.steps[index], self.steps[index].get("metrics")
            self.steps[index] = {**step, "metrics": amend(metrics if isinstance(metrics, dict) else None),
                                 **({"model_name": model_name} if model_name else {})}
        elif mint:
            turn = self._open()
            turn.metrics, turn.model_name = amend(None), model_name or turn.model_name

    def _note_model(self, model_name: str | None) -> None:
        """Label the open turn and relabel appended agent steps still carrying a generic or replaced label."""
        if not model_name:
            return
        if self._turn is not None:
            self._turn.model_name = model_name
        stale = {*GENERIC_MODEL_LABELS, None if self.recorder is None else self.recorder.upgrade_model_name(model_name)}
        self.steps = [{**step, "model_name": model_name} if step["source"] == "agent"
                      and (step.get("model_name") or "") in stale else step for step in self.steps]

    def _next_step_id(self) -> int:
        if self.recorder is not None:
            return self.recorder.next_step_id()
        self._step_ids += 1
        return self._step_ids

    def _labels(self) -> JsonObject:
        return {"daydream_phase": self.phase.value,
                "daydream_run_flow": "" if self.recorder is None else self.recorder.run_flow.value}

    def _open(self) -> Turn:
        """The open turn, opened on its first event."""
        if self._turn is None:
            self._turn = Turn(model_name="" if self.recorder is None else self.recorder.agent_model_name)
        return self._turn

    def _close(self, boundary: str) -> None:
        """Redact and append the open turn; in-flight tools retarget to the closed step."""
        turn, self._turn = self._turn, None
        if turn is None:
            return
        overrides: JsonObject = {"turn_boundary": boundary}
        if self.stop_reason is not None:
            overrides["stop_reason"] = self.stop_reason
        if self.error_subtype is not None:
            overrides.update(error=True, error_subtype=self.error_subtype)
        self.steps.append(turn.step(self._next_step_id(), {**self._labels(), **overrides}))
        for host in self._in_flight.values():
            if host.turn is turn:
                host.turn, host.closed_index = None, len(self.steps) - 1

    def snapshot_steps(self, snapshot_step_id: int) -> list[JsonValue]:
        """Materialize closed and open steps without changing either; in-flight calls read as interrupted."""
        steps = list(self.steps)
        if self._turn is not None:
            steps.append(self._turn.step(snapshot_step_id, {**self._labels(), "partial_step": True}))
        for host in reversed(self._in_flight.values()):
            index = -1 if host.turn is not None else host.closed_index
            steps[index] = with_result(steps[index], interrupted_result())
        return [*steps]

    def summary(self, *, partial: bool = False) -> JsonObject:
        """Invocation identity, timing, lifecycle and requests."""
        summary: JsonObject = {
            "trajectory_id": "" if self.recorder is None else self.recorder.trajectory_id,
            "invocation_id": self.invocation_id, "phase": self.phase.value, "started_at": self.started_at,
            "ended_at": None if partial else self.ended_at, "step_ids": [step["step_id"] for step in self.steps]}
        lifecycle = self._collector.snapshot() if partial and self._collector is not None else self._lifecycle
        if lifecycle is not None:
            summary["backend_lifecycle"] = {**lifecycle.to_dict()}
        summary.update(copy.deepcopy(self._summary))
        if self.ttft_ns:
            summary["ttft_ns"] = list(self.ttft_ns)
        if self._requests:
            requests: list[JsonValue] = [entry for entry, _context in self._requests]
            summary["requests"] = redact(requests).value  # A whole-walk failure keeps the FAILED marker.
        return summary

    def flush_request_contexts(self, *, blocking: bool = True) -> bool:
        """Record each pending request context once per document; ``False`` when a signal-time write would block."""
        for index, (entry, context) in enumerate(self._requests):
            if context is not None and self.recorder is not None and not self.recorder.record_request_context(
                    context, blocking=blocking):
                return False
            self._requests[index] = (entry, None)
        return True

    def finish(self, error: BaseException | None) -> None:
        """Close the partial turn, mark unfinished calls interrupted, append steps, then project the span."""
        try:
            self.flush_request_contexts()
            self._close("invocation_end")
            reason = self.stop_reason or ("interrupted" if error is None or isinstance(error, Exception)
                                          else "cancelled")
            while self._in_flight:
                _call_id, host = self._in_flight.popitem()
                self.sink.tool_finished(host.span, None, reason)
                self.steps[host.closed_index] = with_result(self.steps[host.closed_index], interrupted_result())
            self.ended_at = clock.now_iso()
            if self.recorder is not None:
                self.recorder.extend_steps(self.steps)
        finally:
            self.sink.finish(self, error)


@asynccontextmanager
async def accumulate(recorder: EvidenceRecorder | None, phase: DaydreamPhase,
                     sink: TraceSink | None = None) -> AsyncIterator[AttemptAccumulator]:
    """One attempt's accumulator; with a recorder, its steps and summary land in that document.

    Cancellation is a terminal attempt outcome; an earlier budget/veto reason stays authoritative."""
    attempt = AttemptAccumulator(recorder, phase, sink or TraceSink(),
                                 "" if recorder is None else recorder.next_id("invocation"))
    attempts = [] if recorder is None else recorder.active_attempts
    attempts.append(attempt)
    error: BaseException | None = None
    try:
        yield attempt
    except BaseException as exc:
        error = exc
        if not isinstance(exc, anyio.get_cancelled_exc_class()):
            if isinstance(exc, Exception):
                attempt.mark_errored(str(getattr(exc, "subtype", None) or type(exc).__name__))
        elif attempt.stop_reason is None:
            attempt.mark_aborted("cancelled")
        raise
    finally:
        try:
            attempt.finish(error)
            if recorder is not None:
                recorder.append_summary(attempt.summary())
        finally:
            with suppress(ValueError):
                attempts.remove(attempt)

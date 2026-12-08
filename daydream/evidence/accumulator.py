"""The one reducer of an attempt's backend events: transcript steps, usage, tool pairing.

:class:`AttemptAccumulator` owns the turn buffer, the attempt's :class:`UsageLedger` and the
in-flight tool map. It charges the recorder's document ledger with exactly what it charges
its own, and forwards reduced facts to a :class:`TraceSink`, so evidence steps and attempt
spans agree by construction. Recording failures never interrupt agent work.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import TYPE_CHECKING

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
from daydream.evidence.models import GENERIC_MODEL_LABELS, JsonObject, RequestContextRecord, TraceSink, UsageLedger
from daydream.evidence.steps import (
    SUBSET_KEYS,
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
    with_result,
)
from daydream.redaction import redact

if TYPE_CHECKING:
    from collections.abc import Callable

    from pydantic import JsonValue

    from daydream.backends.lifecycle import AttemptLifecycle, LifecycleCollector
    from daydream.evidence.models import DaydreamPhase
    from daydream.evidence.recorder import EvidenceRecorder

_console = ui.create_console()
_USAGE = (("prompt", "input_tokens"), ("completion", "output_tokens"), ("cached", "cached_tokens"),
          ("reasoning", "reasoning_tokens"), ("cache_creation", "cache_creation_tokens"))


@dataclass
class _Turn:
    """The open assistant turn; it closes at TurnEnd, Result or invocation end."""

    model_name: str
    text: list[str] = field(default_factory=list)
    thinking: list[str] = field(default_factory=list)
    tool_calls: list[JsonValue] = field(default_factory=list)
    results: list[JsonValue] = field(default_factory=list)
    metrics: JsonObject | None = None
    unmatched: list[JsonValue] = field(default_factory=list)
    diagnostics: list[JsonValue] = field(default_factory=list)
    duration_ms: float | None = None
    generation: JsonObject | None = None


@dataclass
class _InFlight:
    """A started tool: its open turn, or the index of the step that turn closed into."""

    turn: _Turn | None
    span: object
    started_at: str  # host timestamp of the start event
    started_ns: int  # monotonic clock at start: the fallback duration
    closed_index: int = -1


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
        self.models: list[str] = []
        self.providers: list[str] = []
        self.finish_reason: str | None = None
        self._turn: _Turn | None = None
        self._in_flight: dict[str, _InFlight] = {}
        self._requests: list[tuple[JsonObject, RequestContextRecord | None]] = []
        self._metered: set[str] = set()
        self._step_ids = 0
        self._collector: LifecycleCollector | None = None
        self._lifecycle: AttemptLifecycle | None = None
        self._host_dispatch: dict[str, int | str] | None = None
        self._retry_failure_class: str | None = None

    @property
    def open_turns(self) -> int:
        """1 while a turn is open: a signal snapshot materializes it under the next step id."""
        return int(self._turn is not None)

    # -- host observations ------------------------------------------------------

    def record_host_dispatch(self, dispatch: dict[str, int | str]) -> None:
        self._host_dispatch = dispatch
        self.sink.attributes("daydream.host_dispatch", {k: v for k, v in dispatch.items() if k != "attempt"})

    def record_retry(self, failure_class: str) -> None:
        """Retain the bounded failure class that admitted this retried attempt."""
        self._retry_failure_class = failure_class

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
            recorder.aborted = True
            recorder = recorder.parent

    def mark_errored(self, subtype: str) -> None:
        """Stamp error/error_subtype on the closing step."""
        self.error_subtype = subtype
        self._open()

    # -- events -----------------------------------------------------------------

    def observe(self, event: AgentEvent) -> None:
        """Reduce one backend event; recording failures warn and never interrupt the attempt."""
        self._guard(self._observe, event)

    def _guard[E](self, handler: Callable[[E], None], event: E) -> None:
        try:
            handler(event)
        except Exception as exc:  # noqa: BLE001 - recording must never crash a run
            ui.print_warning(_console, f"Evidence recording: {type(exc).__name__}: {exc}")

    def _observe(self, event: AgentEvent) -> None:
        self._identity(event)
        match event:
            case TextEvent(text=text):
                self._open().text.append(text)
            case ThinkingEvent(text=text):
                self._open().thinking.append(text)
            case DiagnosticEvent():
                self._diagnostic(event)
            case RequestEvent():
                self._request(event)
            case _:
                self._observe_turn(event)

    def _observe_turn(self, event: AgentEvent) -> None:
        """Usage, turn boundaries and tool pairing; other events are identity-only."""
        match event:
            case UsageEvent(scope="total"):
                self._total(event)
            case UsageEvent():
                self._turn_usage(event)
            case TurnEndEvent():
                self._turn_end(event)
            case ResultEvent():
                self._result(event)
            case ToolStartEvent():
                self._tool_start(event)
            case ToolResultEvent():
                self._tool_result(event)
            case _:
                pass

    def _diagnostic(self, event: DiagnosticEvent) -> None:
        record = diagnostic_record(event)
        self._open().diagnostics.append(record)
        self.sink.diagnostic(event)
        if event.code == "pi_compaction" and self.recorder is not None:
            # The host's invocation identity wins over the diagnostic's metadata.
            metadata = record.get("metadata")
            self.recorder.emit_phase_event(self.phase, "compaction", metadata={
                **(metadata if isinstance(metadata, dict) else {}), "invocation_id": self.invocation_id})

    def _request(self, event: RequestEvent) -> None:
        self.request = event
        self._requests.append(request_context(event))
        self.sink.request(event)

    def _turn_end(self, event: TurnEndEvent) -> None:
        if (duration_ms := valid_duration_ms(event.duration_ms)) is not None:
            self.turn_durations_ms.append(duration_ms)
        if self._turn is not None:
            self._turn.duration_ms, self._turn.generation = duration_ms, step_generation(event)
        self._close("turn_end")

    def _result(self, event: ResultEvent) -> None:
        self.result = event
        self._note_model(event.model_name)
        self._close("result")

    def _identity(self, event: AgentEvent) -> None:
        model = None if isinstance(event, RequestEvent) else getattr(event, "model_name", None)
        for value, seen in ((model, self.models), (getattr(event, "provider_name", None), self.providers)):
            if value is not None and value not in seen:
                seen.append(value)
        self.finish_reason = getattr(event, "finish_reason", None) or self.finish_reason

    def _tool_start(self, event: ToolStartEvent) -> None:
        turn = self._open()
        turn.tool_calls.append({"tool_call_id": event.id, "function_name": event.name,
                                "arguments": event.input or {}})
        if (previous := self._in_flight.get(event.id)) is not None:
            self.sink.tool_finished(previous.span, None, "interrupted")
        self._in_flight[event.id] = _InFlight(turn, self.sink.tool_started(event), event.timestamp,
                                              time.monotonic_ns())

    def _tool_result(self, event: ToolResultEvent) -> None:
        host = self._in_flight.pop(event.id, None)
        if host is None:
            # Preserve unmatched evidence without emitting an invalid source_call_id.
            self._open().unmatched.append(event.id)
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

    # -- usage ------------------------------------------------------------------

    def _charge(self, values: dict[str, float | None]) -> None:
        """Charge this attempt and its document identically."""
        self.usage.charge(self.phase.value, **values)
        if self.recorder is not None:
            self.recorder.usage.charge(self.phase.value, **values)

    def _turn_usage(self, event: UsageEvent) -> None:
        if event.message_id and event.message_id in self._metered:
            # Claude repeats one provider message's usage on each of its content-block messages.
            if event.model_name and self._turn is not None:
                self._turn.model_name = event.model_name
            return
        self._metered.add(event.message_id)
        self.message_usage.append(event)
        values = {name: getattr(event.usage, key) for name, key in _USAGE} | {"cost": event.cost_usd}
        incoming = step_metrics({key: values[key] for key in ("prompt", "completion", "cached", "cost")},
                                event.usage.reasoning_tokens, event.usage.cache_creation_tokens)
        target = self._turn if self._turn is not None or self.steps else self._open()
        if target is not None:
            target.metrics = incoming if target.metrics is None else merge_metrics(target.metrics, incoming)
        else:
            self._fold_into_last_step(lambda metrics: incoming if metrics is None else merge_metrics(metrics, incoming),
                                      event.model_name)
        self._note_model(event.model_name)
        self._charge(values)

    def _total(self, event: UsageEvent) -> None:
        """Charge the positive residual of the total over this attempt's charges; unknown dimensions stay absent."""
        self.total = event
        observed = {name: getattr(event.usage, key) for name, key in _USAGE} | {"cost": event.cost_usd}
        residual = {name: None if value is None else max(0, value - (getattr(self.usage, name) or 0))
                    for name, value in observed.items()}
        billed = {key: residual[key] for key in ("prompt", "completion", "cached", "cost")}
        delta = step_metrics(billed)
        # A subset's whole total counts until a turn metered it; afterwards only a positive excess does.
        subsets = {key: observed[name] if getattr(self.usage, name) is None else residual[name] or None
                   for key, name in zip(SUBSET_KEYS, ("reasoning", "cache_creation"), strict=True)}
        turn = self._turn
        if turn is not None and turn.metrics is not None:
            metrics = merge_metrics(turn.metrics, delta) if any(billed.values()) else dict(turn.metrics)
            if metrics.get("cost_usd") is None and event.cost_usd is not None:
                metrics["cost_usd"] = event.cost_usd
            turn.metrics = fold_subsets(metrics, subsets)
        elif any(billed.values()):
            # No metrics-bearing turn is open: mint one holding exactly the residual and the subsets within it.
            self._open().metrics, unplaced = place_subsets(delta, subsets)
            if unplaced:
                self._fold_into_last_step(lambda metrics: fold_subsets(metrics, unplaced), mint=False)
        elif positive := {key: value for key, value in subsets.items() if value}:
            self._fold_into_last_step(lambda metrics: fold_subsets(metrics, positive))
        self._note_model(event.model_name)
        self._charge(residual)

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

    # -- turns and steps --------------------------------------------------------

    def _next_step_id(self) -> int:
        if self.recorder is not None:
            return self.recorder.next_step_id()
        self._step_ids += 1
        return self._step_ids

    def _labels(self) -> JsonObject:
        flow = "" if self.recorder is None else self.recorder.run_flow.value
        return {"daydream_phase": self.phase.value, "daydream_run_flow": flow}

    def _open(self) -> _Turn:
        """The open turn, opened on its first event."""
        if self._turn is None:
            self._turn = _Turn(model_name="" if self.recorder is None else self.recorder.agent_model_name)
        return self._turn

    def _materialize(self, turn: _Turn, step_id: int, **overrides: JsonValue) -> JsonObject:
        extra = {**self._labels(), **overrides}
        if turn.unmatched:
            extra["unmatched_tool_results"] = list(turn.unmatched)
        if turn.diagnostics:
            extra["backend_diagnostics"] = list(turn.diagnostics)
        if turn.duration_ms is not None:
            extra["generation_duration_ms"] = turn.duration_ms
        if turn.generation is not None:
            extra["generation"] = dict(turn.generation)
        message = "".join(turn.text)
        reasoning = "\n".join(turn.thinking) if turn.thinking else None
        active = bool(message or reasoning is not None or turn.tool_calls or turn.metrics is not None)
        step: JsonObject = {
            "step_id": step_id, "timestamp": clock.now_iso(), "source": "agent", "model_name": turn.model_name,
            "message": message, "reasoning_content": reasoning, "tool_calls": list(turn.tool_calls) or None,
            "observation": {"results": list(turn.results)} if turn.results else None,
            "metrics": turn.metrics, "llm_call_count": 1 if active else 0, "extra": extra}
        return redact_step({key: value for key, value in step.items() if value is not None})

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
        self.steps.append(self._materialize(turn, self._next_step_id(), **overrides))
        for host in self._in_flight.values():
            if host.turn is turn:
                host.turn, host.closed_index = None, len(self.steps) - 1

    def snapshot_steps(self, snapshot_step_id: int) -> list[JsonValue]:
        """Materialize closed and open steps without changing either; in-flight calls read as interrupted."""
        steps = list(self.steps)
        if self._turn is not None:
            steps.append(self._materialize(self._turn, snapshot_step_id, partial_step=True))
        for host in reversed(self._in_flight.values()):
            index = -1 if host.turn is not None else host.closed_index
            steps[index] = with_result(steps[index], interrupted_result())
        materialized: list[JsonValue] = [*steps]
        return materialized

    def summary(self, *, partial: bool = False) -> JsonObject:
        """Invocation identity, timing, lifecycle and requests."""
        summary: JsonObject = {
            "trajectory_id": "" if self.recorder is None else self.recorder.trajectory_id,
            "invocation_id": self.invocation_id, "phase": self.phase.value, "started_at": self.started_at,
            "ended_at": None if partial else self.ended_at, "step_ids": [step["step_id"] for step in self.steps]}
        lifecycle = self._collector.snapshot() if partial and self._collector is not None else self._lifecycle
        if lifecycle is not None:
            backend_lifecycle: JsonObject = {**lifecycle.to_dict()}
            summary["backend_lifecycle"] = backend_lifecycle
        if self._host_dispatch is not None:
            summary["host_dispatch"] = dict(self._host_dispatch)
        if self._retry_failure_class is not None:
            summary["retry_failure_class"] = self._retry_failure_class
        if self._requests:
            summary["requests"] = [*redact([entry for entry, _context in self._requests]).value]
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
            reason = self.stop_reason or ("cancelled" if error is not None and not isinstance(error, Exception)
                                          else "interrupted")
            while self._in_flight:
                _call_id, host = self._in_flight.popitem()
                self.sink.tool_finished(host.span, None, reason)
                self.steps[host.closed_index] = with_result(self.steps[host.closed_index], interrupted_result())
            self.ended_at = clock.now_iso()
            if self.recorder is not None:
                self.recorder.extend_steps(self.steps)
        finally:
            self.sink.finish(self, error)

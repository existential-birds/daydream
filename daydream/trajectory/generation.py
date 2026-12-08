"""Provider generation lifecycle and single-owner billing reconciliation."""
from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from typing import Any

from daydream.backends import CostEvent, MetricsEvent
from daydream.redaction import FAILED, redact_value

MAX_PENDING_GENERATION_DRAFTS = 512


MAX_RETAINED_CHOICE_BYTES = 10 * 1024 * 1024


_MAX_NATIVE_UNIX_MS = (2**63 - 1) // 1_000_000


_CAP_DIAGNOSTIC_DRAFTS = f"generation_pending_cap:{MAX_PENDING_GENERATION_DRAFTS}_sealed_drafts"


_CAP_DIAGNOSTIC_BYTES = f"generation_pending_cap:{MAX_RETAINED_CHOICE_BYTES}_retained_choice_bytes"


_CONTRADICTION_DIAGNOSTIC = "billing_contradiction:child_sum_mismatches_terminal_total"


@dataclass
class _GenerationDraft:
    """One provider-generation draft pending billing-ownership resolution."""

    generation_id: str
    sealed: bool = False
    ended: bool = False
    billed: bool = False
    boundary_complete: bool = True
    native_started_at_unix_ms: int | None = None
    native_started_at_unix_ns: int | None = None
    sealed_end_unix_ns: int | None = None
    ended_at_unix_ns: int | None = None
    duration_ns: int | None = None
    start_fallback: str | None = None
    response_id: str | None = None
    model_name: str | None = None
    provider_name: str | None = None
    finish_reason: str | None = None
    usage: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        record = asdict(self)
        if not self.usage:
            record.pop("usage")
        return record

    def step_metadata(self) -> dict[str, Any]:
        """Return redacted, non-null per-generation fields for ``step['extra']['generation']``."""
        raw = {
            key: value
            for key, value in (
                ("generation_id", self.generation_id),
                ("duration_ns", self.duration_ns),
                ("finish_reason", self.finish_reason),
                ("response_id", self.response_id),
                ("provider_name", self.provider_name),
                ("native_started_at_unix_ns", self.native_started_at_unix_ns),
                ("ended_at_unix_ns", self.sealed_end_unix_ns),
            )
            if value is not None
        }
        redacted = redact_value(raw)
        return redacted if isinstance(redacted, dict) else {"generation_id": FAILED}


class _StepGenerationBinder:
    """Attach sealed per-generation metadata to its owning transcript step.

    Handles open-step attachment, tool-call-only turns where ``GenerationEndEvent`` precedes
    ``ToolStartEvent``, and late seals arriving after ``TurnEndEvent`` closed the step.
    """

    def __init__(self) -> None:
        self._active_id: str | None = None
        self._hosts: dict[str, dict[str, Any]] = {}
        self._pending: dict[str, Any] | None = None

    def open(self, generation_id: str, open_step: dict[str, Any] | None) -> None:
        self._pending = None
        self._active_id = generation_id
        self._hosts.setdefault(generation_id, {"open_dict": open_step, "closed_index": None})

    def on_step_opened(self, step_dict: dict[str, Any]) -> None:
        if self._pending is not None:
            step_dict["_generation"] = self._pending
            self._pending = None
        if self._active_id is None:
            return
        host = self._hosts.get(self._active_id)
        if host is not None and host["open_dict"] is None and host["closed_index"] is None:
            host["open_dict"] = step_dict

    def on_step_closed(self, step_dict: dict[str, Any] | None = None, closed_index: int | None = None) -> None:
        self._pending = None
        if step_dict is None or closed_index is None:
            self._active_id = None
            return
        for host in self._hosts.values():
            if host["open_dict"] is step_dict:
                host["open_dict"] = None
                host["closed_index"] = closed_index

    def discard(self, generation_id: str) -> None:
        if self._active_id == generation_id:
            self._active_id = None
        self._hosts.pop(generation_id, None)

    def clear(self) -> None:
        self._hosts.clear()
        self._active_id = None
        self._pending = None

    def seal(self, generation_id: str, metadata: dict[str, Any], steps: list[dict[str, Any]]) -> None:
        if self._active_id == generation_id:
            self._active_id = None
        host = self._hosts.pop(generation_id, None)
        if host is not None and host["closed_index"] is not None:
            index = host["closed_index"]
            step = steps[index]
            steps[index] = {**step, "extra": {**(step.get("extra") or {}), "generation": dict(metadata)}}
        elif host is not None and host["open_dict"] is not None:
            host["open_dict"]["_generation"] = dict(metadata)
        else:
            self._pending = dict(metadata)


def _usage_dict(event: MetricsEvent | CostEvent) -> dict[str, Any]:
    """Project present usage dimensions without inventing missing values."""
    return {
        key: value
        for key, value in (
            ("input_tokens", event.prompt_tokens if isinstance(event, MetricsEvent) else event.input_tokens),
            ("output_tokens", event.completion_tokens if isinstance(event, MetricsEvent) else event.output_tokens),
            ("cached_tokens", event.cached_tokens),
            ("cost_usd", event.cost_usd),
            ("reasoning_tokens", event.reasoning_tokens),
        )
        if value is not None
    }


class _GenerationLedger:
    """Keep generation timing and billing state sealed until invocation-final resolution.

    Sealed drafts strip ``choice_parts`` (retaining only timing, response, and usage metadata)
    while still accounting choice bytes against the pending cap. Every terminal path ends
    drafts exactly once at their historical ends. Overflow (512 drafts or 10 MiB) drains
    retained drafts with a fixed count-only diagnostic, locks billing to structural-or-none,
    and leaves later children unbilled."""

    def __init__(self, *, bind_steps: bool = True) -> None:
        self._drafts: dict[str, _GenerationDraft] = {}
        self._binder: _StepGenerationBinder | None = _StepGenerationBinder() if bind_steps else None
        self._sealed_pending = 0
        self._retained_choice_bytes = 0
        self._cap_engaged = False
        self._children_after_cap = False
        self._owner = "unresolved"
        self._resolved = False
        self._authoritative_total: dict[str, Any] | None = None
        self._diagnostics: list[str] = []

    def has_drafts(self) -> bool:
        return bool(self._drafts)

    def on_step_opened(self, step_dict: dict[str, Any]) -> None:
        if self._binder is not None:
            self._binder.on_step_opened(step_dict)

    def on_step_closed(self, step_dict: dict[str, Any] | None = None, closed_index: int | None = None) -> None:
        if self._binder is not None:
            self._binder.on_step_closed(step_dict, closed_index)

    def open(self, event: Any, open_step: dict[str, Any] | None = None) -> None:
        generation_id = getattr(event, "generation_id", None)
        if not isinstance(generation_id, str) or not generation_id:
            return
        if generation_id in self._drafts:
            return  # idempotent: a generation opens once
        if self._cap_engaged:
            self._children_after_cap = True
        self._drafts[generation_id] = _GenerationDraft(
            generation_id=generation_id,
            boundary_complete=bool(getattr(event, "boundary_complete", True)),
        )
        if self._binder is not None:
            self._binder.open(generation_id, open_step)

    def _bind_sealed(self, draft: _GenerationDraft, steps: list[dict[str, Any]] | None) -> None:
        if self._binder is None:
            return
        if steps is not None:
            self._binder.seal(draft.generation_id, draft.step_metadata(), steps)
        else:
            self._binder.discard(draft.generation_id)

    def seal(self, event: Any, steps: list[dict[str, Any]] | None = None) -> None:
        generation_id = getattr(event, "generation_id", None)
        draft = self._drafts.get(generation_id) if isinstance(generation_id, str) else None
        if draft is None or draft.sealed:
            return
        draft.sealed = True
        draft.boundary_complete = bool(getattr(event, "boundary_complete", True))
        self._seal_timing(draft, event)
        self._bind_sealed(draft, steps)
        if self._cap_engaged:
            # Overflow mode: later children stay unbilled/custom and their
            # retained content is never admitted.
            self._children_after_cap = True
            draft.ended = True
            draft.ended_at_unix_ns = draft.sealed_end_unix_ns
            return
        added = sum(
            len(json.dumps(asdict(part), sort_keys=True, separators=(",", ":")))
            for part in (getattr(event, "choice_parts", ()) or ())
        )
        if self._retained_choice_bytes + added >= MAX_RETAINED_CHOICE_BYTES:
            self._engage_cap(_CAP_DIAGNOSTIC_BYTES)
            return
        self._retained_choice_bytes += added
        self._sealed_pending += 1
        if self._sealed_pending > MAX_PENDING_GENERATION_DRAFTS:
            self._engage_cap(_CAP_DIAGNOSTIC_DRAFTS)

    def _seal_timing(self, draft: _GenerationDraft, event: Any) -> None:
        """Freeze strict native timing at the sealed boundary (decision 4)."""
        response_id = getattr(event, "response_id", None)
        model_name = getattr(event, "model_name", None)
        provider_name = getattr(event, "provider_name", None)
        finish_reason = getattr(event, "finish_reason", None)
        draft.response_id = response_id if isinstance(response_id, str) else None
        draft.model_name = model_name if isinstance(model_name, str) else None
        draft.provider_name = provider_name if isinstance(provider_name, str) else None
        draft.finish_reason = finish_reason if isinstance(finish_reason, str) else None
        ended_ns = getattr(event, "ended_at_unix_ns", None)
        if isinstance(ended_ns, bool) or not isinstance(ended_ns, int):
            ended_ns = None
        draft.sealed_end_unix_ns = ended_ns
        native_ms = getattr(event, "native_started_at_unix_ms", None)
        if native_ms is None:
            draft.start_fallback = "missing"
            return
        if type(native_ms) is not int or not 0 <= native_ms <= _MAX_NATIVE_UNIX_MS:
            draft.start_fallback = "invalid"
            return
        native_ns = native_ms * 1_000_000  # exact multiplication, no clamping
        if ended_ns is not None and native_ns > ended_ns:
            # A native start after the sealed host end is an explicit
            # incomplete boundary — never reordered or clamped.
            draft.start_fallback = "reversed"
            return
        draft.native_started_at_unix_ms = native_ms
        draft.native_started_at_unix_ns = native_ns
        if ended_ns is not None:
            draft.duration_ns = ended_ns - native_ns

    def _engage_cap(self, diagnostic: str) -> None:
        if self._cap_engaged:
            return
        self._cap_engaged = True
        self._children_after_cap = True
        self._diagnostics.append(diagnostic)
        self._drain_all()

    def _drain_all(self) -> None:
        for draft in self._drafts.values():
            if not draft.ended:
                draft.ended = True
                draft.ended_at_unix_ns = draft.sealed_end_unix_ns
        self._sealed_pending = 0
        self._retained_choice_bytes = 0

    def record_usage(self, event: MetricsEvent) -> None:
        """Record late per-generation usage once, retaining only supplied dimensions."""
        draft = self._drafts.get(event.generation_id or "")
        if draft is not None and not draft.usage:
            draft.usage = _usage_dict(event)

    def record_authoritative_total(self, event: CostEvent) -> None:
        """Record the authoritative terminal total once; contradictions fail closed."""
        incoming = _usage_dict(event)
        if self._authoritative_total is None:
            self._authoritative_total = incoming or None
            return
        # Restated dimensions must match; do not rewrite the stored total.
        if incoming != {key: self._authoritative_total.get(key) for key in incoming}:
            self._diagnostics.append(_CONTRADICTION_DIAGNOSTIC)

    def finalize(self) -> None:
        """Terminal/cancel/error drain: end every draft once, then close ownership."""
        if self._resolved:
            return
        self._drain_all()
        if self._binder is not None:
            self._binder.clear()
        self._resolve_owner()
        self._resolved = True

    def _resolve_owner(self) -> None:
        total = self._authoritative_total
        if total is None:
            self._owner = "none" if self._drafts else "unresolved"
            return
        self._owner = "structural_attempt"
        drafts = self._drafts.values()
        # Allocation requires complete sealed children with usage and no cap loss.
        if not self._drafts or self._cap_engaged or any(
            not draft.sealed or not draft.boundary_complete or not draft.usage for draft in drafts
        ):
            return
        for dimension in ("input_tokens", "output_tokens"):
            child_total = sum(
                draft.usage[dimension] for draft in drafts if isinstance(draft.usage.get(dimension), int)
            )
            if total.get(dimension) is not None and total[dimension] != child_total:
                # Contradictory evidence bills neither side and remains unchanged.
                self._diagnostics.append(_CONTRADICTION_DIAGNOSTIC)
                self._owner = "none"
                return
        self._owner = "generation_children"
        for draft in drafts:
            draft.billed = True

    def to_dict(self) -> dict[str, Any]:
        return {
            "drafts": [draft.to_dict() for draft in self._drafts.values()],
            "billing_owner": self._owner,
            "resolved": self._resolved,
            "authoritative_total": (dict(self._authoritative_total) if self._authoritative_total else None),
            "diagnostics": list(self._diagnostics),
            "children_after_cap": self._children_after_cap,
        }

"""Generation timing and billing through the public Invocation.observe seam.

Choices seal before tools; drafts end once at historical boundaries after
billing resolves. Tests preserve strict native timestamps, late usage, terminal
and cancellation drains, and the 512-draft/10-MiB fail-closed caps.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter

from daydream.backends import (
    CostEvent,
    GenerationEndEvent,
    GenerationStartEvent,
    MetricsEvent,
    ReasoningChoicePart,
    TextChoicePart,
    TextEvent,
    ThinkingEvent,
    ToolCallChoicePart,
    ToolResultEvent,
    ToolStartEvent,
    TurnEndEvent,
)
from daydream.observability.config import ObservabilityConfig
from daydream.observability.runtime import trace_run
from daydream.observability.spans import agent_scope, attempt_scope
from daydream.trajectory import DaydreamPhase, Invocation, read_document_view
from tests.harness.trajectory import make_recorder
from tools.harbor_export.harbor import export_views

# Sanitized replay: native start to sealed host end spans exactly 395.332 seconds.
NATIVE_START_MS = 1788690314289
HOST_END_NS = 1788690709621000000


def _iq(recorder: Any, phase: DaydreamPhase = DaydreamPhase.REVIEW) -> Invocation:
    """One fresh Invocation bound to a harness recorder (A-invariant: A1)."""
    return Invocation(recorder=recorder, phase=phase, invocation_id=f"inv-{phase.value}",)


def _choice_parts() -> tuple[Any, ...]:
    return (ReasoningChoicePart(text="THINK_ONE"), TextChoicePart(text="TEXT_ONE"),
        ToolCallChoicePart(call_id="call_001", name="read_file", arguments={"path": "src/example.py"}),
    )


def _end_event(generation_id: str = "g1", *, boundary_complete: bool = True) -> GenerationEndEvent:
    return GenerationEndEvent(
        generation_id=generation_id, native_started_at_unix_ms=NATIVE_START_MS, ended_at_unix_ns=HOST_END_NS,
        end_source="host_observed_message_end", choice_parts=_choice_parts(), response_id="resp_gen_01",
        model_name="glm-4.6", provider_name="nous", finish_reason="toolUse", boundary_complete=boundary_complete,
    )


def _seal_generations(inv: Invocation, count: int) -> None:
    """Start and seal ``count`` complete generations with deterministic ids."""
    for i in range(count):
        gid = f"g{i:04d}"
        inv.observe(GenerationStartEvent(generation_id=gid, observed_at_unix_ns=1_000))
        inv.observe(_end_event(generation_id=gid))


def _sealed_invocation(tmp_path: Path, *, boundary_complete: bool = True,
) -> tuple[Any, Invocation]:
    recorder = make_recorder(tmp_path)
    inv = _iq(recorder)
    inv.observe(GenerationStartEvent(generation_id="g1", observed_at_unix_ns=1_000, boundary_complete=boundary_complete)
    )
    inv.observe(_end_event(boundary_complete=boundary_complete))
    return recorder, inv


def _usage(recorder: Any, inv: Invocation, generation_id: str = "g1", *, input_tokens: int = 10, output_tokens: int = 5
) -> None:
    inv.observe(MetricsEvent(
            message_id="", prompt_tokens=input_tokens, completion_tokens=output_tokens, cached_tokens=0,
            cost_usd=0.00402781, model_name="glm-4.6", usage_scope="message", measurement_source="turn_end",
            generation_id=generation_id,
        )
    )


def _total(recorder: Any, inv: Invocation, *, input_tokens: int = 10, output_tokens: int = 5) -> None:
    inv.observe(CostEvent(cost_usd=0.00402781, input_tokens=input_tokens, output_tokens=output_tokens, cached_tokens=0,
            measurement_source="terminal", cost_source="reported",
        )
    )


def _summary(inv: Invocation) -> dict[str, Any]:
    return inv._generation_ledger.to_dict()

class TestPendingDraftLifecycle:
    """Decision 1: drafts stay UNENDED until billing ownership resolves."""


    async def test_end_happens_exactly_once_after_late_usage_and_resolution(self, tmp_path: Path) -> None:
        recorder, inv = _sealed_invocation(tmp_path)
        # Late usage lands after seal but before terminal resolution.
        _usage(recorder, inv)
        _total(recorder, inv)
        inv.finish()
        draft = _summary(inv)["drafts"][0]
        assert draft["ended"] is True
        assert draft["ended_at_unix_ns"] == HOST_END_NS  # sealed historical end
        assert "choice_parts" not in draft
        # Second finish()/drain must not re-end anything.
        inv.finish()
        assert _summary(inv)["drafts"][0]["ended"] is True

        # Default ledger called without steps discards sealed hosts and clears unsealed hosts on finalize().
        stepless_ledger = _iq(recorder)._generation_ledger
        stepless_ledger.open(GenerationStartEvent(generation_id="g-sealed", observed_at_unix_ns=1_000))
        stepless_ledger.seal(_end_event("g-sealed"))
        assert stepless_ledger._binder is not None
        assert stepless_ledger._binder._hosts == {}
        assert stepless_ledger._binder._active_id is None
        stepless_ledger.open(GenerationStartEvent(generation_id="g-unsealed", observed_at_unix_ns=2_000))
        stepless_ledger.finalize()
        assert stepless_ledger._binder._hosts == {}
        assert stepless_ledger._binder._active_id is None
        assert stepless_ledger._binder._pending is None

        # AttemptObserver opts out of step binding so step-less tracing never accumulates host entries.
        async with trace_run(
            ObservabilityConfig(destinations=("memory",)),
            {"memory": lambda _: InMemorySpanExporter()},
            flow="review",
        ):
            with agent_scope("review", backend="pi"):
                async with attempt_scope(1) as attempt:
                    for gid in ("obs-g1", "obs-g2"):
                        attempt.observe(GenerationStartEvent(generation_id=gid, observed_at_unix_ns=1_000))
                        attempt.observe(_end_event(gid))
                    assert attempt._ledger._binder is None
                    assert len(attempt._ledger.to_dict()["drafts"]) == 2

    async def test_step_extra_generation_alignment_redaction_and_atif(self, tmp_path: Path) -> None:
        """Promoted lightweight fields land on steps across turn orderings without leaking secrets."""
        recorder = make_recorder(tmp_path)
        async with recorder, recorder.invocation(phase=DaydreamPhase.REVIEW) as inv:
            # 1. Standard turn: Thinking/Text opens step before GenerationEndEvent.
            inv.observe(GenerationStartEvent(generation_id="gen-std", observed_at_unix_ns=1_000))
            inv.observe(ThinkingEvent(text="analyzing"))
            inv.observe(TextEvent(text="checked"))
            inv.observe(_end_event("gen-std"))
            inv.observe(ToolStartEvent(id="call_001", name="read_file", input={"path": "src/example.py"}))
            inv.observe(ToolResultEvent(id="call_001", output="ok", is_error=False))
            inv.observe(TurnEndEvent())

            # 2. Tool-call-only turn: GenerationEndEvent arrives before ToolStartEvent opens step.
            inv.observe(GenerationStartEvent(generation_id="gen-tool-only", observed_at_unix_ns=2_000))
            inv.observe(GenerationEndEvent(
                generation_id="gen-tool-only", native_started_at_unix_ms=None, ended_at_unix_ns=HOST_END_NS + 100,
                end_source="host_observed_message_end", choice_parts=_choice_parts(), response_id=None,
                model_name="glm-4.6", provider_name="nous", finish_reason="toolUse",
            ))
            inv.observe(ToolStartEvent(id="call_002", name="read_file", input={"path": "src/other.py"}))
            inv.observe(ToolResultEvent(id="call_002", output="ok2", is_error=False))
            inv.observe(TurnEndEvent())

            # 3. Late seal after TurnEndEvent + secret in provider/response_id redacted fail-closed.
            inv.observe(GenerationStartEvent(generation_id="gen-late-seal", observed_at_unix_ns=3_000))
            inv.observe(TextEvent(text="final"))
            inv.observe(TurnEndEvent())
            inv.observe(GenerationEndEvent(
                generation_id="gen-late-seal", native_started_at_unix_ms=NATIVE_START_MS,
                ended_at_unix_ns=HOST_END_NS, end_source="host_observed_message_end",
                response_id="resp-sk-secret123456", model_name="glm-4.6",
                provider_name="Bearer sk-providersecret123", finish_reason="stop",
            ))

            # 4. Empty turn closing with no open step clears stale active_id so it never binds to the next step.
            for event in (
                GenerationStartEvent(generation_id="gen-empty", observed_at_unix_ns=4_000),
                TurnEndEvent(), TextEvent(text="plain"), _end_event("gen-empty"), TurnEndEvent(),
            ):
                inv.observe(event)

        raw = recorder.path.read_bytes()
        assert b"sk-secret123456" not in raw
        assert b"sk-providersecret123" not in raw
        view = read_document_view(raw)
        export_views(view, ())
        steps = view["steps"]
        assert len(steps) == 4
        assert steps[0]["extra"]["generation"] == {
            "generation_id": "gen-std",
            "duration_ns": HOST_END_NS - NATIVE_START_MS * 1_000_000,
            "finish_reason": "toolUse",
            "response_id": "resp_gen_01",
            "provider_name": "nous",
            "native_started_at_unix_ns": NATIVE_START_MS * 1_000_000,
            "ended_at_unix_ns": HOST_END_NS,
        }
        assert steps[1]["extra"]["generation"] == {
            "generation_id": "gen-tool-only",
            "finish_reason": "toolUse",
            "provider_name": "nous",
            "ended_at_unix_ns": HOST_END_NS + 100,
        }
        late_gen = steps[2]["extra"]["generation"]
        assert late_gen["generation_id"] == "gen-late-seal"
        assert late_gen["duration_ns"] == HOST_END_NS - NATIVE_START_MS * 1_000_000
        assert late_gen["finish_reason"] == "stop"
        assert "[REDACTED" in late_gen["response_id"]
        assert "[REDACTED" in late_gen["provider_name"]
        assert "generation" not in steps[3]["extra"]
        drafts = view["extra"]["subtrajectories"][0]["generation_lifecycle"]["drafts"]
        assert len(drafts) == 4
        assert all("choice_parts" not in draft for draft in drafts)


class TestBillingOwnerResolution:
    """Decision 5: closed owner before export; children|structural|none."""


    def test_contradictory_or_late_totals_fail_closed_and_never_switch_owner(self, tmp_path: Path) -> None:
        recorder, inv = _sealed_invocation(tmp_path)
        _usage(recorder, inv, input_tokens=10, output_tokens=5)
        _total(recorder, inv, input_tokens=13, output_tokens=7)
        _total(recorder, inv, input_tokens=20, output_tokens=7)  # contradictory duplicate
        inv.finish()
        summary = _summary(inv)
        assert summary["billing_owner"] == "none"  # fail closed
        assert any("contrad" in d for d in summary["diagnostics"])
        # First authoritative total is never rewritten.
        assert summary["authoritative_total"]["input_tokens"] == 13
        assert summary["drafts"][0]["billed"] is False
        # A resolved owner never switches: a late total after a partial-only close must not bill.
        late_recorder, late = _sealed_invocation(tmp_path / "late-total")
        _usage(late_recorder, late, input_tokens=10, output_tokens=5)
        late.finish()
        assert _summary(late)["billing_owner"] == "none"
        _total(late_recorder, late, input_tokens=13, output_tokens=7)
        assert _summary(late)["billing_owner"] == "none"
        assert _summary(late)["drafts"][0]["billed"] is False

class TestPendingBounds:
    """Decision 1 bounds: 512 drafts / 10 MiB retained choice bytes."""

    def test_draft_count_cap_drains_with_fixed_count_only_diagnostic(self, recorder: Any) -> None:
        inv = _iq(recorder)
        _seal_generations(inv, 512)
        assert _summary(inv)["drafts"][-1]["ended"] is False  # cap not yet hit
        # 513th seal trips the cap: everything drains immediately.
        inv.observe(GenerationStartEvent(generation_id="g512", observed_at_unix_ns=1_000))
        inv.observe(_end_event(generation_id="g512"))
        summary = _summary(inv)
        assert all(d["ended"] for d in summary["drafts"])
        assert all(d["billed"] is False for d in summary["drafts"])
        cap_diags = [d for d in summary["diagnostics"] if "cap" in d]
        assert len(cap_diags) == 1
        assert "512" in cap_diags[0] or cap_diags[0].lower().startswith("generation_pending_cap")
        # Choice content omitted; a later child remains unbilled/custom.
        assert all("choice_parts" not in d for d in summary["drafts"])
        inv.observe(GenerationStartEvent(generation_id="g513", observed_at_unix_ns=1_000))
        inv.observe(_end_event(generation_id="g513"))
        after = _summary(inv)
        assert after["children_after_cap"] is True
        tail = after["drafts"][-1]
        assert tail["ended"] is True
        assert tail["billed"] is False
        assert "choice_parts" not in tail
        inv.finish()
        assert _summary(inv)["billing_owner"] == "none"

    def test_choice_bytes_cap_10_mib(self, recorder: Any) -> None:
        inv = _iq(recorder)
        huge = TextChoicePart(text="x" * (10 * 1024 * 1024))
        inv.observe(GenerationStartEvent(generation_id="g1", observed_at_unix_ns=1_000))
        inv.observe(GenerationEndEvent(
                generation_id="g1", native_started_at_unix_ms=NATIVE_START_MS, ended_at_unix_ns=HOST_END_NS,
                end_source="host_observed_message_end", choice_parts=(huge,), boundary_complete=True,
            )
        )
        summary = _summary(inv)
        assert summary["drafts"][0]["ended"] is True
        assert summary["drafts"][0]["billed"] is False
        cap_diags = [d for d in summary["diagnostics"] if "cap" in d]
        assert len(cap_diags) == 1

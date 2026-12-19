"""Recorder, invocation and redaction behavior read back through sealed evidence documents."""
from __future__ import annotations

import json
import math
import os
from contextlib import nullcontext
from typing import TYPE_CHECKING, Any, NoReturn, cast
from unittest.mock import patch

import anyio
import pytest
from harbor.models.trajectories import Step

from daydream import backends as B, redaction as redaction_mod
from daydream.evidence.journal import read_journal
from daydream.evidence.lifecycle import dispatch_scope, fork_scope
from daydream.evidence.models import DaydreamPhase, LifecycleStatus, SnapshotRecord
from daydream.evidence.recorder import EvidenceRecorder, flush_active_signal_recorders, get_current_recorder
from daydream.redaction import FAILED, RedactOutcome
from tests.harness.fake_clock import sequential_iso_clock
from tests.harness.trajectory import make_recorder, observe_text_and_result, read_trajectory

if TYPE_CHECKING:
    from collections.abc import Callable
    from pathlib import Path

    from pydantic import JsonValue

    from daydream.evidence.accumulator import AttemptAccumulator
    from daydream.evidence.journal import RunWriteSnapshot, TrajectoryDocumentReference
    from daydream.evidence.lifecycle import DispatchHandle
_PI = B.RequestControls(backend="pi", read_only=True)
_END = B.ResultEvent(structured_output=None, continuation=None)
_REAL_TEXT: Callable[[str, tuple[str, ...]], str] = vars(redaction_mod)["_redact_plain"]
UNICODE_TEXT, HOST_NAME = "caf\u00e9 \U0001f600 \u2028\x00", "caf\udce9"
def _payload(document: TrajectoryDocumentReference, session_id: str) -> dict[str, Any]:
    return document.validated(session_id)[1]
def _agent_steps(traj: dict[str, Any]) -> list[dict[str, Any]]:
    return [s for s in traj["steps"] if s["source"] == "agent"]
def _request(prompt: str, system_prompt: str | None) -> B.RequestEvent:
    return B.RequestEvent(prompt=prompt, system_prompt=system_prompt, controls=_PI)
def _boom(text: str, literals: tuple[str, ...] = ()) -> str:
    if "secret" in text or "fail-canary" in text:
        raise RuntimeError("boom")
    return _REAL_TEXT(text, literals)
async def _record_events(tmp_path: Path, *events: B.AgentEvent) -> tuple[AttemptAccumulator, list[dict[str, Any]]]:
    recorder = make_recorder(tmp_path)
    async with recorder, recorder.invocation(phase=DaydreamPhase.REVIEW) as inv:
        for event in events:
            inv.observe(event)
    return inv, inv.steps
def _is_document(fd: int, path: Path) -> bool: return path.exists() and os.fstat(fd).st_ino == path.stat().st_ino
def _refuse(*_args: object, **_kwargs: object) -> int:
    raise OSError("disk full")
async def test_diagnostics_are_json_safe_redacted_and_fail_closed(tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    secret, unsupported = "sk-diagnostic123456", object()
    inv, steps = await _record_events(tmp_path / "ok", B.DiagnosticEvent(code=secret, message=f"API_KEY={secret}",
            metadata={"nested": {secret: f"TOKEN={secret}", "api_key": secret},
                      "unsupported": cast("JsonValue", unsupported),
                      "unsupported_key": cast("JsonValue", {42: "retained safely"}), "non_finite": float("nan")}),
        B.DiagnosticEvent(code="second", message="safe", metadata={"count": 2}),
        B.UsageEvent("turn", B.TokenUsage(5, 3, 0), cost_usd=0.001, message_id="m1"), B.TurnEndEvent(message_id="m1"),
        B.DiagnosticEvent(code="post_turn_lifecycle", message="cleanup", metadata={"calls": 0}),
        _END, B.UsageEvent("turn", B.TokenUsage(2, 1, 0), cost_usd=0.002, message_id="m-late"))
    for step in read_trajectory(cast("EvidenceRecorder", inv.recorder).path)["steps"]:
        Step.model_validate(step)
    first, late = steps
    assert [item["code"] for item in late["extra"]["backend_diagnostics"]] == ["post_turn_lifecycle"]
    records = first["extra"]["backend_diagnostics"]
    assert ([r["code"] for r in records], secret in json.dumps(records, allow_nan=False)) == (
        ["[REDACTED_API_KEY]", "second"], False)
    assert records[0]["metadata"]["unsupported"] == "[UNSUPPORTED_DIAGNOSTIC_VALUE]"
    assert records[0]["metadata"]["unsupported_key"] == {"[UNSUPPORTED_DIAGNOSTIC_KEY]": "retained safely"}
    monkeypatch.setattr("daydream.evidence.steps.redact",
                        lambda _value: RedactOutcome(FAILED, changed=True, failed=True))
    _, steps = await _record_events(tmp_path / "fail", B.DiagnosticEvent(code=secret, message=secret,
                                                                        metadata={"raw": secret}), _END)
    assert steps[0]["extra"]["backend_diagnostics"][0]["code"] == "diagnostic_redaction_failed"
async def test_event_and_write_callback_failures_are_caught_and_run_continues(tmp_path: Path) -> None:
    def on_write_boom(_recorder: EvidenceRecorder, _snapshot: RunWriteSnapshot) -> None:
        raise RuntimeError("callback exploded")
    class ExplodingText(B.TextEvent):
        @property
        def model_name(self) -> str:
            raise RuntimeError("simulated dispatch failure")
    recorder = make_recorder(tmp_path, on_write=on_write_boom)
    async with recorder, recorder.invocation(phase=DaydreamPhase.REVIEW) as inv:
        inv.observe(B.TextEvent(text="before-failure"))
        inv.observe(ExplodingText(text="will-fail"))
        observe_text_and_result(inv, "after-failure")
    assert _agent_steps(read_trajectory(recorder.path))[0]["message"] == "before-failureafter-failure"
async def _dispatch_body(recorder: EvidenceRecorder, cancel: anyio.CancelScope | None) -> None:
    async with dispatch_scope(recorder, phase=DaydreamPhase.FIX, descriptors=('child',)) as dispatch:
        assert dispatch is not None
        if cancel is None:
            async with fork_scope(recorder, 'child', dispatch):
                pass
            raise RuntimeError('dispatch body failed')
        dispatch.finish(LifecycleStatus.SUCCEEDED)
        async with fork_scope(recorder, 'child', dispatch) as child, \
                child.invocation(phase=DaydreamPhase.FIX) as invocation:
            observe_text_and_result(invocation, 'before cancellation')
        cancel.cancel()
        await anyio.sleep_forever()
@pytest.mark.parametrize("expected", [('failed', 'uncaught_exception'), ('cancelled', 'cancelled')])
async def test_dispatch_body_failure_and_cancellation_own_terminal_status(tmp_path: Path,
                                                                          expected: tuple[str, str]) -> None:
    recorder, cancel = make_recorder(tmp_path), expected[0] == 'cancelled'
    async with recorder:
        with anyio.CancelScope() as scope, pytest.raises(RuntimeError) if not cancel else nullcontext():
            await _dispatch_body(recorder, scope if cancel else None)
    (status,) = [step['extra'] for step in read_trajectory(recorder.path)['steps']
                 if step.get('llm_call_count') == 0 and 'dispatch_id' in (step.get('extra') or {})]
    assert (status['dispatch_status'], status['reason_code']) == expected
async def test_seal_failure_is_optional_and_reads_back_as_partial(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    warnings, snapshots = [], []
    monkeypatch.setattr('daydream.ui.print_warning', lambda _console, message: warnings.append(message))
    recorder = make_recorder(tmp_path, on_write=lambda _rec, snapshot: snapshots.append(snapshot))
    def fail(_fd: int) -> None:
        raise PermissionError('denied')
    async with recorder:
        async with recorder.invocation(phase=DaydreamPhase.REVIEW) as invocation:
            observe_text_and_result(invocation, 'retained response')
        monkeypatch.setattr('os.fsync', fail)
    snapshot, = snapshots
    view = _payload(snapshot.documents[0], recorder.session_id)
    assert ('Evidence write failed (PermissionError)' in warnings[0], snapshot.status, view['extra']['partial']) == (
        True, 'partial', True)
    assert [s['message'] for s in _agent_steps(view)] == ['retained response']
def _check_partial_documents(snapshot: RunWriteSnapshot, session_id: str, leaf_id: str,
                             documents: dict[str, TrajectoryDocumentReference], live_root: Path) -> None:
    for document in snapshot.documents:
        raw, payload = document.read_bytes(), _payload(document, session_id)
        assert (raw.isascii(), b'-canary' not in raw) == (True, True)
        if document.trajectory_id != leaf_id:
            assert (payload['extra']['snapshot_at'], payload['extra']['partial']) == (snapshot.cutoff_at, True)
        for entry in payload.get('extra', {}).get('subtrajectories', []):
            if entry.get('sibling_trajectory_ref'):
                relative = documents[entry['trajectory_id']].path.relative_to(live_root)
                assert relative.as_posix() == entry['sibling_trajectory_ref']
def _split_secret_turn(invocation: AttemptAccumulator, snapshots: list[RunWriteSnapshot],
                       ) -> tuple[RunWriteSnapshot, tuple[bytes, ...]]:
    secret = '{"type":"oauth","access":"opaque-event-canary"}'
    split = secret.index('opaque-event-canary') + len('opaque-event-canary')
    invocation.observe(B.TextEvent(secret[:split]))
    flush_active_signal_recorders()
    interrupted = snapshots[-1]
    interrupted_bytes = tuple(document.read_bytes() for document in interrupted.documents)
    assert b'opaque-event-canary' not in b''.join(interrupted_bytes)
    invocation.observe(B.TextEvent(secret[split:]))
    for event in (B.ToolStartEvent('private', 'Inspect', {'type': 'api_key', 'key': 'opaque-input-canary'}),
                  B.ToolResultEvent('private', secret, is_error=False),
                  B.RequestEvent(prompt='Private prompt', controls=_PI, model_name='sk-request-canary',
                                 provider_name='public-provider', reasoning_effort='medium'),
                  B.UsageEvent("total", B.TokenUsage(0, None, 0), cost_usd=1.5e-05), B.TurnEndEvent()):
        invocation.observe(event)
    return interrupted, interrupted_bytes
@pytest.mark.parametrize(('label', 'planned'), [
    ('auth=Bearer [REDACTED][REDACTED_CREDENTIAL]', 'auth=Bearer [REDACTED][REDACTED_CREDENTIAL]'),
    ('{"type":"api_key","key":"opaque-first-canary"}', None),
])
async def test_partial_graph_preserves_empty_ancestry_and_original_private_identities(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, label: str, planned: str | None,
) -> None:
    monkeypatch.setattr("daydream.clock.now_iso", sequential_iso_clock())
    private = 'opaque-first-canary' in label
    second_label = label.replace('opaque-first-canary', 'opaque-second-canary') if private else 'second-public'
    snapshots: list[RunWriteSnapshot] = []
    root = make_recorder(tmp_path, on_write=lambda _rec, snapshot: snapshots.append(snapshot))
    root.record_profile(schema_version=1, name=HOST_NAME, source_kind='file', digest='d' * 64)
    async with root, dispatch_scope(root, phase=DaydreamPhase.DEEP,
        descriptors=[label, second_label, '{"type":"oauth","access":"opaque-queued-canary"}']) as dispatch, \
            fork_scope(root, label, dispatch) as parent:
        flush_active_signal_recorders()
        assert len(snapshots[-1].documents) == 2
        async with parent.invocation(phase=DaydreamPhase.REVIEW) as invocation:
            flush_active_signal_recorders()
            empty = [_payload(document, root.session_id) for document in snapshots[-1].documents]
            assert all(not payload['steps'] and 'total_prompt_tokens' not in payload['final_metrics']
                       for payload in empty)
            active = read_trajectory(snapshots[-1].documents[1])['extra']['subtrajectories'][0]
            assert (active['ended_at'], active['step_ids']) == (None, [])
            interrupted, interrupted_bytes = _split_secret_turn(invocation, snapshots)
            async with fork_scope(parent, 'completed-leaf') as leaf, \
                    leaf.invocation(phase=DaydreamPhase.REVIEW) as inner:
                observe_text_and_result(inner, 'completed nested evidence')
            completed_bytes = leaf.path.read_bytes()
            async with fork_scope(root, second_label, dispatch) as second, \
                    second.invocation(phase=DaydreamPhase.REVIEW):
                flush_active_signal_recorders()
                previous = snapshots[-1]
                flush_active_signal_recorders()
                assert snapshots[-1].cutoff_at == previous.cutoff_at
                invocation.observe_user_step(prompt=UNICODE_TEXT)
                flush_active_signal_recorders()
                snapshot = snapshots[-1]
                assert snapshot.cutoff_at != previous.cutoff_at
                documents = {document.trajectory_id: document for document in snapshot.documents}
                partial = read_trajectory(documents[parent.trajectory_id])
                assert (set(documents) == {root.trajectory_id, parent.trajectory_id, leaf.trajectory_id,
                                           second.trajectory_id},
                        (parent.descriptor != label, second.descriptor != second_label) == (private, private),
                        documents[leaf.trajectory_id].read_bytes() == completed_bytes,
                        (partial['final_metrics']['total_prompt_tokens'], partial['final_metrics']['total_cost_usd'])
                        == (0, 1.5e-05), partial['steps'][-1]['message'] == UNICODE_TEXT,
                        '-canary' not in str(parent.path) + str(second.path)) == (True,) * 6
                _check_partial_documents(snapshot, root.session_id, leaf.trajectory_id, documents,
                                         tmp_path / '.daydream')
                plan, = read_trajectory(documents[root.trajectory_id])['extra']['active_dispatches']
                assert (read_trajectory(documents[root.trajectory_id])['extra']['profile_name'], plan['dispatch_id'],
                        '-canary' in json.dumps(plan)) == (
                    HOST_NAME, cast("DispatchHandle", dispatch).dispatch_id, False)
                assert plan['planned_descriptors'][:2] == [
                    parent.descriptor if planned is None else planned, second.descriptor]
    assert tuple(document.read_bytes() for document in interrupted.documents) == interrupted_bytes
    final_parent = read_trajectory(parent.path)
    message = next(step['message'] for step in final_parent['steps'] if step['source'] == 'agent')
    request, = [request for invocation in final_parent['extra']['subtrajectories']
                for request in invocation.get('requests', [])]
    assert (json.loads(message)['type'], root.usage.usage()['prompt_tokens'],
            'request_contexts' in final_parent['extra'], request['backend'], request['provider'],
            request['controls']['read_only']) == ('oauth', 0, False, 'pi', 'public-provider', True)
async def test_fork_write_failure_degrades_to_truthful_incomplete_capture(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    snapshots: list[RunWriteSnapshot] = []
    recorder = make_recorder(tmp_path, on_write=lambda _rec, snapshot: snapshots.append(snapshot))
    warnings_emitted: list[str] = []
    async with recorder:
        with pytest.raises(ValueError, match='empty slug'):
            async with fork_scope(recorder, '   '):
                pass
        async with recorder.invocation(phase=DaydreamPhase.REVIEW) as inv:
            observe_text_and_result(inv)
        with patch("daydream.ui.print_warning", lambda _console, message: warnings_emitted.append(message)):
            async with fork_scope(recorder, "fail-child") as child:
                async with child.invocation(phase=DaydreamPhase.FIX) as inv:
                    inv.observe(B.UsageEvent("turn", B.TokenUsage(5, 1), message_id="lost"))
                    observe_text_and_result(inv)
                journal, fsync = child.journal, os.fsync
                def denied(fd: int) -> None:
                    if _is_document(fd, journal.path):
                        raise OSError("disk full")
                    fsync(fd)
                monkeypatch.setattr(os, "fsync", denied)
        assert (get_current_recorder() is recorder, recorder.usage.prompt, recorder.usage.phases) == (True, None, {})
        flush_active_signal_recorders()
        assert [document.trajectory_id for document in snapshots[-1].documents] == [recorder.trajectory_id]
    root = _payload(snapshots[-1].documents[0], recorder.session_id)
    assert (any("Sibling evidence write failed" in m for m in warnings_emitted), snapshots[-1].status,
            root["extra"]["partial"], journal.failure) == (True, "partial", True, "OSError")
async def _exiting_child(recorder: EvidenceRecorder, exit_on: str, children: list[EvidenceRecorder],
                         monkeypatch: pytest.MonkeyPatch) -> None:
    def fail_final_write() -> None:
        raise SystemExit(23)
    async with fork_scope(recorder, f"exited-{exit_on}") as child:
        children.append(child)
        async with child.invocation(phase=DaydreamPhase.REVIEW) as inv:
            observe_text_and_result(inv, "EXITED_CHILD_ONLY")
        if exit_on == "body":
            raise SystemExit(17)
        monkeypatch.setattr(child, "write_final", fail_final_write)
async def test_signal_flush_prepare_failure_never_publishes_disconnected_snapshot(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr("daydream.clock.now_iso", sequential_iso_clock())
    snapshots: list[RunWriteSnapshot] = []
    warnings: list[str] = []
    root = make_recorder(tmp_path, on_write=lambda _rec, snapshot: snapshots.append(snapshot))
    monkeypatch.setattr('daydream.ui.print_warning', lambda _console, message: warnings.append(message))
    async with root:
        async with root.invocation(phase=DaydreamPhase.REVIEW) as root_inv:
            root_inv.observe(_request("p", "pending-signal-prompt"))
            with vars(root.journal)["_lock"]:
                flush_active_signal_recorders()
            assert (snapshots, warnings) == ([], [])
            observe_text_and_result(root_inv, "root-done")
        contexts = read_trajectory(root.path)["extra"]["request_contexts"].values()
        assert [ctx["system_prompt"] for ctx in contexts] == ["pending-signal-prompt"]
        async with fork_scope(root, 'active-child') as child, \
                child.invocation(phase=DaydreamPhase.REVIEW) as invocation:
            invocation.observe(B.TextEvent('valid previous evidence'))
            flush_active_signal_recorders()
            previous = snapshots[-1]
            def fail(_value: object) -> RedactOutcome[object]:
                raise RuntimeError('document preparation failed')
            invocation.observe(B.TextEvent(' later evidence'))
            with monkeypatch.context() as patcher:
                patcher.setattr('daydream.evidence.recorder.redact', fail)
                flush_active_signal_recorders()
            assert (snapshots, len(warnings)) == ([previous], 1)
            flush_active_signal_recorders()
            current = snapshots[-1]
            assert (current.cutoff_at != previous.cutoff_at,
                    {document.trajectory_id for document in current.documents} == {root.trajectory_id,
                                                                                   child.trajectory_id},
                    all(document.path.read_bytes() == document.read_bytes() for document in current.documents)) == (
                True, True, True)
            with monkeypatch.context() as patcher:
                patcher.setattr("daydream.evidence.journal.os.open", _refuse)
                async with fork_scope(child, "unwritable") as unwritable:
                    flush_active_signal_recorders()
            assert unwritable.trajectory_id not in {document.trajectory_id for document in snapshots[-1].documents}
@pytest.mark.parametrize("exit_on", ["body", "final-write"])
async def test_signal_flush_excludes_exited_child(tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
                                                  exit_on: str) -> None:
    recorder = make_recorder(tmp_path)
    children: list[EvidenceRecorder] = []
    async with recorder:
        async with recorder.invocation(phase=DaydreamPhase.REVIEW) as inv:
            observe_text_and_result(inv, "ROOT_ONLY")
        with pytest.raises(SystemExit) as exc:
            await _exiting_child(recorder, exit_on, children, monkeypatch)
        child, = children
        assert exc.value.code == (17 if exit_on == "body" else 23)
        flush_active_signal_recorders()
        def count(rec: EvidenceRecorder) -> int:
            return sum(isinstance(r, SnapshotRecord) for r in read_journal(rec.path.read_bytes()).records)
        assert (count(recorder), count(child)) == (1, 0)
async def _fail_after_evidence(recorder: EvidenceRecorder, error: BaseException) -> None:
    async with recorder:
        async with recorder.invocation(phase=DaydreamPhase.REVIEW) as invocation:
            observe_text_and_result(invocation, 'retained evidence')
        raise error
async def test_explicit_document_writer_failure_never_replaces_primary(tmp_path: Path) -> None:
    def writer(_document: TrajectoryDocumentReference, _status: str) -> NoReturn:
        raise OSError('secondary writer failure')
    primary = RuntimeError('authoritative body failure')
    with pytest.raises(RuntimeError) as caught:
        await _fail_after_evidence(make_recorder(tmp_path, document_writer=writer, explicit_path=True), primary)
    assert (caught.value is primary, any('evidence finalization' in note for note in primary.__notes__)) == (True, True)
async def test_late_tool_result_on_closed_step_redacts_and_merges_flags(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    warnings: list[str] = []
    monkeypatch.setattr("daydream.evidence.accumulator.ui.print_warning", lambda _c, msg: warnings.append(msg))
    recorder = make_recorder(tmp_path)
    async with recorder, recorder.invocation(phase=DaydreamPhase.REVIEW) as inv:
        inv.observe(B.TextEvent("running tools"))
        for call_id in ("t-clean", "t-secret", "t-overflow", "t-fail"):
            inv.observe(B.ToolStartEvent(id=call_id, name="read", input={"path": call_id}))
        inv.observe(B.DiagnosticEvent(code="pi_compaction", message="Pi native compaction_end",
                                      metadata={"phase": "end", "tokensBefore": 1200, "invocation_id": "forged-inv"}))
        inv.observe(B.TurnEndEvent(
            message_id="resp-sk-secret123456", finish_reason="toolUse", provider_name="openrouter", duration_ms=42.5,
            generation={"upstream_provider": "Fireworks", "prompt_token_ids": [1, 2], "token_ids": [3, 4],
                        "sampling": {"temperature": 0.1, "bad_nan": float("nan"), "nested": {"x": 1}},
                        "logprobs": [{"token": "a", "logprob": -0.5}, {"token": "sk-secret123456", "logprob": -1.2}]}))
        flags = []
        for event in (B.ToolResultEvent(id="t-clean", output="clean output", is_error=False, duration_ms=math.nan),
                      B.ToolResultEvent(id="t-secret", output="TOKEN=sk-late-obs-canary", is_error=False,
                                        duration_ms=-5.0),
                      B.ToolResultEvent(id="t-overflow", output="overflow-ok", is_error=False, duration_ms=10**400),
                      B.ToolResultEvent(id="t-fail", output="TOKEN=sk-late-fail-canary", is_error=False)):
            with monkeypatch.context() as patcher:
                if event.id == "t-fail":
                    patcher.setattr("daydream.redaction._redact_plain", _boom)
                inv.observe(event)
            extra = cast("dict[str, Any]", inv.steps[0]["extra"])
            flags.append((extra.get("redacted"), extra.get("redaction_failed")))
        assert flags == [(None, None), (True, None), (True, None), (True, True)]
        inv.observe(B.TextEvent("overflow-turn"))
        inv.observe(B.TurnEndEvent(duration_ms=10**400))
    view = read_trajectory(recorder.path)
    step, overflow_step = view["steps"]
    results = step["observation"]["results"]
    assert (warnings, [r["content"] for r in results]) == (
        [], ["clean output", "TOKEN=[REDACTED_ENV_VAR]", "overflow-ok", "[REDACTION_FAILED]"])
    assert all("duration_ms" not in r["extra"] and type(r["extra"]["duration_ns"]) is int for r in results[:3])
    assert (step["extra"]["generation_duration_ms"], step["extra"]["generation"]["sampling"],
            "generation" in overflow_step["extra"]) == (42.5, {"temperature": 0.1}, False)
    assert view["extra"]["phase_events"][0]["metadata"]["invocation_id"] == (
        view["extra"]["subtrajectories"][0]["invocation_id"])
async def test_closed_steps_keep_their_tool_results_and_take_one_native_model_relabel(tmp_path: Path) -> None:
    alias = make_recorder(tmp_path / "alias", agent_model_name="configured-alias")
    alias.allow_configured_model_upgrade = True
    async with alias, alias.invocation(phase=DaydreamPhase.REVIEW) as inv:
        for event in (B.TextEvent("step-before-native-model"), B.TurnEndEvent(),
                      B.ResultEvent(structured_output=None, continuation=None, model_name="native-model-v2"),
                      B.TextEvent("later-model-step"),
                      B.UsageEvent("turn", B.TokenUsage(10, 5), model_name="native-model-v3", message_id="m-v3"),
                      B.TurnEndEvent()):
            inv.observe(event)
    view = read_trajectory(alias.path)
    assert (view["agent"]["model_name"], [s["model_name"] for s in view["steps"]]) == (
        "native-model-v2", ["native-model-v2", "native-model-v3"])
    recorder = make_recorder(tmp_path, agent_model_name="claude")
    async with recorder:
        async with recorder.invocation(phase=DaydreamPhase.REVIEW) as inv:
            for turn_event in (B.TextEvent(text="Calling tool..."),
                               B.ToolStartEvent(id="tool_1", name="Read", input={}), B.TurnEndEvent(),
                               B.ToolStartEvent(id="tool_2", name="Read", input={}), B.TurnEndEvent(),
                               B.ToolResultEvent(id="tool_2", output="second", is_error=False),
                               B.ToolResultEvent(id="tool_1", output="first", is_error=False)):
                inv.observe(turn_event)
        async with recorder.invocation(phase=DaydreamPhase.REVIEW) as inv:
            inv.observe(B.UsageEvent("turn", B.TokenUsage(1, 1), model_name="native-model"))
            inv.observe(B.TextEvent(text="Done."))
            inv.observe(B.TurnEndEvent())
    agent = _agent_steps(read_trajectory(recorder.path))
    assert len(agent) == 3
    for step, call_id, output in ((agent[0], "tool_1", "first"), (agent[1], "tool_2", "second")):
        assert [call["tool_call_id"] for call in step["tool_calls"]] == [call_id]
        assert [(r["source_call_id"], r["content"]) for r in step["observation"]["results"]] == [(call_id, output)]
    assert {(step["model_name"], step["extra"]["turn_boundary"]) for step in agent} == {("native-model", "turn_end")}

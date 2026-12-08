"""Recorder, invocation, and redactor tests use schema validity plus behavior predicates."""

from __future__ import annotations

import hashlib
import json
import os
import signal
from pathlib import Path
from typing import TYPE_CHECKING, Any
from unittest.mock import patch

import anyio
import pytest

from daydream import redaction as redaction_mod
from daydream.backends import (
    AgentEvent,
    DiagnosticEvent,
    RequestControls,
    RequestEvent,
    ResultEvent,
    TextEvent,
    TokenUsage,
    ToolResultEvent,
    ToolStartEvent,
    TurnEndEvent,
    UsageEvent,
)
from daydream.cli import _signal_handler
from daydream.evidence.documents import flush_active_signal_recorders
from daydream.evidence.journal import read_document_view, read_journal
from daydream.evidence.lifecycle import dispatch_scope, fork_scope
from daydream.evidence.models import DaydreamPhase, LifecycleStatus, RequestContextRecord, SnapshotRecord
from daydream.evidence.recorder import EvidenceRecorder, get_current_recorder
from daydream.json_utils import canonical_json
from tests.harness.fake_clock import sequential_iso_clock
from tests.harness.trajectory import (
    make_recorder,
    observe_text_and_result,
    read_trajectory,
)
from tools.harbor_export.harbor import export_views

if TYPE_CHECKING:
    from daydream.evidence.accumulator import AttemptAccumulator
    from daydream.evidence.documents import RunWriteSnapshot, TrajectoryDocumentReference

_PI_CONTROLS = RequestControls(backend="pi", read_only=True)


def _agent_steps(traj: dict[str, Any]) -> list[dict[str, Any]]:
    """The trajectory's agent-sourced steps, in order."""
    return [s for s in traj["steps"] if s["source"] == "agent"]


async def test_diagnostic_is_json_safe_redacted_and_persisted_in_arrival_order(tmp_path: Path,) -> None:
    """Diagnostics cross one fail-closed recorder privacy/type boundary."""
    secret = "sk-diagnostic123456"
    unsupported = object()
    inv, steps = await _record_events(tmp_path,
        DiagnosticEvent(code=secret, message=f"API_KEY={secret}",
            metadata={"nested": {secret: f"TOKEN={secret}", "api_key": secret}, "unsupported": unsupported,
                "unsupported_key": {42: "retained safely"}, "non_finite": float("nan"),
            },
        ), DiagnosticEvent(code="second", message="safe", metadata={"count": 2}),
        UsageEvent("turn", TokenUsage(5, 3, 0), cost_usd=0.001, message_id="m1"),
        TurnEndEvent(message_id="m1"),
        DiagnosticEvent(code="post_turn_lifecycle", message="cleanup", metadata={"calls": 0}),
        ResultEvent(structured_output=None, continuation=None),
        UsageEvent("turn", TokenUsage(2, 1, 0), cost_usd=0.002, message_id="m-late"),
    )

    assert inv.recorder is not None
    export_views(read_trajectory(inv.recorder.path), ())
    assert len(steps) == 2
    assert steps[0]["llm_call_count"] == 1
    assert steps[0]["metrics"]["prompt_tokens"] == 7 and steps[0]["metrics"]["completion_tokens"] == 4
    assert steps[1]["llm_call_count"] == 0
    assert steps[1]["message"] == "" and "metrics" not in steps[1]
    assert [item["code"] for item in steps[1]["extra"]["backend_diagnostics"]] == ["post_turn_lifecycle"]
    records = steps[0]["extra"]["backend_diagnostics"]
    assert [record["code"] for record in records] == ["[REDACTED_API_KEY]", "second"]
    encoded = json.dumps(records, allow_nan=False)
    assert secret not in encoded
    assert "[REDACTED" in encoded
    assert records[0]["metadata"]["unsupported"] == "[UNSUPPORTED_DIAGNOSTIC_VALUE]"
    assert records[0]["metadata"]["unsupported_key"] == {"[UNSUPPORTED_DIAGNOSTIC_KEY]": "retained safely"}
    assert records[0]["metadata"]["non_finite"] == "[UNSUPPORTED_DIAGNOSTIC_VALUE]"
    assert json.loads(encoded) == records

async def test_diagnostic_redaction_failure_persists_fixed_safe_record(tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    secret = "sk-neverpersist123456"

    def fail_redaction(value: Any, sensitive: bool = False) -> Any:
        raise RuntimeError("redaction unavailable")

    monkeypatch.setattr("daydream.evidence.steps.redact_value", fail_redaction)
    _, steps = await _record_events(tmp_path, DiagnosticEvent(code=secret, message=secret, metadata={"raw": secret}),
        ResultEvent(structured_output=None, continuation=None),
    )

    records = steps[0]["extra"]["backend_diagnostics"]
    assert steps[0]["llm_call_count"] == 0
    assert records == [
        {"code": "diagnostic_redaction_failed", "message": "[DIAGNOSTIC_REDACTION_FAILED]", "metadata": {}}
    ]
    assert secret not in json.dumps(records)


async def _record_events(tmp_path: Path, *events: AgentEvent) -> tuple[AttemptAccumulator, list[dict[str, Any]]]:
    """Observe *events* in one invocation; return it with its materialized steps."""
    recorder = make_recorder(tmp_path)
    async with recorder:
        async with recorder.invocation(phase=DaydreamPhase.REVIEW) as inv:
            for event in events:
                inv.observe(event)
    return inv, inv.steps


INCOMPLETE_CONTENT = "[interrupted: call did not complete before invocation ended]"


async def test_dispatch_failure_is_caught_and_run_continues(
    recorder: EvidenceRecorder, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Behavior 6: Recorder boundary catches dispatch exceptions; run continues."""
    async with recorder:
        async with recorder.invocation(phase=DaydreamPhase.REVIEW) as inv:
            inv.observe(TextEvent(text="before-failure"))

            # Force a single dispatch failure on the next observe().
            original_dispatch = inv._observe
            call_count = {"n": 0}

            def boom(event: Any) -> None:
                call_count["n"] += 1
                if call_count["n"] == 1:
                    raise RuntimeError("simulated dispatch failure")
                original_dispatch(event)

            monkeypatch.setattr(inv, "_observe", boom)

            # This call's dispatch raises; observe() must catch it.
            inv.observe(TextEvent(text="will-fail"))
            observe_text_and_result(inv, "after-failure")

    traj = read_trajectory(recorder.path)
    agent_steps = _agent_steps(traj)
    assert len(agent_steps) == 1
    # "before-failure" + "after-failure" both make it; "will-fail" was dropped.
    assert "before-failure" in agent_steps[0]["message"]
    assert "after-failure" in agent_steps[0]["message"]
    assert "will-fail" not in agent_steps[0]["message"]


async def test_dispatch_body_failure_and_cancellation_own_terminal_status(tmp_path: Path) -> None:
    """An escaping body exception fails the dispatch; cancellation overrides an optimistic finish."""
    for ending in ('empty-error', 'optimistic-cancel'):
        recorder = make_recorder(tmp_path / ending)

        async def dispatch_body(scope: anyio.CancelScope | None, *, recorder: Any = recorder,
                                ending: str = ending) -> None:
            async with dispatch_scope(recorder, phase=DaydreamPhase.FIX,
                                                         descriptors=('child',)) as dispatch:
                assert dispatch is not None
                if ending == 'optimistic-cancel':
                    dispatch.finish(LifecycleStatus.SUCCEEDED)
                async with fork_scope(recorder, 'child', dispatch) as child:
                    if ending == 'optimistic-cancel':
                        async with child.invocation(phase=DaydreamPhase.FIX) as invocation:
                            observe_text_and_result(invocation, 'before cancellation')
                if scope is None:
                    raise RuntimeError('dispatch body failed')
                scope.cancel()
                await anyio.sleep_forever()

        async with recorder:
            if ending == 'empty-error':
                with pytest.raises(RuntimeError, match='dispatch body failed'):
                    await dispatch_body(None)
            else:
                with anyio.CancelScope() as scope:
                    await dispatch_body(scope)
        dispatches = [step for step in read_trajectory(recorder.path)['steps']
                      if step.get('llm_call_count') == 0 and 'dispatch_id' in (step.get('extra') or {})]
        assert len(dispatches) == 1, ending
        status = dispatches[0]['extra']
        if ending == 'empty-error':
            assert (status['dispatch_status'], status['reason_code']) == ('failed', 'uncaught_exception')
            assert status['attempted_count'] == 1 and status['completed_count'] == 0
        else:
            assert (status['dispatch_status'], status['reason_code']) == ('cancelled', 'cancelled')


async def test_seal_failure_is_optional_and_reads_back_as_partial(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A failed seal warns once, keeps the run going and publishes the accepted prefix as partial."""
    warnings: list[str] = []
    snapshots: list[RunWriteSnapshot] = []
    monkeypatch.setattr('daydream.ui.print_warning', lambda _console, message: warnings.append(message))
    recorder = make_recorder(tmp_path, on_write=lambda _rec, snapshot: snapshots.append(snapshot))

    def fail(*args: Any, **kwargs: Any) -> Any:
        raise PermissionError('denied')

    async with recorder:
        async with recorder.invocation(phase=DaydreamPhase.REVIEW) as invocation:
            observe_text_and_result(invocation, 'retained response')
        monkeypatch.setattr('os.fsync', fail)
    assert len(warnings) == 1 and 'Evidence write failed (PermissionError)' in warnings[0]
    snapshot, = snapshots
    assert snapshot.status == 'partial'
    view = snapshot.documents[0].validated(recorder.session_id)[1]
    assert view['extra']['partial'] is True and 'run_ended_at' not in view['extra']
    assert [step['message'] for step in _agent_steps(view)] == ['retained response']


_REAL_TEXT_POLICY = redaction_mod._redact_plain


def _boom(text: str, literals: Any = ()) -> str:
    """Fail the shared text policy on secret leaves only, as a regex fault would."""
    if "secret" in text or "fail-canary" in text:
        raise RuntimeError("boom")
    return _REAL_TEXT_POLICY(text, literals)


UNICODE_TEXT = 'caf\u00e9 \U0001f600 \u2028\x00'
HOST_NAME = 'caf\udce9'  # A host value from an undecodable file name keeps a lone surrogate.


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
    queued = '{"type":"oauth","access":"opaque-queued-canary"}'
    snapshots: list[RunWriteSnapshot] = []
    root = make_recorder(tmp_path, on_write=lambda _rec, snapshot: snapshots.append(snapshot))
    root.record_profile(schema_version=1, name=HOST_NAME, source_kind='file', digest='d' * 64)
    async with root:
        async with dispatch_scope(root, phase=DaydreamPhase.DEEP,
            descriptors=[label, second_label, queued]) as dispatch:
            async with fork_scope(root, label, dispatch) as parent:
                flush_active_signal_recorders()
                assert len(snapshots[-1].documents) == 2  # Entered forks exist before their first invocation.
                async with parent.invocation(phase=DaydreamPhase.REVIEW) as invocation:
                    flush_active_signal_recorders()
                    first = snapshots[-1]
                    frozen = tuple(document.read_bytes() for document in first.documents)
                    assert len(first.documents) == 2
                    for document in first.documents:
                        payload = document.validated(root.session_id)[1]
                        assert payload['steps'] == []  # Evidence never invents a step for an empty snapshot.
                        assert payload['extra']['snapshot_at'] == first.cutoff_at
                        assert 'total_prompt_tokens' not in payload['final_metrics']
                    active = read_trajectory(first.documents[1])['extra']['subtrajectories'][0]
                    assert active['ended_at'] is None and active['step_ids'] == []
                    secret = '{"type":"oauth","access":"opaque-event-canary"}'
                    split = secret.index('opaque-event-canary') + len('opaque-event-canary')
                    invocation.observe(TextEvent(secret[:split]))
                    flush_active_signal_recorders()
                    interrupted = snapshots[-1]
                    interrupted_bytes = tuple(document.read_bytes() for document in interrupted.documents)
                    assert b'opaque-event-canary' not in b''.join(interrupted_bytes)
                    invocation.observe(TextEvent(secret[split:]))
                    events: list[AgentEvent] = [ToolStartEvent('private', 'Inspect',
                        {'type': 'api_key', 'key': 'opaque-input-canary'}), ToolResultEvent('private', secret, False),
                        RequestEvent(prompt='Private prompt', controls=_PI_CONTROLS,
                            model_name='sk-request-canary', provider_name='public-provider', reasoning_effort='medium'),
                        UsageEvent("total", TokenUsage(0, None, 0), cost_usd=1.5e-05),
                        TurnEndEvent()]
                    for event in events:
                        invocation.observe(event)
                    async with fork_scope(parent, 'completed-leaf') as leaf:
                        async with leaf.invocation(phase=DaydreamPhase.REVIEW) as inner:
                            observe_text_and_result(inner, 'completed nested evidence')
                    completed_bytes = leaf.path.read_bytes()
                    async with fork_scope(root, second_label, dispatch) as second:
                        async with second.invocation(phase=DaydreamPhase.REVIEW):
                            flush_active_signal_recorders()
                            previous = snapshots[-1]
                            flush_active_signal_recorders()
                            assert snapshots[-1].cutoff_at == previous.cutoff_at
                            invocation.observe_user_step(prompt=UNICODE_TEXT)  # Later context, same membership.
                            flush_active_signal_recorders()
                            snapshot = snapshots[-1]
                            assert snapshot.cutoff_at != previous.cutoff_at
                            documents = {document.trajectory_id: document for document in snapshot.documents}
                            assert set(documents) == {root.trajectory_id, parent.trajectory_id, leaf.trajectory_id,
                                                      second.trajectory_id}
                            assert parent.trajectory_id != second.trajectory_id and parent.path != second.path
                            assert (parent.descriptor != label) == private
                            assert (second.descriptor != second_label) == private
                            for document in snapshot.documents:
                                raw = document.read_bytes()
                                payload = document.validated(root.session_id)[1]
                                assert raw.isascii() and '-canary' not in raw.decode()
                                if document.trajectory_id != leaf.trajectory_id:
                                    assert (payload['extra']['snapshot_at'], payload['extra']['partial']) == (
                                        snapshot.cutoff_at, True)
                                    assert document.path.read_bytes() == raw  # Nothing follows the snapshot yet.
                                for entry in payload.get('extra', {}).get('subtrajectories', []):
                                    if reference := entry.get('sibling_trajectory_ref'):
                                        target = documents[entry['trajectory_id']]
                                        logical = target.path.relative_to(tmp_path / '.daydream').as_posix()
                                        assert logical == reference
                            # Standalone writes exact bytes.
                            assert documents[leaf.trajectory_id].read_bytes() == completed_bytes
                            partial = read_trajectory(documents[parent.trajectory_id])
                            assert partial['final_metrics']['total_prompt_tokens'] == 0
                            assert 'total_completion_tokens' not in partial['final_metrics']
                            assert partial['final_metrics']['total_cost_usd'] == 1.5e-05
                            assert partial['steps'][-1]['message'] == UNICODE_TEXT
                            assert tuple(document.read_bytes() for document in first.documents) == frozen
                            assert '-canary' not in str(parent.path) + str(second.path)
                            with pytest.raises(AttributeError):
                                setattr(snapshot, 'cutoff_at', 'changed')
                            assert dispatch is not None
                            extra = read_trajectory(documents[root.trajectory_id])['extra']
                            assert extra['profile_name'] == HOST_NAME
                            plan, = extra['active_dispatches']
                            assert plan['dispatch_id'] == dispatch.dispatch_id
                            assert plan['planned_descriptors'][:2] == [
                                parent.descriptor if planned is None else planned, second.descriptor]
                            assert len(plan['queued_descriptors']) == 1 and '-canary' not in json.dumps(plan)
                            assert plan['attempted_count'] == 2 and plan['completed_count'] == 0
    assert tuple(document.read_bytes() for document in interrupted.documents) == interrupted_bytes
    final_parent = read_trajectory(parent.path)
    message = next(step['message'] for step in final_parent['steps'] if step['source'] == 'agent')
    assert json.loads(message)['type'] == 'oauth'  # Snapshot redaction must not mutate the live text buffer.
    usage = root.usage.usage()
    requests = [request for invocation in read_trajectory(parent.path)['extra']['subtrajectories']
                for request in invocation.get('requests', [])]
    assert usage['prompt_tokens'] == usage['cached_tokens'] == 0 and 'completion_tokens' not in usage
    assert len(requests) == 1 and requests[0]['backend'] == 'pi' and requests[0]['controls']['read_only']
    assert requests[0]['provider'] == 'public-provider' and requests[0]['reasoning_effort'] == 'medium'
    assert 'context_sha256' not in requests[0]
    assert 'system_prompt_sha256' not in requests[0]
    assert 'tools_sha256' not in requests[0]
    assert 'request_contexts' not in final_parent['extra']
    final_bytes = parent.path.read_text() + root.path.read_text()
    assert '-canary' not in json.dumps(requests) + final_bytes


# Fork / Sibling / Continuation tests (Phase 3, SUBA-01..09)


async def test_fork_paths_confine_public_descriptors(tmp_path: Path) -> None:
    label = '   '
    root = make_recorder(tmp_path)
    async with root:
        with pytest.raises(ValueError, match='empty slug'):
            async with fork_scope(root, label):
                pass


async def test_fork_write_failure_degrades_to_truthful_incomplete_capture(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A child that cannot seal keeps no reference, restores its parent, and marks the run partial."""
    snapshots: list[RunWriteSnapshot] = []
    recorder = make_recorder(tmp_path, on_write=lambda _rec, snapshot: snapshots.append(snapshot))
    warnings_emitted: list[str] = []

    async with recorder:
        async with recorder.invocation(phase=DaydreamPhase.REVIEW) as inv:
            observe_text_and_result(inv)
        with patch("daydream.ui.print_warning", lambda _console, message: warnings_emitted.append(message)):
            async with fork_scope(recorder, "fail-child") as child:
                async with child.invocation(phase=DaydreamPhase.FIX) as inv:
                    inv.observe(UsageEvent("turn", TokenUsage(5, 1), message_id="lost"))
                    observe_text_and_result(inv)
                journal, fsync = child.journal, os.fsync

                def denied(fd: int) -> None:
                    if fd == journal._fd:
                        raise OSError("disk full")
                    fsync(fd)

                monkeypatch.setattr(os, "fsync", denied)

        assert get_current_recorder() is recorder
        # A failed child's usage does not fold, in total or in its phase's share.
        assert (recorder.usage.prompt, recorder.usage.phases) == (None, {})
        flush_active_signal_recorders()
        assert [document.trajectory_id for document in snapshots[-1].documents] == [recorder.trajectory_id]

    assert any("Sibling evidence write failed" in m for m in warnings_emitted)
    final = snapshots[-1]
    assert final.status == "partial"
    root = final.documents[0].validated(recorder.session_id)[1]
    assert root["extra"]["partial"] is True and root["extra"]["snapshot_at"] == root["extra"]["run_ended_at"]
    seal = read_journal(recorder.path.read_bytes()).seal
    assert seal is not None and seal.failed_documents == [child.trajectory_id]
    assert journal.failure == "OSError" and not read_journal(child.path.read_bytes()).complete


# write_partial tests (CLI-03, D-07 SIGINT partial flush)


async def test_partial_writes_preserve_live_state_and_joined_steps(tmp_path: Path) -> None:
    snapshots: list[RunWriteSnapshot] = []
    root = make_recorder(tmp_path, on_write=lambda _rec, snapshot: snapshots.append(snapshot))
    async with root:
        async with root.invocation(phase=DaydreamPhase.REVIEW) as invocation:
            invocation.observe_user_step(prompt='retained prompt')
            invocation.observe(ToolStartEvent(id='pending', name='Read', input={'file_path': 'a.py'}))
            flush_active_signal_recorders()
            first = snapshots[-1].documents[0].validated(root.session_id)[1]
        flush_active_signal_recorders()
        joined_snapshot = snapshots[-1]
        flush_active_signal_recorders()
        assert snapshots[-1] == joined_snapshot  # No new evidence republishes the same snapshot.
        joined = joined_snapshot.documents[0].validated(root.session_id)[1]
    final = read_trajectory(root.path)
    assert len(joined['steps']) == len(final['steps'])
    for document in (first, joined, final):
        observation, = _agent_steps(document)[0]['observation']['results']
        assert observation == {'content': INCOMPLETE_CONTENT,
                               'extra': {'is_error': True, 'status': 'interrupted'}}


def _snapshot_count(recorder: EvidenceRecorder) -> int:
    """Signal snapshots appended to one document."""
    return sum(isinstance(record, SnapshotRecord) for record in read_journal(recorder.path.read_bytes()).records)


async def _hold_fork(
    parent: EvidenceRecorder, descriptor: str, marker: str, entered: anyio.Event, release: anyio.Event,
    children: dict[str, EvidenceRecorder],
) -> None:
    """Hold one public fork invocation open across a signal-flush barrier."""
    async with fork_scope(parent, descriptor) as child:
        children[descriptor] = child
        async with child.invocation(phase=DaydreamPhase.REVIEW) as inv:
            assert get_current_recorder() is child
            observe_text_and_result(inv, marker)
            entered.set()
            await release.wait()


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
            root_inv.observe(RequestEvent(
                prompt="p", system_prompt="pending-signal-prompt", tools=None,
                controls=_PI_CONTROLS,
            ))
            # Holding the non-reentrant journal lock simulates a signal arriving mid-write:
            # signal flush must return non-blockingly without deadlocking or dropping the pending context.
            with root.journal._lock:
                flush_active_signal_recorders()
            assert snapshots == [] and warnings == []
            observe_text_and_result(root_inv, "root-done")
        root_view = read_document_view(root.path.read_bytes())
        assert [ctx["system_prompt"] for ctx in root_view["extra"]["request_contexts"].values()] == [
            "pending-signal-prompt"
        ]
        async with fork_scope(root, 'active-child') as child:
            async with child.invocation(phase=DaydreamPhase.REVIEW) as invocation:
                invocation.observe(TextEvent('valid previous evidence'))
                flush_active_signal_recorders()
                previous = snapshots[-1]
                saved = {document.trajectory_id: document.read_bytes() for document in previous.documents}

                def fail() -> Any:
                    raise RuntimeError('document preparation failed')

                invocation.observe(TextEvent(' later evidence'))
                with monkeypatch.context() as patcher:
                    patcher.setattr('daydream.evidence.recorder.redact_value', lambda value: fail())
                    flush_active_signal_recorders()
                assert snapshots == [previous] and len(warnings) == 1
                flush_active_signal_recorders()
                current = snapshots[-1]
                assert current.cutoff_at != previous.cutoff_at
                assert {document.trajectory_id for document in current.documents} == {
                    root.trajectory_id, child.trajectory_id}
                for document in current.documents:
                    payload = document.validated(root.session_id)[1]
                    assert payload['extra']['snapshot_at'] == current.cutoff_at
                assert all(document.path.read_bytes() == document.read_bytes() for document in current.documents)
                assert {document.trajectory_id: document.read_bytes() for document in previous.documents} == saved

                # A fork whose journal failed at open has accepted nothing: a partial flush omits it.
                def refuse(*_args: Any, **_kwargs: Any) -> int:
                    raise OSError("disk full")

                with monkeypatch.context() as patcher:
                    patcher.setattr("daydream.evidence.journal.os.open", refuse)
                    async with fork_scope(child, "unwritable") as unwritable:
                        flush_active_signal_recorders()
                assert unwritable.trajectory_id not in {document.trajectory_id for document in snapshots[-1].documents}
                assert all(document.validated(root.session_id)[1] for document in snapshots[-1].documents)


@pytest.mark.parametrize("exit_on", ["body", "final-write"])
async def test_signal_flush_excludes_exited_child(tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
                                                  exit_on: str) -> None:
    """A child that exits, even through a BaseException from its own seal, takes no later snapshot."""
    recorder = make_recorder(tmp_path)

    def fail_final_write() -> None:
        raise SystemExit(23)

    async with recorder:
        async with recorder.invocation(phase=DaydreamPhase.REVIEW) as inv:
            observe_text_and_result(inv, "ROOT_ONLY")
        with pytest.raises(SystemExit) as exc:
            async with fork_scope(recorder, f"exited-{exit_on}") as child:
                async with child.invocation(phase=DaydreamPhase.REVIEW) as inv:
                    observe_text_and_result(inv, "EXITED_CHILD_ONLY")
                if exit_on == "body":
                    raise SystemExit(17)
                monkeypatch.setattr(child, "write_final", fail_final_write)
        assert exc.value.code == (17 if exit_on == "body" else 23)
        flush_active_signal_recorders()
        assert _snapshot_count(recorder) == 1
        assert _snapshot_count(child) == 0


async def test_signal_handler_flushes_siblings_despite_a_writer_failure(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """One sibling's failed write marks only that document incomplete; the others take the snapshot."""
    signum = signal.SIGTERM
    snapshots: list[RunWriteSnapshot] = []
    recorder = make_recorder(tmp_path, on_write=lambda _rec, snapshot: snapshots.append(snapshot))
    # The second label keeps a lone surrogate from an undecodable file name; the flush still never raises.
    entered = {name: anyio.Event() for name in ('signal-a', 'signal-b-caf\udce9')}
    release = {name: anyio.Event() for name in entered}
    children: dict[str, EvidenceRecorder] = {}
    writes = os.write
    warnings: list[str] = []
    async with recorder:
        async with recorder.invocation(phase=DaydreamPhase.REVIEW) as inv:
            observe_text_and_result(inv, 'ROOT_ONLY')
        async with anyio.create_task_group() as group:
            for name in entered:
                group.start_soon(_hold_fork, recorder, name, name, entered[name], release[name], children)
                await entered[name].wait()
            failed = children['signal-a'].journal

            def write(fd: int, data: Any) -> int:
                if fd == failed._fd:
                    raise PermissionError('denied sibling')
                return writes(fd, data)

            monkeypatch.setattr(os, 'write', write)
            monkeypatch.setattr('daydream.ui.print_warning', lambda _console, message: warnings.append(message))
            try:
                with pytest.raises(KeyboardInterrupt):
                    _signal_handler(signum, None)
                snapshot, = snapshots
                assert snapshot.status == 'partial' and len(snapshot.documents) == 3
                for document in snapshot.documents:
                    view = document.validated(recorder.session_id)[1]
                    taken = view['extra'].get('snapshot_at') == snapshot.cutoff_at
                    assert taken == (document.trajectory_id != children['signal-a'].trajectory_id)
                assert failed.failure == 'PermissionError' and len(warnings) == 1
            finally:
                for event in release.values():
                    event.set()


async def test_explicit_document_writer_failure_never_replaces_primary(tmp_path: Path) -> None:
    """A failing explicit-path document writer during finalization never replaces the body's primary error."""
    def writer(document: TrajectoryDocumentReference, status: str) -> TrajectoryDocumentReference:
        raise OSError('secondary writer failure')

    recorder = make_recorder(tmp_path, document_writer=writer, explicit_path=True)
    primary = RuntimeError('authoritative body failure')
    propagated: RuntimeError | None = None
    try:
        async with recorder:
            async with recorder.invocation(phase=DaydreamPhase.REVIEW) as invocation:
                observe_text_and_result(invocation, 'retained evidence')
            raise primary
    except RuntimeError as caught:
        propagated = caught
    assert propagated is primary
    assert any('evidence finalization' in note for note in primary.__notes__)


async def test_request_context_deduplication_redaction_digests_and_forks(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """daydream.request.context deduplicates per document using post-redaction SHA-256 digests."""
    raw_prompt = "System guidance OPENAI_API_KEY=sk-ctx-prompt-canary"
    raw_tools = [
        {"name": "read", "description": "Read Authorization: Bearer sk-ctx-tool-canary",
         "parameters": {"type": "object"}},
    ]
    modified_tools = [
        {"name": "read", "description": "Read Authorization: Bearer sk-ctx-tool-canary",
         "parameters": {"type": "object"}},
        {"name": "find", "description": "Find files", "parameters": {"type": "object"}},
    ]

    # Pre-redaction digests must never match recorded content-addressed keys.
    pre_prompt_sha = hashlib.sha256(raw_prompt.encode("utf-8")).hexdigest()
    pre_tools_sha = hashlib.sha256(canonical_json(raw_tools).encode("utf-8")).hexdigest()

    recorder = make_recorder(tmp_path / "main")
    async with recorder:
        async with recorder.invocation(phase=DaydreamPhase.REVIEW) as inv1:
            inv1.observe(RequestEvent(prompt="p1", system_prompt=raw_prompt, tools=raw_tools,
                                      controls=_PI_CONTROLS))
            inv1.observe(RequestEvent(prompt="p2", system_prompt=raw_prompt, tools=raw_tools,
                                      controls=_PI_CONTROLS))
            observe_text_and_result(inv1, "turn 1")
        async with recorder.invocation(phase=DaydreamPhase.FIX) as inv2:
            inv2.observe(RequestEvent(prompt="p3", system_prompt=raw_prompt, tools=raw_tools,
                                      controls=_PI_CONTROLS))
            inv2.observe(RequestEvent(prompt="p4", system_prompt=raw_prompt, tools=modified_tools,
                                      controls=_PI_CONTROLS))
            observe_text_and_result(inv2, "turn 2")
        async with fork_scope(recorder, "child") as child:
            async with child.invocation(phase=DaydreamPhase.REVIEW) as child_inv:
                child_inv.observe(RequestEvent(prompt="cp1", system_prompt=raw_prompt, tools=raw_tools,
                                               controls=_PI_CONTROLS))
                child_inv.observe(RequestEvent(prompt="cp2", system_prompt=raw_prompt, tools=raw_tools,
                                               controls=_PI_CONTROLS))
                observe_text_and_result(child_inv, "child turn")

    root_raw = recorder.path.read_bytes()
    assert b"sk-ctx-prompt-canary" not in root_raw and b"sk-ctx-tool-canary" not in root_raw
    root_ctx_records = [r for r in read_journal(root_raw).records if isinstance(r, RequestContextRecord)]
    assert len(root_ctx_records) == 2

    root_view = read_document_view(root_raw)
    contexts = root_view["extra"]["request_contexts"]
    assert len(contexts) == 2

    reqs_inv1 = root_view["extra"]["subtrajectories"][0]["requests"]
    reqs_inv2 = root_view["extra"]["subtrajectories"][1]["requests"]
    assert len(reqs_inv1) == 2 and len(reqs_inv2) == 2
    assert reqs_inv1[0]["redacted"] is True
    assert reqs_inv1[0]["redacted_surfaces"] == ["system_prompt", "tools"]
    assert "redaction_failed" not in reqs_inv1[0]
    assert reqs_inv1[0]["context_sha256"] == reqs_inv1[1]["context_sha256"] == reqs_inv2[0]["context_sha256"]
    assert reqs_inv1[0]["system_prompt_sha256"] == reqs_inv2[1]["system_prompt_sha256"]
    assert reqs_inv1[0]["context_sha256"] != reqs_inv2[1]["context_sha256"]
    assert reqs_inv1[0]["tools_sha256"] != reqs_inv2[1]["tools_sha256"]

    first_ctx = contexts[reqs_inv1[0]["context_sha256"]]
    assert first_ctx["extra"] == {"redacted": True, "redacted_surfaces": ["system_prompt", "tools"]}
    expected_prompt_sha = hashlib.sha256(first_ctx["system_prompt"].encode("utf-8")).hexdigest()
    expected_tools_sha = hashlib.sha256(canonical_json(first_ctx["tools"]).encode("utf-8")).hexdigest()
    expected_ctx_sha = hashlib.sha256(
        canonical_json({"system_prompt": first_ctx["system_prompt"], "tools": first_ctx["tools"]}).encode("utf-8")
    ).hexdigest()
    assert first_ctx["system_prompt_sha256"] == expected_prompt_sha != pre_prompt_sha
    assert first_ctx["tools_sha256"] == expected_tools_sha != pre_tools_sha
    assert first_ctx["context_sha256"] == expected_ctx_sha

    # Child fork emits its own single daydream.request.context record for the repeated pair.
    child_raw = child.path.read_bytes()
    child_ctx_records = [r for r in read_journal(child_raw).records if isinstance(r, RequestContextRecord)]
    assert len(child_ctx_records) == 1
    child_view = read_document_view(child_raw)
    assert list(child_view["extra"]["request_contexts"]) == [expected_ctx_sha]

    # Empty (system_prompt=None, tools=None) emits zero context records and preserves requests[] shape.
    empty_rec = make_recorder(tmp_path / "empty")
    async with empty_rec:
        async with empty_rec.invocation(phase=DaydreamPhase.REVIEW) as empty_inv:
            empty_inv.observe(RequestEvent(prompt="p", system_prompt=None, tools=None,
                                           controls=_PI_CONTROLS))
            observe_text_and_result(empty_inv, "done")
    empty_raw = empty_rec.path.read_bytes()
    assert [r for r in read_journal(empty_raw).records if isinstance(r, RequestContextRecord)] == []
    empty_view = read_document_view(empty_raw)
    assert "request_contexts" not in empty_view["extra"]
    empty_req = empty_view["extra"]["subtrajectories"][0]["requests"][0]
    assert "context_sha256" not in empty_req
    assert "system_prompt_sha256" not in empty_req
    assert "tools_sha256" not in empty_req

    # Committed-review host-token framing + non-literal code expressions keep system/user parity unflagged (#2078).
    nonce = "deadbeef0123456789abcdef01234567"
    committed_sys = f"Committed review policy.\nThis dispatch's host token: {nonce}\n"
    committed_user = f"{nonce} Begin the committed review discovery assignment.\n"
    code_reply = 'Verified `token = prompt.split(" ", 1)[0]` and `f"\\nThis dispatch\'s host token: {token}\\n"`.'
    clean_rec = make_recorder(tmp_path / "committed-clean")
    async with clean_rec:
        async with clean_rec.invocation(phase=DaydreamPhase.REVIEW) as clean_inv:
            clean_inv.observe(RequestEvent(prompt=committed_user, system_prompt=committed_sys, tools=None,
                                           controls=_PI_CONTROLS))
            observe_text_and_result(clean_inv, code_reply)
    clean_view = read_document_view(clean_rec.path.read_bytes())
    (clean_ctx,) = clean_view["extra"]["request_contexts"].values()
    clean_req = clean_view["extra"]["subtrajectories"][0]["requests"][0]
    assert clean_ctx["system_prompt"] == committed_sys
    assert "extra" not in clean_ctx and "redacted" not in clean_req and "redacted_surfaces" not in clean_req
    assert all("redacted" not in (step.get("extra") or {}) for step in clean_view["steps"])
    assert any(step["message"] == code_reply for step in clean_view["steps"])

    # Literal redacted text followed by a real secret producing the same context_sha256 preserves
    # per-request redaction provenance and merges redaction flags on the shared request_contexts entry.
    merge_rec = make_recorder(tmp_path / "merge")
    clean_tools = [{"name": "read", "description": "Authorization: Bearer [REDACTED_API_KEY]",
                    "parameters": {"type": "object"}}]
    secret_tools = [{"name": "read", "description": "Authorization: Bearer sk-merge-tool-canary",
                     "parameters": {"type": "object"}}]
    async with merge_rec:
        async with merge_rec.invocation(phase=DaydreamPhase.REVIEW) as merge_inv:
            merge_inv.observe(RequestEvent(prompt="m1", system_prompt="OPENAI_API_KEY=[REDACTED_ENV_VAR]",
                                           tools=clean_tools, controls=_PI_CONTROLS))
            merge_inv.observe(RequestEvent(prompt="m2", system_prompt="OPENAI_API_KEY=sk-merge-prompt-canary",
                                           tools=clean_tools, controls=_PI_CONTROLS))
            merge_inv.observe(RequestEvent(prompt="m3", system_prompt="OPENAI_API_KEY=[REDACTED_ENV_VAR]",
                                           tools=secret_tools, controls=_PI_CONTROLS))
            observe_text_and_result(merge_inv, "done")
    merge_raw = merge_rec.path.read_bytes()
    assert b"sk-merge-" not in merge_raw
    merge_view = read_document_view(merge_raw)
    merge_reqs = merge_view["extra"]["subtrajectories"][0]["requests"]
    assert merge_reqs[0]["context_sha256"] == merge_reqs[1]["context_sha256"] == merge_reqs[2]["context_sha256"]
    assert "redacted" not in merge_reqs[0] and "redacted_surfaces" not in merge_reqs[0]
    assert merge_reqs[1]["redacted"] is True and merge_reqs[1]["redacted_surfaces"] == ["system_prompt"]
    assert merge_reqs[2]["redacted"] is True and merge_reqs[2]["redacted_surfaces"] == ["tools"]
    (merged_ctx,) = merge_view["extra"]["request_contexts"].values()
    assert merged_ctx["extra"] == {"redacted": True, "redacted_surfaces": ["system_prompt", "tools"]}

    # Redaction failure inside request context stamps redaction_failed=True on requests[] and merges onto context.
    async def _run_fail_rec() -> bytes:
        fail_rec = make_recorder(tmp_path / "fail")
        async with fail_rec:
            async with fail_rec.invocation(phase=DaydreamPhase.REVIEW) as fail_inv:
                fail_inv.observe(RequestEvent(prompt="p0", system_prompt="[REDACTION_FAILED]", tools=None,
                                              controls=_PI_CONTROLS))
                with monkeypatch.context() as patcher:
                    patcher.setattr("daydream.redaction._redact_plain", _boom)
                    fail_inv.observe(RequestEvent(prompt="p", system_prompt="secret", tools=None,
                                                  controls=_PI_CONTROLS))
                observe_text_and_result(fail_inv, "done")
        return fail_rec.path.read_bytes()

    fail_raw = await _run_fail_rec()
    fail_view = read_document_view(fail_raw)
    fail_reqs = fail_view["extra"]["subtrajectories"][0]["requests"]
    assert fail_reqs[0]["context_sha256"] == fail_reqs[1]["context_sha256"]
    assert "redacted" not in fail_reqs[0] and "redaction_failed" not in fail_reqs[0]
    assert fail_reqs[1]["redacted"] is True
    assert fail_reqs[1]["redacted_surfaces"] == ["system_prompt"]
    assert fail_reqs[1]["redaction_failed"] is True
    (fail_ctx,) = fail_view["extra"]["request_contexts"].values()
    assert fail_ctx["system_prompt"] == "[REDACTION_FAILED]"
    assert fail_ctx["tools"] is None and fail_ctx["tools_sha256"] is None
    assert fail_ctx["extra"] == {
        "redacted": True,
        "redacted_surfaces": ["system_prompt"],
        "redaction_failed": True,
    }



async def test_late_tool_result_on_closed_step_redacts_and_merges_flags(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Late ToolResultEvent on a closed step updates extra redaction flags only when modified or failed."""
    warnings: list[str] = []
    monkeypatch.setattr("daydream.evidence.accumulator.ui.print_warning", lambda _c, msg: warnings.append(msg))
    recorder = make_recorder(tmp_path)
    async with recorder:
        async with recorder.invocation(phase=DaydreamPhase.REVIEW) as inv:
            inv.observe(TextEvent("running tools"))
            inv.observe(ToolStartEvent(id="t-clean", name="read", input={"path": "a.py"}))
            inv.observe(ToolStartEvent(id="t-secret", name="read", input={"path": "b.py"}))
            inv.observe(ToolStartEvent(id="t-overflow", name="read", input={"path": "d.py"}))
            inv.observe(ToolStartEvent(id="t-fail", name="read", input={"path": "c.py"}))
            # Compaction metadata cannot overwrite host-owned invocation_id (B6).
            inv.observe(DiagnosticEvent(
                code="pi_compaction", message="Pi native compaction_end",
                metadata={"phase": "end", "tokensBefore": 1200, "invocation_id": "forged-inv"},
            ))
            inv.observe(TurnEndEvent(
                message_id="resp-sk-secret123456", finish_reason="toolUse", provider_name="openrouter",
                duration_ms=42.5,
                generation={
                    "upstream_provider": "Fireworks",
                    "sampling": {"temperature": 0.1, "bad_nan": float("nan"), "nested": {"x": 1}},
                    "prompt_token_ids": [1, 2],
                    "token_ids": [3, 4],
                    "logprobs": [{"token": "a", "logprob": -0.5}, {"token": "sk-secret123456", "logprob": -1.2}],
                },
            ))

            # Clean late observation with invalid NaN duration_ms falls back cleanly to monotonic ns (B5).
            inv.observe(ToolResultEvent(id="t-clean", output="clean output", is_error=False, duration_ms=float("nan")))
            assert "redacted" not in inv.steps[0]["extra"]

            # Secret in late observation sets redacted=True and surfaces=["observation"]; negative duration_ms omitted.
            inv.observe(ToolResultEvent(id="t-secret", output="TOKEN=sk-late-obs-canary", is_error=False,
                                        duration_ms=-5.0))
            assert inv.steps[0]["extra"]["redacted"] is True
            assert inv.steps[0]["extra"]["redacted_surfaces"] == ["observation"]
            assert "redaction_failed" not in inv.steps[0]["extra"]

            # Huge int duration_ms (10**400) falls back to monotonic ns without OverflowError warning.
            inv.observe(ToolResultEvent(
                id="t-overflow", output="overflow-ok", is_error=False, duration_ms=10**400,
            ))
            # Failure in late observation sets redaction_failed=True without wiping prior results.
            with monkeypatch.context() as patcher:
                patcher.setattr("daydream.redaction._redact_plain", _boom)
                inv.observe(ToolResultEvent(id="t-fail", output="TOKEN=sk-late-fail-canary", is_error=False))
            assert inv.steps[0]["extra"]["redacted"] is True
            assert inv.steps[0]["extra"]["redacted_surfaces"] == ["observation"]
            assert inv.steps[0]["extra"]["redaction_failed"] is True
            inv.observe(TextEvent("overflow-turn"))
            inv.observe(TurnEndEvent(duration_ms=10**400))

    assert warnings == []
    raw = recorder.path.read_bytes()
    assert b"sk-late-obs-canary" not in raw
    assert b"sk-late-fail-canary" not in raw
    assert b"sk-secret123456" not in raw
    view = read_document_view(raw)
    step, overflow_step = view["steps"]
    results = step["observation"]["results"]
    assert [r["content"] for r in results] == [
        "clean output", "TOKEN=[REDACTED_ENV_VAR]", "overflow-ok", "[REDACTION_FAILED]",
    ]
    for res in results[:3]:
        assert "duration_ms" not in res["extra"]
        assert type(res["extra"]["duration_ns"]) is int
        assert res["extra"]["duration_ns"] >= 0
    assert "generation" not in overflow_step["extra"] and "generation_duration_ms" not in overflow_step["extra"]
    assert step["extra"]["generation_duration_ms"] == 42.5
    gen = step["extra"]["generation"]
    assert gen["duration_ns"] == 42_500_000
    assert gen["sampling"] == {"temperature": 0.1}
    assert gen["logprobs"] == [{"token": "a", "logprob": -0.5}, {"token": "[REDACTED_API_KEY]", "logprob": -1.2}]
    assert "[REDACTED" in gen["response_id"]
    compaction_ev = next(ev for ev in view["extra"]["phase_events"] if ev["event"] == "compaction")
    assert compaction_ev["metadata"]["invocation_id"] == view["extra"]["subtrajectories"][0]["invocation_id"]

    # Configured non-generic alias upgrade rewrites already-appended agent steps (via ResultEvent or UsageEvent),
    # and later multi-model steps never clobber the upgraded first model.
    up_rec = make_recorder(tmp_path / "upgrade", agent_model_name="configured-alias")
    up_rec.allow_configured_model_upgrade = True
    async with up_rec, up_rec.invocation(phase=DaydreamPhase.REVIEW) as up_inv:
        up_inv.observe(TextEvent("step-before-native-model"))
        up_inv.observe(TurnEndEvent())
        up_inv.observe(ResultEvent(structured_output=None, continuation=None, model_name="native-model-v2"))
        up_inv.observe(TextEvent("later-model-step"))
        up_inv.observe(UsageEvent("turn", TokenUsage(10, 5), model_name="native-model-v3", message_id="m-v3"))
        up_inv.observe(TurnEndEvent())
    up_view = read_document_view(up_rec.path.read_bytes())
    assert up_view["agent"]["model_name"] == "native-model-v2"
    assert [s["model_name"] for s in up_view["steps"]] == ["native-model-v2", "native-model-v3"]

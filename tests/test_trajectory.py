"""Recorder, invocation, and redactor tests use schema validity plus behavior predicates."""

from __future__ import annotations

import hashlib
import json
import math
import os
from typing import TYPE_CHECKING, Any, cast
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
from daydream.evidence.documents import flush_active_signal_recorders
from daydream.evidence.journal import read_document_view, read_journal
from daydream.evidence.lifecycle import dispatch_scope, fork_scope
from daydream.evidence.models import DaydreamPhase, LifecycleStatus, RequestContextRecord, SnapshotRecord
from daydream.evidence.recorder import EvidenceRecorder, get_current_recorder
from daydream.json_utils import canonical_json
from daydream.redaction import FAILED, RedactOutcome
from tests.harness.fake_clock import sequential_iso_clock
from tests.harness.trajectory import (
    make_recorder,
    observe_text_and_result,
    read_trajectory,
)
from tools.harbor_export.harbor import export_views

if TYPE_CHECKING:
    from collections.abc import Callable
    from pathlib import Path

    from pydantic import JsonValue

    from daydream.evidence.accumulator import AttemptAccumulator
    from daydream.evidence.documents import RunWriteSnapshot, TrajectoryDocumentReference

_PI_CONTROLS = RequestControls(backend="pi", read_only=True)


def _view(raw: bytes) -> dict[str, Any]:
    return read_document_view(raw)


def _payload(document: TrajectoryDocumentReference, session_id: str) -> dict[str, Any]:
    return document.validated(session_id)[1]


def _first_extra(inv: AttemptAccumulator) -> dict[str, Any]:
    extra = inv.steps[0]["extra"]
    assert isinstance(extra, dict)
    return extra


def _agent_steps(traj: dict[str, Any]) -> list[dict[str, Any]]:
    """The trajectory's agent-sourced steps, in order."""
    return [s for s in traj["steps"] if s["source"] == "agent"]


async def test_diagnostic_is_json_safe_redacted_and_persisted_in_arrival_order(tmp_path: Path,) -> None:
    """Diagnostics cross one fail-closed recorder privacy/type boundary."""
    secret = "sk-diagnostic123456"
    unsupported: Any = object()
    inv, steps = await _record_events(tmp_path,
        DiagnosticEvent(code=secret, message=f"API_KEY={secret}",
            metadata={"nested": {secret: f"TOKEN={secret}", "api_key": secret}, "unsupported": unsupported,
                "unsupported_key": cast("JsonValue", {42: "retained safely"}), "non_finite": float("nan"),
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
    assert steps[0]["metrics"]["prompt_tokens"] == 7
    assert steps[0]["metrics"]["completion_tokens"] == 4
    assert steps[1]["llm_call_count"] == 0
    assert steps[1]["message"] == ""
    assert "metrics" not in steps[1]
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

    monkeypatch.setattr("daydream.evidence.steps.redact",
                        lambda _value: RedactOutcome(FAILED, changed=True, failed=True))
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
    async with recorder, recorder.invocation(phase=DaydreamPhase.REVIEW) as inv:
        for event in events:
            inv.observe(event)
    return inv, inv.steps


INCOMPLETE_CONTENT = "[interrupted: call did not complete before invocation ended]"


async def test_dispatch_failure_is_caught_and_run_continues(
    recorder: EvidenceRecorder, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Behavior 6: Recorder boundary catches dispatch exceptions; run continues."""
    async with recorder, recorder.invocation(phase=DaydreamPhase.REVIEW) as inv:
        inv.observe(TextEvent(text="before-failure"))

        # Force a single dispatch failure on the next observe().
        failures = iter([RuntimeError("simulated dispatch failure")])

        def boom(_self: AttemptAccumulator, _event: AgentEvent) -> None:
            if (failure := next(failures, None)) is not None:
                raise failure

        monkeypatch.setattr("daydream.evidence.accumulator.AttemptAccumulator._identity", boom)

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

        async def dispatch_body(scope: anyio.CancelScope | None, *, recorder: EvidenceRecorder = recorder,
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
            assert status['attempted_count'] == 1
            assert status['completed_count'] == 0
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

    def fail(_fd: int) -> None:
        raise PermissionError('denied')

    async with recorder:
        async with recorder.invocation(phase=DaydreamPhase.REVIEW) as invocation:
            observe_text_and_result(invocation, 'retained response')
        monkeypatch.setattr('os.fsync', fail)
    assert len(warnings) == 1
    assert 'Evidence write failed (PermissionError)' in warnings[0]
    snapshot, = snapshots
    assert snapshot.status == 'partial'
    view = _payload(snapshot.documents[0], recorder.session_id)
    assert view['extra']['partial'] is True
    assert 'run_ended_at' not in view['extra']
    assert [step['message'] for step in _agent_steps(view)] == ['retained response']


_REAL_TEXT_POLICY: Callable[[str, tuple[str, ...]], str] = vars(redaction_mod)["_redact_plain"]


def _boom(text: str, literals: tuple[str, ...] = ()) -> str:
    """Fail the shared text policy on secret leaves only, as a regex fault would."""
    if "secret" in text or "fail-canary" in text:
        raise RuntimeError("boom")
    return _REAL_TEXT_POLICY(text, literals)


def _check_empty_snapshot(first: RunWriteSnapshot, session_id: str) -> None:
    """An entered fork's first snapshot has no invented steps or totals and an open invocation."""
    assert len(first.documents) == 2
    for document in first.documents:
        payload = _payload(document, session_id)
        assert payload['steps'] == []  # Evidence never invents a step for an empty snapshot.
        assert payload['extra']['snapshot_at'] == first.cutoff_at
        assert 'total_prompt_tokens' not in payload['final_metrics']
    active = read_trajectory(first.documents[1])['extra']['subtrajectories'][0]
    assert (active['ended_at'], active['step_ids']) == (None, [])


def _split_secret_turn(invocation: AttemptAccumulator, snapshots: list[RunWriteSnapshot],
                       ) -> tuple[RunWriteSnapshot, tuple[bytes, ...]]:
    """Flush mid-secret: the snapshot never holds the secret's prefix; then finish the private turn."""
    secret = '{"type":"oauth","access":"opaque-event-canary"}'
    split = secret.index('opaque-event-canary') + len('opaque-event-canary')
    invocation.observe(TextEvent(secret[:split]))
    flush_active_signal_recorders()
    interrupted = snapshots[-1]
    interrupted_bytes = tuple(document.read_bytes() for document in interrupted.documents)
    assert b'opaque-event-canary' not in b''.join(interrupted_bytes)
    invocation.observe(TextEvent(secret[split:]))
    for event in _private_turn(secret):
        invocation.observe(event)
    return interrupted, interrupted_bytes


def _check_active_plan(extra: dict[str, Any], dispatch_id: str, entered: list[str]) -> None:
    """The root's snapshot names the host profile and one secret-free active plan with a queued descriptor."""
    assert extra['profile_name'] == HOST_NAME
    plan, = extra['active_dispatches']
    assert plan == {**plan, 'dispatch_id': dispatch_id, 'attempted_count': 2, 'completed_count': 0,
                    'planned_descriptors': [*entered, *plan['queued_descriptors']]}
    assert len(plan['queued_descriptors']) == 1
    assert '-canary' not in json.dumps(plan)


def _private_turn(secret: str) -> list[AgentEvent]:
    return [ToolStartEvent('private', 'Inspect', {'type': 'api_key', 'key': 'opaque-input-canary'}),
            ToolResultEvent('private', secret, is_error=False),
            RequestEvent(prompt='Private prompt', controls=_PI_CONTROLS, model_name='sk-request-canary',
                         provider_name='public-provider', reasoning_effort='medium'),
            UsageEvent("total", TokenUsage(0, None, 0), cost_usd=1.5e-05), TurnEndEvent()]


def _check_final_parent(root: EvidenceRecorder, parent: EvidenceRecorder) -> None:
    """The sealed parent keeps the live text, public request identity and no request contexts or secrets."""
    final_parent = read_trajectory(parent.path)
    message = next(step['message'] for step in final_parent['steps'] if step['source'] == 'agent')
    assert json.loads(message)['type'] == 'oauth'  # Snapshot redaction must not mutate the live text buffer.
    usage = root.usage.usage()
    assert usage['prompt_tokens'] == usage['cached_tokens'] == 0
    assert 'completion_tokens' not in usage
    assert 'request_contexts' not in final_parent['extra']
    request, = [request for invocation in final_parent['extra']['subtrajectories']
                for request in invocation.get('requests', [])]
    assert request == {**request, 'backend': 'pi', 'provider': 'public-provider', 'reasoning_effort': 'medium'}
    assert request['controls']['read_only']
    assert not {'context_sha256', 'system_prompt_sha256', 'tools_sha256'} & request.keys()
    requests = [request]
    final_bytes = parent.path.read_text() + root.path.read_text()
    assert '-canary' not in json.dumps(requests) + final_bytes


def _check_partial_documents(snapshot: RunWriteSnapshot, session_id: str, leaf_id: str, live_root: Path) -> None:
    """Every snapshot document is ASCII and secret-free; non-leaf documents end at the cutoff as partial."""
    documents = {document.trajectory_id: document for document in snapshot.documents}
    for document in snapshot.documents:
        raw = document.read_bytes()
        payload = _payload(document, session_id)
        assert raw.isascii()
        assert '-canary' not in raw.decode()
        if document.trajectory_id != leaf_id:
            assert (payload['extra']['snapshot_at'], payload['extra']['partial']) == (snapshot.cutoff_at, True)
            assert document.path.read_bytes() == raw  # Nothing follows the snapshot yet.
        for entry in payload.get('extra', {}).get('subtrajectories', []):
            if reference := entry.get('sibling_trajectory_ref'):
                assert documents[entry['trajectory_id']].path.relative_to(live_root).as_posix() == reference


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
    snapshots: list[RunWriteSnapshot] = []
    root = make_recorder(tmp_path, on_write=lambda _rec, snapshot: snapshots.append(snapshot))
    root.record_profile(schema_version=1, name=HOST_NAME, source_kind='file', digest='d' * 64)
    async with root, dispatch_scope(root, phase=DaydreamPhase.DEEP,
        descriptors=[label, second_label, '{"type":"oauth","access":"opaque-queued-canary"}']) as dispatch, \
            fork_scope(root, label, dispatch) as parent:
        flush_active_signal_recorders()
        assert len(snapshots[-1].documents) == 2  # Entered forks exist before their first invocation.
        async with parent.invocation(phase=DaydreamPhase.REVIEW) as invocation:
            flush_active_signal_recorders()
            _check_empty_snapshot(snapshots[-1], root.session_id)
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
                    invocation.observe_user_step(prompt=UNICODE_TEXT)  # Later context, same membership.
                    flush_active_signal_recorders()
                    snapshot = snapshots[-1]
                    assert snapshot.cutoff_at != previous.cutoff_at
                    documents = {document.trajectory_id: document for document in snapshot.documents}
                    assert set(documents) == {root.trajectory_id, parent.trajectory_id, leaf.trajectory_id,
                                              second.trajectory_id}
                    assert (parent.descriptor != label, second.descriptor != second_label) == (private, private)
                    _check_partial_documents(snapshot, root.session_id, leaf.trajectory_id, tmp_path / '.daydream')
                    # Standalone writes exact bytes.
                    assert documents[leaf.trajectory_id].read_bytes() == completed_bytes
                    partial = read_trajectory(documents[parent.trajectory_id])
                    metrics = partial['final_metrics']
                    assert (metrics['total_prompt_tokens'], metrics['total_cost_usd']) == (0, 1.5e-05)
                    assert 'total_completion_tokens' not in metrics
                    assert partial['steps'][-1]['message'] == UNICODE_TEXT
                    assert '-canary' not in str(parent.path) + str(second.path)
                    assert dispatch is not None
                    _check_active_plan(read_trajectory(documents[root.trajectory_id])['extra'], dispatch.dispatch_id,
                                       [parent.descriptor if planned is None else planned, second.descriptor])
    assert tuple(document.read_bytes() for document in interrupted.documents) == interrupted_bytes
    _check_final_parent(root, parent)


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
                    if _is_document(fd, journal.path):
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
    root = _payload(final.documents[0], recorder.session_id)
    assert root["extra"]["partial"] is True
    assert root["extra"]["snapshot_at"] == root["extra"]["run_ended_at"]
    seal = read_journal(recorder.path.read_bytes()).seal
    assert seal is not None
    assert seal.failed_documents == [child.trajectory_id]
    assert journal.failure == "OSError"
    assert not read_journal(child.path.read_bytes()).complete


# write_partial tests (CLI-03, D-07 SIGINT partial flush)


async def test_partial_writes_preserve_live_state_and_joined_steps(tmp_path: Path) -> None:
    snapshots: list[RunWriteSnapshot] = []
    root = make_recorder(tmp_path, on_write=lambda _rec, snapshot: snapshots.append(snapshot))
    async with root:
        async with root.invocation(phase=DaydreamPhase.REVIEW) as invocation:
            invocation.observe_user_step(prompt='retained prompt')
            invocation.observe(ToolStartEvent(id='pending', name='Read', input={'file_path': 'a.py'}))
            flush_active_signal_recorders()
            first = _payload(snapshots[-1].documents[0], root.session_id)
        flush_active_signal_recorders()
        joined_snapshot = snapshots[-1]
        flush_active_signal_recorders()
        assert snapshots[-1] == joined_snapshot  # No new evidence republishes the same snapshot.
        joined = _payload(joined_snapshot.documents[0], root.session_id)
    final = read_trajectory(root.path)
    assert len(joined['steps']) == len(final['steps'])
    for document in (first, joined, final):
        observation, = _agent_steps(document)[0]['observation']['results']
        assert observation == {'content': INCOMPLETE_CONTENT,
                               'extra': {'is_error': True, 'status': 'interrupted'}}


def _is_document(fd: int, path: Path) -> bool:
    """Whether *fd* is open on the evidence document at *path*."""
    return path.exists() and os.fstat(fd).st_ino == path.stat().st_ino


async def _check_unwritable_fork_is_omitted(parent: EvidenceRecorder, snapshots: list[RunWriteSnapshot],
                                            monkeypatch: pytest.MonkeyPatch) -> None:
    """A fork whose journal failed at open has accepted nothing: a partial flush omits it."""
    def refuse(*_args: object, **_kwargs: object) -> int:
        raise OSError("disk full")

    with monkeypatch.context() as patcher:
        patcher.setattr("daydream.evidence.journal.os.open", refuse)
        async with fork_scope(parent, "unwritable") as unwritable:
            flush_active_signal_recorders()
    assert unwritable.trajectory_id not in {document.trajectory_id for document in snapshots[-1].documents}
    assert all(_payload(document, parent.session_id) for document in snapshots[-1].documents)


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
            with vars(root.journal)["_lock"]:
                flush_active_signal_recorders()
            assert snapshots == []
            assert warnings == []
            observe_text_and_result(root_inv, "root-done")
        root_view = read_trajectory(root.path)
        assert [ctx["system_prompt"] for ctx in root_view["extra"]["request_contexts"].values()] == [
            "pending-signal-prompt"
        ]
        async with fork_scope(root, 'active-child') as child, \
                child.invocation(phase=DaydreamPhase.REVIEW) as invocation:
            invocation.observe(TextEvent('valid previous evidence'))
            flush_active_signal_recorders()
            previous = snapshots[-1]
            saved = {document.trajectory_id: document.read_bytes() for document in previous.documents}

            def fail(_value: object) -> RedactOutcome[object]:
                raise RuntimeError('document preparation failed')

            invocation.observe(TextEvent(' later evidence'))
            with monkeypatch.context() as patcher:
                patcher.setattr('daydream.evidence.recorder.redact', fail)
                flush_active_signal_recorders()
            assert snapshots == [previous]
            assert len(warnings) == 1
            flush_active_signal_recorders()
            current = snapshots[-1]
            assert current.cutoff_at != previous.cutoff_at
            assert {document.trajectory_id for document in current.documents} == {
                root.trajectory_id, child.trajectory_id}
            assert {_payload(document, root.session_id)['extra']['snapshot_at']
                    for document in current.documents} == {current.cutoff_at}
            assert all(document.path.read_bytes() == document.read_bytes() for document in current.documents)
            assert {document.trajectory_id: document.read_bytes() for document in previous.documents} == saved
            await _check_unwritable_fork_is_omitted(child, snapshots, monkeypatch)


@pytest.mark.parametrize("exit_on", ["body", "final-write"])
async def test_signal_flush_excludes_exited_child(tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
                                                  exit_on: str) -> None:
    """A child that exits, even through a BaseException from its own seal, takes no later snapshot."""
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
        assert _snapshot_count(recorder) == 1
        assert _snapshot_count(child) == 0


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


async def test_signal_handler_flushes_siblings_despite_a_writer_failure(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """One sibling's failed write marks only that document incomplete; the others take the snapshot."""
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
            for name, event in entered.items():
                group.start_soon(_hold_fork, recorder, name, name, event, release[name], children)
                await event.wait()
            failed = children['signal-a'].journal

            def write(fd: int, data: bytes) -> int:
                if _is_document(fd, failed.path):
                    raise PermissionError('denied sibling')
                return writes(fd, data)

            monkeypatch.setattr(os, 'write', write)
            monkeypatch.setattr('daydream.ui.print_warning', lambda _console, message: warnings.append(message))
            try:
                flush_active_signal_recorders()
                snapshot, = snapshots
                assert snapshot.status == 'partial'
                assert len(snapshot.documents) == 3
                for document in snapshot.documents:
                    view = _payload(document, recorder.session_id)
                    taken = view['extra'].get('snapshot_at') == snapshot.cutoff_at
                    assert taken == (document.trajectory_id != children['signal-a'].trajectory_id)
                assert failed.failure == 'PermissionError'
                assert len(warnings) == 1
            finally:
                for event in release.values():
                    event.set()


async def test_explicit_document_writer_failure_never_replaces_primary(tmp_path: Path) -> None:
    """A failing explicit-path document writer during finalization never replaces the body's primary error."""
    def writer(_document: TrajectoryDocumentReference, _status: str) -> TrajectoryDocumentReference:
        raise OSError('secondary writer failure')

    primary = RuntimeError('authoritative body failure')
    with pytest.raises(RuntimeError) as caught:
        await _fail_after_evidence(make_recorder(tmp_path, document_writer=writer, explicit_path=True), primary)
    assert caught.value is primary
    assert any('evidence finalization' in note for note in primary.__notes__)


async def _fail_after_evidence(recorder: EvidenceRecorder, error: BaseException) -> None:
    async with recorder:
        async with recorder.invocation(phase=DaydreamPhase.REVIEW) as invocation:
            observe_text_and_result(invocation, 'retained evidence')
        raise error


def _sha(value: object) -> str:
    return hashlib.sha256((value if isinstance(value, str) else canonical_json(value)).encode("utf-8")).hexdigest()


def _request(prompt: str, system_prompt: str | None, tools: list[dict[str, Any]] | None = None) -> RequestEvent:
    return RequestEvent(prompt=prompt, system_prompt=system_prompt, tools=tools, controls=_PI_CONTROLS)


def _context_records(raw: bytes) -> list[RequestContextRecord]:
    return [record for record in read_journal(raw).records if isinstance(record, RequestContextRecord)]


async def _requests_document(path: Path, *requests: RequestEvent, reply: str = "done") -> bytes:
    """One invocation observing *requests* and a reply; the sealed document's bytes."""
    recorder = make_recorder(path)
    async with recorder, recorder.invocation(phase=DaydreamPhase.REVIEW) as invocation:
        for request in requests:
            invocation.observe(request)
        observe_text_and_result(invocation, reply)
    return recorder.path.read_bytes()


async def test_request_context_deduplication_redaction_digests_and_forks(tmp_path: Path) -> None:
    """daydream.request.context deduplicates per document using post-redaction SHA-256 digests."""
    raw_prompt = "System guidance OPENAI_API_KEY=sk-ctx-prompt-canary"
    raw_tools = [{"name": "read", "description": "Read Authorization: Bearer sk-ctx-tool-canary",
                  "parameters": {"type": "object"}}]
    modified_tools = [*raw_tools, {"name": "find", "description": "Find files", "parameters": {"type": "object"}}]
    recorder = make_recorder(tmp_path / "main")
    async with recorder:
        for phase, tools in ((DaydreamPhase.REVIEW, raw_tools), (DaydreamPhase.FIX, modified_tools)):
            async with recorder.invocation(phase=phase) as invocation:
                invocation.observe(_request("p1", raw_prompt, raw_tools))
                invocation.observe(_request("p2", raw_prompt, tools))
                observe_text_and_result(invocation, "turn")
        async with fork_scope(recorder, "child") as child, \
                child.invocation(phase=DaydreamPhase.REVIEW) as child_inv:
            child_inv.observe(_request("cp1", raw_prompt, raw_tools))
            child_inv.observe(_request("cp2", raw_prompt, raw_tools))
            observe_text_and_result(child_inv, "child turn")

    root_raw = recorder.path.read_bytes()
    assert b"sk-ctx-" not in root_raw
    assert len(_context_records(root_raw)) == 2
    root_view = _view(root_raw)
    contexts = root_view["extra"]["request_contexts"]
    first, second = (invocation["requests"] for invocation in root_view["extra"]["subtrajectories"][:2])
    assert first[0] == {**first[0], "redacted": True, "redacted_surfaces": ["system_prompt", "tools"]}
    assert "redaction_failed" not in first[0]
    assert first[0]["context_sha256"] == first[1]["context_sha256"] == second[0]["context_sha256"]
    assert first[0]["system_prompt_sha256"] == second[1]["system_prompt_sha256"]
    assert first[0]["context_sha256"] != second[1]["context_sha256"]
    assert first[0]["tools_sha256"] != second[1]["tools_sha256"]
    assert len(contexts) == 2
    ctx = contexts[first[0]["context_sha256"]]
    assert ctx["extra"] == {"redacted": True, "redacted_surfaces": ["system_prompt", "tools"]}
    # Digests address the redacted content, never the raw secrets.
    assert ctx["system_prompt_sha256"] == _sha(ctx["system_prompt"]) != _sha(raw_prompt)
    assert ctx["tools_sha256"] == _sha(ctx["tools"]) != _sha(raw_tools)
    assert ctx["context_sha256"] == _sha({"system_prompt": ctx["system_prompt"], "tools": ctx["tools"]})
    # The child fork emits its own single record for the repeated pair.
    child_raw = child.path.read_bytes()
    assert len(_context_records(child_raw)) == 1
    assert list(_view(child_raw)["extra"]["request_contexts"]) == [ctx["context_sha256"]]


async def test_request_contexts_without_content_or_secrets_carry_no_flags(tmp_path: Path) -> None:
    """An empty request records no context; committed-review host-token framing stays unflagged (#2078)."""
    empty_raw = await _requests_document(tmp_path / "empty", _request("p", None))
    assert _context_records(empty_raw) == []
    empty_view = _view(empty_raw)
    assert "request_contexts" not in empty_view["extra"]
    empty_req = empty_view["extra"]["subtrajectories"][0]["requests"][0]
    assert not {"context_sha256", "system_prompt_sha256", "tools_sha256"} & empty_req.keys()

    nonce = "deadbeef0123456789abcdef01234567"
    committed_sys = f"Committed review policy.\nThis dispatch's host token: {nonce}\n"
    code_reply = 'Verified `token = prompt.split(" ", 1)[0]` and `f"\\nThis dispatch\'s host token: {token}\\n"`.'
    clean_view = _view(await _requests_document(
        tmp_path / "committed-clean", _request(f"{nonce} Begin the committed review discovery assignment.\n",
                                               committed_sys), reply=code_reply))
    (clean_ctx,) = clean_view["extra"]["request_contexts"].values()
    clean_req = clean_view["extra"]["subtrajectories"][0]["requests"][0]
    assert clean_ctx["system_prompt"] == committed_sys
    assert "extra" not in clean_ctx
    assert not {"redacted", "redacted_surfaces"} & clean_req.keys()
    assert all("redacted" not in (step.get("extra") or {}) for step in clean_view["steps"])
    assert any(step["message"] == code_reply for step in clean_view["steps"])


async def test_shared_request_context_merges_per_request_redaction_flags(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Literal redacted text and a real secret share one context; each request keeps its own provenance."""
    clean_tools = [{"name": "read", "description": "Authorization: Bearer [REDACTED_API_KEY]",
                    "parameters": {"type": "object"}}]
    secret_tools = [{"name": "read", "description": "Authorization: Bearer sk-merge-tool-canary",
                     "parameters": {"type": "object"}}]
    merge_raw = await _requests_document(
        tmp_path / "merge", _request("m1", "OPENAI_API_KEY=[REDACTED_ENV_VAR]", clean_tools),
        _request("m2", "OPENAI_API_KEY=sk-merge-prompt-canary", clean_tools),
        _request("m3", "OPENAI_API_KEY=[REDACTED_ENV_VAR]", secret_tools))
    assert b"sk-merge-" not in merge_raw
    merge_view = _view(merge_raw)
    clean, prompt, tools = merge_view["extra"]["subtrajectories"][0]["requests"]
    assert clean["context_sha256"] == prompt["context_sha256"] == tools["context_sha256"]
    assert not {"redacted", "redacted_surfaces"} & clean.keys()
    assert (prompt["redacted"], prompt["redacted_surfaces"]) == (True, ["system_prompt"])
    assert (tools["redacted"], tools["redacted_surfaces"]) == (True, ["tools"])
    (merged_ctx,) = merge_view["extra"]["request_contexts"].values()
    assert merged_ctx["extra"] == {"redacted": True, "redacted_surfaces": ["system_prompt", "tools"]}

    # A redaction failure stamps redaction_failed on its request and merges onto the shared context.
    fail_rec = make_recorder(tmp_path / "fail")
    async with fail_rec, fail_rec.invocation(phase=DaydreamPhase.REVIEW) as fail_inv:
        fail_inv.observe(_request("p0", "[REDACTION_FAILED]"))
        with monkeypatch.context() as patcher:
            patcher.setattr("daydream.redaction._redact_plain", _boom)
            fail_inv.observe(_request("p", "secret"))
        observe_text_and_result(fail_inv, "done")
    fail_view = read_trajectory(fail_rec.path)
    literal, failed = fail_view["extra"]["subtrajectories"][0]["requests"]
    assert literal["context_sha256"] == failed["context_sha256"]
    assert not {"redacted", "redaction_failed"} & literal.keys()
    flags = {"redacted": True, "redacted_surfaces": ["system_prompt"], "redaction_failed": True}
    assert failed == {**failed, **flags}
    (fail_ctx,) = fail_view["extra"]["request_contexts"].values()
    assert (fail_ctx["system_prompt"], fail_ctx["tools"], fail_ctx["tools_sha256"]) == (FAILED, None, None)
    assert fail_ctx["extra"] == flags


async def test_late_tool_result_on_closed_step_redacts_and_merges_flags(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Late ToolResultEvent on a closed step updates extra redaction flags only when modified or failed."""
    warnings: list[str] = []
    monkeypatch.setattr("daydream.evidence.accumulator.ui.print_warning", lambda _c, msg: warnings.append(msg))
    recorder = make_recorder(tmp_path)
    async with recorder, recorder.invocation(phase=DaydreamPhase.REVIEW) as inv:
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

        # Late results on the closed step: a NaN, negative or overflowing duration_ms falls back to monotonic
        # ns (B5); only a modified or failed observation adds redaction flags, and a failure keeps prior results.
        flags = []
        for event in (ToolResultEvent(id="t-clean", output="clean output", is_error=False, duration_ms=math.nan),
                      ToolResultEvent(id="t-secret", output="TOKEN=sk-late-obs-canary", is_error=False,
                                      duration_ms=-5.0),
                      ToolResultEvent(id="t-overflow", output="overflow-ok", is_error=False, duration_ms=10**400),
                      ToolResultEvent(id="t-fail", output="TOKEN=sk-late-fail-canary", is_error=False)):
            with monkeypatch.context() as patcher:
                if event.id == "t-fail":
                    patcher.setattr("daydream.redaction._redact_plain", _boom)
                inv.observe(event)
            flags.append({key: _first_extra(inv).get(key) for key in ("redacted", "redaction_failed")})
        assert flags == [{"redacted": None, "redaction_failed": None}, *[{"redacted": True, "redaction_failed": None}]
                         * 2, {"redacted": True, "redaction_failed": True}]
        assert _first_extra(inv)["redacted_surfaces"] == ["observation"]
        inv.observe(TextEvent("overflow-turn"))
        inv.observe(TurnEndEvent(duration_ms=10**400))

    assert warnings == []
    raw = recorder.path.read_bytes()
    assert not any(secret in raw for secret in (b"sk-late-obs-canary", b"sk-late-fail-canary", b"sk-secret123456"))
    view = _view(raw)
    step, overflow_step = view["steps"]
    results = step["observation"]["results"]
    assert [r["content"] for r in results] == [
        "clean output", "TOKEN=[REDACTED_ENV_VAR]", "overflow-ok", "[REDACTION_FAILED]",
    ]
    assert all("duration_ms" not in res["extra"] and type(res["extra"]["duration_ns"]) is int
               and res["extra"]["duration_ns"] >= 0 for res in results[:3])
    assert not {"generation", "generation_duration_ms"} & overflow_step["extra"].keys()
    assert step["extra"]["generation_duration_ms"] == 42.5
    gen = step["extra"]["generation"]
    assert gen["duration_ns"] == 42_500_000
    assert gen["sampling"] == {"temperature": 0.1}
    assert gen["logprobs"] == [{"token": "a", "logprob": -0.5}, {"token": "[REDACTED_API_KEY]", "logprob": -1.2}]
    assert "[REDACTED" in gen["response_id"]
    compaction_ev = next(ev for ev in view["extra"]["phase_events"] if ev["event"] == "compaction")
    assert compaction_ev["metadata"]["invocation_id"] == view["extra"]["subtrajectories"][0]["invocation_id"]


async def test_configured_alias_upgrade_relabels_appended_steps_once(tmp_path: Path) -> None:
    """A configured alias upgrade rewrites already-appended agent steps (via ResultEvent or UsageEvent);
    later multi-model steps never clobber the upgraded first model."""
    up_rec = make_recorder(tmp_path / "upgrade", agent_model_name="configured-alias")
    up_rec.allow_configured_model_upgrade = True
    async with up_rec, up_rec.invocation(phase=DaydreamPhase.REVIEW) as up_inv:
        up_inv.observe(TextEvent("step-before-native-model"))
        up_inv.observe(TurnEndEvent())
        up_inv.observe(ResultEvent(structured_output=None, continuation=None, model_name="native-model-v2"))
        up_inv.observe(TextEvent("later-model-step"))
        up_inv.observe(UsageEvent("turn", TokenUsage(10, 5), model_name="native-model-v3", message_id="m-v3"))
        up_inv.observe(TurnEndEvent())
    up_view = read_trajectory(up_rec.path)
    assert up_view["agent"]["model_name"] == "native-model-v2"
    assert [s["model_name"] for s in up_view["steps"]] == ["native-model-v2", "native-model-v3"]

"""Recorder, invocation and redaction behavior read back through sealed evidence documents."""

from __future__ import annotations

import hashlib
import json
import math
import os
from contextlib import nullcontext
from typing import TYPE_CHECKING, Any, NoReturn, cast
from unittest.mock import patch

import anyio
import pytest
from harbor.models.trajectories import Step

from daydream import redaction as redaction_mod
from daydream.agent import run_agent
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
from daydream.backends.claude import ClaudeAgentError
from daydream.evidence.journal import read_journal
from daydream.evidence.lifecycle import dispatch_scope, fork_scope
from daydream.evidence.models import DaydreamPhase, LifecycleStatus, RequestContextRecord, SnapshotRecord
from daydream.evidence.recorder import EvidenceRecorder, flush_active_signal_recorders, get_current_recorder
from daydream.json_utils import canonical_json
from daydream.redaction import FAILED, RedactOutcome
from tests.harness.backend import ScriptedBackend
from tests.harness.fake_clock import sequential_iso_clock
from tests.harness.trajectory import make_recorder, observe_text_and_result, read_trajectory

if TYPE_CHECKING:
    from collections.abc import Callable
    from pathlib import Path

    from pydantic import JsonValue

    from daydream.evidence.accumulator import AttemptAccumulator
    from daydream.evidence.journal import RunWriteSnapshot, TrajectoryDocumentReference

_PI_CONTROLS = RequestControls(backend="pi", read_only=True)
_END = ResultEvent(structured_output=None, continuation=None)


def _payload(document: TrajectoryDocumentReference, session_id: str) -> dict[str, Any]:
    return document.validated(session_id)[1]


def _agent_steps(traj: dict[str, Any]) -> list[dict[str, Any]]:
    return [s for s in traj["steps"] if s["source"] == "agent"]


async def test_diagnostics_are_json_safe_redacted_and_fail_closed(tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Diagnostics persist redacted in arrival order; a redaction failure persists only a fixed safe record."""
    secret = "sk-diagnostic123456"
    unsupported: Any = object()
    inv, steps = await _record_events(tmp_path / "ok", DiagnosticEvent(code=secret, message=f"API_KEY={secret}",
            metadata={"nested": {secret: f"TOKEN={secret}", "api_key": secret}, "unsupported": unsupported,
                      "unsupported_key": cast("JsonValue", {42: "retained safely"}), "non_finite": float("nan")}),
        DiagnosticEvent(code="second", message="safe", metadata={"count": 2}),
        UsageEvent("turn", TokenUsage(5, 3, 0), cost_usd=0.001, message_id="m1"), TurnEndEvent(message_id="m1"),
        DiagnosticEvent(code="post_turn_lifecycle", message="cleanup", metadata={"calls": 0}),
        _END, UsageEvent("turn", TokenUsage(2, 1, 0), cost_usd=0.002, message_id="m-late"))
    for step in read_trajectory(cast("EvidenceRecorder", inv.recorder).path)["steps"]:
        Step.model_validate(step)  # each recorded step is a valid ATIF step
    first, late = steps
    assert (first["llm_call_count"], first["metrics"]["prompt_tokens"], first["metrics"]["completion_tokens"]) == (
        1, 7, 4)
    assert (late["llm_call_count"], late["message"], "metrics" in late) == (0, "", False)
    assert [item["code"] for item in late["extra"]["backend_diagnostics"]] == ["post_turn_lifecycle"]
    records = first["extra"]["backend_diagnostics"]
    assert [record["code"] for record in records] == ["[REDACTED_API_KEY]", "second"]
    encoded = json.dumps(records, allow_nan=False)
    assert secret not in encoded
    assert records[0]["metadata"] == {**records[0]["metadata"], "unsupported": "[UNSUPPORTED_DIAGNOSTIC_VALUE]",
                                      "unsupported_key": {"[UNSUPPORTED_DIAGNOSTIC_KEY]": "retained safely"},
                                      "non_finite": "[UNSUPPORTED_DIAGNOSTIC_VALUE]"}

    monkeypatch.setattr("daydream.evidence.steps.redact",
                        lambda _value: RedactOutcome(FAILED, changed=True, failed=True))
    _, steps = await _record_events(tmp_path / "fail", DiagnosticEvent(code=secret, message=secret,
                                                                       metadata={"raw": secret}), _END)
    assert steps[0]["llm_call_count"] == 0
    assert steps[0]["extra"]["backend_diagnostics"] == [
        {"code": "diagnostic_redaction_failed", "message": "[DIAGNOSTIC_REDACTION_FAILED]", "metadata": {}}]


async def _record_events(tmp_path: Path, *events: AgentEvent) -> tuple[AttemptAccumulator, list[dict[str, Any]]]:
    recorder = make_recorder(tmp_path)
    async with recorder, recorder.invocation(phase=DaydreamPhase.REVIEW) as inv:
        for event in events:
            inv.observe(event)
    return inv, inv.steps


async def test_event_and_write_callback_failures_are_caught_and_run_continues(tmp_path: Path) -> None:
    """An event that raises while reduced is dropped and a raising on_write callback is isolated."""
    def on_write_boom(_recorder: EvidenceRecorder, _snapshot: RunWriteSnapshot) -> None:
        raise RuntimeError("callback exploded")

    class ExplodingText(TextEvent):
        @property
        def model_name(self) -> str:
            raise RuntimeError("simulated dispatch failure")

    recorder = make_recorder(tmp_path, on_write=on_write_boom)
    async with recorder, recorder.invocation(phase=DaydreamPhase.REVIEW) as inv:
        inv.observe(TextEvent(text="before-failure"))
        inv.observe(ExplodingText(text="will-fail"))
        observe_text_and_result(inv, "after-failure")
    (agent_step,) = _agent_steps(read_trajectory(recorder.path))
    assert agent_step["message"] == "before-failureafter-failure"


async def _dispatch_body(recorder: EvidenceRecorder, cancel: anyio.CancelScope | None) -> None:
    """Fail an empty dispatch, or finish it optimistically and then cancel it after a completed child."""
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
async def test_dispatch_body_failure_and_cancellation_own_terminal_status(tmp_path: Path, expected: tuple[str, str],
                                                                          ) -> None:
    """An escaping body exception fails the dispatch; cancellation overrides an optimistic finish."""
    recorder, cancel = make_recorder(tmp_path), expected[0] == 'cancelled'
    async with recorder:
        with anyio.CancelScope() as scope, pytest.raises(RuntimeError) if not cancel else nullcontext():
            await _dispatch_body(recorder, scope if cancel else None)
    (status,) = [step['extra'] for step in read_trajectory(recorder.path)['steps']
                 if step.get('llm_call_count') == 0 and 'dispatch_id' in (step.get('extra') or {})]
    assert (status['dispatch_status'], status['reason_code']) == expected
    assert (status['attempted_count'], status['completed_count']) == ((1, 1) if cancel else (1, 0))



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
    (warning,) = warnings
    assert 'Evidence write failed (PermissionError)' in warning
    snapshot, = snapshots
    view = _payload(snapshot.documents[0], recorder.session_id)
    assert (snapshot.status, view['extra']['partial'], 'run_ended_at' in view['extra']) == ('partial', True, False)
    assert [step['message'] for step in _agent_steps(view)] == ['retained response']


_REAL_TEXT_POLICY: Callable[[str, tuple[str, ...]], str] = vars(redaction_mod)["_redact_plain"]


def _boom(text: str, literals: tuple[str, ...] = ()) -> str:
    if "secret" in text or "fail-canary" in text:
        raise RuntimeError("boom")
    return _REAL_TEXT_POLICY(text, literals)


def _check_empty_snapshot(first: RunWriteSnapshot, session_id: str) -> None:
    assert len(first.documents) == 2
    for payload in (_payload(document, session_id) for document in first.documents):
        assert (payload['steps'], payload['extra']['snapshot_at']) == ([], first.cutoff_at)
        assert 'total_prompt_tokens' not in payload['final_metrics']
    active = read_trajectory(first.documents[1])['extra']['subtrajectories'][0]
    assert (active['ended_at'], active['step_ids']) == (None, [])


def _split_secret_turn(invocation: AttemptAccumulator, snapshots: list[RunWriteSnapshot],
                       ) -> tuple[RunWriteSnapshot, tuple[bytes, ...]]:
    secret = '{"type":"oauth","access":"opaque-event-canary"}'
    split = secret.index('opaque-event-canary') + len('opaque-event-canary')
    invocation.observe(TextEvent(secret[:split]))
    flush_active_signal_recorders()
    interrupted = snapshots[-1]
    interrupted_bytes = tuple(document.read_bytes() for document in interrupted.documents)
    assert b'opaque-event-canary' not in b''.join(interrupted_bytes)
    invocation.observe(TextEvent(secret[split:]))
    for event in (ToolStartEvent('private', 'Inspect', {'type': 'api_key', 'key': 'opaque-input-canary'}),
                  ToolResultEvent('private', secret, is_error=False),
                  RequestEvent(prompt='Private prompt', controls=_PI_CONTROLS, model_name='sk-request-canary',
                               provider_name='public-provider', reasoning_effort='medium'),
                  UsageEvent("total", TokenUsage(0, None, 0), cost_usd=1.5e-05), TurnEndEvent()):
        invocation.observe(event)
    return interrupted, interrupted_bytes


def _check_active_plan(extra: dict[str, Any], dispatch_id: str, entered: list[str]) -> None:
    assert extra['profile_name'] == HOST_NAME
    plan, = extra['active_dispatches']
    assert plan == {**plan, 'dispatch_id': dispatch_id, 'attempted_count': 2, 'completed_count': 0,
                    'planned_descriptors': [*entered, *plan['queued_descriptors']]}
    assert len(plan['queued_descriptors']) == 1
    assert '-canary' not in json.dumps(plan)



def _check_final_parent(root: EvidenceRecorder, parent: EvidenceRecorder) -> None:
    final_parent = read_trajectory(parent.path)
    message = next(step['message'] for step in final_parent['steps'] if step['source'] == 'agent')
    assert json.loads(message)['type'] == 'oauth'  # Snapshot redaction never mutates the live text.
    assert root.usage.usage() == {**root.usage.usage(), 'prompt_tokens': 0, 'cached_tokens': 0}
    assert 'completion_tokens' not in root.usage.usage()
    assert 'request_contexts' not in final_parent['extra']
    request, = [request for invocation in final_parent['extra']['subtrajectories']
                for request in invocation.get('requests', [])]
    assert request == {**request, 'backend': 'pi', 'provider': 'public-provider', 'reasoning_effort': 'medium'}
    assert request['controls']['read_only']
    assert not {'context_sha256', 'system_prompt_sha256', 'tools_sha256'} & request.keys()
    assert '-canary' not in json.dumps(request) + parent.path.read_text() + root.path.read_text()


def _check_partial_documents(snapshot: RunWriteSnapshot, session_id: str, leaf_id: str, live_root: Path) -> None:
    documents = {document.trajectory_id: document for document in snapshot.documents}
    for document in snapshot.documents:
        raw, payload = document.read_bytes(), _payload(document, session_id)
        assert raw.isascii()
        assert '-canary' not in raw.decode()
        if document.trajectory_id != leaf_id:
            assert (payload['extra']['snapshot_at'], payload['extra']['partial']) == (snapshot.cutoff_at, True)
            assert document.path.read_bytes() == raw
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


async def test_fork_write_failure_degrades_to_truthful_incomplete_capture(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A blank descriptor is refused; a child that cannot seal keeps no reference, restores its parent, and
    marks the run partial."""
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
    root = _payload(snapshots[-1].documents[0], recorder.session_id)
    assert (snapshots[-1].status, root["extra"]["partial"]) == ("partial", True)
    assert root["extra"]["snapshot_at"] == root["extra"]["run_ended_at"]
    assert getattr(read_journal(recorder.path.read_bytes()).seal, "failed_documents", None) == [child.trajectory_id]
    assert journal.failure == "OSError"
    assert not read_journal(child.path.read_bytes()).complete


def _is_document(fd: int, path: Path) -> bool:
    return path.exists() and os.fstat(fd).st_ino == path.stat().st_ino


def _refuse(*_args: object, **_kwargs: object) -> int:
    raise OSError("disk full")


def _snapshot_count(recorder: EvidenceRecorder) -> int:
    return sum(isinstance(record, SnapshotRecord) for record in read_journal(recorder.path.read_bytes()).records)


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
            # Holding the non-reentrant journal lock simulates a signal arriving mid-write:
            # signal flush must return non-blockingly without deadlocking or dropping the pending context.
            with vars(root.journal)["_lock"]:
                flush_active_signal_recorders()
            assert (snapshots, warnings) == ([], [])
            observe_text_and_result(root_inv, "root-done")
        contexts = read_trajectory(root.path)["extra"]["request_contexts"].values()
        assert [ctx["system_prompt"] for ctx in contexts] == ["pending-signal-prompt"]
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
            # A fork whose journal failed at open accepted nothing, so a partial flush omits it.
            with monkeypatch.context() as patcher:
                patcher.setattr("daydream.evidence.journal.os.open", _refuse)
                async with fork_scope(child, "unwritable") as unwritable:
                    flush_active_signal_recorders()
            assert unwritable.trajectory_id not in {document.trajectory_id for document in snapshots[-1].documents}
            assert all(_payload(document, root.session_id) for document in snapshots[-1].documents)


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
        assert (_snapshot_count(recorder), _snapshot_count(child)) == (1, 0)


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


async def test_explicit_document_writer_failure_never_replaces_primary(tmp_path: Path) -> None:
    """A failing explicit-path document writer during finalization never replaces the body's primary error."""
    def writer(_document: TrajectoryDocumentReference, _status: str) -> NoReturn:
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


async def test_request_context_redaction_failure_merges_onto_the_shared_context(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr("daydream.redaction._redact_plain", _boom)
    recorder = make_recorder(tmp_path)
    async with recorder, recorder.invocation(phase=DaydreamPhase.REVIEW) as invocation:
        invocation.observe(_request("p0", "[REDACTION_FAILED]"))
        invocation.observe(_request("p", "secret"))
        observe_text_and_result(invocation, "done")
    fail_view = read_trajectory(recorder.path)
    literal, failed = fail_view["extra"]["subtrajectories"][0]["requests"]
    assert literal["context_sha256"] == failed["context_sha256"]
    assert not {"redacted", "redaction_failed"} & literal.keys()
    flags = {"redacted": True, "redacted_surfaces": ["system_prompt"], "redaction_failed": True}
    assert failed == {**failed, **flags}
    (fail_ctx,) = fail_view["extra"]["request_contexts"].values()
    assert (fail_ctx["system_prompt"], fail_ctx["tools"], fail_ctx["tools_sha256"], fail_ctx["extra"]) == (
        FAILED, None, None, flags)
    # A whole-walk failure keeps the fixed marker instead of spreading it into characters.
    monkeypatch.setattr("daydream.evidence.accumulator.redact",
                        lambda _value: RedactOutcome(FAILED, changed=True, failed=True))
    whole = make_recorder(tmp_path / "whole")
    async with whole, whole.invocation(phase=DaydreamPhase.REVIEW) as invocation:
        invocation.observe(_request("p", "secret"))
    assert read_trajectory(whole.path)["extra"]["subtrajectories"][0]["requests"] == FAILED


async def test_request_contexts_deduplicate_by_redacted_digest_and_merge_request_flags(tmp_path: Path) -> None:
    """Literal redacted text and a real secret share one context per document, addressed by post-redaction
    SHA-256 digests; each request keeps its own provenance and a fork records its own copy."""
    clean_tools = [{"name": "read", "description": "Authorization: Bearer [REDACTED_API_KEY]",
                    "parameters": {"type": "object"}}]
    secret_tools = [{"name": "read", "description": "Authorization: Bearer sk-merge-tool-canary",
                     "parameters": {"type": "object"}}]
    secret_prompt = "OPENAI_API_KEY=sk-merge-prompt-canary"
    recorder = make_recorder(tmp_path / "merge")
    async with recorder:
        async with recorder.invocation(phase=DaydreamPhase.REVIEW) as invocation:
            for request in (_request("m1", "OPENAI_API_KEY=[REDACTED_ENV_VAR]", clean_tools),
                            _request("m2", secret_prompt, clean_tools),
                            _request("m3", "OPENAI_API_KEY=[REDACTED_ENV_VAR]", secret_tools),
                            _request("m4", secret_prompt, [*clean_tools, {"name": "find", "description": "Find files",
                                                                     "parameters": {"type": "object"}}])):
                invocation.observe(request)
            observe_text_and_result(invocation, "done")
        async with fork_scope(recorder, "child") as child, child.invocation(phase=DaydreamPhase.REVIEW) as child_inv:
            child_inv.observe(_request("c1", secret_prompt, secret_tools))
            child_inv.observe(_request("c2", secret_prompt, secret_tools))
            observe_text_and_result(child_inv, "child turn")
    merge_raw = recorder.path.read_bytes()
    assert b"sk-merge-" not in merge_raw + child.path.read_bytes()
    merge_view = read_trajectory(recorder.path)
    clean, prompt, tools, modified = merge_view["extra"]["subtrajectories"][0]["requests"]
    assert clean["context_sha256"] == prompt["context_sha256"] == tools["context_sha256"] != modified["context_sha256"]
    assert clean["system_prompt_sha256"] == modified["system_prompt_sha256"]
    assert not {"redacted", "redacted_surfaces"} & clean.keys()
    assert (prompt["redacted"], prompt["redacted_surfaces"]) == (True, ["system_prompt"])
    assert (tools["redacted"], tools["redacted_surfaces"]) == (True, ["tools"])
    ctx = merge_view["extra"]["request_contexts"][clean["context_sha256"]]
    assert ctx["extra"] == {"redacted": True, "redacted_surfaces": ["system_prompt", "tools"]}
    assert ctx["system_prompt_sha256"] == _sha(ctx["system_prompt"]) != _sha(secret_prompt)
    assert ctx["tools_sha256"] == _sha(ctx["tools"]) != _sha(secret_tools)
    assert ctx["context_sha256"] == _sha({"system_prompt": ctx["system_prompt"], "tools": ctx["tools"]})
    assert sum(isinstance(rec, RequestContextRecord) for rec in read_journal(child.path.read_bytes()).records) == 1
    assert list(read_trajectory(child.path)["extra"]["request_contexts"]) == [clean["context_sha256"]]



async def test_late_tool_result_on_closed_step_redacts_and_merges_flags(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Late ToolResultEvent on a closed step updates extra redaction flags only when modified or failed."""
    warnings: list[str] = []
    monkeypatch.setattr("daydream.evidence.accumulator.ui.print_warning", lambda _c, msg: warnings.append(msg))
    recorder = make_recorder(tmp_path)
    async with recorder, recorder.invocation(phase=DaydreamPhase.REVIEW) as inv:
        inv.observe(TextEvent("running tools"))
        for call_id in ("t-clean", "t-secret", "t-overflow", "t-fail"):
            inv.observe(ToolStartEvent(id=call_id, name="read", input={"path": call_id}))
        # Compaction metadata cannot overwrite the host-owned invocation_id.
        inv.observe(DiagnosticEvent(code="pi_compaction", message="Pi native compaction_end",
                                    metadata={"phase": "end", "tokensBefore": 1200, "invocation_id": "forged-inv"}))
        inv.observe(TurnEndEvent(
            message_id="resp-sk-secret123456", finish_reason="toolUse", provider_name="openrouter", duration_ms=42.5,
            generation={"upstream_provider": "Fireworks", "prompt_token_ids": [1, 2], "token_ids": [3, 4],
                        "sampling": {"temperature": 0.1, "bad_nan": float("nan"), "nested": {"x": 1}},
                        "logprobs": [{"token": "a", "logprob": -0.5}, {"token": "sk-secret123456", "logprob": -1.2}]}))
        # Late results on the closed step: a NaN, negative or overflowing duration_ms falls back to monotonic
        # ns; only a modified or failed observation adds redaction flags, and a failure keeps prior results.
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
            extra = cast("dict[str, Any]", inv.steps[0]["extra"])
            flags.append({key: extra.get(key) for key in ("redacted", "redaction_failed")})
        assert flags == [{"redacted": None, "redaction_failed": None}, *[{"redacted": True, "redaction_failed": None}]
                         * 2, {"redacted": True, "redaction_failed": True}]
        assert cast("dict[str, Any]", inv.steps[0]["extra"])["redacted_surfaces"] == ["observation"]
        inv.observe(TextEvent("overflow-turn"))
        inv.observe(TurnEndEvent(duration_ms=10**400))
    assert warnings == []
    raw = recorder.path.read_bytes()
    assert not any(secret in raw for secret in (b"sk-late-obs-canary", b"sk-late-fail-canary", b"sk-secret123456"))
    view = read_trajectory(recorder.path)
    step, overflow_step = view["steps"]
    results = step["observation"]["results"]
    assert [r["content"] for r in results] == [
        "clean output", "TOKEN=[REDACTED_ENV_VAR]", "overflow-ok", "[REDACTION_FAILED]"]
    assert all("duration_ms" not in res["extra"] and type(res["extra"]["duration_ns"]) is int
               and res["extra"]["duration_ns"] >= 0 for res in results[:3])
    assert not {"generation", "generation_duration_ms"} & overflow_step["extra"].keys()
    gen = step["extra"]["generation"]
    assert (step["extra"]["generation_duration_ms"], gen["duration_ns"], gen["sampling"]) == (
        42.5, 42_500_000, {"temperature": 0.1})

    assert gen["logprobs"] == [{"token": "a", "logprob": -0.5}, {"token": "[REDACTED_API_KEY]", "logprob": -1.2}]
    assert "[REDACTED" in gen["response_id"]
    compaction_ev = next(ev for ev in view["extra"]["phase_events"] if ev["event"] == "compaction")
    assert compaction_ev["metadata"]["invocation_id"] == view["extra"]["subtrajectories"][0]["invocation_id"]


async def test_closed_steps_keep_their_tool_results_and_take_one_native_model_relabel(tmp_path: Path) -> None:
    """Delayed results find their closed host step; a late native model, or a configured alias upgrade, relabels
    closed steps once and a later model never clobbers the upgraded first model."""
    alias = make_recorder(tmp_path / "alias", agent_model_name="configured-alias")
    alias.allow_configured_model_upgrade = True
    async with alias, alias.invocation(phase=DaydreamPhase.REVIEW) as inv:
        for event in (TextEvent("step-before-native-model"), TurnEndEvent(),
                      ResultEvent(structured_output=None, continuation=None, model_name="native-model-v2"),
                      TextEvent("later-model-step"),
                      UsageEvent("turn", TokenUsage(10, 5), model_name="native-model-v3", message_id="m-v3"),
                      TurnEndEvent()):
            inv.observe(event)
    view = read_trajectory(alias.path)
    assert view["agent"]["model_name"] == "native-model-v2"
    assert [s["model_name"] for s in view["steps"]] == ["native-model-v2", "native-model-v3"]

    recorder = make_recorder(tmp_path, agent_model_name="claude")
    async with recorder:
        async with recorder.invocation(phase=DaydreamPhase.REVIEW) as inv:
            for turn_event in (TextEvent(text="Calling tool..."), ToolStartEvent(id="tool_1", name="Read", input={}),
                               TurnEndEvent(), ToolStartEvent(id="tool_2", name="Read", input={}), TurnEndEvent(),
                               ToolResultEvent(id="tool_2", output="second", is_error=False),
                               ToolResultEvent(id="tool_1", output="first", is_error=False)):
                inv.observe(turn_event)
        async with recorder.invocation(phase=DaydreamPhase.REVIEW) as inv:
            inv.observe(UsageEvent("turn", TokenUsage(1, 1), model_name="native-model"))
            inv.observe(TextEvent(text="Done."))
            inv.observe(TurnEndEvent())
    agent = _agent_steps(read_trajectory(recorder.path))
    assert len(agent) == 3
    for step, call_id, output in ((agent[0], "tool_1", "first"), (agent[1], "tool_2", "second")):
        assert [call["tool_call_id"] for call in step["tool_calls"]] == [call_id]
        assert [(result["source_call_id"], result["content"])
                for result in step["observation"]["results"]] == [(call_id, output)]
    assert {(step["model_name"], step["extra"]["turn_boundary"]) for step in agent} == {("native-model", "turn_end")}


async def test_mid_turn_backend_error_propagates_and_marks_the_in_flight_step(tmp_path: Path) -> None:
    recorder = make_recorder(tmp_path)
    backend = ScriptedBackend(events=[
        TextEvent(text="applying fix"), ToolStartEvent(id="t1", name="Edit", input={"path": "a.py"}),
        ToolResultEvent(id="t1", output="ok", is_error=False),
        ClaudeAgentError("Claude agent run failed: error_during_execution"),
    ], model="mock-model")
    with pytest.raises(ClaudeAgentError):
        async with recorder:
            await run_agent(backend, tmp_path, "fix this", phase=DaydreamPhase.FIX)
    (errored,) = [s for s in read_trajectory(recorder.path)["steps"] if s.get("extra", {}).get("error_subtype")]
    assert (errored["extra"]["error"], errored["extra"]["error_subtype"]) == (True, "ClaudeAgentError")
    assert (errored["message"], errored["tool_calls"][0]["tool_call_id"]) == ("applying fix", "t1")


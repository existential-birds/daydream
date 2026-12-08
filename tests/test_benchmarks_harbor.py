"""The benchmark-only ATIF export of a finished run's local evidence."""

from __future__ import annotations

import json
from typing import TYPE_CHECKING, Any

import pytest

from daydream.backends import RequestControls, RequestEvent, TokenUsage, UsageEvent
from daydream.evidence.journal import read_document_view
from daydream.evidence.lifecycle import dispatch_scope, fork_scope
from daydream.evidence.models import DaydreamPhase, run_document_path, siblings_directory
from daydream.run_record.model import portable_evidence_document
from daydream.run_record.stream import write_run_record_stream
from tests.harness.dataset import run_record
from tests.harness.trajectory import make_recorder, observe_text_and_result
from tools.harbor_export.atif import TrajectoryValidator
from tools.harbor_export.harbor import AtifExportError, main

if TYPE_CHECKING:
    from pathlib import Path

    from daydream.evidence.documents import RunWriteSnapshot
    from daydream.evidence.recorder import EvidenceRecorder


def _fail_text_policy(_text: str, _literals: object = ()) -> str:
    raise RuntimeError("boom")


async def _forked_run(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """A finished run with a redacted fork, an empty fork and a nested challenge fork."""
    run_dir = tmp_path / "runs" / "run"
    recorder = make_recorder(tmp_path, path=run_document_path(run_dir), session_id="run", artifact_run_dir=run_dir)
    async with recorder, dispatch_scope(recorder, phase=DaydreamPhase.REVIEW, descriptors=["a"]) as dispatch, \
            fork_scope(recorder, "a", dispatch) as child:
        async with child.invocation(phase=DaydreamPhase.REVIEW) as invocation:
            invocation.observe(RequestEvent(
                prompt="p", system_prompt="sys TOKEN=sk-harbor-prompt-secret",
                tools=[{"name": "read", "description": "Read", "parameters": {"type": "object"}}],
                controls=RequestControls(backend="pi", read_only=True)))
            invocation.observe(UsageEvent("turn", TokenUsage(10, 2), message_id="m", model_name="model-a"))
            observe_text_and_result(invocation, "child review OPENAI_API_KEY=sk-harbor-step-secret")
            with monkeypatch.context() as patcher:
                patcher.setattr("daydream.redaction._redact_plain", _fail_text_policy)
                observe_text_and_result(invocation, "failed step sk-harbor-fail-secret")
        async with fork_scope(child, "nested"):
            pass  # A fork that records no step keeps no document.
        async with fork_scope(child, "challenge") as nested, \
                nested.invocation(phase=DaydreamPhase.CHALLENGE) as invocation:
            observe_text_and_result(invocation, "nested challenge")
    return run_dir


def _validated_export(source: Path, out: Path) -> tuple[dict[str, Any], dict[str, Any]]:
    """Export *source*, validate every file as ATIF, and return the root and flat subagent files."""
    assert main([str(source), str(out)]) == 0
    validator = TrajectoryValidator()  # type: ignore[no-untyped-call]
    root = json.loads((out / "trajectory.json").read_text())
    subagents = {path.name: json.loads(path.read_text()) for path in out.glob("trajectory.subagent-*.json")}
    for document in (root, *subagents.values()):
        assert validator.validate(document, validate_images=False), validator.errors
    return root, subagents


async def test_export_embeds_forks_once_and_writes_flat_subagent_files(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Forks nest under their parents for usage, exist once as flat files for traces, and validate as ATIF."""
    run_dir = await _forked_run(tmp_path, monkeypatch)
    root, subagents = _validated_export(run_dir, tmp_path / "export")
    assert "sk-harbor-" not in json.dumps(root)
    assert "sk-harbor-" not in json.dumps(subagents)
    assert root["schema_version"] == "ATIF-v1.7"
    assert [step["llm_call_count"] for step in root["steps"]] == [0]
    (fork,) = root["subagent_trajectories"]
    assert [nested["trajectory_id"] for nested in fork["subagent_trajectories"]] == ["run:challenge"]
    assert sorted(document["trajectory_id"] for document in subagents.values()) == [
        "run:challenge", "run:dispatch:1:fork:1"]
    # The dispatch step's reference resolves to the flat file Harbor's trace reader discovers.
    (ref,) = root["steps"][0]["observation"]["results"][0]["subagent_trajectory_ref"]
    flat_fork = subagents[ref["trajectory_path"]]
    assert flat_fork["trajectory_id"] == ref["trajectory_id"]
    # Usage lives on the fork's own steps exactly once; the root's folded total is not a step.
    metered = [step["metrics"] for document in (root, fork, *fork["subagent_trajectories"])
               for step in document["steps"] if step.get("metrics")]
    assert metered == [{"prompt_tokens": 10, "completion_tokens": 2}]
    assert root["final_metrics"]["total_prompt_tokens"] == 10
    # Validated ATIF carries extra.request_contexts and step.extra redaction flags, omitting them when absent.
    for exported_fork in (fork, flat_fork):
        (ctx_entry,) = exported_fork["extra"]["request_contexts"].values()
        assert ctx_entry["extra"] == {"redacted": True, "redacted_surfaces": ["system_prompt"]}
        assert exported_fork["steps"][0]["extra"]["redacted"] is True
        assert exported_fork["steps"][0]["extra"]["redacted_surfaces"] == ["message"]
        assert "redaction_failed" not in exported_fork["steps"][0]["extra"]
        assert exported_fork["steps"][1]["message"] == "[REDACTION_FAILED]"
        assert exported_fork["steps"][1]["extra"]["redaction_failed"] is True
    (nested_exported,) = fork["subagent_trajectories"]
    assert "request_contexts" not in nested_exported["extra"]
    assert "redacted" not in nested_exported["steps"][0]["extra"]



async def test_run_records_export_like_their_run_directories(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """A multi-fork run record exports the same ATIF; a partial one keeps completed fork steps and metrics."""
    run_dir = await _forked_run(tmp_path, monkeypatch)
    doc_paths = [run_document_path(run_dir), *sorted(siblings_directory(run_dir).glob("*.jsonl"))]
    portable_docs = [portable_evidence_document(raw, trajectory_id=str(read_document_view(raw)["trajectory_id"]),
                                                session_id="run") for raw in (path.read_bytes() for path in doc_paths)]
    record_path = tmp_path / "run-record.jsonl"
    write_run_record_stream(record_path, run_record(run_id="run", trajectories={"status": "available", "value": {
        "root_trajectory_id": "run", "status": "complete", "cutoff_at": "2026-10-04T12:01:00Z"}}), portable_docs)
    rec_root, rec_subs = _validated_export(record_path, tmp_path / "export-record")
    assert rec_root["schema_version"] == "ATIF-v1.7"
    assert sorted(doc["trajectory_id"] for doc in rec_subs.values()) == ["run:challenge", "run:dispatch:1:fork:1"]
    assert rec_root["final_metrics"]["total_prompt_tokens"] == 10

    partial_dir = tmp_path / "runs" / "partial-run"
    snapshots: list[RunWriteSnapshot] = []
    partial_rec = make_recorder(tmp_path, path=run_document_path(partial_dir), session_id="partial-run",
                                artifact_run_dir=partial_dir, on_write=lambda _r, snap: snapshots.append(snap))
    with pytest.raises(RuntimeError, match="interrupted"):
        await _interrupted_fork(partial_rec)
    snap = snapshots[-1]
    partial_docs = [portable_evidence_document(d.validated("partial-run")[0], trajectory_id=d.trajectory_id,
                                               session_id="partial-run") for d in snap.documents]
    partial_path = tmp_path / "run-record.jsonl.partial"
    write_run_record_stream(partial_path, run_record(
        run_id="partial-run", outcome="interrupted", trajectories={"status": "available", "value": {
            "root_trajectory_id": "partial-run", "status": "partial", "cutoff_at": snap.cutoff_at}}), partial_docs)
    part_root, part_subs = _validated_export(partial_path, tmp_path / "export-partial")
    assert part_root["extra"]["partial"] is True
    assert part_root["final_metrics"]["total_prompt_tokens"] == 7
    assert [doc["trajectory_id"] for doc in part_subs.values()] == ["partial-run:dispatch:1:fork:1"]
    with pytest.raises(AtifExportError):
        main([str(tmp_path / "missing-run-record.jsonl"), str(tmp_path / "unused")])


async def _interrupted_fork(recorder: EvidenceRecorder) -> None:
    async with recorder, dispatch_scope(recorder, phase=DaydreamPhase.REVIEW, descriptors=["a"]) as dispatch:
        async with fork_scope(recorder, "a", dispatch) as child, \
                child.invocation(phase=DaydreamPhase.REVIEW) as invocation:
            invocation.observe(UsageEvent("turn", TokenUsage(7, 3), message_id="m2", model_name="model-b"))
            observe_text_and_result(invocation, "partial child")
        raise RuntimeError("interrupted")

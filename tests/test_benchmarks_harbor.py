"""The benchmark-only ATIF export of a finished run's local evidence."""

from __future__ import annotations

import json
from typing import TYPE_CHECKING, Any

import pytest

from daydream.backends import RequestControls, RequestEvent, TokenUsage, UsageEvent
from daydream.evidence.lifecycle import dispatch_scope, fork_scope
from daydream.evidence.models import DaydreamPhase, run_document_path
from tests.harness.trajectory import make_recorder, observe_text_and_result, run_dir_documents, write_run_record
from tools.harbor_export.atif import TrajectoryValidator
from tools.harbor_export.harbor import AtifExportError, main

if TYPE_CHECKING:
    from pathlib import Path

    from daydream.evidence.journal import RunWriteSnapshot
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
    assert root["schema_version"] == "ATIF-v1.7"
    return root, subagents


async def test_export_embeds_forks_once_and_writes_flat_subagent_files(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Forks nest under their parents for usage, exist once as flat files for traces, and validate as ATIF;
    the run's run record exports the same files."""
    run_dir = await _forked_run(tmp_path, monkeypatch)
    root, subagents = _validated_export(run_dir, tmp_path / "export")
    assert "sk-harbor-" not in json.dumps(root) + json.dumps(subagents)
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
        first, failed = exported_fork["steps"][:2]
        assert first["extra"] == {**first["extra"], "redacted": True, "redacted_surfaces": ["message"]}
        assert "redaction_failed" not in first["extra"]
        assert (failed["message"], failed["extra"]["redaction_failed"]) == ("[REDACTION_FAILED]", True)
    (nested_exported,) = fork["subagent_trajectories"]
    assert "request_contexts" not in nested_exported["extra"]
    assert "redacted" not in nested_exported["steps"][0]["extra"]

    record = write_run_record(tmp_path / "run-record.jsonl", "run", run_dir_documents(run_dir))
    rec_root, rec_subs = _validated_export(record, tmp_path / "export-record")
    assert sorted(doc["trajectory_id"] for doc in rec_subs.values()) == ["run:challenge", "run:dispatch:1:fork:1"]
    assert rec_root["final_metrics"]["total_prompt_tokens"] == 10


async def test_partial_run_record_keeps_completed_fork_steps_and_metrics(tmp_path: Path) -> None:
    partial_dir = tmp_path / "runs" / "partial-run"
    snapshots: list[RunWriteSnapshot] = []
    partial_rec = make_recorder(tmp_path, path=run_document_path(partial_dir), session_id="partial-run",
                                artifact_run_dir=partial_dir, on_write=lambda _r, snap: snapshots.append(snap))
    with pytest.raises(RuntimeError, match="interrupted"):
        await _interrupted_fork(partial_rec)
    record = write_run_record(tmp_path / "run-record.jsonl.partial", "partial-run",
                              [document.validated("partial-run")[0] for document in snapshots[-1].documents],
                              status="partial", cutoff_at=snapshots[-1].cutoff_at, outcome="interrupted")
    part_root, part_subs = _validated_export(record, tmp_path / "export-partial")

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

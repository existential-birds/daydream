"""The benchmark-only ATIF export of a finished run's local evidence."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from daydream.backends import MetricsEvent, PiRequestConfig, RequestEvent
from daydream.benchmarks.atif import TrajectoryValidator
from daydream.benchmarks.harbor import AtifExportError, main
from daydream.dataset import portable_evidence_document, write_run_record_stream
from daydream.trajectory import (
    DaydreamPhase,
    dispatch_scope,
    read_document_view,
    redactor as redactor_mod,
    run_document_path,
    siblings_directory,
)
from tests.harness.dataset import run_record
from tests.harness.trajectory import make_recorder, observe_text_and_result


async def test_export_embeds_forks_once_and_writes_flat_subagent_files(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Forks nest under their parents for usage, exist once as flat files for traces, and validate as ATIF."""
    run_dir = tmp_path / "runs" / "run"
    recorder = make_recorder(tmp_path, path=run_document_path(run_dir), session_id="run", artifact_run_dir=run_dir)
    async with recorder:
        async with dispatch_scope(recorder, phase=DaydreamPhase.REVIEW, descriptors=["a"]) as dispatch:
            async with recorder.fork("a", dispatch=dispatch) as child:
                async with child.invocation(phase=DaydreamPhase.REVIEW) as invocation:
                    invocation.observe(RequestEvent(
                        prompt="p",
                        system_prompt="sys TOKEN=sk-harbor-prompt-secret",
                        tools=[{"name": "read", "description": "Read", "parameters": {"type": "object"}}],
                        config=PiRequestConfig(read_only=True),
                    ))
                    invocation.observe(MetricsEvent(prompt_tokens=10, completion_tokens=2, cached_tokens=None,
                                                    cost_usd=None, message_id="m", model_name="model-a"))
                    observe_text_and_result(invocation, "child review OPENAI_API_KEY=sk-harbor-step-secret")
                    with monkeypatch.context() as patcher:
                        patcher.setattr(
                            redactor_mod,
                            "redact_structured_text",
                            lambda _v: (_ for _ in ()).throw(RuntimeError("boom")),
                        )
                        observe_text_and_result(invocation, "failed step sk-harbor-fail-secret")
                async with child.fork("nested"):
                    pass  # A fork that records no step keeps no document.
                async with child.fork("challenge") as nested:
                    async with nested.invocation(phase=DaydreamPhase.CHALLENGE) as invocation:
                        observe_text_and_result(invocation, "nested challenge")
    out = tmp_path / "export"
    assert main([str(run_dir), str(out)]) == 0
    root = json.loads((out / "trajectory.json").read_text())
    subagents = {path.name: json.loads(path.read_text()) for path in out.glob("trajectory.subagent-*.json")}
    assert "sk-harbor-" not in json.dumps(root) and "sk-harbor-" not in json.dumps(subagents)
    assert root["schema_version"] == "ATIF-v1.7" and [step["llm_call_count"] for step in root["steps"]] == [0]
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

    # Exporting directly from multi-fork run-record.jsonl produces identical validated ATIF output.
    doc_paths = [run_document_path(run_dir), *sorted(siblings_directory(run_dir).glob("*.otlp.jsonl"))]
    portable_docs = []
    for doc_path in doc_paths:
        raw_bytes = doc_path.read_bytes()
        view = read_document_view(raw_bytes)
        portable_docs.append(portable_evidence_document(
            raw_bytes, trajectory_id=view["trajectory_id"], session_id="run",
        ))
    record_path = tmp_path / "run-record.jsonl"
    write_run_record_stream(
        record_path,
        run_record(run_id="run", trajectories={"status": "available", "value": {
            "root_trajectory_id": "run", "status": "complete", "cutoff_at": "2026-10-04T12:01:00Z"}}),
        portable_docs,
    )
    out_from_record = tmp_path / "export-record"
    assert main([str(record_path), str(out_from_record)]) == 0
    validator = TrajectoryValidator()  # type: ignore[no-untyped-call]
    rec_root = json.loads((out_from_record / "trajectory.json").read_text())
    rec_subs = {p.name: json.loads(p.read_text()) for p in out_from_record.glob("trajectory.subagent-*.json")}
    assert validator.validate(rec_root, validate_images=False), validator.errors
    assert all(validator.validate(doc, validate_images=False) for doc in rec_subs.values())
    assert rec_root["schema_version"] == "ATIF-v1.7"
    assert sorted(doc["trajectory_id"] for doc in rec_subs.values()) == ["run:challenge", "run:dispatch:1:fork:1"]
    assert rec_root["final_metrics"]["total_prompt_tokens"] == 10

    # Exporting a partial run-record.jsonl.partial preserves completed/aborted fork steps and metrics.
    partial_dir = tmp_path / "runs" / "partial-run"
    snapshots = []
    partial_rec = make_recorder(
        tmp_path, path=run_document_path(partial_dir), session_id="partial-run",
        artifact_run_dir=partial_dir, on_write=lambda _r, snap: snapshots.append(snap),
    )
    with pytest.raises(RuntimeError, match="interrupted"):
        async with partial_rec:
            async with dispatch_scope(partial_rec, phase=DaydreamPhase.REVIEW, descriptors=["a"]) as p_dispatch:
                async with partial_rec.fork("a", dispatch=p_dispatch) as p_child:
                    async with p_child.invocation(phase=DaydreamPhase.REVIEW) as p_inv:
                        p_inv.observe(MetricsEvent(prompt_tokens=7, completion_tokens=3, cached_tokens=None,
                                                   cost_usd=None, message_id="m2", model_name="model-b"))
                        observe_text_and_result(p_inv, "partial child")
                raise RuntimeError("interrupted")
    snap = snapshots[-1]
    partial_docs = [
        portable_evidence_document(d.validated("partial-run")[0], trajectory_id=d.trajectory_id,
                                   session_id="partial-run")
        for d in snap.documents
    ]
    partial_path = tmp_path / "run-record.jsonl.partial"
    write_run_record_stream(
        partial_path,
        run_record(run_id="partial-run", outcome="interrupted", trajectories={"status": "available", "value": {
            "root_trajectory_id": "partial-run", "status": "partial", "cutoff_at": snap.cutoff_at}}),
        partial_docs,
    )
    out_partial = tmp_path / "export-partial"
    assert main([str(partial_path), str(out_partial)]) == 0
    part_root = json.loads((out_partial / "trajectory.json").read_text())
    part_subs = {p.name: json.loads(p.read_text()) for p in out_partial.glob("trajectory.subagent-*.json")}
    assert validator.validate(part_root, validate_images=False), validator.errors
    assert all(validator.validate(doc, validate_images=False) for doc in part_subs.values())
    assert part_root["extra"]["partial"] is True
    assert part_root["final_metrics"]["total_prompt_tokens"] == 7
    assert [doc["trajectory_id"] for doc in part_subs.values()] == ["partial-run:dispatch:1:fork:1"]

    with pytest.raises(AtifExportError):
        main([str(tmp_path / "missing-run-record.jsonl"), str(tmp_path / "unused")])

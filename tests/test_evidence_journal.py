"""Durable local evidence: lossless canonical JSONL records, verified seals, and truthful incompleteness."""

from __future__ import annotations

import json
import math
import os
from typing import TYPE_CHECKING

import pytest

from daydream.cli import main
from daydream.evidence.journal import JournalWriter, read_document_view, read_journal
from daydream.evidence.lifecycle import fork_scope
from daydream.evidence.models import (
    DaydreamPhase,
    JsonObject,
    SealRecord,
    StepRecord,
    run_document_path,
    siblings_directory,
)
from daydream.run_record.model import portable_evidence_document
from daydream.run_record.stream import write_run_record_stream
from tests.harness.dataset import run_record
from tests.harness.trajectory import make_recorder, observe_text_and_result

if TYPE_CHECKING:
    from pathlib import Path


def _evidence(argv: list[str]) -> int | str | None:
    with pytest.raises(SystemExit) as exited:
        main(["evidence", *argv])
    return exited.value.code


def _writer(tmp_path: Path) -> JournalWriter:
    return JournalWriter(tmp_path / "evidence.jsonl")


def _seal() -> SealRecord:
    return SealRecord(run_ended_at="2026-01-01T00:00:01Z", final_metrics={})


def test_only_a_verified_seal_makes_a_document_complete(tmp_path: Path) -> None:
    """Records round-trip losslessly; any truncation, tamper, reorder or missing seal reads back incomplete."""
    writer = _writer(tmp_path)
    steps: list[JsonObject] = [{"index": index, "text": "caf\udce9 " + "x" * (index << 20), "none": None, "flag": True,
              "nested": [{"b": 2, "a": [False, None]}]} for index in range(3)]
    for step in steps:
        assert writer.append(StepRecord(step=step))
    assert writer.seal(_seal())
    raw = writer.path.read_bytes()
    contents = read_journal(raw)
    assert contents.complete
    assert [record.step for record in contents.records[:3] if isinstance(record, StepRecord)] == steps
    assert contents.seal is not None
    assert contents.seal.record_count == 3
    assert all(json.loads(line)["kind"] in {"step", "seal"} for line in raw.splitlines())

    lines = raw.splitlines(keepends=True)
    truncated = b"".join(lines[:2]) + lines[2][:-10]
    tampered = raw.replace(b'"index":1', b'"index":7', 1)
    after_seal = raw + lines[0]
    unsealed = b"".join(lines[:3])
    for damaged, problem in ((truncated, "truncated"), (tampered, "seal does not match"),
                             (after_seal, "sequence is broken"), (unsealed, "not sealed")):
        contents = read_journal(damaged)
        assert not contents.complete
        assert problem in str(contents.problem)
        assert [record.seq for record in contents.records if not isinstance(record, SealRecord)][:2] == [0, 1]


@pytest.mark.parametrize("fault", ["write", "encoding"])
def test_write_and_encoding_faults_stop_capture_before_the_seal(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, fault: str,
) -> None:
    """After the first fault no record or seal is accepted, and the accepted prefix stays readable."""
    writer = _writer(tmp_path)
    assert writer.append(StepRecord(step={"index": 0}))
    accepted = writer.reference()
    if fault == "write":
        def denied(_fd: int, _data: bytes) -> int:
            raise OSError("disk full")
        monkeypatch.setattr(os, "write", denied)
        assert not writer.append(StepRecord(step={"index": 1}))
        monkeypatch.undo()
    else:
        assert not writer.append(StepRecord(step={"ratio": math.nan}))
    assert writer.failure == ("OSError" if fault == "write" else "EvidenceEncodingError")
    assert not writer.append(StepRecord(step={"index": 2}))
    assert not writer.seal(_seal())
    assert writer.reference() == accepted
    contents = read_journal(writer.path.read_bytes())
    assert not contents.complete
    assert [record.step for record in contents.records if isinstance(record, StepRecord)] == [{"index": 0}]


async def test_evidence_verify_reads_back_every_document(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    """``daydream evidence verify`` and ``unpack`` round-trip every document and fail on damaged/invalid inputs."""
    run_dir = tmp_path / "runs" / "run"
    recorder = make_recorder(tmp_path, path=run_document_path(run_dir), session_id="run", artifact_run_dir=run_dir)
    async with recorder, fork_scope(recorder, "reviewer") as child, \
            child.invocation(phase=DaydreamPhase.REVIEW) as invocation:
        observe_text_and_result(invocation)
    assert _evidence(["verify", str(run_dir)]) == 0
    report = json.loads(capsys.readouterr().out)
    assert report["complete"]
    assert [document["trajectory_id"] for document in report["documents"]] == ["run", "run:reviewer"]

    # Round-trip through run-record.jsonl -> daydream evidence unpack -> daydream evidence verify.
    doc_paths = [run_document_path(run_dir), *sorted(siblings_directory(run_dir).glob("*.jsonl"))]
    portable_docs = [portable_evidence_document(raw, trajectory_id=str(read_document_view(raw)["trajectory_id"]),
                                                session_id="run") for raw in (path.read_bytes() for path in doc_paths)]
    record_path = tmp_path / "run-record.jsonl"
    write_run_record_stream(
        record_path,
        run_record(run_id="run", trajectories={"status": "available", "value": {
            "root_trajectory_id": "run", "status": "complete", "cutoff_at": "2026-10-04T12:01:00Z"}}),
        portable_docs,
    )
    unpacked = tmp_path.resolve() / "unpacked"
    assert _evidence(["unpack", str(record_path), str(unpacked)]) == 0
    unpacked_report = json.loads(capsys.readouterr().out)
    assert unpacked_report == {"run_dir": str(unpacked), "complete": True, "documents": 2}
    assert _evidence(["verify", str(unpacked)]) == 0
    verified = json.loads(capsys.readouterr().out)
    assert verified["complete"]
    assert [doc["trajectory_id"] for doc in verified["documents"]] == ["run", "run:reviewer"]
    # Invalid unpack inputs (non-empty target, corrupt record, missing file) return 1.
    assert _evidence(["unpack", str(record_path), str(unpacked)]) == 1
    bad_record = tmp_path / "bad.jsonl"
    bad_record.write_text("{not-json\n")
    assert _evidence(["unpack", str(bad_record), str(tmp_path.resolve() / "unused-1")]) == 1
    assert _evidence(["unpack", str(tmp_path / "missing.jsonl"), str(tmp_path.resolve() / "unused-2")]) == 1
    capsys.readouterr()

    child.path.write_bytes(child.path.read_bytes()[:-5])
    assert _evidence(["verify", str(run_dir)]) == 1
    damaged = json.loads(capsys.readouterr().out)["documents"][1]
    assert not damaged["complete"]
    assert "truncated" in damaged["problem"]

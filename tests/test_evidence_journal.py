"""Durable local evidence: lossless canonical JSONL records, verified seals, and truthful incompleteness."""

from __future__ import annotations

import json
import math
import os
from typing import TYPE_CHECKING

import pytest

from daydream.cli import main
from daydream.evidence.journal import JournalWriter, read_journal
from daydream.evidence.lifecycle import fork_scope
from daydream.evidence.models import DaydreamPhase, JsonObject, SealRecord, StepRecord, run_document_path
from tests.harness.trajectory import make_recorder, observe_text_and_result, run_dir_documents, write_run_record

if TYPE_CHECKING:
    from pathlib import Path

_SEAL = SealRecord(run_ended_at="2026-01-01T00:00:01Z", final_metrics={})


def _evidence(capsys: pytest.CaptureFixture[str], *argv: object) -> tuple[int | str | None, str]:
    with pytest.raises(SystemExit) as exited:
        main(["evidence", *map(str, argv)])
    return exited.value.code, capsys.readouterr().out


def test_only_a_verified_seal_makes_a_document_complete(tmp_path: Path) -> None:
    """Records round-trip losslessly; any truncation, tamper, reorder or missing seal reads back incomplete."""
    writer = JournalWriter(tmp_path / "evidence.jsonl")
    steps: list[JsonObject] = [{"index": index, "text": "caf\udce9 " + "x" * (index << 20), "none": None, "flag": True,
              "nested": [{"b": 2, "a": [False, None]}]} for index in range(3)]
    for step in steps:
        assert writer.append(StepRecord(step=step))
    assert writer.seal(_SEAL)
    raw = writer.path.read_bytes()
    contents = read_journal(raw)
    assert contents.complete
    assert [record.step for record in contents.records[:3] if isinstance(record, StepRecord)] == steps
    assert getattr(contents.seal, "record_count", None) == 3
    assert all(json.loads(line)["kind"] in {"step", "seal"} for line in raw.splitlines())

    lines = raw.splitlines(keepends=True)
    for damaged, problem in ((b"".join(lines[:2]) + lines[2][:-10], "truncated"),
                             (raw.replace(b'"index":1', b'"index":7', 1), "seal does not match"),
                             (raw + lines[0], "sequence is broken"), (b"".join(lines[:3]), "not sealed")):
        contents = read_journal(damaged)
        assert not contents.complete
        assert problem in str(contents.problem)
        assert [record.seq for record in contents.records if not isinstance(record, SealRecord)][:2] == [0, 1]


@pytest.mark.parametrize("fault", ["write", "encoding"])
def test_write_and_encoding_faults_stop_capture_before_the_seal(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, fault: str,
) -> None:
    """After the first fault no record or seal is accepted, and the accepted prefix stays readable."""
    writer = JournalWriter(tmp_path / "evidence.jsonl")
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
    assert not writer.seal(_SEAL)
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
    code, out = _evidence(capsys, "verify", run_dir)
    assert (code, json.loads(out)["complete"]) == (0, True)
    assert [document["trajectory_id"] for document in json.loads(out)["documents"]] == ["run", "run:reviewer"]

    record_path = write_run_record(tmp_path / "run-record.jsonl", "run", run_dir_documents(run_dir))

    unpacked = tmp_path.resolve() / "unpacked"
    code, out = _evidence(capsys, "unpack", record_path, unpacked)
    assert (code, json.loads(out)) == (0, {"run_dir": str(unpacked), "complete": True, "documents": 2})
    code, out = _evidence(capsys, "verify", unpacked)
    assert (code, json.loads(out)["complete"]) == (0, True)
    assert [doc["trajectory_id"] for doc in json.loads(out)["documents"]] == ["run", "run:reviewer"]
    # Invalid unpack inputs (non-empty target, corrupt record, missing file) return 1.
    (tmp_path / "bad.jsonl").write_text("{not-json\n")
    for source, target in ((record_path, unpacked), (tmp_path / "bad.jsonl", tmp_path.resolve() / "unused-1"),
                           (tmp_path / "missing.jsonl", tmp_path.resolve() / "unused-2")):
        assert _evidence(capsys, "unpack", source, target)[0] == 1

    child.path.write_bytes(child.path.read_bytes()[:-5])
    code, out = _evidence(capsys, "verify", run_dir)
    damaged = json.loads(out)["documents"][1]
    assert (code, damaged["complete"]) == (1, False)
    assert "truncated" in damaged["problem"]

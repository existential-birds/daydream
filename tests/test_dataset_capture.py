"""Real run -> raw record -> typed history, including producer failures."""

import hashlib
import json
import re
from pathlib import Path
from typing import Any

import pytest
from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter

from daydream.dataset import LocalRecordStore, StoreError, evidence_document_view
from daydream.deep import review_terminal
from daydream.git.repo import GitRepo
from daydream.hooks import Hooks
from daydream.observability.config import ObservabilityConfig
from daydream.producer_provenance import ProducerProvenanceOverride, RunTelemetryIdentity
from daydream.run_session import GitHubTarget
from daydream.run_spec import EvidenceOptions, RunSpec
from daydream.runner import run
from daydream.training.labeler_versions import reply_evidence_digest
from tests.harness.dataset import observation, read_records, run_record
from tests.harness.git_helpers import git
from tests.harness.specs import make_session, make_spec
from tests.harness.stub_backend import install_stub_backend, silence


def test_invalid_reply_captures_never_enter_the_store(tmp_path: Path) -> None:
    store = LocalRecordStore(tmp_path / "records")
    store.commit_run(run_record())
    evidence = [{"reply_id": 123, "body_sha256": "a" * 64}]
    for fault in ("captured_hash", "source_id", "duplicate", "absent_text", "wrong_scheme", "run_target"):
        capture = {"status": "available", "source_reply_id": "123", "body_sha256": "a" * 64,
                   "text": "Applied.", "captured_sha256": hashlib.sha256(b"Applied.").hexdigest()}
        record = observation(semantic_evidence=evidence, evidence_digest=reply_evidence_digest(evidence),
                             evidence_digest_scheme="reply-evidence-v1", reply_captures=[capture])
        if fault == "captured_hash":
            capture["captured_sha256"] = "c" * 64
        elif fault == "source_id":
            capture["source_reply_id"] = "124"
        elif fault == "duplicate":
            record["reply_captures"].append(dict(capture))
        elif fault == "absent_text":
            capture["status"] = "unavailable"
        elif fault == "wrong_scheme":
            del record["evidence_digest_scheme"]
            from daydream.dataset import semantic_evidence_digest
            record["evidence_digest"] = semantic_evidence_digest(evidence)
        else:
            record.update(item_uid=None, payload={"type": "run-label", "label": "accepted"})
        with pytest.raises(StoreError, match="invalid_or_unknown_record_schema"):
            store.append_observation(record)
        assert store.read_records()["observations"] == (), fault


@pytest.fixture
def spec(multi_stack_target: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> RunSpec:
    silence(monkeypatch)
    install_stub_backend(monkeypatch, multi_stack_target)
    return make_spec(multi_stack_target, evidence=EvidenceOptions(
        capture=True, store_path=tmp_path / "records",
        observability=ObservabilityConfig(destinations=("memory",)),
        telemetry=RunTelemetryIdentity(
            attempt_id="cap-att-1", job_id="cap-job-1", trace_id="f" * 32,
            producer=ProducerProvenanceOverride(commit="capcommit123", wheel_sha256="b" * 64),
        ),
    ))


def captured(spec: RunSpec) -> dict[str, Any]:
    assert spec.evidence.store_path is not None
    records = read_records(LocalRecordStore(spec.evidence.store_path))
    assert len(records.runs) == 1
    return records.runs[0]


def memory_hooks() -> tuple[Hooks, list[InMemorySpanExporter]]:
    exporters: list[InMemorySpanExporter] = []

    def factory(config: ObservabilityConfig) -> InMemorySpanExporter:
        exporter = InMemorySpanExporter()
        exporters.append(exporter)
        return exporter

    return Hooks(trace_exporters={"memory": factory}), exporters


def owned_trace_id(exporter: InMemorySpanExporter, run_id: str) -> str:
    root, = [span for span in exporter.get_finished_spans() if span.name == "daydream.run"]
    assert root.context is not None and root.parent is None
    assert (root.attributes or {})["daydream.session.id"] == run_id
    identity = format(root.context.trace_id, "032x")
    assert re.fullmatch("[0-9a-f]{32}", identity) and identity != "0" * 32
    return identity


@pytest.mark.usefixtures("fake_gh")
async def test_terminal_failure_retains_owned_trace_and_partial_evidence(
    spec: RunSpec, monkeypatch: pytest.MonkeyPatch,
) -> None:
    repo = Path(spec.target or "")
    original_head, original_diff = git(repo, "rev-parse", "HEAD"), GitRepo(repo).branch_diff("main")
    backend = install_stub_backend(monkeypatch, repo)
    backend.review_failure = RuntimeError("terminal offline failure")
    # Evidence that cannot be decoded is retained as text with its reason, never dropped.
    finalize = review_terminal.finalize_review
    fileless = {"id": 1, "item_uid": "fileless", "description": "No file", "rationale": "No file"}
    too_deep = "[" * 100_000

    def with_malformed_evidence(ctx: Any, *args: Any, **kwargs: Any) -> int:
        dd = ctx.input.dd
        (dd / "fix-failures.json").write_text(too_deep)
        (dd / "fix-outcomes.json").write_text("{malformed")
        status = finalize(ctx, *args, **kwargs)
        # A later writer then leaves a finding without a file; capture names the shape failure.
        (dd / "merged-items.json").write_text(json.dumps({"items": [fileless]}))
        return status

    monkeypatch.setattr(review_terminal, "finalize_review", with_malformed_evidence)
    hooks, memory_exporters = memory_hooks()
    # The reviewer retains a provider failure as unfinished work; a review with no usable evidence fails the run.
    assert await run(spec, hooks=hooks) == 1
    raw = captured(spec)
    assert raw["outcome"] == "failed"
    coverage = raw["findings"]["value"]["terminal_coverage"]
    assert [scope["status"] for scope in coverage["stack_outcomes"]] == ["incomplete"]
    assert coverage["stack_outcomes"][0]["reason_codes"] == ["backend_failure"]
    assert raw["findings"]["value"]["items"] == []
    sealed = json.loads((repo / ".daydream/deep/committed-review.json").read_text())
    assert sealed["terminal_result"]["analysis_state"] == "failed" and sealed["run_id"] == raw["run_id"]
    assert raw["trace_id"] == owned_trace_id(memory_exporters[0], raw["run_id"])
    assert (
        raw["provenance"]["attempt_id"],
        raw["provenance"]["job_id"],
        raw["provenance"]["external_trace_id"],
        raw["provenance"]["producer"]["commit"],
        raw["provenance"]["producer"]["wheel_sha256"],
    ) == ("cap-att-1", "cap-job-1", "f" * 32, "capcommit123", "b" * 64)
    assert raw["original_task"]["status"] == "available"
    assert {
        k: raw["provenance"]["collection_diagnostics"][k]
        for k in ("fix-failures.json", "fix-outcomes.json", "merged-items.json")
    } == {
        "fix-failures.json": {"status": "failed", "reason": "malformed_json", "raw_text": too_deep},
        "fix-outcomes.json": {"status": "failed", "reason": "malformed_json", "raw_text": "{malformed"},
        "merged-items.json": {"status": "failed", "reason": "malformed_shape", "raw_json": {"items": [fileless]}},
    }
    # A version 6 record names no routing or per-stack setting of the replaced reviewer.
    assert raw["schema_version"] == "daydream.run.v6"
    assert not {"latency_profile", "latency_route", "latency_routing"} & raw["provenance"].keys()
    effective = raw["provenance"]["effective_configuration"]
    assert not {"skill", "per_stack_review_backend", "per_stack_review_model"} & effective.keys()
    assert "per_stack_review" not in effective["phases"]
    documents = raw["trajectories"]["value"]["documents"]
    views = [evidence_document_view(document) for document in documents]
    assert any(tool["tool_call_id"] == "failed-tool" for view in views for step in view["steps"]
               for tool in step.get("tool_calls", []))
    assert raw["original_task"]["value"]["diff"] == original_diff
    assert raw["original_task"]["value"]["analyzed_revision"]["head_sha"] == original_head
    assert all(document["session_id"] == raw["run_id"] for document in documents)

    from daydream.dataset_capture import build_hosted_run_record_envelope
    from daydream.evidence.documents import RunWriteSnapshot
    from daydream.workspace import WorkContext

    hosted_failed = build_hosted_run_record_envelope(
        run_id="run-failed-pipe",
        payload={
            "analyzed_revision": {"head_sha": original_head, "merge_base_sha": original_head,
                                  "diff_key": hashlib.sha256(b"").hexdigest()},
            "findings": [], "assignments": [], "settings": {},
            "terminal_result": {"pipeline_state": "failed", "analysis_state": "incomplete"},
        },
        diff="", target_dir=repo,
        session=make_session(
            WorkContext(repo=repo, source=repo, base_branch="main", base_sha=original_head,
                        head_branch="main", head_sha=original_head, is_ephemeral=False, run_id="run-failed-pipe"),
            target=GitHubTarget(repo="owner/repo", pr_number=1)),
        identity=None,
        selected=RunWriteSnapshot(status="complete", cutoff_at="2026-10-04T12:01:00Z",
                                  root_trajectory_id="run-failed-pipe", documents=()),
        is_partial=False,
    )
    assert hosted_failed["outcome"] == "failed"

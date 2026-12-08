"""Real run -> raw record -> typed history, including producer failures."""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import TYPE_CHECKING, Any

import pytest
from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter

from daydream.committed_review_model import SealedReview
from daydream.deep import review_terminal
from daydream.evidence.documents import RunWriteSnapshot
from daydream.git.repo import GitRepo
from daydream.hooks import Hooks
from daydream.observability.config import ObservabilityConfig
from daydream.producer_provenance import ProducerProvenanceOverride, RunTelemetryIdentity
from daydream.run_record.hosted import hosted_run_record_envelope
from daydream.run_record.model import evidence_document_view
from daydream.run_session import GitHubTarget
from daydream.run_spec import EvidenceOptions, RunSpec
from daydream.runner import run
from daydream.workspace import WorkContext
from tests.harness.dataset import read_runs
from tests.harness.git_helpers import git
from tests.harness.specs import make_session, make_spec
from tests.harness.stub_backend import install_stub_backend, silence

if TYPE_CHECKING:
    from daydream.deep.review_state import DeepRun
    from daydream.review_budget import StopRecord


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
    (record,) = read_runs(spec.evidence.store_path)
    return record


def memory_hooks() -> tuple[Hooks, list[InMemorySpanExporter]]:
    exporters: list[InMemorySpanExporter] = []

    def factory(config: ObservabilityConfig) -> InMemorySpanExporter:
        assert config.destinations == ("memory",)
        exporter = InMemorySpanExporter()
        exporters.append(exporter)
        return exporter

    return Hooks(trace_exporters={"memory": factory}), exporters


def owned_trace_id(exporter: InMemorySpanExporter, run_id: str) -> str:
    root, = [span for span in exporter.get_finished_spans() if span.name == "daydream.run"]
    assert root.context is not None
    assert root.parent is None
    assert (root.attributes or {})["daydream.session.id"] == run_id
    identity = format(root.context.trace_id, "032x")
    assert re.fullmatch("[0-9a-f]{32}", identity)
    assert identity != "0" * 32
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

    def with_malformed_evidence(ctx: DeepRun, pipeline_state: str, *, stop: StopRecord | None = None) -> int:
        dd = ctx.input.dd
        (dd / "test-verdict.json").write_text(too_deep)
        (dd / "fix-outcomes.json").write_text("{malformed")
        status = finalize(ctx, pipeline_state, stop=stop)
        # A later writer then leaves a finding without a file; capture names the shape failure.
        (dd / "merged-items.json").write_text(json.dumps({"items": [fileless]}))
        return status

    monkeypatch.setattr(review_terminal, "finalize_review", with_malformed_evidence)
    hooks, memory_exporters = memory_hooks()
    # The reviewer retains a provider failure as unfinished work; a review with no usable evidence fails the run.
    assert await run(spec, hooks=hooks) == 1
    raw = captured(spec)
    coverage = raw["findings"]["value"]["terminal_coverage"]
    assert (coverage["phases"]["discovery"]["status"], coverage["phases"]["discovery"]["reason_codes"]) == (
        "incomplete", ["backend_failure"])
    assert (raw["outcome"], raw["findings"]["value"]["items"]) == ("failed", [])
    sealed = json.loads((repo / ".daydream/deep/committed-review.json").read_text())
    assert (sealed["terminal_result"]["analysis_state"], sealed["run_id"]) == ("failed", raw["run_id"])
    assert raw["trace_id"] == owned_trace_id(memory_exporters[0], raw["run_id"])
    provenance = raw["provenance"]
    assert (provenance["attempt_id"], provenance["job_id"], provenance["external_trace_id"]) == (
        "cap-att-1", "cap-job-1", "f" * 32)
    assert (provenance["producer"]["commit"], provenance["producer"]["wheel_sha256"]) == ("capcommit123", "b" * 64)
    assert raw["original_task"]["status"] == "available"
    diagnostics = provenance["collection_diagnostics"]
    assert {name: diagnostics[name] for name in ("test-verdict.json", "fix-outcomes.json", "merged-items.json")} == {
        "test-verdict.json": {"status": "failed", "reason": "malformed_json", "raw_text": too_deep},
        "fix-outcomes.json": {"status": "failed", "reason": "malformed_json", "raw_text": "{malformed"},
        "merged-items.json": {"status": "failed", "reason": "malformed_shape", "raw_json": {"items": [fileless]}},
    }
    # A version 6 record names no routing or per-stack setting of the replaced reviewer.
    assert raw["schema_version"] == "daydream.run.v6"
    assert not {"latency_profile", "latency_route", "latency_routing"} & provenance.keys()
    effective = provenance["effective_configuration"]
    assert not {"skill", "per_stack_review_backend", "per_stack_review_model"} & effective.keys()
    assert "per_stack_review" not in effective["phases"]
    documents = raw["trajectories"]["value"]["documents"]
    assert any(tool["tool_call_id"] == "failed-tool" for document in documents
               for step in evidence_document_view(document)["steps"] for tool in step.get("tool_calls", []))
    task = raw["original_task"]["value"]
    assert (task["diff"], task["analyzed_revision"]["head_sha"]) == (original_diff, original_head)
    assert all(document["session_id"] == raw["run_id"] for document in documents)

    assert_failed_pipeline_fails_hosted_record(repo, sealed, original_head)


def assert_failed_pipeline_fails_hosted_record(repo: Path, sealed: dict[str, Any], head: str) -> None:
    """A failed pipeline fails the hosted record even when its analysis is only incomplete."""
    hosted_failed = hosted_run_record_envelope(
        run_id="run-failed-pipe",
        sealed=SealedReview.model_validate({**sealed, "terminal_result": {
            **sealed["terminal_result"], "pipeline_state": "failed", "analysis_state": "incomplete"}}, strict=False),
        diff="", target_dir=repo,
        session=make_session(
            WorkContext(repo=repo, source=repo, base_branch="main", base_sha=head,
                        head_branch="main", head_sha=head, is_ephemeral=False, run_id="run-failed-pipe"),
            target=GitHubTarget(repo="owner/repo", pr_number=1)),
        identity=None,
        selected=RunWriteSnapshot(status="complete", cutoff_at="2026-10-04T12:01:00Z",
                                  root_trajectory_id="run-failed-pipe", documents=()),
        is_partial=False,
    )
    assert hosted_failed["outcome"] == "failed"

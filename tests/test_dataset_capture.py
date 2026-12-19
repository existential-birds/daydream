"""Real run -> raw record -> typed history, including producer failures."""

from __future__ import annotations

import json
import tomllib
from pathlib import Path
from typing import TYPE_CHECKING, Any

import pytest
from opentelemetry import trace
from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter
from opentelemetry.trace import NonRecordingSpan, SpanContext, TraceFlags

import daydream
from daydream.artifacts.session import artifact_dir_for
from daydream.committed_review_model import SealedReview
from daydream.config import DISTRIBUTION_NAME
from daydream.deep import review_terminal
from daydream.evidence.journal import RunWriteSnapshot
from daydream.git.models import GitError
from daydream.git.repo import GitRepo
from daydream.hooks import Hooks
from daydream.observability.config import ObservabilityConfig
from daydream.observability.spans import step_scope
from daydream.redaction import contains_blocking_secret
from daydream.run_record import capture
from daydream.run_record.capture import HostedRun, hosted_run_record_envelope
from daydream.run_record.model import evidence_document_view
from daydream.run_session import GitHubTarget
from daydream.run_spec import EvidenceOptions, ProducerProvenanceOverride, RunTelemetryIdentity
from daydream.runner import run
from tests.harness.dataset import read_runs
from tests.harness.git_helpers import git, work_context
from tests.harness.specs import install_review_probe, make_session, make_spec
from tests.harness.stub_backend import install_stub_backend, silence

if TYPE_CHECKING:
    from daydream.deep.review_state import DeepRun
    from daydream.review_budget import StopRecord


@pytest.mark.usefixtures("fake_gh")
async def test_terminal_failure_retains_owned_trace_and_partial_evidence(
    multi_stack_target: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    repo, store = multi_stack_target, tmp_path / "records"
    silence(monkeypatch)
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
    exporter = InMemorySpanExporter()
    hooks = Hooks(trace_exporters={"memory": lambda _config: exporter})
    # The reviewer retains a provider failure as unfinished work; a review with no usable evidence fails the run.
    assert await run(make_spec(repo, evidence=EvidenceOptions(
        capture=True, store_path=store, observability=ObservabilityConfig(destinations=("memory",)),
        telemetry=RunTelemetryIdentity(attempt_id="cap-att-1", job_id="cap-job-1", trace_id="f" * 32, producer=(
            ProducerProvenanceOverride(commit="capcommit123", wheel_sha256="b" * 64))))), hooks=hooks) == 1
    (raw,) = read_runs(store)
    coverage = raw["findings"]["value"]["terminal_coverage"]
    assert (coverage["phases"]["discovery"]["status"], coverage["phases"]["discovery"]["reason_codes"], raw["outcome"],
            raw["findings"]["value"]["items"], raw["schema_version"]) == (
        "incomplete", ["backend_failure"], "failed", [], "daydream.run.v6")
    sealed = json.loads((repo / ".daydream/deep/committed-review.json").read_text())
    assert (sealed["terminal_result"]["analysis_state"], sealed["run_id"]) == ("failed", raw["run_id"])
    root, = [span for span in exporter.get_finished_spans() if span.name == "daydream.run"]
    assert root.context is not None
    assert (root.parent, (root.attributes or {})["daydream.session.id"]) == (None, raw["run_id"])
    assert raw["trace_id"] == format(root.context.trace_id, "032x") == "f" * 32
    assert {span.context.trace_id for span in exporter.get_finished_spans()} == {root.context.trace_id}
    provenance = raw["provenance"]
    assert (provenance["attempt_id"], provenance["job_id"], provenance["external_trace_id"],
            provenance["external_trace_id"] == raw["trace_id"],
            provenance["producer"]["commit"], provenance["producer"]["wheel_sha256"]) == (
        "cap-att-1", "cap-job-1", "f" * 32, True, "capcommit123", "b" * 64)
    diagnostics = provenance["collection_diagnostics"]
    assert {name: diagnostics[name] for name in ("test-verdict.json", "fix-outcomes.json", "merged-items.json")} == {
        "test-verdict.json": {"status": "failed", "reason": "malformed_json", "raw_text": too_deep},
        "fix-outcomes.json": {"status": "failed", "reason": "malformed_json", "raw_text": "{malformed"},
        "merged-items.json": {"status": "failed", "reason": "malformed_shape", "raw_json": {"items": [fileless]}},
    }
    documents = raw["trajectories"]["value"]["documents"]
    views: list[dict[str, Any]] = [evidence_document_view(document) for document in documents]
    assert any(tool["tool_call_id"] == "failed-tool" for view in views
               for step in view["steps"] for tool in step.get("tool_calls", []))
    task = raw["original_task"]
    assert (task["status"], task["value"]["diff"], task["value"]["analyzed_revision"]["head_sha"]) == (
        "available", original_diff, original_head)
    assert all(document["session_id"] == raw["run_id"] for document in documents)
    # A failed pipeline fails the hosted record even when its analysis is only incomplete.
    terminal = {**sealed["terminal_result"], "pipeline_state": "failed", "analysis_state": "incomplete"}
    assert hosted_run_record_envelope(HostedRun(
        sealed=SealedReview.model_validate({**sealed, "terminal_result": terminal}, strict=False), diff="",
        session=make_session(work_context(repo, run_id="run-failed-pipe"),
                             target=GitHubTarget(repo="owner/repo", pr_number=1)), identity=None,
        selected=RunWriteSnapshot(status="complete", cutoff_at="2026-10-04T12:01:00Z",
                                  root_trajectory_id="run-failed-pipe", documents=())))["outcome"] == "failed"


def test_producer_provenance_reports_unknowns_validates_labels_and_redacts(monkeypatch: pytest.MonkeyPatch) -> None:
    """Distribution metadata resolves in dev, fallible producer fields report ``unknown``, and labels redact."""
    pyproject = tomllib.loads((Path(__file__).resolve().parents[1] / "pyproject.toml").read_text(encoding="utf-8"))
    assert pyproject["project"]["name"] == DISTRIBUTION_NAME
    assert capture.capture_producer_provenance()["install_source"] != "unknown"

    def fail(_name: object) -> None:
        raise GitError("synthetic git failure")
    monkeypatch.delenv("DAYDREAM_IMAGE_DIGEST", raising=False)
    monkeypatch.setattr(GitRepo, "head_sha", fail)
    monkeypatch.setattr(GitRepo, "status_porcelain", fail)
    monkeypatch.setattr(capture, "distribution", fail)
    assert capture.capture_producer_provenance() == {"version": daydream.__version__, "install_source": "unknown",
                                                     "commit": "unknown", "dirty": "unknown",
                                                     "container_digest": "unknown"}
    monkeypatch.setenv("DAYDREAM_IMAGE_DIGEST", "https://user:s3cr3t@registry.example.com/img@sha256:abc")
    override = ProducerProvenanceOverride(commit="commit-sk-commitsecret123", runtime_sha256="0123456789ABCDEF" * 4,
                                          install_source="https://ci:ghp_installsecret123456@github.com/org/r.git")
    identity = RunTelemetryIdentity(attempt_id="att-sk-secret123456", job_id="job-ghp_jobsecret123456",
                                    trace_id="ABCDEF" + "0" * 26, producer=override)
    resource, extra = capture.open_telemetry_fields(identity, is_root=True)
    provenance = capture.telemetry_provenance(identity)
    producer = provenance["producer"]
    assert isinstance(producer, dict)
    assert (producer["runtime_sha256"], producer["dirty"]) == ("0123456789abcdef" * 4, "unknown")
    for secret in ("sk-secret123456", "ghp_jobsecret123456", "sk-commitsecret123", "ghp_installsecret123456", "s3cr3t"):
        assert secret not in json.dumps([provenance, resource, extra])
    assert not contains_blocking_secret(json.dumps(provenance))
    assert provenance["attempt_id"] == extra["attempt_id"] == resource["daydream.attempt.id"]
    assert provenance["job_id"] == extra["job_id"] == resource["daydream.job.id"]
    assert (producer, provenance["external_trace_id"]) == (extra["producer"], extra["trace_id"])
    assert extra["trace_id"] == "abcdef" + "0" * 26
    with pytest.raises(TypeError, match="RunTelemetryIdentity"):
        EvidenceOptions(telemetry="bad")  # type: ignore[arg-type]
    invalid: list[tuple[type[RunTelemetryIdentity | ProducerProvenanceOverride], dict[str, object]]] = [
        (RunTelemetryIdentity, {"producer": "bad"}), (ProducerProvenanceOverride, {"commit": " pad "}),
        (ProducerProvenanceOverride, {"commit": "x" * 257}), (ProducerProvenanceOverride, {"commit": 1}),
        (ProducerProvenanceOverride, {"install_source": "bad\ud800"}),
        (ProducerProvenanceOverride, {"runtime_sha256": "z" * 64}),
        (RunTelemetryIdentity, {"job_id": "bad\u202ebidi"}), (RunTelemetryIdentity, {"trace_id": "0" * 32})]
    for model, fields in invalid:
        with pytest.raises(ValueError):  # noqa: PT011 - each row names its own field
            model.model_validate(fields)


@pytest.mark.usefixtures("fake_gh")
@pytest.mark.parametrize(
    ("destinations", "exports_spans"), [(("memory",), True), ((), False)], ids=["memory", "zero-export"])
@pytest.mark.parametrize("explicit_trace_id", [True, False], ids=["trace-id-and-traceparent", "traceparent-only"])
async def test_runner_traceparent_attaches_remote_parent_and_correlates_capture(
    feature_branch_repo: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, *, explicit_trace_id: bool,
    destinations: tuple[str, ...], exports_spans: bool,
) -> None:
    trace_hex, parent_hex = "0123456789abcdef0123456789abcdef", "0011223344556677"

    async def probe(run_state: DeepRun) -> int:
        with step_scope("capture-trace-child") as child:
            child.finish()
        artifact_dir = artifact_dir_for(run_state.session.work.repo, session=run_state.session.artifacts,
                                        allow_standalone=False)
        (artifact_dir / "result.json").write_text(json.dumps({"output": "ok", "aborted": None}))
        return 0

    install_review_probe(monkeypatch, "capture-trace-probe", probe)
    exporter = InMemorySpanExporter()
    hooks = Hooks(trace_exporters={"memory": lambda _config: exporter})
    store = tmp_path / "records"
    traceparent = f"00-{trace_hex}-{parent_hex}-01"
    telemetry = (RunTelemetryIdentity(trace_id=trace_hex, traceparent=traceparent) if explicit_trace_id
                 else RunTelemetryIdentity(traceparent=traceparent))
    spec = make_spec(feature_branch_repo, evidence=EvidenceOptions(
        capture=True, store_path=store, observability=ObservabilityConfig(destinations=destinations),
        telemetry=telemetry))
    ambient = NonRecordingSpan(SpanContext(trace_id=int("a" * 32, 16), span_id=int("b" * 16, 16), is_remote=False,
                                          trace_flags=TraceFlags(TraceFlags.SAMPLED)))
    with trace.use_span(ambient):
        assert await run(spec, hooks=hooks) == 0
    (raw,) = read_runs(store)
    if exports_spans:
        root, = [span for span in exporter.get_finished_spans() if span.name == "daydream.run"]
        assert root.context is not None
        assert root.context.trace_id == int(trace_hex, 16)
        assert root.parent == SpanContext(trace_id=int(trace_hex, 16), span_id=int(parent_hex, 16), is_remote=True,
                                          trace_flags=TraceFlags(1))
        assert {span.context.trace_id for span in exporter.get_finished_spans()} == {int(trace_hex, 16)}
    else:
        assert exporter.get_finished_spans() == ()
    assert raw["trace_id"] == trace_hex
    assert raw["provenance"].get("external_trace_id") == (trace_hex if explicit_trace_id else None)
    records = [json.loads(line) for document in raw["trajectories"]["value"]["documents"]
               for line in document["evidence_jsonl"].splitlines()]
    assert records
    assert {record["trace_id"] for record in records} == {trace_hex}

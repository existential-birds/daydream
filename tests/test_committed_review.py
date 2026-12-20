"""Committed review journeys through ``run_committed_review``, with a scripted reviewer on real host bindings."""
from __future__ import annotations

import asyncio
import copy
import hashlib
import json
import os
import shutil
import tracemalloc
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
from typing import TYPE_CHECKING, Any, NoReturn, cast

import anyio
import httpx
import pytest
from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter
from rich.console import Console

from daydream import (
    backends as daydream_backends,
    committed_review,
    first_message_context,
    github_app,
    review_diagram,
    review_enrichments,
)
from daydream.backends import Backend, BackendCapabilities, BackendExecutionInput, PiSettings, pi_hosted
from daydream.backends.pi import PiBackend
from daydream.commands.admin import ArtifactEvent, publish_findings_artifact
from daydream.committed_review import (
    CommittedReviewRequest,
    HostedPhaseOverride,
    HostedReviewPolicy,
    run_committed_review,
)
from daydream.committed_review_model import LineRange
from daydream.committed_review_prompts import OPERATOR_GUIDANCE_LINE, fit_author_context
from daydream.evidence.journal import read_document_view
from daydream.evidence.models import RUN_DOCUMENT_NAME
from daydream.git import github
from daydream.git.models import GitError, SourceTooLargeError
from daydream.git.repo import GitRepo
from daydream.hooks import Hooks
from daydream.host_tools import HostToolBinding, HostToolRejected
from daydream.observability.config import ObservabilityConfig
from daydream.prompts.grounding import REPOSITORY_SEARCH_GUIDANCE
from daydream.review_dispatch_prompt import VIRTUAL_WORKSPACE_ROOT
from daydream.review_enrichment_models import FileStat
from daydream.review_enrichment_packets import (
    EXCERPTS_MAX_BYTES,
    FIELD_MAX_BYTES,
    OTHER_FILES_SAMPLE,
    cut,
    diff_packet,
)
from daydream.review_output import render_committed_review
from daydream.review_precompiled import PRECOMPILED_CONTEXT_LABEL, PrecompiledContextBlock
from daydream.review_prior import PriorReviewDecisions, PriorTargetDecision, compute_target_cache_keys
from daydream.review_profile import ResolvedProfile, build_default_profile
from daydream.review_result import HISTORICAL_CONTEXT_MAX_BYTES, ImmutableReviewInput, analyzed_subject
from daydream.review_stage_inputs import StageInputs
from daydream.run_context import InteractionPolicy, RunContext, bind_run_context
from daydream.run_record.stream import commit_run
from daydream.run_spec import (
    EvidenceOptions,
    ModelChoice,
    ProducerProvenanceOverride,
    RunSpec,
    RunTelemetryIdentity,
)
from daydream.tree_sitter_index import build_import_graph_with_status
from tests.harness.codex_lifecycle_cli import install_codex_lifecycle_cli
from tests.harness.diagram import GROUNDED, INVENTED, LAYERED, UNGROUNDED, seed_diagram_repo
from tests.harness.git_helpers import commit, git, seed_feature_branch, write_and_stage
from tests.harness.review_agent import Reviewer, assignment_of, install
from tests.harness.review_helpers import (
    evidence_holds,
    immutable_envelope,
    materialize_immutable_source,
    outcome,
    profile_with_pipeline as _profile_with_pipeline,
    request_for,
    sealed_of,
    subject_repo,
    synthetic_bundle_input,
)
from tests.harness.stub_backend import judge_packet
from tests.harness.system1 import chat_response as _chat_response, fast_one_shot
from tests.harness.trajectory import read_trajectory, root_trajectory

if TYPE_CHECKING:
    from collections.abc import Callable

    from daydream.committed_review_model import CommittedReviewResult
    from tests.harness.fake_clock import FakeClock
    from tests.harness.fake_gh import FakeGitHubClient
SUPPLIED = "Supplied target, as review_source returns it:"
SENTINEL = "OPERATOR-SENTINEL-7f3a"
GUIDANCE = f'Prioritize division guards ({SENTINEL}).\n\tNo raw "quotes".'
TELEMETRY = RunTelemetryIdentity(
attempt_id="hosted-att-42", job_id="hosted-job-99", trace_id="0123456789abcdef0123456789abcdef",
producer=ProducerProvenanceOverride(commit="abc123def456", wheel_sha256="a" * 64, runtime_sha256="c" * 64,
install_source="cloud-wheel"))


pytestmark = pytest.mark.usefixtures('fake_clock')


def _reject_once(binding: HostToolBinding, call_id: str, bad: dict[str, Any]) -> str:
    binding.admit(call_id, "structured_output", bad, terminal=True)
    with pytest.raises(HostToolRejected) as rejected:
        binding.submit(call_id, bad)
    return str(rejected.value)


def _reject_extra_field( rejections: dict[str, str], label: str, extra_key: str,
) -> Callable[[HostToolBinding, dict[str, Any], int], dict[str, Any]]:
    def hook(binding: HostToolBinding, value: dict[str, Any], _: int) -> dict[str, Any]:
        rejections[label] = _reject_once(binding, f"extra-{label}", {**value, extra_key: "secret"})
        return value
    return hook


def _summarize_after_rejections( rejections: list[str], monkeypatch: pytest.MonkeyPatch,
) -> Callable[[HostToolBinding, dict[str, Any], int], dict[str, Any]]:
    def summarize(binding: HostToolBinding, value: dict[str, Any], _: int) -> dict[str, Any]:
        for bad in ({**value, "overview": "é" * 601, "key_changes": ["ok", *(["b" * 241] * 7)],
             "files": [{**value["files"][0], "description": "d" * 201}] * 12},
            {**value, "overview": "Breaks <!-- end --> block.", "key_changes": ["   "],
             "files": [{"path": "invented.py", "description": "bad\u202ebidi"}, value["files"][1],
                 value["files"][1]]}, {**value, "unexpected_canary_key": "top", "k" * 1200: "big",
             "files": [{**value["files"][0], "nested_canary": "nested"}, *value["files"][1:]]}):
            rejections.append(_reject_once(binding, f"bad-{len(rejections)}", bad))
        for limit, bad, redactor in ( (50, {**value, "overview": "é" * 601}, None),
        (64, {**value, "overview": "é" * 601, "key_changes": ["b" * 241]}, None),
        (69, {**value, "overview": "é" * 601, "key_changes": ["b" * 241]}, None),
        (69, {**value, "overview": "é" * 601, "key_changes": ["b" * 241]},
        lambda text: text.replace("overview", "overview-expanded")), (20, {**value, "overview": "é" * 601}, None)):
            with monkeypatch.context() as mp:
                mp.setattr(review_enrichments, "MAX_REJECTION_BYTES", limit)
                if redactor is not None:
                    mp.setattr(review_enrichments, "redact_structured_text", redactor)
                rejections.append(_reject_once(binding, f"bad-{len(rejections)}", bad))
        return {**value, "overview": "Sets zero (sk-secret123456789) " + "é" * 569, "key_changes": ["é" * 240],
        "files": [{**value["files"][0], "description": "é" * 200}, *value["files"][1:]]}
    return summarize


def _assert_enrichment_rejections(rejections: list[str], extra_rejections: dict[str, str]) -> None:
    assert (len(rejections), len(extra_rejections)) == (8, 2)
    assert all(token in rejections[0] for token in ("overview:", "600", "key_changes[1]:", "240",
                                                    "files[0].description:", "200", " more"))
    assert len(rejections[0].encode("utf-8")) <= 1024
    assert all(leaked not in rejections[0] for leaked in ("é", "bbbb", "dddd"))
    assert all(token in rejections[1] for token in ("overview:", "HTML tags/comments", "key_changes[0]:", "blank",
                                                    "files[0].description:", "control or bidi", "files[0].path:",
                                                    "unexpected path", "files[2].path:", "duplicate path",
                                                    "by its exact path"))
    assert all(leaked not in rejections[1] for leaked in ("invented.py", "<!--", "\u202e"))
    assert ("files[0]: unexpected field" in rejections[2], rejections[2].count("unexpected field")) == (True, 3)
    assert all(leaked not in rejections[2] for leaked in ("unexpected_canary_key", "nested_canary", "kkkk"))
    assert len(rejections[2].encode("utf-8")) <= 1024
    assert (rejections[3], len(rejections[3].encode("utf-8")) <= 50) == ("summary: invalid schema", True)
    assert (rejections[4], len(rejections[4].encode("utf-8")) <= 64) == ("summary: invalid schema", True)
    assert rejections[5] == "summary: overview: String should have at most 600 characters; +1 more"
    assert len(rejections[5].encode("utf-8")) == 69
    assert (rejections[6], rejections[7]) == ("summary: invalid schema", "invalid schema")
    assert extra_rejections == {"confidence": "confidence: unexpected field", "risk": "risk: unexpected field"}


def _exhaust(binding: HostToolBinding, value: dict[str, Any], _: int) -> dict[str, Any]:
    while binding.budget.remaining_tool_calls != 1:
        arguments = {"target_id": "api.py", "path": None, "historical_context": None, "cursor": None}
        call_id = f"spend-{binding.calls}"
        binding.admit(call_id, "review_source", arguments)
        binding.call(call_id, "review_source", arguments)
    return value


def _assert_guidance_withheld(reviewer: Reviewer, value: dict[str, Any], repo: Path) -> None:
    """Operator guidance reaches each review dispatch once, never evidence or enrichment judges."""
    digest = hashlib.sha256(GUIDANCE.encode()).hexdigest()
    marker = f"{OPERATOR_GUIDANCE_LINE}[withheld: {len(GUIDANCE)} characters, sha256 {digest}]"
    assert value["settings"]["operator_instructions"] == {"characters": len(GUIDANCE), "sha256": digest}
    for call in reviewer.calls:
        instructions = call["review_system_instructions"]
        assert SENTINEL not in call["prompt"]
        if call["work"] is None:
            assert SENTINEL not in instructions
            continue
        (line,) = [line for line in instructions.split("\n") if line.startswith(OPERATOR_GUIDANCE_LINE)]
        assert json.loads(line.removeprefix(OPERATOR_GUIDANCE_LINE)) == GUIDANCE
        recorded = call["recorded_system_prompt"](instructions)
        assert marker in recorded
        assert SENTINEL not in recorded
    assert not evidence_holds(repo, SENTINEL)


async def test_single_batch_review_seals_findings_enrichments_and_outputs(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Discovery, a fresh challenge and enrichments seal a review; guidance and secrets stay out of evidence."""
    repo = subject_repo(tmp_path)
    rejections: list[str] = []
    extra_rejections: dict[str, str] = {}
    reviewer = Reviewer(hooks={
        "discovery": _exhaust,
        "summary": _summarize_after_rejections(rejections, monkeypatch),
        "confidence": _reject_extra_field(extra_rejections, "confidence", "confidence_canary_key"),
        "risk": _reject_extra_field(extra_rejections, "risk", "risk_canary_key"),
    })
    install(monkeypatch, reviewer)
    description = "Draws\u2028line breaks: guard the divisor."
    result = await run_committed_review(request_for(repo, author=description, change_summary=True, risk=True,
                                                    diagram=True, operator_instructions=GUIDANCE))
    value = sealed_of(result)
    assert (result.complete, result.capture_state, value["decisions"]["logo.bin"]["status"]) == (
        True, "complete", "host_binary")
    assert ([k for k in reviewer.kinds() if k != "summary"], reviewer.kinds().count("summary")) == (
        ["discovery", "challenge", "confidence", "risk"], 1)
    assert [outcome(e) for e in value["attempts"]] == [("discovery", True, None), ("challenge", True, None)]
    (finding,) = value["findings"]
    assert (finding["title"], finding["disposition"], finding["item_uid"]) == (
        "Zero in api.py", "confirmed", f"{value['run_id']}:item:1")
    assert (finding["verdicts"][0]["attempt_id"] != finding["revised_by"], value["confidence"]["score"],
            value["confidence"]["scorer"]["id"]) == (True, 3, "model")
    assert (value["risk"]["level"], value["change_summary"]["total_files"]) == ("low", 3)
    # Two root-module files are below the diagram's eligibility thresholds: no diagram call runs.
    assert value["diagram"] == {"kind": "unavailable", "reason": "not_eligible"}
    assert ("sk-secret" not in value["change_summary"]["overview"],
            len(value["change_summary"]["overview"]) == 600,
            value["change_summary"]["overview"].endswith("é" * 500),
            len(value["change_summary"]["key_changes"][0]) == 240,
            len(value["change_summary"]["files"][0]["description"]) == 200,
            len({f["path"] for f in value["change_summary"]["files"]}) == len(value["change_summary"]["files"]) == 3
            ) == (True, True, True, True, True, True)
    summary_instructions = next(c["review_system_instructions"] for c in reviewer.calls if c["kind"] == "summary")
    assert all(token in summary_instructions for token in ("<= 350", "600", "1-8", "<= 150", "240", "<= 120", "200"))
    _assert_enrichment_rejections(rejections, extra_rejections)
    # Outputs: the sealed result, its report and the summary the result offers.
    assert json.loads((repo / ".daydream/committed-review.json").read_text()) == value
    summary = json.loads((repo / ".daydream/review-summary.json").read_text())
    assert (summary, summary["counts"]["findings"]) == (result.summary, {"confirmed": 1, "delivered": 1})
    report = (repo / ".review-output.md").read_text()
    assert all(text in report for text in ("### 1. Zero in api.py", "## Change summary", "Risk: low."))
    _assert_guidance_withheld(reviewer, value, repo)
    discovery = next(call for call in reviewer.calls if call["kind"] == "discovery")
    assert "\u2028" not in discovery["prompt"]  # line separators reach the model only JSON-escaped
    _assert_canonical_captured_root(reviewer.calls, discovery["cwd"])
    # The challenge sees only the claim it judges, in its own dispatch, with the whole protected reserve.
    challenge = next(call for call in reviewer.calls if call["kind"] == "challenge")
    assert (challenge["budget"].limit, [c["uid"] for c in challenge["work"]["claims"]],
            challenge["prompt"].count(SUPPLIED)) == (
        value["settings"]["limits"]["protected_challenge_tool_calls"], [finding["uid"]], 0)


async def _assert_summary_order(repo: Path, monkeypatch: pytest.MonkeyPatch, order: str) -> None:
    summary_started, summary_done, risk_done = anyio.Event(), anyio.Event(), anyio.Event()
    events: list[str] = []
    async def discover(_b: HostToolBinding, val: dict[str, Any], _: int) -> dict[str, Any]:
        events.append("discovery:start")
        await (summary_done.wait() if order == "summary-first" else summary_started.wait())
        events.append("discovery:end")
        return val
    async def summarize(_b: HostToolBinding, val: dict[str, Any], _: int) -> dict[str, Any]:
        events.append("summary:start")
        summary_started.set()
        if order == "discovery-first":
            await risk_done.wait()
        events.append("summary:end")
        summary_done.set()
        return val
    def finish_risk(_b: HostToolBinding) -> None: risk_done.set()
    reviewer = Reviewer(hooks={"discovery": discover, "summary": summarize}, after={"risk": finish_risk})
    install(monkeypatch, reviewer)
    res = await run_committed_review(request_for(repo, change_summary=True, risk=True))
    sealed = sealed_of(res)
    assert (res.complete, len(sealed["findings"]), sealed["change_summary"]["kind"],
            reviewer.kinds().count("summary")) == (True, 1, "built", 1)
    assert events.index("summary:start") < events.index("discovery:end")
    assert (events.index("summary:end") < events.index("discovery:end")) is (order == "summary-first")
    assert [k for k in reviewer.kinds() if k != "summary"] == ["discovery", "challenge", "confidence", "risk"]


def _saturation_hooks(total_batches: int) -> tuple[dict[str, Any], Callable[[], tuple[int, int]]]:
    state = {"active": 0, "peak": 0, "started": 0, "finished": 0, "finished_at_summary": -1}
    first_wave, summary_entered = anyio.Event(), anyio.Event()
    async def track(kind: str, val: dict[str, Any]) -> dict[str, Any]:
        state["active"] += 1
        state["peak"] = max(state["peak"], state["active"])
        if kind == "discovery":
            state["started"] += 1
            if state["started"] == 2:
                first_wave.set()
            elif state["started"] == 1:
                await first_wave.wait()
            elif state["started"] == total_batches:
                await summary_entered.wait()
            state["finished"] += 1
        else:
            state["finished_at_summary"] = state["finished"]
            summary_entered.set()
        state["active"] -= 1
        return val
    hooks = {"discovery": lambda _b, v, _i: track("discovery", v), "summary": lambda _b, v, _i: track("summary", v)}
    return hooks, lambda: (state["peak"], state["finished_at_summary"])


async def _assert_saturated_summary_priority(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("DAYDREAM_FANOUT_CONCURRENCY", "2")
    split_repo = tmp_path / "split"
    modules = {f"m{i:02d}.py": "VALUE = 1\n" for i in range(17)}
    seed_feature_branch(split_repo, base=modules, feature=dict.fromkeys(modules, "VALUE = 0\n"))
    sat_hooks, read_sat = _saturation_hooks(5)
    split_reviewer = Reviewer(claimed=lambda _: False, hooks=sat_hooks)
    install(monkeypatch, split_reviewer)
    split_res = await run_committed_review(request_for(split_repo, change_summary=True))
    assert (split_res.complete, sealed_of(split_res)["change_summary"]["kind"], *read_sat(),
    split_reviewer.kinds().count("summary")) == (True, "built", 2, 4, 1)


async def test_concurrent_change_summary_orders_cancellation_priority_and_serial_fallback(
tmp_path: Path, monkeypatch: pytest.MonkeyPatch, ) -> None:
    repo = subject_repo(tmp_path)
    for order in ("summary-first", "discovery-first"):
        await _assert_summary_order(repo, monkeypatch, order)
    both_running, summary_cancelled = anyio.Event(), False
    running_task: list[asyncio.Task[CommittedReviewResult]] = []
    async def block_discovery(_b: HostToolBinding, val: dict[str, Any], _: int) -> dict[str, Any]:
        await both_running.wait()
        running_task[0].cancel("stop both")
        await anyio.sleep_forever()
        return val
    async def block_summary(_b: HostToolBinding, val: dict[str, Any], _: int) -> dict[str, Any]:
        nonlocal summary_cancelled
        both_running.set()
        try:
            await anyio.sleep_forever()
        except asyncio.CancelledError:
            summary_cancelled = True
            raise
        return val
    install(monkeypatch, Reviewer(hooks={"discovery": block_discovery, "summary": block_summary}))
    running_task.append(asyncio.create_task(run_committed_review(request_for(repo, change_summary=True))))
    with pytest.raises(asyncio.CancelledError, match="stop both"):
        await running_task[0]
    cancelled = json.loads((repo / ".daydream/committed-review.json").read_text())
    assert (summary_cancelled, cancelled["terminal_result"]["pipeline_state"], cancelled["change_summary"]) == (
    True, "cancelled", {"kind": "unavailable", "reason": "incomplete_review"})
    monkeypatch.setenv("DAYDREAM_FANOUT_CONCURRENCY", "1")
    serial_reviewer = Reviewer()
    install(monkeypatch, serial_reviewer)
    serial_res = await run_committed_review(request_for(repo, change_summary=True, risk=True))
    assert (serial_res.complete, serial_reviewer.kinds()) == (
    True, ["discovery", "challenge", "confidence", "risk", "summary"])
    await _assert_saturated_summary_priority(tmp_path, monkeypatch)


async def test_cancelled_challenge_installs_truthful_partial_output_then_propagates(
tmp_path: Path, monkeypatch: pytest.MonkeyPatch, ) -> None:
    repo = subject_repo(tmp_path)
    cancellation = asyncio.CancelledError("caller interrupted")
    def interrupt(_binding: HostToolBinding, _value: dict[str, Any], _: int) -> dict[str, Any]: raise cancellation
    def replace_storage(_binding: HostToolBinding) -> None:
        root = reviewer.calls[-1]["cwd"]
        (root / ".git").rename(root.parent / "moved-storage")
        (root / ".git").symlink_to(root.parent / "moved-storage", target_is_directory=True)
    async def failing_cancel(_self: PiBackend) -> None: raise RuntimeError("native cleanup failed")
    monkeypatch.setattr(PiBackend, "cancel", failing_cancel)
    reviewer = Reviewer(hooks={"challenge": interrupt}, after={"discovery": replace_storage})
    install(monkeypatch, reviewer)
    with pytest.raises(asyncio.CancelledError) as raised:
        await run_committed_review(request_for(repo, change_summary=True, diagram=True))
    assert raised.value is cancellation
    root = reviewer.calls[0]["cwd"]
    value = json.loads((repo / ".daydream/committed-review.json").read_text())
    terminal = value["terminal_result"]
    assert (root.is_dir(), (root.parent / "moved-storage").is_dir(), terminal["pipeline_state"],
    terminal["analysis_state"], "interruption" in terminal["reason_codes"],
    [outcome(e) for e in value["attempts"]], value["change_summary"], value["diagram"]) == (
    True, True, "cancelled", "incomplete", True, [("discovery", True, None), ("challenge", False, "interruption")],
    {"kind": "unavailable", "reason": "incomplete_review"}, {"kind": "unavailable", "reason": "incomplete_review"})
    assert terminal["targets"]["reviewed"] == 2
    assert [c["disposition"] for c in value["claims"]] == ["unresolved"]
    assert ({(s["kind"], s["stop"]["code"], s["cleanup_complete"]) for s in value["host_stops"]},
    json.loads((repo / ".daydream/review-summary.json").read_text())["counts"]["findings"]["delivered"]) == (
    {("cleanup", "backend_failure", False)}, 0)


def test_enrichment_diff_packet_waterfills_excerpts_and_samples_other_files() -> None:
    """Packet excerpts water-fill the byte budget on UTF-8 boundaries; binaries and other-file counts stay exact."""
    small_diff = "+x\n"
    huge_two = "é" * 20_000
    huge_three = "€" * 15_000
    selected = [
        FileStat(path="tiny.py", added_lines=1, removed_lines=0, binary=False),
        FileStat(path="binary.bin", added_lines=0, removed_lines=0, binary=True),
        FileStat(path="huge_two.py", added_lines=2, removed_lines=1, binary=False),
        FileStat(path="huge_three.py", added_lines=3, removed_lines=2, binary=False),
    ]
    rest = [FileStat(path=f"other_{index:02d}.py", added_lines=1, removed_lines=1, binary=False)
            for index in range(57)]
    packet = diff_packet(
        selected,
        [*selected, *rest],
        {"tiny.py": small_diff, "binary.bin": "+should-not-be-used\n",
         "huge_two.py": huge_two, "huge_three.py": huge_three},
    )
    files = cast("list[dict[str, Any]]", packet["selected_files"])
    assert [row["path"] for row in files] == ["tiny.py", "binary.bin", "huge_two.py", "huge_three.py"]
    tiny, binary, two, three = files
    assert (tiny["diff_excerpt"], tiny["truncated"]) == (small_diff, False)
    assert (binary["diff_excerpt"], binary["truncated"]) == (None, False)
    two_excerpt, three_excerpt = cast("str", two["diff_excerpt"]), cast("str", three["diff_excerpt"])
    assert (two["truncated"], three["truncated"]) == (True, True)
    sizes = [len(text.encode("utf-8")) for text in (small_diff, two_excerpt, three_excerpt)]
    assert sum(sizes) <= EXCERPTS_MAX_BYTES
    assert all(excerpt and set(excerpt) == {char}
               for excerpt, char in ((two_excerpt, "é"), (three_excerpt, "€")))
    assert abs(sizes[1] - sizes[2]) <= 3
    assert packet["change"] == {
        "total_files": 61, "more_files": 57, "total_added_lines": 63, "total_removed_lines": 60}
    assert packet["other_files_sample"] == [f"other_{index:02d}.py" for index in range(OTHER_FILES_SAMPLE)]
    assert packet["other_files_omitted"] == 7


def test_enrichment_cut_keeps_utf8_boundaries_within_field_budget() -> None:
    """Excerpt cutting respects FIELD_MAX_BYTES without splitting a multibyte character."""
    assert cut("short") == "short"
    text = "a" + "é" * 400
    bounded = cut(text)
    encoded = bounded.encode("utf-8")
    assert text.startswith(bounded)
    assert bounded
    assert len(encoded) <= FIELD_MAX_BYTES
    assert len(encoded) > FIELD_MAX_BYTES - len("é".encode())
    assert set(bounded) == {"a", "é"}
    assert cut("€" * 400) == "€" * (FIELD_MAX_BYTES // 3)


async def test_spent_wall_clock_refuses_challenge_at_the_host_ledger(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, fake_clock: FakeClock,
) -> None:
    """The host ledger, not the model, refuses work past its deadline."""
    repo = subject_repo(tmp_path)

    def spend(binding: HostToolBinding) -> None:
        root = binding.budget
        while root.parent is not None:
            root = root.parent
        assert root.deadline is not None
        fake_clock.monotonic_value = root.deadline + 1

    reviewer = Reviewer(after={"discovery": spend})
    install(monkeypatch, reviewer)
    result = await run_committed_review(request_for(repo, risk=True))
    value = sealed_of(result)
    assert reviewer.kinds() == ["discovery"]
    assert [(s["kind"], s["stop"]["code"]) for s in value["host_stops"]] == [
        ("challenge", "host_wall_budget_exhaustion")]
    terminal = value["terminal_result"]
    assert (terminal["analysis_state"], terminal["pipeline_state"], terminal["phases"]["challenge"]["reason_codes"]
            ) == ("incomplete", "failed", ["host_wall_budget_exhaustion"])
    assert ([c["disposition"] for c in value["claims"]], value["findings"], value["risk"], value["diagram"]) == (
        ["unresolved"], [], {"kind": "unrated", "reason": "incomplete_coverage"},
        {"kind": "unavailable", "reason": "not_requested"})
    assert (result.output_installed, result.output_error, (repo / ".review-output.md").exists()) == (True, None, True)


@pytest.mark.parametrize(("hosted", "repaired"), [(False, GROUNDED), (True, GROUNDED), (False, UNGROUNDED)],
ids=["grounded", "hosted", "ungrounded"])
async def test_requested_diagram_grounds_one_repair_and_seals_host_rendered_mermaid(
tmp_path: Path, monkeypatch: pytest.MonkeyPatch, operator_policy: HostedReviewPolicy, *, hosted: bool,
repaired: dict[str, Any], ) -> None:
    repo = tmp_path / "layered"
    seed_diagram_repo(repo)
    reviewer = Reviewer(hooks={"diagram": lambda *_: INVENTED, "diagram-repair": lambda *_: repaired})
    install(monkeypatch, reviewer)
    monkeypatch.setattr(PiBackend, "validate_hosted_policy", _readiness)
    request = (CommittedReviewRequest(repo, git(repo, "rev-parse", "main"), hosted_policy=operator_policy,
        diagram=True) if hosted else request_for(repo, author=f"Draws it ({SENTINEL}).", diagram=True))
    value = sealed_of(await run_committed_review(request))
    author, repair = (call for call in reviewer.calls if call["kind"].startswith("diagram"))
    assert ([call["kind"] for call in reviewer.calls], value["terminal_result"]["analysis_state"]) == (
    ["discovery", "diagram", "diagram-repair"], "complete")
    packet = judge_packet(repair["prompt"])[1]  # type: ignore[index]
    assert (packet["previous_spec"], packet["rejected"], packet["changed_line_ranges"]["store/db.py"]) == (
        INVENTED, [{"element": "participant", "ref": "Cache", "reason": "PARTICIPANT_FILE_MISSING"},
                   {"element": "message", "ref": "4", "reason": "CALLEE_NOT_DEFINED_IN_TARGET"}], [[1, 2]])
    for call in (author, repair):
        assert (call["read_only"], call["cwd"], call["budget"].limit <= 24) == (True, reviewer.calls[0]["cwd"], True)
        assert call["binding"].allowed_tools == (pi_hosted.HOSTED_PI_SUBMISSION_TOOLS if hosted else None)
        assert SENTINEL not in call["prompt"] + call["review_system_instructions"]
    if repaired is UNGROUNDED:
        assert value["diagram"] == {"kind": "unavailable", "reason": "ungrounded"}
        return
    assert (value["diagram"]["kind"], value["diagram"]["generator"]["id"]) == ("sequence", "model")
    assert value["diagram"]["mermaid"] == "\n".join([
        "sequenceDiagram", "    participant P1 as Client", "    participant P2 as API", "    participant P3 as Orders",
        "    participant P4 as Store", "    P1->>P2: POST /orders", "    opt valid request",
        "        P2->>P3: place_order", "        P3->>P4: save #lt;rows#gt; then commit", "        P4-->>P3: record",
        "    end"])
    report = (operator_policy.output_dir / "review-output.md" if hosted else repo / ".review-output.md").read_text()
    assert f"## Sequence diagram\n\n```mermaid\n{value['diagram']['mermaid']}\n```" in report


@pytest.mark.parametrize("failure", ["unanswered", "oversized"])
async def test_a_failed_diagram_never_changes_the_review( tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
    failure: str,) -> None:
    monkeypatch.delenv("DAYDREAM_FANOUT_CONCURRENCY", raising=False)
    repo = tmp_path / "layered"
    seed_diagram_repo(repo)
    risk_entered, diagram_entered = anyio.Event(), anyio.Event()
    async def concurrent_risk(_b: HostToolBinding, val: dict[str, Any], _: int) -> dict[str, Any]:
        risk_entered.set()
        with anyio.fail_after(5.0):
            await diagram_entered.wait()
        return val
    async def concurrent_diagram(_b: HostToolBinding, _val: dict[str, Any], _: int) -> dict[str, Any]:
        diagram_entered.set()
        with anyio.fail_after(5.0):
            await risk_entered.wait()
        if failure == "unanswered":
            raise RuntimeError("model stream ended")
        return GROUNDED
    reviewer = Reviewer(claimed=lambda file: file == "store/db.py",
    hooks={"risk": concurrent_risk, "diagram": concurrent_diagram})
    install(monkeypatch, reviewer)
    monkeypatch.setattr(review_diagram, "DIAGRAM_MERMAID_MAX_CHARS", 10)
    result = await run_committed_review(request_for(repo, risk=True, diagram=True))
    value, kinds = sealed_of(result), reviewer.kinds()
    assert (result.complete, kinds[:3], set(kinds[3:]), len(value["findings"]), value["risk"]["kind"],
    value["diagram"]) == ( True, ["discovery", "challenge", "confidence"], {"risk", "diagram"}, 1, "rated",
    {"kind": "unavailable", "reason": "generation_failed"})
    if failure != "unanswered":
        return
    monkeypatch.setenv("DAYDREAM_FANOUT_CONCURRENCY", "1")
    active = peak = 0
    async def gated(_b: HostToolBinding, val: dict[str, Any], _: int) -> dict[str, Any]:
        nonlocal active, peak
        active += 1
        peak = max(peak, active)
        await anyio.lowlevel.checkpoint()
        active -= 1
        return val
    install(monkeypatch, Reviewer(claimed=lambda file: file == "store/db.py", hooks={"risk": gated,
        "diagram": gated}))
    final = await run_committed_review(request_for(repo, risk=True, diagram=True))
    assert (final.complete, peak) == (True, 1)


async def test_requests_without_review_authority_are_refused_before_source_preparation(
tmp_path: Path, monkeypatch: pytest.MonkeyPatch, ) -> None:
    repo = subject_repo(tmp_path)
    base = git(repo, "rev-parse", "main")
    monkeypatch.setattr(committed_review, "open_workspace", lambda *_a, **_k: pytest.fail("source prepared"))
    capture = RunSpec(models=ModelChoice(backend="pi"), evidence=EvidenceOptions(capture=True))
    for fields, refusal in (({"risk": 1}, "must be booleans"),
                            ({"local": True, "hosted_policy": object()}, "without hosted/immutable authority"),
                            ({"immutable_bundle": tmp_path / "x.bundle"}, "requires a versioned immutable input"),
                            ({"immutable_input": {"schema_version": 1}}, "validated ImmutableReviewInput"),
                            ({"operator_instructions": "\x00"}, r"refused character U\+0000"),
                            ({"spec": capture}, "owns its bundle")):
        with pytest.raises(ValueError, match=refusal):
            await run_committed_review(CommittedReviewRequest(repo, base, **fields))
    with pytest.raises(ValueError, match="exceeds its encoded UTF-8 bound"):
        await run_committed_review(request_for(repo, author="é" * HISTORICAL_CONTEXT_MAX_BYTES))
    fitted = fit_author_context("é" * HISTORICAL_CONTEXT_MAX_BYTES)
    assert len(fitted.encode()) <= HISTORICAL_CONTEXT_MAX_BYTES
    monkeypatch.setattr(committed_review, "resolve_backend",
    lambda *_a, **_k: SimpleNamespace(capabilities=BackendCapabilities()))
    with pytest.raises(ValueError, match=r"requires a backend with native host tools .* 'custom' does not serve"):
        await run_committed_review(CommittedReviewRequest(
        repo, base, spec=RunSpec(models=ModelChoice(backend="custom"))))
    assert not (repo / ".daydream").exists()


async def test_committed_review_completes_through_native_codex_host_tools(
tmp_path: Path, monkeypatch: pytest.MonkeyPatch, ) -> None:
    repo = subject_repo(tmp_path)
    request = request_for(repo, backend="codex", operator_instructions=GUIDANCE,
    profile=_profile_with_pipeline(reviewer_investigation_budget_s=90, reviewer_tool_call_budget=12))
    monkeypatch.setattr("daydream.retry.sample_retry_delay", lambda _cap: 0.0)
    codex = install_codex_lifecycle_cli(tmp_path / "codex", run_search=True)
    monkeypatch.setenv("PATH", os.pathsep.join([str(codex.bin_dir), *(
    e for e in os.environ["PATH"].split(os.pathsep) if shutil.which("daydream", path=e) is None)]))
    monkeypatch.setenv("HTTP_PROXY", "http://127.0.0.1:9")
    monkeypatch.setenv("no_proxy", "proxied.invalid")
    monkeypatch.delenv("NO_PROXY", raising=False)
    result = await run_committed_review(request)
    rows = [row["host"] for row in codex.observations() if row["host"] is not None
    and " Committed review assignment: " in row["host"]["prompt"]]
    assert sorted(assignment_of(h["prompt"])["kind"] for h in rows) == ["challenge", "discovery", "discovery"]
    (_searched,) = [h for h in rows if "search" in h]
    (_retried,) = [h for h in rows if "Retry dispatch-time snapshot" in h["prompt"]]
    assert '"matches": [{"path": "api.py", "line": 1, "text": "VALUE = 0"}]' in _searched["search"]
    assert [(name, failed) for name, failed, _ in _retried["calls"]][:3] == [
        ("review_source", False), ("structured_output", True), ("structured_output", False)]
    assert len({host["token"] for host in rows}) == 3
    for host in rows:
        registration = {k: v for k, v in host["overrides"].items() if k != "model_reasoning_effort"}
        assert registration.pop("mcp_servers.daydream.url").startswith("http://127.0.0.1:")
        assert not evidence_holds(repo, host["token"])
        assert registration == {
            "mcp_servers.daydream.bearer_token_env_var": "DAYDREAM_HOST_TOOLS_TOKEN",
            "mcp_servers.daydream.required": True,
            "mcp_servers.daydream.default_tools_approval_mode": "approve",
            "shell_environment_policy.set.DAYDREAM_HOST_TOOLS_TOKEN": ""}
        assert (host["token_exposed"], host["refused"], host["no_proxy"], sorted(host["tools"])) == (
            False, [403, 403, 405], ["proxied.invalid,127.0.0.1"] * 2, ["review_source", "structured_output"])
        # Operator guidance and search guidance reach system instructions once (not duplicated into prompt),
        # with the host token on the final line and no wall-clock countdown in instructions.
        system, prompt = host["instructions"], host["prompt"]
        assert (sum(line.startswith(OPERATOR_GUIDANCE_LINE) for line in system.split("\n")), SENTINEL in prompt,
                system.count(REPOSITORY_SEARCH_GUIDANCE), prompt.count(REPOSITORY_SEARCH_GUIDANCE),
                "hard wall allowance" in system + prompt, "review_admit" in system + prompt,
                prompt.count(SUPPLIED)) == (1, False, 1, 0, False, False,
                                            2 * (assignment_of(prompt)["kind"] == "discovery"))
        assert system.rstrip("\n").splitlines()[-1].startswith("This dispatch's host token: ")
        assert assignment_of(prompt)["captured_root"] == "."
        framing_token = prompt.split(" ", 1)[0]
        assert f"\n{framing_token} Reviewer dispatch-time snapshot:" in prompt
    value = sealed_of(result)
    assert (result.output_installed, value["terminal_result"]["analysis_state"]) == (True, "complete")
    assert [finding["title"] for finding in value["findings"]] == ["Zero divides the caller"]
    assert [outcome(attempt) for attempt in value["attempts"]] == [
        ("discovery", True, None), ("challenge", True, None)]
    assert result.summary is not None
    assert result.summary["retries"] == {"total": 1, "by_reason": {"TRANSPORT": 1}}
    assert {kind: (context["backend"], context["phase"])
            for kind, context in value["settings"]["native_contexts"].items()} == {
        "discovery": ("codex", "review"), "challenge": ("codex", "arbiter")}
    assert root_trajectory(repo)["session_id"] == value["run_id"]
    assert not evidence_holds(repo, SENTINEL)
    assert len({h["prompt"] for h in rows if "Admitted by earlier attempts of this work: " in h["prompt"]}) == 1


@pytest.fixture
def operator_policy(tmp_path: Path) -> HostedReviewPolicy:
    (tmp_path / "operator").mkdir()
    return HostedReviewPolicy(
    agent_dir=tmp_path / "operator", environment={"PATH": os.environ["PATH"]}, output_dir=tmp_path / "output",
    private_base=tmp_path / "private", profile=ResolvedProfile(build_default_profile(), "operator"),
    trusted_prepared_source=True)


@pytest.fixture
def no_native_work(monkeypatch: pytest.MonkeyPatch) -> None:
    async def native_work(_self: PiBackend) -> None: raise AssertionError("invalid evidence reached native work")
    monkeypatch.setattr(PiBackend, "validate_hosted_policy", native_work)


def _bundled(repo: Path, tmp_path: Path, value: dict[str, Any]) -> Path:
    bundle = tmp_path / "captured.bundle"
    git(repo, "bundle", "create", str(bundle), "--all")
    value["materialization"]["bundle_sha256"] = hashlib.sha256(bundle.read_bytes()).hexdigest()
    return bundle


AT_BOUND = {"title": "\U0001f600" * 256, "body": "\U0001f600" * 65536, "context": "é" * 32768}
ENVELOPE_FAULTS: list[tuple[Callable[[dict[str, Any]], object], str]] = [
    (lambda v: v.update(schema_version=9), "immutable"), (lambda v: v.update(schema_version=1.0), "immutable"),
    (lambda v: v.update(unknown=True), "immutable"),
    (lambda v: v["provenance"].update(head_sha="a" * 40), "differ from captured original"),
    (lambda v: v["provenance"].update(repository="o/.."), "malformed"),
    (lambda v: v["materialization"].update(kind="synthetic"), "two-commit base"),
    (lambda v: v["provenance"].update(title="\ud800"), r"\.provenance\.title$"),
    (lambda v: v["provenance"].update(title=AT_BOUND["title"] + "a"), r"at \$\.provenance\.title$"),
    (lambda v: v["provenance"].update(body=AT_BOUND["body"] + "a"), r"at \$\.provenance\.body$"),
    (lambda v: v["provenance"].update(context=AT_BOUND["context"] + "a"), "UTF-8 bound")]


async def test_immutable_envelope_rejects_unsupported_or_inconsistent_identity(
tmp_path: Path, operator_policy: HostedReviewPolicy, ) -> None:
    repo = tmp_path / "source"
    seed_feature_branch(repo, base={"api.py": "VALUE = 1\n"}, feature={"api.py": "VALUE = 0\n"})
    envelope = immutable_envelope(repo)
    envelope["provenance"].update(AT_BOUND)
    for fault, refusal in ENVELOPE_FAULTS:
        value = copy.deepcopy(envelope)
        fault(value)
        with pytest.raises(ValueError, match=refusal):
            ImmutableReviewInput(value)
    identity = ImmutableReviewInput(envelope)
    with pytest.raises(pi_hosted.UnsupportedHostedPolicy, match="explicit HostedReviewPolicy authority"):
        await run_committed_review(CommittedReviewRequest(repo, git(repo, "rev-parse", "main"),
        immutable_input=identity))
    with pytest.raises(ValueError, match="differs from materialized requested base"):
        await run_committed_review(CommittedReviewRequest(repo, git(repo, "rev-parse", "HEAD"),
        immutable_input=identity, hosted_policy=operator_policy))
    assert not operator_policy.private_base.exists()


type PrepareFault = Callable[[Path, Path, str, dict[str, Any]], Path | None]


def _identity_fault(_repo: Path, _tmp: Path, fault: str, value: dict[str, Any]) -> None:
    key = {"head": "head_sha", "base": "comparison_base_sha", "tree": "head_tree_sha",
    "review-key": "review_diff_key"}[fault]
    materialization = value["materialization"]
    materialization[key] = (materialization["head_sha"] if fault == "base"
    else "a" * (64 if fault == "review-key" else 40))
    if fault in {"head", "base"}:
        value["provenance"][key] = materialization[key]


def _object_fifo_fault(repo: Path, _tmp: Path, _fault: str, value: dict[str, Any]) -> None:
    oid = value["materialization"]["head_sha"]
    (repo / ".git/objects" / oid[:2] / oid[2:]).unlink()
    os.mkfifo(repo / ".git/objects" / oid[:2] / oid[2:])


def _symlink_parent_fault(repo: Path, tmp_path: Path, _fault: str, value: dict[str, Any]) -> None:
    (repo / "nested").mkdir()
    (repo / "nested/link").symlink_to("../api.py")
    git(repo, "add", "nested/link")
    commit(repo, "capture a symlink under a real parent")
    value.update(immutable_envelope(repo))
    (repo / "nested").rename(tmp_path / "outside-nested")
    (repo / "nested").symlink_to(tmp_path / "outside-nested", target_is_directory=True)


def _ref_fault(repo: Path, tmp_path: Path, fault: str, value: dict[str, Any]) -> None:
    if fault == "ref-symlink":
        refs = repo / ".git/refs/heads"
        refs.rename(tmp_path / "outside-refs")
        refs.symlink_to(tmp_path / "outside-refs", target_is_directory=True)
    else:
        (repo / ".git/refs/heads/feature").unlink()
        (repo / ".git/packed-refs").write_text(
            f"{value['materialization']['head_sha']} invalid refs/heads/feature\n")


def _size_fault(repo: Path, _tmp: Path, _fault: str, value: dict[str, Any]) -> None:
    original = repo / "too-large.txt"
    original.write_text("x" * (8 * 1024 * 1024 - 1) + "\n")
    copies = [f"copy-{index}.txt" for index in range(32)]
    for name in copies:
        os.link(original, repo / name)
    git(repo, "add", "--", original.name, *copies)
    head = commit(repo, "capture an unsupported compressible text blob")
    value["provenance"]["head_sha"] = head
    value["materialization"].update(head_sha=head, head_tree_sha=git(repo, "rev-parse", head + "^{tree}"))


def _in_place_fault(repo: Path, tmp_path: Path, _fault: str, value: dict[str, Any]) -> Path:
    return _bundled(repo, tmp_path, value)


FAULTS: dict[str, tuple[PrepareFault, type[Exception], str]] = {
"authority": (lambda *_: None, ValueError, "trusted_prepared_source=True"),
"head": (_identity_fault, GitError, "checkout HEAD differs"),
"base": (_identity_fault, GitError, "does not match the local merge base"),
"tree": (_identity_fault, GitError, "tree identity mismatch"),
"review-key": (_identity_fault, GitError, "review diff identity mismatch"),
"in-place-checkout": (_in_place_fault, GitError, "must be the materialized head tree with an empty .git"),
"object-fifo": (_object_fifo_fault, GitError, "bounded regular file"),
"symlink-parent": (_symlink_parent_fault, GitError, "checkout differs from captured raw"),
"ref-symlink": (_ref_fault, GitError, "HEAD reference is malformed"),
"ref-packed-suffix": (_ref_fault, GitError, "HEAD reference is unavailable"),
"source-total-size": (_size_fault, SourceTooLargeError, "files exceed the supported size")}
SHARED = {"authority", "head", "base", "tree", "review-key", "in-place-checkout"}


@pytest.mark.usefixtures("no_native_work")
async def test_immutable_invalid_evidence_fails_before_native_work( tmp_path: Path,
    operator_policy: HostedReviewPolicy,) -> None:
    shared = tmp_path / "source"
    seed_feature_branch(shared, base={"api.py": "VALUE = 1\n"}, feature={"api.py": "VALUE = 0\n"})
    envelope = immutable_envelope(shared)
    for fault, (prepare, error, match) in FAULTS.items():
        (tmp_path / fault).mkdir()
        repo = shared if fault in SHARED else tmp_path / fault / "source"
        if repo != shared:
            shutil.copytree(shared, repo, symlinks=True)
        value = copy.deepcopy(envelope)
        bundle = prepare(repo, tmp_path / fault, fault, value)
        policy = replace(operator_policy, trusted_prepared_source=fault != "authority")
        tracemalloc.start()
        try:
            with pytest.raises(error, match=match) as raised:
                await run_committed_review(CommittedReviewRequest(
                repo, value["materialization"]["requested_base_sha"], hosted_policy=policy,
                immutable_input=ImmutableReviewInput(value), immutable_bundle=bundle))
        finally:
            peak = tracemalloc.get_traced_memory()[1]
            tracemalloc.stop()
        assert error is not GitError or type(raised.value) is GitError, fault
        assert (peak < 16 * 1024 * 1024, policy.output_dir.exists()) == (True, False), fault
        assert fault != "authority" or not policy.private_base.exists()


@pytest.mark.usefixtures("no_native_work")
async def test_immutable_synthetic_bundle_rejects_attested_extra_commit_history(
tmp_path: Path, operator_policy: HostedReviewPolicy, ) -> None:
    original = tmp_path / "original"
    seed_feature_branch(original, base={"api.py": "VALUE = 1\n"}, feature={"api.py": "VALUE = 0\n"})
    bundle = tmp_path / "captured.bundle"
    value = synthetic_bundle_input(original, bundle).to_dict()
    local = value["materialization"]
    extra = git(original, "commit-tree", local["comparison_tree_sha"], "-m", "unexpected original history")
    pack = GitRepo(original).run("pack-objects", "--stdout", "--revs", check="fixture bundle packing failed",
                                 input=f"{local['comparison_base_sha']}\n{local['head_sha']}\n{extra}\n".encode())
    bundle.write_bytes(bundle.read_bytes().partition(b"\n\n")[0] + b"\n\n" + pack.stdout)
    for fault, digest, refusal in (("extra-history", hashlib.sha256(bundle.read_bytes()).hexdigest(),
    "contains extra commit history"), ("digest", "0" * 64, "bundle digest mismatch")):
        local["bundle_sha256"] = digest
        (tmp_path / fault).mkdir()
        with pytest.raises(GitError, match=refusal):
            await run_committed_review(CommittedReviewRequest(
            tmp_path / fault, local["requested_base_sha"], hosted_policy=operator_policy,
            immutable_input=ImmutableReviewInput(value), immutable_bundle=bundle))
        assert not operator_policy.output_dir.exists()


async def _readiness(_self: PiBackend) -> None: return None


def _hostile_repository(repo: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, *,
changed: bool) -> tuple[Path, dict[str, Any]]:
    attributes = "api.py filter=hostile diff=hostile\n"
    seed_feature_branch(repo, base={"api.py": "VALUE = 1\n", ".gitattributes": attributes},
                        feature={"api.py": "VALUE = 0\n", ".gitattributes": attributes})
    if not changed:
        git(repo, "update-ref", "refs/heads/main", git(repo, "rev-parse", "HEAD"))
    else:
        git(repo, "update-ref", "refs/heads/main", git(repo, "commit-tree", git(repo, "rev-parse", "main^{tree}"),
        "-p", git(repo, "rev-parse", "main"), "-m", "advanced"))
        git(repo, "repack", "-adb", "--write-bitmap-index")
        git(repo, "pack-refs", "--all")
    envelope = immutable_envelope(repo)
    marker = tmp_path / "forbidden-git-effect"
    (repo / ".git/hooks/post-checkout").write_text(f"#!/bin/sh\ntouch '{marker}'\n")
    (repo / ".git/hooks/post-checkout").chmod(0o755)
    for key, setting in (("filter.hostile.smudge", f"touch '{marker}'; cat"),
    ("diff.hostile.textconv", f"touch '{marker}'; echo TEXTCONV-OUTPUT; true"),
    ("diff.external", f"touch '{marker}'; echo EXTERNAL-OUTPUT; true"),
    ("diff.noprefix", "true"), ("color.diff", "always"), ("include.path", str(tmp_path / "malformed-global"))):
        git(repo, "config", key, setting)
    (tmp_path / "malformed-global").write_text("this is not valid Git configuration\n")
    monkeypatch.setenv("GIT_CONFIG_GLOBAL", str(tmp_path / "malformed-global"))
    return marker, envelope


def _forbid_github(boundaries: pytest.MonkeyPatch, attempts: list[str]) -> None:
    def forbidden(*_args: object, **_kwargs: object) -> NoReturn:
        attempts.append("GitHub invocation or credential resolution")
        raise AssertionError(attempts[-1])
    boundaries.setattr(github, "TRANSPORT", httpx.MockTransport(forbidden))
    for name in ("resolve_run_identity", "resolve_user_identity", "resolve_credentials"):
        boundaries.setattr(github_app, name, forbidden)


def _fail_findings_install(monkeypatch: pytest.MonkeyPatch, findings: Path) -> None:
    real_replace = Path.replace
    def fail_install(staged: Path, destination: str | os.PathLike[str]) -> Path:
        if Path(destination) == findings:
            raise OSError("install failed")
        return real_replace(staged, destination)
    monkeypatch.setattr(Path, "replace", fail_install)


def _assert_inert_discovery(
    reviewer: Reviewer, value: dict[str, Any], repo: Path, policy: HostedReviewPolicy,) -> None:
    discovery = reviewer.calls[0]
    assert (Path(discovery["cwd"]) != repo, discovery["binding"].allowed_tools) == (
        True, pi_hosted.HOSTED_PI_SINGLE_BATCH_TOOLS)
    assert ("diff --git a/api.py b/api.py\n" in discovery["prompt"],
            "-VALUE = 1\n+VALUE = 0\n" in discovery["prompt"],
            not any(t in discovery["prompt"] for t in ("TEXTCONV-OUTPUT", "EXTERNAL-OUTPUT", "\x1b["))) == (
        True, True, True)
    assert set(discovery["work"]["profile"]["historical_context"]["fields"]) == {"title", "body", "context"}
    assert "captured/repository" not in discovery["prompt"] + discovery["review_system_instructions"]
    frozen, = (policy.private_base / "workspaces").glob("*/runs/*")
    retained, = frozen.glob(".explicit/*/committed-review.json")
    assert json.loads(retained.read_text()) == value


def _assert_offline_export(result: CommittedReviewResult, envelope: dict[str, Any], output: Path,
fake_gh: FakeGitHubClient) -> None:
    exported = json.loads((output / "findings.json").read_text())
    assert (exported["findings"], exported["head_sha"], exported["terminal_result"]) == (
    [], envelope["provenance"]["head_sha"], sealed_of(result)["terminal_result"])
    assert json.loads((output / "review-summary.json").read_text()) == result.summary
    trajectory = read_trajectory(output / RUN_DOCUMENT_NAME)
    assert (trajectory["extra"]["pr_repo"], trajectory["extra"]["pr_number"]) == ("captured/repository", 1421)
    provenance = envelope["provenance"]
    assert publish_findings_artifact(output / "findings.json", ArtifactEvent(
    pr_number=1421, repo="captured/repository", head_sha=provenance["head_sha"],
    base_sha=provenance["requested_base_sha"], comparison_sha=provenance["comparison_base_sha"],
    bot_login="daydream", approve_on_clean=True), auth=None, console=Console()) == 0
    posts = fake_gh.calls("POST", "/repos/captured/repository/pulls/1421/reviews")
    assert [post.payload["event"] for post in posts] == ["APPROVE"]


@pytest.mark.parametrize("changed", [False, True], ids=["no-diff", "install-failure"])
async def test_immutable_review_uses_only_captured_evidence_and_inert_source(
tmp_path: Path, monkeypatch: pytest.MonkeyPatch, operator_policy: HostedReviewPolicy, fake_gh: FakeGitHubClient,
*, changed: bool, ) -> None:
    repo = tmp_path / "source"
    marker, envelope = _hostile_repository(repo, tmp_path, monkeypatch, changed=changed)
    reviewer = Reviewer()
    install(monkeypatch, reviewer)
    monkeypatch.setattr(PiBackend, "validate_hosted_policy", _readiness)
    if changed:
        _fail_findings_install(monkeypatch, operator_policy.output_dir / "findings.json")
    attempts: list[str] = []
    with monkeypatch.context() as boundaries:
        _forbid_github(boundaries, attempts)
        result = await run_committed_review(CommittedReviewRequest(
        repo, envelope["materialization"]["requested_base_sha"], immutable_input=ImmutableReviewInput(envelope),
        hosted_policy=operator_policy))
    assert (attempts, fake_gh.records, marker.exists(), (repo / ".daydream").exists()) == ([], [], False, False)
    value = sealed_of(result)
    assert (value["immutable_input"], value["subject"]["kind"]) == (envelope, "immutable")
    if changed:
        assert (result.output_installed, (operator_policy.output_dir / "findings.json").exists(),
        value["terminal_result"]["analysis_state"]) == (False, False, "complete")
        _assert_inert_discovery(reviewer, value, repo, operator_policy)
        return
    assert (result.complete, reviewer.calls) == (True, [])
    _assert_offline_export(result, envelope, operator_policy.output_dir, fake_gh)


def _tree_state(parent: Path) -> dict[str, tuple[int, ...]]:
    return {path.relative_to(parent).as_posix(): (info.st_ino, info.st_size, info.st_mode, info.st_mtime_ns,
    info.st_ctime_ns) for path in (parent, *parent.rglob("*")) for info in (path.lstat(),)}


def _unreadable_evidence(*_args: object, **_kwargs: object) -> NoReturn:
    raise ValueError("evidence document unreadable")


async def _assert_interrupted_record(request: CommittedReviewRequest, running: list[asyncio.Future[object]],
output: Path, store: Path) -> None:
    running.append(asyncio.ensure_future(run_committed_review(request)))
    with pytest.raises(asyncio.CancelledError, match="caller interrupted"):
        await running[0]
    assert not (output / "run-record.jsonl").exists()
    partial = output / "run-record.jsonl.partial"
    lines = partial.read_bytes().splitlines()
    envelope = json.loads(lines[0])
    assert (envelope["schema_version"], envelope["outcome"], len(lines)) == ("daydream.run.v6", "interrupted", 1)
    assert (envelope["trajectories"], envelope["completeness"]["trajectory"]) == (
    {"status": "failed", "value": None, "reason": "partial_evidence_unavailable"}, "failed")
    assert commit_run(store, partial).committed


def _interrupting(running: list[asyncio.Future[object]]) -> Callable[[HostToolBinding, dict[str, Any], int],
dict[str, Any]]:
    def interrupt(_binding: HostToolBinding, value: dict[str, Any], _: int) -> dict[str, Any]:
        running[0].cancel("caller interrupted hosted review")
        return value
    return interrupt


def _assert_run_record(lines: list[bytes], value: dict[str, Any], identity: ImmutableReviewInput,
                       telemetry: RunTelemetryIdentity) -> None:
    envelope = json.loads(lines[0])
    prov = envelope["provenance"]
    assert (envelope["outcome"], len(envelope["findings"]["value"]["items"]),
            envelope["findings"]["value"]["terminal_coverage"]) == ("success", 2, value["terminal_result"])
    assert prov["immutable_input"]["envelope_sha256"] == hashlib.sha256(identity.json_text.encode()).hexdigest()
    assert (prov["producer"]["commit"], prov["producer"]["install_source"], prov["attempt_id"], prov["job_id"],
            prov["external_trace_id"], envelope["trace_id"]) == (
        "abc123def456", "cloud-wheel", "hosted-att-42", "hosted-job-99", telemetry.trace_id, telemetry.trace_id)
    assert [json.loads(line)["trajectory_id"] for line in lines[1:2]] == [envelope["run_id"]]
    candidates = envelope["findings"]["value"]["candidate_claims"]
    assert (sum(c["survived"] for c in candidates), all(c["challenge_verdicts"] for c in candidates)) == (2, True)
    # Each claim and verdict links to the trajectory of the attempt that produced it.
    assert all(item["trajectory_id"] == f"{envelope['run_id']}:committed-{item['attempt_id']}"
               for c in candidates for item in (c, *c["challenge_verdicts"]))


def _assert_root_evidence(line: bytes, reviewer: Reviewer, telemetry: RunTelemetryIdentity) -> None:
    root_view: dict[str, Any] = read_document_view(json.loads(line)["evidence_jsonl"].encode("ascii"))
    assert (root_view["run_flow"], root_view["extra"]["attempt_id"], root_view["extra"]["trace_id"]) == (
        "committed-review", "hosted-att-42", telemetry.trace_id)
    events = {name: [e["metadata"] for e in root_view["extra"]["phase_events"] if e["event"] == name]
              for name in ("review_plan", "work_round", "work_dispatch")}
    assert [(p["decomposed"], p["total_targets"]) for p in events["review_plan"]] == [(True, 17)]
    rounds = {r["kind"]: r for r in events["work_round"]}
    assert len(events["work_dispatch"]) == len(reviewer.calls) - reviewer.kinds().count("summary")
    assert all(d["allocation"] is None for d in events["work_dispatch"] if d["kind"] in {"discovery", "follow_up"})
    assert (rounds["discovery"]["allocations"], bool(rounds["challenge"]["allocations"])) == ([], True)


def _materialized_bundle(tmp_path: Path) -> tuple[ImmutableReviewInput, Path, Path]:
    original = tmp_path / "original"
    modules = {f"m{index:02d}.py": "VALUE = 1\n" for index in range(17)}
    seed_feature_branch(original, base=modules, feature=dict.fromkeys(modules, "VALUE = 0\n"))
    bundle = tmp_path / "captured.bundle"
    identity = synthetic_bundle_input(original, bundle)
    (tmp_path.resolve() / "sealed").mkdir()
    source = tmp_path.resolve() / "sealed/tree"
    materialize_immutable_source(identity, bundle, source)
    return identity, bundle, source


def _assert_shared_round(calls: list[dict[str, Any]]) -> str:
    assert (len(calls) >= 2, len({call["review_system_instructions"] for call in calls})) == (True, 1)
    assert calls[0]["review_system_instructions"].rstrip("\n").splitlines()[-1].startswith(
        "This dispatch's host token: ")
    tokens = {cast("str", call["prompt"]).split(" ", 1)[0] for call in calls}
    assert len(tokens) == 1
    return next(iter(tokens))


def _assert_canonical_captured_root(calls: list[dict[str, Any]], host_root: Path) -> None:
    review_calls = [call for call in calls if call["work"] is not None]
    assert review_calls
    assert all(call["work"]["captured_root"] == VIRTUAL_WORKSPACE_ROOT and str(host_root) not in call["prompt"]
        and str(host_root) not in call["review_system_instructions"] for call in review_calls)


def _defer_two_discovery_targets(_binding: HostToolBinding, value: dict[str, Any], _: int) -> dict[str, Any]:
    return {**value, "targets": [t for t in value["targets"] if t["target_id"] not in {"m07.py", "m11.py"}]}


def _revise_first_challenge_round( reviewer: Reviewer,
) -> Callable[[HostToolBinding, dict[str, Any], int], dict[str, Any]]:
    def hook(binding: HostToolBinding, value: dict[str, Any], _: int) -> dict[str, Any]:
        call = next(c for c in reversed(reviewer.calls) if c["binding"] is binding)
        revised = [ {"uid": claim["uid"], "revision": claim["revision"], "title": claim["title"], "payload": {
        **claim["payload"], "grounds": "Tightened grounds requiring a second challenge round.",
        "evidence_refs": [{k: ref[k] for k in ("source_id", "basis", "source_range")}
        for ref in claim["payload"]["evidence_refs"]]}} for claim in call["work"]["claims"] if claim["revision"] ==
            1]
        return {**value, "claims": revised} if revised else value
    return hook


def _bundle_reviewer(mode: str, source: Path, running: list[asyncio.Future[object]]) -> Reviewer:
    def change_source(_binding: HostToolBinding) -> None: (source / "m00.py").write_bytes(b"VALUE = 2\n")
    reviewer = Reviewer(claimed=lambda file: file in {"m00.py", "m16.py"},
    hooks={"challenge": _interrupting(running)} if mode == "interrupted" else {},
    after={"cross_assignment": change_source} if mode == "caller-change" else {})
    if mode == "complete":
        reviewer.hooks.update({"discovery": _defer_two_discovery_targets,
        "challenge": _revise_first_challenge_round(reviewer)})
    return reviewer


def _assert_decomposed_prompt_hygiene(reviewer: Reviewer, source: Path, *, complete: bool) -> None:
    _assert_canonical_captured_root(reviewer.calls, source)
    discoveries = [call for call in reviewer.calls if call["kind"] == "discovery"]
    discovery_token = _assert_shared_round(discoveries)
    profile = discoveries[0]["work"]["profile"]
    assert {"strategies", "native_contexts", "hosted_policy"}.isdisjoint(profile)
    assert {"navigation", "limits", "assignment_policy", "historical_context", "operator_instructions"} <= set(profile)
    (cross,) = [call for call in reviewer.calls if call["kind"] == "cross_assignment"]
    cross_token = cross["prompt"].split(" ", 1)[0]
    assert cross_token != discovery_token
    if not complete:
        return
    follow_up_tokens = [call["prompt"].split(" ", 1)[0] for call in reviewer.calls if call["kind"] == "follow_up"]
    challenges = [call for call in reviewer.calls if call["kind"] == "challenge"]
    round_1 = [call for call in challenges if {c["revision"] for c in call["work"]["claims"]} == {1}]
    round_2 = [call for call in challenges if {c["revision"] for c in call["work"]["claims"]} == {2}]
    assert len(round_1) + len(round_2) == len(challenges)
    tokens = [discovery_token, cross_token, _assert_shared_round(round_1), _assert_shared_round(round_2),
              *follow_up_tokens]
    assert (len(follow_up_tokens) >= 2, len(set(tokens))) == (True, len(tokens))


def _assert_default_hosted_phases(value: dict[str, Any], result: CommittedReviewResult,
                                  policy: HostedReviewPolicy, reviewer: Reviewer) -> None:
    default_phase = {"provider": policy.provider, "model": policy.model, "reasoning_effort": "high"}
    expected = {"discovery": default_phase, "challenge": default_phase}
    assert result.summary is not None
    assert (value["settings"]["hosted_policy"]["phases"], result.summary["hosted_phases"],
            {call["backend"].reasoning_effort for call in reviewer.calls}) == (expected, expected, {"high"})


async def _assert_malformed_hosted_telemetry_refused(
request: CommittedReviewRequest, conflict: RunSpec, operator_policy: HostedReviewPolicy, ) -> None:
    malformed = replace(operator_policy, telemetry=cast("Any", {"trace_id": "not-a-telemetry-identity"}))
    with pytest.raises(pi_hosted.UnsupportedHostedPolicy,
        match="Hosted review telemetry must be a RunTelemetryIdentity or None"):
        await run_committed_review(replace(request, spec=conflict, hosted_policy=malformed))


@pytest.mark.parametrize("mode", ["complete", "caller-change", "interrupted"])
async def test_bundle_review_reads_one_materialized_tree_and_records_the_run(
tmp_path: Path, monkeypatch: pytest.MonkeyPatch, operator_policy: HostedReviewPolicy, mode: str, ) -> None:
    identity, bundle, source = _materialized_bundle(tmp_path)
    parent = source.parent
    before = _tree_state(parent)
    interrupted, running = mode == "interrupted", list[asyncio.Future[object]]()
    reviewer = _bundle_reviewer(mode, source, running)
    install(monkeypatch, reviewer)
    monkeypatch.setattr(PiBackend, "validate_hosted_policy", _readiness)
    operator_policy = replace(operator_policy, telemetry=TELEMETRY)
    output = operator_policy.output_dir
    request = CommittedReviewRequest(
    source, identity.to_dict()["materialization"]["requested_base_sha"], hosted_policy=operator_policy,
    immutable_input=identity, immutable_bundle=bundle, change_summary=True, risk=True,
    operator_instructions="Focus on tenant isolation (HOSTED-SENTINEL).")
    if interrupted:
        monkeypatch.setattr("daydream.run_record.capture.portable_evidence_document", _unreadable_evidence)
        await _assert_interrupted_record(request, running, output, tmp_path / "store")
        assert _tree_state(parent) == before
        return
    if mode == "complete":
        conflict = RunSpec(target=source, evidence=EvidenceOptions(
        telemetry=RunTelemetryIdentity(attempt_id="other-attempt")))
        with pytest.raises(ValueError, match="conflicting telemetry"):
            await run_committed_review(replace(request, spec=conflict))
        await _assert_malformed_hosted_telemetry_refused(request, conflict, operator_policy)
    result = await run_committed_review(request)
    value = sealed_of(result)
    _assert_decomposed_prompt_hygiene(reviewer, source, complete=mode == "complete")
    assert not any(b"HOSTED-SENTINEL" in path.read_bytes() for path in output.rglob("*") if path.is_file())
    if mode == "caller-change":
        assert (value["terminal_result"]["analysis_state"], [stop["kind"] for stop in value["host_stops"]],
        value["risk"], value["change_summary"]) == (
        "incomplete", ["source_integrity"], {"kind": "unrated", "reason": "incomplete_coverage"},
        {"kind": "unavailable", "reason": "incomplete_review"})
        return
    assert (value["terminal_result"]["analysis_state"], len(value["findings"]),
    all(a["allocation"] is None for a in value["attempts"] if a["kind"] in {"discovery", "follow_up"}),
    all(type(a["allocation"]) is int for a in value["attempts"]
    if a["kind"] not in {"discovery", "follow_up"})) == ("complete", 2, True, True)
    _assert_default_hosted_phases(value, result, operator_policy, reviewer)
    # Hosted reviews have no reviewer-model fallback for confidence or risk; the summary judge runs on Pi.
    assert value["confidence"] == {"kind": "unscored", "reason": "scorer_unavailable"}
    assert value["risk"] == {"kind": "unrated", "reason": "scorer_unavailable"}
    assert (value["change_summary"]["kind"], reviewer.kinds().count("summary"), _tree_state(parent) == before) == (
        "built", 1, True)
    lines = (output / "run-record.jsonl").read_bytes().splitlines()
    _assert_run_record(lines, value, identity, TELEMETRY)
    _assert_root_evidence(lines[1], reviewer, TELEMETRY)
    assert commit_run(tmp_path / "store", output / "run-record.jsonl").committed
    assert not commit_run(tmp_path / "store", output / "run-record.jsonl").committed
    assert list((operator_policy.private_base / "immutable-inputs").iterdir()) == []


async def test_committed_review_trace_root_uses_effective_hosted_telemetry(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, operator_policy: HostedReviewPolicy,
) -> None:
    """The owned committed-review trace root seeds its trace ID from declared or planned telemetry."""
    install(monkeypatch, Reviewer())
    monkeypatch.setattr(PiBackend, "validate_hosted_policy", _readiness)
    planned_trace = "fedcba9876543210fedcba9876543210"
    for name, hosted_telemetry, planned_telemetry, expected_trace in (
        ("hosted", TELEMETRY, None, TELEMETRY.trace_id),
        ("planned", None, RunTelemetryIdentity(trace_id=planned_trace), planned_trace),
    ):
        repo = subject_repo(tmp_path / name)
        exporter = InMemorySpanExporter()
        hooks = Hooks(trace_exporters={"memory": lambda _config, target=exporter: target})
        policy = replace(operator_policy, telemetry=hosted_telemetry, output_dir=tmp_path / name / "output",
                         private_base=tmp_path / name / "private")
        spec = RunSpec(models=ModelChoice(backend="pi"), evidence=EvidenceOptions(
            observability=ObservabilityConfig(destinations=("memory",)), telemetry=planned_telemetry))
        with bind_run_context(RunContext(InteractionPolicy(interactive=False), hooks=hooks)):
            result = await run_committed_review(CommittedReviewRequest(
                repo, git(repo, "rev-parse", "main"), spec=spec, hosted_policy=policy))
        assert result.complete
        spans = exporter.get_finished_spans()
        root, = [span for span in spans if span.name == "daydream.run"]
        assert root.context is not None
        assert (format(root.context.trace_id, "032x"), (root.attributes or {})["daydream.flow"], root.parent) == (
            expected_trace, "committed-review", None)
        assert {format(context.trace_id, "032x") for span in spans
                if (context := span.context) is not None} == {expected_trace}


async def test_prepared_source_reuses_caller_isolated_repo_without_rebundling(
tmp_path: Path, monkeypatch: pytest.MonkeyPatch, operator_policy: HostedReviewPolicy, ) -> None:
    from daydream.git import snapshot  # noqa: PLC0415
    identity, bundle, source = _materialized_bundle(tmp_path)
    storage_dir = operator_policy.private_base / "immutable-inputs" / "caller-owned"
    reviewer = Reviewer(claimed=lambda file: file == "m00.py")
    install(monkeypatch, reviewer)
    monkeypatch.setattr(PiBackend, "validate_hosted_policy", _readiness)
    with snapshot.prepare_immutable_source(
    source, identity, storage_dir, bundle=bundle, environment=operator_policy.environment, ) as prepared:
        requested_base, is_local = identity.to_dict()["materialization"]["requested_base_sha"], True
        positional = CommittedReviewRequest(source, requested_base, RunSpec(), None, None, None, is_local, "focus")
        assert (positional.local, positional.operator_instructions, positional.prepared_source) == (True, "focus",
            None)
        with pytest.raises(ValueError, match="prepared_source requires a versioned immutable input"):
            await run_committed_review(CommittedReviewRequest(source, requested_base, prepared_source=prepared))
        with pytest.raises(ValueError, match="pass either immutable_bundle or prepared_source, not both"):
            await run_committed_review(CommittedReviewRequest(
            source, requested_base, hosted_policy=operator_policy, immutable_input=identity,
            immutable_bundle=bundle, prepared_source=prepared))
        monkeypatch.setattr(snapshot, "prepare_immutable_source",
        lambda *_a, **_k: pytest.fail("unexpected second bundle unpack"))
        request = CommittedReviewRequest( source, requested_base, hosted_policy=operator_policy,
        immutable_input=identity, prepared_source=prepared)
        result = await run_committed_review(request)
        assert (result.complete, storage_dir.is_dir(), len(sealed_of(result)["findings"])) == (True, True, 1)
    assert not storage_dir.exists()


def _write_models_json(agent_dir: Path, payload: object) -> None:
    text = payload if isinstance(payload, str) else json.dumps(payload)
    (agent_dir / "models.json").write_text(text, encoding="utf-8")


@pytest.mark.usefixtures("no_native_work")
async def test_hosted_phase_overrides_reject_invalid_and_unregistered_before_source_preparation(
tmp_path: Path, operator_policy: HostedReviewPolicy, ) -> None:
    source = (tmp_path / "source").resolve()
    source.mkdir()
    valid_registry = {"providers": {"nous": {"models": [{"id": "base-m"}, {"id": "fast-m"}]}}}
    _write_models_json(operator_policy.agent_dir, valid_registry)
    base = replace(operator_policy, provider="nous", model="base-m")
    cases: list[tuple[HostedReviewPolicy, str]] = [ (replace(base, provider="  "), "nonblank operator-selected"),
    (replace(base, model=""), "nonblank operator-selected"),
    (replace(base, thinking="turbo"), "thinking level must be one of"),
    (replace(base, environment={**base.environment, "PI_THINKING": " "}), "thinking level must be one of"),
    (replace(base, phases=cast("Any", ["discovery"])), "phase overrides must be a mapping"),
    (replace(base, phases=cast("Any", {"unknown_phase": HostedPhaseOverride()})), "unknown phase"),
    (replace(base, phases=cast("Any", {"discovery": {"model": "fast-m"}})), "must be a HostedPhaseOverride"),
    (replace(base, phases={"discovery": HostedPhaseOverride(provider=" ")}), "nonblank operator-selected"),
    (replace(base, phases={"challenge": HostedPhaseOverride(model="")}), "nonblank operator-selected"),
    (replace(base, phases={"change_summary": HostedPhaseOverride(thinking="invalid")}), "thinking level must be"),
    (replace(base, phases={"discovery_fast": HostedPhaseOverride(model="missing-m")}), "does not declare exact"),
    (replace(base, phases={"cross_assignment": HostedPhaseOverride(model=" base-m ")}), "does not declare exact"),
    (replace(base, phases={"diagram": HostedPhaseOverride(provider="openrouter", model="base-m")}),
    "does not declare exact"), (replace(base, provider="openrouter", model="unregistered-m", phases={
    "discovery": HostedPhaseOverride(provider="nous", model="base-m"),
    "challenge": HostedPhaseOverride(provider="nous", model="fast-m")}), "does not declare exact")]
    for policy, match in cases:
        with pytest.raises(pi_hosted.UnsupportedHostedPolicy, match=match):
            await run_committed_review(CommittedReviewRequest(source, "main", hosted_policy=policy))
        assert (policy.private_base.exists(), policy.output_dir.exists()) == (False, False)
    for bad_registry, match in (("{not json", "models.json could not be validated"),
    ({"providers": "nope"}, "must declare a providers object"),
    ({"providers": {"nous": "nope"}}, "provider entries must be JSON objects"),
    ({"providers": {"nous": {"models": "nope"}}}, "provider models must be a list"),
    ({"providers": {"nous": {"models": ["base-m"]}}}, "nonblank string id"),
    ({"providers": {"nous": {"models": [{"id": ""}]}}}, "nonblank string id"),
    ({"providers": {"nous": {"modelOverrides": []}}}, "modelOverrides must map"),
    ({"providers": {"nous": {"modelOverrides": {" ": {}}}}}, "nonblank string ids")):
        _write_models_json(base.agent_dir, bad_registry)
        with pytest.raises(pi_hosted.UnsupportedHostedPolicy, match=match):
            await run_committed_review(CommittedReviewRequest(source, "main", hosted_policy=base))
    (base.agent_dir / "models.json").unlink()
    (base.agent_dir / "models.json").symlink_to(tmp_path / "elsewhere.json")
    with pytest.raises(pi_hosted.UnsupportedHostedPolicy, match="cannot be a link or special file"):
        await run_committed_review(CommittedReviewRequest(source, "main", hosted_policy=base))


async def test_hosted_phase_overrides_dispatch_and_summarize_each_stage(
tmp_path: Path, monkeypatch: pytest.MonkeyPatch, operator_policy: HostedReviewPolicy, ) -> None:
    source = (tmp_path / "repo").resolve()
    base_files = {**{f"m{i:02d}.py": "VALUE = 1\n" for i in range(15)}, **dict.fromkeys(LAYERED, "# placeholder\n")}
    feature_files = {**{f"m{i:02d}.py": "VALUE = 0\n" for i in range(15)}, **LAYERED}
    seed_feature_branch(source, base=base_files, feature=feature_files)
    _write_models_json(operator_policy.agent_dir, {"providers": {
    "nous": {"models": [{"id": "primary-m"}, {"id": "disc-m"}]},
    "openrouter": {"models": [{"id": "chal-m"}, {"id": "cross-m"}], "modelOverrides": {"diag-m": {}}}}})
    policy = replace( operator_policy, provider="nous", model="primary-m", thinking="medium",
    environment={**operator_policy.environment, "DAYDREAM_FANOUT_CONCURRENCY": "2"}, phases={
    "discovery": HostedPhaseOverride(model="disc-m", thinking="high"),
    "cross_assignment": HostedPhaseOverride(provider="openrouter", model="cross-m", thinking="xhigh"),
    "challenge": HostedPhaseOverride(provider="openrouter", model="chal-m"),
    "change_summary": HostedPhaseOverride(thinking="off"),
    "diagram": HostedPhaseOverride(provider="openrouter", model="diag-m", thinking="minimal")})
    sat_hooks, read_sat = _saturation_hooks(5)
    reviewer = Reviewer(claimed=lambda file: file == "m00.py", hooks={**sat_hooks, "diagram": lambda *_: GROUNDED})
    install(monkeypatch, reviewer)
    validated, providers = list[Backend](), dict[Backend, str | None]()
    real_create = daydream_backends.create_backend
    async def record_ready(backend: PiBackend) -> None: validated.append(backend)
    def record_create(name: str, model: str | None = None, *, reasoning_effort: str | None = None,
    execution_input: BackendExecutionInput | None = None, cwd: Path | None = None) -> Backend:
        backend = real_create(name, model, reasoning_effort=reasoning_effort, execution_input=execution_input,
            cwd=cwd)
        settings = None if execution_input is None else execution_input.settings
        providers[backend] = settings.provider if isinstance(settings, PiSettings) else None
        return backend
    monkeypatch.setattr(PiBackend, "validate_hosted_policy", record_ready)
    monkeypatch.setattr(committed_review, "create_backend", record_create)
    result = await run_committed_review(CommittedReviewRequest(
    source, git(source, "rev-parse", "main"), hosted_policy=policy, change_summary=True, diagram=True))
    value = sealed_of(result)
    dispatched = {(call["kind"], providers[call["backend"]], call["backend"].model,
        call["backend"].reasoning_effort) for call in reviewer.calls}
    assert dispatched == {
    ("discovery", "nous", "disc-m", "high"), ("cross_assignment", "openrouter", "cross-m", "xhigh"),
    ("challenge", "openrouter", "chal-m", "medium"), ("summary", "nous", "primary-m", "off"),
    ("diagram", "openrouter", "diag-m", "minimal")}
    assert (set(validated), len(validated), read_sat()) == (set(providers), 5, (2, 4))
    expected_phases = { "discovery": {"provider": "nous", "model": "disc-m", "reasoning_effort": "high"},
    "cross_assignment": {"provider": "openrouter", "model": "cross-m", "reasoning_effort": "xhigh"},
    "challenge": {"provider": "openrouter", "model": "chal-m", "reasoning_effort": "medium"},
    "change_summary": {"provider": "nous", "model": "primary-m", "reasoning_effort": "off"},
    "diagram": {"provider": "openrouter", "model": "diag-m", "reasoning_effort": "minimal"}}
    assert (value["settings"]["hosted_policy"]["thinking"], value["settings"]["hosted_policy"]["phases"]) == (
        "medium", expected_phases)
    assert set(expected_phases) <= set(value["settings"]["native_contexts"])
    summary = json.loads((policy.output_dir / "review-summary.json").read_text())
    assert (summary["hosted_phases"], summary["phases"]["review"]["provider"], summary["phases"]["review"]["model"],
    summary["phases"]["review"]["reasoning_effort"], summary["phases"]["arbiter"]["provider"],
    summary["phases"]["arbiter"]["model"], summary["phases"]["arbiter"]["reasoning_effort"]) == (
    expected_phases, "nous", "disc-m", "high", "openrouter", "chal-m", "medium")


def _oneshot_http_response(payload: dict[str, Any]) -> httpx.Response:
    return _chat_response(payload, model="fast-model", usage={"prompt_tokens": 200, "completion_tokens": 80})


def _prior_for_snapshot(repo: Path, cap_dir: Path, profile_digest: str) -> PriorReviewDecisions:
    from daydream.git.snapshot import capture_source  # noqa: PLC0415
    base_sha, head_sha = git(repo, "rev-parse", "main"), git(repo, "rev-parse", "HEAD")
    cap = capture_source(repo, cap_dir, base_sha=base_sha, head_sha=head_sha, local=False, exclude=[])
    patch_file = cap_dir.with_suffix(".patch")
    patch_file.write_text(cap.diff, encoding="utf-8")
    inputs = StageInputs.capture(patch_file, list(cap.files), cap)
    graph, complete = build_import_graph_with_status(list(cap.files), cap.root)
    subject = analyzed_subject("committed", head_sha, base_sha, hashlib.sha256(cap.diff.encode()).hexdigest())
    keys = compute_target_cache_keys(inputs, graph, graph_complete=complete, root=cap.root, subject=subject)
    return PriorReviewDecisions( prior_run_id="run-prior-e2e", profile_digest=profile_digest,
    targets=tuple(PriorTargetDecision( target_id=k.target_id, file=k.file, target_diff_sha256=k.target_diff_sha256,
    neighborhood_sha256=k.neighborhood_sha256, status="reviewed") for k in keys.values()))


def _oneshot_settle_handler(seen_prompts: list[str]) -> Callable[[httpx.Request], httpx.Response]:
    def handler(req: httpx.Request) -> httpx.Response:
        user_msg = json.loads(req.content.decode())["messages"][1]["content"]
        seen_prompts.append(user_msg)
        assignment = assignment_of(user_msg)
        if assignment["kind"] == "discovery":
            source_id = next( json.loads(line.split(" ", 1)[1])["target"]["source_options"][0]["source_id"]
            for line in user_msg.splitlines() if '"source_options":' in line)
            ref = {"source_id": source_id, "source_range": None, "basis": "supplied_diff"}
            return _oneshot_http_response({
            "targets": [{"target_id": "worker.py", "status": "reviewed", "reason": "", "evidence_refs": [ref]}],
            "claims": [{"uid": "", "revision": 0, "title": "Division by zero", "payload": {
            "claim": "Divides by literal zero", "trigger": "Import worker",
            "consequence": "Raises ZeroDivisionError", "grounds": "20 / 0 divides by zero",
            "file": "worker.py", "line": 1, "severity": "high", "evidence_refs": [ref]}}],
                "need_more_context": None})
        claim = assignment["claims"][0]
        return _oneshot_http_response({
        "verdicts": [{"uid": claim["uid"], "revision": claim["revision"], "verdict": "confirmed",
        "grounds": "Confirmed division by zero", "duplicate_of": None, "evidence_refs": []}],
        "claims": [], "need_more_context": None})
    return handler


async def test_committed_review_precompiled_prior_and_one_shot_end_to_end(
tmp_path: Path, monkeypatch: pytest.MonkeyPatch, ) -> None:
    repo = (tmp_path / "repo").resolve()
    base = {"isolated.py": "A = 1\n", "worker.py": "TOTAL = 10 / 1\n",
        "helper.py": "def ok() -> int:\n    return 1\n"}
    seed_feature_branch(repo, base=base, feature={"isolated.py": "A = 2\n", "worker.py": "TOTAL = 10 / 0\n"})
    profile = _profile_with_pipeline(reviewer_investigation_budget_s=90, reviewer_tool_call_budget=40)
    for bad_fields, match in (({"precompiled_context": "not-a-sequence"}, "precompiled_context"),
    ({"prior_decisions": "not-prior"}, "prior_decisions"), ({"one_shot": "not-config"}, "one_shot config")):
        with pytest.raises(ValueError, match=match):
            await run_committed_review(request_for(repo, profile=profile, **bad_fields))
        assert not (repo / ".daydream").exists()
    prior_all = _prior_for_snapshot(repo, tmp_path / "cap1", profile.digest)
    reviewer = Reviewer()
    install(monkeypatch, reviewer)
    cached_res = await run_committed_review(request_for(repo, profile=profile, prior_decisions=prior_all))
    cached_sealed = sealed_of(cached_res)
    assert (cached_sealed["schema_version"], cached_sealed["terminal_result"]["analysis_state"],
    cached_sealed["terminal_result"]["targets"]["host_cached_unchanged"], reviewer.calls) == ( 3, "complete", 2, [])
    assert cached_sealed["settings"]["prior_decisions"] == {
        "prior_run_id": "run-prior-e2e", "submitted": 2, "admitted": 2, "rejected": 0}
    assert "Reused by the host from verified unchanged prior review:" in render_committed_review(cached_res.sealed)
    write_and_stage(repo, "worker.py", "TOTAL = 20 / 0\n")
    commit(repo, "edit worker")
    seen_prompts: list[str] = []
    prior_with_op = prior_all.model_copy(
    update={"operator_instructions_sha256": hashlib.sha256(GUIDANCE.encode()).hexdigest()})
    precompiled = [
        PrecompiledContextBlock(kind="callee", path="helper.py", side="new", source_range=LineRange(start=1, end=2),
                                target_id="worker.py", label="helper signature",
                                    body="def ok() -> int:\n    return 1"),
        PrecompiledContextBlock(kind="callee", path="helper.py", side="new", source_range=LineRange(start=1, end=1),
                                target_id="worker.py", label="forged body", body="FORGED-UNTRUSTED-LINE")]
    one_shot = fast_one_shot(_oneshot_settle_handler(seen_prompts))
    mixed_sealed = sealed_of(await run_committed_review(request_for(
    repo, profile=profile, prior_decisions=prior_with_op, precompiled_context=precompiled,
    one_shot=one_shot, operator_instructions=GUIDANCE)))
    assert (mixed_sealed["terminal_result"]["analysis_state"],
    mixed_sealed["terminal_result"]["targets"]["host_cached_unchanged"],
    mixed_sealed["terminal_result"]["targets"]["reviewed"], len(mixed_sealed["findings"])) == ( "complete", 1, 1, 1)
    assert ([c["kind"] for c in reviewer.calls], len(seen_prompts)) == (["confidence"], 2)
    assert (PRECOMPILED_CONTEXT_LABEL in seen_prompts[0], "def ok() -> int:" in seen_prompts[0],
            "FORGED-UNTRUSTED-LINE" not in seen_prompts[0],
            PRECOMPILED_CONTEXT_LABEL in seen_prompts[1], "def ok() -> int:" in seen_prompts[1]) == (
        True, True, True, True, True)
    assert (mixed_sealed["settings"]["precompiled_context"]["admitted"],
            mixed_sealed["settings"]["precompiled_context"]["dropped"],
            mixed_sealed["settings"]["one_shot"]["settled"],
            mixed_sealed["settings"]["one_shot"]["escalations"]) == (1, 1, 2, 0)
    assert [(a["kind"], a["accepted"], a["route"], a["stop"]) for a in mixed_sealed["attempts"]] == [
        ("discovery", True, "one_shot", None), ("challenge", True, "one_shot", None)]
    assert not evidence_holds(repo, SENTINEL)


async def test_committed_review_one_shot_need_more_context_escalates_inline_to_multiturn(
tmp_path: Path, monkeypatch: pytest.MonkeyPatch, ) -> None:
    repo = subject_repo(tmp_path)
    profile = _profile_with_pipeline(reviewer_investigation_budget_s=90, reviewer_tool_call_budget=40)
    install(monkeypatch, Reviewer(claimed=lambda file: file == "caller.py"))
    def escalate_handler(req: httpx.Request) -> httpx.Response:
        assignment = assignment_of(json.loads(req.content.decode())["messages"][1]["content"])
        need = {"reason": "Need full module context", "paths": ["api.py"], "symbols": ["VALUE"]}
        if assignment["kind"] == "discovery":
            return _oneshot_http_response({"targets": [], "claims": [], "need_more_context": need})
        return _oneshot_http_response({"verdicts": [], "claims": [], "need_more_context": need})
    one_shot = fast_one_shot(escalate_handler)
    sealed = sealed_of(await run_committed_review(request_for(repo, profile=profile, one_shot=one_shot)))
    assert (sealed["terminal_result"]["analysis_state"], sealed["terminal_result"]["reason_codes"],
    len(sealed["findings"])) == ("complete", [], 1)
    assert [(a["kind"], a["accepted"], a["route"], a["stop"]) for a in sealed["attempts"]] == [
        ("discovery", False, "one_shot_escalated", None),
        ("discovery", True, None, None),
        ("challenge", False, "one_shot_escalated", None),
        ("challenge", True, None, None),
    ]
    assert sealed["settings"]["one_shot"]["attempts"] == 2
    assert sealed["settings"]["one_shot"]["escalations"] == 2
    assert sealed["settings"]["one_shot"]["settled"] == 0
    assert sealed["settings"]["one_shot"]["by_reason"] == {"need_more_context": 2}
    summary = json.loads((repo / ".daydream/review-summary.json").read_text())
    assert summary["runtime_telemetry"]["one_shot"] == {
        "attempts": 2, "settled": 0, "escalations": 2, "by_reason": {"need_more_context": 2}}
    from daydream.host_tools import HostToolFatal  # noqa: PLC0415
    cap_hit = False
    def fail_first_discovery(binding: HostToolBinding, work: dict[str, Any], _idx: int) -> dict[str, Any]:
        nonlocal cap_hit
        if not cap_hit:
            cap_hit = True
            raise binding.fail(HostToolFatal("context overflow", code="native_capacity", preacceptance=True))
        return work
    install(monkeypatch, Reviewer(hooks={"discovery": fail_first_discovery}))
    def partial_handler(req: httpx.Request) -> httpx.Response:
        user_msg = json.loads(req.content.decode())["messages"][1]["content"]
        src_id = next( json.loads(line.split(" ", 1)[1])["target"]["source_options"][0]["source_id"]
        for line in user_msg.splitlines() if '"target_id":"api.py"' in line and '"source_options":' in line)
        return _oneshot_http_response({ "targets": [{"target_id": "api.py", "status": "reviewed", "reason": "",
        "evidence_refs": [{"source_id": src_id, "source_range": None, "basis": "supplied_diff"}]}],
        "claims": [], "need_more_context": None})
    partial_cfg = fast_one_shot(partial_handler)
    partial_sealed = sealed_of(await run_committed_review(request_for(repo, profile=profile, one_shot=partial_cfg)))
    assert (partial_sealed["terminal_result"]["analysis_state"], cap_hit,
    partial_sealed["terminal_result"]["targets"]["reviewed"]) == ("complete", True, 2)
    await _assert_pooled_oneshot_continuation_and_scheduler_bounds(tmp_path, monkeypatch)


async def test_one_shot_http_429_escalation_records_bounded_reason_and_summary(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A rate-limited one-shot attempt escalates with http_429 and breaks down counters by reason."""
    repo = subject_repo(tmp_path)
    profile = _profile_with_pipeline(reviewer_investigation_budget_s=90, reviewer_tool_call_budget=40)
    install(monkeypatch, Reviewer())
    one_shot = fast_one_shot(lambda _req: httpx.Response(429, json={"error": {"message": "slow down"}}))
    res = await run_committed_review(request_for(repo, profile=profile, one_shot=one_shot))
    sealed = sealed_of(res)
    assert sealed["terminal_result"]["analysis_state"] == "complete"
    assert (sealed["settings"]["one_shot"]["attempts"], sealed["settings"]["one_shot"]["escalations"],
            sealed["settings"]["one_shot"]["by_reason"]) == (2, 2, {"http_429": 2})
    summary = json.loads((repo / ".daydream/review-summary.json").read_text())
    assert summary["runtime_telemetry"]["one_shot"] == {
        "attempts": 2, "settled": 0, "escalations": 2, "by_reason": {"http_429": 2}}


def _assert_pooled_oneshot_evidence(split: Path, sealed: dict[str, Any], sibling_denied: list[str]) -> None:
    first_att = next(a for a in sealed["attempts"] if a["attempt_id"] == "attempt:1")
    assert (len(sealed["findings"]), sibling_denied, first_att["route"], first_att["settled"],
            first_att["allocation"], all(a["allocation"] is None for a in sealed["attempts"]
                                         if a["kind"] == "discovery")) == (
        1, ["capacity_protected"], "one_shot_escalated", False, None, True)
    phase_events = root_trajectory(split)["extra"]["phase_events"]
    disc_rounds = [e["metadata"] for e in phase_events
                   if e["event"] == "work_round" and e["metadata"]["kind"] == "discovery"]
    assert [(r["allocations"], r["shared_calls"], r["minimum_per_assignment"]) for r in disc_rounds] == [([], 12,
        2)]
    a1_dispatches = [e["metadata"] for e in phase_events
                     if e["event"] == "work_dispatch" and e["metadata"].get("assignment_id") == "attempt:1"]
    assert ([(d["route"], d["allocation"]) for d in a1_dispatches], a1_dispatches[0]["attempt_id"],
            a1_dispatches[1]["attempt_id"] != "attempt:1") == ([("one_shot", None), ("discovery", None)],
                                                               "attempt:1", True)


async def _assert_pooled_oneshot_continuation_and_scheduler_bounds( tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    split = tmp_path / "pooled-oneshot"
    modules = {f"m{i:02d}.py": "VALUE = 1\n" for i in range(17)}
    seed_feature_branch(split, base=modules, feature=dict.fromkeys(modules, "VALUE = 0\n"))
    tight = _profile_with_pipeline(reviewer_investigation_budget_s=90, reviewer_tool_call_budget=16)
    continuation_entered, surplus_drained = anyio.Event(), anyio.Event()
    sibling_denied: list[str] = []
    def pooled_oneshot_handler(req: httpx.Request) -> httpx.Response:
        user_msg = json.loads(req.content.decode())["messages"][1]["content"]
        work = assignment_of(user_msg)
        if work["kind"] == "discovery" and work["work"]["attempt_id"] == "attempt:1":
            src_id = next( json.loads(line.split(" ", 1)[1])["target"]["source_options"][0]["source_id"]
            for line in user_msg.splitlines() if '"target_id":"m00.py"' in line and '"source_options":' in line)
            return _oneshot_http_response({ "targets": [{"target_id": "m00.py", "status": "reviewed", "reason": "",
            "evidence_refs": [{"source_id": src_id, "source_range": None, "basis": "supplied_diff"}]}],
            "claims": [], "need_more_context": None})
        return _oneshot_http_response({"targets": [], "claims": [], "need_more_context": {
        "reason": "delegate to multi-turn", "paths": [], "symbols": []}})
    async def pooled_discovery(binding: HostToolBinding, value: dict[str, Any], _idx: int) -> dict[str, Any]:
        targets = [t["target_id"] for t in value["targets"]]
        if "m04.py" in targets:
            await continuation_entered.wait()
            for r in range(3):
                binding.admit(f"sib-r{r}", "read", None)
            with pytest.raises(HostToolRejected) as exc:
                binding.admit("sib-denied", "read", None)
            sibling_denied.append(exc.value.code)
            surplus_drained.set()
        else:
            if "m01.py" in targets:
                continuation_entered.set()
            await surplus_drained.wait()
        return value
    install(monkeypatch, Reviewer(claimed=lambda file: file == "m01.py", hooks={"discovery": pooled_discovery}))
    cfg = fast_one_shot(pooled_oneshot_handler, challenge=False)
    pooled_res = await run_committed_review(request_for(split, profile=tight, one_shot=cfg))
    assert pooled_res.complete
    _assert_pooled_oneshot_evidence(split, sealed_of(pooled_res), sibling_denied)
    await _assert_insufficient_capacity_and_followup_refusal(split, monkeypatch)


async def _assert_pooled_followup_and_queued_cancel(split: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    fu_ok_profile = _profile_with_pipeline(reviewer_investigation_budget_s=90, reviewer_tool_call_budget=24)
    incomplete_batches = {"m00.py", "m04.py"}
    def leave_two_incomplete_ok(_b: HostToolBinding, value: dict[str, Any], _idx: int) -> dict[str, Any]:
        if value["targets"][0]["target_id"] in incomplete_batches and len(value["targets"]) > 1:
            return {**value, "targets": value["targets"][:1]}
        return value
    install(monkeypatch, Reviewer(claimed=lambda _: False, hooks={"discovery": leave_two_incomplete_ok}))
    ok_res = await run_committed_review(request_for(split, profile=fu_ok_profile))
    assert ok_res.complete
    ok_events = read_trajectory(
        split / ".daydream/runs" / sealed_of(ok_res)["run_id"] / RUN_DOCUMENT_NAME)["extra"]["phase_events"]
    fu_rounds = [e["metadata"] for e in ok_events
                 if e["event"] == "work_round" and e["metadata"]["kind"] == "follow_up"]
    assert [(r["allocations"], r["minimum_per_assignment"], r["shared_calls"] >= 4) for r in fu_rounds] == [
        ([], 2, True)]
    # Queued cancellation under fanout=2 cancels queued pooled siblings with allocation=None and releases reserves.
    monkeypatch.setenv("DAYDREAM_FANOUT_CONCURRENCY", "2")
    started_count = 0
    observed_locals: list[Any] = []
    running_task: list[asyncio.Task[CommittedReviewResult]] = []
    async def hold_active(binding: HostToolBinding, value: dict[str, Any], _idx: int) -> dict[str, Any]:
        nonlocal started_count
        observed_locals.append(binding.budget.parent)
        started_count += 1
        if started_count == 2:
            running_task[0].cancel("cancel pooled queue")
        await anyio.sleep_forever()
        return value
    install(monkeypatch, Reviewer(claimed=lambda _: False, hooks={"discovery": hold_active}))
    running_task.append(asyncio.create_task(run_committed_review(request_for(split, profile=fu_ok_profile))))
    with pytest.raises(asyncio.CancelledError, match="cancel pooled queue"):
        await running_task[0]
    cancelled = json.loads((split / ".daydream/committed-review.json").read_text())
    disc_attempts = [a for a in cancelled["attempts"] if a["kind"] == "discovery"]
    assert (len(disc_attempts) >= 2, all(a["allocation"] is None for a in disc_attempts),
            observed_locals[0].reserve.subtree) == (True, True, 0)


async def _assert_insufficient_capacity_and_followup_refusal(split: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    tiny = _profile_with_pipeline(reviewer_investigation_budget_s=90, reviewer_tool_call_budget=4)
    install(monkeypatch, Reviewer(claimed=lambda _: False))
    unsplit = sealed_of(await run_committed_review(request_for(split, profile=tiny)))
    assert (unsplit["settings"]["assignment_policy"]["decomposed"], type(unsplit["attempts"][0]["allocation"])) == (
        False, int)
    followup_profile = _profile_with_pipeline(reviewer_investigation_budget_s=90, reviewer_tool_call_budget=14)
    incomplete_batches = {"m00.py", "m04.py"}
    def leave_two_incomplete(binding: HostToolBinding, value: dict[str, Any], _idx: int) -> dict[str, Any]:
        first_target = value["targets"][0]["target_id"]
        binding.admit(f"rd-{first_target}", "read", None)
        if first_target in incomplete_batches and len(value["targets"]) > 1:
            return {**value, "targets": value["targets"][:1]}
        return value
    def skip_cross(_b: HostToolBinding, value: dict[str, Any], _i: int) -> dict[str, Any]:
        return {**value, "targets": []}
    fu_reviewer = Reviewer(claimed=lambda f: f == "m00.py",
    hooks={"discovery": leave_two_incomplete, "cross_assignment": skip_cross})
    install(monkeypatch, fu_reviewer)
    fu_sealed = sealed_of(await run_committed_review(request_for(split, profile=followup_profile)))
    assert any(s["kind"] == "follow_up" and s["stop"]["code"] == "host_tool_budget_exhaustion"
               for s in fu_sealed["host_stops"])
    assert (fu_sealed["terminal_result"]["analysis_state"], len(fu_sealed["findings"])) == ("incomplete", 1)
    await _assert_pooled_followup_and_queued_cancel(split, monkeypatch)


def _seed_spanning_split_repo(repo: Path, *, caller_line: str) -> Path:
    importers = {f"b{i:02d}.py": "from a_callee import compute\n\nVAL = compute(0)\n" for i in range(4)}
    filler = {f"m{i:02d}.py": "VALUE = 1\n" for i in range(11)}
    base = {"a_callee.py": "def compute(x: int) -> int:\n    return x + 1\n",
            **importers, **filler, "z_caller.py": "from a_callee import compute\n\nRESULT = compute(0)\n"}
    feature = {"a_callee.py": "def compute(x: int, *, strict: bool) -> int:\n    return x * 2 if strict else x\n",
               **dict.fromkeys(importers, "from a_callee import compute\n\nVAL = compute(0, strict=True)\n"),
               **dict.fromkeys(filler, "VALUE = 2\n"),
               "z_caller.py": f"from a_callee import compute\n\n{caller_line}\n"}
    seed_feature_branch(repo, base=base, feature=feature)
    return repo


def _lookup_query(**fields: str | None) -> dict[str, str | None]:
    return {"target_id": None, "path": None, "historical_context": None, "cursor": None, **fields}


def _cross_claim_for_spanning_defect(callee_target: dict[str, Any], *, caller_end: int) -> dict[str, Any]:
    opt = next(o for o in callee_target["source_options"] if o["side"] == "new")
    return { "uid": "", "revision": 0, "title": "Caller omits required strict argument", "payload": {
    "claim": "z_caller.py calls compute(1) without the new required strict keyword argument.",
    "trigger": "Importing z_caller.py executes compute(1).", "consequence": "Raises TypeError at import time.",
    "grounds": "a_callee.py requires strict: bool; z_caller.py still calls compute(1).",
    "file": "a_callee.py", "line": 1, "severity": "high", "evidence_refs": [
    {key: opt[key] for key in ("source_id", "basis", "source_range")}, {"path": "z_caller.py", "side": "new",
    "source_range": {"start": 3, "end": caller_end}, "basis": "source_inspection"}]}}


def _run_batched_cross_hook(binding: HostToolBinding, value: dict[str, Any], _: int) -> dict[str, Any]:
    start_charged = binding.budget.charged
    # Generation 1: two independent lookups admitted and correlated separately in one generation.
    q_callee, q_caller = _lookup_query(target_id="a_callee.py"), _lookup_query(target_id="z_caller.py")
    binding.admit("gen1-callee", "review_source", q_callee)
    binding.admit("gen1-caller", "review_source", q_caller)
    res_callee = cast("dict[str, Any]", binding.call("gen1-callee", "review_source", q_callee))
    res_caller = cast("dict[str, Any]", binding.call("gen1-caller", "review_source", q_caller))
    assert (binding.budget.charged - start_charged, res_callee["status"], res_caller["target"]["file"]) == (
        2, "partial", "z_caller.py")
    # Generation 2: dependent continuation cursor read(s) after inspecting page 1.
    content, cursor, cursor_calls = res_callee["content"], res_callee["next_cursor"], 0
    while cursor is not None:
        cursor_calls += 1
        q_next = _lookup_query(target_id="a_callee.py", cursor=cursor)
        binding.admit(f"gen2-cursor-{cursor_calls}", "review_source", q_next)
        page = cast("dict[str, Any]", binding.call(f"gen2-cursor-{cursor_calls}", "review_source", q_next))
        content += page["content"]
        cursor = page["next_cursor"]
    assert (cursor_calls >= 1, "strict: bool" in content) == (True, True)
    # Refused lookup is charged and correctable without closing authority.
    q_bad = _lookup_query(target_id="a_callee.py", path="a_callee.py")
    binding.admit("gen3-bad-lookup", "review_source", q_bad)
    with pytest.raises(HostToolRejected, match="at most one"):
        binding.call("gen3-bad-lookup", "review_source", q_bad)
    assert binding.authority_open
    # Mixed lookup + non-terminal structured_output refuses submit while keeping lookup correlation and authority open.
    valid_claim = _cross_claim_for_spanning_defect(res_callee["target"], caller_end=3)
    binding.admit("gen4-mixed-lookup", "review_source", q_caller)
    with pytest.raises(HostToolRejected, match="alone"):
        binding.admit("gen4-mixed-submit", "structured_output", {**value, "claims": [valid_claim]}, terminal=False)
    assert cast("dict[str, Any]", binding.call("gen4-mixed-lookup", "review_source", q_caller))[
        "target"]["file"] == "z_caller.py"
    # Independent frozen side/range validation refuses an out-of-range supporting selector.
    forged = {**value, "claims": [_cross_claim_for_spanning_defect(res_callee["target"], caller_end=99)]}
    binding.admit("gen5-bad-range", "structured_output", forged, terminal=True)
    with pytest.raises(HostToolRejected, match=r"source_range allowed 1\.\.3"):
        binding.submit("gen5-bad-range", forged)
    assert (binding.authority_open, binding.budget.charged - start_charged) == (True, 6 + cursor_calls)
    return {**value, "claims": [valid_claim]}


async def test_cross_assignment_batched_lookups_spanning_defect_and_clean_twin(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Exercise batched, dependent, refused, mixed, and sequential cross-assignment lookups on defect/clean twins."""
    monkeypatch.setattr(first_message_context, "LOOKUP_PAGE_MAX_BYTES", 96)
    defect_repo = _seed_spanning_split_repo(tmp_path / "defect", caller_line="RESULT = compute(1)")
    clean_repo = _seed_spanning_split_repo(tmp_path / "clean", caller_line="RESULT = compute(1, strict=True)")
    guidance = "When two or more read-only lookups are already known and independent"

    defect_reviewer = Reviewer(claimed=lambda _: False, hooks={"cross_assignment": _run_batched_cross_hook})
    install(monkeypatch, defect_reviewer)
    defect_res = await run_committed_review(request_for(defect_repo))
    defect_sealed = sealed_of(defect_res)
    batches = [set(call["work"]["work"]["targets"]["ids"])
               for call in defect_reviewer.calls if call["kind"] == "discovery"]
    assert any("a_callee.py" in b and "z_caller.py" not in b for b in batches)
    assert any("z_caller.py" in b and "a_callee.py" not in b for b in batches)
    assert (defect_res.complete, defect_reviewer.kinds().count("cross_assignment"),
            defect_reviewer.kinds().count("challenge"), len(defect_sealed["findings"])) == (True, 1, 1, 1)
    assert defect_sealed["findings"][0]["title"] == "Caller omits required strict argument"
    for call in defect_reviewer.calls:
        expected = 1 if call["kind"] == "cross_assignment" else 0
        assert call["review_system_instructions"].count(guidance) == expected

    # Truthful unresolved coverage when fresh challenge leaves the spanning claim unresolved.
    unresolved_reviewer = Reviewer(
        claimed=lambda _: False,
        hooks={"cross_assignment": _run_batched_cross_hook,
               "challenge": lambda _b, val, _i: {**val, "verdicts": [{**v, "verdict": "unresolved"}
                                                                     for v in val["verdicts"]]}},
    )
    install(monkeypatch, unresolved_reviewer)
    unresolved_res = await run_committed_review(request_for(defect_repo))
    unresolved_sealed = sealed_of(unresolved_res)
    assert (unresolved_res.complete, unresolved_sealed["terminal_result"]["analysis_state"],
            [c["disposition"] for c in unresolved_sealed["claims"]], unresolved_sealed["findings"]) == (
        False, "incomplete", ["unresolved"], [])

    # Clean twin with a sequential single-call-at-a-time backend produces zero findings and zero challenges.
    def sequential_clean_cross(binding: HostToolBinding, value: dict[str, Any], _: int) -> dict[str, Any]:
        for idx, tid in enumerate(("a_callee.py", "z_caller.py")):
            q = _lookup_query(target_id=tid)
            binding.admit(f"seq-{idx}", "review_source", q)
            res = cast("dict[str, Any]", binding.call(f"seq-{idx}", "review_source", q))
            assert res["target"]["file"] == tid
        return value

    clean_reviewer = Reviewer(claimed=lambda _: False, hooks={"cross_assignment": sequential_clean_cross})
    install(monkeypatch, clean_reviewer)
    clean_res = await run_committed_review(request_for(clean_repo))
    clean_sealed = sealed_of(clean_res)
    assert (clean_res.complete, clean_reviewer.kinds().count("cross_assignment"),
            clean_reviewer.kinds().count("challenge"), clean_sealed["claims"], clean_sealed["findings"]) == (
        True, 1, 0, [], [])

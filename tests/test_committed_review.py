"""Committed review journeys: ``run_committed_review`` plans, dispatches, enriches, seals and publishes one review.

A scripted reviewer answers each dispatch through its real host binding, so the planning, scheduler,
admission, sealing, enrichment and output paths are all production code. Hosted and immutable journeys
also prove that invalid authority or captured evidence is refused before any native work.
"""

from __future__ import annotations

import asyncio
import copy
import hashlib
import json
import os
import re
import shutil
import tracemalloc
import zlib
from contextlib import contextmanager, nullcontext
from dataclasses import dataclass, field, replace
from pathlib import Path
from types import SimpleNamespace
from typing import TYPE_CHECKING, Any, NoReturn

import httpx
import pytest
from rich.console import Console

from daydream import committed_review, github_app, review_scheduler
from daydream.backends import BackendCapabilities
from daydream.backends.pi import PiBackend
from daydream.commands.admin import ArtifactEvent, publish_findings_artifact
from daydream.committed_review import CommittedReviewRequest, run_committed_review
from daydream.committed_review_prompts import HISTORICAL_PREVIEW_LABEL, OPERATOR_GUIDANCE_LINE
from daydream.evidence.journal import read_document_view
from daydream.evidence.models import RUN_DOCUMENT_NAME
from daydream.git import github, snapshot as immutable
from daydream.git.models import GitError, SourceTooLargeError
from daydream.git.repo import GitRepo
from daydream.host_tools import HostToolBinding, HostToolFatal, HostToolRejected
from daydream.hosted_review import (
    HOSTED_PI_SINGLE_BATCH_TOOLS,
    HOSTED_PI_SUBMISSION_TOOLS,
    HostedReviewPolicy,
    UnsupportedHostedPolicy,
)
from daydream.immutable_review import HISTORICAL_CONTEXT_MAX_BYTES, ImmutableReviewInput
from daydream.producer_provenance import ProducerProvenanceOverride, RunTelemetryIdentity
from daydream.prompts.grounding import REPOSITORY_SEARCH_GUIDANCE
from daydream.review_profile import ResolvedProfile, build_default_profile
from daydream.run_record.store import commit_run
from daydream.run_spec import EvidenceOptions, FrozenAuthorDescription, ModelChoice, ReviewOptions, RunSpec
from tests.harness.claude_provider import LoopbackProvider, Turn, claude_cli_env, tool
from tests.harness.codex_lifecycle_cli import install_codex_lifecycle_cli
from tests.harness.fake_clock import FakeClock
from tests.harness.git_helpers import commit, git, seed_feature_branch, write_and_stage
from tests.harness.review_agent import Reviewer, assignment_of, claim_on, confirmations, install
from tests.harness.stub_backend import judge_answer, judge_packet
from tests.harness.trajectory import read_trajectory, root_trajectory
from tests.test_deep_orchestrator import _profile_with_pipeline

if TYPE_CHECKING:
    from collections.abc import Callable, Iterator

    from daydream.committed_review_model import CommittedReviewResult
    from tests.harness.fake_gh import FakeGh

SUPPLIED = "Supplied target, as review_source returns it:"
SENTINEL = "OPERATOR-SENTINEL-7f3a"
GUIDANCE = f'Prioritize division guards ({SENTINEL}).\n\tNo raw "quotes".'
POPULATION = "reconstructed object population exceeds the supported size"


@pytest.fixture(autouse=True)
def fake_clock(monkeypatch: pytest.MonkeyPatch) -> FakeClock:
    return FakeClock(monotonic_value=100.0).install(monkeypatch)


def subject_repo(tmp_path: Path, files: int = 0) -> Path:
    repo = tmp_path / "subject"
    base: dict[str, str | bytes] = {"api.py": "VALUE = 1\nOTHER = 1\n", "caller.py": "TOTAL = 10 / 1\n",
                                    "logo.bin": b"\x00\x01"}
    if files:
        base = {f"m{index:02d}.py": "VALUE = 1\n" for index in range(files)}
    feature = {k: v.replace("1", "0") if isinstance(v, str) else b"\x00\x02" for k, v in base.items()}
    seed_feature_branch(repo, base=base, feature=feature)
    return repo


def request_for(repo: Path, *, profile: ResolvedProfile | None = None, backend: str = "pi",
                author: str | None = None, **fields: object) -> CommittedReviewRequest:
    head = git(repo, "rev-parse", "HEAD")
    spec = RunSpec(models=ModelChoice(backend=backend), review=ReviewOptions(
        profile=profile or _profile_with_pipeline(reviewer_investigation_budget_s=90, reviewer_tool_call_budget=40),
        author=None if author is None else FrozenAuthorDescription(head, author)))
    return CommittedReviewRequest(repo, git(repo, "rev-parse", "main"), spec=spec, **fields)  # type: ignore[arg-type]


def sealed_of(result: CommittedReviewResult) -> dict[str, Any]:
    value: dict[str, Any] = json.loads(result.json_text)
    return value


def outcome(entry: dict[str, Any]) -> tuple[str, bool, str | None]:
    return entry["kind"], entry["accepted"], None if entry["stop"] is None else entry["stop"]["code"]


def evidence_holds(repo: Path, needle: str) -> bool:
    return any(needle.encode() in p.read_bytes() for p in (repo / ".daydream").rglob("*") if p.is_file())


def _summarize_after_rejections(rejections: list[str]) -> Callable[[HostToolBinding, dict[str, Any], int],
                                                                   dict[str, Any]]:
    def summarize(binding: HostToolBinding, value: dict[str, Any], _: int) -> dict[str, Any]:
        for bad in ({**value, "files": [{"path": "invented.py", "description": "No."}, *value["files"][1:]]},
                    {**value, "overview": "Breaks <!-- end --> block."}):
            binding.admit(f"bad-{len(rejections)}", "structured_output", bad, terminal=True)
            with pytest.raises(HostToolRejected) as rejected:
                binding.submit(f"bad-{len(rejections)}", bad)
            rejections.append(str(rejected.value))
        return {**value, "overview": "Sets zero (sk-secret1234567890abcdef)."}
    return summarize


def _exhaust(binding: HostToolBinding, value: dict[str, Any], _: int) -> dict[str, Any]:
    """Spend every start the allocation grants but the one kept for the submission."""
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


def _assert_discovery_inputs(discovery: dict[str, Any], description: str, repo: Path) -> None:
    """Discovery gets its text targets and a bounded author preview; review_source serves the full text."""
    assert discovery["prompt"].count(SUPPLIED) == 2
    assert "+VALUE = 0\n" in discovery["prompt"]
    assert "review_admit" not in discovery["binding"].host_tools
    work = discovery["work"]
    assert work["profile"]["historical_context"]["fields"] == {"context": {
        "bytes": len(description.encode()), "sha256": hashlib.sha256(description.encode()).hexdigest()}}
    token = discovery["prompt"].split(" ", 1)[0]
    preview = next(line for line in discovery["prompt"].split("\n")
                   if line.startswith(f"{token} {HISTORICAL_PREVIEW_LABEL} "))
    assert json.loads(preview.split(f"{HISTORICAL_PREVIEW_LABEL} ", 1)[1])["context"]["text"] == description
    assert "\u2028" not in discovery["prompt"]  # line separators reach the model only JSON-escaped
    assert Path(work["captured_root"]) == discovery["cwd"] != repo


async def test_single_batch_review_seals_findings_enrichments_and_outputs(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Discovery, a fresh challenge and reviewer-model enrichments seal a complete review and its outputs.

    The summary judge corrects two host rejections; operator guidance reaches every review dispatch's
    instructions once and is withheld from recorded evidence; author text arrives by reference.
    """
    repo = subject_repo(tmp_path)
    rejections: list[str] = []
    reviewer = Reviewer(hooks={"discovery": _exhaust, "summary": _summarize_after_rejections(rejections)})
    install(monkeypatch, reviewer)
    description = "Draws\u2028line breaks: guard the divisor."
    result = await run_committed_review(request_for(repo, author=description, change_summary=True, risk=True,
                                                    operator_instructions=GUIDANCE))
    value = sealed_of(result)
    assert (result.complete, result.capture_state) == (True, "complete")
    assert reviewer.kinds() == ["discovery", "challenge", "confidence", "risk", "summary"]
    assert [outcome(e) for e in value["attempts"]] == [("discovery", True, None), ("challenge", True, None)]
    assert value["decisions"]["logo.bin"]["status"] == "host_binary"
    (finding,) = value["findings"]
    assert (finding["title"], finding["disposition"], finding["item_uid"]) == (
        "Zero in api.py", "confirmed", f"{value['run_id']}:item:1")
    assert finding["verdicts"][0]["attempt_id"] != finding["revised_by"]
    assert (value["confidence"]["score"], value["confidence"]["scorer"]["id"]) == (3, "model")
    assert (value["risk"]["level"], value["change_summary"]["total_files"]) == ("low", 3)
    assert "sk-secret" not in value["change_summary"]["overview"]
    assert "files: describe each selected file exactly once, by its exact path" in rejections[0]
    assert "HTML tags/comments" in rejections[1]
    # Outputs: the sealed result, its report and the summary the result offers.
    assert json.loads((repo / ".daydream/committed-review.json").read_text()) == value
    summary = json.loads((repo / ".daydream/review-summary.json").read_text())
    assert summary == result.summary
    assert summary["counts"]["findings"] == {"confirmed": 1, "delivered": 1}
    report = (repo / ".review-output.md").read_text()
    assert all(text in report for text in ("### 1. Zero in api.py", "## Change summary", "Risk: low."))
    _assert_guidance_withheld(reviewer, value, repo)
    _assert_discovery_inputs(reviewer.calls[0], description, repo)
    # The challenge sees only the claim it judges, in its own dispatch, with the whole protected reserve.
    challenge = reviewer.calls[1]
    assert challenge["budget"].limit == value["settings"]["limits"]["protected_challenge_tool_calls"]
    assert [c["uid"] for c in challenge["work"]["claims"]] == [finding["uid"]]
    assert challenge["prompt"].count(SUPPLIED) == 0


def _fail_first(error: Exception) -> Callable[[HostToolBinding, dict[str, Any], int], dict[str, Any]]:
    def hook(_binding: HostToolBinding, value: dict[str, Any], before: int) -> dict[str, Any]:
        if before == 0:
            raise error
        return value
    return hook


def _partial_first(_binding: HostToolBinding, value: dict[str, Any], before: int) -> dict[str, Any]:
    # The first assignment leaves one target undecided: a follow-up inherits exactly it.
    return {**value, "targets": value["targets"][:-1]} if before == 0 else value


async def test_decomposed_review_follows_up_cross_assigns_and_retries_a_failed_challenge(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """More batches than one allowance split into assignments; unfinished work and failed challenges recover."""
    repo = subject_repo(tmp_path, files=17)
    reviewer = Reviewer(claimed=lambda file: file in {"m00.py", "m16.py"}, hooks={
        "discovery": _partial_first, "challenge": _fail_first(RuntimeError("challenge transport failed")),
        "confidence": _fail_first(RuntimeError("confidence judge failed")),
        "risk": _fail_first(UnsupportedHostedPolicy("risk judge refused"))})
    install(monkeypatch, reviewer)
    value = sealed_of(await run_committed_review(request_for(repo, risk=True)))
    assert value["settings"]["assignment_policy"] == {
        "name": "broad", "decomposed": True, "planned_assignments": 5, "cross_assignment": "required"}
    kinds = [e["kind"] for e in value["attempts"]]
    assert (kinds.count("discovery"), kinds.count("follow_up"), kinds.count("cross_assignment")) == (5, 1, 1)
    follow_up = next(e for e in value["attempts"] if e["kind"] == "follow_up")
    first = next(e for e in value["attempts"] if e["kind"] == "discovery")
    assert follow_up["targets"] == first["targets"][-1:]
    challenges = [outcome(e) for e in value["attempts"] if e["kind"] == "challenge"]
    assert (challenges[0], challenges[-1]) == (("challenge", False, "backend_failure"), ("challenge", True, None))
    # The cross-assignment inherits nothing undecided but sees the retained conclusions.
    cross = next(c for c in reviewer.calls if c["kind"] == "cross_assignment")["work"]["work"]
    assert (cross["targets"]["ids"], len(cross["retained_conclusions"]["claims"])) == ([], 2)
    assert (value["terminal_result"]["analysis_state"], len(value["findings"])) == ("complete", 2)
    # A failing judge never fails the review: each enrichment seals as a scorer failure.
    assert value["confidence"] == {"kind": "unscored", "reason": "scorer_failed"}
    assert value["risk"] == {"kind": "unrated", "reason": "scorer_failed"}


async def test_capacity_stop_redispatches_without_supplied_targets(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A native capacity refusal before progress retries once to navigate, with incremental admission."""
    repo = subject_repo(tmp_path)

    def too_large(binding: HostToolBinding, value: dict[str, Any], before: int) -> dict[str, Any]:
        if before == 0:
            raise binding.fail(HostToolFatal("Native model limits cannot fit", code="native_capacity"))
        return value

    reviewer = Reviewer(claimed=lambda _file: False, hooks={"discovery": too_large})
    install(monkeypatch, reviewer)
    value = sealed_of(await run_committed_review(request_for(repo)))
    first, retry = reviewer.calls
    assert (first["prompt"].count(SUPPLIED), retry["prompt"].count(SUPPLIED)) == (2, 0)
    assert "review_admit" in retry["binding"].host_tools
    assert "review_admit" not in first["binding"].host_tools
    assert [outcome(e) for e in value["attempts"]] == [("discovery", False, "backend_failure"),
                                                       ("discovery", True, None)]
    # No claims: no challenge runs, and a clean complete review scores 5 without a judge.
    assert reviewer.kinds() == ["discovery", "discovery"]
    assert value["terminal_result"]["analysis_state"] == "complete"
    assert (value["confidence"]["score"], value["confidence"]["rationale"]) == (
        5, "Complete review with no findings.")


@pytest.mark.parametrize("past", ["deadline", "finish"])
async def test_spent_wall_clock_refuses_challenge_at_the_host_ledger(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, fake_clock: FakeClock, past: str,
) -> None:
    """The host ledger, not the model, refuses work past its deadline.

    Past the finalization allowance too, the sealed result is still returned but nothing is installed.
    """
    repo = subject_repo(tmp_path)

    def spend(binding: HostToolBinding) -> None:
        root = binding.budget
        while root.parent is not None:
            root = root.parent
        assert root.deadline is not None
        fake_clock.monotonic_value = root.deadline + (1 if past == "deadline" else review_scheduler.FINALIZATION_S)

    reviewer = Reviewer(after={"discovery": spend})
    install(monkeypatch, reviewer)
    result = await run_committed_review(request_for(repo, risk=True))
    value = sealed_of(result)
    assert reviewer.kinds() == ["discovery"]
    assert [(s["kind"], s["stop"]["code"]) for s in value["host_stops"]] == [
        ("challenge", "host_wall_budget_exhaustion")]
    terminal = value["terminal_result"]
    assert (terminal["analysis_state"], terminal["pipeline_state"]) == ("incomplete", "failed")
    assert terminal["phases"]["challenge"]["reason_codes"] == ["host_wall_budget_exhaustion"]
    assert [c["disposition"] for c in value["claims"]] == ["unresolved"]
    assert value["findings"] == []
    assert value["risk"] == {"kind": "unrated", "reason": "incomplete_coverage"}
    finished = past == "finish"
    assert (result.output_installed, result.output_error, result.summary is None) == (
        not finished, "TimeoutError" if finished else None, finished)
    assert (repo / ".review-output.md").exists() is not finished


async def test_cancelled_challenge_installs_truthful_partial_output_then_propagates(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    repo = subject_repo(tmp_path)
    cancellation = asyncio.CancelledError("caller interrupted")

    def interrupt(_binding: HostToolBinding, _value: dict[str, Any], _: int) -> dict[str, Any]:
        raise cancellation

    def replace_storage(_binding: HostToolBinding) -> None:
        # Swap the capture's Git storage for a symlink to it: cleanup must not follow it.
        root = reviewer.calls[-1]["cwd"]
        (root / ".git").rename(root.parent / "moved-storage")
        (root / ".git").symlink_to(root.parent / "moved-storage", target_is_directory=True)

    async def failing_cancel(_self: PiBackend) -> None:
        raise RuntimeError("native cleanup failed")

    monkeypatch.setattr(PiBackend, "cancel", failing_cancel)
    reviewer = Reviewer(hooks={"challenge": interrupt}, after={"discovery": replace_storage})
    install(monkeypatch, reviewer)
    with pytest.raises(asyncio.CancelledError) as raised:
        await run_committed_review(request_for(repo, change_summary=True))
    assert raised.value is cancellation
    # The capture whose storage ownership changed is retained, not removed through the link.
    root = reviewer.calls[0]["cwd"]
    assert root.is_dir()
    assert (root.parent / "moved-storage").is_dir()
    value = json.loads((repo / ".daydream/committed-review.json").read_text())
    terminal = value["terminal_result"]
    assert (terminal["pipeline_state"], terminal["analysis_state"]) == ("cancelled", "incomplete")
    assert "interruption" in terminal["reason_codes"]
    assert terminal["targets"]["reviewed"] == 2
    assert [outcome(e) for e in value["attempts"]] == [("discovery", True, None), ("challenge", False, "interruption")]
    assert [c["disposition"] for c in value["claims"]] == ["unresolved"]
    assert {(s["kind"], s["stop"]["code"], s["cleanup_complete"]) for s in value["host_stops"]} == {
        ("cleanup", "backend_failure", False)}
    assert value["change_summary"] == {"kind": "unavailable", "reason": "incomplete_review"}
    assert json.loads((repo / ".daydream/review-summary.json").read_text())["counts"]["findings"]["delivered"] == 0


async def test_requests_without_review_authority_are_refused_before_source_preparation(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Invalid flags and authority, and backends without host tools, fail before any checkout effect."""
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
    # Host-fetched author text is cut, never refused, and says what it kept.
    fitted = committed_review.fit_author_context("é" * HISTORICAL_CONTEXT_MAX_BYTES)
    assert len(fitted.encode()) <= HISTORICAL_CONTEXT_MAX_BYTES
    assert fitted.endswith(f"of {2 * HISTORICAL_CONTEXT_MAX_BYTES} UTF-8 bytes]")
    monkeypatch.setattr(committed_review, "resolve_backend",
                        lambda *_a, **_k: SimpleNamespace(capabilities=BackendCapabilities()))
    with pytest.raises(ValueError, match=r"requires a backend with native host tools .* 'custom' does not serve"):
        await run_committed_review(CommittedReviewRequest(repo, base, spec=RunSpec(models=ModelChoice(
            backend="custom"))))
    assert not (repo / ".daydream").exists()


def _raw_prompt(body: dict[str, Any]) -> str:
    first = body["messages"][0]["content"]
    return first if isinstance(first, str) else first[-1]["text"]


def _last_result(body: dict[str, Any]) -> tuple[bool, list[str]]:
    block = [item for message in body["messages"] if isinstance(message["content"], list)
             for item in message["content"] if item.get("type") == "tool_result"][-1]
    content = block["content"] if isinstance(block["content"], list) else [{"text": block["content"]}]
    return block.get("is_error", False), [part["text"] for part in content]


@dataclass
class _ClaudeReviewer:
    """A loopback provider script: discovery searches, reads, is refused, pauses and is retried fresh."""

    delivered: list[tuple[str, str]]
    steps: dict[str, int] = field(default_factory=dict)
    searched: list[str] = field(default_factory=list)
    claims: list[dict[str, Any]] = field(default_factory=list)

    def _step(self, kind: str) -> int:
        self.steps[kind] = self.steps.get(kind, 0) + 1
        return self.steps[kind]

    def __call__(self, body: dict[str, Any]) -> Turn:
        prompt = _raw_prompt(body)
        if (judged := judge_packet(prompt)) is not None:
            first = self._step(judged[0]) == 1
            return tool("judge", "mcp__daydream__structured_output", judge_answer(*judged)) if first else Turn(
                text="Scored.")
        system = body["system"]
        self.delivered.append((system if isinstance(system, str) else "".join(b.get("text", "") for b in system),
                               prompt))
        work = assignment_of(prompt)
        step = self._step(work["kind"])
        if work["kind"] != "challenge":
            return self._discover(body, prompt, work["work"]["targets"]["ids"], step)
        verdicts = {"verdicts": confirmations(work["claims"]), "claims": []}
        return tool("verdict", "mcp__daydream__structured_output", verdicts) if step == 1 else Turn(
            text="Challenge complete.")

    def _discover(self, body: dict[str, Any], prompt: str, targets: list[str], step: int) -> Turn:
        decisions = [{"target_id": t, "status": "reviewed", "reason": "Inspected.", "evidence_refs": []}
                     for t in targets]
        if step == 1:
            command = re.findall(r"Use `(.+?) 'literal' path/to/source", prompt)[-1]
            return tool("search", "Bash", {"command": f"{command} VALUE api.py"})
        if step == 5:
            return tool("submit", "mcp__daydream__structured_output", {"targets": decisions, "claims": self.claims})
        failed, texts = _last_result(body)
        if step == 2:
            self.searched.append(texts[0])
            return tool("lookup", "mcp__daydream__review_source",
                        {"target_id": targets[0], "path": None, "historical_context": None, "cursor": None})
        if step == 3:
            assert not failed
            assert texts[1].startswith("diff --git")
            self.claims.append(claim_on(json.loads(texts[0])["target"], "Zero divides the caller"))
            return tool("unplanned", "mcp__daydream__structured_output",
                        {"targets": [{**decisions[0], "target_id": "unplanned"}], "claims": []})
        if step == 4:
            assert failed
            assert "decide only this assignment's targets" in texts[0]
        return Turn(text="Discovery paused." if step == 4 else "Discovery complete.")


async def _review_with_claude(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, request: CommittedReviewRequest,
                              delivered: list[tuple[str, str]], found: str) -> CommittedReviewResult:
    script = _ClaudeReviewer(delivered)
    provider = LoopbackProvider(script)
    claude_cli_env(monkeypatch, provider, tmp_path / "home")
    with provider.serving():
        result = await run_committed_review(request)
    assert [found in text for text in script.searched] == [True]
    tools = {t["name"] for body in provider.requests for t in body["tools"] if t["name"].startswith("mcp__")}
    assert tools == {"mcp__daydream__review_source", "mcp__daydream__structured_output"}
    # The challenge is a distinct native conversation: it starts without discovery history.
    challenge = next(body for body in provider.requests if judge_packet(_raw_prompt(body)) is None
                     and assignment_of(_raw_prompt(body))["kind"] == "challenge")
    assert not any(message["role"] == "assistant" for message in challenge["messages"])
    return result


async def _review_with_codex(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, request: CommittedReviewRequest,
                             delivered: list[tuple[str, str]], found: str) -> CommittedReviewResult:
    codex = install_codex_lifecycle_cli(tmp_path / "codex", run_search=True)
    monkeypatch.setenv("PATH", f"{codex.bin_dir}{os.pathsep}{os.environ['PATH']}")
    # Only a loopback exemption lets the callback through a refusing proxy; the user's exemption survives.
    monkeypatch.setenv("HTTP_PROXY", "http://127.0.0.1:9")
    monkeypatch.setenv("no_proxy", "proxied.invalid")
    monkeypatch.delenv("NO_PROXY", raising=False)
    result = await run_committed_review(request)
    rows = [row["host"] for row in codex.observations() if row["host"] is not None
            and " Committed review assignment: " in row["host"]["prompt"]]
    delivered.extend((host["instructions"], host["prompt"]) for host in rows)
    assert sorted(assignment_of(host["prompt"])["kind"] for host in rows) == ["challenge", "discovery", "discovery"]
    # Observations are per process, not in launch order: select dispatches by what they did.
    (searched_row,) = [host for host in rows if "search" in host]
    (retried,) = [host for host in rows if "Retry dispatch-time snapshot" in host["prompt"]]
    assert found in searched_row["search"]
    for host in rows:
        registration = {k: v for k, v in host["overrides"].items() if k != "model_reasoning_effort"}
        assert registration.pop("mcp_servers.daydream.url").startswith("http://127.0.0.1:")
        assert registration == {
            "mcp_servers.daydream.bearer_token_env_var": "DAYDREAM_HOST_TOOLS_TOKEN",
            "mcp_servers.daydream.required": True,
            "mcp_servers.daydream.default_tools_approval_mode": "approve",
            "shell_environment_policy.set.DAYDREAM_HOST_TOOLS_TOKEN": ""}
        assert (host["token_exposed"], host["refused"]) == (False, [403, 403, 405])
        assert host["no_proxy"] == ["proxied.invalid,127.0.0.1"] * 2
        assert sorted(host["tools"]) == ["review_source", "structured_output"]
        assert not evidence_holds(request.source, host["token"])
    assert len({host["token"] for host in rows}) == 3
    assert [(name, failed) for name, failed, _ in retried["calls"]][:3] == [
        ("review_source", False), ("structured_output", True), ("structured_output", False)]
    return result


@pytest.mark.parametrize("backend", ["claude", "codex"])
async def test_committed_review_completes_through_native_host_tools(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, backend: str,
) -> None:
    """A native CLI reviews captured source and challenges it in a distinct conversation.

    Discovery searches with the helper the host guidance names (no ``daydream`` on PATH), reads exact
    bytes through review_source, has a submission refused, ends unsubmitted and is retried once in a
    fresh conversation. Claude is its real bundled CLI against a loopback provider; Codex is an
    external process that is a real MCP client of the invocation's loopback server.
    """
    repo = tmp_path / "subject"
    base = {"api.py": "VALUE = 1\n", "caller.py": "TOTAL = 10 / 1\n"}
    seed_feature_branch(repo, base=base, feature={name: text.replace("1", "0") for name, text in base.items()})
    request = request_for(repo, backend=backend, operator_instructions=GUIDANCE,
                          profile=_profile_with_pipeline(reviewer_investigation_budget_s=90,
                                                         reviewer_tool_call_budget=12))
    monkeypatch.setattr("daydream.retry.sample_retry_delay", lambda _cap: 0.0)
    monkeypatch.setenv("PATH", os.pathsep.join(entry for entry in os.environ["PATH"].split(os.pathsep)
                                               if shutil.which("daydream", path=entry) is None))
    delivered: list[tuple[str, str]] = []
    review = _review_with_claude if backend == "claude" else _review_with_codex
    result = await review(tmp_path, monkeypatch, request, delivered,
                          '"matches": [{"path": "api.py", "line": 1, "text": "VALUE = 0"}]')
    value = sealed_of(result)
    assert (result.output_installed, value["terminal_result"]["analysis_state"]) == (True, "complete")
    assert [f["title"] for f in value["findings"]] == ["Zero divides the caller"]
    assert [outcome(e) for e in value["attempts"]] == [("discovery", True, None), ("challenge", True, None)]
    assert result.summary is not None
    assert result.summary["retries"] == {"total": 1, "by_reason": {"TRANSPORT": 1}}
    contexts = value["settings"]["native_contexts"]
    assert {kind: (c["backend"], c["phase"]) for kind, c in contexts.items()} == {
        "discovery": (backend, "review"), "challenge": (backend, "arbiter")}
    assert root_trajectory(repo)["session_id"] == value["run_id"]
    # Operator guidance reaches each dispatch's system instructions once, and no local evidence.
    assert not evidence_holds(repo, SENTINEL)
    retry_prompts = [prompt for _, prompt in delivered if "Admitted by earlier attempts of this work: " in prompt]
    assert len(set(retry_prompts)) == 1
    for system, prompt in delivered:
        assert sum(line.startswith(OPERATOR_GUIDANCE_LINE) for line in system.split("\n")) == 1
        assert SENTINEL not in prompt
        assert prompt.count(REPOSITORY_SEARCH_GUIDANCE) == 1
        assert "review_admit" not in system + prompt
        assert prompt.count(SUPPLIED) == (2 if assignment_of(prompt)["kind"] == "discovery" else 0)


# Hosted and immutable review ------------------------------------------------------------------


@pytest.fixture
def operator_policy(tmp_path: Path) -> HostedReviewPolicy:
    """Nominal isolated authority under the default profile; each journey owns its faults."""
    operator = tmp_path / "operator"
    operator.mkdir()
    return HostedReviewPolicy(
        agent_dir=operator, environment={"PATH": os.environ["PATH"]}, output_dir=tmp_path / "output",
        private_base=tmp_path / "private", profile=ResolvedProfile(build_default_profile(), "operator"),
        trusted_prepared_source=True,
    )


@pytest.fixture
def no_native_work(monkeypatch: pytest.MonkeyPatch) -> None:
    async def native_work(_self: PiBackend) -> None:
        raise AssertionError("invalid evidence reached native work")

    monkeypatch.setattr(PiBackend, "validate_hosted_policy", native_work)


def _identity(repo: Path, head: str, base: str, *, kind: str = "exact",
              bundle: Path | None = None) -> dict[str, Any]:
    return {"kind": kind, "head_sha": head, "requested_base_sha": base, "comparison_base_sha": base,
            "head_tree_sha": git(repo, "rev-parse", head + "^{tree}"),
            "comparison_tree_sha": git(repo, "rev-parse", base + "^{tree}"),
            "review_diff_key": hashlib.sha256(immutable.immutable_review_diff(repo, base, head).encode()).hexdigest(),
            "bundle_sha256": None if bundle is None else hashlib.sha256(bundle.read_bytes()).hexdigest()}


def immutable_envelope(repo: Path, *, requested_base: str | None = None) -> dict[str, Any]:
    """Independently computed original/local evidence for real Git journeys."""
    head = git(repo, "rev-parse", "HEAD")
    requested = requested_base or git(repo, "rev-parse", "main")
    comparison = git(repo, "merge-base", requested, head)
    return {"schema_version": 1,
            "provenance": {"repository": "captured/repository", "pr_number": 1421, "head_sha": head,
                           "requested_base_sha": requested, "comparison_base_sha": comparison,
                           "title": "Historical captured title", "body": "Historical captured body",
                           "context": "Captured intent."},
            "materialization": {**_identity(repo, head, comparison), "requested_base_sha": requested}}


def synthetic_bundle_input(repo: Path, bundle: Path) -> ImmutableReviewInput:
    """Freeze main and HEAD's trees as exactly two synthetic commits, as Cloud's compiler does."""
    base = git(repo, "commit-tree", git(repo, "rev-parse", "main^{tree}"), "-m", "snapshot base")
    head = git(repo, "commit-tree", git(repo, "rev-parse", "HEAD^{tree}"), "-p", base, "-m", "snapshot head")
    git(repo, "update-ref", "refs/heads/base", base)
    git(repo, "update-ref", "refs/heads/head", head)
    git(repo, "bundle", "create", str(bundle), "refs/heads/base", "refs/heads/head")
    return ImmutableReviewInput({**immutable_envelope(repo),
                                 "materialization": _identity(repo, head, base, kind="synthetic", bundle=bundle)})


def _bundled(repo: Path, tmp_path: Path, value: dict[str, Any]) -> Path:
    bundle = tmp_path / "captured.bundle"
    git(repo, "bundle", "create", str(bundle), "--all")
    value["materialization"]["bundle_sha256"] = hashlib.sha256(bundle.read_bytes()).hexdigest()
    return bundle


def test_immutable_object_population_bounds_precede_body_validation(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Compressed files cannot stand in for packed object count, through a bundle or an alternate."""
    repo = tmp_path / "source"
    seed_feature_branch(repo, base={"api.py": "VALUE = 1\n"}, feature={"api.py": "VALUE = 0\n"})
    value = immutable_envelope(repo)
    payload = tmp_path / "payload"
    for index in range(3):
        payload.write_bytes(b"tiny" + bytes([index]))
        git(repo, "update-ref", f"refs/tags/stored-{index}", git(repo, "hash-object", "-w", str(payload)))
    git(repo, "-c", "pack.threads=1", "-c", "core.bigFileThreshold=1g", "repack", "-adf",
        "--window=20", "--depth=10")
    bundle = _bundled(repo, tmp_path, value)
    identity = ImmutableReviewInput(value)
    monkeypatch.setattr(immutable, "_MAX_OBJECT_BYTES", 2 * 1024 * 1024)
    monkeypatch.setattr(immutable, "_MAX_FILES", 8)
    with pytest.raises(SourceTooLargeError, match=POPULATION):
        immutable.immutable_review_diff(repo, value["materialization"]["comparison_base_sha"],
                                        value["materialization"]["head_sha"])
    with (pytest.raises(SourceTooLargeError, match=POPULATION),
          immutable.prepare_immutable_source(repo, identity, tmp_path / "prepared", bundle=bundle)):
        pytest.fail("oversized object population reached source admission")
    with pytest.raises(SourceTooLargeError, match=POPULATION):
        immutable.materialize_immutable_source(identity, bundle, tmp_path / "tree")
    assert not (tmp_path / "prepared").exists()
    assert not (tmp_path / "tree").exists()


# Captured author text bounds: GitHub's title and body limits in characters (code points), context in UTF-8 bytes.
AUTHOR_BOUNDS = {"title": 256, "body": 65536, "context": 65536}


def _author_text_refusal(value: dict[str, Any], fault: str) -> str:
    """Text exactly at its bound parses; one more unit is refused."""
    provenance, bound = value["provenance"], AUTHOR_BOUNDS[fault]
    if fault == "context":
        # One more byte stays within the code-point schema, so only the UTF-8 byte check refuses it.
        provenance[fault] = "é" * (bound // 2)
        ImmutableReviewInput(value)
        provenance[fault] += "a"
        return "UTF-8 bound"
    if fault == "body":
        provenance[fault] = "a" * 8193  # #1761: a description over 8 KiB, as GitHub accepts it, parses.
        ImmutableReviewInput(value)
    else:
        # Text that is not well-formed Unicode, which no GitHub title holds, is refused within the bound.
        with pytest.raises(UnicodeEncodeError):
            ImmutableReviewInput({**value, "provenance": {**provenance, fault: "\ud800"}})
    provenance[fault] = "\U0001f600" * bound  # four times as many UTF-8 bytes as characters
    ImmutableReviewInput(value)
    provenance[fault] += "\U0001f600"
    return rf"at \$\.provenance\.{fault}$"


def _envelope_refusal(value: dict[str, Any], fault: str) -> str:
    if fault in AUTHOR_BOUNDS:
        return _author_text_refusal(value, fault)
    if fault == "unknown":
        value["unknown"] = True
    elif fault == "original":
        value["provenance"]["head_sha"] = "a" * 40
    else:
        value["schema_version"] = 9 if fault == "version" else 1.0
    return "immutable"


async def test_immutable_envelope_rejects_unsupported_or_inconsistent_identity(
    tmp_path: Path, operator_policy: HostedReviewPolicy,
) -> None:
    """Version, unknown-field, author-text bounds and original/local disagreement fail at envelope parsing.

    A valid envelope still needs explicit hosted authority and its own requested base.
    """
    repo = tmp_path / "source"
    seed_feature_branch(repo, base={"api.py": "VALUE = 1\n"}, feature={"api.py": "VALUE = 0\n"})
    envelope = immutable_envelope(repo)
    for fault in ("version", "float-version", "unknown", "original", *AUTHOR_BOUNDS):
        value = copy.deepcopy(envelope)
        with pytest.raises(ValueError, match=_envelope_refusal(value, fault)):
            ImmutableReviewInput(value)
    identity = ImmutableReviewInput(envelope)
    with pytest.raises(UnsupportedHostedPolicy, match="explicit HostedReviewPolicy authority"):
        await run_committed_review(CommittedReviewRequest(repo, git(repo, "rev-parse", "main"),
                                                          immutable_input=identity))
    with pytest.raises(ValueError, match="differs from materialized requested base"):
        await run_committed_review(CommittedReviewRequest(repo, git(repo, "rev-parse", "HEAD"),
                                                          immutable_input=identity, hosted_policy=operator_policy))
    assert not operator_policy.private_base.exists()


type Prepared = tuple[Path, dict[str, Any], Path | None]


def _identity_fault(repo: Path, _tmp: Path, fault: str) -> Prepared:
    value = immutable_envelope(repo)
    key = {"head": "head_sha", "base": "comparison_base_sha", "tree": "head_tree_sha",
           "review-key": "review_diff_key"}[fault]
    materialization = value["materialization"]
    materialization[key] = (materialization["head_sha"] if fault == "base"
                            else "a" * (64 if fault == "review-key" else 40))
    if fault in {"head", "base"}:
        value["provenance"][key] = materialization[key]
    return repo, value, None


def _object_fault(repo: Path, _tmp: Path, fault: str) -> Prepared:
    value = immutable_envelope(repo)
    oid = git(repo, "rev-parse", "HEAD:kept.py") if fault == "object-hash" else value["materialization"]["head_sha"]
    object_path = repo / ".git/objects" / oid[:2] / oid[2:]
    if fault == "object-fifo":
        object_path.unlink()
        os.mkfifo(object_path)
        return repo, value, None
    # Git reads blobs without checking their names and the diff skips an unchanged
    # one, so only fsck refuses bytes that match the checkout but not the object name.
    body = b"KEPT = 2\n"
    object_path.chmod(0o600)
    object_path.write_bytes(zlib.compress(f"blob {len(body)}".encode() + b"\0" + body))
    (repo / "kept.py").write_bytes(body)
    return repo, value, None


def _raw_bytes_fault(repo: Path, _tmp: Path, _fault: str) -> Prepared:
    value = immutable_envelope(repo)
    (repo / "api.py").write_text("checkout transform\n")
    return repo, value, None


def _symlink_parent_fault(repo: Path, tmp_path: Path, _fault: str) -> Prepared:
    (repo / "nested").mkdir()
    (repo / "nested/link").symlink_to("../api.py")
    git(repo, "add", "nested/link")
    commit(repo, "capture a symlink under a real parent")
    value = immutable_envelope(repo)
    (repo / "nested").rename(tmp_path / "outside-nested")
    (repo / "nested").symlink_to(tmp_path / "outside-nested", target_is_directory=True)
    return repo, value, None


def _ref_fault(repo: Path, tmp_path: Path, fault: str) -> Prepared:
    value = immutable_envelope(repo)
    head = value["materialization"]["head_sha"]
    ref = {"ref-backslash": "refs/heads/back\\slash", "ref-control": "refs/heads/fea\tture"}.get(
        fault, "refs/heads/feature")
    if fault == "ref-backslash":
        (repo / ".git" / ref).write_text(head + "\n")
    elif fault == "ref-symlink":
        refs = repo / ".git/refs/heads"
        refs.rename(tmp_path / "outside-refs")
        refs.symlink_to(tmp_path / "outside-refs", target_is_directory=True)
    elif fault == "ref-packed-suffix":
        (repo / ".git" / ref).unlink()
        (repo / ".git/packed-refs").write_text(f"{head} invalid {ref}\n")
    (repo / ".git/HEAD").write_text("ref: " + ref + "\n")
    return repo, value, None


def _size_fault(repo: Path, _tmp: Path, fault: str) -> Prepared:
    """An oversized compressible text blob, in the comparison base or across 33 linked head copies."""
    value = immutable_envelope(repo)
    in_base = fault == "base-source-size"
    if in_base:
        git(repo, "checkout", "main")
    write_and_stage(repo, "too-large.txt", "x" * (8 * 1024 * 1024 - (not in_base)) + "\n")
    # 33 admitted blobs exceed the tree bound, sharing one inode and one compressed Git object.
    for index in range(0 if in_base else 32):
        os.link(repo / "too-large.txt", repo / f"copy-{index}.txt")
        git(repo, "add", f"copy-{index}.txt")
    commit(repo, "capture an unsupported compressible text blob")
    if in_base:
        git(repo, "checkout", "-b", "bounded-head")
        git(repo, "rm", "too-large.txt")
        commit(repo, "delete the oversized comparison blob")
    head, base = git(repo, "rev-parse", "HEAD"), git(repo, "rev-parse", "main")
    for group in ("provenance", "materialization"):
        value[group].update(head_sha=head, requested_base_sha=base, comparison_base_sha=base)
    # Source bounds precede expansion, including validation of the stale digest.
    value["materialization"].update(head_tree_sha=git(repo, "rev-parse", head + "^{tree}"),
                                     comparison_tree_sha=git(repo, "rev-parse", base + "^{tree}"))
    return repo, value, None


def _relink(tree: Path) -> None:
    (tree / "link").unlink()
    (tree / "link").symlink_to("kept.py")


TREE_EDITS: dict[str, Callable[[Path], object]] = {
    "in-place-byte": lambda tree: (tree / "kept.py").write_bytes(b"KEPT = 2\n"),
    "in-place-mode": lambda tree: (tree / "kept.py").chmod(0o755),
    "in-place-symlink": _relink,
    "in-place-missing": lambda tree: (tree / "kept.py").unlink(),
    "in-place-extra": lambda tree: (tree / "extra.py").write_text("EXTRA = 1\n"),
}


def _in_place_fault(repo: Path, tmp_path: Path, fault: str) -> Prepared:
    """A bundle's materialized tree that no longer holds exactly the head tree is refused in place."""
    value = immutable_envelope(repo)
    bundle = _bundled(repo, tmp_path, value)
    if fault == "in-place-checkout":
        return repo, value, bundle
    tree = tmp_path / "tree"
    immutable.materialize_immutable_source(ImmutableReviewInput(value), bundle, tree)
    TREE_EDITS[fault](tree)
    return tree, value, bundle


FAULTS: dict[str, Callable[[Path, Path, str], Prepared]] = {
    "authority": lambda repo, _tmp, _fault: (repo, immutable_envelope(repo), None),
    **dict.fromkeys(("head", "base", "tree", "review-key"), _identity_fault),
    **dict.fromkeys(("object-fifo", "object-hash"), _object_fault),
    "raw-bytes": _raw_bytes_fault, "symlink-parent": _symlink_parent_fault,
    **dict.fromkeys(("ref-symlink", "ref-packed-suffix", "ref-backslash", "ref-control"), _ref_fault),
    **dict.fromkeys(("base-source-size", "source-total-size"), _size_fault),
    **dict.fromkeys((*TREE_EDITS, "in-place-checkout"), _in_place_fault),
}
REFUSALS = {
    "authority": (ValueError, "trusted_prepared_source=True"),
    "head": (GitError, "checkout HEAD differs"), "base": (GitError, "does not match the local merge base"),
    "tree": (GitError, "tree identity mismatch"), "review-key": (GitError, "review diff identity mismatch"),
    "object-hash": (GitError, "source fsck failed"), "object-fifo": (GitError, "bounded regular file"),
    "raw-bytes": (GitError, "checkout differs from captured raw"),
    "symlink-parent": (GitError, "checkout differs from captured raw"),
    "ref-packed-suffix": (GitError, "HEAD reference is unavailable"),
    **dict.fromkeys(("ref-symlink", "ref-backslash", "ref-control"), (GitError, "HEAD reference is malformed")),
    **dict.fromkeys(("base-source-size", "source-total-size"),
                    (SourceTooLargeError, "files exceed the supported size")),
    **dict.fromkeys(TREE_EDITS, (GitError, "source population changed at")),
    "in-place-checkout": (GitError, "must be the tree materialize_immutable_source writes"),
}


@contextmanager
def _peak_memory(peak: list[int]) -> Iterator[None]:
    tracemalloc.start()
    try:
        yield
    finally:
        peak.append(tracemalloc.get_traced_memory()[1])
        tracemalloc.stop()


async def _refuse_evidence(tmp_path: Path, operator_policy: HostedReviewPolicy, fault: str, repo: Path) -> None:
    tmp_path.mkdir(exist_ok=True)
    source, value, bundle = FAULTS[fault](repo, tmp_path, fault)
    policy = replace(operator_policy, trusted_prepared_source=fault != "authority")
    error, match = REFUSALS[fault]
    peak: list[int] = []
    traced = _peak_memory(peak) if error is SourceTooLargeError else nullcontext()
    with traced, pytest.raises(error, match=match) as raised:
        await run_committed_review(CommittedReviewRequest(
            source, value["materialization"]["requested_base_sha"], hosted_policy=policy,
            immutable_input=ImmutableReviewInput(value), immutable_bundle=bundle))
    assert error is not GitError or type(raised.value) is GitError
    assert all(bytes_ < 16 * 1024 * 1024 for bytes_ in peak)
    assert not policy.output_dir.exists()
    # Authority admission precedes immutable source preparation.
    assert (fault != "authority") or not policy.private_base.exists()


@pytest.mark.usefixtures("no_native_work")
async def test_immutable_invalid_evidence_fails_before_native_work(
    tmp_path: Path, operator_policy: HostedReviewPolicy,
) -> None:
    """Real object/checkout disagreement must refuse analysis, never become complete-empty.

    Identity disagreement leaves the repository untouched; destructive faults each corrupt a private
    byte copy of the seeded repository.
    """
    shared = tmp_path / "source"
    seed_feature_branch(shared, base={"api.py": "VALUE = 1\n", "kept.py": "KEPT = 1\n"},
                        feature={"api.py": "VALUE = 0\n"})
    (shared / "link").symlink_to("api.py")
    git(shared, "add", "link")
    commit(shared, "capture a symlink")
    for fault in ("authority", "head", "base", "tree", "review-key", *TREE_EDITS, "in-place-checkout"):
        await _refuse_evidence(tmp_path / fault, operator_policy, fault, shared)
    for fault in ("object-fifo", "object-hash", "raw-bytes", "symlink-parent", "base-source-size",
                  "source-total-size", "ref-symlink", "ref-packed-suffix", "ref-backslash", "ref-control"):
        (tmp_path / fault).mkdir()
        shutil.copytree(shared, tmp_path / fault / "source", symlinks=True)
        await _refuse_evidence(tmp_path / fault, operator_policy, fault, tmp_path / fault / "source")


def _pack_extra_history(original: Path, bundle: Path, local: dict[str, Any]) -> None:
    """Exactly two advertised synthetic commits, packed beside one unattested root commit."""
    extra = git(original, "commit-tree", local["comparison_tree_sha"], "-m", "unexpected original history")
    pack = GitRepo(original).run(
        "pack-objects", "--stdout", "--revs",
        input=f"{local['comparison_base_sha']}\n{local['head_sha']}\n{extra}\n".encode(),
        check="fixture bundle packing failed",
    ).stdout
    header, _, _ = bundle.read_bytes().partition(b"\n\n")
    bundle.write_bytes(header + b"\n\n" + pack)
    local["bundle_sha256"] = hashlib.sha256(bundle.read_bytes()).hexdigest()


@pytest.mark.usefixtures("no_native_work")
async def test_immutable_synthetic_bundle_rejects_attested_extra_commit_history(
    tmp_path: Path, operator_policy: HostedReviewPolicy,
) -> None:
    """A correctly hashed two-ref bundle can still expose unintended history; a wrong digest names no bytes.

    Compiler bundle tests own compilation; this enters the materializer and the runtime request
    with recomputed evidence so digest/ref guards cannot mask its topology obligation.
    """
    original = tmp_path / "original"
    seed_feature_branch(original, base={"api.py": "VALUE = 1\n"}, feature={"api.py": "VALUE = 0\n"})
    bundle = tmp_path / "captured.bundle"
    value = synthetic_bundle_input(original, bundle).to_dict()
    local = value["materialization"]
    for fault, refusal in (("extra-history", "contains extra commit history"), ("digest", "bundle digest mismatch")):
        if fault == "extra-history":
            _pack_extra_history(original, bundle, local)
        else:
            local["bundle_sha256"] = "0" * 64
        identity = ImmutableReviewInput(value)
        tree = tmp_path / fault
        with pytest.raises(GitError, match=refusal):
            immutable.materialize_immutable_source(identity, bundle, tree)
        assert not tree.exists()
        tree.mkdir()
        with pytest.raises(GitError, match=refusal):
            await run_committed_review(CommittedReviewRequest(
                tree, local["requested_base_sha"], hosted_policy=operator_policy, immutable_input=identity,
                immutable_bundle=bundle))
        assert not operator_policy.output_dir.exists()


async def _readiness(_self: PiBackend) -> None:
    return None


@pytest.mark.parametrize("fault", ["preparation", "backend", "blank-provider", "blank-model", "invalid-model",
                                   "output-overlap", "missing-agent-dir", "file-agent-dir"])
async def test_hosted_policy_refuses_unsupported_authority_before_source_preparation(
    tmp_path: Path, operator_policy: HostedReviewPolicy, fault: str,
) -> None:
    """A post-checkout hook would run if policy admission moved below worktree creation; none may."""
    repo = tmp_path / "subject"
    seed_feature_branch(repo, base={"api.py": "VALUE = 1\n"}, feature={"api.py": "VALUE = 0\n"})
    marker = tmp_path / "checkout-executed"
    hook = repo / ".git/hooks/post-checkout"
    hook.write_text(f"#!/bin/sh\ntouch '{marker}'\n")
    hook.chmod(0o755)
    if fault.endswith("agent-dir"):
        operator_policy.agent_dir.rmdir()
    if fault == "file-agent-dir":
        operator_policy.agent_dir.write_text("not a configuration directory")
    changes: dict[str, dict[str, object]] = {
        "preparation": {"trusted_prepared_source": False}, "backend": {"backend": "claude"},
        "blank-provider": {"provider": " \t\n"}, "blank-model": {"model": " \t\n"}, "invalid-model": {"model": 42},
        "output-overlap": {"output_dir": repo / "output"}}
    policy = replace(operator_policy, **changes.get(fault, {}))  # type: ignore[arg-type]
    before = git(repo, "worktree", "list", "--porcelain")
    message = ("agent_dir.*existing directory" if fault.endswith("agent-dir")
               else "nonblank.*provider and model strings" if fault.endswith(("provider", "model")) else None)
    with pytest.raises(UnsupportedHostedPolicy, match=message):
        await run_committed_review(CommittedReviewRequest(repo, git(repo, "rev-parse", "main"),
                                                          hosted_policy=policy))
    assert not marker.exists()
    assert git(repo, "worktree", "list", "--porcelain") == before
    assert not policy.output_dir.exists()
    assert not policy.private_base.exists()


def _hostile_repository(repo: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, *,
                        changed: bool) -> tuple[Path, dict[str, Any]]:
    """Its envelope, then hooks, filters, diff drivers and settings that would leave a marker if Git ran them."""
    attributes = "api.py filter=hostile diff=hostile\n"
    seed_feature_branch(repo, base={"api.py": "VALUE = 1\n", ".gitattributes": attributes},
                        feature={"api.py": "VALUE = 0\n", ".gitattributes": attributes})
    if not changed:
        git(repo, "update-ref", "refs/heads/main", git(repo, "rev-parse", "HEAD"))
    else:
        # The requested original base advances independently of the head; a maintained repository packs refs.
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
                         ("diff.noprefix", "true"), ("color.diff", "always"),
                         ("include.path", str(tmp_path / "malformed-global"))):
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


def _cancel_private_copy(boundaries: pytest.MonkeyPatch, private: Path,
                         cancellation: asyncio.CancelledError) -> None:
    copytree = shutil.copytree

    def cancel_copy(source_dir: Path, target: Path, **kwargs: bool) -> object:
        if Path(target).is_relative_to(private):
            raise cancellation
        return copytree(source_dir, target, **kwargs)  # type: ignore[arg-type]

    boundaries.setattr(shutil, "copytree", cancel_copy)


def _fail_findings_install(monkeypatch: pytest.MonkeyPatch, findings: Path) -> None:
    real_replace = Path.replace

    def fail_install(staged: Path, destination: str | os.PathLike[str]) -> Path:
        if Path(destination) == findings:
            raise OSError("install failed")
        return real_replace(staged, destination)

    monkeypatch.setattr(Path, "replace", fail_install)


def _assert_inert_discovery(reviewer: Reviewer, value: dict[str, Any], repo: Path, policy: HostedReviewPolicy) -> None:
    discovery = reviewer.calls[0]
    assert Path(discovery["cwd"]) != repo
    assert discovery["binding"].allowed_tools == HOSTED_PI_SINGLE_BATCH_TOOLS
    assert "diff --git a/api.py b/api.py\n" in discovery["prompt"]
    assert "-VALUE = 1\n+VALUE = 0\n" in discovery["prompt"]
    assert not any(text in discovery["prompt"] for text in ("TEXTCONV-OUTPUT", "EXTERNAL-OUTPUT", "\x1b["))
    # Captured author text is named by size and digest and served by review_source, never inlined.
    assert set(discovery["work"]["profile"]["historical_context"]["fields"]) == {"title", "body", "context"}
    assert "captured/repository" not in discovery["prompt"] + discovery["review_system_instructions"]
    frozen, = (policy.private_base / "workspaces").glob("*/runs/*")
    retained, = frozen.glob(".explicit/*/committed-review.json")
    assert json.loads(retained.read_text()) == value


def _assert_offline_export(result: CommittedReviewResult, envelope: dict[str, Any], output: Path,
                           fake_gh: FakeGh) -> None:
    """A clean export carries the captured provenance, and posting it approves."""
    assert json.loads((output / "review-summary.json").read_text()) == result.summary
    exported = json.loads((output / "findings.json").read_text())
    assert (exported["findings"], exported["head_sha"]) == ([], envelope["provenance"]["head_sha"])
    assert exported["terminal_result"] == sealed_of(result)["terminal_result"]
    trajectory = read_trajectory(output / RUN_DOCUMENT_NAME)
    assert (trajectory["extra"]["pr_repo"], trajectory["extra"]["pr_number"]) == ("captured/repository", 1421)
    provenance = envelope["provenance"]
    assert publish_findings_artifact(output / "findings.json", ArtifactEvent(
        pr_number=1421, repo="captured/repository", head_sha=provenance["head_sha"],
        base_sha=provenance["requested_base_sha"], comparison_sha=provenance["comparison_base_sha"],
        bot_login="daydream", approve_on_clean=True,
    ), auth=None, console=Console()) == 0
    posts = fake_gh.calls("POST", "/repos/captured/repository/pulls/1421/reviews")
    assert [post.payload["event"] for post in posts] == ["APPROVE"]


@pytest.mark.parametrize("outcome", ["no-diff", "install-failure", "copy-cancel"])
async def test_immutable_review_uses_only_captured_evidence_and_inert_source(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, operator_policy: HostedReviewPolicy, fake_gh: FakeGh,
    outcome: str,
) -> None:
    """Hostile Git configuration, hooks, filters and diff drivers stay inert; no GitHub call or credential read happens.

    The captured provenance is served by reference; the findings export carries it offline.
    """
    repo = tmp_path / "source"
    marker, envelope = _hostile_repository(repo, tmp_path, monkeypatch, changed=outcome != "no-diff")
    reviewer = Reviewer()
    install(monkeypatch, reviewer)
    monkeypatch.setattr(PiBackend, "validate_hosted_policy", _readiness)
    if outcome == "install-failure":
        _fail_findings_install(monkeypatch, operator_policy.output_dir / "findings.json")
    request = CommittedReviewRequest(repo, envelope["materialization"]["requested_base_sha"],
                                     immutable_input=ImmutableReviewInput(envelope), hosted_policy=operator_policy)
    private = operator_policy.private_base / "immutable-inputs"
    cancellation = asyncio.CancelledError("cancel during immutable object copy")
    attempts: list[str] = []
    with monkeypatch.context() as boundaries, pytest.raises(asyncio.CancelledError) if outcome == "copy-cancel" \
            else nullcontext() as caught:
        _forbid_github(boundaries, attempts)
        if outcome == "copy-cancel":
            _cancel_private_copy(boundaries, private, cancellation)
        result = await run_committed_review(request)
    assert (attempts, fake_gh.requests(), marker.exists(), (repo / ".daydream").exists()) == ([], [], False, False)
    if outcome == "copy-cancel":
        assert caught is not None
        assert caught.value is cancellation
        assert (reviewer.calls, list(private.iterdir())) == ([], [])
        assert (repo / "api.py").read_bytes() == b"VALUE = 0\n"
        return
    value = sealed_of(result)
    assert (value["immutable_input"], value["subject"]["kind"]) == (envelope, "immutable")
    if outcome == "install-failure":
        assert not result.output_installed
        assert not (operator_policy.output_dir / "findings.json").exists()
        assert value["terminal_result"]["analysis_state"] == "complete"
        _assert_inert_discovery(reviewer, value, repo, operator_policy)
        return
    # Nothing changed: no native turn runs and the clean review is complete.
    assert (result.complete, reviewer.calls) == (True, [])
    _assert_offline_export(result, envelope, operator_policy.output_dir, fake_gh)


def _tree_state(parent: Path) -> dict[str, tuple[int, ...]]:
    return {path.relative_to(parent).as_posix(): (info.st_ino, info.st_size, info.st_mode, info.st_mtime_ns,
                                                  info.st_ctime_ns)
            for path in (parent, *parent.rglob("*")) for info in (path.lstat(),)}


def _unreadable_evidence(*_args: object, **_kwargs: object) -> NoReturn:
    raise ValueError("evidence document unreadable")


async def _assert_interrupted_record(request: CommittedReviewRequest, running: list[asyncio.Future[object]],
                                     output: Path, store: Path, *, fallback: bool) -> None:
    """A cancelled review leaves only a partial run record, which the local record store still commits."""
    running.append(asyncio.ensure_future(run_committed_review(request)))
    with pytest.raises(asyncio.CancelledError, match="caller interrupted"):
        await running[0]
    assert not (output / "run-record.jsonl").exists()
    partial = output / "run-record.jsonl.partial"
    lines = partial.read_bytes().splitlines()
    envelope = json.loads(lines[0])
    assert (envelope["schema_version"], envelope["outcome"]) == ("daydream.run.v6", "interrupted")
    if fallback:
        # Evidence that cannot be exported degrades the interrupted record instead of dropping it.
        assert len(lines) == 1
        assert envelope["trajectories"] == {"status": "failed", "value": None, "reason": "partial_evidence_unavailable"}
        assert envelope["completeness"]["trajectory"] == "failed"
    assert commit_run(store, partial).committed


def _interrupting(running: list[asyncio.Future[object]]) -> Callable[[HostToolBinding, dict[str, Any], int],
                                                                       dict[str, Any]]:
    def interrupt(_binding: HostToolBinding, value: dict[str, Any], _: int) -> dict[str, Any]:
        # The caller cancels the review while a challenge runs; it lands at the turn's next await.
        running[0].cancel("caller interrupted hosted review")
        return value
    return interrupt


def _assert_run_record(lines: list[bytes], value: dict[str, Any], identity: ImmutableReviewInput,
                       telemetry: RunTelemetryIdentity) -> None:
    envelope = json.loads(lines[0])
    assert (envelope["outcome"], len(envelope["findings"]["value"]["items"])) == ("success", 2)
    assert envelope["findings"]["value"]["terminal_coverage"] == value["terminal_result"]
    prov = envelope["provenance"]
    assert prov["immutable_input"]["envelope_sha256"] == hashlib.sha256(identity.json_text.encode()).hexdigest()
    assert [json.loads(line)["trajectory_id"] for line in lines[1:2]] == [envelope["run_id"]]
    assert (prov["producer"]["commit"], prov["producer"]["install_source"]) == ("abc123def456", "cloud-wheel")
    assert (prov["attempt_id"], prov["job_id"]) == ("hosted-att-42", "hosted-job-99")
    assert prov["external_trace_id"] == envelope["trace_id"] == telemetry.trace_id
    candidates = envelope["findings"]["value"]["candidate_claims"]
    assert sum(c["survived"] for c in candidates) == 2
    # Each claim and verdict links to the trajectory of the attempt that produced it.
    linked = [(item["trajectory_id"], item["attempt_id"]) for c in candidates for item in (c, *c["challenge_verdicts"])]
    assert all(c["challenge_verdicts"] for c in candidates)
    assert all(trajectory == f"{envelope['run_id']}:committed-{attempt}" for trajectory, attempt in linked)


def _assert_root_evidence(line: bytes, reviewer: Reviewer, telemetry: RunTelemetryIdentity) -> None:
    root_view = read_document_view(json.loads(line)["evidence_jsonl"].encode("ascii"))
    assert root_view["run_flow"] == "committed-review"
    assert (root_view["extra"]["attempt_id"], root_view["extra"]["trace_id"]) == ("hosted-att-42", telemetry.trace_id)
    events = {name: [e["metadata"] for e in root_view["extra"]["phase_events"] if e["event"] == name]
              for name in ("review_plan", "work_round", "work_dispatch")}
    assert [(plan["decomposed"], plan["total_targets"]) for plan in events["review_plan"]] == [(True, 17)]
    assert {"discovery", "challenge"} <= {round_["kind"] for round_ in events["work_round"]}
    assert len(events["work_dispatch"]) == len(reviewer.calls) - reviewer.kinds().count("summary")
    assert all(type(d["queue_wait_ns"]) is int for d in events["work_dispatch"])
    assert all(d["queue_wait_ns"] >= 0 and d["trajectory_id"] and d["route"] for d in events["work_dispatch"])


TELEMETRY = RunTelemetryIdentity(
    attempt_id="hosted-att-42", job_id="hosted-job-99", trace_id="0123456789abcdef0123456789abcdef",
    producer=ProducerProvenanceOverride(commit="abc123def456", wheel_sha256="a" * 64, runtime_sha256="c" * 64,
                                        install_source="cloud-wheel"))


def _materialized_bundle(tmp_path: Path) -> tuple[ImmutableReviewInput, Path, Path]:
    """Seventeen changed modules frozen as a synthetic bundle and materialized into a sealed tree."""
    original = tmp_path / "original"
    modules = {f"m{index:02d}.py": "VALUE = 1\n" for index in range(17)}
    seed_feature_branch(original, base=modules, feature=dict.fromkeys(modules, "VALUE = 0\n"))
    bundle = tmp_path / "captured.bundle"
    identity = synthetic_bundle_input(original, bundle)
    (tmp_path.resolve() / "sealed").mkdir()
    source = tmp_path.resolve() / "sealed/tree"
    immutable.materialize_immutable_source(identity, bundle, source)
    return identity, bundle, source


@pytest.mark.parametrize("mode", ["complete", "caller-change", "cancelled", "partial-fallback"])
async def test_bundle_review_reads_one_materialized_tree_and_records_the_run(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, operator_policy: HostedReviewPolicy, mode: str,
) -> None:
    """A decomposed bundle review runs in the materialized tree without writing it and streams its run record.

    A caller change during review is found again at sealing; a cancelled challenge leaves a partial record.
    """
    identity, bundle, source = _materialized_bundle(tmp_path)
    parent = source.parent
    before = _tree_state(parent)
    interrupted, running = mode in {"cancelled", "partial-fallback"}, list[asyncio.Future[object]]()

    def change_source(_binding: HostToolBinding) -> None:
        (source / "m00.py").write_bytes(b"VALUE = 2\n")

    reviewer = Reviewer(claimed=lambda file: file in {"m00.py", "m16.py"},
                        hooks={"challenge": _interrupting(running)} if interrupted else {},
                        after={"cross_assignment": change_source} if mode == "caller-change" else {})
    install(monkeypatch, reviewer)
    monkeypatch.setattr(PiBackend, "validate_hosted_policy", _readiness)
    operator_policy = replace(operator_policy, telemetry=TELEMETRY)
    output = operator_policy.output_dir
    request = CommittedReviewRequest(
        source, identity.to_dict()["materialization"]["requested_base_sha"], hosted_policy=operator_policy,
        immutable_input=identity, immutable_bundle=bundle, change_summary=True, risk=True,
        operator_instructions="Focus on tenant isolation (HOSTED-SENTINEL).")
    if mode == "partial-fallback":
        monkeypatch.setattr("daydream.run_record.capture.portable_evidence_document", _unreadable_evidence)
    if interrupted:
        await _assert_interrupted_record(request, running, output, tmp_path / "store",
                                         fallback=mode == "partial-fallback")
        assert _tree_state(parent) == before
        return
    if mode == "complete":
        # Telemetry conflicting between the hosted policy and the RunSpec is refused before dispatch.
        conflict = RunSpec(target=source, evidence=EvidenceOptions(
            telemetry=RunTelemetryIdentity(attempt_id="other-attempt")))
        with pytest.raises(ValueError, match="conflicting telemetry"):
            await run_committed_review(replace(request, spec=conflict))
    value = sealed_of(await run_committed_review(request))
    assert {Path(call["cwd"]) for call in reviewer.calls} == {source}
    assert not list(operator_policy.private_base.rglob("*.py"))
    assert value["settings"]["assignment_policy"]["decomposed"] is True
    assert all(call["binding"].allowed_tools == (HOSTED_PI_SUBMISSION_TOOLS if call["work"] is None
                                                 else HOSTED_PI_SINGLE_BATCH_TOOLS) for call in reviewer.calls)
    assert not any(b"HOSTED-SENTINEL" in path.read_bytes() for path in output.rglob("*") if path.is_file())
    if mode == "caller-change":
        assert (value["terminal_result"]["analysis_state"], [stop["kind"] for stop in value["host_stops"]],
                value["risk"], value["change_summary"]) == (
            "incomplete", ["source_integrity"], {"kind": "unrated", "reason": "incomplete_coverage"},
            {"kind": "unavailable", "reason": "incomplete_review"})
        return
    assert (value["terminal_result"]["analysis_state"], len(value["findings"])) == ("complete", 2)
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
    # Teardown removes only the private Git storage.
    assert list((operator_policy.private_base / "immutable-inputs").iterdir()) == []

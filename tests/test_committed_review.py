"""Committed review journeys through ``run_committed_review``, with a scripted reviewer on real host bindings."""

from __future__ import annotations

import asyncio
import copy
import hashlib
import json
import os
import shutil
import tempfile
import tracemalloc
from contextlib import nullcontext
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
from typing import TYPE_CHECKING, Any, NoReturn

import httpx
import pytest
from rich.console import Console

from daydream import committed_review, github_app, review_scheduler
from daydream.backends import BackendCapabilities
from daydream.backends.pi import PiBackend
from daydream.backends.pi_hosted import (
    HOSTED_PI_SINGLE_BATCH_TOOLS,
    HOSTED_PI_SUBMISSION_TOOLS,
    UnsupportedHostedPolicy,
)
from daydream.commands.admin import ArtifactEvent, publish_findings_artifact
from daydream.committed_review import CommittedReviewRequest, HostedReviewPolicy, run_committed_review
from daydream.committed_review_prompts import OPERATOR_GUIDANCE_LINE, fit_author_context
from daydream.evidence.journal import read_document_view
from daydream.evidence.models import RUN_DOCUMENT_NAME
from daydream.git import github, snapshot as immutable
from daydream.git.models import GitError, SourceTooLargeError
from daydream.git.repo import GitRepo, decode_diff
from daydream.git.snapshot import inert_env
from daydream.host_tools import HostToolBinding, HostToolRejected
from daydream.prompts.grounding import REPOSITORY_SEARCH_GUIDANCE
from daydream.review_profile import ResolvedProfile, build_default_profile
from daydream.review_result import HISTORICAL_CONTEXT_MAX_BYTES, ImmutableReviewInput, Materialization
from daydream.run_record.stream import commit_run
from daydream.run_spec import (
    EvidenceOptions,
    FrozenAuthorDescription,
    ModelChoice,
    ProducerProvenanceOverride,
    ReviewOptions,
    RunSpec,
    RunTelemetryIdentity,
)
from tests.harness.codex_lifecycle_cli import install_codex_lifecycle_cli
from tests.harness.fake_clock import FakeClock
from tests.harness.git_helpers import commit, git, seed_feature_branch, write_and_stage
from tests.harness.review_agent import Reviewer, assignment_of, install
from tests.harness.trajectory import read_trajectory, root_trajectory
from tests.test_deep_orchestrator import _profile_with_pipeline

if TYPE_CHECKING:
    from collections.abc import Callable

    from daydream.committed_review_model import CommittedReviewResult
    from tests.harness.fake_gh import FakeGitHubClient

SUPPLIED = "Supplied target, as review_source returns it:"
SENTINEL = "OPERATOR-SENTINEL-7f3a"
GUIDANCE = f'Prioritize division guards ({SENTINEL}).\n\tNo raw "quotes".'
EMPTY_TREE = "4b825dc642cb6eb9a060e54bf8d69288fbee4904"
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


async def test_single_batch_review_seals_findings_enrichments_and_outputs(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Discovery, a fresh challenge and enrichments seal a review; guidance and secrets stay out of evidence."""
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
    assert "\u2028" not in reviewer.calls[0]["prompt"]  # line separators reach the model only JSON-escaped
    # The challenge sees only the claim it judges, in its own dispatch, with the whole protected reserve.
    challenge = reviewer.calls[1]
    assert challenge["budget"].limit == value["settings"]["limits"]["protected_challenge_tool_calls"]
    assert [c["uid"] for c in challenge["work"]["claims"]] == [finding["uid"]]
    assert challenge["prompt"].count(SUPPLIED) == 0


@pytest.mark.parametrize("past", ["deadline", "finish"])
async def test_spent_wall_clock_refuses_challenge_at_the_host_ledger(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, fake_clock: FakeClock, past: str,
) -> None:
    """The host ledger, not the model, refuses work past its deadline."""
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
    fitted = fit_author_context("é" * HISTORICAL_CONTEXT_MAX_BYTES)
    assert len(fitted.encode()) <= HISTORICAL_CONTEXT_MAX_BYTES
    assert fitted.endswith(f"of {2 * HISTORICAL_CONTEXT_MAX_BYTES} UTF-8 bytes]")
    monkeypatch.setattr(committed_review, "resolve_backend",
                        lambda *_a, **_k: SimpleNamespace(capabilities=BackendCapabilities()))
    with pytest.raises(ValueError, match=r"requires a backend with native host tools .* 'custom' does not serve"):
        await run_committed_review(CommittedReviewRequest(repo, base, spec=RunSpec(models=ModelChoice(
            backend="custom"))))
    assert not (repo / ".daydream").exists()


async def test_committed_review_completes_through_native_codex_host_tools(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A native Codex process, a real MCP client of the loopback server, reviews and challenges captured source."""
    repo = tmp_path / "subject"
    base = {"api.py": "VALUE = 1\n", "caller.py": "TOTAL = 10 / 1\n"}
    seed_feature_branch(repo, base=base, feature={name: text.replace("1", "0") for name, text in base.items()})
    request = request_for(repo, backend="codex", operator_instructions=GUIDANCE,
                          profile=_profile_with_pipeline(reviewer_investigation_budget_s=90,
                                                         reviewer_tool_call_budget=12))
    monkeypatch.setattr("daydream.retry.sample_retry_delay", lambda _cap: 0.0)
    codex = install_codex_lifecycle_cli(tmp_path / "codex", run_search=True)
    monkeypatch.setenv("PATH", os.pathsep.join([str(codex.bin_dir), *(
        entry for entry in os.environ["PATH"].split(os.pathsep) if shutil.which("daydream", path=entry) is None)]))
    # Only a loopback exemption lets the callback through a refusing proxy; the user's exemption survives.
    monkeypatch.setenv("HTTP_PROXY", "http://127.0.0.1:9")
    monkeypatch.setenv("no_proxy", "proxied.invalid")
    monkeypatch.delenv("NO_PROXY", raising=False)
    result = await run_committed_review(request)
    rows = [row["host"] for row in codex.observations() if row["host"] is not None
            and " Committed review assignment: " in row["host"]["prompt"]]
    assert sorted(assignment_of(host["prompt"])["kind"] for host in rows) == ["challenge", "discovery", "discovery"]
    # Observations are per process, not in launch order: select dispatches by what they did.
    (searched_row,) = [host for host in rows if "search" in host]
    (retried,) = [host for host in rows if "Retry dispatch-time snapshot" in host["prompt"]]
    assert '"matches": [{"path": "api.py", "line": 1, "text": "VALUE = 0"}]' in searched_row["search"]
    assert [(name, failed) for name, failed, _ in retried["calls"]][:3] == [
        ("review_source", False), ("structured_output", True), ("structured_output", False)]
    assert len({host["token"] for host in rows}) == 3
    for host in rows:
        registration = {k: v for k, v in host["overrides"].items() if k != "model_reasoning_effort"}
        assert registration.pop("mcp_servers.daydream.url").startswith("http://127.0.0.1:")
        assert registration == {
            "mcp_servers.daydream.bearer_token_env_var": "DAYDREAM_HOST_TOOLS_TOKEN",
            "mcp_servers.daydream.required": True,
            "mcp_servers.daydream.default_tools_approval_mode": "approve",
            "shell_environment_policy.set.DAYDREAM_HOST_TOOLS_TOKEN": ""}
        assert (host["token_exposed"], host["refused"], host["no_proxy"], sorted(host["tools"])) == (
            False, [403, 403, 405], ["proxied.invalid,127.0.0.1"] * 2, ["review_source", "structured_output"])
        assert not evidence_holds(repo, host["token"])
        # Operator guidance reaches each dispatch's system instructions once, and no local evidence.
        system, prompt = host["instructions"], host["prompt"]
        assert sum(line.startswith(OPERATOR_GUIDANCE_LINE) for line in system.split("\n")) == 1
        assert (SENTINEL in prompt, prompt.count(REPOSITORY_SEARCH_GUIDANCE), "review_admit" in system + prompt) == (
            False, 1, False)
        assert prompt.count(SUPPLIED) == (2 if assignment_of(prompt)["kind"] == "discovery" else 0)
    value = sealed_of(result)
    assert (result.output_installed, value["terminal_result"]["analysis_state"]) == (True, "complete")
    assert [f["title"] for f in value["findings"]] == ["Zero divides the caller"]
    assert [outcome(e) for e in value["attempts"]] == [("discovery", True, None), ("challenge", True, None)]
    assert result.summary is not None
    assert result.summary["retries"] == {"total": 1, "by_reason": {"TRANSPORT": 1}}
    assert {kind: (c["backend"], c["phase"]) for kind, c in value["settings"]["native_contexts"].items()} == {
        "discovery": ("codex", "review"), "challenge": ("codex", "arbiter")}
    assert root_trajectory(repo)["session_id"] == value["run_id"]
    assert not evidence_holds(repo, SENTINEL)
    assert len({host["prompt"] for host in rows if "Admitted by earlier attempts of this work: " in host["prompt"]
                }) == 1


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


def _inert_storage(directory: str, **env: str) -> dict[str, str]:
    git(Path(directory), "init", "--quiet", "--bare")
    return {**inert_env(Path(directory)), "GIT_DIR": directory, **env}


def immutable_review_diff(repo: Path, base: str, head: str) -> str:
    """The review diff ``prepare_immutable_source`` freezes for two commits, read from *repo*'s objects only."""
    with tempfile.TemporaryDirectory() as directory:
        env = _inert_storage(directory, GIT_OBJECT_DIRECTORY=str(repo / ".git" / "objects"))
        proc = GitRepo(repo, env).run(f"--attr-source={head}", "diff", "--no-ext-diff", "--no-textconv", "--no-color",
                                      "--src-prefix=a/", "--dst-prefix=b/", base, head, "--", check="diff failed")
    return decode_diff(proc.stdout)


def materialize_immutable_source(identity: ImmutableReviewInput, bundle: Path, destination: Path) -> None:
    """Write a bundle's head tree plus an empty ``.git``, as hosted callers do."""
    destination.mkdir()
    with tempfile.TemporaryDirectory() as directory:
        tree = GitRepo(destination, _inert_storage(directory, GIT_WORK_TREE=str(destination),
                                                   GIT_INDEX_FILE=f"{directory}/index"))
        tree.run("bundle", "unbundle", str(bundle), check="bundle unbundle failed")
        tree.run("read-tree", identity.to_dict()["materialization"]["head_sha"], check="read-tree failed")
        tree.run(f"--attr-source={EMPTY_TREE}", "checkout-index", "--all", check="checkout failed")
    (destination / ".git").mkdir()


def _identity(repo: Path, head: str, base: str, *, kind: str = "exact",
              bundle: Path | None = None) -> dict[str, Any]:
    return {"kind": kind, "head_sha": head, "requested_base_sha": base, "comparison_base_sha": base,
            "head_tree_sha": git(repo, "rev-parse", head + "^{tree}"),
            "comparison_tree_sha": git(repo, "rev-parse", base + "^{tree}"),
            "review_diff_key": hashlib.sha256(immutable_review_diff(repo, base, head).encode()).hexdigest(),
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
    """Compressed files cannot stand in for a frozen bundle's packed object count."""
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
    with (pytest.raises(SourceTooLargeError, match=POPULATION),
          immutable.prepare_immutable_source(repo, identity, tmp_path / "prepared", bundle=bundle)):
        pytest.fail("oversized object population reached source admission")
    assert not (tmp_path / "prepared").exists()


# Author text at its bound parses: title and body in characters (four UTF-8 bytes each here), context in bytes.
# #1761: a body over 8 KiB, as GitHub accepts it, parses.
AT_BOUND = {"title": "\U0001f600" * 256, "body": "\U0001f600" * 65536, "context": "é" * 32768}
ENVELOPE_FAULTS: list[tuple[Callable[[dict[str, Any]], object], str]] = [
    (lambda v: v.update(schema_version=9), "immutable"), (lambda v: v.update(schema_version=1.0), "immutable"),
    (lambda v: v.update(unknown=True), "immutable"),
    (lambda v: v["provenance"].update(head_sha="a" * 40), "differ from captured original"),
    (lambda v: v["provenance"].update(repository="o/.."), "malformed"),
    (lambda v: v["materialization"].update(kind="synthetic"), "two-commit base"),
    # Text that is not well-formed Unicode, which no GitHub title holds, is refused within the bound.
    (lambda v: v["provenance"].update(title="\ud800"), r"\.provenance\.title$"),
    (lambda v: v["provenance"].update(title=AT_BOUND["title"] + "a"), r"at \$\.provenance\.title$"),
    (lambda v: v["provenance"].update(body=AT_BOUND["body"] + "a"), r"at \$\.provenance\.body$"),
    # One more byte stays within the code-point schema, so only the UTF-8 byte check refuses it.
    (lambda v: v["provenance"].update(context=AT_BOUND["context"] + "a"), "UTF-8 bound"),
]


async def test_immutable_envelope_rejects_unsupported_or_inconsistent_identity(
    tmp_path: Path, operator_policy: HostedReviewPolicy,
) -> None:
    """Version, unknown-field, author-text bounds and original/local disagreement fail at envelope parsing."""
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


def _object_fifo_fault(repo: Path, _tmp: Path, _fault: str) -> Prepared:
    value = immutable_envelope(repo)
    oid = value["materialization"]["head_sha"]
    (repo / ".git/objects" / oid[:2] / oid[2:]).unlink()
    os.mkfifo(repo / ".git/objects" / oid[:2] / oid[2:])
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
    if fault == "ref-symlink":
        refs = repo / ".git/refs/heads"
        refs.rename(tmp_path / "outside-refs")
        refs.symlink_to(tmp_path / "outside-refs", target_is_directory=True)
    else:
        (repo / ".git/refs/heads/feature").unlink()
        (repo / ".git/packed-refs").write_text(f"{value['materialization']['head_sha']} invalid refs/heads/feature\n")
    return repo, value, None


def _size_fault(repo: Path, _tmp: Path, _fault: str) -> Prepared:
    """33 linked copies of an 8 MiB compressible blob exceed the tree bound in one compressed Git object."""
    value = immutable_envelope(repo)
    write_and_stage(repo, "too-large.txt", "x" * (8 * 1024 * 1024 - 1) + "\n")
    for index in range(32):
        os.link(repo / "too-large.txt", repo / f"copy-{index}.txt")
        git(repo, "add", f"copy-{index}.txt")
    head = commit(repo, "capture an unsupported compressible text blob")
    value["provenance"]["head_sha"] = head
    # Source bounds precede expansion, including validation of the stale digest.
    value["materialization"].update(head_sha=head, head_tree_sha=git(repo, "rev-parse", head + "^{tree}"))
    return repo, value, None


def _in_place_fault(repo: Path, tmp_path: Path, _fault: str) -> Prepared:
    value = immutable_envelope(repo)
    return repo, value, _bundled(repo, tmp_path, value)


FAULTS: dict[str, tuple[Callable[[Path, Path, str], Prepared], type[Exception], str]] = {
    "authority": (lambda repo, _tmp, _fault: (repo, immutable_envelope(repo), None), ValueError,
                  "trusted_prepared_source=True"),
    "head": (_identity_fault, GitError, "checkout HEAD differs"),
    "base": (_identity_fault, GitError, "does not match the local merge base"),
    "tree": (_identity_fault, GitError, "tree identity mismatch"),
    "review-key": (_identity_fault, GitError, "review diff identity mismatch"),
    "in-place-checkout": (_in_place_fault, GitError, "must be the materialized head tree with an empty .git"),
    "object-fifo": (_object_fifo_fault, GitError, "bounded regular file"),
    "symlink-parent": (_symlink_parent_fault, GitError, "checkout differs from captured raw"),
    "ref-symlink": (_ref_fault, GitError, "HEAD reference is malformed"),
    "ref-packed-suffix": (_ref_fault, GitError, "HEAD reference is unavailable"),
    "source-total-size": (_size_fault, SourceTooLargeError, "files exceed the supported size"),
}
SHARED = {"authority", "head", "base", "tree", "review-key", "in-place-checkout"}


@pytest.mark.usefixtures("no_native_work")
async def test_immutable_invalid_evidence_fails_before_native_work(
    tmp_path: Path, operator_policy: HostedReviewPolicy,
) -> None:
    """Real object/checkout disagreement must refuse analysis, never become complete-empty."""
    shared = tmp_path / "source"
    seed_feature_branch(shared, base={"api.py": "VALUE = 1\n"}, feature={"api.py": "VALUE = 0\n"})
    for fault, (prepare, error, match) in FAULTS.items():
        # Identity faults leave the repository untouched; the others each corrupt a private copy.
        (tmp_path / fault).mkdir()
        repo = shared if fault in SHARED else tmp_path / fault / "source"
        if repo != shared:
            shutil.copytree(shared, repo, symlinks=True)
        source, value, bundle = prepare(repo, tmp_path / fault, fault)
        policy = replace(operator_policy, trusted_prepared_source=fault != "authority")
        tracemalloc.start()
        try:
            with pytest.raises(error, match=match) as raised:
                await run_committed_review(CommittedReviewRequest(
                    source, value["materialization"]["requested_base_sha"], hosted_policy=policy,
                    immutable_input=ImmutableReviewInput(value), immutable_bundle=bundle))
        finally:
            peak = tracemalloc.get_traced_memory()[1]
            tracemalloc.stop()
        assert error is not GitError or type(raised.value) is GitError, fault
        assert (peak < 16 * 1024 * 1024, policy.output_dir.exists()) == (True, False), fault
        # Authority admission precedes immutable source preparation.
        assert fault != "authority" or not policy.private_base.exists()


def _pack_extra_history(original: Path, bundle: Path, local: Materialization) -> None:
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
    """A correctly hashed two-ref bundle can still expose unintended history; a wrong digest names no bytes."""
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
        tree.mkdir()
        with pytest.raises(GitError, match=refusal):
            await run_committed_review(CommittedReviewRequest(
                tree, local["requested_base_sha"], hosted_policy=operator_policy, immutable_input=identity,
                immutable_bundle=bundle))
        assert not operator_policy.output_dir.exists()


async def _readiness(_self: PiBackend) -> None:
    return None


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
                           fake_gh: FakeGitHubClient) -> None:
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
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, operator_policy: HostedReviewPolicy, fake_gh: FakeGitHubClient,
    outcome: str,
) -> None:
    """Hostile Git configuration, hooks, filters and diff drivers stay inert; nothing reaches GitHub."""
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
    assert (attempts, fake_gh.records, marker.exists(), (repo / ".daydream").exists()) == ([], [], False, False)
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
    root_view: dict[str, Any] = read_document_view(json.loads(line)["evidence_jsonl"].encode("ascii"))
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
    materialize_immutable_source(identity, bundle, source)
    return identity, bundle, source


@pytest.mark.parametrize("mode", ["complete", "caller-change", "cancelled", "partial-fallback"])
async def test_bundle_review_reads_one_materialized_tree_and_records_the_run(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, operator_policy: HostedReviewPolicy, mode: str,
) -> None:
    """A decomposed bundle review runs in the materialized tree without writing it and streams its run record."""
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

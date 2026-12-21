"""Review state contracts: admission, claim revisions, fresh challenge, navigation, sealing, rendering, results."""

from __future__ import annotations

import copy
import hashlib
import os
import threading
from contextlib import asynccontextmanager
from typing import TYPE_CHECKING, Any, NoReturn, cast

import anyio
import pytest
from pydantic import ValidationError

from daydream import clock, first_message_context, review_engine, review_stage_inputs
from daydream.agent import Completed, Stopped
from daydream.backends import Backend, BackendCapabilities, create_backend
from daydream.backends.host_endpoint import McpHostEndpoint
from daydream.committed_review_model import AttemptRecord, HostNonBehavioralDecision
from daydream.evidence.lifecycle import finish_phase_for_stop, phase_scope
from daydream.evidence.models import DaydreamPhase, DaydreamRunFlow
from daydream.evidence.recorder import get_current_recorder
from daydream.findings import MAX_ARTIFACT_BYTES, committed_export_envelope_bytes, committed_finding_export_bytes
from daydream.git.models import TextSource
from daydream.git.snapshot import capture_source
from daydream.host_tool_state import MAX_REJECTION_BYTES
from daydream.host_tools import NATIVE_SUBMIT, HostToolBinding, HostToolEndpoint, HostToolRejected
from daydream.json_utils import canonical_json
from daydream.non_behavioral import detect_non_behavioral_targets, is_ast_equivalent
from daydream.prompt_budget import SanctionedInputUnavailable
from daydream.repo_config import RepoConfig
from daydream.review_budget import BudgetLedger, ReasonCode, StopRecord, reason_for_exception
from daydream.review_capacity import CapacityGate, SlotPriority
from daydream.review_engine import Review, unrecovered_challenge_attempt, unrecovered_discovery_attempt
from daydream.review_enrichment_models import BuiltChangeSummary, Scorer, SummaryFile
from daydream.review_enrichments import Enrichments, scored_confidence
from daydream.review_output import (
    build_review_summary,
    findings_line,
    render_committed_review,
    render_github_review_context,
)
from daydream.review_planning import plan_review, review_settings, seal
from daydream.review_profile import ResolvedProfile, build_default_profile
from daydream.review_result import (
    analyzed_subject,
    item_source_uids,
    render_review_warnings,
    review_warnings,
    stamp_item_uids,
    validate_terminal_result,
)
from daydream.review_scheduler import ReviewChange, ReviewPlan, Schedule, Window
from daydream.review_stage_inputs import StageInputs
from daydream.review_system1_hooks import System1Hooks
from daydream.run_spec import ModelChoice, ModelPolicy
from daydream.system1_triage import FastPath
from daydream.workspace import WorkContext
from tests.harness.fake_clock import FakeClock
from tests.harness.git_helpers import commit, git, init_repo, seed_feature_branch, write_and_stage
from tests.harness.review_result import terminal_result
from tests.harness.trajectory import make_recorder, observe_text_and_result, read_trajectory

if TYPE_CHECKING:
    from collections.abc import AsyncIterator, Callable
    from contextlib import AbstractAsyncContextManager
    from pathlib import Path

    from daydream.committed_review_model import Claim, Settings, Side
    from daydream.first_message_context import Navigator
    from daydream.git.snapshot import IsolatedRepo
    from daydream.review_planning import ReviewProgram
    from daydream.review_result import TerminalResult

BASE: dict[str, str | bytes] = {"api.py": "VALUE = 1\nOTHER = 1\n", "caller.py": "TOTAL = 10 / 1\n",
                                "logo.bin": b"\x00\xff\x02"}
FEATURE: dict[str, str | bytes] = {"api.py": "VALUE = 0\nOTHER = 1\n", "caller.py": "TOTAL = 10 / 0\n",
                                   "logo.bin": b"\x00\xfe\x02"}


@pytest.fixture(autouse=True)
def _clock(monkeypatch: pytest.MonkeyPatch) -> FakeClock:
    return FakeClock(monotonic_value=100.0).install(monkeypatch)


def _make_review(tmp_path: Path, base: dict[str, str | bytes] | None = None,
                 feature: dict[str, str | bytes] | None = None,
                 *, historical: dict[str, str] | None = None, files: list[str] | None = None) -> Review:
    repo = tmp_path / "subject"
    seed_feature_branch(repo, base=base or BASE, feature=feature or FEATURE)
    base_sha, head = git(repo, "rev-parse", "main"), git(repo, "rev-parse", "HEAD")
    captured = capture_source(repo, tmp_path / "captured", base_sha=base_sha, head_sha=head, local=False, exclude=[])
    diff_path = tmp_path / "diff.patch"
    diff_path.write_text(captured.diff)
    inputs = StageInputs.capture(diff_path, captured.files if files is None else files, captured)
    subject = analyzed_subject("committed", head, base_sha, hashlib.sha256(captured.diff.encode()).hexdigest())
    return Review(inputs, "run", subject, root=captured.root, historical=historical)


@pytest.fixture
def review(tmp_path: Path) -> Review:
    return _make_review(tmp_path)


def _source(review: Review, file: str, side: str = "new") -> str:
    return next(o.source_id for o in review.targets[file].source_options if o.side == side)


def _claim(review: Review, *, uid: str = "", revision: int = 0, file: str = "api.py", title: str = "Zero divides",
           **payload: object) -> dict[str, Any]:
    cited = _source(review, file if file in review.targets else "api.py")
    return {"uid": uid, "revision": revision, "title": title, "payload": {
        "claim": "VALUE becomes zero.", "trigger": "The caller divides by VALUE.", "consequence": "Requests fail.",
        "grounds": "The change sets zero.", "file": file, "line": 1, "severity": "medium",
        "evidence_refs": [{"source_id": cited, "basis": "supplied_diff", "source_range": None}], **payload}}


def _reviewed(*targets: str, **fields: object) -> list[dict[str, Any]]:
    return [{"target_id": t, "status": "reviewed", "reason": "Inspected.", "evidence_refs": [], **fields}
            for t in targets]


def _verdict(claim: dict[str, Any] | Claim, verdict: str = "confirmed", duplicate_of: str | None = None,
             **fields: object) -> dict[str, Any]:
    uid, revision = (claim["uid"], claim["revision"]) if isinstance(claim, dict) else (claim.uid, claim.revision)
    return {"uid": uid, "revision": revision, "verdict": verdict, "duplicate_of": duplicate_of,
            "grounds": "Checked the caller.", "evidence_refs": [], **fields}


@asynccontextmanager
async def _attempt(review: Review, kind: str, targets: tuple[str, ...] = (), claims: dict[str, int] | None = None,
                   *, incremental: bool = False, limit: int = 40) -> AsyncIterator[HostToolBinding]:
    """Plan and open one attempt on its own ledger, inside one native attempt; close it afterwards."""
    (attempt_id,) = review.plan(kind, [targets], [claims or {}])  # type: ignore[arg-type]
    budget = BudgetLedger("test", deadline=clock.monotonic() + 60, limit=limit)
    binding, _ = review.open(attempt_id, budget=budget, reserves=None, incremental=incremental)
    async with binding.attempt(HostToolEndpoint):
        yield binding
    review.close(attempt_id)
    review.finish(attempt_id, None, settled=True, allocation=limit)


def _submit(binding: HostToolBinding, value: dict[str, Any]) -> dict[str, Any]:
    call_id = f"call-{binding.calls}"
    binding.admit(call_id, "structured_output", value, terminal=True)
    return binding.submit(call_id, value)


def _tool(binding: HostToolBinding, name: str, arguments: dict[str, Any]) -> dict[str, Any]:
    call_id = f"call-{binding.calls}"
    binding.admit(call_id, name, arguments)
    return binding.call(call_id, name, arguments)


def _query(**selector: str | None) -> dict[str, Any]:
    return {"target_id": None, "path": None, "historical_context": None, "cursor": None, **selector}


async def _discover(review: Review, *claims: dict[str, Any]) -> list[str]:
    async with _attempt(review, "discovery", ("api.py", "caller.py")) as binding:
        accepted = _submit(binding, {"targets": _reviewed("api.py", "caller.py"), "claims": list(claims)})
    return [claim["uid"] for claim in accepted["admitted"]["claims"]]


async def _challenge(review: Review, verdicts: list[dict[str, Any]],
                     claims: list[dict[str, Any]] | None = None) -> dict[str, Any]:
    held = {verdict["uid"]: verdict["revision"] for verdict in verdicts}
    async with _attempt(review, "challenge", claims=held) as binding:
        return _submit(binding, {"verdicts": verdicts, "claims": claims or []})


async def test_one_invalid_item_refuses_the_whole_batch_and_decisions_are_final(review: Review) -> None:
    """Every distinct violation is named, nothing installs, and an installed decision cannot be redecided."""
    assert (review.decisions["logo.bin"].status, review.undecided()) == ("host_binary", ["api.py", "caller.py"])
    async with _attempt(review, "discovery", ("api.py", "caller.py")) as binding:
        foreign = {"source_id": _source(review, "caller.py"), "basis": "supplied_diff", "source_range": None}
        wide = {"source_id": _source(review, "api.py"), "basis": "supplied_diff",
                "source_range": {"start": 1, "end": 9}}
        bad = {"targets": [*_reviewed("api.py"), *_reviewed("logo.bin"),
                           *_reviewed("caller.py", evidence_refs=[foreign, wide]),
                           {"target_id": "caller.py", "status": "not_reviewed", "reason": "   ", "evidence_refs": []}],
               "claims": [_claim(review, file="unchanged.py"), _claim(review, line=7),
                          _claim(review, revision=3), _claim(review, grounds="   "),
                          _claim(review, evidence_refs=[{"path": "../escape; touch pwned", "side": "new",
                                                         "source_range": {"start": 1, "end": 1},
                                                         "basis": "source_inspection"}]),
                          _claim(review, evidence_refs=[{"path": "api.py", "side": "old",
                                                         "source_range": {"start": 1, "end": 5},
                                                         "basis": "source_inspection"}])]}
        with pytest.raises(HostToolRejected) as refused:
            _submit(binding, bad)
        message = str(refused.value)
        for expected in ("decide only this assignment's targets", "outside this target's assigned sources",
                         "choose a file from the changed-target inventory", "inside a cited source_range",
                         'a new claim uses uid="" and revision=0', "path must stay inside the repository",
                         "source_range allowed 1..2", "explain unfinished work",
                         "retain concrete supporting grounds"):
            assert expected in message
        assert (review.undecided(), review.claims, (review.root / "pwned").exists()) == (
            ["api.py", "caller.py"], {}, False)
        # Rejection reopens authority: a corrected batch installs as a whole; clean reviewed targets allow reason="".
        accepted = _submit(binding, {"targets": [
            {"target_id": "api.py", "status": "reviewed", "reason": "", "evidence_refs": []},
            {"target_id": "caller.py", "status": "not_reviewed", "reason": "Out of time.", "evidence_refs": []}],
            "claims": [_claim(review)]})
    assert (accepted["admitted"], accepted["progress"]) == (
        {"decisions": 2, "claims": [{"uid": "run:claim:1", "revision": 1}]},
        {"decided": 2, "total": 2, "next_undecided": [], "pending_challenge": 1})
    claim = review.claims["run:claim:1"]
    assert (claim.item_uid, claim.id, claim.disposition, claim.attempt_id, review.decisions["caller.py"].status,
            review.decisions["api.py"].model_dump()["reason"]) == (
        "run:item:1", 1, "unresolved", "attempt:1", "not_reviewed", "")
    # An empty reviewed citation records the target's own sources; a planned target is decided once.
    assert review.decisions["api.py"].model_dump()["evidence_refs"] == [
        option.model_dump() for option in review.targets["api.py"].source_options]
    with pytest.raises(ValueError, match="undecided targets"):
        review.plan("follow_up", [["api.py"]])
    # A retained claim cannot be restated as new; an unplanned revision is refused.
    async with _attempt(review, "challenge", claims={"run:claim:1": 1}) as binding:
        with pytest.raises(HostToolRejected) as restated:
            _submit(binding, {"verdicts": [], "claims": [_claim(review), _claim(review, uid="run:claim:9",
                                                                                 revision=1)]})
        with pytest.raises(HostToolRejected, match="already states exactly this claim"):
            _submit(binding, {"verdicts": [], "claims": [_claim(review, claim="Twin."), _claim(review, claim="Twin.")]})
    assert all(text in str(restated.value) for text in ("already states exactly", "revise a claim assigned"))


async def test_incremental_admission_survives_a_later_refused_batch(review: Review) -> None:
    """Progressive review_admit installs each valid batch; a later refusal leaves earlier admissions in place."""
    async with _attempt(review, "discovery", ("api.py", "caller.py"), incremental=True) as binding:
        first = _tool(binding, "review_admit", {"targets": _reviewed("api.py"), "claims": [_claim(review)]})
        assert (first["final"], first["progress"]["next_undecided"]) == (False, ["caller.py"])
        with pytest.raises(HostToolRejected, match="already decided"):
            _tool(binding, "review_admit", {"targets": _reviewed("api.py", "caller.py"), "claims": []})
        # What the earlier tries installed is what a retry's first message reports.
        assert (review.undecided(), list(review.claims), review.admitted("attempt:1")["undecided_targets"]) == (
            ["caller.py"], ["run:claim:1"], ["caller.py"])
        final = _submit(binding, {"targets": _reviewed("caller.py"), "claims": []})
    assert (final["final"], review.undecided()) == (True, [])


async def test_semantic_revision_resets_challenge_and_only_a_fresh_context_settles_it(review: Review) -> None:
    """A title edit keeps the revision; a semantic edit needs another context."""
    (uid,) = await _discover(review, _claim(review))
    claim = review.claims[uid]
    # A challenge revising the claim's grounds judged revision 1; the new revision is pending again.
    revised = _claim(review, uid=uid, revision=1, grounds="The caller divides on every request.")
    accepted = await _challenge(review, [_verdict(claim)], [revised])
    claim = review.claims[uid]
    assert (accepted["admitted"]["claims"], claim.revision, claim.disposition, claim.revised_by) == (
        [{"uid": uid, "revision": 2}], 2, "unresolved", "attempt:2")
    # The revising context cannot judge its own revision: it holds only revision 1.
    with pytest.raises(ValueError, match="pending revisions"):
        review.plan("challenge", claims=[{uid: 1}])
    accepted = await _challenge(review, [_verdict(claim)], [_claim(review, uid=uid, revision=2, title="Renamed",
                                                                   grounds="The caller divides on every request.")])
    claim = review.claims[uid]
    assert (accepted["admitted"]["claims"], claim.revision, claim.title, claim.disposition, claim.judged_fresh(),
            [f.uid for f in review.findings()]) == ([], 2, "Renamed", "confirmed", True, [uid])
    # Severity normalization to the calibrated level keeps a confirmed revision; any other severity resets it.
    (second,) = await _discover_more(review, _claim(review, file="caller.py", title="Caller fails"))
    review.calibrated[(second, 1)] = "high"
    await _challenge(review, [_verdict(review.claims[second])], [_claim(
        review, uid=second, revision=1, file="caller.py", title="Caller fails", severity="high")])
    assert (review.claims[second].revision, review.claims[second].disposition,
            review.claims[second].payload.severity) == (1, "confirmed", "high")


async def _discover_more(review: Review, *claims: dict[str, Any]) -> list[str]:
    """A cross-assignment over no targets proposing *claims*, after every target is decided."""
    async with _attempt(review, "cross_assignment") as binding:
        accepted = _submit(binding, {"targets": [], "claims": list(claims)})
    return [claim["uid"] for claim in accepted["admitted"]["claims"]]


async def test_duplicate_verdicts_name_another_retained_claim_without_cycles(review: Review) -> None:
    first, second = await _discover(review, _claim(review), _claim(review, file="caller.py", title="Same defect"))
    one, two = review.claims[first], review.claims[second]
    async with _attempt(review, "challenge", claims={first: 1, second: 1}) as binding:
        with pytest.raises(HostToolRejected) as refused:
            _submit(binding, {"claims": [], "verdicts": [
                _verdict(one, "duplicate"), _verdict(two, "confirmed", duplicate_of=first)]})
        assert "name the retained claim a duplicate restates, and only then" in str(refused.value)
        for target in (second, "run:claim:404"):
            with pytest.raises(HostToolRejected, match="name another retained claim"):
                _submit(binding, {"claims": [], "verdicts": [_verdict(two, "duplicate", duplicate_of=target)]})
    async with _attempt(review, "challenge", claims={first: 1, second: 1}) as binding:
        with pytest.raises(HostToolRejected, match="name another retained claim"):
            _submit(binding, {"claims": [], "verdicts": [_verdict(one, "duplicate", duplicate_of=second),
                                                         _verdict(two, "duplicate", duplicate_of=first)]})
        with pytest.raises(HostToolRejected, match="at its current revision at most once"):
            _submit(binding, {"claims": [], "verdicts": [_verdict(two), _verdict(two, "rejected"),
                                                         {**_verdict(one), "revision": 2}]})
        with pytest.raises(HostToolRejected, match="retain substantive counterevidence"):
            _submit(binding, {"claims": [], "verdicts": [_verdict(two, grounds=" ")]})
        _submit(binding, {"claims": [], "verdicts": [_verdict(two, "duplicate", duplicate_of=first)]})
    assert (review.claims[second].disposition, [c.uid for c in review.pending()]) == ("duplicate", [first])
    # The claim a duplicate restates cannot in turn be called a duplicate of it.
    with pytest.raises(HostToolRejected, match="not itself its duplicate"):
        await _challenge(review, [_verdict(one, "duplicate", duplicate_of=second)])
    assert review.findings() == []


async def _assert_plain_binding_validation_error_fails_closed() -> None:
    """McpHostEndpoint._serve() fails closed on off-loop validate() errors without invoking accept()."""
    boom, accepted = RuntimeError("storage check crashed"), 0

    def fail_validate() -> None:
        raise boom

    def record_accept(value: dict[str, Any]) -> dict[str, Any]:
        nonlocal accepted
        accepted += 1
        return value

    plain = HostToolBinding(deadline=200.0, accept=record_accept, validate=fail_validate)
    plain.configure_schema({"type": "object", "properties": {}, "additionalProperties": False})
    async with plain.attempt(lambda b: McpHostEndpoint(b, native_owner="Pi")) as endpoint:
        failed, _ = await endpoint.admitted(
            NATIVE_SUBMIT, lambda: endpoint.call("p1", NATIVE_SUBMIT, {}, terminal=True))
    assert (failed, accepted, plain.authority_open, plain.validated, plain.validation_error) == (
        True, 0, False, False, None)
    assert plain.fatal_error is not None
    assert (plain.fatal_error.code, plain.fatal_error.__cause__ is boom) == ("callback_failed", True)


def _assert_diff_integrity_failure_modes(tmp_path: Path) -> None:
    """Canonical diff revalidation catches same-size restored-mtime edits, appends, symlinks, and deletion."""
    fresh = _make_review(tmp_path / "diff_cases")
    fresh_diff, original_text = fresh.inputs.canonical.path, fresh.inputs.text
    info = fresh_diff.stat()
    tampered = original_text.replace("VALUE = 0", "VALUE = 9", 1)
    assert len(tampered.encode()) == len(original_text.encode())
    fresh_diff.write_text(tampered)
    os.utime(fresh_diff, ns=(info.st_atime_ns, info.st_mtime_ns))
    with pytest.raises(SanctionedInputUnavailable, match="changed after capture"):
        fresh.inputs.revalidate()
    fresh_diff.write_text(original_text + "# edited\n")
    with pytest.raises(SanctionedInputUnavailable, match="changed after capture"):
        fresh.inputs.revalidate()
    other = tmp_path / "other.patch"
    other.write_text(original_text)
    fresh_diff.unlink()
    fresh_diff.symlink_to(other)
    with pytest.raises(SanctionedInputUnavailable, match="must be a regular file"):
        fresh.inputs.revalidate()
    fresh_diff.unlink()
    with pytest.raises(SanctionedInputUnavailable, match="is unavailable"):
        fresh.inputs.revalidate()


async def test_capacity_authority_and_input_integrity_end_admission(
    review: Review, tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Byte capacities refuse correctably; closed authority and changed captured input end the invocation."""
    monkeypatch.setattr(review_engine, "SUBMISSION_MAX_BYTES", 256)
    async with _attempt(review, "discovery", ("api.py",)) as binding:
        with pytest.raises(HostToolRejected, match="256"):
            _submit(binding, {"targets": _reviewed("api.py"), "claims": [_claim(review)]})
        monkeypatch.setattr(review_engine, "SUBMISSION_MAX_BYTES", 128 * 1024)
        monkeypatch.setattr(review_engine, "CLAIMS_MAX_BYTES", 64)
        with pytest.raises(HostToolRejected, match="shared byte capacity") as cap_err:
            _submit(binding, {"targets": _reviewed("api.py"), "claims": [_claim(review)]})
        assert (cap_err.value.code, len(str(cap_err.value).encode()) < MAX_REJECTION_BYTES,
                str(cap_err.value).endswith("never drop a finding to mark a target reviewed)")) == (
            "claims_capacity_exceeded", True, True)
        monkeypatch.setattr(review_engine, "CLAIMS_MAX_BYTES", MAX_ARTIFACT_BYTES)
        attempt_id = "attempt:1"
    assert (review.owners, review.undecided()) == ({}, ["api.py", "caller.py"])
    with pytest.raises(ValueError, match="already opened"):
        review.open(attempt_id, budget=BudgetLedger("test", deadline=200.0), reserves=None, incremental=False)
    loop_thread, revalidate_threads, real_revalidate = threading.get_ident(), list[int](), StageInputs.revalidate

    def spy_revalidate(self: StageInputs) -> None:
        revalidate_threads.append(threading.get_ident())
        real_revalidate(self)

    monkeypatch.setattr(StageInputs, "revalidate", spy_revalidate)
    (follow_up,) = review.plan("follow_up", [["api.py"]])
    binding, _ = review.open(follow_up, budget=BudgetLedger("test", deadline=200.0, limit=10), reserves=None,
                             incremental=False)
    async with binding.attempt(lambda b: McpHostEndpoint(b, native_owner="Pi")) as endpoint:
        failed_lookup, _ = await endpoint.admitted(
            "review_source", lambda: endpoint.call("c0", "review_source", _query(target_id="api.py"), terminal=False))
        assert (failed_lookup, revalidate_threads) == (False, [])
        (review.root / "api.py").write_text("VALUE = 2\n")
        failed, blocks = await endpoint.admitted(
            NATIVE_SUBMIT, lambda: endpoint.call("c1", NATIVE_SUBMIT, {"targets": _reviewed("api.py"), "claims": []},
                                                 terminal=True))
    review.close(follow_up)
    assert (failed, len(revalidate_threads), revalidate_threads[0] != loop_thread) == (True, 1, True)
    assert (binding.authority_open, binding.validated, binding.validation_error, review.undecided()) == (
        False, False, None, ["api.py", "caller.py"])
    assert binding.fatal_error is not None
    assert (binding.fatal_error.code, isinstance(binding.fatal_error.__cause__, SanctionedInputUnavailable)) == (
        "input_unavailable", True)
    assert "Captured review input is unavailable" in blocks[0]
    await _assert_plain_binding_validation_error_fails_closed()
    _assert_diff_integrity_failure_modes(tmp_path)


async def _assert_capacity_exceeded_guidance(
    review: Review, u1: str, u2: str, oversized: dict[str, Any], used_two: int,
) -> None:
    async with _attempt(review, "cross_assignment") as binding:
        with pytest.raises(HostToolRejected) as cross_err:
            _submit(binding, {"targets": [], "claims": [oversized]})
    cross_msg = str(cross_err.value)
    assert (cross_err.value.code, len(cross_msg.encode()) < MAX_REJECTION_BYTES,
            cross_msg.endswith("never drop a finding to mark a target reviewed)")) == (
        "claims_capacity_exceeded", True, True)
    assert all(tok in cross_msg for tok in (
        f"used={used_two}", f"limit={used_two}", "remaining=0", "over_by=", "claims[0]",
        "shorten optional prose", "not_reviewed", "never drop a finding"))
    async with _attempt(review, "challenge", claims={u1: 1, u2: 1}) as binding:
        with pytest.raises(HostToolRejected) as chal_err:
            _submit(binding, {"verdicts": [_verdict(review.claims[u1])], "claims": [oversized]})
        assert (chal_err.value.code, str(chal_err.value).endswith("submit verdicts with claims=[]")) == (
            "claims_capacity_exceeded", True)
        with pytest.raises(HostToolRejected) as rev_err:
            _submit(binding, {"verdicts": [], "claims": [{
                **_claim(review, uid=u2, revision=1, file="caller.py", claim="Longer revision " + "d" * 700),
            }]})
        assert (rev_err.value.code, f"offending={u2}" in str(rev_err.value), "over_by=" in str(rev_err.value)) == (
            "claims_capacity_exceeded", True, True)
        _submit(binding, {
            "verdicts": [_verdict(review.claims[u1], "confirmed")],
            "claims": [_claim(review, uid=u2, revision=1, file="caller.py", claim="Short.")],
        })
        assert (review.claims[u1].disposition, review.claims[u2].revision) == ("confirmed", 2)


async def test_active_claims_export_capacity_allows_verdicts_and_reclaims_rejected_or_duplicate(
    review: Review, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Export-exact capacity counts active claims without verdicts, rejects over-cap additions with kind guidance,
    keeps verdict-only/non-growing batches unblocked, and reclaims rejected/duplicate capacity."""
    uid_host = (await _discover(review, _claim(review, claim="Host rejected claim.")))[0]
    assert review.host_reject_claim(uid_host, FastPath("skip", 0.9, 0.1, 0.5)) is True

    # Measure exact envelope + one claim, then set CLAIMS_MAX_BYTES to fit exactly two such claims.
    env_bytes = committed_export_envelope_bytes(
        review.run_id, review.subject, immutable_input=None, include_rule_id=False)
    async with _attempt(review, "cross_assignment") as binding:
        accepted = _submit(binding, {"targets": [], "claims": [_claim(review, claim="First active " + "a" * 300)]})
    u1 = accepted["admitted"]["claims"][0]["uid"]
    c1_bytes = committed_finding_export_bytes(review.claims[u1], include_rule_id=False)
    sample_2 = _claim(review, file="caller.py", claim="Second active " + "b" * 300)
    async with _attempt(review, "cross_assignment") as binding:
        a2 = _submit(binding, {"targets": [], "claims": [sample_2]})
    u2 = a2["admitted"]["claims"][0]["uid"]
    c2_bytes = committed_finding_export_bytes(review.claims[u2], include_rule_id=False)
    used_two = env_bytes + 6 + c1_bytes + c2_bytes  # 2 active claims -> +6 array framing
    monkeypatch.setattr(review_engine, "CLAIMS_MAX_BYTES", used_two)
    await _assert_capacity_exceeded_guidance(
        review, u1, u2, _claim(review, file="caller.py", claim="Too big " + "c" * 400), used_two)

    # Verdicts with large grounds/evidence_refs (claims=[]) succeed even at exact cap,
    # and rejected/duplicate verdicts immediately free active export capacity for new claims.
    short_bytes = committed_finding_export_bytes(review.claims[u2], include_rule_id=False)
    monkeypatch.setattr(review_engine, "CLAIMS_MAX_BYTES", env_bytes + 6 + c1_bytes + short_bytes)
    await _challenge(review, [_verdict(review.claims[u2], "rejected", grounds="Counterevidence " + "x" * 1000)])
    assert review.claims[u2].disposition == "rejected"
    async with _attempt(review, "cross_assignment") as binding:
        a3 = _submit(binding, {"targets": [], "claims": [_claim(review, file="caller.py", claim="Fit.")]})
    u3 = a3["admitted"]["claims"][0]["uid"]
    await _challenge(review, [_verdict(review.claims[u3], "confirmed")])
    review.mark_confirmed_duplicate(u3, duplicate_of=u1, grounds="Same root cause.")
    assert review.claims[u3].disposition == "duplicate"
    monkeypatch.setattr(review_engine, "CLAIMS_MAX_BYTES", MAX_ARTIFACT_BYTES)
    async with _attempt(review, "cross_assignment") as binding:
        a4 = _submit(binding, {"targets": [], "claims": [_claim(review, file="caller.py", claim="Freed " + "k" * 200)]})
    u4 = a4["admitted"]["claims"][0]["uid"]
    u4_bytes = committed_finding_export_bytes(review.claims[u4], include_rule_id=False)
    monkeypatch.setattr(review_engine, "CLAIMS_MAX_BYTES", env_bytes + 6 + c1_bytes + u4_bytes)
    u4_copy = _claim(review, uid=u4, revision=review.claims[u4].revision, file="caller.py",
                     claim="Freed " + "k" * 200)
    async with _attempt(review, "challenge", claims={u4: 1}) as cb:
        with pytest.raises(HostToolRejected) as same_batch_err:
            _submit(cb, {
                "verdicts": [_verdict(review.claims[u4], "rejected")],
                "claims": [u4_copy, _claim(review, file="caller.py", claim="Fits."),
                           _claim(review, file="caller.py", claim="Overflows " + "z" * 400)],
            })
        assert (same_batch_err.value.code, "offending=claims[2]" in str(same_batch_err.value)) == (
            "claims_capacity_exceeded", True)
    assert len(canonical_json(review.claims[u1].model_dump()).encode()) > c1_bytes  # verdicts excluded from export cap


async def _assert_follow_up_recovery(tmp_path: Path) -> None:
    recovered2 = _make_review(tmp_path / "recovered2")
    (aid_1b,) = recovered2.plan("discovery", [("api.py", "caller.py")])
    recovered2.close(aid_1b)
    recovered2.finish(aid_1b, None, settled=False, allocation=10)
    (aid_2,) = recovered2.plan("follow_up", [("api.py", "caller.py")])
    budget = BudgetLedger("test", deadline=clock.monotonic() + 60, limit=10)
    binding2, _ = recovered2.open(aid_2, budget=budget, reserves=None, incremental=True)
    async with binding2.attempt(HostToolEndpoint):
        _tool(binding2, "review_admit", {"targets": _reviewed("api.py"), "claims": []})
        _submit(binding2, {"targets": _reviewed("caller.py"), "claims": []})
    recovered2.close(aid_2)
    recovered2.finish(aid_2, None, settled=True, allocation=10)
    assert (unrecovered_discovery_attempt(recovered2), recovered2.unfinished()) == (False, False)
    sealed_ok = seal(recovered2, {}, projection_valid=True, requested=frozenset(), immutable_input=None)
    assert (sealed_ok.terminal_result.analysis_state, sealed_ok.terminal_result.phases["discovery"].status) == (
        "complete", "complete")


async def test_unrecovered_discovery_attempt_seals_incomplete_and_preserves_recovery(tmp_path: Path) -> None:
    """An incremental discovery attempt that admits all targets then fails stays incomplete; follow-up recovers."""
    # Case 1: incremental discovery decides all reviewable targets via review_admit, then stops before acceptance.
    rev = _make_review(tmp_path / "unrecovered")
    async with _attempt(rev, "discovery", ("api.py", "caller.py"), incremental=True) as binding:
        _tool(binding, "review_admit", {"targets": _reviewed("api.py", "caller.py"), "claims": [_claim(rev)]})
    # Simulate attempt stopping with stop!=None and/or accepted=False before structured_output.
    rev.log[-1] = rev.log[-1].model_copy(
        update={"accepted": True, "stop": _stop(ReasonCode.HOST_WALL_BUDGET_EXHAUSTION)})
    assert unrecovered_discovery_attempt(rev) is True
    rev.log[-1] = rev.log[-1].model_copy(update={"accepted": False, "stop": None})
    assert unrecovered_discovery_attempt(rev) is True
    rev.log[-1] = rev.log[-1].model_copy(update={"stop": _stop(ReasonCode.HOST_WALL_BUDGET_EXHAUSTION)})
    assert (unrecovered_discovery_attempt(rev), rev.unfinished()) == (True, True)
    # Challenge still settles the admitted claim, yet discovery and overall sealing stay incomplete.
    await _challenge(rev, [_verdict(rev.claims["run:claim:1"])])
    sealed = seal(rev, {}, projection_valid=True, requested=frozenset(), immutable_input=None)
    assert (sealed.terminal_result.analysis_state, sealed.terminal_result.phases["discovery"].status,
            len(sealed.findings)) == ("incomplete", "incomplete", 1)

    # Case 2: normal follow-up / escalated recovery transfers ownership of targets -> seals complete;
    # host TargetDecision variants (host_binary / not_reviewed with attempt_id=None) never raise AttributeError.
    recovered = _make_review(tmp_path / "recovered")
    (aid_1,) = recovered.plan("discovery", [("api.py", "caller.py")])
    recovered.close(aid_1)
    recovered.finish(aid_1, None, settled=False, allocation=10)
    # Also ensure an attempt listing a host-decided target (HostBinaryDecision has no attempt_id) is evaluated first.
    recovered.log[-1] = recovered.log[-1].model_copy(update={"targets": ["logo.bin", "api.py", "caller.py"]})
    assert unrecovered_discovery_attempt(recovered) is False
    # Case 3: unrecovered follow_up attempt that admits remaining targets then stops unaccepted seals incomplete.
    (aid_bad_fu,) = recovered.plan("follow_up", [("api.py", "caller.py")])
    b_fu, _ = recovered.open(aid_bad_fu, budget=BudgetLedger("fu", deadline=clock.monotonic() + 60, limit=10),
                             reserves=None, incremental=True)
    async with b_fu.attempt(HostToolEndpoint):
        _tool(b_fu, "review_admit", {"targets": _reviewed("api.py", "caller.py"), "claims": []})
    recovered.close(aid_bad_fu)
    recovered.finish(aid_bad_fu, _stop(ReasonCode.HOST_WALL_BUDGET_EXHAUSTION), settled=False, allocation=10)
    assert (unrecovered_discovery_attempt(recovered), recovered.unfinished()) == (True, True)
    sealed_fu = seal(recovered, {}, projection_valid=True, requested=frozenset(), immutable_input=None)
    assert (sealed_fu.terminal_result.analysis_state, sealed_fu.terminal_result.phases["discovery"].status) == (
        "incomplete", "incomplete")
    await _assert_follow_up_recovery(tmp_path)


async def _assert_incremental_challenge_recovery(tmp_path: Path) -> None:
    rec = _make_review(tmp_path / "chal-rec")
    ruids = await _discover(rec, _claim(rec, claim="First"), _claim(rec, file="caller.py", claim="Second"))
    (rcid_1,) = rec.plan("challenge", claims=[dict.fromkeys(ruids, 1)])
    rb1, _ = rec.open(rcid_1, budget=BudgetLedger("c1", deadline=clock.monotonic() + 60, limit=10),
                      reserves=None, incremental=True)
    async with rb1.attempt(HostToolEndpoint):
        _tool(rb1, "review_admit", {"verdicts": [_verdict(rec.claims[ruids[0]])], "claims": []})
    rec.close(rcid_1)
    rec.finish(rcid_1, _stop(ReasonCode.HOST_WALL_BUDGET_EXHAUSTION), settled=False, allocation=10)
    (rcid_2,) = rec.plan("challenge", claims=[{ruids[1]: 1}])
    rb2, _ = rec.open(rcid_2, budget=BudgetLedger("c2", deadline=clock.monotonic() + 60, limit=10),
                      reserves=None, incremental=True)
    async with rb2.attempt(HostToolEndpoint):
        _tool(rb2, "review_admit", {"verdicts": [_verdict(rec.claims[ruids[1]])], "claims": []})
        _submit(rb2, {"verdicts": [], "claims": []})
    rec.close(rcid_2)
    rec.finish(rcid_2, None, settled=True, allocation=10)
    assert (unrecovered_challenge_attempt(rec), rec.unfinished()) == (False, False)
    sealed_good = seal(rec, {}, projection_valid=True, requested=frozenset(), immutable_input=None)
    assert (sealed_good.terminal_result.analysis_state, sealed_good.terminal_result.phases["challenge"].status) == (
        "complete", "complete")


async def test_unrecovered_challenge_attempt_seals_incomplete_and_preserves_recovery(tmp_path: Path) -> None:
    """An incremental challenge that admits all verdicts then stops unaccepted seals incomplete; retry recovers."""
    rev = _make_review(tmp_path / "chal-unrec")
    uids = await _discover(rev, _claim(rev, claim="First"), _claim(rev, file="caller.py", claim="Second"))
    (cid_1,) = rev.plan("challenge", claims=[dict.fromkeys(uids, 1)])
    b1, _ = rev.open(cid_1, budget=BudgetLedger("c1", deadline=clock.monotonic() + 60, limit=10),
                     reserves=None, incremental=True)
    async with b1.attempt(HostToolEndpoint):
        _tool(b1, "review_admit", {"verdicts": [_verdict(rev.claims[u]) for u in uids], "claims": []})
    rev.close(cid_1)
    rev.finish(cid_1, _stop(ReasonCode.HOST_WALL_BUDGET_EXHAUSTION), settled=True, allocation=10)
    assert (unrecovered_challenge_attempt(rev), rev.unfinished()) == (True, True)
    sealed_bad = seal(rev, {}, projection_valid=True, requested=frozenset(), immutable_input=None)
    assert (sealed_bad.terminal_result.analysis_state, sealed_bad.terminal_result.phases["challenge"].status,
            sealed_bad.terminal_result.reason_codes,
            sealed_bad.terminal_result.cause.code if sealed_bad.terminal_result.cause else None) == (
        "incomplete", "incomplete", [ReasonCode.HOST_WALL_BUDGET_EXHAUSTION],
        ReasonCode.HOST_WALL_BUDGET_EXHAUSTION)

    await _assert_incremental_challenge_recovery(tmp_path)

    unres = _make_review(tmp_path / "chal-unres")
    (u_id,) = await _discover(unres, _claim(unres, claim="Host rejects later"))
    (ucid,) = unres.plan("challenge", claims=[{u_id: 1}])
    ub, _ = unres.open(ucid, budget=BudgetLedger("cu", deadline=clock.monotonic() + 60, limit=10),
                       reserves=None, incremental=True)
    async with ub.attempt(HostToolEndpoint):
        _tool(ub, "review_admit", {"verdicts": [_verdict(unres.claims[u_id], "unresolved")], "claims": []})
    unres.close(ucid)
    unres.finish(ucid, _stop(ReasonCode.HOST_WALL_BUDGET_EXHAUSTION), settled=False, allocation=10)
    assert unres.host_reject_claim(u_id, FastPath("skip", 0.9, 0.1, 0.5)) is True
    assert (unrecovered_challenge_attempt(unres), unres.unfinished()) == (False, False)
    sealed_u = seal(unres, {}, projection_valid=True, requested=frozenset(), immutable_input=None)
    assert (sealed_u.terminal_result.analysis_state, sealed_u.terminal_result.phases["challenge"].status) == (
        "complete", "complete")


async def test_unrecovered_cross_assignment_attempt_makes_review_unfinished(tmp_path: Path) -> None:
    """An unaccepted or stopped cross_assignment attempt marks unfinished, even beside a clean attempt."""
    rev = _make_review(tmp_path / "cross-unrec")
    await _discover(rev)
    (xa_bad,) = rev.plan("cross_assignment")
    rev.close(xa_bad)
    rev.finish(xa_bad, _stop(ReasonCode.HOST_WALL_BUDGET_EXHAUSTION), settled=False, allocation=10)
    async with _attempt(rev, "cross_assignment") as binding:
        _submit(binding, {"targets": [], "claims": []})
    phase = _seal_terminal(rev, decomposed=True).phases["cross_assignment"]
    assert (rev.unfinished(), phase.status, phase.reason_codes) == (
        True, "incomplete", [ReasonCode.HOST_WALL_BUDGET_EXHAUSTION])


def _lookup(nav: Navigator, **selector: str | None) -> dict[str, Any]:
    return cast("dict[str, Any]", nav.lookup(_query(**selector)))


def _pages(nav: Navigator, first: dict[str, Any], **selector: str) -> list[dict[str, Any]]:
    pages = [first]
    while pages[-1]["next_cursor"] is not None:
        pages.append(_lookup(nav, **selector, cursor=pages[-1]["next_cursor"]))
    return pages


def _read_all(nav: Navigator, **selector: str) -> tuple[dict[str, Any], bytes]:
    """Every page of one selection, each checked against its own digest, and the reassembled bytes."""
    pages = _pages(nav, _lookup(nav, **selector), **selector)
    chunks = [p["content"].encode() for p in pages]
    assert all(hashlib.sha256(c).hexdigest() == p["page"]["sha256"] for c, p in zip(chunks, pages, strict=True))
    return pages[0], b"".join(chunks)


async def test_navigation_pages_exact_bytes_and_never_mutates_review(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Catalog, target, path and historical pages reassemble exact bytes behind query-bound cursors."""
    files = {f"m{index:02d}.py": "VALUE = 1\n" for index in range(6)}
    body = "é" * 40
    review = _make_review(tmp_path, {**files, "wide.py": "X = 1\n"},
                          {**dict.fromkeys(files, "VALUE = 0\n"), "wide.py": f"X = '{body}'\n"},
                          historical={"title": "Fix ☃", "body": "", "context": "Captured intent."})
    monkeypatch.setattr(first_message_context, "CATALOG_PAGE_MAX_BYTES", 300)
    monkeypatch.setattr(first_message_context, "LOOKUP_PAGE_MAX_BYTES", 64)
    nav = review.navigator
    assert nav.descriptor == {"delivery": "review_source", "fields": {
        key: {"bytes": len(text.encode()), "sha256": hashlib.sha256(text.encode()).hexdigest()}
        for key, text in (("title", "Fix ☃"), ("context", "Captured intent."))}}
    catalog: dict[str, Any] = nav.catalog()
    listed = [entry["target_id"] for page in _pages(nav, catalog) for entry in page["entries"]]
    assert (catalog["status"], catalog["total_files"], listed) == ("partial", 7, list(review.targets))
    first, content = _read_all(nav, target_id="wide.py")
    assert (content, first["status"], first["page"]["content_sha256"], first["target"]["file"],
            first["target"]["decided"]) == (review.inputs.diffs["wide.py"].encode(), "partial",
                                            hashlib.sha256(content).hexdigest(), "wide.py", None)
    assert (_read_all(nav, historical_context="title")[1], _lookup(nav, path="wide.py")["entries"][0]["target_id"]) == (
        "Fix ☃".encode(), "wide.py")
    for selector in ({"target_id": "$(touch pwned)"}, {"path": "unchanged.py"}, {"historical_context": "body"}):
        assert _lookup(nav, **selector)["status"] == "unavailable"
    with pytest.raises(HostToolRejected, match="at most one"):
        nav.lookup(_query(target_id="wide.py", path="wide.py"))
    with pytest.raises(HostToolRejected, match="same query"):
        nav.lookup(_query(target_id="m00.py", cursor=first["next_cursor"]))
    digest = first["next_cursor"].split(".")[1]
    inside = content.index("é".encode()) + 1
    for cursor in (f"c1.{digest}.{len(content) + 1}", f"c1.{digest}.{inside}"):  # past the end; mid-character
        with pytest.raises(HostToolRejected, match="outside the selected content"):
            nav.lookup(_query(target_id="wide.py", cursor=cursor))
    assert (len(review.decisions), len(review.owners), len(review.claims), (review.root / "pwned").exists()) == (
        0, 0, 0, False)


def _stop(code: ReasonCode, owner: str = "committed:discovery") -> StopRecord:
    return StopRecord(code=code, owner=owner)


@pytest.mark.parametrize("outcome", ["complete", "incomplete", "host-only"])
async def test_seal_derives_truthful_coverage_from_typed_evidence(tmp_path: Path, outcome: str) -> None:
    """Sealing names unfinished work by reason code and keeps admitted findings whatever the outcome."""
    review = _make_review(tmp_path, files=["logo.bin"] if outcome == "host-only" else None)
    requested = frozenset({"risk", "change_summary"})
    uid = (await _discover(review, _claim(review)))[0] if outcome != "host-only" else ""
    if outcome == "complete":
        await _challenge(review, [_verdict(review.claims[uid])])
        review.confidence = scored_confidence(3, review.findings(), Scorer(id="model", model="m"))
    elif outcome == "incomplete":
        # The challenge stopped before judging: its claim stays pending, the decided targets stay decided.
        (attempt_id,) = review.plan("challenge", claims=[{uid: 1}])
        review.finish(attempt_id, _stop(ReasonCode.HOST_TOOL_BUDGET_EXHAUSTION, "committed:challenge"),
                      settled=False, allocation=None)
    sealed = seal(review, {}, projection_valid=True, requested=requested, immutable_input=None)
    terminal = sealed.terminal_result
    with pytest.raises(ValueError, match="already sealed"):
        seal(review, {}, projection_valid=True, requested=requested, immutable_input=None)
    expected = {
        "complete": ("complete", "completed", [], "scored", "scorer_unavailable"),
        "incomplete": ("incomplete", "failed", ["host_tool_budget_exhaustion"], "incomplete_coverage",
                       "incomplete_coverage"),
        "host-only": ("complete", "completed", [], "nothing_reviewed", "nothing_reviewed"),
    }[outcome]
    confidence = sealed.confidence.kind if outcome == "complete" else getattr(sealed.confidence, "reason", None)
    assert (terminal.analysis_state, terminal.pipeline_state, terminal.reason_codes, confidence,
            getattr(sealed.risk, "reason", None)) == expected
    assert getattr(sealed.change_summary, "reason", None) == "generation_failed"
    if outcome == "incomplete":
        # Truthful incomplete coverage: the admitted claim and decisions survive the stopped challenge.
        assert ([c.disposition for c in sealed.claims], terminal.targets["reviewed"]) == (["unresolved"], 2)
        assert (terminal.phases["discovery"].status, terminal.cause is not None) == ("complete", True)


async def test_seal_requires_an_accepted_cross_assignment_and_a_valid_projection(review: Review) -> None:
    await _discover(review)
    decomposed: Settings = {"assignment_policy": {"decomposed": True}}
    sealed = seal(review, decomposed, projection_valid=False, requested=frozenset(), immutable_input=None)
    terminal = sealed.terminal_result
    assert (terminal.phases["cross_assignment"].reason_codes, terminal.phases["challenge"].status,
            terminal.analysis_state, "malformed_artifact" in terminal.reason_codes, terminal.cause) == (
        ["evidence_incomplete"], "incomplete", "failed", True, None)
    assert (sealed.risk.kind, getattr(sealed.risk, "reason", None), getattr(sealed.change_summary, "reason", None)) == (
        "unrated", "not_requested", "not_requested")


async def _admit_and_stop(
    review: Review, kind: str, targets: tuple[str, ...], stop: StopRecord, *, reviewed: tuple[str, ...] = (),
    claims: list[dict[str, Any]] | None = None,
) -> str:
    (attempt_id,) = review.plan(kind, [targets])  # type: ignore[arg-type]
    budget = BudgetLedger("test", deadline=clock.monotonic() + 60, limit=40)
    binding, _ = review.open(attempt_id, budget=budget, reserves=None, incremental=True)
    async with binding.attempt(HostToolEndpoint):
        if reviewed or claims:
            _tool(binding, "review_admit", {"targets": _reviewed(*reviewed), "claims": claims or []})
    review.close(attempt_id)
    review.finish(attempt_id, stop, settled=False, allocation=None)
    return attempt_id


def _seal_terminal(review: Review, *, decomposed: bool = False) -> TerminalResult:
    settings: Settings = {"assignment_policy": {"decomposed": True}} if decomposed else {}
    return seal(review, settings, projection_valid=True, requested=frozenset(), immutable_input=None).terminal_result


def _assert_cause(terminal: TerminalResult, code: ReasonCode | None, *, owner: str | None = None) -> None:
    if code is None:
        assert terminal.cause is None
        return
    assert terminal.cause is not None
    assert terminal.cause.code == code
    assert terminal.cause.code in terminal.reason_codes
    if owner is not None:
        assert terminal.cause.owner == owner


async def _assert_unresolved_and_revised_challenge_stops(tmp_path: Path) -> None:
    # Challenge UnresolvedVerdict + stop stays unrecovered even though Claim.judged_fresh() returns True on it.
    unres = _make_review(tmp_path / "unres")
    (uid3,) = await _discover(unres, _claim(unres))
    (chal3,) = unres.plan("challenge", claims=[{uid3: 1}])
    budget3 = BudgetLedger("test", deadline=clock.monotonic() + 60, limit=40)
    binding3, _ = unres.open(chal3, budget=budget3, reserves=None, incremental=False)
    async with binding3.attempt(HostToolEndpoint):
        _submit(binding3, {"verdicts": [_verdict(unres.claims[uid3], "unresolved")], "claims": []})
    unres.close(chal3)
    unres.finish(chal3, _stop(ReasonCode.HOST_TOOL_BUDGET_EXHAUSTION, "committed:challenge"),
                 settled=False, allocation=None)
    t3 = _seal_terminal(unres)
    _assert_cause(t3, ReasonCode.HOST_TOOL_BUDGET_EXHAUSTION, owner="committed:challenge")
    assert t3.phases["challenge"].reason_codes == [ReasonCode.HOST_TOOL_BUDGET_EXHAUSTION]

    # Stopped challenge that revises an assigned claim or authors a new claim keeps its stop until settled.
    rev_chal = _make_review(tmp_path / "rev_chal")
    (uid4,) = await _discover(rev_chal, _claim(rev_chal))
    (chal4,) = rev_chal.plan("challenge", claims=[{uid4: 1}])
    b4, _ = rev_chal.open(chal4, budget=BudgetLedger("c4", deadline=clock.monotonic() + 60, limit=40),
                          reserves=None, incremental=True)
    async with b4.attempt(HostToolEndpoint):
        _tool(b4, "review_admit", {
            "verdicts": [_verdict(rev_chal.claims[uid4])],
            "claims": [_claim(rev_chal, uid=uid4, revision=1, grounds="Revised grounds."),
                       _claim(rev_chal, file="caller.py", title="New defect")]})
    rev_chal.close(chal4)
    rev_chal.finish(chal4, _stop(ReasonCode.HOST_WALL_BUDGET_EXHAUSTION, "committed:challenge"),
                    settled=False, allocation=None)
    t4 = _seal_terminal(rev_chal)
    _assert_cause(t4, ReasonCode.HOST_WALL_BUDGET_EXHAUSTION, owner="committed:challenge")
    assert t4.phases["challenge"].reason_codes == [ReasonCode.HOST_WALL_BUDGET_EXHAUSTION]


async def test_seal_filters_recovered_stops_and_keeps_unresolved_challenge_stops(tmp_path: Path) -> None:
    """Recovered discovery/challenge stops never pollute reason_codes or cause; UnresolvedVerdict stays unrecovered."""
    # Recovered discovery missing_output + later challenge wall stop -> challenge wall cause, zero missing_output leak.
    rec_disc = _make_review(tmp_path / "rec_disc")
    await _admit_and_stop(rec_disc, "discovery", ("api.py", "caller.py"),
                          _stop(ReasonCode.MISSING_OUTPUT, "committed:discovery"), reviewed=("api.py",))
    async with _attempt(rec_disc, "follow_up", ("caller.py",)) as binding:
        accepted = _submit(binding, {"targets": _reviewed("caller.py"), "claims": [_claim(rec_disc)]})
    uid1 = accepted["admitted"]["claims"][0]["uid"]
    (chal1,) = rec_disc.plan("challenge", claims=[{uid1: 1}])
    rec_disc.close(chal1)
    rec_disc.finish(chal1, _stop(ReasonCode.HOST_WALL_BUDGET_EXHAUSTION, "committed:challenge"),
                    settled=False, allocation=None)
    t1 = _seal_terminal(rec_disc)
    _assert_cause(t1, ReasonCode.HOST_WALL_BUDGET_EXHAUSTION, owner="committed:challenge")
    assert (t1.phases["discovery"].status, ReasonCode.MISSING_OUTPUT not in t1.reason_codes,
            ReasonCode.MISSING_OUTPUT not in t1.phases["challenge"].reason_codes) == ("complete", True, True)

    # Incomplete discovery + recovered challenge stop -> discovery cause, zero recovered challenge leak.
    rec_chal = _make_review(tmp_path / "rec_chal")
    await _admit_and_stop(rec_chal, "discovery", ("api.py", "caller.py"),
                          _stop(ReasonCode.MISSING_OUTPUT, "committed:discovery"),
                          reviewed=("api.py",), claims=[_claim(rec_chal)])
    uid2 = next(iter(rec_chal.claims))
    (chal2,) = rec_chal.plan("challenge", claims=[{uid2: 1}])
    rec_chal.close(chal2)
    rec_chal.finish(chal2, _stop(ReasonCode.BACKEND_FAILURE, "committed:challenge"), settled=False, allocation=None)
    await _challenge(rec_chal, [_verdict(rec_chal.claims[uid2])])
    t2 = _seal_terminal(rec_chal)
    _assert_cause(t2, ReasonCode.MISSING_OUTPUT, owner="committed:discovery")
    assert ReasonCode.BACKEND_FAILURE not in t2.reason_codes

    await _assert_unresolved_and_revised_challenge_stops(tmp_path)


async def test_seal_keeps_unrecovered_incremental_discovery_and_isolates_cross_and_followup_stops(
    tmp_path: Path,
) -> None:
    """Covered failed incremental discovery stays unrecovered; targets=[] cross and follow_up HostStop stay isolated."""
    # Failed incremental discovery covering all targets via review_admit keeps its stop in discovery and cause.
    inc = _make_review(tmp_path / "inc")
    await _admit_and_stop(inc, "discovery", ("api.py", "caller.py"),
                          _stop(ReasonCode.BACKEND_FAILURE, "committed:discovery"), reviewed=("api.py", "caller.py"))
    assert inc.unfinished_target_count() == 0
    t_inc = _seal_terminal(inc)
    _assert_cause(t_inc, ReasonCode.BACKEND_FAILURE, owner="committed:discovery")
    assert (t_inc.phases["discovery"].status, t_inc.phases["discovery"].reason_codes) == (
        "incomplete", [ReasonCode.BACKEND_FAILURE])

    # Concurrent cross_assignment (targets=[]) stop never leaks into phases["discovery"].reason_codes.
    cross = _make_review(tmp_path / "cross")
    await _discover(cross)
    (cross_id,) = cross.plan("cross_assignment", [()])
    cross.close(cross_id)
    cross.finish(cross_id, _stop(ReasonCode.MALFORMED_OUTPUT, "committed:cross_assignment"),
                 settled=False, allocation=None)
    t_cross = _seal_terminal(cross, decomposed=True)
    _assert_cause(t_cross, ReasonCode.MALFORMED_OUTPUT, owner="committed:cross_assignment")
    assert (t_cross.phases["discovery"].status, t_cross.phases["discovery"].reason_codes,
            t_cross.phases["cross_assignment"].reason_codes) == ("complete", [], [ReasonCode.MALFORMED_OUTPUT])

    # Target-bearing cross_assignment stop attributes to both cross_assignment and discovery when targets remain.
    cross_t = _make_review(tmp_path / "cross_targets")
    await _admit_and_stop(cross_t, "discovery", ("api.py",), _stop(ReasonCode.MISSING_OUTPUT, "committed:discovery"),
                          reviewed=("api.py",))
    await _admit_and_stop(cross_t, "cross_assignment", ("caller.py",),
                          _stop(ReasonCode.BACKEND_FAILURE, "committed:cross_assignment"))
    t_ct = _seal_terminal(cross_t, decomposed=True)
    _assert_cause(t_ct, ReasonCode.BACKEND_FAILURE, owner="committed:cross_assignment")
    assert (ReasonCode.BACKEND_FAILURE in t_ct.phases["discovery"].reason_codes,
            ReasonCode.BACKEND_FAILURE in t_ct.phases["cross_assignment"].reason_codes) == (True, True)

    # Recovered HostStop(kind="follow_up") + global_stops does not resurrect follow_up's stop in reason_codes.
    fu = _make_review(tmp_path / "fu")
    await _discover(fu)
    fu.host_stop("follow_up", _stop(ReasonCode.HOST_TOOL_BUDGET_EXHAUSTION, "committed:local"))
    fu.host_stop("pipeline", _stop(ReasonCode.UNEXPECTED_ANALYSIS_FAILURE, "pipeline"))
    t_fu = _seal_terminal(fu)
    _assert_cause(t_fu, ReasonCode.UNEXPECTED_ANALYSIS_FAILURE, owner="pipeline")
    assert ReasonCode.HOST_TOOL_BUDGET_EXHAUSTION not in t_fu.reason_codes


async def test_seal_cleanup_never_masks_real_failures_but_surfaces_when_alone(tmp_path: Path) -> None:
    """Teardown cleanup never masks pipeline, source_integrity, or phase wall stops, yet surfaces on no_diff/clean."""
    pipe = _make_review(tmp_path / "pipe")
    await _discover(pipe)
    pipe.host_stop("cleanup", _stop(ReasonCode.BACKEND_FAILURE, "cleanup"))
    pipe.host_stop("pipeline", _stop(ReasonCode.HOST_WALL_BUDGET_EXHAUSTION, "pipeline_earlier"))
    pipe.host_stop("pipeline", _stop(ReasonCode.UNEXPECTED_ANALYSIS_FAILURE, "pipeline"))
    t_pipe = _seal_terminal(pipe)
    _assert_cause(t_pipe, ReasonCode.UNEXPECTED_ANALYSIS_FAILURE, owner="pipeline")
    assert {ReasonCode.BACKEND_FAILURE, ReasonCode.HOST_WALL_BUDGET_EXHAUSTION}.issubset(t_pipe.reason_codes)

    integ = _make_review(tmp_path / "integ")
    await _discover(integ)
    integ.host_stop("cleanup", _stop(ReasonCode.BACKEND_FAILURE, "cleanup"))
    integ.host_stop("source_integrity", _stop(ReasonCode.EVIDENCE_INCOMPLETE, "source_integrity"))
    integ.host_stop("pipeline", _stop(ReasonCode.UNEXPECTED_ANALYSIS_FAILURE, "pipeline"))
    _assert_cause(_seal_terminal(integ), ReasonCode.EVIDENCE_INCOMPLETE, owner="source_integrity")

    wall_clean = _make_review(tmp_path / "wall_clean")
    await _admit_and_stop(wall_clean, "discovery", ("api.py", "caller.py"),
                          _stop(ReasonCode.HOST_WALL_BUDGET_EXHAUSTION, "committed:discovery"))
    wall_clean.host_stop("cleanup", _stop(ReasonCode.BACKEND_FAILURE, "cleanup"))
    _assert_cause(_seal_terminal(wall_clean), ReasonCode.HOST_WALL_BUDGET_EXHAUSTION, owner="committed:discovery")

    only_clean = _make_review(tmp_path / "only_clean")
    await _discover(only_clean)
    only_clean.host_stop("cleanup", _stop(ReasonCode.BACKEND_FAILURE, "cleanup_earlier"))
    only_clean.host_stop("cleanup", _stop(ReasonCode.SYNTHESIS_FAILURE, "cleanup"))
    t_clean = _seal_terminal(only_clean)
    _assert_cause(t_clean, ReasonCode.SYNTHESIS_FAILURE, owner="cleanup")
    assert ReasonCode.BACKEND_FAILURE in t_clean.reason_codes

    nd_clean = _make_review(tmp_path / "nd_clean", files=[])
    nd_clean.host_stop("cleanup", _stop(ReasonCode.BACKEND_FAILURE, "cleanup"))
    _assert_cause(_seal_terminal(nd_clean), ReasonCode.BACKEND_FAILURE, owner="cleanup")

    nd_multi = _make_review(tmp_path / "nd_multi", files=[])
    nd_multi.host_stop("cleanup", _stop(ReasonCode.BACKEND_FAILURE, "cleanup"))
    nd_multi.host_stop("pipeline", _stop(ReasonCode.SYNTHESIS_FAILURE, "pipeline"))
    t_ndm = _seal_terminal(nd_multi)
    _assert_cause(t_ndm, ReasonCode.SYNTHESIS_FAILURE, owner="pipeline")
    assert {ReasonCode.BACKEND_FAILURE, ReasonCode.SYNTHESIS_FAILURE}.issubset(t_ndm.reason_codes)


async def _assert_cancellation_causes(tmp_path: Path) -> None:
    def unsup_stop(owner: str) -> StopRecord:
        return StopRecord(code=ReasonCode.BACKEND_FAILURE, owner=owner, error={
            "type": "UnsupportedHostedPolicy", "failure_class": "NOT_RETRYABLE", "category": None, "status": None,
            "retryable": False})

    cancel = _make_review(tmp_path / "cancel")
    uid_c, uid_cu = await _discover(cancel, _claim(cancel), _claim(cancel, file="caller.py"))
    (chal_c, chal_cu) = cancel.plan("challenge", claims=[{uid_c: 1}, {uid_cu: 1}])
    cancel.close(chal_c)
    cancel.close(chal_cu)
    cancel.host_stop("schedule", _stop(ReasonCode.INTERRUPTION, "schedule_earlier"))
    cancel.host_stop("schedule", _stop(ReasonCode.INTERRUPTION, "schedule"))
    cancel.finish(chal_cu, unsup_stop("committed:challenge_unsup"), settled=False, allocation=None)
    cancel.finish(chal_c, _stop(ReasonCode.INTERRUPTION, "committed:challenge"), settled=False, allocation=None)
    t_can = _seal_terminal(cancel)
    assert t_can.pipeline_state == "cancelled"
    _assert_cause(t_can, ReasonCode.INTERRUPTION, owner="schedule")

    att_cancel = _make_review(tmp_path / "att_cancel")
    uid_a, uid_b = await _discover(att_cancel, _claim(att_cancel), _claim(att_cancel, file="caller.py"))
    (chal_a, chal_b) = att_cancel.plan("challenge", claims=[{uid_a: 1}, {uid_b: 1}])
    att_cancel.close(chal_a)
    att_cancel.close(chal_b)
    att_cancel.finish(chal_a, _stop(ReasonCode.INTERRUPTION, "committed:challenge_1"), settled=False, allocation=None)
    att_cancel.finish(chal_b, _stop(ReasonCode.INTERRUPTION, "committed:challenge_2"), settled=False, allocation=None)
    t_att = _seal_terminal(att_cancel)
    assert t_att.pipeline_state == "cancelled"
    _assert_cause(t_att, ReasonCode.INTERRUPTION, owner="committed:challenge_2")

    unsup = _make_review(tmp_path / "unsup")
    uid_u, uid_v = await _discover(unsup, _claim(unsup), _claim(unsup, file="caller.py"))
    (chal_u, chal_v) = unsup.plan("challenge", claims=[{uid_u: 1}, {uid_v: 1}])
    unsup.close(chal_u)
    unsup.close(chal_v)
    unsup.finish(chal_u, unsup_stop("committed:challenge_1"), settled=False, allocation=None)
    unsup.finish(chal_v, _stop(ReasonCode.INTERRUPTION, "committed:challenge_2"), settled=False, allocation=None)
    t_unsup = _seal_terminal(unsup)
    _assert_cause(t_unsup, ReasonCode.BACKEND_FAILURE, owner="committed:challenge_1")
    assert ReasonCode.INTERRUPTION in t_unsup.reason_codes


async def test_seal_picks_latest_wall_or_cancellation_stop_and_none_when_only_recovered_stops(tmp_path: Path) -> None:
    """Two-phase wall stops pick latest; cancellation prefers latest HostStop; recovered-only failure yields None."""
    two_wall = _make_review(tmp_path / "two_wall")
    await _admit_and_stop(two_wall, "discovery", ("api.py", "caller.py"),
                          _stop(ReasonCode.HOST_WALL_BUDGET_EXHAUSTION, "committed:discovery"))
    (cross_w,) = two_wall.plan("cross_assignment", [()])
    two_wall.close(cross_w)
    two_wall.finish(cross_w, _stop(ReasonCode.HOST_WALL_BUDGET_EXHAUSTION, "committed:cross_assignment"),
                    settled=False, allocation=None)
    _assert_cause(_seal_terminal(two_wall, decomposed=True),
                  ReasonCode.HOST_WALL_BUDGET_EXHAUSTION, owner="committed:cross_assignment")

    await _assert_cancellation_causes(tmp_path)

    rec_only = _make_review(tmp_path / "rec_only")
    await _admit_and_stop(rec_only, "discovery", ("api.py", "caller.py"),
                          _stop(ReasonCode.MISSING_OUTPUT, "committed:discovery"))
    async with _attempt(rec_only, "follow_up", ("api.py", "caller.py")) as binding:
        _submit(binding, {"targets": _reviewed("api.py", "caller.py"), "claims": []})
    t_ro = _seal_terminal(rec_only, decomposed=True)
    assert (t_ro.pipeline_state, t_ro.cause, t_ro.reason_codes) == (
        "failed", None, [ReasonCode.EVIDENCE_INCOMPLETE])

    # Exhausted challenge attempt stop beats a subsequent refused-dispatch HostStop on the root ledger.
    spent_chal = _make_review(tmp_path / "spent_chal")
    (uid_s,) = await _discover(spent_chal, _claim(spent_chal))
    (chal_s,) = spent_chal.plan("challenge", claims=[{uid_s: 1}])
    spent_chal.close(chal_s)
    spent_chal.finish(chal_s, _stop(ReasonCode.HOST_TOOL_BUDGET_EXHAUSTION, "committed:challenge"),
                      settled=False, allocation=None)
    spent_chal.host_stop("challenge", _stop(ReasonCode.HOST_TOOL_BUDGET_EXHAUSTION, "committed"))
    _assert_cause(_seal_terminal(spent_chal), ReasonCode.HOST_TOOL_BUDGET_EXHAUSTION, owner="committed:challenge")

    # Sealing a review with targets before any dispatch leaves cause=None (no synthetic investigation stop).
    unstarted = _make_review(tmp_path / "unstarted")
    t_unstarted = _seal_terminal(unstarted)
    assert (t_unstarted.pipeline_state, t_unstarted.cause, t_unstarted.reason_codes) == (
        "failed", None, [ReasonCode.COVERAGE_UNKNOWN, ReasonCode.EVIDENCE_INCOMPLETE])


async def test_rendered_report_and_summary_present_every_disposition(review: Review) -> None:
    """The report shows findings, concerns, host decisions, unfinished work and an escaped change summary."""
    first, second, third = await _discover(review, _claim(review), _claim(review, file="caller.py", title="<b>X</b>"),
                                           _claim(review, title="Unjudged", claim="Other."))
    await _challenge(review, [_verdict(review.claims[first]), _verdict(review.claims[second], "rejected")])
    summary_file = SummaryFile(path="logo.bin", added_lines=0, removed_lines=0, binary=True, description="Logo.")
    with pytest.raises(ValidationError, match="total_files must cover listed files"):
        BuiltChangeSummary(overview="X.", key_changes=["Y."], total_files=1, generator=Scorer(id="model", model="m"),
                           files=[summary_file, summary_file])
    review.change_summary = BuiltChangeSummary(
        overview="Sets <zero>.", key_changes=["Zero & one."], total_files=4, generator=Scorer(id="model", model="m"),
        files=[summary_file])
    (attempt_id,) = review.plan("challenge", claims=[{third: 1}])
    review.finish(attempt_id, _stop(ReasonCode.HOST_WALL_BUDGET_EXHAUSTION, "committed"), settled=False,
                  allocation=3)
    sealed = seal(review, {}, projection_valid=True, requested=frozenset({"change_summary"}), immutable_input=None)
    report = render_committed_review(sealed)
    for expected in ("Analysis: <code>incomplete</code>.", "binary changes with no text content: <code>logo.bin",
                     "Unfinished work: <code>host_wall_budget_exhaustion</code>.", "<p>Sets &lt;zero&gt;.</p>",
                     "<li>Zero &amp; one.</li>", "<em>And 3 more files changed.</em>", "### 1. Zero divides",
                     "## Unresolved concerns", "### 3. Unjudged", "## Rejected concerns", "### 2. <b>X</b>"):
        assert expected in report
    summary = build_review_summary(sealed, models=ModelPolicy(ModelChoice(backend="pi"), RepoConfig()),
                                   recorder=None, delivered=1)
    assert summary.counts["claims"] == {"proposed": 3, "confirmed": 1, "rejected": 1, "unresolved": 1,
                                       "duplicate": 0}
    terminal = sealed.terminal_result.model_dump(mode="json")
    assert "- challenge: host wall budget exhaustion" in render_github_review_context(terminal)
    assert review_warnings(terminal) == ("challenge: host_wall_budget_exhaustion",)
    assert (review_warnings(None), render_review_warnings(())) == ((), "")
    assert findings_line({**terminal, "projection_valid": False}, 2).startswith("The findings could not be read")


def test_terminal_result_is_strict_and_bound_to_the_outer_head() -> None:
    mutations: list[Callable[[dict[str, Any]], None]] = [
        lambda r: r["reason_codes"].append("invented_reason"),
        lambda r: r.update(schema_version=2),
        lambda r: r.update(planned_scopes=[]),
        lambda r: r["phases"]["discovery"].update(status="failed"),
        lambda r: r["analyzed_revision"].update(kind="unknown"),
        lambda r: r["analyzed_revision"].update(kind="local"),  # A local subject must name its source_id.
        lambda r: r["analyzed_revision"].update(source_id="a" * 64),  # Only a local subject carries one.
    ]
    valid = terminal_result("incomplete")
    assert validate_terminal_result(copy.deepcopy(valid), expected_head_sha="h" * 40).model_dump(mode="json") == valid
    for mutate in mutations:
        result = copy.deepcopy(valid)
        mutate(result)
        with pytest.raises(ValidationError):
            validate_terminal_result(result)
    with pytest.raises(ValueError, match="head"):
        validate_terminal_result(valid, expected_head_sha="different-head")


def test_exception_classification_records_only_bounded_host_facts() -> None:
    class ProviderError(RuntimeError):
        reason_code: str | None = "provider-specific-error"

    error = ProviderError("invalid api key")
    assert reason_for_exception(error) == ReasonCode.BACKEND_FAILURE
    error.reason_code, error.category, error.status = None, "AUTH_CONFIG", 401  # type: ignore[attr-defined]
    record = StopRecord.of(error, "pipeline").to_dict()
    assert (record["code"], record["error"]) == ("authentication_failure", {
        "type": "ProviderError", "failure_class": "AUTH_CONFIG", "category": "AUTH_CONFIG", "status": 401,
        "retryable": False})
    # A value outside its bounded vocabulary is not recorded, so no free text reaches the result.
    error.category, error.status = "invalid api key sk-123", 99  # type: ignore[attr-defined]
    facts = StopRecord.of(error, "pipeline").error
    assert facts is not None
    assert facts["category"] is None


def test_item_identities_survive_renumbering_and_name_their_sources() -> None:
    # A minted item identity never repeats one that an item already carries out of position.
    items: list[dict[str, Any]] = [{"id": 1}, {"id": 2, "item_uid": "item:1"}, {"id": 3}]
    stamp_item_uids(items)
    assert [item["item_uid"] for item in items] == ["item:2", "item:1", "item:3"]
    assert item_source_uids({"uid": "own", "source_uids": ["python:1", "", None, "python:1"]}) == ["python:1"]
    assert item_source_uids({"uid": "own", "source_uids": []}) == ["own"]
    assert item_source_uids({}) == []


@pytest.mark.parametrize(("language", "old", "new", "expected"), [
    # Formatting, comments, and line continuations across all five grammars.
    ("python", b's = "hello\\nworld"\nx = 1 + 2\n', b'# explain\ns = "hello\\nworld"\nx = 1 + \\\n    2\n', True),
    ("python", b"", b"# comment only\n", True),
    ("typescript", b"export const x = 1;\n", b"// note\nexport const x =\n  /* block */ 1;\n", True),
    ("tsx", b"export const C = () => (<div>hello</div>);\n",
     b"// note\nexport const C = () => (\n  <div>hello</div>\n);\n", True),
    ("javascript", b"function f(a){return a+1;}\n", b"// doc\nfunction f(a) {\n  return a + 1;\n}\n", True),
    ("go", b"package p\nfunc f() int { return 1 }\n", b"package p\n// hi\nfunc f() int {\n\t/* ok */\n\treturn 1\n}\n",
     True),
    ("rust", b'fn f() -> &\'static str { r#"hello"# }\n',
     b'// hi\n/**/\nfn f() -> &\'static str {\n    /* ok */ r#"hello"#\n}\n', True),
    # Behavioral edits, interior-node bytes (escapes, format specs, debug f-strings, Rust raw prefixes), errors.
    ("python", b"x = 1\n", b"x = 2\n", False),
    ("python", b"x = (1,)\n", b"x = (1)\n", False),
    ("python", b's = "SELECT * FROM users\\n"\n', b's = "DROP TABLE users\\n"\n', False),
    ("python", b's = b"hello\\nworld"\n', b's = b"evil\\nworld"\n', False),
    ("python", b's = f"hello {{x}} world"\n', b's = f"evil {{x}} world"\n', False),
    ("python", b'def f():\n    """doc1\\nline2"""\n    return 1\n',
     b'def f():\n    """doc2\\nline3"""\n    return 1\n', False),
    ("python", b's = f"{x:02d}"\n', b's = f"{x:03d}"\n', False),
    ("python", b's = f"{x:>{w}}"\n', b's = f"{x:<{w}}"\n', False),
    ("python", b's = f"{x=}"\n', b's = f"{x = }"\n', False),
    ("rust", b'fn f() { let _ = r#"hello"#; }\n', b'fn f() { let _ = br#"hello"#; }\n', False),
    ("rust", b'fn f() { let _ = r#"hello"#; }\n', b'fn f() { let _ = cr#"hello"#; }\n', False),
    ("tsx", b"export const C = () => <div>hello</div>;\n", b"export const C = () => <div>hello </div>;\n", False),
    ("python", b"x = 1\n", b"def f(:\n  pass\n", False),
    ("python", b"x = 1\x00\n", b"x = 1\x00\n", False),
    ("yaml", b"a: 1\n", b"a: 1\n", False),
    # Behavioral directives, doc comments, and Go cgo preambles must never be stripped.
    ("python", b"#!/usr/bin/env python3\nx = 1\n", b"x = 1\n", False),
    ("python", b"# -*- coding: utf-8 -*-\nx = 1\n", b"x = 1\n", False),
    ("python", b"x = 1  # type: int\n", b"x = 1\n", False),
    ("python", b"x = 1  # pyright: ignore\n", b"x = 1\n", False),
    ("python", b"x = 1  # noqa: F401\n", b"x = 1\n", False),
    ("python", b"x = 1  # pylint: disable=unused-variable\n", b"x = 1\n", False),
    ("python", b"x = 1  # pyre-ignore\n", b"x = 1\n", False),
    ("python", b"import os  # isort: skip\n", b"import os\n", False),
    ("python", b"# fmt: off\nx = 1\n", b"x = 1\n", False),
    ("javascript", b"// @flow\nexport const x = 1;\n", b"export const x = 1;\n", False),
    ("javascript", b"function f() { return /*\n*/ value; }\n", b"function f() { return value; }\n", False),
    ("typescript", b"function f() { return /*\n*/ value; }\n", b"function f() { return value; }\n", False),
    ("go", b"package p\nfunc f() int { return /*\n*/ 1 }\n", b"package p\nfunc f() int { return 1 }\n", False),
    ("go", b"//go:build linux\npackage p\n", b"package p\n", False),
    ("go", b"package p\n//\t+build linux\nfunc f() {}\n", b"package p\n//\t+build darwin\nfunc f() {}\n", False),
    ("go", b'package p\n/* int add(int a, int b) { return a + b; } */\nimport "C"\n',
     b'package p\n/* int add(int a, int b) { return a - b; } */\nimport "C"\n', False),
    ("typescript", b"const x = /*#__PURE__*/ fn();\n", b"const x = fn();\n", False),
    ("javascript", b"function f() { /* @ngInject */ return 1; }\n", b"function f() { return 1; }\n", False),
    ("javascript", b"function f() { /* @ngNoInject */ return 1; }\n", b"function f() { return 1; }\n", False),
    ("javascript", b"/** @type {Foo} */\nconst x = 1;\n", b"const x = 1;\n", False),
    ("typescript", b"// @jest-environment node\nexport const x = 1;\n", b"export const x = 1;\n", False),
    ("typescript", b"// biome-ignore lint: ok\nexport const x = 1;\n", b"export const x = 1;\n", False),
    ("rust", b"/// outer doc\nfn f() {}\n", b"fn f() {}\n", False),
    ("rust", b"/** block doc */\nfn f() {}\n", b"fn f() {}\n", False),
])
def test_is_ast_equivalent_across_languages_and_behavioral_comments(
    language: str, old: bytes, new: bytes, *, expected: bool,
) -> None:
    assert is_ast_equivalent(language, old, new) is expected


def test_is_ast_equivalent_handles_deep_nesting_iteratively() -> None:
    # Depth > sys.getrecursionlimit() (1000) proves iterative traversal without RecursionError.
    deep_old = b"x = " + b"(" * 1250 + b"1" + b")" * 1250 + b"\n"
    deep_new = b"# ok\nx = " + b"(" * 1250 + b"1" + b")" * 1250 + b"\n"
    assert is_ast_equivalent("python", deep_old, deep_new) is True


async def _plan_captured(
    tmp_path: Path, repo: Path, base_sha: str, head: str, *, backends: dict[str, Any] | None = None,
) -> tuple[ReviewProgram, IsolatedRepo, Path, str]:
    captured = capture_source(repo, tmp_path / "captured", base_sha=base_sha, head_sha=head, local=False, exclude=[])
    diff_path = tmp_path / "diff.patch"
    diff_path.write_text(captured.diff)
    diff_key = hashlib.sha256(captured.diff.encode()).hexdigest()
    subject = analyzed_subject("committed", head, base_sha, diff_key)
    profile = ResolvedProfile(build_default_profile(), "default")
    settings = review_settings(profile)
    work = WorkContext(repo=captured.root, source=repo, base_branch="main", base_sha=base_sha, head_branch="feature",
                       head_sha=head, run_id="run", captured_source=captured)
    program = await plan_review(profile, work, backends or {}, settings, ReviewPlan(
        run_id="run", subject=subject, change=ReviewChange(diff_path=diff_path, files=list(captured.files)),
        started=100.0, system1_env={}))
    return program, captured, diff_path, diff_key


def _seed_mixed_non_behavioral_repo(repo: Path) -> tuple[str, str]:
    init_repo(repo)
    base: dict[str, str | bytes] = {
        "fmt.py": "VALUE = 1\n", "uv.lock": "version = 1\n", "tests/ui.snap": "snap-1\n",
        "README.md": "# App\nold\n", "docs/guide.md": "# Guide\nold\n", "docs/page.mdx": "# Page\n<Btn />\n",
        "auth/login.py": "TOKEN = 1\n", "secret/tokens.py": "TOK = 1\n",
        "tests/fixtures/comment_snapshots/inline.md": "old snap\n", "fixtures/expected.md": "old exp\n",
        "AGENTS.md": "# Rules\nold\n", ".github/docs.md": "# CI\nold\n", "requirements.txt": "pkg==1.0\n",
        "exec_script.py": "RUN = 1\n", "chmod_me.py": "FLAG = 1\n",
        "renamed_old.py": "A = 1\nB = 2\nC = 3\nD = 4\nE = 5\n",
        "docs/deleted.md": "# Bye\n", "config.yaml": "k: 1\n", "broken.py": "OK = 1\n", "real.py": "WORK = 1\n",
    }
    write_and_stage(repo, base)
    git(repo, "update-index", "--chmod=+x", "exec_script.py")
    (repo / "exec_script.py").chmod(0o755)
    base_sha = commit(repo, "base")
    git(repo, "checkout", "-b", "feature")
    big_lock = "".join(f"pkg_{i:04d} = '{'x' * 55}'\n" for i in range(1100))  # >64 KiB & >1000 lines if not skipped
    feature: dict[str, str | bytes] = {
        "fmt.py": "# reformat\nVALUE =   1\n", "uv.lock": big_lock, "tests/ui.snap": "snap-2\n",
        "README.md": "# App\nnew\n", "docs/guide.md": "# Guide\nnew\n",
        "docs/page.mdx": "# Page\n<Btn onClick={run} />\n",
        "auth/login.py": "# comment\nTOKEN = 1\n", "secret/tokens.py": "# comment\nTOK = 1\n",
        "tests/fixtures/comment_snapshots/inline.md": "new snap\n", "fixtures/expected.md": "new exp\n",
        "AGENTS.md": "# Rules\nnew\n", ".github/docs.md": "# CI\nnew\n", "requirements.txt": "pkg==2.0\n",
        "exec_script.py": "# ok\nRUN = 1\n", "chmod_me.py": "# ok\nFLAG = 1\n", "docs/added.md": "# Added\n",
        "config.yaml": "k: 2\n", "broken.py": "def broken(:\n", "real.py": "WORK = 2\n",
    }
    write_and_stage(repo, feature)
    git(repo, "update-index", "--chmod=+x", "exec_script.py")
    git(repo, "update-index", "--chmod=+x", "chmod_me.py")
    git(repo, "mv", "renamed_old.py", "renamed_new.py")
    (repo / "renamed_new.py").write_text("# comment\nA = 1\nB = 2\nC = 3\nD = 4\nE = 5\n")
    git(repo, "add", "renamed_new.py")
    git(repo, "rm", "docs/deleted.md")
    return base_sha, commit(repo, "feature")


def _assert_doc_allowlist_and_source_cache(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify doc allowlist, nested secret/ fail-closed, live-symlink isolation and source_text caching."""
    extra = tmp_path / "extra_fail_closed"
    denied_docs = (
        "GEMINI.md", "CLAUDE.local.md", "AGENTS.override.md", ".gemini/guide.md", ".gemini/README.md",
        "docs/.hidden/guide.md", "docs/prompts/system.md", "docs/templates/guide.md", "docs/claude.local.md",
        "docs/agents.override.md", "src/custom/oracle.md", "docs/test_guide.md", "tests/README.md",
        "fixtures/README.md", "docs/testdata/golden.rst", "docs/snapshots/out.md", "docs/__snapshots__/out.md",
        "docs/golden/out.md", "docs/fixture/doc.rst", "docs/__fixtures__/expected.md", "docs/test_data/out.md",
        "docs/test-data/out.rst", "docs/snapshot/out.md", "docs/goldens/out.md", "docs/__mocks__/out.md",
        "docs/mock/README.md", "docs/mocks/guide.md", "docs/prompt/guide.md", "docs/template/page.md",
        "docs/agents/guide.md", "docs/agent.md", "docs/agent-instructions.md", "docs/skills/foo.md",
        "docs/rules/bar.md", "docs/system/overview.md", "docs/system/README.md", "docs/systems/guide.md",
        "docs/rule.md",
    )
    allowed_docs = ("README.md", "CHANGELOG.md", "packages/sub/README.md", "doc/overview.rst")
    extra_head = seed_feature_branch(
        extra,
        base={"auth.py": "A = 1\n", "pkg/secret/config.py": "K = 1\n",
              **dict.fromkeys((*allowed_docs, *denied_docs), "a\n")},
        feature={"auth.py": "# note\nA = 1\n", "pkg/secret/config.py": "# note\nK = 1\n",
                 **dict.fromkeys((*allowed_docs, *denied_docs), "b\n")},
    )
    extra_base = git(extra, "rev-parse", "main")
    extra_cap = capture_source(extra, tmp_path / "extra_cap", base_sha=extra_base, head_sha=extra_head,
                               local=False, exclude=[])
    extra_diff = tmp_path / "extra.patch"
    extra_diff.write_text(extra_cap.diff)
    extra_inputs = StageInputs.capture(extra_diff, list(extra_cap.files), extra_cap)
    extra_subj = analyzed_subject("committed", extra_head, extra_base, "0" * 64)
    extra_dec = detect_non_behavioral_targets(extra_inputs, extra_cap.root, extra_subj)
    assert {tid: dec.category for tid, dec in extra_dec.items()} == dict.fromkeys(allowed_docs, "documentation")
    # A live-worktree symlink must not drop frozen Git blobs, and repeated lookups hit the per-review cache.
    (tmp_path / "outside.txt").write_text("escape\n")
    (extra / "README.md").unlink()
    (extra / "README.md").symlink_to(tmp_path / "outside.txt")
    symlink_review = Review(StageInputs.capture(extra_diff, ["README.md"], None), "run-sym", extra_subj, root=extra)
    read_calls: list[tuple[str, str]] = []
    orig_read = review_stage_inputs.SourceResolver.require_utf8

    def _spy_read(self: review_stage_inputs.SourceResolver, side: Side, path: str) -> str | None:
        read_calls.append((side, path))
        return orig_read(self, side, path)

    monkeypatch.setattr(review_stage_inputs.SourceResolver, "require_utf8", _spy_read)
    assert symlink_review.source_text("new", "README.md") == "b\n"
    assert symlink_review.source_text("new", "README.md") == "b\n"
    assert read_calls == [("new", "README.md")]


async def test_detect_non_behavioral_and_plan_review_fail_closed(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Eligible non-behavioral targets pre-skip and leave batches/scale; unsafe or ambiguous diffs fail closed."""
    repo = tmp_path / "repo"
    base_sha, head = _seed_mixed_non_behavioral_repo(repo)
    program, captured, diff_path, diff_key = await _plan_captured(tmp_path, repo, base_sha, head)
    review, settings = program.review, program.settings
    expected_skipped = {"fmt.py": "ast_equivalent", **dict.fromkeys(
        ("part:000001", "part:000002", "part:000003", "part:000004"), "lockfile"),
        "tests/ui.snap": "snapshot", "README.md": "documentation", "docs/guide.md": "documentation"}
    fail_closed = {"auth/login.py", "secret/tokens.py", "tests/fixtures/comment_snapshots/inline.md",
                   "fixtures/expected.md", "AGENTS.md", ".github/docs.md", "docs/page.mdx", "requirements.txt",
                   "exec_script.py", "chmod_me.py", "renamed_new.py", "docs/added.md", "docs/deleted.md", "config.yaml",
                   "broken.py", "real.py"}
    assert ("rename from renamed_old.py" in captured.diff, "old mode 100644" in captured.diff,
            len(captured.diff.encode()) > 64 * 1024) == (True, True, True)
    assert (settings["host_non_behavioral"], set(review.undecided())) == (expected_skipped, fail_closed)
    for target_id, category in expected_skipped.items():
        decision = review.decisions[target_id]
        assert isinstance(decision, HostNonBehavioralDecision)
        assert (decision.category, bool(decision.evidence_refs)) == (category, True)
    # Skipping the >64 KiB lockfile keeps diff tier=1 and reduces batches to 4 -> scale=1.
    limits = settings["limits"]
    assert isinstance(limits, dict)
    assert (len(program.schedule.batches), {t for b in program.schedule.batches for t in b}, limits["scale"]) == (
        4, fail_closed, 1)
    # Review.source_text reads frozen UTF-8 blobs and fails closed on absence or escape.
    assert (review.source_text("old", "fmt.py"), review.source_text("new", "fmt.py")) == (
        "VALUE = 1\n", "# reformat\nVALUE =   1\n")
    assert (review.source_text("old", "docs/added.md"), review.source_text("new", "docs/deleted.md"),
            review.source_text("new", "../escape.py")) == (None, None, None)
    # Uncaptured subjects: LocalSubject and unfrozen WorktreeSubject fail closed; Committed/frozen Worktree work.
    uncaptured = StageInputs.capture(diff_path, ["fmt.py", "real.py"], None)
    local_subj = analyzed_subject("local", head, base_sha, diff_key, source_id="a" * 64)
    wt_subj = analyzed_subject("worktree", head, base_sha, diff_key)
    assert detect_non_behavioral_targets(uncaptured, repo, local_subj) == {}
    assert detect_non_behavioral_targets(uncaptured, repo, wt_subj) == {}
    assert list(detect_non_behavioral_targets(uncaptured, repo, wt_subj, worktree_snapshot=head)) == ["fmt.py"]
    assert list(detect_non_behavioral_targets(uncaptured, repo, review.subject)) == ["fmt.py"]
    assert TextSource(oid="0" * 40, content=b"x = 1\n").mode is None
    _assert_doc_allowlist_and_source_cache(tmp_path, monkeypatch)


async def test_all_host_non_behavioral_review_seals_complete_v3_and_renders(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """An all-host-non-behavioral change (including multi-hunk files) seals complete at v3 with zero model work."""
    monkeypatch.setattr(review_stage_inputs, "TARGET_MAX_BYTES", 160)
    middle = "".join(f"LINE_{i} = {i}\n" for i in range(25))
    base: dict[str, str | bytes] = {
        "fmt.py": f"TOP = 1\n{middle}BOTTOM = 2\n", "uv.lock": "v = 1\n",
        "ui.snap": "a\n", "docs/guide.md": "# Hi\nold\n",
    }
    feature: dict[str, str | bytes] = {
        "fmt.py": f"# top\nTOP =   1\n{middle}# bottom\nBOTTOM =   2\n", "uv.lock": "v = 2\n",
        "ui.snap": "b\n", "docs/guide.md": "# Hi\nnew\n",
    }
    repo = tmp_path / "repo"
    head = seed_feature_branch(repo, base=base, feature=feature)
    base_sha = git(repo, "rev-parse", "main")
    class _NoModelBackend:
        model = "unused"
        capabilities = BackendCapabilities(host_tools=True)

        def execute(self, *_args: object, **_kwargs: object) -> NoReturn:
            raise AssertionError("all-host-decided review must not dispatch to a model")

    unused = _NoModelBackend()
    program, _, _, _ = await _plan_captured(tmp_path, repo, base_sha, head,
                                            backends={"discovery": unused, "challenge": unused})
    fmt_targets = [t.target_id for t in program.review.inputs.targets if t.file == "fmt.py"]
    assert (len(fmt_targets), program.review.undecided(), program.schedule.batches) == (2, [], [])
    await program.dispatch(None)
    sealed = program.seal()
    assert (sealed.schema_version, sealed.terminal_result.analysis_state, sealed.terminal_result.pipeline_state,
            sealed.terminal_result.targets["host_non_behavioral"]) == (3, "complete", "completed", len(sealed.targets))
    report = render_committed_review(sealed)
    assert "Decided by the host as deterministic non-behavioral changes:" in report
    for name in ("fmt.py", "uv.lock", "ui.snap", "docs/guide.md"):
        assert f"<code>{name}</code>" in report
    summary = build_review_summary(sealed, models=ModelPolicy(ModelChoice(backend="pi"), RepoConfig()),
                                   recorder=None, delivered=0)
    assert summary.result_schema_version == 3


class _CapBackend:
    """Minimal backend stub with configurable fanout concurrency for ``CapacityGate`` tests."""

    def __init__(self, fanout_concurrency: int) -> None:
        self.capabilities = BackendCapabilities(fanout_concurrency=fanout_concurrency)


async def _advance_fanout_barriers(
    order: int, total: int, wave_cap: int, hold: int,
    barriers: tuple[anyio.Event, anyio.Event, anyio.Event],
) -> None:
    first_wave, last_wave, summary_entered = barriers
    if order == wave_cap:
        first_wave.set()
    elif order < wave_cap:
        await first_wave.wait()
    if order == total:
        last_wave.set()
    if order > total - hold:
        await summary_entered.wait()
    elif order > total - wave_cap:
        await last_wave.wait()
        await anyio.lowlevel.checkpoint()


async def _run_distinct_gate_fanout(
    ceiling: int, discovery_fanout: int, summary_fanout: int, discovery_count: int,
) -> tuple[int, int, int, int]:
    gate = CapacityGate(ceiling)
    discovery, summary = cast("Backend", _CapBackend(discovery_fanout)), cast("Backend", _CapBackend(summary_fanout))
    wave_cap, hold = gate.limit(discovery), min(gate.limit(discovery), gate.limit(summary)) - 1
    ready, first_wave, last_wave, summary_entered = anyio.Event(), anyio.Event(), anyio.Event(), anyio.Event()
    barriers = (first_wave, last_wave, summary_entered)
    active = peak = started = finished = summary_started_at = summary_finished_at = active_with_summary = 0

    async def run_discovery(batch_slot: Callable[[], AbstractAsyncContextManager[None]]) -> None:
        nonlocal active, peak, started, finished
        async with batch_slot():
            active += 1
            peak = max(peak, active)
            started += 1
            await _advance_fanout_barriers(started, discovery_count, wave_cap, hold, barriers)
            finished += 1
            active -= 1

    async def run_summary() -> None:
        nonlocal active, peak, summary_started_at, summary_finished_at, active_with_summary
        await gate.acquire_spare(summary, ready)
        try:
            active += 1
            peak = max(peak, active)
            summary_started_at, summary_finished_at, active_with_summary = started, finished, active
            summary_entered.set()
        finally:
            active -= 1
            gate.release_spare(summary)

    with anyio.fail_after(2):
        async with anyio.create_task_group() as outer:
            outer.start_soon(run_summary)
            with gate.priority_batch(discovery, discovery_count) as batch:
                ready.set()
                async with anyio.create_task_group() as group:
                    for _ in range(discovery_count):
                        group.start_soon(run_discovery, batch.slot)
    return peak, active_with_summary, summary_started_at, summary_finished_at


async def _assert_gate_challenge_overlap() -> None:
    gate = CapacityGate(10)
    summary, challenge = cast("Backend", _CapBackend(2)), cast("Backend", _CapBackend(2))
    ready = anyio.Event()
    ready.set()

    # A distinct challenge backend starting while summary holds a spare slot stays within aggregate cap 2.
    await gate.acquire_spare(summary, ready)
    active = peak = 1
    first_entered, release_summary = anyio.Event(), anyio.Event()

    async def run_challenge(batch_slot: Callable[[], AbstractAsyncContextManager[None]]) -> None:
        nonlocal active, peak
        async with batch_slot():
            active += 1
            peak = max(peak, active)
            if not first_entered.is_set():
                first_entered.set()
                await release_summary.wait()
            active -= 1

    async def release_after_first() -> None:
        nonlocal active
        await first_entered.wait()
        await anyio.lowlevel.checkpoint()
        active -= 1
        gate.release_spare(summary)
        release_summary.set()

    with anyio.fail_after(2), gate.priority_batch(challenge, 2) as batch:
        async with anyio.create_task_group() as group:
            group.start_soon(run_challenge, batch.slot)
            group.start_soon(run_challenge, batch.slot)
            group.start_soon(release_after_first)
    assert peak == 2


async def _assert_gate_saturated_waiter_cancellation(
    gate: CapacityGate, primary: Backend, challenge: Backend, summary: Backend, ready: anyio.Event,
) -> None:
    held = 0
    both_held, release_hold, waiter_started = anyio.Event(), anyio.Event(), anyio.Event()

    async def hold_slot() -> None:
        nonlocal held
        async with gate.priority_slot(primary):
            held += 1
            if held == 2:
                both_held.set()
            await release_hold.wait()

    async def waiting_priority(scope: anyio.CancelScope) -> None:
        with scope:
            waiter_started.set()
            async with gate.priority_slot(challenge):
                raise AssertionError("cancelled waiter must not acquire")

    async def waiting_spare(scope: anyio.CancelScope) -> None:
        with scope:
            await gate.acquire_spare(summary, ready)
            raise AssertionError("cancelled spare waiter must not acquire")

    async def cancel_waiters(group: anyio.abc.TaskGroup) -> None:
        p_scope, s_scope = anyio.CancelScope(), anyio.CancelScope()
        await both_held.wait()
        group.start_soon(waiting_priority, p_scope)
        group.start_soon(waiting_spare, s_scope)
        await waiter_started.wait()
        await anyio.lowlevel.checkpoint()
        p_scope.cancel()
        s_scope.cancel()
        release_hold.set()

    with anyio.fail_after(2):
        async with anyio.create_task_group() as group:
            group.start_soon(hold_slot)
            group.start_soon(hold_slot)
            group.start_soon(cancel_waiters, group)


async def _assert_gate_cancellation() -> None:
    gate = CapacityGate(10)
    primary, summary, challenge = (cast("Backend", _CapBackend(2)) for _ in range(3))
    ready, spare_entered = anyio.Event(), anyio.Event()
    ready.set()

    with anyio.CancelScope() as cancelled:
        cancelled.cancel()
        async with gate.priority_slot(primary):
            raise AssertionError("pre-cancelled priority_slot must not enter")
    with anyio.CancelScope() as cancelled:
        cancelled.cancel()
        await gate.acquire_spare(summary, ready)
        raise AssertionError("pre-cancelled acquire_spare must not acquire")
    with gate.priority_batch(primary, 3):
        pass
    await _assert_gate_saturated_waiter_cancellation(gate, primary, challenge, summary, ready)

    # Zero leaked active or waiting counts: 1 priority + 1 spare immediately overlap at cap 2.
    async def verify_spare() -> None:
        await gate.acquire_spare(summary, ready)
        spare_entered.set()
        gate.release_spare(summary)

    with anyio.fail_after(2):
        async with anyio.create_task_group() as group, gate.priority_slot(primary):
            group.start_soon(verify_spare)
            await spare_entered.wait()


async def _assert_strict_lane_order() -> None:
    """Waiters behind a held slot enter strictly CROSS -> DISCOVERY -> CHALLENGE -> STREAM_CHALLENGE -> BACKGROUND."""
    gate, backend = CapacityGate(1), cast("Backend", _CapBackend(1))
    held, release_hold, order = anyio.Event(), anyio.Event(), list[str]()

    async def holder() -> None:
        async with gate.priority_slot(backend, priority=SlotPriority.BACKGROUND):
            held.set()
            await release_hold.wait()

    async def waiter(lane: SlotPriority, started: anyio.Event) -> None:
        started.set()
        async with gate.priority_slot(backend, priority=lane):
            order.append(lane.name)

    with anyio.fail_after(2):
        async with anyio.create_task_group() as group:
            group.start_soon(holder)
            await held.wait()
            for lane in (SlotPriority.BACKGROUND, SlotPriority.STREAM_CHALLENGE, SlotPriority.CHALLENGE,
                         SlotPriority.DISCOVERY, SlotPriority.CROSS):
                started = anyio.Event()
                group.start_soon(waiter, lane, started)
                await started.wait()
            await anyio.lowlevel.checkpoint()
            release_hold.set()
    assert order == ["CROSS", "DISCOVERY", "CHALLENGE", "STREAM_CHALLENGE", "BACKGROUND"]


async def _assert_cancel_wakes_next_lane() -> None:
    """Cancelling the sole waiter in a higher lane wakes lower lanes even when no active slot is released."""
    gate = CapacityGate(2)
    narrow, wide = cast("Backend", _CapBackend(1)), cast("Backend", _CapBackend(2))
    held, release_hold = anyio.Event(), anyio.Event()
    cross_started, bg_started, bg_entered = anyio.Event(), anyio.Event(), anyio.Event()
    cross_scope = anyio.CancelScope()

    async def holder() -> None:
        async with gate.priority_slot(wide, priority=SlotPriority.DISCOVERY):
            held.set()
            await release_hold.wait()

    async def cross_waiter() -> None:
        with cross_scope:
            cross_started.set()
            async with gate.priority_slot(narrow, priority=SlotPriority.CROSS):
                raise AssertionError("cancelled CROSS waiter must not enter")

    async def bg_waiter() -> None:
        bg_started.set()
        async with gate.priority_slot(wide, priority=SlotPriority.BACKGROUND):
            bg_entered.set()

    with anyio.fail_after(2):
        async with anyio.create_task_group() as group:
            group.start_soon(holder)
            await held.wait()
            group.start_soon(cross_waiter)
            await cross_started.wait()
            await anyio.lowlevel.checkpoint()
            group.start_soon(bg_waiter)
            await bg_started.wait()
            await anyio.lowlevel.checkpoint()
            assert not bg_entered.is_set()
            cross_scope.cancel()
            await bg_entered.wait()
            release_hold.set()


async def _assert_no_barging_or_narrow_starvation() -> None:
    """Wider-cap lower lanes never barge ahead of or starve a narrower-cap CROSS waiter."""
    gate, narrow, wide = CapacityGate(10), cast("Backend", _CapBackend(2)), cast("Backend", _CapBackend(4))
    two_wide, release_w1, release_w2 = anyio.Event(), anyio.Event(), anyio.Event()
    narrow_started, cross_entered, cross_release = anyio.Event(), anyio.Event(), anyio.Event()
    barging_started, entered, active_w = anyio.Event(), list[str](), 0

    async def active_wide(gate_ev: anyio.Event) -> None:
        nonlocal active_w
        async with gate.priority_slot(wide, priority=SlotPriority.BACKGROUND):
            active_w += 1
            if active_w == 2:
                two_wide.set()
            await gate_ev.wait()

    async def waiting_narrow() -> None:
        narrow_started.set()
        async with gate.priority_slot(narrow, priority=SlotPriority.CROSS):
            entered.append("CROSS")
            cross_entered.set()
            await cross_release.wait()

    async def waiting_wide_lower() -> None:
        barging_started.set()
        async with gate.priority_slot(wide, priority=SlotPriority.BACKGROUND):
            entered.append("BACKGROUND")

    with anyio.fail_after(2):
        async with anyio.create_task_group() as group:
            group.start_soon(active_wide, release_w1)
            group.start_soon(active_wide, release_w2)
            await two_wide.wait()
            group.start_soon(waiting_narrow)
            await narrow_started.wait()
            await anyio.lowlevel.checkpoint()
            group.start_soon(waiting_wide_lower)
            await barging_started.wait()
            await anyio.lowlevel.checkpoint()
            assert entered == []
            release_w1.set()
            await cross_entered.wait()
            assert entered == ["CROSS"]
            cross_release.set()
            release_w2.set()
    assert entered == ["CROSS", "BACKGROUND"]


async def _assert_batch_close(gate: CapacityGate, wide: Backend) -> None:
    """Exiting an unentered PriorityBatch releases its reservation immediately and idempotently."""
    started, entered, ready = anyio.Event(), anyio.Event(), anyio.Event()
    ready.set()

    async def bg_slot() -> None:
        started.set()
        async with gate.priority_slot(wide, priority=SlotPriority.BACKGROUND):
            entered.set()

    with anyio.fail_after(2):
        async with anyio.create_task_group() as group:
            with gate.priority_batch(wide, 2, priority=SlotPriority.DISCOVERY) as unentered:
                group.start_soon(bg_slot)
                await started.wait()
                await anyio.lowlevel.checkpoint()
                assert not entered.is_set()
            await entered.wait()
            unentered.close()  # idempotent double close
        await gate.acquire_spare(wide, ready)
        gate.release_spare(wide)


async def _assert_batch_lane_and_close() -> None:
    """PriorityBatch(DISCOVERY) blocks strictly lower lanes until entered/closed; exhausted slot() stays safe."""
    gate, wide = CapacityGate(10), cast("Backend", _CapBackend(4))
    cross_ok, disc_ok = anyio.Event(), anyio.Event()
    stream_started, stream_entered, bg_started, bg_entered = anyio.Event(), anyio.Event(), anyio.Event(), anyio.Event()

    async def enter_slot(lane: SlotPriority, done: anyio.Event, started: anyio.Event | None = None) -> None:
        if started is not None:
            started.set()
        async with gate.priority_slot(wide, priority=lane):
            done.set()

    with anyio.fail_after(2), gate.priority_batch(wide, 2, priority=SlotPriority.DISCOVERY) as batch:
        async with anyio.create_task_group() as group:
            group.start_soon(enter_slot, SlotPriority.CROSS, cross_ok)
            group.start_soon(enter_slot, SlotPriority.DISCOVERY, disc_ok)
            await cross_ok.wait()
            await disc_ok.wait()
            group.start_soon(enter_slot, SlotPriority.STREAM_CHALLENGE, stream_entered, stream_started)
            group.start_soon(enter_slot, SlotPriority.BACKGROUND, bg_entered, bg_started)
            await stream_started.wait()
            await bg_started.wait()
            await anyio.lowlevel.checkpoint()
            assert not stream_entered.is_set()
            assert not bg_entered.is_set()
            async with batch.slot():
                assert not stream_entered.is_set()
            await anyio.lowlevel.checkpoint()
            assert not stream_entered.is_set()
            async with batch.slot():
                pass
            await stream_entered.wait()
            await bg_entered.wait()
            async with batch.slot():  # slot() when _unentered == 0 falls back cleanly without leaking counts
                pass
    await _assert_batch_close(gate, wide)


async def _assert_default_batch_lane(gate: CapacityGate, backend: Backend) -> None:
    """Default priority on priority_batch is BACKGROUND (allows BACKGROUND/STREAM_CHALLENGE, blocks acquire_spare)."""
    wide = cast("Backend", _CapBackend(4))
    stream_done, bg_done = anyio.Event(), anyio.Event()
    ready, spare_started, spare_entered = anyio.Event(), anyio.Event(), anyio.Event()
    ready.set()

    async def enter(lane: SlotPriority, done: anyio.Event) -> None:
        async with gate.priority_slot(backend, priority=lane):
            done.set()

    async def spare_task() -> None:
        spare_started.set()
        await gate.acquire_spare(wide, ready)
        spare_entered.set()
        gate.release_spare(wide)

    with anyio.fail_after(2):
        async with anyio.create_task_group() as group:
            with gate.priority_batch(wide, 1):
                group.start_soon(enter, SlotPriority.STREAM_CHALLENGE, stream_done)
                group.start_soon(enter, SlotPriority.BACKGROUND, bg_done)
                await stream_done.wait()
                await bg_done.wait()
                group.start_soon(spare_task)
                await spare_started.wait()
                await anyio.lowlevel.checkpoint()
                assert not spare_entered.is_set()
            await spare_entered.wait()


async def _assert_default_background_lane() -> None:
    """Default priority on priority_slot is BACKGROUND (yields to STREAM_CHALLENGE)."""
    gate, backend = CapacityGate(1), cast("Backend", _CapBackend(1))
    held, release_hold, order = anyio.Event(), anyio.Event(), list[str]()

    async def holder() -> None:
        async with gate.priority_slot(backend):
            held.set()
            await release_hold.wait()

    async def waiter(name: str, started: anyio.Event, lane: SlotPriority | None = None) -> None:
        started.set()
        ctx = gate.priority_slot(backend) if lane is None else gate.priority_slot(backend, priority=lane)
        async with ctx:
            order.append(name)

    with anyio.fail_after(2):
        async with anyio.create_task_group() as group:
            group.start_soon(holder)
            await held.wait()
            for name, lane in (("DEFAULT", None), ("STREAM_CHALLENGE", SlotPriority.STREAM_CHALLENGE)):
                started = anyio.Event()
                group.start_soon(waiter, name, started, lane)
                await started.wait()
            await anyio.lowlevel.checkpoint()
            release_hold.set()
    assert order == ["STREAM_CHALLENGE", "DEFAULT"]
    await _assert_default_batch_lane(gate, backend)


async def test_capacity_gate_enforces_aggregate_cap_priority_and_cancellation() -> None:
    """Distinct backends share review-wide cap and priority without leaking counts on cancellation."""
    assert await _run_distinct_gate_fanout(10, 2, 2, 5) == (2, 2, 5, 4)
    assert await _run_distinct_gate_fanout(10, 10, 10, 16) == (10, 10, 16, 7)
    assert await _run_distinct_gate_fanout(10, 2, 10, 5) == (2, 2, 5, 4)
    assert await _run_distinct_gate_fanout(10, 10, 2, 12) == (10, 2, 12, 11)
    assert CapacityGate(10).can_share(cast("Backend", _CapBackend(2)), cast("Backend", _CapBackend(2))) is True
    assert CapacityGate(10).can_share(cast("Backend", _CapBackend(10)), cast("Backend", _CapBackend(1))) is False
    assert CapacityGate(1).can_share(cast("Backend", _CapBackend(4))) is False
    await _assert_gate_challenge_overlap()
    await _assert_gate_cancellation()
    await _assert_strict_lane_order()
    await _assert_cancel_wakes_next_lane()
    await _assert_no_barging_or_narrow_starvation()
    await _assert_batch_lane_and_close()
    await _assert_default_background_lane()


def _tracking_event_cls(expected_waiters: int, all_waiters: threading.Event) -> type[threading.Event]:
    wait_lock = threading.Lock()
    waiters = 0

    class _TrackingEvent(threading.Event):
        def wait(self, timeout: float | None = None) -> bool:
            nonlocal waiters
            with wait_lock:
                waiters += 1
                if waiters == expected_waiters:
                    all_waiters.set()
            return super().wait(timeout=timeout)

    return _TrackingEvent


def _run_coalesced_wave(
    review: Review, monkeypatch: pytest.MonkeyPatch, *, fail_message: str | None,
) -> tuple[int, list[BaseException | None]]:
    """Run 10 concurrent ``Review.check()`` threads synchronized on the exact same in-flight check."""
    workers = 10
    all_waiters = threading.Event()
    start_barrier = threading.Barrier(workers + 1)
    outcomes: list[BaseException | None] = [None] * workers
    revalidate_calls = 0
    tracking_event = _tracking_event_cls(workers - 1, all_waiters)

    def gated_revalidate(self: StageInputs) -> None:
        del self
        nonlocal revalidate_calls
        revalidate_calls += 1
        assert all_waiters.wait(timeout=5.0)
        if fail_message is not None:
            raise SanctionedInputUnavailable(fail_message)

    def invoke(index: int) -> None:
        start_barrier.wait(timeout=5.0)
        try:
            review.check()
        except BaseException as exc:  # noqa: BLE001 -- verifying propagated exception identity per thread
            outcomes[index] = exc

    threads = [threading.Thread(target=invoke, args=(index,)) for index in range(workers)]
    for thread in threads:
        thread.start()
    with monkeypatch.context() as patch:
        patch.setattr(threading, "Event", tracking_event)
        patch.setattr(StageInputs, "revalidate", gated_revalidate)
        start_barrier.wait(timeout=5.0)
        for thread in threads:
            thread.join(timeout=5.0)
            assert not thread.is_alive()
    return revalidate_calls, outcomes


def test_review_check_coalesces_concurrent_flights_and_rechecks_after_tampering(
    review: Review, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Ten concurrent check() calls share one revalidate() flight; post-flight tampering fails closed."""
    calls, outcomes = _run_coalesced_wave(review, monkeypatch, fail_message=None)
    assert (calls, outcomes) == (1, [None] * 10)

    fail_calls, fail_outcomes = _run_coalesced_wave(review, monkeypatch, fail_message="tampered diff")
    assert fail_calls == 1
    assert all(isinstance(err, SanctionedInputUnavailable) and "tampered diff" in str(err) for err in fail_outcomes)
    assert len({id(err) for err in fail_outcomes}) == 10

    (review.root / "api.py").write_text("VALUE = 999\n")
    with pytest.raises(SanctionedInputUnavailable, match="captured source changed"):
        review.check()


async def test_enrichments_resolve_summary_charges_spent_calls_on_discard(review: Review) -> None:
    """Background summary calls are charged onto the enrichment ledger even when the summary is discarded."""
    built = BuiltChangeSummary(
        overview="Updates VALUE in api.py.",
        key_changes=["Sets VALUE to zero in api.py."],
        files=[SummaryFile(path="api.py", added_lines=1, removed_lines=1, binary=False, description="Changes VALUE.")],
        total_files=1,
        generator=Scorer(id="model", model="m"),
    )
    ledger = BudgetLedger("test", deadline=clock.monotonic() + 60.0, limit=5)
    enrichments = Enrichments(review, {}, {}, ledger, {}, frozenset({"change_summary"}), {}, {})

    async def failed_summary() -> tuple[BuiltChangeSummary | None, int]:
        return None, 2

    await enrichments.run(summary=failed_summary)
    assert (review.change_summary, ledger.charged, ledger.remaining_tool_calls) == (None, 2, 3)

    async def over_budget_summary() -> tuple[BuiltChangeSummary | None, int]:
        return built, 4

    await enrichments.run(summary=over_budget_summary)
    assert (review.change_summary, ledger.charged, ledger.remaining_tool_calls) == (None, 5, 0)

    expired_ledger = BudgetLedger("test", deadline=clock.monotonic(), limit=5)
    expired = Enrichments(review, {}, {}, expired_ledger, {}, frozenset({"change_summary"}), {}, {})

    async def late_summary() -> tuple[BuiltChangeSummary | None, int]:
        return built, 1

    await expired.run(summary=late_summary)
    assert (review.change_summary, expired_ledger.charged, expired_ledger.remaining_tool_calls) == (None, 1, 4)

    ok_ledger = BudgetLedger("test", deadline=clock.monotonic() + 60.0, limit=5)
    ok = Enrichments(review, {}, {}, ok_ledger, {}, frozenset({"change_summary"}), {}, {})

    async def ok_summary() -> tuple[BuiltChangeSummary | None, int]:
        return built, 2

    await ok.run(summary=ok_summary)
    assert (review.change_summary, ok_ledger.charged, ok_ledger.remaining_tool_calls) == (built, 2, 3)


async def test_scheduler_dispatch_phase_scope_records_stop_outcomes(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Non-raising stops, missing output, and cleanup failure emit timed_out/failed, never succeeded."""
    cases: tuple[tuple[object, str, str], ...] = (
        (Stopped(StopRecord(code=ReasonCode.HOST_WALL_BUDGET_EXHAUSTION, owner="d")), "timed_out", "timed_out"),
        (Stopped(StopRecord(code=ReasonCode.HOST_TOOL_BUDGET_EXHAUSTION, owner="d")), "failed", "domain_failure"),
        (Completed("unsubmitted"), "failed", "domain_failure"),
        ("cleanup_failed", "failed", "domain_failure"),
    )
    next_result: list[object] = [None]

    async def fake_run_agent(*_args: object, host_tools: HostToolBinding, **_kwargs: object) -> object:
        if next_result[0] == "cleanup_failed":
            payload: dict[str, Any] = {"targets": _reviewed("api.py", "caller.py"), "claims": []}
            async with host_tools.attempt(HostToolEndpoint):
                host_tools.admit("c1", "structured_output", payload, terminal=True)
                host_tools.submit("c1", payload)
            host_tools.native_settled = True
            host_tools.cleanup_complete = False
            return Completed("accepted-without-cleanup")
        if isinstance(next_result[0], Completed):
            host_tools.native_settled = host_tools.cleanup_complete = True
        return next_result[0]

    monkeypatch.setattr("daydream.agent.run_agent", fake_run_agent)
    base = _make_review(tmp_path)
    fake = create_backend("claude", model="fake")
    cfg: dict[str, Any] = {"pipeline": {"reviewer_investigation_budget_s": 120, "reviewer_tool_call_budget": 20},
                          "strategies": {"discovery": "Find.", "challenge": "Judge."}}
    async with make_recorder(tmp_path, run_flow=DaydreamRunFlow.COMMITTED_REVIEW) as recorder:
        for index, (result, expected_status, expected_reason) in enumerate(cases):
            next_result[0] = result
            case_review = Review(base.inputs, f"run_{index}", base.subject, root=base.root)
            now = clock.monotonic()
            schedule = Schedule(
                case_review, {"discovery": fake, "challenge": fake}, cfg,
                ReviewPlan(run_id=case_review.run_id, subject=case_review.subject,
                           change=ReviewChange(tmp_path / "diff.patch", list(case_review.files)), started=now),
                System1Hooks(None, {}),
                Window(started=now, deadline=now + 120.0, tool_calls=20, batches=[("api.py", "caller.py")]))
            before = len(recorder.phase_event_summaries())
            await schedule.run(recorder)
            ends = [e for e in recorder.phase_event_summaries()[before:]
                    if e["event"] == "phase_end" and e.get("metadata") == {"stage": "committed-discovery"}]
            assert ends
            assert all((e["status"], e["reason_code"]) == (expected_status, expected_reason) for e in ends)
            if result == "cleanup_failed" or isinstance(result, Completed):
                assert isinstance(record := case_review.log[-1], AttemptRecord)
                assert record.stop is not None
                expected_code = (ReasonCode.BACKEND_FAILURE if result == "cleanup_failed"
                                 else ReasonCode.MISSING_OUTPUT)
                assert (record.stop.code, record.settled) == (expected_code, result == "cleanup_failed")


async def test_enrichments_phase_scope_records_stops_and_preserves_fork_aborted(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Enrichment judges record stop outcomes on phase_end and preserve fork-aborted semantics."""
    review = _make_review(tmp_path)
    review.unfinished = lambda: False  # type: ignore[method-assign]
    review.investigated = lambda: True  # type: ignore[method-assign]
    fake = create_backend("claude", model="fake")
    diff_by_file = {t.file: review.inputs.diffs[t.target_id] for t in review.inputs.targets}
    results_by_phase: dict[str, object] = {}

    async def fake_run_agent(*_args: object, phase: DaydreamPhase, **_kwargs: object) -> object:
        if (rec := get_current_recorder()) is not None:
            async with rec.invocation(phase=phase) as inv:
                observe_text_and_result(inv, "judge-step")
        if isinstance(val := results_by_phase[phase.value], BaseException):
            raise val
        return val

    monkeypatch.setattr("daydream.agent.run_agent", fake_run_agent)
    async with make_recorder(tmp_path, run_flow=DaydreamRunFlow.COMMITTED_REVIEW) as recorder:
        async with phase_scope(DaydreamPhase.REVIEW, stage="none-stop") as none_scope:
            finish_phase_for_stop(none_scope, None)
        assert recorder.phase_event_summaries()[-1]["status"] == "succeeded"

        for outcome, expected in (
            (Stopped(StopRecord(code=ReasonCode.HOST_TOOL_BUDGET_EXHAUSTION, owner="r")), ("failed", "domain_failure")),
            (Completed("no-submit"), ("failed", "domain_failure")),
        ):
            results_by_phase[DaydreamPhase.CHALLENGE.value] = outcome
            before = len(recorder.phase_event_summaries())
            await Enrichments(
                review, {"discovery": fake, "challenge": fake}, {},
                BudgetLedger("t", deadline=clock.monotonic() + 60.0, limit=20), {}, frozenset({"risk"}),
                diff_by_file, {}).run()
            ends = [e for e in recorder.phase_event_summaries()[before:]
                    if e["event"] == "phase_end" and e.get("metadata") == {"stage": "committed-risk"}]
            assert [(e["status"], e["reason_code"]) for e in ends] == [expected]

        results_by_phase[DaydreamPhase.CHALLENGE.value] = Stopped(
            StopRecord(code=ReasonCode.HOST_WALL_BUDGET_EXHAUSTION, owner="r"))
        results_by_phase[DaydreamPhase.REVIEW.value] = RuntimeError("fork boom")
        await Enrichments(
            review, {"discovery": fake, "challenge": fake}, {},
            BudgetLedger("t", deadline=clock.monotonic() + 60.0, limit=20), {}, frozenset({"risk", "change_summary"}),
            diff_by_file, {}).run()

    root = read_trajectory(recorder.path)
    forks = {s["descriptor"]: read_trajectory(tmp_path / ".daydream" / s["sibling_trajectory_ref"])
             for s in root["extra"]["subtrajectories"] if "sibling_trajectory_ref" in s}
    risk_end = next(e for e in forks["committed-risk"]["extra"]["phase_events"] if e["event"] == "phase_end")
    summary_end = next(e for e in forks["committed-summary"]["extra"]["phase_events"] if e["event"] == "phase_end")
    assert (risk_end["status"], risk_end["reason_code"]) == ("timed_out", "timed_out")
    assert (summary_end["status"], summary_end["reason_code"]) == ("failed", "uncaught_exception")
    assert forks["committed-summary"]["extra"]["partial"] is True
    assert forks["committed-risk"]["extra"].get("partial") is None

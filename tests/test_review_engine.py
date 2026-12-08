"""Review state contracts: admission, claim revisions, fresh challenge, navigation, sealing, rendering, results."""

from __future__ import annotations

import copy
import hashlib
import json
from contextlib import asynccontextmanager
from typing import TYPE_CHECKING, Any

import pytest
from pydantic import ValidationError

from daydream import clock, first_message_context, review_engine
from daydream.committed_review_model import (
    BuiltChangeSummary,
    Scorer,
    SummaryFile,
)
from daydream.git.snapshot import capture_source
from daydream.host_tools import HostToolBinding, HostToolEndpoint, HostToolFatal, HostToolRejected
from daydream.repo_config import RepoConfig
from daydream.review_budget import BudgetLedger, ReasonCode, StopRecord, reason_for_exception
from daydream.review_engine import Review
from daydream.review_enrichments import scored_confidence
from daydream.review_output import (
    build_review_summary,
    findings_line,
    render_committed_review,
    render_github_review_context,
    write_committed_review_output,
)
from daydream.review_planning import UNDECIDED_REASON, seal
from daydream.review_result import (
    analyzed_subject,
    item_source_uids,
    render_review_warnings,
    review_warnings,
    stamp_item_uids,
    validate_terminal_result,
)
from daydream.review_stage_inputs import StageInputs
from daydream.run_spec import ModelChoice, ModelPolicy
from tests.harness.fake_clock import FakeClock
from tests.harness.git_helpers import git, seed_feature_branch
from tests.harness.review_result import terminal_result

if TYPE_CHECKING:
    from collections.abc import AsyncIterator, Callable
    from pathlib import Path

    from daydream.committed_review_model import Claim, Settings
    from daydream.first_message_context import Navigator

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
    """One discovery attempt reviewing every text target and proposing *claims*; their UIDs."""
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
    assert review.decisions["logo.bin"].status == "host_binary"
    assert review.undecided() == ["api.py", "caller.py"]
    async with _attempt(review, "discovery", ("api.py", "caller.py")) as binding:
        foreign = {"source_id": _source(review, "caller.py"), "basis": "supplied_diff", "source_range": None}
        wide = {"source_id": _source(review, "api.py"), "basis": "supplied_diff",
                "source_range": {"start": 1, "end": 9}}
        bad = {"targets": [*_reviewed("api.py"), *_reviewed("logo.bin"),
                           *_reviewed("caller.py", evidence_refs=[foreign, wide])],
               "claims": [_claim(review, file="unchanged.py"), _claim(review, line=7),
                          _claim(review, revision=3),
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
                         "source_range allowed 1..2"):
            assert expected in message
        assert review.undecided() == ["api.py", "caller.py"]
        assert review.claims == {}
        assert not (review.root / "pwned").exists()
        # The rejection reopens authority: a corrected batch installs as a whole.
        accepted = _submit(binding, {"targets": [*_reviewed("api.py"), {
            "target_id": "caller.py", "status": "not_reviewed", "reason": "Out of time.", "evidence_refs": []}],
            "claims": [_claim(review)]})
    assert accepted["admitted"] == {"decisions": 2, "claims": [{"uid": "run:claim:1", "revision": 1}]}
    assert accepted["progress"] == {"decided": 2, "total": 2, "next_undecided": [], "pending_challenge": 1}
    claim = review.claims["run:claim:1"]
    assert (claim.item_uid, claim.id, claim.disposition, claim.attempt_id) == ("run:item:1", 1, "unresolved",
                                                                              "attempt:1")
    assert review.decisions["caller.py"].status == "not_reviewed"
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
    assert "already states exactly this claim" in str(restated.value)
    assert "revise a claim assigned to this work" in str(restated.value)


async def test_incremental_admission_survives_a_later_refused_batch(review: Review) -> None:
    """Progressive review_admit installs each valid batch; a later refusal leaves earlier admissions in place."""
    async with _attempt(review, "discovery", ("api.py", "caller.py"), incremental=True) as binding:
        first = _tool(binding, "review_admit", {"targets": _reviewed("api.py"), "claims": [_claim(review)]})
        assert first["final"] is False
        assert first["progress"]["next_undecided"] == ["caller.py"]
        with pytest.raises(HostToolRejected, match="already decided"):
            _tool(binding, "review_admit", {"targets": _reviewed("api.py", "caller.py"), "claims": []})
        assert review.undecided() == ["caller.py"]
        assert list(review.claims) == ["run:claim:1"]
        # What the earlier tries installed is what a retry's first message reports.
        assert review.admitted("attempt:1")["undecided_targets"] == ["caller.py"]
        final = _submit(binding, {"targets": _reviewed("caller.py"), "claims": []})
    assert final["final"] is True
    assert review.undecided() == []


async def test_semantic_revision_resets_challenge_and_only_a_fresh_context_settles_it(review: Review) -> None:
    """A title edit keeps the revision; a semantic edit needs another context."""
    (uid,) = await _discover(review, _claim(review))
    claim = review.claims[uid]
    # A challenge revising the claim's grounds judged revision 1; the new revision is pending again.
    revised = _claim(review, uid=uid, revision=1, grounds="The caller divides on every request.")
    accepted = await _challenge(review, [_verdict(claim)], [revised])
    assert accepted["admitted"]["claims"] == [{"uid": uid, "revision": 2}]
    claim = review.claims[uid]
    assert (claim.revision, claim.disposition, claim.revised_by) == (2, "unresolved", "attempt:2")
    # The revising context cannot judge its own revision: it holds only revision 1.
    with pytest.raises(ValueError, match="pending revisions"):
        review.plan("challenge", claims=[{uid: 1}])
    accepted = await _challenge(review, [_verdict(claim)], [_claim(review, uid=uid, revision=2, title="Renamed",
                                                                   grounds="The caller divides on every request.")])
    claim = review.claims[uid]
    assert accepted["admitted"]["claims"] == []
    assert (claim.revision, claim.title, claim.disposition) == (
        2, "Renamed", "confirmed")
    assert claim.judged_fresh()
    assert [f.uid for f in review.findings()] == [uid]
    # Severity normalization to the calibrated level keeps a confirmed revision; any other severity resets it.
    (second,) = await _discover_more(review, _claim(review, file="caller.py", title="Caller fails"))
    review.calibrated[(second, 1)] = "high"
    pending = review.claims[second]
    await _challenge(review, [_verdict(pending)], [_claim(review, uid=second, revision=1, file="caller.py",
                                                          title="Caller fails", severity="high")])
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
        with pytest.raises(HostToolRejected, match="name another retained claim"):
            _submit(binding, {"claims": [], "verdicts": [_verdict(one, "duplicate", duplicate_of=second),
                                                         _verdict(two, "duplicate", duplicate_of=first)]})
        with pytest.raises(HostToolRejected, match="at its current revision at most once"):
            _submit(binding, {"claims": [], "verdicts": [_verdict(two), _verdict(two, "rejected"),
                                                         {**_verdict(one), "revision": 2}]})
        with pytest.raises(HostToolRejected, match="retain substantive counterevidence"):
            _submit(binding, {"claims": [], "verdicts": [_verdict(two, grounds=" ")]})
        _submit(binding, {"claims": [], "verdicts": [_verdict(two, "duplicate", duplicate_of=first)]})
    assert review.claims[second].disposition == "duplicate"
    assert [c.uid for c in review.pending()] == [first]
    # The claim a duplicate restates cannot in turn be called a duplicate of it.
    with pytest.raises(HostToolRejected, match="not itself its duplicate"):
        await _challenge(review, [_verdict(one, "duplicate", duplicate_of=second)])
    assert review.findings() == []


async def test_capacity_authority_and_input_integrity_end_admission(
    review: Review, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Byte capacities refuse correctably; closed authority and changed captured input end the invocation."""
    monkeypatch.setattr(review_engine, "SUBMISSION_MAX_BYTES", 256)
    async with _attempt(review, "discovery", ("api.py",)) as binding:
        with pytest.raises(HostToolRejected, match="256"):
            _submit(binding, {"targets": _reviewed("api.py"), "claims": [_claim(review)]})
        monkeypatch.setattr(review_engine, "SUBMISSION_MAX_BYTES", 128 * 1024)
        monkeypatch.setattr(review_engine, "CLAIMS_MAX_BYTES", 64)
        with pytest.raises(HostToolRejected, match="shared byte capacity"):
            _submit(binding, {"targets": _reviewed("api.py"), "claims": [_claim(review)]})
        monkeypatch.setattr(review_engine, "CLAIMS_MAX_BYTES", 512 * 1024)
        # The closed attempt released its target to later work.
        attempt_id = "attempt:1"
    assert review.owners == {}
    assert review.undecided() == ["api.py", "caller.py"]
    with pytest.raises(ValueError, match="already opened"):
        review.open(attempt_id, budget=BudgetLedger("test", deadline=200.0), reserves=None, incremental=False)
    (follow_up,) = review.plan("follow_up", [["api.py"]])
    binding, _ = review.open(follow_up, budget=BudgetLedger("test", deadline=200.0, limit=10), reserves=None,
                             incremental=False)
    async with binding.attempt(HostToolEndpoint):
        (review.root / "api.py").write_text("VALUE = 2\n")
        with pytest.raises(HostToolFatal) as fatal:
            _submit(binding, {"targets": _reviewed("api.py"), "claims": []})
    assert fatal.value.code == "input_unavailable"
    assert review.undecided() == ["api.py", "caller.py"]
    review.close(follow_up)
    assert not binding.authority_open
    assert binding.fatal_error is fatal.value


def _lookup(nav: Navigator, **selector: str | None) -> dict[str, Any]:
    page: dict[str, Any] = nav.lookup(_query(**selector))
    return page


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
    assert content == review.inputs.diffs["wide.py"].encode()
    assert (first["status"], first["page"]["content_sha256"]) == ("partial", hashlib.sha256(content).hexdigest())
    assert (first["target"]["file"], first["target"]["decided"]) == ("wide.py", None)
    assert _read_all(nav, historical_context="title")[1] == "Fix ☃".encode()
    assert _lookup(nav, path="wide.py")["entries"][0]["target_id"] == "wide.py"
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
    assert (len(review.decisions), len(review.owners), len(review.claims)) == (0, 0, 0)
    assert not (review.root / "pwned").exists()


def _stop(code: ReasonCode, owner: str = "committed:discovery") -> StopRecord:
    return StopRecord(code=code, owner=owner)


@pytest.mark.parametrize("outcome", ["complete", "incomplete", "failed", "host-only", "no-diff"])
async def test_seal_derives_truthful_coverage_from_typed_evidence(tmp_path: Path, outcome: str) -> None:
    """Sealing names unfinished work by reason code and keeps admitted findings whatever the outcome."""
    files = {"no-diff": [], "host-only": ["logo.bin"], "failed": ["api.py", "caller.py"]}.get(outcome)
    review = _make_review(tmp_path, files=files)
    requested = frozenset({"risk", "change_summary"})
    if outcome in {"complete", "incomplete"}:
        (uid,) = await _discover(review, _claim(review))
        if outcome == "complete":
            await _challenge(review, [_verdict(review.claims[uid])])
            review.confidence = scored_confidence(3, review.findings(), Scorer(id="model", model="m"))
        else:
            # The challenge stopped before judging: its claim stays pending, the decided targets stay decided.
            (attempt_id,) = review.plan("challenge", claims=[{uid: 1}])
            review.finish(attempt_id, _stop(ReasonCode.HOST_TOOL_BUDGET_EXHAUSTION, "committed:challenge"),
                          settled=False, allocation=None)
    elif outcome == "failed":
        (attempt_id,) = review.plan("discovery", [["api.py", "caller.py"]])
        review.finish(attempt_id, _stop(ReasonCode.BACKEND_FAILURE), settled=False, allocation=4)
    sealed = seal(review, {}, projection_valid=True, requested=requested, immutable_input=None)
    terminal = sealed.terminal_result
    with pytest.raises(ValueError, match="already sealed"):
        seal(review, {}, projection_valid=True, requested=requested, immutable_input=None)
    expected = {
        "complete": ("complete", "completed", [], "scored", "scorer_unavailable", "generation_failed"),
        "incomplete": ("incomplete", "failed", ["host_tool_budget_exhaustion"], "incomplete_coverage",
                       "incomplete_coverage", "generation_failed"),
        "failed": ("failed", "failed", ["backend_failure", "coverage_unknown"], "incomplete_coverage",
                   "incomplete_coverage", "generation_failed"),
        "host-only": ("complete", "completed", [], "nothing_reviewed", "nothing_reviewed", "generation_failed"),
        "no-diff": ("complete", "completed", [], "nothing_reviewed", "nothing_reviewed", "no_changes"),
    }[outcome]
    confidence = sealed.confidence.kind if outcome == "complete" else getattr(sealed.confidence, "reason", None)
    assert (terminal.analysis_state, terminal.pipeline_state, terminal.reason_codes, confidence,
            getattr(sealed.risk, "reason", None), getattr(sealed.change_summary, "reason", None)) == expected
    if outcome == "no-diff":
        assert list(terminal.phases) == ["no_diff"]
        assert terminal.phases["no_diff"].noop
    if outcome == "incomplete":
        # Truthful incomplete coverage: the admitted claim and decisions survive the stopped challenge.
        assert [c.disposition for c in sealed.claims] == ["unresolved"]
        assert terminal.targets["reviewed"] == 2
        assert terminal.phases["discovery"].status == "complete"
        assert terminal.cause is not None
    if outcome == "failed":
        assert {d.reason for d in sealed.decisions.values() if d.status == "not_reviewed"} == {UNDECIDED_REASON}


async def test_seal_requires_an_accepted_cross_assignment_and_a_valid_projection(review: Review) -> None:
    await _discover(review)
    decomposed: Settings = {"assignment_policy": {"decomposed": True}}
    sealed = seal(review, decomposed, projection_valid=False, requested=frozenset(), immutable_input=None)
    terminal = sealed.terminal_result
    assert terminal.phases["cross_assignment"].reason_codes == ["evidence_incomplete"]
    assert terminal.phases["challenge"].status == "incomplete"
    assert terminal.analysis_state == "failed"
    assert "malformed_artifact" in terminal.reason_codes
    assert (sealed.risk.kind, getattr(sealed.risk, "reason", None)) == ("unrated", "not_requested")
    assert getattr(sealed.change_summary, "reason", None) == "not_requested"


async def test_rendered_report_and_summary_present_every_disposition(review: Review, tmp_path: Path) -> None:
    """The report shows findings, concerns, host decisions, unfinished work and an escaped change summary."""
    first, second, third = await _discover(review, _claim(review), _claim(review, file="caller.py", title="<b>X</b>"),
                                           _claim(review, title="Unjudged", claim="Other."))
    await _challenge(review, [_verdict(review.claims[first]), _verdict(review.claims[second], "rejected")])
    review.change_summary = BuiltChangeSummary(
        overview="Sets <zero>.", key_changes=["Zero & one."], total_files=4, generator=Scorer(id="model", model="m"),
        files=[SummaryFile(path="logo.bin", added_lines=0, removed_lines=0, binary=True, description="Logo.")])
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
    assert summary.counts["claims"] == {"proposed": 3, "confirmed": 1, "rejected": 1, "unresolved": 1}
    assert summary.budget_stops == {ReasonCode.HOST_WALL_BUDGET_EXHAUSTION: 1}
    paths = {name: tmp_path / name for name in ("report.md", "result.json", "summary.json")}
    write_committed_review_output(None, sealed, report_path=paths["report.md"], result_path=paths["result.json"],
                                  summary=summary, summary_path=paths["summary.json"])
    assert (json.loads(paths["result.json"].read_text()), paths["report.md"].read_text()) == (sealed.to_dict(), report)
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
    assert (StopRecord.of(error, "pipeline").error or {}).get("category", "") is None


def test_item_identities_survive_renumbering_and_name_their_sources() -> None:
    # A minted item identity never repeats one that an item already carries out of position.
    items: list[dict[str, Any]] = [{"id": 1}, {"id": 2, "item_uid": "item:1"}, {"id": 3}]
    stamp_item_uids(items)
    assert [item["item_uid"] for item in items] == ["item:2", "item:1", "item:3"]
    assert item_source_uids({"uid": "own", "source_uids": ["python:1", "", None, "python:1"]}) == ["python:1"]
    assert item_source_uids({"uid": "own", "source_uids": []}) == ["own"]
    assert item_source_uids({}) == []

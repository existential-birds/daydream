"""Strict current findings envelopes, atomic writes, and production Phase A exports."""

import copy
import hashlib
import json
from pathlib import Path
from typing import TYPE_CHECKING, Any, cast

import pytest

from daydream.committed_review_model import (
    HOST_STATUSES,
    AssignedRef,
    Claim,
    ClaimPayload,
    ConfirmedVerdict,
    LineRange,
    ReviewedDecision,
    SealedReview,
)
from daydream.findings import (
    FINDINGS_SCHEMA_VERSION,
    IMMUTABLE_FINDINGS_SCHEMA_VERSION,
    IMMUTABLE_RULES_FINDINGS_SCHEMA_VERSION,
    MAX_ARTIFACT_BYTES,
    RULES_FINDINGS_SCHEMA_VERSION,
    FindingsValidationError,
    Handoff,
    build_committed_findings_artifact,
    build_findings_artifact,
    committed_export_reserve_bytes,
    committed_finding_bytes,
    committed_finding_item,
    load_findings_artifact,
    write_findings_artifact,
)
from daydream.fix.models import ExecutionKey, PackageFacts, TestPassed
from daydream.git.repo import GitRepo
from daydream.git.snapshot import capture_source
from daydream.host_tool_state import HostToolRejected
from daydream.host_tools import HostToolEndpoint
from daydream.json_utils import canonical_json
from daydream.repository_rules import validate_repository_rules
from daydream.review_budget import BudgetLedger, ReasonCode, StopRecord
from daydream.review_diagram import UnavailableDiagram
from daydream.review_engine import Review
from daydream.review_enrichment_models import UnavailableChangeSummary, UnratedRisk, UnscoredConfidence
from daydream.review_planning import seal
from daydream.review_publish.models import PRInfo, ReviewFinding, placement_entry, render_run_info
from daydream.review_publish.placement import place_findings
from daydream.review_result import AnalyzedSubject, PhaseOutcome, TerminalResult, analyzed_subject
from daydream.review_stage_inputs import StageInputs
from tests.harness.git_helpers import git, seed_feature_branch
from tests.harness.review_result import findings_artifact, terminal_result

if TYPE_CHECKING:
    import os

_FINDING = {"fingerprint": "f" * 64, "path": "a.py", "line": 12, "placement": "inline", "title": "T", "body": "B",
            "severity": "high", "confidence": "HIGH"}  # fmt: skip


def _load(path: Path, *, head_sha: str = "h" * 40) -> Any:  # noqa: ANN401 -- FindingsArtifact or a raised error
    return load_findings_artifact(path, expected_repo="o/r", expected_pr_number=7, expected_head_sha=head_sha)


def immutable_findings_artifact(findings: list[dict[str, Any]] | None = None, *,
                                state: str = "complete") -> dict[str, Any]:
    """A trusted synthetic input keeps original PR commits outside local attribution."""
    immutable: dict[str, Any] = {
        "schema_version": 1,
        "provenance": {"repository": "o/r", "pr_number": 7, "head_sha": "a" * 40, "requested_base_sha": "b" * 40,
                       "comparison_base_sha": "c" * 40, "title": "Historical PR title", "body": "Historical PR body",
                       "context": ""},
        "materialization": {"kind": "synthetic", "head_sha": "1" * 40, "requested_base_sha": "2" * 40,
                            "comparison_base_sha": "2" * 40, "head_tree_sha": "3" * 40, "comparison_tree_sha": "4" * 40,
                            "review_diff_key": "6" * 64, "bundle_sha256": "7" * 64},
    }  # fmt: skip
    terminal = terminal_result(state, head_sha=immutable["materialization"]["head_sha"])
    terminal["analyzed_revision"].update(kind="immutable", merge_base_sha="2" * 40, diff_key="6" * 64)
    return findings_artifact(findings or [], schema_version=IMMUTABLE_FINDINGS_SCHEMA_VERSION, head_sha="a" * 40,
                             terminal_result=terminal, immutable_input=immutable)  # fmt: skip


def test_failed_writes_never_replace_prior_output(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Schema, coverage, binding, size and serialization failures leave prior bytes and no staging file."""
    write_findings_artifact(tmp_path / "valid.json", immutable_findings_artifact())
    mutations: list[Any] = [
        lambda a: a.update(head_sha="d" * 40),
        lambda a: a["terminal_result"]["analyzed_revision"].update(merge_base_sha="d" * 40),
        lambda a: a.pop("immutable_input"),
        lambda a: a.pop("terminal_result"),
        lambda a: a["terminal_result"]["analyzed_revision"].update(kind="worktree"),
        lambda a: a["terminal_result"].pop("phases"),
        lambda a: a.update(review_context={"verification": {"status": "?", "value": None}, "author_reported": None}),
        lambda a: a.update(findings=[_FINDING], terminal_result=terminal_result("failed", projection_valid=False)),
        lambda a: a.update(run_info="é" * (MAX_ARTIFACT_BYTES // 2)),
    ]
    path = tmp_path / "prior.json"
    path.write_bytes(b"prior completed output")
    for index, mutate in enumerate(mutations):
        artifact = immutable_findings_artifact() if index < 3 else findings_artifact()
        mutate(artifact)
        with pytest.raises(FindingsValidationError):
            write_findings_artifact(path, artifact)
        assert path.read_bytes() == b"prior completed output"
    with monkeypatch.context() as serializer:
        serializer.setattr(json, "dumps", lambda *_a, **_k: (_ for _ in ()).throw(ValueError("cannot serialize")))
        with pytest.raises(FindingsValidationError):
            write_findings_artifact(path, findings_artifact())
    assert path.read_bytes() == b"prior completed output"
    assert not list(tmp_path.glob("*.tmp"))


def test_coverage_notice_and_untrusted_input_rejection(tmp_path: Path) -> None:
    path = tmp_path / "artifact.json"
    write_findings_artifact(path, findings_artifact([_FINDING]))
    loaded = _load(path)
    assert loaded.analysis_complete
    assert loaded.coverage_notice == ()
    assert loaded.findings[0].posted_line == 12
    with pytest.raises(FindingsValidationError, match="head_sha"):
        _load(path, head_sha="d" * 40)
    path.write_text(json.dumps(findings_artifact(terminal_result=terminal_result("incomplete"))))
    assert _load(path).coverage_notice == (
        "Review analysis is incomplete; required coverage was not completed (backend_failure).",
    )
    # Truncated, too deeply nested, unencodable, and earlier-release (schema 2) artifacts are never read as current.
    earlier = json.dumps(findings_artifact([{**_FINDING, "is_cross_stack": False}], schema_version=2))
    unencodable = json.dumps(findings_artifact(run_info="\ud800"))
    for raw, message in (('{"schema_version": 2', "parse"), ("[" * 2000 + "0" + "]" * 2000, "artifact"),
                         (unencodable, "encoding"), (earlier, "version 2")):  # fmt: skip
        path.write_text(raw)
        with pytest.raises(FindingsValidationError, match=message):
            _load(path)
    path.write_bytes(b"\xff")
    with pytest.raises(FindingsValidationError, match="read failed"):
        _load(path)


def test_oversized_input_is_bounded_before_parsing(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    path = tmp_path / "invalid.json"
    path.write_text("[" + " " * MAX_ARTIFACT_BYTES)
    with monkeypatch.context() as unparsed:
        unparsed.setattr(json, "loads", lambda *_a, **_k: pytest.fail("Oversized raw input reached JSON parsing"))
        with pytest.raises(FindingsValidationError, match="size"):
            _load(path)
    path.write_text("{}")
    real_stat, real_open, read_sizes = Path.stat, Path.open, list[int]()

    def grow_after_stat(self: Path, *args: Any, **kwargs: Any) -> os.stat_result:  # noqa: ANN401
        metadata = real_stat(self, *args, **kwargs)
        if self == path:
            self.write_bytes(b"x" * (MAX_ARTIFACT_BYTES + 1))
        return metadata

    def observed_open(self: Path, *args: Any, **kwargs: Any) -> Any:  # noqa: ANN401
        stream: Any = real_open(self, *args, **kwargs)
        read = stream.read

        def observed_read(size: int = -1) -> bytes:
            read_sizes.append(size)
            return bytes(read(size))

        stream.read = observed_read
        return stream

    monkeypatch.setattr(Path, "stat", grow_after_stat)
    monkeypatch.setattr(Path, "open", observed_open)
    with pytest.raises(FindingsValidationError, match="size"):
        _load(path)
    assert read_sizes == [MAX_ARTIFACT_BYTES + 1], "Bound the actual read before decode or parsing"


def _size(artifact: dict[str, Any]) -> int:
    return len((json.dumps(artifact, separators=(",", ":"), ensure_ascii=False) + "\n").encode("utf-8"))


def test_optional_context_fits_remaining_budget_without_changing_findings(
        tmp_path: Path, caplog: pytest.LogCaptureFixture, monkeypatch: pytest.MonkeyPatch) -> None:
    """Optional context and warnings cannot block a valid canonical handoff or weaken its byte cap."""
    key = ExecutionKey(session_id="s", argv=("uv", "run", "pytest"), tree_key="t", head_sha="h" * 40,
                       package=PackageFacts(runner="uv", interpreter=None, config_digest="d" * 64))  # fmt: skip
    verdict = {"runs": [TestPassed(key=key, output_tree_key="t").model_dump(mode="json")]}
    context: dict[str, Any] = {
        "verification": {"status": "available", "value": {"test-verdict.json": verdict}},
        "author_reported": {"source": "pull_request_body", "head_sha": "h" * 40, "body": "b" * 4096,
                            "truncated": True}}  # fmt: skip
    valid = findings_artifact([_FINDING])
    # Trim: dropping the author's prose alone fits, and verification survives.
    trimmed = valid | {"review_context": context | {"author_reported": None}}
    with monkeypatch.context() as capped:
        capped.setattr("daydream.findings.MAX_ARTIFACT_BYTES", _size(trimmed))
        write_findings_artifact(tmp_path / "trimmed.json", valid | {"review_context": copy.deepcopy(context)})
    assert json.loads((tmp_path / "trimmed.json").read_text()) == trimmed
    # Omit: core exactly fills the cap, so all optional context is dropped without mutating the input.
    core = valid | {"run_info": ""}
    core["run_info"] = "x" * (MAX_ARTIFACT_BYTES - _size(core))
    path = tmp_path / "fitted.json"
    write_findings_artifact(path, core | {"review_context": context})
    assert path.stat().st_size == MAX_ARTIFACT_BYTES
    assert json.loads(path.read_text()) == core
    assert _load(path).analysis_complete
    assert context["author_reported"] is not None
    assert "Optional review context omitted" in caplog.text
    # Warnings go last, only while still over.
    warned: dict[str, Any] = core | {"review_warnings": ["challenge: host_wall_budget_exhaustion"]}
    fits = warned | {"run_info": core["run_info"][_size(warned) - _size(core) :]}
    write_findings_artifact(path, fits | {"review_context": context})
    assert json.loads(path.read_text()) == fits
    write_findings_artifact(path, warned | {"review_context": context})
    assert json.loads(path.read_text()) == core
    assert "Optional review context, review warnings omitted" in caplog.text


def test_rule_id_schemas_and_earlier_schema_versions_load_cleanly(tmp_path: Path) -> None:
    """Earlier schemas 8/9 still load without rule_id; schemas 10/11 require rule_id (null when absent)."""
    # Earlier schemas 8 and 9 load cleanly with rule_id=None and reject unexpected rule_id fields.
    v8_path = tmp_path / "v8.json"
    write_findings_artifact(v8_path, findings_artifact([_FINDING], schema_version=FINDINGS_SCHEMA_VERSION))
    v8_loaded = _load(v8_path)
    assert (v8_loaded.schema_version, v8_loaded.findings[0].finding.rule_id) == (8, None)

    v9_path = tmp_path / "v9.json"
    write_findings_artifact(v9_path, immutable_findings_artifact([_FINDING]))
    v9_loaded = load_findings_artifact(
        v9_path, expected_repo="o/r", expected_pr_number=7, expected_head_sha="a" * 40,
        expected_base_sha="b" * 40, expected_comparison_sha="c" * 40,
    )
    assert (v9_loaded.schema_version, v9_loaded.findings[0].finding.rule_id) == (9, None)

    # Schema 8/9 reject entries that carry rule_id.
    for bad_legacy in (
        findings_artifact([{**_FINDING, "rule_id": "r1"}], schema_version=FINDINGS_SCHEMA_VERSION),
        immutable_findings_artifact([{**_FINDING, "rule_id": None}]),
    ):
        with pytest.raises(FindingsValidationError):
            write_findings_artifact(tmp_path / "bad_legacy.json", bad_legacy)

    # Schemas 10 (ordinary) and 11 (immutable) carry rule_id (null when absent) and reject missing/malformed ids.
    cited = {**_FINDING, "rule_id": "no-raw-sql"}
    uncited = {**_FINDING, "fingerprint": "e" * 64, "rule_id": None}
    v10_path = tmp_path / "v10.json"
    write_findings_artifact(v10_path, findings_artifact([cited, uncited], schema_version=RULES_FINDINGS_SCHEMA_VERSION))
    v10_loaded = _load(v10_path)
    assert (v10_loaded.schema_version, [p.finding.rule_id for p in v10_loaded.findings]) == (10, ["no-raw-sql", None])

    v11_doc = immutable_findings_artifact([cited, uncited]) | {
        "schema_version": IMMUTABLE_RULES_FINDINGS_SCHEMA_VERSION,
    }
    v11_path = tmp_path / "v11.json"
    write_findings_artifact(v11_path, v11_doc)
    v11_loaded = load_findings_artifact(
        v11_path, expected_repo="o/r", expected_pr_number=7, expected_head_sha="a" * 40,
        expected_base_sha="b" * 40, expected_comparison_sha="c" * 40,
    )
    assert (v11_loaded.schema_version, [p.finding.rule_id for p in v11_loaded.findings]) == (11, ["no-raw-sql", None])

    for bad_rules_entry in (
        findings_artifact([_FINDING], schema_version=RULES_FINDINGS_SCHEMA_VERSION),
        findings_artifact([{**_FINDING, "rule_id": "bad id!"}], schema_version=RULES_FINDINGS_SCHEMA_VERSION),
        findings_artifact([{**_FINDING, "rule_id": ""}], schema_version=RULES_FINDINGS_SCHEMA_VERSION),
        findings_artifact([{**_FINDING, "rule_id": "r" * 65}], schema_version=RULES_FINDINGS_SCHEMA_VERSION),
    ):
        with pytest.raises(FindingsValidationError):
            write_findings_artifact(tmp_path / "bad_v10.json", bad_rules_entry)

    # build_findings_artifact emits schema 8 when no finding has rule_id, and schema 10 when one does.
    repo = tmp_path / "repo"
    head = seed_feature_branch(repo, base={"a.py": "X = 1\n"}, feature={"a.py": "X = 2\n"})
    base_sha = git(repo, "rev-parse", "main")
    diff = git(repo, "diff", f"{base_sha}..{head}")
    pr = PRInfo(7, head, base_sha, "main", "feature", "o", "r", "")
    plain = ReviewFinding(path="a.py", line=1, title="Plain", body="Body", fingerprint="1" * 64)
    cited_f = ReviewFinding(path="a.py", line=1, title="Rule", body="Body", fingerprint="2" * 64, rule_id="rule_1")
    handoff = Handoff(terminal_result(head_sha=head), diff)

    plain_artifact = build_findings_artifact(GitRepo(repo), pr, [plain], handoff)
    plain_entries = cast("list[dict[str, Any]]", plain_artifact["findings"])
    assert (plain_artifact["schema_version"], "rule_id" in plain_entries[0]) == (8, False)

    rules_artifact = build_findings_artifact(GitRepo(repo), pr, [cited_f, plain], handoff)
    rule_entries = cast("list[dict[str, Any]]", rules_artifact["findings"])
    assert (rules_artifact["schema_version"], [entry["rule_id"] for entry in rule_entries]) == (10, ["rule_1", None])


async def _assert_export_fit_exactness(
    tmp_path: Path, captured: Any, subject: AnalyzedSubject,  # noqa: ANN401
    immutable: dict[str, Any],
) -> None:
    head, base_sha = subject.head_sha, subject.merge_base_sha
    all_reasons = sorted(ReasonCode)
    incomplete_tr = TerminalResult.model_validate(
        terminal_result("incomplete", head_sha=head) | {
            "run_id": "r", "analyzed_revision": subject.model_dump(mode="json"),
            "pipeline_state": "cancelled", "projection_valid": False, "reason_codes": list(all_reasons),
            "phases": {n: PhaseOutcome(status="incomplete", reason_codes=list(all_reasons), noop=False)
                       .model_dump(mode="json") for n in ("discovery", "cross_assignment", "challenge")},
            "targets": dict.fromkeys(("reviewed", "not_reviewed", *HOST_STATUSES), 999_999_999),
            "cause": StopRecord.model_validate({
                "code": ReasonCode.HOST_WALL_BUDGET_EXHAUSTION, "owner": "d" * 64, "bound": "b" * 64,
                "limit": 120.0, "spent": 120.0, "attempts": 12,
                "error": {"type": "RateLimitError", "failure_class": "NOT_RETRYABLE",
                          "category": "RATE_LIMIT", "status": 429, "retryable": False},
                "progress": {"idle_s": 120.0, "active_tools": 3},
                "expired_stage": "preterminal_stream", "returncode": -9, "stdout_eof": False,
                "lines": 42, "elapsed_s": 120.0, "retry_suppressed": "possibly_accepted",
            }).model_dump(mode="json"),
        },
        strict=False,
    )
    complete_tr = TerminalResult.model_validate(terminal_result("complete", head_sha=head) | {
        "run_id": "r", "analyzed_revision": subject.model_dump(mode="json")})

    def _mk_claim(idx: int, *, file: str, line: int | None, rule_id: str | None) -> Claim:
        rng = LineRange(start=1, end=8) if file == "a.py" else LineRange(start=1, end=1)
        ref = AssignedRef(source_id="source:1", target_id=file, path=file, side="new", source_range=rng)
        return Claim(
            uid=f"r:claim:{idx}", item_uid=f"r:item:{idx}", id=idx, revision=1, title=f"Finding {idx}",
            payload=ClaimPayload(
                claim=f"Uses helper_0 on {file}.", trigger="Called.", consequence="Fails.",
                grounds="Confirmed.", file=file, line=line, severity="high", evidence_refs=[ref], rule_id=rule_id),
            disposition="confirmed", attempt_id="a1", revised_by="a1",
            verdicts=[ConfirmedVerdict(uid=f"r:claim:{idx}", revision=1, grounds="Ok.", evidence_refs=[ref],
                                       attempt_id="a2")],
        )

    for include_rule_id in (False, True):
        claims = [_mk_claim(1, file="a.py", line=2, rule_id="r-1" if include_rule_id else None),
                  _mk_claim(2, file="b.py", line=None, rule_id=None)]
        settings: dict[str, Any] = {"repository_rules": {"count": 1}} if include_rule_id else {}
        base_sealed = SealedReview(
            run_id="r", subject=subject, planned_work_id="0" * 64, targets=[], decisions={}, claims=[],
            findings=[], attempts=[], host_stops=[], terminal_result=complete_tr,
            confidence=UnscoredConfidence(reason="scorer_unavailable"),
            risk=UnratedRisk(reason="not_requested"),
            change_summary=UnavailableChangeSummary(reason="not_requested"),
            diagram=UnavailableDiagram(reason="not_requested"),
            settings=settings, immutable_input=immutable,
        )
        default_env = committed_export_reserve_bytes("r", subject, immutable_input=immutable)
        assert default_env >= _size(build_committed_findings_artifact(
            captured.git, base_sealed.model_copy(update={"terminal_result": incomplete_tr}),
            snapshot_diff=captured.diff))
        empty_actual = 0
        for count in (0, 1, 2):
            subset = claims[:count]
            sealed = base_sealed.model_copy(update={"claims": subset, "findings": subset})
            out = tmp_path / f"findings-{include_rule_id}-{count}.json"
            write_findings_artifact(out, build_committed_findings_artifact(
                captured.git, sealed, snapshot_diff=captured.diff))
            raw = out.read_bytes()
            assert (raw.endswith(b"\n"), raw.count(b"\n")) == (True, 1)
            placements = place_findings(
                captured.git, head,
                [f for c in subset if (f := ReviewFinding.from_item(committed_finding_item(c)))],
                diff=captured.diff,
            )
            actual = len(raw)
            if count == 0:
                empty_actual = actual
            else:
                assert (placements[0].kind, getattr(placements[0], "posted_line", None)) == ("inline", 5)
                assert max(0, len(placements) - 1) + sum(
                    committed_finding_bytes(c, include_rule_id=include_rule_id) for c in subset
                ) >= actual - empty_actual
                assert all(
                    committed_finding_bytes(claim, include_rule_id=include_rule_id) >= len(
                        json.dumps(placement_entry(placement, include_rule_id=include_rule_id),
                                   separators=(",", ":"), ensure_ascii=False).encode("utf-8")
                    ) for claim, placement in zip(subset, placements, strict=True)
                )
            assert default_env + max(0, len(placements) - 1) + sum(
                committed_finding_bytes(c, include_rule_id=include_rule_id) for c in subset) >= actual
    # load_findings_artifact still accepts legacy pretty-printed artifacts <= MAX_ARTIFACT_BYTES.
    pretty_path = tmp_path / "pretty.json"
    pretty_path.write_text(json.dumps(findings_artifact([_FINDING]), indent=2) + "\n", encoding="utf-8")
    assert _load(pretty_path).analysis_complete
    _assert_worst_case_envelope_fits_reserve(tmp_path, captured, head, base_sha, incomplete_tr, _mk_claim)


def _assert_worst_case_envelope_fits_reserve(
    tmp_path: Path, captured: Any, head: str, base_sha: str, incomplete_tr: TerminalResult,  # noqa: ANN401
    mk_claim: Any,  # noqa: ANN401
) -> None:
    for include_rules in (False, True):
        rf = ReviewFinding.from_item({
            "id": 1, "uid": "r:claim:1", "item_uid": "r:item:1", "source_uids": ["r:claim:1"],
            "file": "a.py", "line": 8, "description": "D", "rationale": "R", "severity": "high",
            **({"rule_id": "rule-1"} if include_rules else {}),
        })
        assert rf is not None
        non_imm_tr = terminal_result("incomplete", head_sha=head)
        non_imm = build_findings_artifact(
            captured.git, PRInfo(42, head, base_sha, "", "", "org-name", "repo-name", ""), [rf],
            Handoff(non_imm_tr, captured.diff, run_info=render_run_info(None), include_rule_id=include_rules),
        )
        parsed_tr = TerminalResult.model_validate(non_imm_tr, strict=False)
        bound = committed_export_reserve_bytes(parsed_tr.run_id, parsed_tr.analyzed_revision)
        non_imm_claim = mk_claim(1, file="a.py", line=8, rule_id="rule-1" if include_rules else None)
        assert bound + committed_finding_bytes(non_imm_claim, include_rule_id=include_rules) >= _size(non_imm)
    max_stop = StopRecord.model_validate({
        "code": ReasonCode.HOST_WALL_BUDGET_EXHAUSTION, "owner": "d" * 128, "bound": "b" * 128,
        "limit": 1.2345678901234567e+100, "spent": 1.2345678901234567e+100, "attempts": 999_999_999_999,
        "error": {"type": "E" * 128, "failure_class": "NOT_RETRYABLE", "category": "C" * 64,
                  "status": 599, "retryable": False},
        "progress": {"idle_s": 1.2345678901234567e+100, "active_tools": 999_999_999_999},
        "expired_stage": "preterminal_stream", "returncode": -2_147_483_648, "stdout_eof": False,
        "lines": 999_999_999_999, "elapsed_s": 1.2345678901234567e+100, "retry_suppressed": "possibly_accepted",
    })
    max_run_id = "🔥" * 512
    max_head = "🚀" * 512
    max_rev = incomplete_tr.analyzed_revision.model_copy(update={
        "head_sha": max_head, "merge_base_sha": "🐍" * 512, "diff_key": "💎" * 512, "pr_base_sha": "🎯" * 512})
    max_tr = incomplete_tr.model_copy(update={"run_id": max_run_id, "analyzed_revision": max_rev, "cause": max_stop})
    max_pr = PRInfo(999_999_999, max_head, base_sha, "", "", "o" * 127, "r" * 128, "")
    worst = build_findings_artifact(
        captured.git,
        max_pr,
        [],
        Handoff(max_tr.model_dump(mode="json"), captured.diff, run_info=f"Committed review {max_run_id}",
                review_warnings=("w" * 256,) * 4, include_rule_id=True),
    )
    worst_path = tmp_path / "worst_envelope.json"
    write_findings_artifact(worst_path, worst)
    reserve = committed_export_reserve_bytes(max_tr.run_id, max_tr.analyzed_revision)
    assert worst_path.stat().st_size <= reserve
    worst_run_info = build_findings_artifact(
        captured.git, max_pr, [],
        Handoff(max_tr.model_dump(mode="json"), captured.diff, run_info="r" * 2048,
                review_warnings=("w" * 256,) * 4, include_rule_id=True),
    )
    assert _size(worst_run_info) <= reserve


async def _assert_over_512kib_review_export(
    tmp_path: Path, captured: Any, head: str, base_sha: str, diff_key: str, immutable: dict[str, Any],  # noqa: ANN401
) -> None:
    diff_path = tmp_path / "diff.patch"
    diff_path.write_text(captured.diff)
    review = Review(StageInputs.capture(diff_path, captured.files, captured), "run-big",
                    analyzed_subject("immutable", head, base_sha, diff_key), root=captured.root,
                    repository_rules=(rules := validate_repository_rules(
                        [{"id": "r-1", "statement": "Check.", "scope": ["*.py"]}])),
                    immutable_input=immutable)
    assert rules is not None
    (disc_id,) = review.plan("discovery", [("a.py", "b.py")])
    binding, _ = review.open(
        disc_id, budget=BudgetLedger("b", deadline=1e12, limit=20), reserves=None, incremental=True)
    src_a = next(o.source_id for o in review.targets["a.py"].source_options if o.side == "new")

    def _big_claim(tag: str) -> dict[str, Any]:
        return {
            "uid": "", "revision": 0, "title": tag,
            "payload": {
                "claim": f"{tag} " + "x" * 3500, "trigger": "T " + "y" * 3500,
                "consequence": "C " + "z" * 3500, "grounds": "G " + "w" * 3500,
                "file": "a.py", "line": 8, "severity": "medium", "rule_id": "r-1",
                "evidence_refs": [{"source_id": src_a, "basis": "supplied_diff", "source_range": None}],
            },
        }

    async with binding.attempt(HostToolEndpoint):
        for batch_idx in range(9):
            binding.admit(f"ra-{batch_idx}", "review_admit", None)
            binding.call(f"ra-{batch_idx}", "review_admit", {
                "targets": [], "claims": [_big_claim(f"Big claim {batch_idx}-{k}") for k in range(8)]})
        binding.admit("fill-over", "review_admit", None)
        with pytest.raises(HostToolRejected) as cap_err:
            binding.call("fill-over", "review_admit", {"targets": [], "claims": [_big_claim("Over cap")]})
        assert cap_err.value.code == "claims_capacity_exceeded"
        payload: dict[str, Any] = {
            "targets": [{"target_id": t, "status": "reviewed", "reason": "", "evidence_refs": []}
                        for t in ("a.py", "b.py")],
            "claims": [],
        }
        binding.admit("so-disc", "structured_output", payload, terminal=True)
        binding.submit("so-disc", payload)
    review.close(disc_id)
    review.finish(disc_id, None, settled=True, allocation=20)
    uids = list(review.claims)
    (cid,) = review.plan("challenge", claims=[dict.fromkeys(uids, 1)])
    cb, _ = review.open(cid, budget=BudgetLedger("c", deadline=1e12, limit=10), reserves=None, incremental=False)
    async with cb.attempt(HostToolEndpoint):
        verdicts: list[dict[str, Any]] = [{"uid": u, "revision": 1, "verdict": "confirmed", "duplicate_of": None,
                                           "grounds": "Confirmed.", "evidence_refs": []} for u in uids]
        cb.admit("c-all", "structured_output", {"verdicts": verdicts, "claims": []}, terminal=True)
        cb.submit("c-all", {"verdicts": verdicts, "claims": []})
    review.close(cid)
    review.finish(cid, None, settled=True, allocation=10)
    assert sum(len(canonical_json(c.model_dump()).encode()) for c in review.claims.values()) > 512 * 1024
    sealed_big = seal(review, {"repository_rules": dict(rules.descriptor)}, projection_valid=True,
                      requested=frozenset(), immutable_input=immutable)
    big_out = tmp_path / "big_findings.json"
    write_findings_artifact(big_out, build_committed_findings_artifact(
        captured.git, sealed_big, snapshot_diff=captured.diff))
    assert big_out.stat().st_size <= MAX_ARTIFACT_BYTES
    assert (sealed_big.terminal_result.analysis_state, len(sealed_big.findings),
            isinstance(sealed_big.decisions["a.py"], ReviewedDecision)) == ("complete", 72, True)


async def test_committed_export_exact_byte_accounting_and_over_512kib_admission(tmp_path: Path) -> None:
    """Compact findings.json fits inside reserve + entry bounds, accepts legacy pretty input, and caps >512 KiB."""
    repo = tmp_path / "repo"
    # Line 2 (`    return 1`) has anchor `helper_0` 3 lines above hunk at line 5 (TARGET at line 8) -> snaps 2 -> 5.
    base_lines = ["def helper_0():", "    return 1", "A = 1", "B = 1", "C = 1", "D = 1", "E = 1", "TARGET = 1"]
    feat_lines = ["def helper_0():", "    return 1", "A = 1", "B = 1", "C = 1", "D = 1", "E = 1", "TARGET = 2"]
    head = seed_feature_branch(repo, base={"a.py": "\n".join(base_lines) + "\n", "b.py": "B = 1\n"},
                               feature={"a.py": "\n".join(feat_lines) + "\n", "b.py": "B = 2\n"})
    base_sha = git(repo, "rev-parse", "main")
    captured = capture_source(repo, tmp_path / "cap", base_sha=base_sha, head_sha=head, local=False, exclude=[])
    diff_key = hashlib.sha256(captured.diff.encode()).hexdigest()
    head_tree, comp_tree = git(repo, "rev-parse", f"{head}^{{tree}}"), git(repo, "rev-parse", f"{base_sha}^{{tree}}")
    immutable: dict[str, Any] = {
        "schema_version": 1,
        "provenance": {"repository": "o/r", "pr_number": 7, "head_sha": head, "requested_base_sha": base_sha,
                       "comparison_base_sha": base_sha, "title": "Fix", "body": "Body", "context": ""},
        "materialization": {"kind": "exact", "head_sha": head, "requested_base_sha": base_sha,
                            "comparison_base_sha": base_sha, "head_tree_sha": head_tree,
                            "comparison_tree_sha": comp_tree, "review_diff_key": diff_key, "bundle_sha256": None},
    }
    await _assert_export_fit_exactness(
        tmp_path, captured, analyzed_subject("immutable", head, base_sha, diff_key), immutable)
    await _assert_over_512kib_review_export(tmp_path, captured, head, base_sha, diff_key, immutable)

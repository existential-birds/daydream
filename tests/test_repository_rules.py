"""Deterministic contracts for host-supplied repository rules and finding rule_id citations (#2147)."""

import hashlib
import json
from contextlib import asynccontextmanager
from dataclasses import replace
from typing import TYPE_CHECKING, Any, cast

import jsonschema  # type: ignore[import-untyped]
import pytest

from daydream import clock, findings, repository_rules as rr
from daydream.backends.pi import PiBackend
from daydream.committed_review import CommittedReviewRequest, HostedReviewPolicy, run_committed_review
from daydream.committed_review_prompts import OPERATOR_GUIDANCE_LINE
from daydream.git.snapshot import capture_source
from daydream.host_tools import HostToolBinding, HostToolEndpoint, HostToolRejected
from daydream.repository_rules import RepositoryRule, validate_repository_rules as validate
from daydream.review_budget import BudgetLedger
from daydream.review_engine import Review
from daydream.review_profile import ResolvedProfile
from daydream.review_result import analyzed_subject
from daydream.review_stage_inputs import StageInputs
from tests.harness import review_helpers as cr
from tests.harness.fake_clock import FakeClock
from tests.harness.git_helpers import git, seed_feature_branch
from tests.harness.review_agent import Reviewer, install
from tests.test_deep_orchestrator import _profile_with_pipeline

if TYPE_CHECKING:
    from collections.abc import AsyncIterator
    from pathlib import Path

    from daydream.committed_review_model import AttemptKind
    from daydream.review_result import ImmutableReviewInput
RULES_LINE = rr.REPOSITORY_RULES_LINE
ID_MAX, STMT_MAX = rr.REPOSITORY_RULE_ID_MAX_CHARS, rr.REPOSITORY_RULE_STATEMENT_MAX_CHARS
GLOB_MAX, MAX_GLOBS = rr.REPOSITORY_RULE_SCOPE_GLOB_MAX_CHARS, rr.REPOSITORY_RULE_MAX_SCOPE_GLOBS
MAX_COUNT, MAX_BYTES = rr.REPOSITORY_RULES_MAX_COUNT, rr.REPOSITORY_RULES_MAX_TOTAL_BYTES
@pytest.fixture(autouse=True)
def fake_clock(monkeypatch: pytest.MonkeyPatch) -> FakeClock:
    return FakeClock(monotonic_value=100.0).install(monkeypatch)
def _rule(**fields: object) -> dict[str, Any]:
    return {"id": "r1", "statement": "x", "scope": [], **fields}
def _rules_from_instructions(instructions: str) -> list[dict[str, Any]] | None:
    lines = [line for line in instructions.split("\n") if line.startswith(RULES_LINE)]
    if not lines:
        return None
    assert len(lines) == 1
    return cast("list[dict[str, Any]]", json.loads(lines[0].removeprefix(RULES_LINE)))
async def _readiness(_self: PiBackend) -> None:
    return None
def _hosted_policy(tmp_path: Path, name: str = "out") -> HostedReviewPolicy:
    base = tmp_path.resolve() / name
    agent_dir, private_base = base / "agent", base / "private"
    agent_dir.mkdir(parents=True)
    private_base.mkdir(parents=True)
    profile = ResolvedProfile(_profile_with_pipeline(
        reviewer_investigation_budget_s=90, reviewer_tool_call_budget=40).profile, "operator")
    return HostedReviewPolicy(
        agent_dir=agent_dir, environment={"PATH": "/usr/bin:/bin"}, output_dir=base / "output",
        private_base=private_base, profile=profile, trusted_prepared_source=True)
def _copy_claim(claim: dict[str, Any], *, rule_id: str | None) -> dict[str, Any]:
    return {**claim, "payload": {**claim["payload"], "rule_id": rule_id}}
def _bundle_fixture(tmp_path: Path) -> tuple[Path, ImmutableReviewInput, Path, Path]:
    original = tmp_path / "original"
    base = {"api.py": "VALUE = 1\n", "caller.py": "TOTAL = 10 / 1\n"}
    seed_feature_branch(original, base=base, feature={"api.py": "VALUE = 0\n", "caller.py": "TOTAL = 10 / 0\n"})
    bundle = tmp_path / "captured.bundle"
    identity = cr.synthetic_bundle_input(original, bundle)
    source = tmp_path.resolve() / "sealed/tree"
    source.parent.mkdir(parents=True)
    cr.materialize_immutable_source(identity, bundle, source)
    return original, identity, bundle, source
async def test_repository_rules_validation_and_limits_raise_before_model_call(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    assert (validate(None), validate([]), validate(())) == (None, None, None)
    max_id = "Az09_-" * 10 + "abcd"
    max_statement = "ok\tline\n\u200d" + "x" * (STMT_MAX - 9)
    from_dicts = validate([{"id": max_id, "statement": max_statement, "scope": []}])
    from_models = validate([RepositoryRule(id=max_id, statement=max_statement, scope=())])
    assert (len(max_id),len(max_statement),from_dicts is not None,from_dicts==from_models)==(ID_MAX,STMT_MAX,True,True)
    secret = "SECRET-STATEMENT-CANARY"
    too_many = [_rule(id=f"r{i}", statement="Keep handlers pure.") for i in range(MAX_COUNT + 1)]
    too_large = [_rule(id=f"r{i}", statement="a" * STMT_MAX) for i in range(MAX_BYTES // STMT_MAX + 2)]
    bad_ids = ["", "a" * (ID_MAX + 1), "bad id", "bad.id", "café"]
    controls = [("\x00", r"U\+0000"), ("\r\n", r"U\+000D"), ("\u202e", r"U\+202E"),
                ("\ufeff", r"U\+FEFF"), ("\U000e0001", r"U\+E0001")]
    bad_scopes = [
        ("src/**", "list of path globs"), ([123], "must be a string"), ([""], "relative POSIX path glob"),
        (["/src/**"], "relative POSIX path glob"), (["src\\**"], "relative POSIX path glob"),
        (["../src/**"], "parent-traversal"), (["src//a.py"], "empty or parent-traversal"),
        (["src/"], "empty or parent-traversal"), (["src/**\n"], "control or line-break"),
        (["src/\u202e*"], r"U\+202E"), (["a" * (GLOB_MAX + 1)], str(GLOB_MAX)),
        ([f"a/{i}.py" for i in range(MAX_GLOBS + 1)], str(MAX_GLOBS))]
    invalid_cases: list[tuple[object, str]] = [
        ("not-a-list", "sequence"), (b"bytes", "sequence"), ({"id": "r1", "statement": "x", "scope": []}, "sequence"),
        (["not-a-rule"], "mapping"), ([{"id": "r1", "statement": "x"}], "exactly id, statement, and scope"),
        ([{**_rule(), "extra": 1}], "exactly id, statement, and scope"),
        *(([_rule(id=bad)], r"\[A-Za-z0-9_-\]") for bad in bad_ids),
        ([_rule(id="dup", statement="a"), _rule(id="dup", statement="b")], "duplicate id"),
        ([_rule(statement=123)], "must be a string"), ([_rule(statement="   \n\t ")], "non-blank"),
        ([_rule(statement=secret + "x" * STMT_MAX)], str(STMT_MAX)),
        *(([_rule(statement=f"{secret}{char}")], pat) for char, pat in controls),
        *(([_rule(scope=scope)], pat) for scope, pat in bad_scopes),
        (too_many, str(MAX_COUNT)), (too_large, str(MAX_BYTES))]
    for bad_rules, pattern in invalid_cases:
        with pytest.raises(ValueError, match=pattern) as exc_info:
            validate(bad_rules)
        assert secret not in str(exc_info.value)
    repo = cr.subject_repo(tmp_path)
    base_req = cr.request_for(repo)
    reviewer = Reviewer()
    install(monkeypatch, reviewer)
    for bad_rules, pattern in (
        ([_rule(id="dup", statement="a"), _rule(id="dup", statement="b")], "duplicate id"),
        ([_rule(statement=f"{secret}\x00")], r"U\+0000"), (too_large, str(MAX_BYTES)),
    ):
        with pytest.raises(ValueError, match=pattern):
            await run_committed_review(replace(base_req, repository_rules=bad_rules))
    assert (reviewer.calls, (repo / ".daydream").exists()) == ([], False)
def _assert_decomposed_rule_scoping(reviewer: Reviewer, descriptor: dict[str, int | str], op_sentinel: str) -> None:
    discoveries = [c for c in reviewer.calls if c["kind"] == "discovery"]
    assert len(discoveries) >= 4
    seen_api_only = seen_ui_only = False
    for call in discoveries:
        assigned = set(call["work"]["work"]["targets"]["ids"])
        sent = _rules_from_instructions(call["review_system_instructions"])
        assert sent is not None
        sent_ids = [item["id"] for item in sent]
        expected = [*(["rule-api"] if any(f.startswith("api/") for f in assigned) else []),
                    *(["rule-ui"] if any(f.startswith("ui/") for f in assigned) else []), "rule-all"]
        assert (sent_ids, "UNUSED-CANARY" in call["review_system_instructions"],
                call["work"]["profile"]["repository_rules"]) == (expected, False, descriptor)
        recorded = call["recorded_system_prompt"](call["review_system_instructions"])
        assert (OPERATOR_GUIDANCE_LINE in recorded, op_sentinel in recorded, RULES_LINE in recorded,
                "ALL-CANARY" in recorded) == (True, False, True, False)
        seen_api_only |= sent_ids == ["rule-api", "rule-all"]
        seen_ui_only |= sent_ids == ["rule-ui", "rule-all"]
    assert (seen_api_only, seen_ui_only) == (True, True)
    def ids(call: dict[str, Any]) -> list[str]:
        return [r["id"] for r in (_rules_from_instructions(call["review_system_instructions"]) or [])]
    cross = next(c for c in reviewer.calls if c["kind"] == "cross_assignment")
    assert ids(cross) == ["rule-api", "rule-ui", "rule-all"]
    assert ids(next(c for c in reviewer.calls if c["kind"] == "challenge")) == ["rule-api", "rule-all"]
    assert all(_rules_from_instructions(j["review_system_instructions"]) is None
               and all(c not in j["review_system_instructions"]
                       for c in ("API-CANARY", "UI-CANARY", "ALL-CANARY", "UNUSED-CANARY"))
               for j in reviewer.calls if j["work"] is None)
async def test_scoped_rules_reach_only_matching_dispatches_and_stay_withheld(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    repo = tmp_path / "decomposed"
    base = {**{f"api/a{i:02d}.py": "VALUE = 1\n" for i in range(8)},
            **{f"ui/u{i:02d}.py": "VALUE = 1\n" for i in range(8)}, "lib/core.py": "VALUE = 1\n"}
    seed_feature_branch(repo, base=base, feature=dict.fromkeys(base, "VALUE = 0\n"))
    rules = [
        {"id": "rule-api", "statement": "API-CANARY: validate inputs at api boundary.", "scope": ["api/**"]},
        {"id": "rule-ui", "statement": "UI-CANARY: never bypass state store in ui.", "scope": ["ui/**"]},
        {"id": "rule-all", "statement": "ALL-CANARY: avoid silent zero division.", "scope": []},
        {"id": "rule-unused", "statement": "UNUSED-CANARY: migrations stay reversible.", "scope": ["db/**"]}]
    validated = validate(rules)
    assert validated is not None
    op_sentinel = "OP-CANARY-991"
    reviewer = Reviewer(claimed=lambda file: file == "api/a00.py")
    install(monkeypatch, reviewer)
    result = await run_committed_review(cr.request_for(
        repo, change_summary=True, risk=True, operator_instructions=f"Focus ({op_sentinel}).", repository_rules=rules))
    sealed = cr.sealed_of(result)
    assert (result.complete, sealed["settings"]["assignment_policy"]["decomposed"],
            sealed["settings"]["repository_rules"]) == (True, True, validated.descriptor)
    _assert_decomposed_rule_scoping(reviewer, validated.descriptor, op_sentinel)
    for canary in (op_sentinel, "API-CANARY", "UI-CANARY", "ALL-CANARY", "UNUSED-CANARY"):
        assert not cr.evidence_holds(repo, canary)
    unmatched_repo = cr.subject_repo(tmp_path / "unmatched")
    unmatched_reviewer = Reviewer()
    install(monkeypatch, unmatched_reviewer)
    unmatched_res = await run_committed_review(cr.request_for(
        unmatched_repo, repository_rules=[{"id": "db-only", "statement": "NEVER-SENT-CANARY.", "scope": ["db/**"]}]))
    assert cr.sealed_of(unmatched_res)["settings"]["repository_rules"]["count"] == 1
    for call in unmatched_reviewer.calls:
        assert ("NEVER-SENT-CANARY" in call["review_system_instructions"],
                RULES_LINE in call["review_system_instructions"]) == (False, False)
        if call["work"] is not None:
            props = call["output_schema"]["properties"]["claims"]["items"]["properties"]["payload"]["properties"]
            assert ("rule_id" in props, call["recorded_system_prompt"]) == (False, None)
def _rule_hooks(rejections: list[str], rounds: list[int]) -> dict[str, Any]:
    def discovery_hook(binding: HostToolBinding, value: dict[str, Any], _: int) -> dict[str, Any]:
        cited = _copy_claim(value["claims"][0], rule_id="no-zero-div")
        uncited = _copy_claim(value["claims"][1], rule_id=None)
        bad = {**value, "claims": [_copy_claim(value["claims"][0], rule_id="invented-rule")]}
        binding.admit("bad-rule-id", "structured_output", bad, terminal=True)
        with pytest.raises(HostToolRejected) as exc:
            binding.submit("bad-rule-id", bad)
        rejections.append(str(exc.value))
        return {**value, "claims": [cited, uncited]}
    def challenge_hook(_binding: HostToolBinding, value: dict[str, Any], _: int) -> dict[str, Any]:
        rounds.append(len(rounds) + 1)
        if len(rounds) == 2:
            return value
        payload = {"claim": "VALUE becomes zero.", "trigger": "A caller divides by VALUE.",
                   "consequence": "Requests fail.", "grounds": "The captured change sets zero.",
                   "file": "api.py", "line": 1, "severity": "high", "rule_id": "strict-caller",
                   "evidence_refs": [{"source_id": "source:1", "basis": "supplied_diff", "source_range": None}]}
        uid = value["verdicts"][0]["uid"]
        return {"verdicts": value["verdicts"],
                "claims": [{"uid": uid, "revision": 1, "title": "Zero in api.py", "payload": payload}]}
    return {"discovery": discovery_hook, "challenge": challenge_hook}
async def test_rule_id_flows_through_confirmation_publication_export_and_rejects_unknown(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    _, identity, bundle, source = _bundle_fixture(tmp_path)
    policy = _hosted_policy(tmp_path)
    rules = [{"id": "no-zero-div", "statement": "Never allow zero divisor in api.", "scope": ["api.py"]},
             {"id": "strict-caller", "statement": "Caller must validate denominator.", "scope": ["caller.py"]}]
    rejections, rounds = list[str](), list[int]()
    reviewer = Reviewer(claimed=lambda file: file in {"api.py", "caller.py"}, hooks=_rule_hooks(rejections, rounds))
    install(monkeypatch, reviewer)
    monkeypatch.setattr(PiBackend, "validate_hosted_policy", _readiness)
    result = await run_committed_review(CommittedReviewRequest(
        source=source, base=identity.to_dict()["materialization"]["requested_base_sha"],
        hosted_policy=policy, immutable_input=identity, immutable_bundle=bundle, repository_rules=rules))
    sealed = result.sealed
    assert (result.complete, len(rounds), len(rejections), "claim.payload.rule_id" in rejections[0],
            "invented-rule" in result.json_text) == (True, 2, 1, True, False)
    by_file = {claim.payload.file: claim for claim in sealed.findings}
    payloads = {entry["payload"]["file"]: entry["payload"]
                for entry in cast("list[dict[str, Any]]", sealed.to_dict()["findings"])}
    assert (by_file["api.py"].rule_id, by_file["api.py"].revision, by_file["caller.py"].rule_id,
            payloads["api.py"]["rule_id"], "rule_id" in payloads["caller.py"]) == ("strict-caller", 2, None,
                                                                                   "strict-caller", False)
    assert "**Rule:** <code>strict-caller</code>" in (policy.output_dir / "review-output.md").read_text("utf-8")
    export_path = policy.output_dir / "findings.json"
    export_raw = json.loads(export_path.read_text(encoding="utf-8"))
    expected_map = {"api.py": "strict-caller", "caller.py": None}
    assert (export_raw["schema_version"], {e["path"]: e["rule_id"] for e in export_raw["findings"]},
            "invented-rule" in export_path.read_text(encoding="utf-8")) == (
        findings.IMMUTABLE_RULES_FINDINGS_SCHEMA_VERSION, expected_map, False)
    no_rules_repo, no_rule_rejections = cr.subject_repo(tmp_path / "no_rules"), list[str]()
    def bad_without_rules(binding: HostToolBinding, value: dict[str, Any], _: int) -> dict[str, Any]:
        forged = {**value, "claims": [_copy_claim(value["claims"][0], rule_id="invented-rule")]}
        binding.admit("forged-no-rules", "structured_output", forged, terminal=True)
        with pytest.raises(HostToolRejected) as exc:
            binding.submit("forged-no-rules", forged)
        no_rule_rejections.append(str(exc.value))
        return value
    install(monkeypatch, Reviewer(hooks={"discovery": bad_without_rules}))
    no_rules_res = await run_committed_review(cr.request_for(no_rules_repo))
    assert (no_rules_res.complete,len(no_rule_rejections),"invented-rule"in no_rules_res.json_text)==(True,1,False)
def _two_file_review(tmp_path: Path) -> tuple[Review, dict[str, str], dict[str, str]]:
    repo = (tmp_path / "engine-repo").resolve()
    seed_feature_branch(repo, base={"api.py": "VALUE = 1\n", "other.py": "TOTAL = 1\n"},
                        feature={"api.py": "VALUE = 0\n", "other.py": "TOTAL = 0\n"})
    base_sha, head_sha = git(repo, "rev-parse", "main"), git(repo, "rev-parse", "HEAD")
    captured = capture_source(repo, tmp_path / "cap", base_sha=base_sha, head_sha=head_sha, local=False, exclude=[])
    diff_path = tmp_path / "cap.patch"
    diff_path.write_text(captured.diff, encoding="utf-8")
    inputs = StageInputs.capture(diff_path, list(captured.files), captured)
    subject = analyzed_subject("committed", head_sha, base_sha, hashlib.sha256(captured.diff.encode()).hexdigest())
    rules = validate([{"id": "rule-api", "statement": "Never set VALUE to 0.", "scope": ["api.py"]}])
    review = Review(inputs, "run-1", subject, root=captured.root, repository_rules=rules)
    return (review, {t.file: t.target_id for t in inputs.targets},
            {t.file: t.source_options[0].source_id for t in inputs.targets})
def _claim_payload(
    file: str, source_id: str, *, claim: str, severity: str = "medium", rule_id: str | object | None = ...,
) -> dict[str, Any]:
    payload: dict[str, Any] = {
        "claim": claim, "trigger": "Caller executes module.", "consequence": "Unexpected zero.",
        "grounds": "Captured diff assigns zero.", "file": file, "line": 1, "severity": severity,
        "evidence_refs": [{"source_id": source_id, "basis": "supplied_diff", "source_range": None}]}
    if rule_id is not ...:
        payload["rule_id"] = rule_id
    return payload
def _row(uid: str, revision: int, title: str, payload: dict[str, Any]) -> dict[str, Any]:
    return {"uid": uid, "revision": revision, "title": title, "payload": payload}
def _verdict(uid: str, revision: int, grounds: str = "ok", **extra: object) -> dict[str, Any]:
    return {"uid": uid, "revision": revision, "verdict": "confirmed", "grounds": grounds,
            "duplicate_of": None, "evidence_refs": [], **extra}
def _reviewed(*targets: str) -> list[dict[str, Any]]:
    return [{"target_id": t, "status": "reviewed", "reason": "checked", "evidence_refs": []} for t in targets]
@asynccontextmanager
async def _open_attempt(
    review: Review, kind: AttemptKind, targets: tuple[str, ...] = (), claims: dict[str, int] | None = None, *,
    incremental: bool = False,
) -> AsyncIterator[tuple[str, HostToolBinding, dict[str, Any]]]:
    (attempt_id,) = review.plan(kind, [targets], [claims or {}])
    budget = BudgetLedger("test", deadline=clock.monotonic() + 60, limit=40)
    binding, schema = review.open(attempt_id, budget=budget, reserves=None, incremental=incremental)
    async with binding.attempt(HostToolEndpoint):
        yield attempt_id, binding, cast("dict[str, Any]", schema)
    review.close(attempt_id)
def _submit(binding:HostToolBinding,tool:str,value:dict[str,Any],*,schema:dict[str,Any],terminal:bool)->dict[str,Any]:
    jsonschema.validate(value, schema)
    call_id = f"call-{binding.calls}"
    binding.admit(call_id, tool, value, terminal=terminal)
    raw = binding.submit(call_id, value) if terminal else binding.call(call_id, tool, value)
    return cast("dict[str, Any]", raw)
async def test_non_rule_challenge_revision_preserves_admitted_rule_id(tmp_path: Path) -> None:
    review, target_by_file, source_by_file = _two_file_review(tmp_path)
    api, other = target_by_file["api.py"], target_by_file["other.py"]
    async with _open_attempt(review, "discovery", (api, other)) as (_, binding, schema):
        _submit(binding, "structured_output", {
            "targets": _reviewed(api, other),
            "claims": [
                _row("", 0, "Norm candidate", _claim_payload("other.py", source_by_file["other.py"],
                                                             claim="Norm claim.", rule_id="rule-api")),
                _row("", 0, "Edit candidate", _claim_payload("other.py", source_by_file["other.py"],
                                                             claim="Edit claim.", rule_id="rule-api")),
                _row("", 0, "Explicit clear candidate", _claim_payload("api.py", source_by_file["api.py"],
                                                                       claim="Api claim.", rule_id="rule-api"))]},
            schema=schema, terminal=True)
    uid_norm, uid_edit, uid_clear = list(review.claims)
    def finish(binding:HostToolBinding,schema:dict[str,Any],uid:str,revision:int,title:str,payload:dict[str,Any])->None:
        _submit(binding, "structured_output", {"verdicts": [_verdict(uid, revision)],
                                               "claims": [_row(uid, revision, title, payload)]},
                schema=schema, terminal=True)
    review.calibrated[(uid_norm, 1)] = "low"
    async with _open_attempt(review, "challenge", claims={uid_norm: 1}) as (ch_norm, b_norm, s_norm):
        assert review.attempts[ch_norm].repository_rules is None
        assert "rule_id" not in s_norm["properties"]["claims"]["items"]["properties"]["payload"]["properties"]
        finish(b_norm, s_norm, uid_norm, 1, "Norm candidate",
               _claim_payload("other.py", source_by_file["other.py"], claim="Norm claim.", severity="low"))
    claim = review.claims[uid_norm]
    assert (claim.disposition,claim.revision,claim.payload.severity,claim.rule_id)==("confirmed",1,"low","rule-api")
    async with _open_attempt(review, "challenge", claims={uid_edit: 1}) as (_, b_edit, s_edit):
        finish(b_edit, s_edit, uid_edit, 1, "Edit candidate",
               _claim_payload("other.py", source_by_file["other.py"], claim="Tightened claim."))
    claim = review.claims[uid_edit]
    assert (claim.disposition, claim.revision, claim.rule_id) == ("unresolved", 2, "rule-api")
    async with _open_attempt(review, "challenge", claims={uid_edit: 2}) as (_, b_title, s_title):
        finish(b_title, s_title, uid_edit, 2, "Refined title",
               _claim_payload("other.py", source_by_file["other.py"], claim="Tightened claim."))
    claim = review.claims[uid_edit]
    assert (claim.disposition,claim.revision,claim.title,claim.rule_id)==("confirmed",2,"Refined title","rule-api")
    async with _open_attempt(review, "challenge", claims={uid_clear: 1}) as (ch_clear, b_clear, s_clear):
        assert review.attempts[ch_clear].repository_rules is not None
        finish(b_clear, s_clear, uid_clear, 1, "Explicit clear candidate",
               _claim_payload("api.py", source_by_file["api.py"], claim="Api claim.", severity="medium", rule_id=None))
    claim = review.claims[uid_clear]
    assert (claim.disposition, claim.revision, claim.rule_id) == ("unresolved", 2, None)

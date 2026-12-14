"""Deterministic contracts for host-supplied repository rules and finding rule_id citations (#2147)."""

from __future__ import annotations

import hashlib
import json
import secrets
import uuid
from dataclasses import replace
from typing import TYPE_CHECKING, Any, cast

import httpx
import pytest

from daydream.backends.openai_compat import OneShotConfig
from daydream.backends.pi import PiBackend
from daydream.committed_review import CommittedReviewRequest, HostedReviewPolicy, run_committed_review
from daydream.committed_review_prompts import OPERATOR_GUIDANCE_LINE
from daydream.findings import (
    IMMUTABLE_FINDINGS_SCHEMA_VERSION,
    IMMUTABLE_RULES_FINDINGS_SCHEMA_VERSION,
    build_committed_findings_artifact,
    load_findings_artifact,
)
from daydream.git.repo import GitRepo
from daydream.git.snapshot import capture_source
from daydream.host_tools import HostToolBinding, HostToolRejected
from daydream.repository_rules import (
    REPOSITORY_RULE_ID_MAX_CHARS,
    REPOSITORY_RULE_MAX_SCOPE_GLOBS,
    REPOSITORY_RULE_SCOPE_GLOB_MAX_CHARS,
    REPOSITORY_RULE_STATEMENT_MAX_CHARS,
    REPOSITORY_RULES_LINE,
    REPOSITORY_RULES_MAX_COUNT,
    REPOSITORY_RULES_MAX_TOTAL_BYTES,
    RepositoryRule,
    validate_repository_rules,
)
from daydream.review_prior import (
    PriorReviewDecisions,
    PriorTargetDecision,
    build_import_graph,
    compute_target_cache_keys,
)
from daydream.review_profile import ResolvedProfile
from daydream.review_result import analyzed_subject
from daydream.review_stage_inputs import StageInputs
from tests.harness.fake_clock import FakeClock
from tests.harness.git_helpers import git, seed_feature_branch
from tests.harness.review_agent import Reviewer, install
from tests.test_committed_review import (
    evidence_holds,
    immutable_review_diff,
    materialize_immutable_source,
    request_for,
    sealed_of,
    subject_repo,
    synthetic_bundle_input,
)
from tests.test_deep_orchestrator import _profile_with_pipeline

if TYPE_CHECKING:
    from pathlib import Path

    from daydream.review_result import ImmutableReviewInput


@pytest.fixture(autouse=True)
def fake_clock(monkeypatch: pytest.MonkeyPatch) -> FakeClock:
    return FakeClock(monotonic_value=100.0).install(monkeypatch)


def _rules_from_instructions(instructions: str) -> list[dict[str, Any]] | None:
    lines = [line for line in instructions.split("\n") if line.startswith(REPOSITORY_RULES_LINE)]
    if not lines:
        return None
    assert len(lines) == 1
    return cast("list[dict[str, Any]]", json.loads(lines[0].removeprefix(REPOSITORY_RULES_LINE)))


async def _readiness(_self: PiBackend) -> None:
    return None


def _hosted_policy(tmp_path: Path, name: str = "out") -> HostedReviewPolicy:
    base = tmp_path.resolve() / name
    agent_dir, private_base = base / "agent", base / "private"
    agent_dir.mkdir(parents=True)
    private_base.mkdir(parents=True)
    profile = ResolvedProfile(_profile_with_pipeline(
        reviewer_investigation_budget_s=90, reviewer_tool_call_budget=40,
    ).profile, "operator")
    return HostedReviewPolicy(
        agent_dir=agent_dir, environment={"PATH": "/usr/bin:/bin"}, output_dir=base / "output",
        private_base=private_base, profile=profile, trusted_prepared_source=True,
    )


def _copy_claim(claim: dict[str, Any], *, rule_id: str | None) -> dict[str, Any]:
    return {**claim, "payload": {**claim["payload"], "rule_id": rule_id}}


def _bundle_fixture(tmp_path: Path) -> tuple[Path, ImmutableReviewInput, Path, Path]:
    original = tmp_path / "original"
    base = {"api.py": "VALUE = 1\n", "caller.py": "TOTAL = 10 / 1\n"}
    seed_feature_branch(original, base=base, feature={"api.py": "VALUE = 0\n", "caller.py": "TOTAL = 10 / 0\n"})
    bundle = tmp_path / "captured.bundle"
    identity = synthetic_bundle_input(original, bundle)
    source = tmp_path.resolve() / "sealed/tree"
    source.parent.mkdir(parents=True)
    materialize_immutable_source(identity, bundle, source)
    return original, identity, bundle, source


async def test_repository_rules_validation_and_limits_raise_before_model_call(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Invalid rule lists raise ValueError before source capture or any model call without quoting text."""
    assert (validate_repository_rules(None), validate_repository_rules([]), validate_repository_rules(())) == (
        None, None, None,
    )
    max_id = "Az09_-" * 10 + "abcd"
    max_statement = "ok\tline\n\u200d" + "x" * (REPOSITORY_RULE_STATEMENT_MAX_CHARS - 9)
    from_dicts = validate_repository_rules([{"id": max_id, "statement": max_statement, "scope": []}])
    from_models = validate_repository_rules([RepositoryRule(id=max_id, statement=max_statement, scope=())])
    assert (len(max_id), len(max_statement), from_dicts is not None, from_dicts == from_models) == (
        REPOSITORY_RULE_ID_MAX_CHARS, REPOSITORY_RULE_STATEMENT_MAX_CHARS, True, True,
    )

    secret = "SECRET-STATEMENT-CANARY"
    too_many = [{"id": f"r{i}", "statement": "Keep handlers pure.", "scope": []}
                for i in range(REPOSITORY_RULES_MAX_COUNT + 1)]
    too_large = [{"id": f"r{i}", "statement": "a" * REPOSITORY_RULE_STATEMENT_MAX_CHARS, "scope": []}
                 for i in range((REPOSITORY_RULES_MAX_TOTAL_BYTES // REPOSITORY_RULE_STATEMENT_MAX_CHARS) + 2)]
    invalid_cases: list[tuple[object, str]] = [
        ("not-a-list", "sequence"),
        (b"bytes", "sequence"),
        ({"id": "r1", "statement": "x", "scope": []}, "sequence"),
        (["not-a-rule"], "mapping"),
        ([{"id": "r1", "statement": "x"}], "exactly id, statement, and scope"),
        ([{"id": "r1", "statement": "x", "scope": [], "extra": 1}], "exactly id, statement, and scope"),
        ([{"id": "", "statement": "x", "scope": []}], r"\[A-Za-z0-9_-\]"),
        ([{"id": "a" * (REPOSITORY_RULE_ID_MAX_CHARS + 1), "statement": "x", "scope": []}], r"\[A-Za-z0-9_-\]"),
        ([{"id": "bad id", "statement": "x", "scope": []}], r"\[A-Za-z0-9_-\]"),
        ([{"id": "bad.id", "statement": "x", "scope": []}], r"\[A-Za-z0-9_-\]"),
        ([{"id": "café", "statement": "x", "scope": []}], r"\[A-Za-z0-9_-\]"),
        ([{"id": "dup", "statement": "a", "scope": []}, {"id": "dup", "statement": "b", "scope": []}], "duplicate id"),
        ([{"id": "r1", "statement": 123, "scope": []}], "must be a string"),
        ([{"id": "r1", "statement": "   \n\t ", "scope": []}], "non-blank"),
        ([{"id": "r1", "statement": secret + "x" * REPOSITORY_RULE_STATEMENT_MAX_CHARS, "scope": []}],
         str(REPOSITORY_RULE_STATEMENT_MAX_CHARS)),
        ([{"id": "r1", "statement": f"{secret}\x00", "scope": []}], r"U\+0000"),
        ([{"id": "r1", "statement": f"{secret}\r\n", "scope": []}], r"U\+000D"),
        ([{"id": "r1", "statement": f"{secret}\u202e", "scope": []}], r"U\+202E"),
        ([{"id": "r1", "statement": f"{secret}\ufeff", "scope": []}], r"U\+FEFF"),
        ([{"id": "r1", "statement": f"{secret}\U000e0001", "scope": []}], r"U\+E0001"),
        ([{"id": "r1", "statement": "x", "scope": "src/**"}], "list of path globs"),
        ([{"id": "r1", "statement": "x", "scope": [123]}], "must be a string"),
        ([{"id": "r1", "statement": "x", "scope": [""]}], "relative POSIX path glob"),
        ([{"id": "r1", "statement": "x", "scope": ["/src/**"]}], "relative POSIX path glob"),
        ([{"id": "r1", "statement": "x", "scope": ["src\\**"]}], "relative POSIX path glob"),
        ([{"id": "r1", "statement": "x", "scope": ["../src/**"]}], "parent-traversal"),
        ([{"id": "r1", "statement": "x", "scope": ["src//a.py"]}], "empty or parent-traversal"),
        ([{"id": "r1", "statement": "x", "scope": ["src/"]}], "empty or parent-traversal"),
        ([{"id": "r1", "statement": "x", "scope": ["src/**\n"]}], "control or line-break"),
        ([{"id": "r1", "statement": "x", "scope": ["src/\u202e*"]}], r"U\+202E"),
        ([{"id": "r1", "statement": "x", "scope": ["a" * (REPOSITORY_RULE_SCOPE_GLOB_MAX_CHARS + 1)]}],
         str(REPOSITORY_RULE_SCOPE_GLOB_MAX_CHARS)),
        ([{"id": "r1", "statement": "x", "scope": [f"a/{i}.py" for i in range(REPOSITORY_RULE_MAX_SCOPE_GLOBS + 1)]}],
         str(REPOSITORY_RULE_MAX_SCOPE_GLOBS)),
        (too_many, str(REPOSITORY_RULES_MAX_COUNT)),
        (too_large, str(REPOSITORY_RULES_MAX_TOTAL_BYTES)),
    ]
    for bad_rules, pattern in invalid_cases:
        with pytest.raises(ValueError, match=pattern) as exc_info:
            validate_repository_rules(bad_rules)
        assert secret not in str(exc_info.value)

    # Confirm run_committed_review rejects invalid lists before source preparation or any model call.
    repo = subject_repo(tmp_path)
    base_req = request_for(repo)
    reviewer = Reviewer()
    install(monkeypatch, reviewer)
    for bad_rules, pattern in (
        ([{"id": "dup", "statement": "a", "scope": []}, {"id": "dup", "statement": "b", "scope": []}], "duplicate id"),
        ([{"id": "r1", "statement": f"{secret}\x00", "scope": []}], r"U\+0000"),
        (too_large, str(REPOSITORY_RULES_MAX_TOTAL_BYTES)),
    ):
        with pytest.raises(ValueError, match=pattern):
            await run_committed_review(replace(base_req, repository_rules=bad_rules))
    assert (reviewer.calls, (repo / ".daydream").exists()) == ([], False)


def _assert_decomposed_rule_scoping(
    reviewer: Reviewer, descriptor: dict[str, int | str], op_sentinel: str,
) -> None:
    discoveries = [c for c in reviewer.calls if c["kind"] == "discovery"]
    assert len(discoveries) >= 4
    seen_api_only = seen_ui_only = False
    for call in discoveries:
        assigned = set(call["work"]["work"]["targets"]["ids"])
        sent = _rules_from_instructions(call["review_system_instructions"])
        assert sent is not None
        sent_ids = [item["id"] for item in sent]
        expected_ids = [
            *(["rule-api"] if any(f.startswith("api/") for f in assigned) else []),
            *(["rule-ui"] if any(f.startswith("ui/") for f in assigned) else []),
            "rule-all",
        ]
        assert (sent_ids, "UNUSED-CANARY" in call["review_system_instructions"],
                call["work"]["profile"]["repository_rules"]) == (expected_ids, False, descriptor)
        recorded = call["recorded_system_prompt"](call["review_system_instructions"])
        assert (OPERATOR_GUIDANCE_LINE in recorded, op_sentinel in recorded,
                REPOSITORY_RULES_LINE in recorded, "ALL-CANARY" in recorded) == (True, False, True, False)
        seen_api_only = seen_api_only or sent_ids == ["rule-api", "rule-all"]
        seen_ui_only = seen_ui_only or sent_ids == ["rule-ui", "rule-all"]
    assert (seen_api_only, seen_ui_only) == (True, True)
    cross = next(c for c in reviewer.calls if c["kind"] == "cross_assignment")
    assert [r["id"] for r in (_rules_from_instructions(cross["review_system_instructions"]) or [])] == [
        "rule-api", "rule-ui", "rule-all",
    ]
    challenge = next(c for c in reviewer.calls if c["kind"] == "challenge")
    assert [r["id"] for r in (_rules_from_instructions(challenge["review_system_instructions"]) or [])] == [
        "rule-api", "rule-all",
    ]
    for judge in [c for c in reviewer.calls if c["work"] is None]:
        assert _rules_from_instructions(judge["review_system_instructions"]) is None
        assert all(c not in judge["review_system_instructions"]
                   for c in ("API-CANARY", "UI-CANARY", "ALL-CANARY", "UNUSED-CANARY"))


async def test_scoped_rules_reach_only_matching_dispatches_and_stay_withheld(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Rules reach a dispatch iff their scope matches an assigned changed file, never judges or evidence."""
    repo = tmp_path / "decomposed"
    base = {
        **{f"api/a{i:02d}.py": "VALUE = 1\n" for i in range(8)},
        **{f"ui/u{i:02d}.py": "VALUE = 1\n" for i in range(8)},
        "lib/core.py": "VALUE = 1\n",
    }
    seed_feature_branch(repo, base=base, feature=dict.fromkeys(base, "VALUE = 0\n"))
    rules = [
        {"id": "rule-api", "statement": "API-CANARY: validate inputs at api boundary.", "scope": ["api/**"]},
        {"id": "rule-ui", "statement": "UI-CANARY: never bypass state store in ui.", "scope": ["ui/**"]},
        {"id": "rule-all", "statement": "ALL-CANARY: avoid silent zero division.", "scope": []},
        {"id": "rule-unused", "statement": "UNUSED-CANARY: migrations stay reversible.", "scope": ["db/**"]},
    ]
    validated = validate_repository_rules(rules)
    assert validated is not None
    op_sentinel = "OP-CANARY-991"
    reviewer = Reviewer(claimed=lambda file: file == "api/a00.py")
    install(monkeypatch, reviewer)
    result = await run_committed_review(request_for(
        repo, change_summary=True, risk=True,
        operator_instructions=f"Focus ({op_sentinel}).", repository_rules=rules,
    ))
    sealed = sealed_of(result)
    assert (result.complete, sealed["settings"]["assignment_policy"]["decomposed"],
            sealed["settings"]["repository_rules"]) == (True, True, validated.descriptor)
    _assert_decomposed_rule_scoping(reviewer, validated.descriptor, op_sentinel)
    for canary in (op_sentinel, "API-CANARY", "UI-CANARY", "ALL-CANARY", "UNUSED-CANARY"):
        assert not evidence_holds(repo, canary)

    # Rules matching no changed file never reach any dispatch's instructions or tool schema.
    unmatched_repo = subject_repo(tmp_path / "unmatched")
    unmatched_reviewer = Reviewer()
    install(monkeypatch, unmatched_reviewer)
    unmatched_res = await run_committed_review(request_for(
        unmatched_repo, repository_rules=[{"id": "db-only", "statement": "NEVER-SENT-CANARY.", "scope": ["db/**"]}],
    ))
    assert sealed_of(unmatched_res)["settings"]["repository_rules"]["count"] == 1
    for call in unmatched_reviewer.calls:
        assert ("NEVER-SENT-CANARY" in call["review_system_instructions"],
                REPOSITORY_RULES_LINE in call["review_system_instructions"]) == (False, False)
        if call["work"] is not None:
            claim_props = call["output_schema"]["properties"]["claims"]["items"]["properties"]
            payload_props = claim_props["payload"]["properties"]
            assert ("rule_id" in payload_props, call["recorded_system_prompt"]) == (False, None)


def _rule_hooks(rejections: list[str], rounds: list[int]) -> dict[str, Any]:
    def discovery_hook(binding: HostToolBinding, value: dict[str, Any], _: int) -> dict[str, Any]:
        cited = _copy_claim(value["claims"][0], rule_id="no-zero-div")
        uncited = _copy_claim(value["claims"][1], rule_id=None)
        bad_batch = {**value, "claims": [_copy_claim(value["claims"][0], rule_id="invented-rule")]}
        binding.admit("bad-rule-id", "structured_output", bad_batch, terminal=True)
        with pytest.raises(HostToolRejected) as exc:
            binding.submit("bad-rule-id", bad_batch)
        rejections.append(str(exc.value))
        return {**value, "claims": [cited, uncited]}

    def challenge_hook(_binding: HostToolBinding, value: dict[str, Any], _: int) -> dict[str, Any]:
        rounds.append(len(rounds) + 1)
        if len(rounds) == 1:
            return {
                "verdicts": value["verdicts"],
                "claims": [{
                    "uid": value["verdicts"][0]["uid"], "revision": 1, "title": "Zero in api.py",
                    "payload": {
                        "claim": "VALUE becomes zero.", "trigger": "A caller divides by VALUE.",
                        "consequence": "Requests fail.", "grounds": "The captured change sets zero.",
                        "file": "api.py", "line": 1, "severity": "high", "rule_id": "strict-caller",
                        "evidence_refs": [{"source_id": "source:1", "basis": "supplied_diff", "source_range": None}],
                    },
                }],
            }
        return value

    return {"discovery": discovery_hook, "challenge": challenge_hook}


async def test_rule_id_flows_through_confirmation_publication_export_and_rejects_unknown(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Valid rule_id persists through confirmation, ReviewFinding and export; unknown ids are rejected."""
    original, identity, bundle, source = _bundle_fixture(tmp_path)
    policy = _hosted_policy(tmp_path)
    rules = [
        {"id": "no-zero-div", "statement": "Never allow zero divisor in api.", "scope": ["api.py"]},
        {"id": "strict-caller", "statement": "Caller must validate denominator.", "scope": ["caller.py"]},
    ]
    rejections, rounds = list[str](), list[int]()
    reviewer = Reviewer(claimed=lambda file: file in {"api.py", "caller.py"}, hooks=_rule_hooks(rejections, rounds))
    install(monkeypatch, reviewer)
    monkeypatch.setattr(PiBackend, "validate_hosted_policy", _readiness)
    result = await run_committed_review(CommittedReviewRequest(
        source=source, base=identity.to_dict()["materialization"]["requested_base_sha"],
        hosted_policy=policy, immutable_input=identity, immutable_bundle=bundle, repository_rules=rules,
    ))
    sealed = result.sealed
    assert (result.complete, len(rounds), len(rejections), "claim.payload.rule_id" in rejections[0],
            "invented-rule" in result.json_text) == (True, 2, 1, True, False)

    by_file = {claim.payload.file: claim for claim in sealed.findings}
    assert (by_file["api.py"].rule_id, by_file["api.py"].revision, by_file["caller.py"].rule_id) == (
        "strict-caller", 2, None,
    )
    raw_findings = cast("list[dict[str, Any]]", sealed.to_dict()["findings"])
    payloads = {entry["payload"]["file"]: entry["payload"] for entry in raw_findings}
    assert (payloads["api.py"]["rule_id"], "rule_id" in payloads["caller.py"]) == ("strict-caller", False)
    report = (policy.output_dir / "review-output.md").read_text(encoding="utf-8")
    assert "**Rule:** <code>strict-caller</code>" in report

    export_path = policy.output_dir / "findings.json"
    export_raw = json.loads(export_path.read_text(encoding="utf-8"))
    expected_map = {"api.py": "strict-caller", "caller.py": None}
    assert (export_raw["schema_version"], {e["path"]: e["rule_id"] for e in export_raw["findings"]},
            "invented-rule" in export_path.read_text(encoding="utf-8")) == (
        IMMUTABLE_RULES_FINDINGS_SCHEMA_VERSION, expected_map, False,
    )
    prov, local = identity.to_dict()["provenance"], identity.to_dict()["materialization"]
    loaded = load_findings_artifact(
        export_path, expected_repo=prov["repository"], expected_pr_number=prov["pr_number"],
        expected_head_sha=prov["head_sha"], expected_base_sha=prov["requested_base_sha"],
        expected_comparison_sha=prov["comparison_base_sha"],
    )
    assert {p.finding.path: p.finding.rule_id for p in loaded.findings} == expected_map
    rebuilt = build_committed_findings_artifact(
        GitRepo(original), sealed,
        snapshot_diff=immutable_review_diff(original, local["comparison_base_sha"], local["head_sha"]),
    )
    rebuilt_entries = cast("list[dict[str, Any]]", rebuilt["findings"])
    assert (rebuilt["schema_version"], {e["path"]: e["rule_id"] for e in rebuilt_entries}) == (
        IMMUTABLE_RULES_FINDINGS_SCHEMA_VERSION, expected_map,
    )

    # Submitting rule_id on a review without rules is refused by strict schema validation and never published.
    no_rules_repo = subject_repo(tmp_path / "no_rules")
    no_rule_rejections: list[str] = []

    def bad_without_rules(binding: HostToolBinding, value: dict[str, Any], _: int) -> dict[str, Any]:
        forged = {**value, "claims": [_copy_claim(value["claims"][0], rule_id="invented-rule")]}
        binding.admit("forged-no-rules", "structured_output", forged, terminal=True)
        with pytest.raises(HostToolRejected) as exc:
            binding.submit("forged-no-rules", forged)
        no_rule_rejections.append(str(exc.value))
        return value

    install(monkeypatch, Reviewer(hooks={"discovery": bad_without_rules}))
    no_rules_res = await run_committed_review(request_for(no_rules_repo))
    assert (no_rules_res.complete, len(no_rule_rejections), "invented-rule" in no_rules_res.json_text) == (
        True, 1, False,
    )


def _oneshot_rule_handler(seen_system: list[str]) -> Any:  # noqa: ANN401 -- httpx.MockTransport callback
    def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content)
        seen_system.append(body["messages"][0]["content"])
        schema_props = body["response_format"]["json_schema"]["schema"]["properties"]
        if "targets" in schema_props:
            content = json.dumps({
                "targets": [{"target_id": "api.py", "status": "reviewed", "reason": "", "evidence_refs": []}],
                "claims": [{
                    "uid": "", "revision": 0, "title": "Zero in api.py",
                    "payload": {
                        "claim": "X becomes zero.", "trigger": "Divisor is X.", "consequence": "Crash.",
                        "grounds": "Line 1 sets X = 0.", "file": "api.py", "line": 1, "severity": "high",
                        "rule_id": "r-api",
                        "evidence_refs": [{"source_id": "source:1", "basis": "supplied_diff", "source_range": None}],
                    },
                }],
                "need_more_context": None,
            })
        else:
            line = next(line for line in body["messages"][1]["content"].split("\n")
                        if "Committed review assignment: " in line)
            claim = json.loads(line.split("Committed review assignment: ", 1)[1])["claims"][0]
            content = json.dumps({
                "verdicts": [{
                    "uid": claim["uid"], "revision": claim["revision"], "verdict": "confirmed",
                    "duplicate_of": None, "grounds": "Confirmed against source.", "evidence_refs": [],
                }],
                "claims": [], "need_more_context": None,
            })
        return httpx.Response(200, json={
            "id": "msg-1", "choices": [{"finish_reason": "stop", "message": {"content": content}}],
        })
    return handler


async def test_one_shot_and_prior_decisions_with_repository_rules(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """One-shot carries scoped rules & rule_id; prior_decisions reuses on matching digest and fails on mismatch."""
    repo = (tmp_path / "repo").resolve()
    seed_feature_branch(repo, base={"api.py": "X = 1\n"}, feature={"api.py": "X = 0\n"})
    profile = _profile_with_pipeline(reviewer_investigation_budget_s=90, reviewer_tool_call_budget=40)
    rules_a = [{"id": "r-api", "statement": "Avoid zero.", "scope": ["api.py"]}]
    rules_b = [{"id": "r-api", "statement": "Avoid zero or negative.", "scope": ["api.py"]}]
    seen_system: list[str] = []

    install(monkeypatch, Reviewer())
    one_shot = OneShotConfig(
        endpoint_url="https://api.example.test/v1", model="fast", provider="test",
        transport=httpx.MockTransport(_oneshot_rule_handler(seen_system)),
    )
    res1 = await run_committed_review(request_for(repo, profile=profile, one_shot=one_shot, repository_rules=rules_a))
    sealed1 = res1.sealed
    assert (res1.complete, len(seen_system), sealed1.findings[0].rule_id) == (True, 2, "r-api")
    assert all(_rules_from_instructions(text) == rules_a for text in seen_system)
    rules_meta = cast("dict[str, Any]", sealed1.settings["repository_rules"])
    digest_a = str(rules_meta["sha256"])

    base_sha, head_sha = git(repo, "rev-parse", "main"), git(repo, "rev-parse", "HEAD")
    captured = capture_source(repo, tmp_path / "cap", base_sha=base_sha, head_sha=head_sha, local=False, exclude=[])
    diff_path = tmp_path / "cap.patch"
    diff_path.write_text(captured.diff, encoding="utf-8")
    inputs = StageInputs.capture(diff_path, list(captured.files), captured)
    graph, complete = build_import_graph(list(captured.files), captured.root)
    subject = analyzed_subject("committed", head_sha, base_sha, hashlib.sha256(captured.diff.encode()).hexdigest())
    keys = compute_target_cache_keys(inputs, graph, graph_complete=complete, root=captured.root, subject=subject)
    prior = PriorReviewDecisions(
        prior_run_id="run-rules-a", profile_digest=profile.digest, repository_rules_sha256=digest_a,
        targets=tuple(
            PriorTargetDecision(
                target_id=k.target_id, file=k.file, target_diff_sha256=k.target_diff_sha256,
                neighborhood_sha256=k.neighborhood_sha256, status="reviewed",
            ) for k in keys.values()
        ),
    )

    reviewer_same = Reviewer()
    install(monkeypatch, reviewer_same)
    res_same = await run_committed_review(request_for(
        repo, profile=profile, prior_decisions=prior, repository_rules=rules_a,
    ))
    assert (res_same.complete, res_same.sealed.terminal_result.targets["host_cached_unchanged"],
            reviewer_same.calls) == (True, 1, [])

    install(monkeypatch, Reviewer())
    res_diff = await run_committed_review(request_for(
        repo, profile=profile, prior_decisions=prior, repository_rules=rules_b,
    ))
    prior_meta = cast("dict[str, Any]", res_diff.sealed.settings["prior_decisions"])
    assert (prior_meta["reason"], res_diff.sealed.terminal_result.targets["host_cached_unchanged"]) == (
        "repository_rules_mismatch", 0,
    )


async def test_no_rules_is_byte_identical_for_absent_and_empty_lists(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """With repository_rules absent or empty, instructions, prompts, schemas, digests and exports are byte-identical."""
    _, identity, bundle, source = _bundle_fixture(tmp_path)
    monkeypatch.setattr(PiBackend, "validate_hosted_policy", _readiness)
    shared_policy = _hosted_policy(tmp_path, name="parity-shared")
    snapshots: list[dict[str, Any]] = []
    for label, rules_arg in (("none", None), ("empty_list", []), ("empty_tuple", ())):
        counter = iter(range(1, 100))
        monkeypatch.setattr(uuid, "uuid4", lambda c=counter: uuid.UUID(int=next(c)))
        monkeypatch.setattr(secrets, "token_hex", lambda n=16: "ab" * n)
        private_base = tmp_path.resolve() / f"parity-private-{label}"
        private_base.mkdir(parents=True)
        policy = replace(
            shared_policy, private_base=private_base, output_dir=tmp_path.resolve() / f"parity-out-{label}",
        )
        reviewer = Reviewer()
        install(monkeypatch, reviewer)
        result = await run_committed_review(CommittedReviewRequest(
            source=source, base=identity.to_dict()["materialization"]["requested_base_sha"],
            hosted_policy=policy, immutable_input=identity, immutable_bundle=bundle, repository_rules=rules_arg,
        ))
        export_bytes = (policy.output_dir / "findings.json").read_bytes()
        export_doc = json.loads(export_bytes)
        assert (export_doc["schema_version"], all("rule_id" not in e for e in export_doc["findings"]),
                "repository_rules" in result.sealed.settings) == (IMMUTABLE_FINDINGS_SCHEMA_VERSION, True, False)
        snapshots.append({
            "calls": [
                (c["kind"], c["review_system_instructions"], c["prompt"], c["output_schema"],
                 c["recorded_system_prompt"] is None)
                for c in reviewer.calls
            ],
            "sealed": result.json_text,
            "report": (policy.output_dir / "review-output.md").read_bytes(),
            "export": export_bytes,
            "planned_work_id": result.sealed.planned_work_id,
        })
    assert snapshots[0] == snapshots[1] == snapshots[2]

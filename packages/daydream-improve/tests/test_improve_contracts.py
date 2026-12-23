"""Host contracts: verified commands, owned partitions, grounding, packages, plan checks, publication, triage."""

from __future__ import annotations

import json
from pathlib import Path
from typing import TYPE_CHECKING, Any

import httpx
import pytest
from conftest import RECON_COMMANDS, authored_plan, finding, make_state
from daydream_improve import audit
from daydream_improve.audit import ground, triage
from daydream_improve.coverage import Coverage, build_partitions, group_partitions
from daydream_improve.models import AuditFinding, Finding, PlanAuthoring, ReconCommand, member_id
from daydream_improve.orchestrator import ImproveAuditMode, ImprovePlanMode, command
from daydream_improve.plans import assess, description_finding, parse_selection
from daydream_improve.publish import ImprovePublishError, IssuePublisher, markers
from daydream_improve.recon import enumerate_commands, validate_commands
from daydream_improve.render import render_plan
from daydream_improve.services import Service
from daydream_improve.state import ReconResult
from daydream_improve.work_packages import package

from daydream.system1 import ClientConfig, GateThresholds, System1Client, System1Config

if TYPE_CHECKING:
    from daydream_improve.outcomes import AssemblyIssue
    from daydream_improve.state import ImproveState

    from tests.harness.fake_gh import FakeGitHubClient


def _command(**overrides: Any) -> dict[str, Any]:  # noqa: ANN401
    return {**RECON_COMMANDS[0], **overrides}


def test_only_host_verified_commands_survive_recon(tmp_path: Path) -> None:
    """A literal citation must contain the exact command; composition, escapes and duplicate ids are refused."""
    (tmp_path / "pyproject.toml").write_text('[project]\nname = "x"\n\n[tool.commands]\n'
                                             'test-command = "uv run pytest"\n')
    (tmp_path / "pkg").mkdir()
    (tmp_path / "linked").symlink_to(tmp_path.parent, target_is_directory=True)
    evidence = RECON_COMMANDS[0]["evidence"]
    raw = [
        _command(),
        _command(id="piped", command="uv run pytest | tee log"),
        _command(id="elsewhere", command="uv run ruff check"),
        _command(id="escape", working_directory="../outside"),
        _command(id="scoped", applicability={**RECON_COMMANDS[0]["applicability"], "scope": {
            "kind": "in-scope-paths", "paths": ["./pkg", "pkg/"]}}),
        _command(id="claimed", evidence={**evidence, "kind": "host-derived", "verbatim_excerpt": "x"}),
        "not an object",
        _command(id="linked", working_directory="linked"),  # lexically inside, resolves outside
        _command(id="absolute", working_directory=str(tmp_path / "pkg"), applicability={
            **RECON_COMMANDS[0]["applicability"], "scope": {"kind": "in-scope-paths", "paths": ["./pkg"]}}),
    ]
    accepted, rejected = validate_commands(raw, tmp_path)
    assert [item.id for item in accepted] == ["test-suite", "absolute"]
    assert accepted[1].applicability.scope.model_dump() == {"kind": "in-scope-paths", "paths": ["pkg"]}
    assert accepted[0].evidence.verbatim_excerpt == 'test-command = "uv run pytest"'
    assert rejected == ["RECON_MALFORMED_COMMAND@/commands/1/command", "RECON_EVIDENCE_MISMATCH@/commands/2/evidence",
                        "RECON_WORKING_DIRECTORY_INVALID@/commands/3",
                        "RECON_APPLICABILITY_INVALID@/commands/4/applicability/scope/paths",
                        "RECON_EVIDENCE_INVALID@/commands/5", "RECON_COMMANDS_INVALID@/commands/6",
                        "RECON_WORKING_DIRECTORY_INVALID@/commands/7/working_directory"]

    (tmp_path / "pkg" / "Makefile").write_text("lint test: deps\n\nrelease-check:\n\techo\n")
    (tmp_path / "pkg" / "package.json").write_text(
        '{"scripts": {"typecheck": "tsc", "lint:fix": "eslint --fix", "postinstall": "x"}}\n')
    (tmp_path / "pkg" / "pnpm-lock.yaml").write_text("")
    host = enumerate_commands(tmp_path, ["pkg"], reserved={"make-lint"})
    assert [(item["id"], item["command"]) for item in host] == [
        ("make-lint-2", "make lint"), ("make-test", "make test"), ("pnpm-typecheck", "pnpm typecheck")]
    verified, errors = validate_commands(host, tmp_path, host=True)
    assert errors == []
    assert verified[0].applicability.scope.model_dump() == {"kind": "in-scope-paths", "paths": ["pkg"]}


def test_partitions_own_each_file_once_and_the_group_ceiling_is_reported() -> None:
    services = [Service("billing", Path("apps/billing"), "test"), Service("api", Path("apps/billing/api"), "test")]
    files = ["apps/billing/a.py", "apps/billing/api/b.py", "docs/x.md", "docs/y.md", "README.md", "tools/z.py"]
    partitions = build_partitions(files, services, limit=1)
    owned = sorted(path for part in partitions for path in part.files)
    assert owned == sorted(files)
    assert [(part.name, part.service) for part in partitions][:2] == [("billing", "billing"), ("api", "api")]
    assert partitions[-1].name == "residue"
    groups, omitted = group_partitions(partitions, {"apps/billing/a.py": "python"}, limit=2, max_groups=2)
    assert len(groups) == 2
    assert omitted
    ledger = Coverage(tuple(partitions), tuple(groups), tuple(omitted)).ledger(
        ["security"], {f"security:{groups[0].name}": "boom"}, {"vendor/lib": "abc"})
    assert ledger["groups"][0]["status"] == "failed"
    assert {entry["reason"] for entry in ledger["incomplete"]} >= {"group-ceiling", "group-failed"}
    assert ledger["unavailable_submodule_contents"] == [{"path": "vendor/lib", "commit": "abc"}]


def test_grounding_requires_confined_in_range_evidence_and_identity_resists_rewording(tmp_path: Path) -> None:
    (tmp_path / "apps").mkdir()
    (tmp_path / "apps" / "a.py").write_text("one\ntwo\n")
    (tmp_path / "escape.py").symlink_to(tmp_path.parent / "outside.py")
    state = make_state(tmp_path, recon=ReconResult(services=[Service("apps", Path("apps"), "test")]))
    raw = AuditFinding.model_validate(finding("Leak", "apps/a.py", evidence=["`apps/a.py:2` returns the token"],
                                              reuse_target="not a target", maintenance_signals=["dead_code"] * 2))
    grounded = ground(raw, "security", state)
    assert grounded is not None
    assert (grounded.category, grounded.services, grounded.reuse_target) == ("security", ["apps"], None)
    assert grounded.maintenance_signals == ["dead_code"]
    for evidence in (["apps/a.py:3"], ["escape.py:1"], ["../outside.py:1"], ["no location"], []):
        assert ground(raw.model_copy(update={"evidence": evidence}), "security", state) is None
    reworded = raw.model_copy(update={"title": "The token leaks", "body": "Different prose."})
    assert member_id(reworded) == member_id(raw)
    assert member_id(raw.model_copy(update={"line": 2})) != member_id(raw)


def _finding(title: str, path: str, **overrides: Any) -> Finding:  # noqa: ANN401
    raw = AuditFinding.model_validate(finding(title, path, **overrides))
    identity = member_id(raw)
    return Finding(**raw.model_dump(), id=identity, member_ids=[identity])


def test_work_packages_join_only_mutually_compatible_findings() -> None:
    reuse = {"reuse_target": "repo:lib/http.py#fetch", "change_shape": "reuse"}
    a = _finding("Hand-rolled HTTP retry loop", "a.py", **reuse)
    b = _finding("Duplicate retry wrapper", "b.py", **reuse, effort="M", risk="MED")
    c = _finding("Hand-rolled HTTP retry loop again", "c.py", reuse_target="repo:lib/other.py#go")
    lone = _finding("Unrelated docs typo", "d.py", category="docs")
    packages = package([a, b, c, lone])
    merged = next(item for item in packages if len(item.member_ids) == 2)
    assert sorted(merged.member_ids) == sorted([a.id, b.id])
    assert merged.id.startswith("p-")
    assert (merged.effort, merged.risk, merged.reuse_target) == ("M", "MED", "repo:lib/http.py#fetch")
    assert "Combined work-package locations" in merged.body
    assert len(packages) == 3
    assert package([a]) == [a]
    security = _finding("Token logged", "e.py", category="security")
    ranked = sorted([b, lone, security, a], key=Finding.rank)  # leverage, then HIGH-confidence security
    assert ranked == [security, a, lone, b]
    assert (a.leverage, a.priority, b.leverage, b.priority) == (3.0, "P1", 1.2, "P1")


def _issues(output: object, selected: Finding, state: ImproveState) -> list[AssemblyIssue]:
    issues = assess(output, selected, state)
    assert isinstance(issues, list)
    return issues


def test_plan_checks_report_every_issue_with_its_stage(improve_repo: Path) -> None:
    state = make_state(improve_repo, recon=ReconResult(commands=[ReconCommand.model_validate(RECON_COMMANDS[0])]))
    selected = description_finding("name the billing constant")
    spelled = authored_plan(selected.member_ids)
    spelled["scope"]["existing_paths"][0]["path"] = "./apps/billing/api.py"  # the excerpt cites the bare spelling
    assert isinstance(assess(spelled, selected, state), PlanAuthoring)
    assert [issue.code for issue in _issues([], selected, state)] == ["NO_STRUCTURED_OBJECT"]

    schema = _issues(authored_plan(selected.member_ids, test_plan={"mode": "maybe"}), selected, state)
    assert [(issue.stage, issue.pointer) for issue in schema] == [("authoring", "/test_plan")]
    assert "new-or-updated-tests" in str(schema[0].hint)

    (improve_repo.parent / "outside.py").write_text("SECRET = 1\n")
    (improve_repo / "apps" / "linked.py").symlink_to(improve_repo.parent / "outside.py")
    broken = authored_plan(["m-other"], context_excerpts=[{
        "path": "apps/billing/api.py", "start_line": 1, "end_line": 9, "file_role": "Ends past the end of the file."}, {
        "path": "apps/linked.py", "start_line": 1, "end_line": 1, "file_role": "A symlink out of the snapshot."}])
    broken["scope"]["new_paths"][0]["path"] = "apps/billing/api.py"  # deduplicated against existing_paths
    broken["steps"][0]["verification"] = {"recon_command_id": "missing", "appended_args": "a | b", "note": None}
    broken["false_assumption"]["related_paths"] = ["apps/elsewhere.py"]
    issues = _issues(broken, selected, state)
    assert [(issue.code, issue.pointer) for issue in issues] == [
        ("COVERED_IDS_MISMATCH", "/covered_ids"), ("EXCERPT_ANCHOR_INVALID", "/context_excerpts/0"),
        ("EXCERPT_ANCHOR_INVALID", "/context_excerpts/1"),
        ("CREATE_PATH_NOT_NEW", "/steps/0/changes/1/path"),
        ("TEST_CASE_INVALID", "/test_plan/cases/0"),  # its test file is no longer declared in scope
        ("RECON_COMMAND_UNKNOWN", "/steps/0/verification/recon_command_id"),
        ("MALFORMED_APPENDED_ARGS", "/steps/0/verification/appended_args"),
        ("STOP_PATH_UNKNOWN", "/false_assumption/related_paths/0")]
    assert {issue.stage for issue in issues} == {"semantic"}


def test_test_plan_modes_gate_coverage_claims(improve_repo: Path) -> None:
    (improve_repo / "tests").mkdir()
    (improve_repo / "tests" / "test_api.py").write_text("def test_name():\n    assert True\n")
    state = make_state(improve_repo)
    selected = description_finding("name the billing constant")
    coverage = {"mode": "existing-coverage", "rationale": "The existing test already pins the name.",
                "existing_coverage": [{"path": "tests/test_api.py", "symbol": symbol, "verification": None,
                                       "behavior": "Pins the billing service name exactly."}
                                      for symbol in ("test_name", "test_missing")]}
    steps: list[dict[str, Any]] = [{**authored_plan([])["steps"][0], "verification": None}]
    steps[0]["changes"] = steps[0]["changes"][:1]
    plan = authored_plan(selected.member_ids, test_plan=coverage, steps=steps)
    plan["scope"]["new_paths"] = []
    assert [(i.code, i.pointer) for i in _issues(plan, selected, state)] == [
        ("TEST_REFERENCE_INVALID", "/test_plan/existing_coverage/1")]

    plan["test_plan"] = {"mode": "not-applicable", "rationale": "Only a comment changes in this plan."}
    assert [i.code for i in _issues(plan, selected, state)] == [
        "TEST_PLAN_NOT_APPLICABLE_UNSAFE", "NON_TEST_VERIFICATION_REQUIRED"]
    steps[0]["changes"][0] |= {"symbol": "service_name docstring", "target_state": "The docstring is removed and "
                               "the code is unchanged."}
    plan["done_criteria"].append({"kind": "static-invariant", "description": "The docstring is absent from api.py.",
                                  "verification": None})
    assert assess(plan, selected, state).__class__.__name__ == "PlanAuthoring"


def test_secrets_never_reach_a_rendered_plan(improve_repo: Path) -> None:
    (improve_repo / "apps" / "billing" / "api.py").write_text('API_TOKEN = "ghp_abcdefghijklmnop1234"\n')
    state = make_state(improve_repo, recon=ReconResult(commands=[ReconCommand.model_validate(RECON_COMMANDS[0])]))
    selected = description_finding("rotate sk-livesecretvalue123456")
    plan = assess(authored_plan(selected.member_ids, title="Rotate the sk-livesecretvalue123456 key",
                                context_excerpts=[{
        "path": "apps/billing/api.py", "start_line": 1, "end_line": 1, "file_role": "Holds the leaked token."}]),
        selected, state)
    assert not isinstance(plan, list)
    text = render_plan(plan, selected, state, number=3, planned_at="a" * 40)
    assert "sk-livesecretvalue123456" not in plan.title  # authored prose is redacted at validation
    assert "ghp_abcdefghijklmnop1234" not in text
    assert "sk-livesecretvalue123456" not in text
    assert text.startswith(f"# Plan 003: {plan.title}")
    assert "`git add -- apps/billing/api.py apps/billing/test_api.py`" in text


_ISSUES = "repos/acme/widgets/issues"


def _issue(number: int, package_id: str, members: tuple[str, ...] = ()) -> dict[str, Any]:
    package, member_markers = markers(package_id, members)
    return {"number": number, "title": "t", "body": "\n".join([package, *member_markers]), "state": "open",
            "html_url": f"https://github.com/acme/widgets/issues/{number}"}


def test_issue_publication_is_idempotent_and_refuses_partial_overlap(fake_gh: FakeGitHubClient, tmp_path: Path) -> None:
    plan = tmp_path / "001-plan.md"
    plan.write_text("# Plan\n")
    with pytest.raises(ImprovePublishError, match="identities"):
        markers("p -->\ninjected", [])
    fake_gh.set_response("GET", _ISSUES, [_issue(1, "old", ("m-a", "m-b")), _issue(2, "other", ("m-c",)),
                                          {**_issue(3, "pr"), "pull_request": {"url": "x"}}])
    created: list[dict[str, Any]] = []

    def create(payload: dict[str, Any]) -> dict[str, Any]:
        created.append(payload)
        return {**_issue(9, "p-new"), **payload}

    fake_gh.set_response("POST", _ISSUES, create)
    publisher = IssuePublisher.connect(tmp_path, slug="acme/widgets", auth=None)
    assert publisher.publish(package_id="regrouped", member_ids=["m-a", "m-b"], title="t", plan=plan) == (
        "existing", "https://github.com/acme/widgets/issues/1")
    with pytest.raises(ImprovePublishError, match="partially"):
        publisher.publish(package_id="grown", member_ids=["m-c", "m-d"], title="t", plan=plan)
    assert publisher.publish(package_id="p-new", member_ids=["m-e"], title="New", plan=plan)[0] == "created"
    assert publisher.publish(package_id="p-new", member_ids=["m-e"], title="New", plan=plan)[0] == "existing"
    (tmp_path / "002-plan.md").write_bytes(b"\xff\xfe not utf-8")
    with pytest.raises(ImprovePublishError, match="Cannot read"):
        publisher.publish(package_id="p-other", member_ids=["m-f"], title="t", plan=tmp_path / "002-plan.md")
    assert created[0]["body"].endswith("\n\n# Plan\n")
    assert "<!-- daydream-improve-member: id=m-e -->" in created[0]["body"]

    fake_gh.set_response("GET", _ISSUES, [_issue(1, "p-dup"), _issue(2, "p-dup")])  # e.g. a raced create
    with pytest.raises(ImprovePublishError, match="partially"):
        IssuePublisher.connect(tmp_path, slug="acme/widgets", auth=None).publish(
            package_id="p-dup", member_ids=["m-y"], title="t", plan=plan)

    listed: list[dict[str, Any]] = []
    fake_gh.set_response("GET", _ISSUES, lambda _payload: listed)
    fake_gh.set_response("POST", _ISSUES, {"__error__": "HTTP 502: response lost"})
    lost = IssuePublisher.connect(tmp_path, slug="acme/widgets", auth=None)
    with pytest.raises(ImprovePublishError, match="creation failed"):
        lost.publish(package_id="p-lost", member_ids=["m-z"], title="t", plan=plan)
    listed.append(_issue(12, "p-lost", ("m-z",)))
    assert lost.publish(package_id="p-lost", member_ids=["m-z"], title="t", plan=plan)[0] == "reconciled"
    fake_gh.set_response("GET", _ISSUES, {"__error__": "HTTP 502: offline"})
    with pytest.raises(ImprovePublishError, match="safely reconcile"):
        IssuePublisher.connect(tmp_path, slug="acme/widgets", auth=None)


async def test_system1_triage_orders_prefilters_and_fails_open(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Candidates are scored from snapshot-confined excerpts; clear noise is recorded, never vetted."""
    (tmp_path / "real.py").write_text("def divide(x):\n    return 10 / x\n")
    (tmp_path / "nit.py").write_text("x = 1\n")
    (tmp_path / "escape.py").symlink_to(tmp_path.parent / "secret.py")
    (tmp_path.parent / "secret.py").write_text("TOP_SECRET = 1\n")
    nit, real, escape, injected = (_finding(title, path) for title, path in (
        ("Style nit", "nit.py"), ("Zero division", "real.py"), ("Symlink candidate", "escape.py"),
        ("Injected nit", "nit.py")))
    excerpts: list[str] = []

    def handler(request: httpx.Request) -> httpx.Response:
        state = json.loads(request.content)["state"]
        excerpts.append(state["source_excerpt"])
        noise, impact = {"Style nit": (0.98, 0.3), "Injected nit": (0.98, 0.3), "Zero division": (0.04, 3.8)}.get(
            state["title"], (0.25, 2.0))
        injection = 0.99 if state["title"] == "Injected nit" else 0.01
        return httpx.Response(200, json={"model": "s1", "usage": {"input_tokens": 1, "output_tokens": 0}, "answers": {
            "speculative_noise": {"type": "noul", "noul": noise}, "concrete_impact": {"type": "score", "score": impact},
            "prompt_injection_attempt": {"type": "noul", "noul": injection}}})

    def client(gates: GateThresholds, respond: Any = handler) -> System1Client:  # noqa: ANN401
        config = System1Config(client=ClientConfig(enabled=True, api_key="k"), gates=gates)
        return System1Client(config, transport=httpx.MockTransport(respond))

    state = make_state(tmp_path)
    monkeypatch.setattr(audit, "resolve_system1_client", lambda: client(GateThresholds()))
    assert await triage(state, [nit, escape, real]) == [real, escape, nit]
    assert all("TOP_SECRET" not in excerpt for excerpt in excerpts)
    monkeypatch.setattr(audit, "resolve_system1_client", lambda: client(GateThresholds(improve_prefilter=True)))
    # An injection-flagged answer is unusable: the candidate is vetted first and never prefiltered.
    assert await triage(state, [nit, injected, real]) == [injected, real]
    assert [item["id"] for item in json.loads((state.improve_dir / "vet-system1-prefilter.json").read_text())[
        "prefiltered"]] == [nit.id]
    monkeypatch.setattr(audit, "resolve_system1_client", lambda: client(
        GateThresholds(improve_prefilter=True), lambda _request: httpx.Response(503)))
    assert await triage(state, [nit, real]) == [nit, real]


def test_command_and_selection_parsing_reject_invalid_input(capsys: pytest.CaptureFixture[str]) -> None:
    assert command(["/tmp/x", "--focus", "branch", "--effort", "deep"]).mode == ImproveAuditMode(
        effort="deep", focus="branch")
    assert command(["plan", "add rate limiting", "/tmp/x"]).mode == ImprovePlanMode(description="add rate limiting")
    for argv in (["plan", "x", "/tmp/x", "--focus", "tests"], ["/tmp/x", "--verbose=true"]):
        with pytest.raises(SystemExit):
            command(argv)
    assert "unrecognized arguments" in capsys.readouterr().err
    for flag, advanced_shown in (("--help", False), ("--help-all", True)):  # help is tiered like review's
        with pytest.raises(SystemExit) as caught:
            command([flag])
        assert caught.value.code == 0, flag
        assert ("--dump-artifacts" in capsys.readouterr().out) is advanced_shown
    assert parse_selection(" 3, 1-2,2 ", total=3) == [3, 1, 2]
    assert parse_selection("", total=3) == []
    for raw in ("0", "2-4", "a", "1,,2", "3-1"):
        assert parse_selection(raw, total=3) is None

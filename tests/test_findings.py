import copy
import json
from functools import partial
from pathlib import Path
from typing import TYPE_CHECKING, Any, cast

import pytest

from daydream import findings as fnd
from daydream.fix.models import ExecutionKey, PackageFacts, TestPassed
from daydream.git.repo import GitRepo
from daydream.review_publish.models import PRInfo, ReviewFinding
from tests.harness.git_helpers import git, seed_feature_branch
from tests.harness.review_result import finding, findings_artifact, terminal_result

if TYPE_CHECKING:
    import os
_FINDING = finding(fingerprint="f" * 64, line=12, title="T", body="B")
_MAX = fnd.MAX_ARTIFACT_BYTES
def _reject_write(path: Path, artifact: dict[str, Any], match: str | None = None) -> None:
    with pytest.raises(fnd.FindingsValidationError, match=match):
        fnd.write_findings_artifact(path, artifact)
def _reject_load(path: Path, match: str | None = None, *, head_sha: str = "h" * 40) -> None:
    with pytest.raises(fnd.FindingsValidationError, match=match):
        fnd.load_findings_artifact(path, expected_repo="o/r", expected_pr_number=7, expected_head_sha=head_sha)
def _load(path: Path, *, head_sha: str = "h" * 40, immutable: bool = False) -> Any:  # noqa: ANN401 -- FindingsArtifact
    extra = {"expected_base_sha": "b" * 40, "expected_comparison_sha": "c" * 40} if immutable else {}
    return fnd.load_findings_artifact(path,expected_repo="o/r",expected_pr_number=7,expected_head_sha=head_sha,**extra)
_imm = partial(_load, head_sha="a" * 40, immutable=True)
def immutable_findings_artifact(findings:list[dict[str,Any]]|None=None,*,state:str="complete")->dict[str,Any]:
    immutable: dict[str, Any] = {
        "schema_version": 1,
        "provenance": {"repository": "o/r", "pr_number": 7, "head_sha": "a" * 40, "requested_base_sha": "b" * 40,
                       "comparison_base_sha": "c" * 40, "title": "Historical PR title", "body": "Historical PR body",
                       "context": ""},
        "materialization": {"kind": "synthetic", "head_sha": "1" * 40, "requested_base_sha": "2" * 40,
                            "comparison_base_sha": "2" * 40, "head_tree_sha": "3" * 40, "comparison_tree_sha": "4" * 40,
                            "review_diff_key": "6" * 64, "bundle_sha256": "7" * 64}}
    terminal = terminal_result(state, head_sha=immutable["materialization"]["head_sha"])
    terminal["analyzed_revision"].update(kind="immutable", merge_base_sha="2" * 40, diff_key="6" * 64)
    return findings_artifact(findings or [], schema_version=fnd.IMMUTABLE_FINDINGS_SCHEMA_VERSION, head_sha="a" * 40,
                             terminal_result=terminal, immutable_input=immutable)
def _size(artifact: dict[str, Any]) -> int:
    return len((json.dumps(artifact, indent=2, ensure_ascii=False) + "\n").encode("utf-8"))
def test_failed_writes_never_replace_prior_output(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    fnd.write_findings_artifact(tmp_path / "valid.json", immutable_findings_artifact())
    mutations: list[Any] = [
        lambda a: a.update(head_sha="d" * 40),
        lambda a: a["terminal_result"]["analyzed_revision"].update(merge_base_sha="d" * 40),
        lambda a: a.pop("immutable_input"), lambda a: a.pop("terminal_result"),
        lambda a: a["terminal_result"]["analyzed_revision"].update(kind="worktree"),
        lambda a: a["terminal_result"].pop("phases"),
        lambda a: a.update(review_context={"verification": {"status": "?", "value": None}, "author_reported": None}),
        lambda a: a.update(findings=[_FINDING], terminal_result=terminal_result("failed", projection_valid=False)),
        lambda a: a.update(run_info="é" * (_MAX // 2))]
    path = tmp_path / "prior.json"
    path.write_bytes(b"prior completed output")
    for index, mutate in enumerate(mutations):
        artifact = immutable_findings_artifact() if index < 3 else findings_artifact()
        mutate(artifact)
        _reject_write(path, artifact)
        assert path.read_bytes() == b"prior completed output"
    with monkeypatch.context() as serializer:
        serializer.setattr(json, "dumps", lambda *_a, **_k: (_ for _ in ()).throw(ValueError("cannot serialize")))
        _reject_write(path, findings_artifact())
    assert (path.read_bytes(), list(tmp_path.glob("*.tmp"))) == (b"prior completed output", [])
def test_untrusted_and_oversized_reads_fail_closed(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    path = tmp_path / "artifact.json"
    path.write_text(json.dumps(findings_artifact([_FINDING])))
    loaded = _load(path)
    assert (loaded.analysis_complete, loaded.coverage_notice, loaded.findings[0].posted_line) == (True, (), 12)
    _reject_load(path, "head_sha", head_sha="d" * 40)
    path.write_text(json.dumps(findings_artifact(terminal_result=terminal_result("incomplete"))))
    assert _load(path).coverage_notice == (
        "Review analysis is incomplete; required coverage was not completed (backend_failure).",
    )
    earlier = json.dumps(findings_artifact([{**_FINDING, "is_cross_stack": False}], schema_version=2))
    for raw, message in (('{"schema_version": 2', "parse"), ("[" * 2000 + "0" + "]" * 2000, "artifact"),
                         (json.dumps(findings_artifact(run_info="\ud800")), "encoding"), (earlier, "version 2")):
        path.write_text(raw)
        _reject_load(path, message)
    path.write_bytes(b"\xff")
    _reject_load(path, "read failed")
    path.write_text("[" + " " * _MAX)
    with monkeypatch.context() as unparsed:
        unparsed.setattr(json, "loads", lambda *_a, **_k: pytest.fail("Oversized raw input reached JSON parsing"))
        _reject_load(path, "size")
    path.write_text("{}")
    real_stat, real_open, read_sizes = Path.stat, Path.open, list[int]()
    def grow_after_stat(self: Path, *args: Any, **kwargs: Any) -> os.stat_result:  # noqa: ANN401
        metadata = real_stat(self, *args, **kwargs)
        return (self.write_bytes(b"x" * (_MAX + 1)), metadata)[1] if self == path else metadata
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
    _reject_load(path, "size")
    assert read_sizes == [_MAX + 1], "Bound the actual read before decode or parsing"
    cited, uncited = {**_FINDING, "rule_id": "no-raw-sql"}, {**_FINDING, "fingerprint": "e" * 64, "rule_id": None}
    cases = ((fnd.FINDINGS_SCHEMA_VERSION, findings_artifact([_FINDING]), _load, [None]),
             (fnd.IMMUTABLE_FINDINGS_SCHEMA_VERSION, immutable_findings_artifact([_FINDING]), _imm, [None]),
             (10, findings_artifact([cited, uncited], schema_version=10), _load, ["no-raw-sql", None]),
             (11, immutable_findings_artifact([cited, uncited]) | {"schema_version": 11}, _imm, ["no-raw-sql", None]))
    for version, artifact, loader, expected in cases:
        rule_path = tmp_path / f"v{version}.json"
        fnd.write_findings_artifact(rule_path, artifact)
        assert ((loaded := loader(rule_path)).schema_version,
                [p.finding.rule_id for p in loaded.findings]) == (version, expected)
    bad_rule_writes = (
        findings_artifact([{**_FINDING, "rule_id": "r1"}], schema_version=fnd.FINDINGS_SCHEMA_VERSION),
        immutable_findings_artifact([{**_FINDING, "rule_id": None}]),
        findings_artifact([_FINDING], schema_version=fnd.RULES_FINDINGS_SCHEMA_VERSION),
        findings_artifact([{**_FINDING, "rule_id": "bad id!"}], schema_version=fnd.RULES_FINDINGS_SCHEMA_VERSION),
        findings_artifact([{**_FINDING, "rule_id": ""}], schema_version=fnd.RULES_FINDINGS_SCHEMA_VERSION),
        findings_artifact([{**_FINDING, "rule_id": "r" * 65}], schema_version=fnd.RULES_FINDINGS_SCHEMA_VERSION),
    )
    for index, artifact in enumerate(bad_rule_writes):
        _reject_write(tmp_path / f"bad-rules-{index}.json", artifact)
def test_optional_context_fits_remaining_budget_without_changing_findings(
        tmp_path: Path, caplog: pytest.LogCaptureFixture, monkeypatch: pytest.MonkeyPatch) -> None:
    key = ExecutionKey(session_id="s", argv=("uv", "run", "pytest"), tree_key="t", head_sha="h" * 40,
                       package=PackageFacts(runner="uv", interpreter=None, config_digest="d" * 64))
    verdict = {"runs": [TestPassed(key=key, output_tree_key="t").model_dump(mode="json")]}
    context = {"verification": {"status": "available", "value": {"test-verdict.json": verdict}},
               "author_reported": {"source": "pull_request_body", "head_sha": "h" * 40, "body": "b" * 4096,
                                   "truncated": True}}
    valid = findings_artifact([_FINDING])
    trimmed = valid | {"review_context": context | {"author_reported": None}}
    with monkeypatch.context() as capped:
        capped.setattr("daydream.findings.MAX_ARTIFACT_BYTES", _size(trimmed))
        fnd.write_findings_artifact(tmp_path / "trimmed.json", valid | {"review_context": copy.deepcopy(context)})
    assert json.loads((tmp_path / "trimmed.json").read_text()) == trimmed
    core = valid | {"run_info": ""}
    core["run_info"] = "x" * (_MAX - _size(core))
    path = tmp_path / "fitted.json"
    fnd.write_findings_artifact(path, core | {"review_context": context})
    assert (path.stat().st_size, json.loads(path.read_text()), _load(path).analysis_complete) == (_MAX, core, True)
    assert context["author_reported"] is not None
    assert "Optional review context omitted" in caplog.text
    warned = core | {"review_warnings": ["challenge: host_wall_budget_exhaustion"]}
    fits = warned | {"run_info": core["run_info"][_size(warned) - _size(core):]}
    fnd.write_findings_artifact(path, fits | {"review_context": context})
    assert json.loads(path.read_text()) == fits
    fnd.write_findings_artifact(path, warned | {"review_context": context})
    assert json.loads(path.read_text()) == core
    assert "Optional review context, review warnings omitted" in caplog.text
def test_build_findings_artifact_selects_rule_schema_for_ordinary_findings(tmp_path: Path) -> None:
    repo = tmp_path / "repo"
    head = seed_feature_branch(repo, base={"a.py": "X = 1\n"}, feature={"a.py": "X = 2\n"})
    base_sha = git(repo, "rev-parse", "main")
    diff = git(repo, "diff", f"{base_sha}..{head}")
    pr = PRInfo(7, head, base_sha, "main", "feature", "o", "r", "")
    plain = ReviewFinding(path="a.py", line=1, title="Plain", body="Body", fingerprint="1" * 64)
    cited = ReviewFinding(path="a.py", line=1, title="Rule", body="Body", fingerprint="2" * 64, rule_id="rule_1")
    handoff = fnd.Handoff(terminal_result(head_sha=head), diff)
    plain_artifact = fnd.build_findings_artifact(GitRepo(repo), pr, [plain], handoff)
    plain_entries = cast("list[dict[str, Any]]", plain_artifact["findings"])
    assert (plain_artifact["schema_version"], "rule_id" in plain_entries[0]) == (8, False)
    rules_artifact = fnd.build_findings_artifact(GitRepo(repo), pr, [cited, plain], handoff)
    rule_entries = cast("list[dict[str, Any]]", rules_artifact["findings"])
    assert (rules_artifact["schema_version"], [entry["rule_id"] for entry in rule_entries]) == (10, ["rule_1", None])

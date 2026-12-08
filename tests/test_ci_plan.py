"""CI policy at its CLI boundary: real commits/merges, external GitHub stubbed."""

from __future__ import annotations

import copy
import io
import json
import runpy
import subprocess
import sys
import zipfile
from pathlib import Path
from typing import TYPE_CHECKING, Any
from urllib.parse import parse_qs, urlsplit

import pytest

if TYPE_CHECKING:
    from collections.abc import Callable

_SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "ci_plan.py"
_REPO = "acme/widgets"
_RULES = f"repos/{_REPO}/rules/branches/main"
_RULESET = f"repos/{_REPO}/rulesets/42"
_RUNS = f"repos/{_REPO}/actions/workflows/ci.yml/runs"
_ARTIFACTS = f"repos/{_REPO}/actions/runs/101/artifacts"
_ARCHIVE = f"repos/{_REPO}/actions/artifacts/202/zip"
_QUEUE_RULE = {"type": "merge_queue", "ruleset_id": 42, "ruleset_source": _REPO, "ruleset_source_type": "Repository"}
_CHECK_RULE = {"type": "required_status_checks",
               "parameters": {"required_status_checks": [{"context": "check", "integration_id": 15368}]}}
_QUEUE_RULESET = {"id": 42, "source": _REPO, "source_type": "Repository", "target": "branch",
                  "enforcement": "active", "rules": [{"type": "merge_queue"}], "bypass_actors": []}
_QUEUE_REF = "refs/heads/gh-readonly-queue/main/pr-7-queue"
_BYPASS = [{"actor_id": 7, "actor_type": "Team", "bypass_mode": "always"}]
_DROP = object()
_GH_ERROR = subprocess.CalledProcessError(1, "gh")
_FULL, _BASIC, _REUSE = "full=true\nmode=full\n", "full=false\nmode=basic\n", "full=false\nmode=reuse\n"
type Invoke = Callable[..., tuple[str, str]]


def _git(repo: Path, *args: str) -> str:
    return subprocess.check_output(["git", "-C", str(repo), *args], text=True).strip()


def _commit(repo: Path, path: str) -> str:
    file = repo / path
    file.parent.mkdir(parents=True, exist_ok=True)
    file.write_text(file.read_text() + "change\n" if file.exists() else "change\n")
    _git(repo, "add", path)
    _git(repo, "-c", "commit.gpgsign=false", "commit", "-m", "fixture change")
    return _git(repo, "rev-parse", "HEAD")


def _patched(value: dict[str, Any], fields: dict[str, object]) -> dict[str, Any]:
    return {key: item for key, item in {**value, **fields}.items() if item is not _DROP}


@pytest.fixture
def ci_cli(git_repo: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Invoke:
    namespace = runpy.run_path(str(_SCRIPT))
    responses: dict[str, Any] = {}
    event_path, output, summary = tmp_path / "event.json", tmp_path / "output", tmp_path / "summary"
    monkeypatch.chdir(git_repo)
    for name, value in (("GITHUB_REPOSITORY", _REPO), ("GITHUB_EVENT_PATH", str(event_path)),
                        ("GITHUB_OUTPUT", str(output)), ("GITHUB_RUN_ID", "101"),
                        ("GITHUB_STEP_SUMMARY", str(summary))):
        monkeypatch.setenv(name, value)

    def api_bytes(endpoint: str) -> bytes:
        url = urlsplit(endpoint)
        query = parse_qs(url.query)
        if url.path == _RUNS:
            # Exercise the actual query too: successful queue evidence only.
            assert (query["event"], query["status"]) == (["merge_group"], ["success"])
        if url.path.startswith(f"repos/{_REPO}/rulesets/"):
            assert query["includes_parents"] == ["true"]
        value = responses[url.path]
        if isinstance(value, Exception):
            raise value
        return value if isinstance(value, bytes) else json.dumps(value).encode()

    monkeypatch.setitem(namespace["main"].__globals__, "api_bytes", api_bytes)

    def invoke(event: dict[str, Any], *, event_name: str = "pull_request", replies: dict[str, Any] | None = None,
               record: Path | None = None, github_sha: str | None = None) -> tuple[str, str]:
        event_path.write_text(json.dumps(event))
        responses.clear()
        responses.update(replies or {})
        monkeypatch.setenv("GITHUB_EVENT_NAME", event_name)
        monkeypatch.setenv("GITHUB_SHA", github_sha or _git(git_repo, "rev-parse", "HEAD"))
        command = ["record", "--proof-dir", str(record)] if record else ["plan"]
        monkeypatch.setattr(sys, "argv", [str(_SCRIPT), *command])
        output.write_text("")
        summary.write_text("")
        namespace["main"]()
        return output.read_text(), summary.read_text()

    return invoke


def _pr(base: str, head: str, **base_fields: object) -> dict[str, Any]:
    return {"number": 7, "pull_request": {
        "base": {"sha": base, "ref": "main", "repo": {"full_name": _REPO}, **base_fields},
        "head": {"sha": head, "ref": "feature"},
    }}


def _group(base: str, head: str, **group_fields: str) -> dict[str, Any]:
    return {"action": "checks_requested", "repository": {"full_name": _REPO}, "merge_group": {
        "base_ref": "refs/heads/main", "base_sha": base, "head_ref": _QUEUE_REF, "head_sha": head, **group_fields,
    }}


# Each fault: (event base fields, queue-rule fields, ruleset fields, raw replacement replies).
_PR_FAULTS: dict[str, tuple[dict[str, object], dict[str, object], dict[str, object], dict[str, Any]]] = {
    "no-queue": ({}, {}, {}, {_RULES: []}),
    "api": ({}, {}, {}, {_RULES: _GH_ERROR}),
    "malformed": ({}, {}, {}, {_RULES: {"type": "merge_queue"}}),
    "missing-check": ({}, {}, {}, {_RULES: [{"type": "merge_queue"}]}),
    "wrong-app": ({}, {}, {}, {_RULES: [_QUEUE_RULE, {"type": "required_status_checks", "parameters": {
        "required_status_checks": [{"context": "check", "integration_id": 999}]}}]}),
    "wrong-repository": ({"repo": {"full_name": "other/repo"}}, {}, {}, {}),
    "wrong-branch": ({"ref": "release"}, {}, {}, {}),
    "missing-origin": ({}, {"ruleset_source": _DROP}, {}, {}),
    "invalid-id": ({}, {"ruleset_id": True}, {}, {}),
    "null-source": ({}, {"ruleset_source": None}, {"source": None}, {}),
    "empty-source": ({}, {"ruleset_source": ""}, {"source": ""}, {}),
    "null-source-type": ({}, {"ruleset_source_type": None}, {"source_type": None}, {}),
    "unknown-source-type": ({}, {"ruleset_source_type": "Unknown"}, {"source_type": "Unknown"}, {}),
    "bypass": ({}, {}, {"bypass_actors": _BYPASS}, {}),
    "omitted-bypass": ({}, {}, {"bypass_actors": _DROP}, {}),
    "null-bypass": ({}, {}, {"bypass_actors": None}, {}),
    "inaccessible": ({}, {}, {}, {_RULESET: _GH_ERROR}),
    "malformed-ruleset": ({}, {}, {}, {_RULESET: []}),
    "wrong-id": ({}, {}, {"id": 99}, {}),
    "float-id": ({}, {}, {"id": 42.0}, {}),
    "wrong-source": ({}, {}, {"source": "other/repo"}, {}),
    "wrong-source-type": ({}, {}, {"source_type": "Organization"}, {}),
    "wrong-target": ({}, {}, {"target": "tag"}, {}),
    "inactive": ({}, {}, {"enforcement": "evaluate"}, {}),
    "missing-queue": ({}, {}, {"rules": []}, {}),
    "other-queue-bypass": ({}, {}, {}, {
        _RULES: [_QUEUE_RULE, {**_QUEUE_RULE, "ruleset_id": 99}, _CHECK_RULE],
        f"repos/{_REPO}/rulesets/99": {**_QUEUE_RULESET, "id": 99, "bypass_actors": _BYPASS}}),
}


def test_ci_cli_pr_gate_is_basic_only_under_a_verified_bypass_free_queue(git_repo: Path, ci_cli: Invoke) -> None:
    base = _git(git_repo, "rev-parse", "HEAD")
    head = _commit(git_repo, "tests/test_contract.py")
    # A ruleset is verified at its own origin, whichever level declares it.
    for source_type, source in (("Repository", _REPO), ("Organization", "acme"), ("Enterprise", "acme-enterprise")):
        rule = {**_QUEUE_RULE, "ruleset_source": source, "ruleset_source_type": source_type}
        origin = {**_QUEUE_RULESET, "source": source, "source_type": source_type}
        assert ci_cli(_pr(base, head), replies={_RULES: [rule, _CHECK_RULE], _RULESET: origin})[0] == _BASIC
    # Every unverifiable queue or bypassable ruleset keeps the complete PR gate.
    for fault, (event_fields, rule_fields, ruleset_fields, raw) in _PR_FAULTS.items():
        replies = {_RULES: [_patched(_QUEUE_RULE, rule_fields), _CHECK_RULE],
                   _RULESET: _patched(_QUEUE_RULESET, ruleset_fields), **raw}
        assert ci_cli(_pr(base, head, **event_fields), replies=replies)[0] == _FULL, fault


def _successful_merge_proof(repo: Path, ci_cli: Invoke, tmp_path: Path) -> tuple[str, dict[str, Any], dict[str, Any]]:
    base = _git(repo, "rev-parse", "HEAD")
    _git(repo, "checkout", "-b", "feature")
    _commit(repo, "daydream/app.py")
    _git(repo, "checkout", "main")
    _git(repo, "-c", "commit.gpgsign=false", "merge", "--no-ff", "feature", "-m", "tested queue merge")
    merge = _git(repo, "rev-parse", "HEAD")
    ci_cli(_group(base, merge), event_name="merge_group", record=tmp_path / "proof")
    proof = json.loads((tmp_path / "proof/proof.json").read_text())
    assert proof["commit"] == proof["head_sha"] == merge
    assert proof["tree"] == _git(repo, "rev-parse", "HEAD^{tree}")
    assert proof["base_tree"] == _git(repo, "rev-parse", f"{base}^{{tree}}")
    assert (proof["event"], proof["gate"], proof["schema"]) == ("merge_group", "full", 2)
    # Real local transport proves historical checkout object retrieval.
    _git(repo, "remote", "add", "origin", str(repo))
    replies: dict[str, Any] = {
        _RUNS: {"workflow_runs": [{
            "id": 101, "event": "merge_group", "conclusion": "success", "path": ".github/workflows/ci.yml",
            "repository": {"full_name": _REPO}, "head_sha": merge,
            "head_branch": _QUEUE_REF.removeprefix("refs/heads/"),
            "html_url": "https://github.com/acme/widgets/actions/runs/101",
        }]},
        _ARTIFACTS: {"artifacts": [{"id": 202, "name": "ci-proof", "expired": False, "size_in_bytes": 800}]},
    }
    return base, proof, replies


def _archive(proof: dict[str, Any]) -> bytes:
    stream = io.BytesIO()
    with zipfile.ZipFile(stream, "w") as archive:
        archive.writestr("proof.json", json.dumps(proof))
    return stream.getvalue()


def _push(repo: Path, before: str, replies: dict[str, Any]) -> dict[str, Any]:
    sha = _git(repo, "rev-parse", "HEAD")
    replies[f"repos/{_REPO}/commits/{sha}/pulls"] = [{
        "number": 7, "merged_at": "2026-10-14T12:00:00Z", "merge_commit_sha": sha,
        "base": {"ref": "main", "repo": {"full_name": _REPO}},
    }]
    return {"ref": "refs/heads/main", "before": before, "after": sha}


def test_ci_cli_reuses_last_verified_queue_tree_from_run_inventory(
    git_repo: Path, ci_cli: Invoke, tmp_path: Path,
) -> None:
    base, old_proof, replies = _successful_merge_proof(git_repo, ci_cli, tmp_path)
    tested = _commit(git_repo, "daydream/base_change.py")
    assert ci_cli(_group(base, tested), event_name="merge_group")[0] == _FULL
    ci_cli(_group(base, tested), event_name="merge_group", record=tmp_path / "proof")
    proof = json.loads((tmp_path / "proof/proof.json").read_text())
    _git(git_repo, "reset", "--soft", base)
    _git(git_repo, "-c", "commit.gpgsign=false", "commit", "-m", "queue squash result")
    assert _git(git_repo, "rev-parse", "HEAD") != proof["commit"]
    assert _git(git_repo, "rev-parse", "HEAD^{tree}") == proof["tree"]
    master_ref = _QUEUE_REF.replace("/main/", "/master/")
    # (run fields, artifact fields or None for no artifact, proof fields); only the last is valid.
    candidates: list[tuple[dict[str, Any], dict[str, Any] | None, dict[str, Any]]] = [
        ({"head_sha": old_proof["commit"]}, {}, old_proof),
        *(({}, {}, {key: value}) for key, value in (
            ("head_sha", "f" * 40), ("repository", "other/repo"), ("run_id", 999), ("commit", "f" * 40),
            ("base_tree", "f" * 40), ("event", "pull_request"), ("gate", "basic"))),
        ({"head_branch": master_ref.removeprefix("refs/heads/")}, {},
         {"base_ref": "refs/heads/master", "head_ref": master_ref}),
        *(({key: value}, {}, {}) for key, value in (
            ("repository", {"full_name": "other/repo"}), ("head_branch", "feature"),
            ("path", ".github/workflows/other.yml"), ("conclusion", "failure"), ("conclusion", "cancelled"))),
        ({}, {"expired": True}, {}),
        ({}, None, {}),
        ({}, {"size_in_bytes": 4097}, {}),
        ({}, {}, {}),
    ]
    run_template = replies[_RUNS]["workflow_runs"].pop()
    artifact_template = replies[_ARTIFACTS]["artifacts"][0]
    for run_id, (run_fields, artifact_fields, proof_fields) in enumerate(candidates, 101):
        replies[_RUNS]["workflow_runs"].append({
            **run_template, "id": run_id, "head_sha": tested, **run_fields,
            "html_url": f"https://github.com/{_REPO}/actions/runs/{run_id}"})
        artifacts = [] if artifact_fields is None else [{**artifact_template, "id": run_id, **artifact_fields}]
        replies[f"repos/{_REPO}/actions/runs/{run_id}/artifacts"] = {"artifacts": artifacts}
        replies[f"repos/{_REPO}/actions/artifacts/{run_id}/zip"] = _archive({**proof, "run_id": run_id,
                                                                            **proof_fields})
    verified_run = replies[_RUNS]["workflow_runs"].pop()
    event = _push(git_repo, base, replies)
    output, summary = ci_cli(event, event_name="push", replies=replies)
    assert output == _FULL
    assert "CI policy: **full**. Run the complete root gate." in summary
    replies[_RUNS]["workflow_runs"].append(verified_run)
    output, summary = ci_cli(event, event_name="push", replies=replies)
    assert output == _REUSE
    assert f"https://github.com/acme/widgets/actions/runs/{100 + len(candidates)}" in summary


def test_ci_cli_record_rejects_non_queue_or_unverified_checkouts(
    git_repo: Path, ci_cli: Invoke, tmp_path: Path,
) -> None:
    base, proof, _ = _successful_merge_proof(git_repo, ci_cli, tmp_path)
    head = proof["commit"]
    group = _group(base, head)
    cases: dict[str, tuple[str, dict[str, Any], str]] = {
        "event": ("pull_request", group, head),
        "action": ("merge_group", {**group, "action": "destroyed"}, head),
        "repo": ("merge_group", {**group, "repository": {"full_name": "other/repo"}}, head),
        "head": ("merge_group", _group(base, head, head_sha="f" * 40), head),
        "checkout": ("merge_group", group, "f" * 40),
        "base": ("merge_group", _group(base, head, base_sha=head), head),
        "ref": ("merge_group", _group(base, head, head_ref="refs/heads/feature"), head),
        # "dirty" mutates the checkout, so it runs last.
        "dirty": ("merge_group", group, head),
    }
    for fault, (name, event, github_sha) in cases.items():
        if fault == "dirty":
            (git_repo / "daydream/app.py").write_text("unverified edit\n")
        with pytest.raises((ValueError, subprocess.CalledProcessError)):
            ci_cli(event, event_name=name, github_sha=github_sha, record=tmp_path / fault)
        assert not (tmp_path / fault / "proof.json").exists(), fault


def _orphan_commit(repo: Path, branch: str) -> tuple[str, str]:
    _git(repo, "checkout", "--orphan", branch)
    commit = _commit(repo, "unrelated.txt")
    tree = _git(repo, "rev-parse", "HEAD^{tree}")
    _git(repo, "checkout", "main")
    return commit, tree


def test_ci_cli_push_without_proven_authority_or_readable_proof_runs_full_gate(
    git_repo: Path, ci_cli: Invoke, tmp_path: Path,
) -> None:
    sha = _git(git_repo, "rev-parse", "HEAD")
    # Direct pushes and manual dispatches have no queue authority at all.
    for event_name in ("workflow_dispatch", "push"):
        output, _ = ci_cli({"ref": "refs/heads/main", "before": sha, "after": sha}, event_name=event_name,
                           replies={f"repos/{_REPO}/commits/{sha}/pulls": []})
        assert output == _FULL, event_name
    base, proof, template = _successful_merge_proof(git_repo, ci_cli, tmp_path)
    template[_ARCHIVE] = _archive(proof)
    tip = _git(git_repo, "rev-parse", "HEAD")
    foreign_base, foreign_tree = _orphan_commit(git_repo, "unrelated")
    unrelated_before, _ = _orphan_commit(git_repo, "unrelated-before")
    foreign_proof = _archive({**proof, "base_sha": foreign_base, "base_tree": foreign_tree})
    # fault -> (associated PR fields, event fields, raw replies, expected summary detail)
    faults: dict[str, tuple[dict[str, Any], dict[str, Any], dict[str, Any], str]] = {
        "api-error": ({}, {}, {_RUNS: _GH_ERROR}, "CalledProcessError"),
        "bad-zip": ({}, {}, {_ARCHIVE: b"invalid"}, "BadZipFile"),
        "base-ancestry": ({}, {}, {_ARCHIVE: foreign_proof}, "CalledProcessError"),
        "unmerged": ({"merged_at": None}, {}, {}, ""),
        "merge-sha": ({"merge_commit_sha": "f" * 40}, {}, {}, ""),
        "base-repository": ({"base": {"ref": "main", "repo": {"full_name": "other/repo"}}}, {}, {}, ""),
        "base-branch": ({"base": {"ref": "master", "repo": {"full_name": _REPO}}}, {}, {}, ""),
        "push-after": ({}, {"after": "f" * 40}, {}, ""),
        # Every downstream guard stays satisfiable if HEAD identity verification is removed.
        "checkout": ({"merge_commit_sha": "f" * 40}, {"after": "f" * 40}, {}, ""),
        "unrelated-before": ({}, {"before": unrelated_before}, {}, "CalledProcessError"),
        "unresolvable-before": ({}, {"before": "f" * 40}, {}, "CalledProcessError"),
    }
    for fault, (pr_fields, event_fields, raw, detail) in faults.items():
        replies = copy.deepcopy(template)
        event = {**_push(git_repo, base, replies), **event_fields}
        github_sha = event["after"] if fault == "checkout" else tip
        associated = {**replies[f"repos/{_REPO}/commits/{tip}/pulls"][0], **pr_fields}
        replies[f"repos/{_REPO}/commits/{github_sha}/pulls"] = [associated]
        replies.update(raw)
        assert _git(git_repo, "rev-parse", "HEAD") == tip
        output, summary = ci_cli(event, event_name="push", github_sha=github_sha, replies=replies)
        assert output == _FULL, fault
        assert detail in summary, fault

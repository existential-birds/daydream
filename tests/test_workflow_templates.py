"""Approval, privilege and artifact contracts for complete shipped workflow bundles.

The split installer lands command, review and post together. Bind their inputs
and artifacts in the actual bundle; exercise the shared Bash matcher separately.
"""

from __future__ import annotations

import os
import re
import subprocess
from pathlib import Path
from typing import Any

import yaml

from daydream import config
from daydream.templates import render_workflow
from tests.harness.github import workflow_triggers

TEMPLATES_DIR = Path(__file__).resolve().parents[1] / "daydream" / "templates" / "workflows"
_SECRET_REF_RE = re.compile(r"secrets\.([A-Za-z0-9_]+)")
_PINNED_ACTION_RE = re.compile(r"^[A-Za-z0-9_.-]+/[A-Za-z0-9_./-]+@[0-9a-f]{40}$")
_PINNED_INSTALL_RE = re.compile(
    r"uv tool install --python 3\.14 git\+https://github\.com/existential-birds/daydream@([0-9a-f]{40})"
)
# Templates are checked as `daydream setup` renders them, pinned to a release commit.
_RELEASE_COMMIT = "0123456789abcdef0123456789abcdef01234567"
_EVENT_INTERP = re.compile(r"\$\{\{[^}]*github\.event\.(comment|issue|pull_request|workflow_run|review)[^}]*\}\}")
type Steps = list[dict[str, Any]]


def _render(relative: str) -> tuple[str, dict[str, Any]]:
    text = render_workflow(TEMPLATES_DIR / relative, _RELEASE_COMMIT)
    return text, yaml.safe_load(text)


def _step(steps: Steps, *, name: str | None = None, run: str | None = None, uses: str | None = None) -> dict[str, Any]:
    return next(step for step in steps if (name is None or step.get("name") == name)
                and (run is None or run in step.get("run", "")) and (uses is None or uses in step.get("uses", "")))


def _has_checkout(job: dict[str, Any]) -> bool:
    return any("actions/checkout" in step.get("uses", "") for step in job["steps"])


def _assert_execution_policy(*workflows: dict[str, Any]) -> None:
    """Every job keeps hosted runners, pinned actions and env-only event input; installs pin the release commit."""
    pins: list[str] = []
    for job in (job for workflow in workflows for job in workflow["jobs"].values()):
        assert job["runs-on"] == "ubuntu-24.04"
        references = [job["uses"]] if isinstance(job.get("uses"), str) else []
        for step in job.get("steps", []):
            assert not _EVENT_INTERP.search(step.get("run", ""))
            references += [step["uses"]] if isinstance(step.get("uses"), str) else []
            if "uv tool install" in step.get("run", ""):
                install = _PINNED_INSTALL_RE.fullmatch(step["run"])
                assert install, step["run"]
                pins.append(install.group(1))
        for reference in references:
            assert reference.startswith("./") or _PINNED_ACTION_RE.fullmatch(reference), reference
    assert pins == [_RELEASE_COMMIT] * 2


def _assert_verify_gate(steps: Steps) -> tuple[dict[str, Any], dict[str, Any]]:
    """The approved head is re-verified before checkout; every drift rejection funnels through one recorder.

    The single funnel persists PR identity and its instructive message before exiting (issue #336).
    """
    verify = next(step for step in steps if "approved_head_sha" in step.get("run", "") and "exit 1" in step["run"])
    assert all(fragment in verify["run"] for fragment in (".head.ref", "activity", r'\< "$APPROVED_AT"'))
    checkout = _step(steps, uses="actions/checkout")
    assert steps.index(verify) < steps.index(checkout)
    lines = verify["run"].splitlines()
    writes = [i for i, line in enumerate(lines) if "> findings/failure.json" in line]
    exits = [i for i, line in enumerate(lines) if line.strip() == "exit 1"]
    assert len(writes) == len(exits) == 1
    assert writes[0] < exits[0]
    assert '"message"' in lines[writes[0]]
    # Head changes, unresolvable push times and pushes at/after the approving comment are all rejected.
    assert sum(bool(re.match(r"reject \"", line.strip())) for line in lines) >= 3
    return verify, checkout


def _assert_app_tokens_read_contents(steps: Steps) -> None:
    tokens = [step for step in steps if step.get("uses", "").startswith("actions/create-github-app-token@")]
    assert {step["with"]["permission-contents"] for step in tokens} == {"read"}


def _split() -> list[tuple[str, dict[str, Any]]]:
    """The packaged three-file bundle: command, review and post."""
    return [_render(f"daydream-{role}.yml") for role in ("command", "review", "post")]


def test_split_bundle_binds_immutable_approval_to_unprivileged_review() -> None:
    (command_text, command), (review_text, review), (post_text, post) = _split()
    _assert_execution_policy(command, review, post)
    assert [set(_SECRET_REF_RE.findall(text)) for text in (command_text, review_text, post_text)] == [
        {"DAYDREAM_APP_ID", "DAYDREAM_APP_PRIVATE_KEY"}, {"ANTHROPIC_API_KEY"},
        {"DAYDREAM_APP_ID", "DAYDREAM_APP_PRIVATE_KEY"}]
    assert review["permissions"] == {"contents": "read"}
    assert "actions/checkout" not in command_text
    assert not any(_has_checkout(job) for job in post["jobs"].values())
    assert "pull_request" not in workflow_triggers(review)
    assert workflow_triggers(post)["workflow_run"]["workflows"] == [review["name"]] == ["Daydream Review"]
    # The dispatched values must arrive at the same bundle's bounded review inputs.
    steps = command["jobs"]["dispatch"]["steps"]
    dispatch = _step(steps, run="gh workflow run daydream-review.yml")
    assert all(fragment in dispatch["run"] for fragment in (
        "gh api", ".head.sha", '-f approved_head_sha="$HEAD_SHA"', '-f approved_at="$COMMENT_CREATED_AT"'))
    assert {"PR_NUMBER", "COMMENT_CREATED_AT"} <= dispatch["env"].keys()
    ack = _step(steps, name="Acknowledge with eyes reaction")
    assert steps.index(dispatch) < steps.index(ack)
    assert not any(fn in ack.get("if", "") for fn in ("always()", "failure()", "cancelled()"))
    assert "continue-on-error" not in dispatch
    assert {"approved_head_sha", "approved_at"} <= workflow_triggers(review)["workflow_dispatch"]["inputs"].keys()
    # The review job verifies the approved head before checkout and runs the pinned review.
    steps = review["jobs"]["analyze"]["steps"]
    verify, checkout = _assert_verify_gate(steps)
    assert "APPROVED_AT" in verify["env"]
    run_step = _step(steps, run="daydream --review")
    approved = (verify["env"]["APPROVED_HEAD_SHA"], checkout["with"]["ref"], run_step["env"]["APPROVED_HEAD_SHA"])
    assert approved == ("${{ inputs.approved_head_sha }}",) * 3
    assert all(flag in run_step["run"] for flag in (
        "--non-interactive", '--pr-number "$PR_NUMBER"', '--approved-head-sha "$APPROVED_HEAD_SHA"',
        "--findings-out findings/findings.json", '--base "origin/$BASE_REF"'))
    assert not any("auth.json" in step.get("run", "") for step in steps)


def test_split_bundle_hands_artifacts_to_app_only_posting_even_after_a_late_failure() -> None:
    _, (_, review), (post_text, post) = _split()
    steps = review["jobs"]["analyze"]["steps"]
    run_step = _step(steps, run="daydream --review")
    upload, failure_upload = _step(steps, name="Upload findings artifact"), _step(steps, name="Upload failure context")
    record = _step(steps, name="Record failure context")
    assert (record.get("if"), upload.get("if"), failure_upload.get("if")) == ("failure()", "always()", "failure()")
    assert "failure.json" in record["run"]
    assert steps.index(run_step) < steps.index(upload)
    assert (upload["with"]["path"], failure_upload["with"]["path"]) == ("findings/", "findings/failure.json")
    post_steps = post["jobs"]["post"]["steps"]
    download = _step(post_steps, name="Download findings artifact")
    assert upload["with"]["name"] == download["with"]["name"] == "daydream-findings"
    # A failed analyze run surfaces its recorded failure context on the PR, or skips when unresolvable.
    failure_job = post["jobs"]["surface-analyze-failure"]
    assert failure_job.get("permissions", post.get("permissions", {})) == {"actions": "read"}
    failure_download = _step(failure_job["steps"], name="Download failure context")
    assert failure_upload["with"]["name"] == failure_download["with"]["name"] == "daydream-findings-failure"
    assert download["with"]["run-id"] == failure_download["with"]["run-id"] == "${{ github.event.workflow_run.id }}"
    assert "github-token" in failure_download["with"]
    assert failure_download.get("continue-on-error") is True
    comment = _step(failure_job["steps"], name="Comment on the PR")["run"]
    assert all(part in comment for part in ("findings/failure.json", ".pr_number // empty", ".message // empty"))
    guard = 'echo "no PR resolvable for the failed analyze run; skipping comment" >&2'
    assert comment.index(guard) < comment.index("exit 0")
    _assert_app_tokens_read_contents(post_steps)
    assert "BOT_LOGIN: ${{ vars.DAYDREAM_BOT_HANDLE }}" in post_text
    assert '--bot-login "$BOT_LOGIN"' in post_text
    failure = _step(post_steps, name="Surface failure on the PR")["run"]
    assert failure.count("PR_NUMBER=") == 1
    assert 'PR_NUMBER="${DERIVED_PR_NUMBER:-$EVENT_PR_NUMBER}"' in failure
    assert "findings/findings.json" not in failure
    assert "jq" not in failure
    guard = 'echo "no PR resolvable; cannot surface the failure" >&2'
    assert failure.index(guard) < failure.index("exit 0") < failure.index(
        'gh api "repos/${REPO}/issues/${PR_NUMBER}/comments"')


def test_single_bundle_joins_gate_analyze_and_privileged_publication() -> None:
    text, wf = _render("single/daydream.yml")
    _assert_execution_policy(wf)
    assert "pull_request" not in workflow_triggers(wf)
    # `daydream setup` provisions exactly the secrets and handle variable this template reads.
    assert set(_SECRET_REF_RE.findall(text)) == set(config.SETUP_SECRET_NAMES)
    assert f"vars.{config.BOT_HANDLE_VAR}" in text
    gate, analyze = wf["jobs"]["gate"], wf["jobs"]["analyze"]
    assert {"approved_head_sha", "approved_at"} <= gate["outputs"].keys()
    decide = _step(gate["steps"], name="Decide and resolve PR")
    assert all(part in decide["run"] for part in ("head.sha", "approved_at="))
    ack = _step(gate["steps"], name="Acknowledge with eyes reaction")
    assert gate["steps"].index(decide) < gate["steps"].index(ack)
    assert analyze["permissions"] == {"contents": "read", "pull-requests": "read"}
    assert "DAYDREAM_APP" not in yaml.safe_dump(analyze)
    assert analyze["env"]["APPROVED_AT"] == "${{ needs.gate.outputs.approved_at }}"
    steps = analyze["steps"]
    assert _assert_verify_gate(steps)[1]["with"]["persist-credentials"] is False
    review = _step(steps, run="daydream --non-interactive")
    assert "APPROVED_HEAD_SHA" in review["env"]
    upload = _step(steps, name="Upload findings artifact")
    assert steps.index(review) < steps.index(upload)
    assert (upload.get("if"), upload["with"]["name"], upload["with"]["path"]) == (
        "always()", "daydream-findings", "findings/")
    assert not any(_has_checkout(wf["jobs"][name]) for name in ("gate", "post", "surface-failure"))
    assert "permission-actions" not in text
    assert "always()" in wf["jobs"]["surface-failure"]["if"]
    _assert_app_tokens_read_contents(wf["jobs"]["post"]["steps"])



# Plurals, handle boundaries, casing and regex metacharacters in handles matter.
_MATCH_CASES: list[tuple[str, str, bool]] = [
    ("@bot review", "bot", True), ("@bot review please", "bot", True), ("please @bot review", "bot", True),
    ("some context\n@bot review\n" + "🌐" * 30_000, "bot", True), ("@bot review\r\n", "bot", True),
    ("@my.bot+1 review", "my.bot+1", True), ("@zzz review", ".*", False), ("@bot reviews", "bot", False),
    ("x@bot review", "bot", False), ("@bot REVIEW", "bot", False),
]


def test_match_step_recognizes_exactly_the_review_command(tmp_path: Path) -> None:
    """Byte and shell parity make every behavioral assertion cover all shipped copies."""
    scripts = []
    for relative, job in (("daydream-command.yml", "dispatch"), ("single/daydream.yml", "gate")):
        wf = yaml.safe_load((TEMPLATES_DIR / relative).read_text())
        # GitHub's unspecified shell is `bash -e {0}`. Explicit `shell: bash` adds
        # pipefail, which can turn grep's successful early exit into a false match.
        step = next(s for s in wf["jobs"][job]["steps"] if s.get("id") == "match")
        assert not {"defaults"} & (wf.keys() | wf["jobs"][job].keys()), relative
        assert "shell" not in step, relative
        scripts.append(step["run"])
    assert scripts[0] == scripts[1]
    (script := tmp_path / "match.sh").write_text(scripts[0], encoding="utf-8")
    out = tmp_path / "gh-output"
    for body, handle, expected in _MATCH_CASES:
        out.write_text("", encoding="utf-8")
        subprocess.run(["bash", "-e", str(script)], check=True, capture_output=True, text=True,
                       env={"PATH": os.environ["PATH"], "BODY": body, "BOT_HANDLE": handle, "GITHUB_OUTPUT": str(out)})
        assert out.read_text(encoding="utf-8").splitlines() == [f"matched={str(expected).lower()}"], body[:60]

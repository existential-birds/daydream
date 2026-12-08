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
from tests.harness.workflows import job_steps, load_workflow, workflow_triggers

TEMPLATES_DIR = Path(__file__).resolve().parents[1] / "daydream" / "templates" / "workflows"
_SECRET_REF_RE = re.compile(r"secrets\.([A-Za-z0-9_]+)")
_PINNED_ACTION_RE = re.compile(r"^[A-Za-z0-9_.-]+/[A-Za-z0-9_./-]+@[0-9a-f]{40}$")
_PINNED_INSTALL_RE = re.compile(
    r"uv tool install --python 3\.14 git\+https://github\.com/existential-birds/daydream@([0-9a-f]{40})"
)
# Templates are checked as `daydream setup` renders them, pinned to a release commit.
_RELEASE_COMMIT = "0123456789abcdef0123456789abcdef01234567"
_EVENT_INTERP = re.compile(r"\$\{\{[^}]*github\.event\.(comment|issue|pull_request|workflow_run|review)[^}]*\}\}")


def has_checkout(job: dict[str, Any]) -> bool:
    return any("actions/checkout" in s.get("uses", "") for s in job["steps"])


def _named(steps: list[dict[str, Any]], name: str) -> dict[str, Any]:
    return next(step for step in steps if step.get("name") == name)


def _assert_execution_policy(*workflows: dict[str, Any]) -> None:
    """Every job keeps hosted runners, pinned actions and env-only event input; installs pin the release commit."""
    pins: list[str] = []
    for workflow in workflows:
        for job in workflow["jobs"].values():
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


def _assert_verify_gate(steps: list[dict[str, Any]], label: str) -> dict[str, Any]:
    """The approved head is re-verified before checkout; every drift rejection funnels through one recorder.

    The single funnel persists PR identity and its instructive message before exiting (issue #336).
    Return the checkout step.
    """
    verify = next(step for step in steps if "approved_head_sha" in step.get("run", "") and "exit 1" in step["run"])
    assert all(fragment in verify["run"] for fragment in (".head.ref", "activity", r'\< "$APPROVED_AT"'))
    checkout = next(step for step in steps if "actions/checkout" in step.get("uses", ""))
    assert steps.index(verify) < steps.index(checkout)
    lines = verify["run"].splitlines()
    writes = [i for i, line in enumerate(lines) if "> findings/failure.json" in line]
    exits = [i for i, line in enumerate(lines) if line.strip() == "exit 1"]
    assert len(writes) == len(exits) == 1, label
    assert writes[0] < exits[0], label
    assert '"message"' in lines[writes[0]], label
    # Head changes, unresolvable push times and pushes at/after the approving comment are all rejected.
    assert sum(bool(re.match(r"reject \"", line.strip())) for line in lines) >= 3, label
    return checkout


def _assert_dispatch(command: dict[str, Any], review: dict[str, Any]) -> None:
    """The dispatched values must arrive at the same bundle's bounded review inputs."""
    steps = job_steps(command, "dispatch")
    dispatch = next(step for step in steps if "gh workflow run daydream-review.yml" in step.get("run", ""))
    assert all(fragment in dispatch["run"] for fragment in (
        "gh api", ".head.sha", '-f approved_head_sha="$HEAD_SHA"', '-f approved_at="$COMMENT_CREATED_AT"'))
    assert {"PR_NUMBER", "COMMENT_CREATED_AT"} <= dispatch["env"].keys()
    ack = _named(steps, "Acknowledge with eyes reaction")
    assert steps.index(dispatch) < steps.index(ack)
    assert not any(fn in ack.get("if", "") for fn in ("always()", "failure()", "cancelled()"))
    assert "continue-on-error" not in dispatch
    assert {"approved_head_sha", "approved_at"} <= workflow_triggers(review)["workflow_dispatch"]["inputs"].keys()


def _assert_review_gate(review: dict[str, Any]) -> None:
    """The review job verifies the approved head before checkout and runs the pinned review."""
    steps = job_steps(review, "analyze")
    verify = next(step for step in steps if "approved_head_sha" in step.get("run", "") and "exit 1" in step["run"])
    assert "APPROVED_AT" in verify["env"]
    assert verify["env"]["APPROVED_HEAD_SHA"] == "${{ inputs.approved_head_sha }}"
    checkout = _assert_verify_gate(steps, TEMPLATES_DIR.as_posix())
    assert checkout["with"]["ref"] == "${{ inputs.approved_head_sha }}"
    run_step = next(step for step in steps if "daydream --review" in step.get("run", ""))
    assert run_step["env"]["APPROVED_HEAD_SHA"] == "${{ inputs.approved_head_sha }}"
    assert all(flag in run_step["run"] for flag in (
        "--non-interactive", '--pr-number "$PR_NUMBER"', '--approved-head-sha "$APPROVED_HEAD_SHA"',
        "--findings-out findings/findings.json", '--base "origin/$BASE_REF"'))
    assert not any("auth.json" in step.get("run", "") for step in steps)


def _assert_artifact_handoff(review: dict[str, Any], post: dict[str, Any]) -> None:
    """Success and failure artifacts join their actual downstream consumers, even after a late failure."""
    steps = job_steps(review, "analyze")
    run_step = next(step for step in steps if "daydream --review" in step.get("run", ""))
    upload, failure_upload = _named(steps, "Upload findings artifact"), _named(steps, "Upload failure context")
    record = _named(steps, "Record failure context")
    assert (record.get("if"), upload.get("if"), failure_upload.get("if")) == ("failure()", "always()", "failure()")
    assert "failure.json" in record["run"]
    assert steps.index(run_step) < steps.index(upload)
    assert upload["uses"].startswith("actions/upload-artifact@")
    assert failure_upload["uses"].startswith("actions/upload-artifact@")
    assert (upload["with"]["path"], failure_upload["with"]["path"]) == ("findings/", "findings/failure.json")
    download = _named(job_steps(post, "post"), "Download findings artifact")
    assert upload["with"]["name"] == download["with"]["name"] == "daydream-findings"
    assert download["with"]["run-id"] == "${{ github.event.workflow_run.id }}"
    # A failed analyze run surfaces its recorded failure context on the PR, or skips when unresolvable.
    failure_job = post["jobs"]["surface-analyze-failure"]
    assert failure_job.get("permissions", post.get("permissions", {})) == {"actions": "read"}
    failure_download = _named(failure_job["steps"], "Download failure context")
    assert failure_download["uses"].startswith("actions/download-artifact@")
    assert failure_upload["with"]["name"] == failure_download["with"]["name"] == "daydream-findings-failure"
    assert failure_download["with"]["run-id"] == "${{ github.event.workflow_run.id }}"
    assert "github-token" in failure_download["with"]
    assert failure_download.get("continue-on-error") is True
    comment = _named(failure_job["steps"], "Comment on the PR")["run"]
    assert all(part in comment for part in ("findings/failure.json", ".pr_number // empty", ".message // empty"))
    guard = 'echo "no PR resolvable for the failed analyze run; skipping comment" >&2'
    assert comment.index(guard) < comment.index("exit 0")


def _assert_posting_tokens(steps: list[dict[str, Any]]) -> None:
    tokens = [step for step in steps if step.get("uses", "").startswith("actions/create-github-app-token@")]
    assert tokens
    assert all(step["with"]["permission-contents"] == "read" for step in tokens)


def test_split_bundle_binds_approval_review_artifacts_and_posting() -> None:
    """The packaged three-file bundle joins immutable approval to unprivileged review and App-only posting."""
    texts = {role: render_workflow(TEMPLATES_DIR / f"daydream-{role}.yml", _RELEASE_COMMIT)
             for role in ("command", "review", "post")}
    command, review, post = (yaml.safe_load(texts[role]) for role in ("command", "review", "post"))
    _assert_execution_policy(command, review, post)
    assert {role: set(_SECRET_REF_RE.findall(text)) for role, text in texts.items()} == {
        "command": {"DAYDREAM_APP_ID", "DAYDREAM_APP_PRIVATE_KEY"}, "review": {"ANTHROPIC_API_KEY"},
        "post": {"DAYDREAM_APP_ID", "DAYDREAM_APP_PRIVATE_KEY"}}
    assert review["permissions"] == {"contents": "read"}
    assert "actions/checkout" not in texts["command"]
    assert not any(has_checkout(job) for job in post["jobs"].values())
    assert "pull_request" not in workflow_triggers(review)
    assert workflow_triggers(post)["workflow_run"]["workflows"] == [review["name"]] == ["Daydream Review"]
    _assert_dispatch(command, review)
    _assert_review_gate(review)
    _assert_artifact_handoff(review, post)
    post_steps = job_steps(post, "post")
    _assert_posting_tokens(post_steps)
    assert "BOT_LOGIN: ${{ vars.DAYDREAM_BOT_HANDLE }}" in texts["post"]
    assert '--bot-login "$BOT_LOGIN"' in texts["post"]
    failure = _named(post_steps, "Surface failure on the PR")["run"]
    assert failure.count("PR_NUMBER=") == 1
    assert 'PR_NUMBER="${DERIVED_PR_NUMBER:-$EVENT_PR_NUMBER}"' in failure
    assert "findings/findings.json" not in failure
    assert "jq" not in failure
    guard = 'echo "no PR resolvable; cannot surface the failure" >&2'
    assert failure.index(guard) < failure.index("exit 0") < failure.index(
        'gh api "repos/${REPO}/issues/${PR_NUMBER}/comments"')


def test_single_bundle_joins_gate_analyze_and_privileged_publication() -> None:
    path = TEMPLATES_DIR / "single" / "daydream.yml"
    text = render_workflow(path, _RELEASE_COMMIT)
    wf = yaml.safe_load(text)
    _assert_execution_policy(wf)
    assert "pull_request" not in workflow_triggers(wf)
    # `daydream setup` provisions exactly the secrets and handle variable this template reads.
    assert set(_SECRET_REF_RE.findall(text)) == set(config.SETUP_SECRET_NAMES)
    assert f"vars.{config.BOT_HANDLE_VAR}" in text
    gate, analyze = wf["jobs"]["gate"], wf["jobs"]["analyze"]
    assert {"approved_head_sha", "approved_at"} <= gate["outputs"].keys()
    decide = _named(gate["steps"], "Decide and resolve PR")
    assert "approved_head_sha" in decide.get("outputs", {}) or "head.sha" in decide.get("run", "")
    assert "approved_at" in decide.get("outputs", {}) or "approved_at=" in decide.get("run", "")
    assert gate["steps"].index(decide) < gate["steps"].index(_named(gate["steps"], "Acknowledge with eyes reaction"))
    assert analyze["permissions"] == {"contents": "read", "pull-requests": "read"}
    assert "DAYDREAM_APP" not in yaml.safe_dump(analyze)
    assert analyze["env"]["APPROVED_AT"] == "${{ needs.gate.outputs.approved_at }}"
    steps = job_steps(wf, "analyze")
    assert _assert_verify_gate(steps, path.as_posix())["with"]["persist-credentials"] is False
    review = next(step for step in steps if "daydream --non-interactive" in step.get("run", ""))
    assert "APPROVED_HEAD_SHA" in review["env"]
    upload = _named(steps, "Upload findings artifact")
    assert steps.index(review) < steps.index(upload)
    assert upload.get("if") == "always()"
    assert upload["uses"].startswith("actions/upload-artifact@")
    assert (upload["with"]["name"], upload["with"]["path"]) == ("daydream-findings", "findings/")
    assert not any(has_checkout(wf["jobs"][name]) for name in ("gate", "post", "surface-failure"))
    assert "permission-actions" not in text
    assert "always()" in wf["jobs"]["surface-failure"]["if"]
    _assert_posting_tokens(job_steps(wf, "post"))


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
    for path, job in ((TEMPLATES_DIR / "daydream-command.yml", "dispatch"),
                      (TEMPLATES_DIR / "single" / "daydream.yml", "gate")):
        wf = load_workflow(path)
        step = next(s for s in job_steps(wf, job) if s.get("id") == "match")
        workflow_shell = wf.get("defaults", {}).get("run", {}).get("shell")
        job_shell = wf["jobs"][job].get("defaults", {}).get("run", {}).get("shell", workflow_shell)
        assert step.get("shell", job_shell) is None, path
        scripts.append(step["run"])
    assert scripts[0] == scripts[1]
    # GitHub's unspecified shell is `bash -e {0}`. Explicit `shell: bash` adds
    # pipefail, which can turn grep's successful early exit into a false match.
    script = tmp_path / "match.sh"
    script.write_text(scripts[0], encoding="utf-8")
    out = tmp_path / "gh-output"
    for body, handle, expected in _MATCH_CASES:
        out.write_text("", encoding="utf-8")
        subprocess.run(
            ["bash", "-e", str(script)],
            env={"PATH": os.environ["PATH"], "BODY": body, "BOT_HANDLE": handle, "GITHUB_OUTPUT": str(out)},
            check=True, capture_output=True, text=True,
        )
        parsed = dict(line.partition("=")[::2] for line in out.read_text(encoding="utf-8").splitlines() if line)
        assert parsed == {"matched": "true" if expected else "false"}, body[:60]

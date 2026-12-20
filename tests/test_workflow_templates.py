"""Approval, privilege and artifact contracts for complete shipped workflow bundles."""
import os
import re
import subprocess
from pathlib import Path
from typing import Any

import yaml

from daydream import config
from daydream.templates import render_workflow
from tests.harness.git_helpers import workflow_triggers

TEMPLATES_DIR = Path(__file__).resolve().parents[1] / "daydream" / "templates" / "workflows"
_SECRET_REF_RE = re.compile(r"secrets\.([A-Za-z0-9_]+)")
_PINNED_ACTION_RE = re.compile(r"^[A-Za-z0-9_.-]+/[A-Za-z0-9_./-]+@[0-9a-f]{40}$")
_PINNED_INSTALL_RE = re.compile(
    r"uv tool install --python 3\.14 git\+https://github\.com/existential-birds/daydream@([0-9a-f]{40})")
_RELEASE_COMMIT = "0123456789abcdef0123456789abcdef01234567"
_EVENT_INTERP = re.compile(r"\$\{\{[^}]*github\.event\.(comment|issue|pull_request|workflow_run|review)[^}]*\}\}")
_SPLIT_BUNDLE = ("daydream-command.yml", "daydream-review.yml", "daydream-post.yml")
type Steps = list[dict[str, Any]]
def _render(relative: str) -> tuple[str, dict[str, Any]]:
    text = render_workflow(TEMPLATES_DIR / relative, _RELEASE_COMMIT)
    return text, yaml.safe_load(text)
def _step(steps: Steps, *, name: str | None = None, run: str | None = None, uses: str | None = None) -> dict[str, Any]:
    return next(step for step in steps if (name is None or step.get("name") == name)
                and (run is None or run in step.get("run", "")) and (uses is None or uses in step.get("uses", "")))
def _assert_execution_policy(*workflows: dict[str, Any]) -> None:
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
    verify = next(step for step in steps if "approved_head_sha" in step.get("run", "") and "exit 1" in step["run"])
    checkout = _step(steps, uses="actions/checkout")
    lines = verify["run"].splitlines()
    writes = [i for i, line in enumerate(lines) if "> findings/failure.json" in line]
    exits = [i for i, line in enumerate(lines) if line.strip() == "exit 1"]
    assert (all(f in verify["run"] for f in (".head.ref", "activity", r'\< "$APPROVED_AT"')),
            steps.index(verify) < steps.index(checkout), len(writes), len(exits), writes[0] < exits[0],
            '"message"' in lines[writes[0]], sum(bool(re.match(r"reject \"", line.strip())) for line in lines)
            >= 3) == (True, True, 1, 1, True, True, True)
    return verify, checkout
def test_split_bundle_binds_immutable_approval_to_unprivileged_review() -> None:
    (command_text, command), (review_text, review), (post_text, post) = map(_render, _SPLIT_BUNDLE)
    _assert_execution_policy(command, review, post)
    assert ([set(_SECRET_REF_RE.findall(t)) for t in (command_text, review_text, post_text)], review["permissions"],
            "actions/checkout" in command_text, "actions/checkout" in post_text,
            "pull_request" in workflow_triggers(review),
            workflow_triggers(post)["workflow_run"]["workflows"] == [review["name"]] == ["Daydream Review"]) == (
        [{"DAYDREAM_APP_ID", "DAYDREAM_APP_PRIVATE_KEY"}, {"ANTHROPIC_API_KEY"},
         {"DAYDREAM_APP_ID", "DAYDREAM_APP_PRIVATE_KEY"}], {"contents": "read"}, False, False, False, True)
    steps = command["jobs"]["dispatch"]["steps"]
    dispatch, ack = _step(steps, run="gh workflow run daydream-review.yml"), _step(
        steps, name="Acknowledge with eyes reaction")
    assert (all(f in dispatch["run"] for f in ("gh api", ".head.sha", '-f approved_head_sha="$HEAD_SHA"',
                                               '-f approved_at="$COMMENT_CREATED_AT"')),
            {"PR_NUMBER", "COMMENT_CREATED_AT"} <= dispatch["env"].keys(), steps.index(dispatch) < steps.index(ack),
            {"approved_head_sha", "approved_at"} <= workflow_triggers(review)["workflow_dispatch"]["inputs"].keys()
            ) == (True, True, True, True)
    assert not any(fn in ack.get("if", "") for fn in ("always()", "failure()", "cancelled()"))
    assert "continue-on-error" not in dispatch
    steps = review["jobs"]["analyze"]["steps"]
    verify, checkout = _assert_verify_gate(steps)
    run_step = _step(steps, run="daydream --review")
    assert ((verify["env"]["APPROVED_HEAD_SHA"], checkout["with"]["ref"], run_step["env"]["APPROVED_HEAD_SHA"]),
            "APPROVED_AT" in verify["env"],
            all(f in run_step["run"] for f in ("--non-interactive", '--pr-number "$PR_NUMBER"',
                                               '--approved-head-sha "$APPROVED_HEAD_SHA"',
                                               "--findings-out findings/findings.json", '--base "origin/$BASE_REF"')),
            any("auth.json" in s.get("run", "") for s in steps)) == (
        ("${{ inputs.approved_head_sha }}",) * 3, True, True, False)
def test_split_bundle_hands_artifacts_to_app_only_posting_even_after_a_late_failure() -> None:
    (_, review), (post_text, post) = map(_render, _SPLIT_BUNDLE[1:])
    steps = review["jobs"]["analyze"]["steps"]
    run_step, upload = _step(steps, run="daydream --review"), _step(steps, name="Upload findings artifact")
    failure_upload, record = _step(steps, name="Upload failure context"), _step(steps, name="Record failure context")
    assert (record.get("if"), upload.get("if"), failure_upload.get("if"), steps.index(run_step) < steps.index(upload),
            upload["with"]["path"], failure_upload["with"]["path"], upload["with"]["name"]) == (
        "failure()", "always()", "failure()", True, "findings/", "findings/failure.json", "daydream-findings")
    assert "failure.json" in record["run"]
    post_steps = post["jobs"]["post"]["steps"]
    download = _step(post_steps, name="Download findings artifact")
    failure_job = post["jobs"]["surface-analyze-failure"]
    failure_download = _step(failure_job["steps"], name="Download failure context")
    assert (download["with"]["name"], failure_upload["with"]["name"], failure_download["with"]["name"],
            download["with"]["run-id"], failure_download["with"]["run-id"], failure_job.get("permissions",
            post.get("permissions", {}))) == (
        "daydream-findings", "daydream-findings-failure", "daydream-findings-failure",
        "${{ github.event.workflow_run.id }}", "${{ github.event.workflow_run.id }}", {"actions": "read"})
    assert "github-token" in failure_download["with"]
    assert failure_download.get("continue-on-error") is True
    comment = _step(failure_job["steps"], name="Comment on the PR")["run"]
    failure = _step(post_steps, name="Surface failure on the PR")["run"]
    assert (all(p in comment for p in ("findings/failure.json", ".pr_number // empty", ".message // empty")),
            {s["with"]["permission-contents"] for s in post_steps if "app-token@" in s.get("uses", "")},
            "BOT_LOGIN: ${{ vars.DAYDREAM_BOT_HANDLE }}" in post_text, '--bot-login "$BOT_LOGIN"' in post_text,
            'PR_NUMBER="${DERIVED_PR_NUMBER:-$EVENT_PR_NUMBER}"' in failure, "findings/findings.json" in failure,
            comment.index('echo "no PR resolvable for the failed analyze run; skipping comment" >&2') <
            comment.index("exit 0"), failure.index('echo "no PR resolvable; cannot surface the failure" >&2') <
            failure.index("exit 0") < failure.index('gh api "repos/${REPO}/issues/${PR_NUMBER}/comments"')) == (
        True, {"read"}, True, True, True, False, True, True)
def test_single_bundle_joins_gate_analyze_and_privileged_publication() -> None:
    text, wf = _render("single/daydream.yml")
    _assert_execution_policy(wf)
    gate, analyze = wf["jobs"]["gate"], wf["jobs"]["analyze"]
    decide = _step(gate["steps"], name="Decide and resolve PR")
    ack = _step(gate["steps"], name="Acknowledge with eyes reaction")
    steps = analyze["steps"]
    review, upload = _step(steps, run="daydream --non-interactive"), _step(steps, name="Upload findings artifact")
    post = wf["jobs"]["post"]["steps"]
    assert ("pull_request" in workflow_triggers(wf),
            set(_SECRET_REF_RE.findall(text)) == set(config.SETUP_SECRET_NAMES),
            f"vars.{config.BOT_HANDLE_VAR}" in text, {"approved_head_sha", "approved_at"} <= gate["outputs"].keys(),
            all(p in decide["run"] for p in ("head.sha", "approved_at=")),
            gate["steps"].index(decide) < gate["steps"].index(ack),
            analyze["permissions"], "DAYDREAM_APP" in yaml.safe_dump(analyze),
            analyze["env"]["APPROVED_AT"] == "${{ needs.gate.outputs.approved_at }}",
            _assert_verify_gate(steps)[1]["with"]["persist-credentials"], "APPROVED_HEAD_SHA" in review["env"],
            steps.index(review) < steps.index(upload), upload.get("if"), upload["with"]["name"], upload["with"]["path"],
            [n for n, j in wf["jobs"].items() if "actions/checkout" in yaml.safe_dump(j)], "permission-actions" in text,
            "always()" in wf["jobs"]["surface-failure"]["if"],
            {s["with"]["permission-contents"] for s in post if "app-token@" in s.get("uses", "")}) == (
        False, True, True, True, True, True, {"contents": "read", "pull-requests": "read"}, False, True, False, True,
        True, "always()", "daydream-findings", "findings/", ["analyze"], False, True, {"read"})
_MATCH_CASES: list[tuple[str, str, bool]] = [
    ("@bot review", "bot", True), ("@bot review please", "bot", True), ("please @bot review", "bot", True),
    ("some context\n@bot review\n" + "🌐" * 30_000, "bot", True), ("@bot review\r\n", "bot", True),
    ("@my.bot+1 review", "my.bot+1", True), ("@zzz review", ".*", False), ("@bot reviews", "bot", False),
    ("x@bot review", "bot", False), ("@bot REVIEW", "bot", False)]
def test_match_step_recognizes_exactly_the_review_command(tmp_path: Path) -> None:
    scripts = []
    for relative, job in (("daydream-command.yml", "dispatch"), ("single/daydream.yml", "gate")):
        wf = yaml.safe_load((TEMPLATES_DIR / relative).read_text())
        step = next(s for s in wf["jobs"][job]["steps"] if s.get("id") == "match")
        assert (not {"defaults"} & (wf.keys() | wf["jobs"][job].keys()), "shell" in step) == (True, False), relative
        scripts.append(step["run"])
    assert scripts[0] == scripts[1]
    (script := tmp_path / "match.sh").write_text(scripts[0], encoding="utf-8")
    out = tmp_path / "gh-output"
    for body, handle, expected in _MATCH_CASES:
        out.write_text("", encoding="utf-8")
        subprocess.run(["bash", "-e", str(script)], check=True, capture_output=True, text=True,
                       env={"PATH": os.environ["PATH"], "BODY": body, "BOT_HANDLE": handle, "GITHUB_OUTPUT": str(out)})
        assert out.read_text(encoding="utf-8").splitlines() == [f"matched={str(expected).lower()}"], body[:60]

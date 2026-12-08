"""Single-source guards for the required local gate (issue #1228).

The gate's ordered check set and its coverage floor each live in exactly one
place. These tests fail when a description of the gate restates a value the
declaration already owns.
"""

from __future__ import annotations

import json
import os
import re
import subprocess
from pathlib import Path

import pytest

from tests.harness.workflows import job_steps, load_workflow, workflow_triggers

_ROOT = Path(__file__).resolve().parents[1]

# Files that describe the required gate to a contributor. The enforced coverage
# floor is a number in exactly one of them: pyproject.toml's fail_under.
# docs/coverage.md is deliberately absent: its baseline table is the recorded
# measurement history the ratchet procedure maintains, not a policy statement.
_GATE_FILES = ("Makefile", "pyproject.toml", ".github/workflows/ci.yml", "CONTRIBUTING.md", "AGENTS.md",
    ".github/PULL_REQUEST_TEMPLATE.md",
)

_FLOOR_PERCENT_RE = re.compile(r"(?<![\w.])\d+(?:\.\d+)?\s*%")
_FLOOR_SETTING_RE = re.compile(r"fail_under\s*=\s*\d+")

def test_coverage_floor_is_declared_once_numerically() -> None:
    """No gate file but pyproject.toml restates the floor as a number."""
    texts = {rel: (_ROOT / rel).read_text(encoding="utf-8") for rel in _GATE_FILES if rel != "pyproject.toml"}
    restatements = [rel for rel, text in texts.items()
                    if _FLOOR_PERCENT_RE.search(text) or _FLOOR_SETTING_RE.search(text)]
    assert restatements == [], f"files still restating the coverage floor: {restatements}"


def _gate_steps() -> list[str]:
    """The ordered gate steps the Makefile declares (the single authority)."""
    makefile = (_ROOT / "Makefile").read_text(encoding="utf-8")
    for line in makefile.splitlines():
        match = re.match(r"^check:\s*(\S.*)$", line)
        if match:
            return match.group(1).split()
    raise AssertionError("the Makefile declares no `check:` gate target")


def _static_steps() -> list[str]:
    """The checks the gate's `static` step runs in parallel."""
    makefile = (_ROOT / "Makefile").read_text(encoding="utf-8")
    match = re.search(r"^STATIC_CHECKS = (.+)$", makefile, re.MULTILINE)
    assert match, "the Makefile declares no STATIC_CHECKS group"
    return match.group(1).split()


def _documented_gate_steps() -> dict[str, list[str]]:
    """The gate steps each contributor-facing enumeration claims, in order."""
    agent_guidance = (_ROOT / "AGENTS.md").read_text(encoding="utf-8")
    guidance_line = next(line for line in agent_guidance.splitlines() if line.startswith("make check") and "#" in line)
    contributing = (_ROOT / "CONTRIBUTING.md").read_text(encoding="utf-8")
    contributing_block = (
        contributing.split("which runs, in order:", 1)[1].split("```text\n", 1)[1].split("\n```", 1)[0]
    )
    return {
        "AGENTS.md": [step.strip() for step in guidance_line.split("#", 1)[1].split(" (the gate)")[0].split("+")],
        "CONTRIBUTING.md": contributing_block.split(),
    }

def test_gate_prose_enumerations_match_the_declared_gate() -> None:
    """Every prose enumeration lists the gate's steps, in the declared order."""
    declared = _gate_steps()
    for rel, listed in _documented_gate_steps().items():
        assert listed == declared, f"{rel} enumerates {listed}, the gate declares {declared}"

_CI_WORKFLOW = _ROOT / ".github" / "workflows" / "ci.yml"


def _execute_shard_plan(tmp_path: Path, requested_count: str | None) -> tuple[int, dict[str, str]]:
    """Execute the shipped planner step, resolving only its Actions input context (``None``: no dispatch)."""
    workflow = load_workflow(_CI_WORKFLOW)
    input_spec = workflow_triggers(workflow)["workflow_dispatch"]["inputs"]["test_jobs"]
    inputs = {} if requested_count is None else {"test_jobs": requested_count or str(input_spec["default"])}
    step = next(step for step in job_steps(workflow, "plan") if step["name"] == "Plan pytest shards")
    output = tmp_path / "github-output"
    output.touch()
    env = {**os.environ, "GITHUB_OUTPUT": str(output)}
    for name, value in step.get("env", {}).items():
        # Resolve the runner-provided input value, not the planner's Python logic.
        expression = re.fullmatch(r"\$\{\{\s*inputs\.(\w+)(?:\s*\|\|\s*'([^']*)')?\s*\}\}", str(value))
        env[name] = str(inputs.get(expression[1]) or expression[2] or "") if expression else str(value)
    result = subprocess.run(["bash", "-eu", "-o", "pipefail", "-c", step["run"]], cwd=_ROOT, env=env,
                            capture_output=True, text=True, check=False)
    return result.returncode, dict(line.split("=", 1) for line in output.read_text().splitlines())


@pytest.mark.parametrize(("requested_count", "count", "workers"), [
    (None, 8, 4), ("", 8, 4), ("1", 1, 8), ("20", 20, 4), ("0", 0, 0), ("21", 0, 0), ("1.5", 0, 0),
], ids=["automatic-default", "dispatch-default", "baseline", "maximum", "below-minimum", "above-cap", "fractional"])
def test_ci_shard_planner_emits_only_complete_supported_matrices(
    tmp_path: Path, requested_count: str | None, count: int, workers: int,
) -> None:
    """CI's default, input binding and emitted matrix; unsupported counts publish no partial matrix."""
    returncode, outputs = _execute_shard_plan(tmp_path, requested_count)
    if not count:
        assert returncode != 0
        assert outputs == {}
        return
    assert returncode == 0
    assert (outputs["count"], outputs["workers"]) == (str(count), str(workers))
    assert json.loads(outputs["matrix"]) == {"index": list(range(count))}
    input_spec = workflow_triggers(load_workflow(_CI_WORKFLOW))["workflow_dispatch"]["inputs"]["test_jobs"]
    if requested_count and input_spec["type"] == "choice":
        assert requested_count in input_spec["options"], "the workflow UI must offer the supported treatment"

# CI check-job steps that are deliberately not local gate steps: step name ->
# the one-line reason. Keep this list small and reasoned; a step that is
# neither declared here nor a gate invocation fails the guard.
_CI_ONLY_STEPS: dict[str, str] = {
    "Plan pytest shards": "select supported shard counts for the manual benchmark and normal duration-weighted gate",
    "Run pytest shard": "partition the complete pytest collection and record checkout-bound execution and coverage",
    "Combine and enforce branch coverage": "validate every shard receipt before applying the aggregate coverage floor",
    "Require complete CI gate": "reject failed, cancelled, missing or unexpectedly skipped dependencies",
    "Plan CI gate": (
        "remote evidence determines whether CI needs to repeat a gate; local hooks always run the full gate"
    ),
    "Record successful merge-group tree": (
        "publish the verified queue checkout only after the complete remote gate passes; "
        "local gates publish no CI proof"
    ),
}

_MAKE_INVOCATION_RE = re.compile(r"^make\s+([A-Za-z0-9_.-]+)\s*$")


def test_ci_check_job_is_represented_by_the_declared_gate(monkeypatch: pytest.MonkeyPatch) -> None:
    """The real check job invokes declared gate steps, plus stated CI-only ones."""
    monkeypatch.setenv("MAKEFLAGS", "-w")
    monkeypatch.setenv("MFLAGS", "-w")
    workflow = load_workflow(_CI_WORKFLOW)
    steps = [step for job in workflow["jobs"].values() for step in job["steps"]]
    assert all(reason.strip() for reason in _CI_ONLY_STEPS.values())
    targets = {*_gate_steps(), *_static_steps()}
    for step in steps:
        command = step.get("run")
        if not isinstance(command, str) or step.get("name") in _CI_ONLY_STEPS:
            continue
        invocation = _MAKE_INVOCATION_RE.fullmatch(command.strip())
        target = invocation.group(1) if invocation else None
        assert target in targets, f"{step.get('name')}: invoke a declared gate target or explain the exception"


def test_merge_queue_workflow_keeps_complete_gate_on_github_hosted_runners() -> None:
    """Queue/manual checks retain all full gates; only a passed full queue gate publishes proof."""
    workflow = load_workflow(_CI_WORKFLOW)
    assert workflow_triggers(workflow)["merge_group"]["types"] == ["checks_requested"]
    jobs = workflow["jobs"]
    assert all(job["runs-on"] == "ubuntu-24.04" for job in jobs.values())
    assert all(not job.get("continue-on-error", False) for job in jobs.values())
    assert all(not step.get("continue-on-error", False) for job in jobs.values() for step in job["steps"])
    assert jobs["check"]["if"] == "always()"
    assert set(jobs["check"]["needs"]) == {"plan", "static-checks", "test-shard", "coverage", "legacy-check"}
    assert jobs["test-shard"]["strategy"]["fail-fast"] is False
    shard = {step["name"]: step for step in job_steps(workflow, "test-shard")}
    assert shard["Upload shard evidence"]["with"]["if-no-files-found"] == "error"
    coverage = {step["name"]: step for step in job_steps(workflow, "coverage")}
    assert "--diagnostic" in coverage["Combine and enforce branch coverage"]["run"]
    final = {step["name"]: step for step in job_steps(workflow, "check")}
    assert list(final).index("Require complete CI gate") < list(final).index("Record successful merge-group tree")
    assert set(final["Require complete CI gate"]["env"].values()) >= {
        f"${{{{ needs.{job}.result }}}}" for job in ("plan", "static-checks", "test-shard", "coverage", "legacy-check")
    }
    for name in ("Record successful merge-group tree", "Upload successful merge-group tree"):
        assert final[name]["if"] == "github.event_name == 'merge_group' && needs.plan.outputs.full == 'true'"

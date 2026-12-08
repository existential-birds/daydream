"""The required gate is declared once (Makefile steps, pyproject coverage floor) and CI runs it whole."""

from __future__ import annotations

import json
import os
import re
import subprocess
from pathlib import Path

import pytest

from tests.harness.github import job_steps, load_workflow, workflow_triggers

_ROOT = Path(__file__).resolve().parents[1]
_MAKEFILE = (_ROOT / "Makefile").read_text(encoding="utf-8")
_CI = load_workflow(_ROOT / ".github" / "workflows" / "ci.yml")


def _make_words(pattern: str) -> list[str]:
    match = re.search(pattern, _MAKEFILE, re.MULTILINE)
    assert match, pattern
    return match[1].split()


_GATE = _make_words(r"^check:\s*(\S.*)$")
# CI steps that are not local gate targets, each with its reason.
_CI_ONLY_STEPS = {
    "Plan pytest shards": "select supported shard counts for the manual benchmark and normal weighted gate",
    "Run pytest shard": "partition the complete collection and record checkout-bound execution and coverage",
    "Combine and enforce branch coverage": "validate every shard receipt before applying the aggregate floor",
    "Require complete CI gate": "reject failed, cancelled, missing or unexpectedly skipped dependencies",
    "Plan CI gate": "remote evidence decides whether CI repeats a gate; local hooks always run the full gate",
    "Record successful merge-group tree": "publish the verified queue checkout only after the full remote gate",
}


def test_gate_files_never_restate_the_floor_and_prose_lists_the_declared_steps() -> None:
    # docs/coverage.md is absent on purpose: its table is measurement history, not policy.
    for rel in ("Makefile", ".github/workflows/ci.yml", "CONTRIBUTING.md", "AGENTS.md",
                ".github/PULL_REQUEST_TEMPLATE.md"):
        text = (_ROOT / rel).read_text(encoding="utf-8")
        assert not re.search(r"(?<![\w.])\d+(?:\.\d+)?\s*%|fail_under\s*=\s*\d+", text), rel
    guidance = next(line for line in (_ROOT / "AGENTS.md").read_text().splitlines()
                    if line.startswith("make check") and "#" in line)
    assert [step.strip() for step in guidance.split("#", 1)[1].split(" (the gate)")[0].split("+")] == _GATE
    contributing = (_ROOT / "CONTRIBUTING.md").read_text().split("which runs, in order:", 1)[1]
    assert contributing.split("```text\n", 1)[1].split("\n```", 1)[0].split() == _GATE


@pytest.mark.parametrize(("requested", "count", "workers"), [
    (None, 8, 4), ("", 8, 4), ("1", 1, 8), ("20", 20, 4), ("0", 0, 0), ("21", 0, 0), ("1.5", 0, 0),
], ids=["automatic-default", "dispatch-default", "baseline", "maximum", "below-minimum", "above-cap", "fractional"])
def test_ci_shard_planner_emits_only_complete_supported_matrices(
    tmp_path: Path, requested: str | None, count: int, workers: int,
) -> None:
    """Execute the shipped planner step, resolving only its Actions input context (``None``: no dispatch)."""
    spec = workflow_triggers(_CI)["workflow_dispatch"]["inputs"]["test_jobs"]
    inputs = {} if requested is None else {"test_jobs": requested or str(spec["default"])}
    step = next(step for step in job_steps(_CI, "plan") if step["name"] == "Plan pytest shards")
    output = tmp_path / "github-output"
    output.touch()
    env = {**os.environ, "GITHUB_OUTPUT": str(output)}
    for name, value in step.get("env", {}).items():
        expression = re.fullmatch(r"\$\{\{\s*inputs\.(\w+)(?:\s*\|\|\s*'([^']*)')?\s*\}\}", str(value))
        env[name] = str(inputs.get(expression[1]) or expression[2] or "") if expression else str(value)
    result = subprocess.run(["bash", "-eu", "-o", "pipefail", "-c", step["run"]], cwd=_ROOT, env=env,
                            capture_output=True, text=True, check=False)
    outputs = dict(line.split("=", 1) for line in output.read_text().splitlines())
    if not count:
        assert (result.returncode != 0, outputs) == (True, {})
        return
    assert result.returncode == 0
    assert (outputs["count"], outputs["workers"]) == (str(count), str(workers))
    assert json.loads(outputs["matrix"]) == {"index": list(range(count))}
    if requested and spec["type"] == "choice":
        assert requested in spec["options"], "the workflow UI must offer the supported treatment"


def test_ci_runs_only_declared_gate_targets_and_keeps_the_complete_gate_blocking() -> None:
    """Queue/manual checks retain all full gates; only a passed full queue gate publishes proof."""
    targets = {*_GATE, *_make_words(r"^STATIC_CHECKS = (.+)$")}
    jobs = _CI["jobs"]
    for step in (step for job in jobs.values() for step in job["steps"]):
        if isinstance(step.get("run"), str) and step.get("name") not in _CI_ONLY_STEPS:
            invocation = re.fullmatch(r"make\s+([A-Za-z0-9_.-]+)", step["run"].strip())
            target = invocation[1] if invocation else None
            assert target in targets, f"{step.get('name')}: run a gate target or explain it"
    assert workflow_triggers(_CI)["merge_group"]["types"] == ["checks_requested"]
    assert {job["runs-on"] for job in jobs.values()} == {"ubuntu-24.04"}
    assert not any(item.get("continue-on-error") for job in jobs.values() for item in (job, *job["steps"]))
    dependencies = {"plan", "static-checks", "test-shard", "coverage", "legacy-check"}
    assert (jobs["check"]["if"], set(jobs["check"]["needs"])) == ("always()", dependencies)
    assert jobs["test-shard"]["strategy"]["fail-fast"] is False
    shard = {step["name"]: step for step in job_steps(_CI, "test-shard")}
    assert shard["Upload shard evidence"]["with"]["if-no-files-found"] == "error"
    coverage = {step["name"]: step for step in job_steps(_CI, "coverage")}
    assert "--diagnostic" in coverage["Combine and enforce branch coverage"]["run"]
    final = {step["name"]: step for step in job_steps(_CI, "check")}
    assert list(final).index("Require complete CI gate") < list(final).index("Record successful merge-group tree")
    assert set(final["Require complete CI gate"]["env"].values()) >= {
        f"${{{{ needs.{job}.result }}}}" for job in dependencies}
    for name in ("Record successful merge-group tree", "Upload successful merge-group tree"):
        assert final[name]["if"] == "github.event_name == 'merge_group' && needs.plan.outputs.full == 'true'"

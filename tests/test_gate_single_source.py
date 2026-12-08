"""The required gate is declared once, CI and the Git hooks run it whole, and guidance links only shipped paths."""

from __future__ import annotations

import json
import os
import re
import shutil
import subprocess
import sys
from pathlib import Path
from typing import TYPE_CHECKING, Any

import pytest
import yaml

from tests.harness.git_helpers import git, write_and_stage
from tests.harness.github import workflow_triggers

if TYPE_CHECKING:
    from collections.abc import Mapping

_ROOT = Path(__file__).resolve().parents[1]
_MAKEFILE = (_ROOT / "Makefile").read_text(encoding="utf-8")
_CI = yaml.safe_load((_ROOT / ".github" / "workflows" / "ci.yml").read_text(encoding="utf-8"))
_ENTRYPOINTS = ("README.md", "AGENTS.md", "CONTRIBUTING.md", ".github/workflows/README.md",
                ".agents/skills/test-audit/SKILL.md", "daydream/templates/workflows/README.md",
                "daydream/templates/workflows/single/README.md")
_GIT_LOCAL_ENV = ("GIT_DIR", "GIT_WORK_TREE", "GIT_INDEX_FILE", "GIT_COMMON_DIR", "GIT_PREFIX")
# Each shim records its name, cwd, args, piped stdin (the INDEX content) and the Git-local environment.
_SHIM = (
    "import json, os, sys\n"
    "stdin = sys.stdin.read() if not sys.stdin.isatty() else None\n"
    "with open(os.environ['DAYDREAM_COMMAND_LOG'], 'a', encoding='utf-8') as f:\n"
    "    json.dump({'command': os.path.basename(sys.argv[0]), 'cwd': os.getcwd(), 'args': sys.argv[1:],\n"
    f"               'stdin': stdin, 'git_local_env': {{k: os.environ.get(k) for k in {_GIT_LOCAL_ENV!r}}}}}, f)\n"
    "    f.write('\\n')\n"
)


def _make_words(pattern: str) -> list[str]:
    match = re.search(pattern, _MAKEFILE, re.MULTILINE)
    assert match, pattern
    return match[1].split()


def _steps(job: str) -> dict[str, dict[str, Any]]:
    return {step["name"]: step for step in _CI["jobs"][job]["steps"]}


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


def test_gate_files_never_restate_the_floor_and_guidance_lists_the_steps_and_links_shipped_paths() -> None:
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
    # Ignored local tooling must not hide a broken link, so only tracked paths and their parents count.
    tracked = {_ROOT / name for name in git(_ROOT, "ls-files", "-z").split("\0") if name}
    shipped = tracked | {parent for path in tracked for parent in path.parents if parent.is_relative_to(_ROOT)}
    for path in [*(_ROOT / name for name in _ENTRYPOINTS), *(_ROOT / "docs").rglob("*.md")]:
        for target in re.findall(r"\]\(([^)#]+)(?:#[^)]*)?\)", path.read_text()):
            destination = (path.parent / target).resolve()
            assert "://" in target or (destination in shipped and destination.exists()), (
                f"broken reference {target!r} in {path.relative_to(_ROOT)}")


@pytest.mark.parametrize(("requested", "count", "workers"), [
    (None, 8, 4), ("", 8, 4), ("1", 1, 8), ("20", 20, 4), ("0", 0, 0), ("21", 0, 0), ("1.5", 0, 0),
], ids=["automatic-default", "dispatch-default", "baseline", "maximum", "below-minimum", "above-cap", "fractional"])
def test_ci_shard_planner_emits_only_complete_supported_matrices(
    tmp_path: Path, requested: str | None, count: int, workers: int,
) -> None:
    """Execute the shipped planner step, resolving only its Actions input context (``None``: no dispatch)."""
    spec = workflow_triggers(_CI)["workflow_dispatch"]["inputs"]["test_jobs"]
    inputs = {} if requested is None else {"test_jobs": requested or str(spec["default"])}
    step = _steps("plan")["Plan pytest shards"]
    (output := tmp_path / "github-output").touch()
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
            assert invocation, f"{step.get('name')}: run a make target or explain it"
            assert invocation[1] in targets, f"{step.get('name')}: run a gate target or explain it"
    assert workflow_triggers(_CI)["merge_group"]["types"] == ["checks_requested"]
    assert {job["runs-on"] for job in jobs.values()} == {"ubuntu-24.04"}
    assert not any(item.get("continue-on-error") for job in jobs.values() for item in (job, *job["steps"]))
    dependencies = {"plan", "static-checks", "test-shard", "coverage", "legacy-check"}
    assert (jobs["check"]["if"], set(jobs["check"]["needs"])) == ("always()", dependencies)
    assert jobs["test-shard"]["strategy"]["fail-fast"] is False
    assert _steps("test-shard")["Upload shard evidence"]["with"]["if-no-files-found"] == "error"
    assert "--diagnostic" in _steps("coverage")["Combine and enforce branch coverage"]["run"]
    final = _steps("check")
    assert list(final).index("Require complete CI gate") < list(final).index("Record successful merge-group tree")
    assert set(final["Require complete CI gate"]["env"].values()) >= {
        f"${{{{ needs.{job}.result }}}}" for job in dependencies}
    for name in ("Record successful merge-group tree", "Upload successful merge-group tree"):
        assert final[name]["if"] == "github.event_name == 'merge_group' && needs.plan.outputs.full == 'true'"


def _run_with_shims(tmp_path: Path, command: list[str], cwd: Path, shims: dict[str, int],
                    env: Mapping[str, str] | None = None) -> tuple[subprocess.CompletedProcess[str], list[Any]]:
    """Run *command* with recording shims (name -> exit code) first on PATH; Git stays the real binary."""
    fakebin, log = tmp_path / "fakebin", tmp_path / "command-log.jsonl"
    fakebin.mkdir(exist_ok=True)
    log.unlink(missing_ok=True)
    for name, exit_code in shims.items():
        (fakebin / name).write_text(f"#!{sys.executable}\n{_SHIM}sys.exit({exit_code})\n", encoding="utf-8")
        (fakebin / name).chmod(0o755)
    proc = subprocess.run(command, cwd=cwd, capture_output=True, text=True, input="", timeout=60, check=False,
                          env={**os.environ, "DAYDREAM_COMMAND_LOG": str(log),
                               "PATH": f"{fakebin}:{os.environ['PATH']}", **(env or {})})
    records = [json.loads(line) for line in log.read_text(encoding="utf-8").splitlines()] if log.exists() else []
    return proc, records


def test_pre_commit_lints_only_staged_python_bytes_and_propagates_failure(
    tmp_path: Path, linked_worktree: tuple[Path, Path],
) -> None:
    worktree = linked_worktree[1]
    hook = worktree / "scripts" / "hooks" / "pre-commit"
    hook.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy(_ROOT / "scripts" / "hooks" / "pre-commit", hook)
    # An empty scope skips Ruff entirely.
    proc, records = _run_with_shims(tmp_path, [str(hook)], worktree, {"uv": 0})
    assert (proc.returncode, records) == (0, []), proc.stdout + proc.stderr
    staged = {"daydream/spike_a.py": "x = 1\n", "tests/spike_b.py": "y = 2\n", "daydream/scope.py": "STAGED = 1\n",
              # NUL-delimited paths must bypass Git's C-quoting for non-ASCII names.
              "daydream/\u00e9t\u00e9.py": "x = 4\n"}
    write_and_stage(worktree, {**staged, "notes.md": "not python\n", "scripts/out_of_scope.py": "y = 2\n",
                               "mypy_stubs/out_of_scope.py": "z = 3\n"})
    # Only staged bytes may reach Ruff.
    (worktree / "daydream" / "scope.py").write_text("STAGED = import os  # unstaged experiment\n", encoding="utf-8")
    (worktree / "daydream" / "unstaged.py").write_text("z = 3\n", encoding="utf-8")
    proc, records = _run_with_shims(tmp_path, [str(hook)], worktree, {"uv": 0})
    assert proc.returncode == 0, proc.stdout + proc.stderr
    by_path = {record["args"][4]: record for record in records}
    assert {path: record["stdin"] for path, record in by_path.items()} == staged
    assert [(r["command"], r["args"], r["cwd"]) for r in by_path.values()] == [
        ("uv", ["run", "ruff", "check", "--stdin-filename", path, "-"], str(worktree)) for path in by_path]
    # A simulated Ruff failure must propagate through the hook.
    proc, _ = _run_with_shims(tmp_path, [str(hook)], worktree, {"uv": 1})
    assert proc.returncode != 0
    assert "ruff" in (proc.stdout + proc.stderr).lower()


def test_pre_push_scrubs_inherited_git_env_from_the_gate(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Inherited Git-local variables would redirect gate fixtures into the pushing worktree's index."""
    monkeypatch.delenv("MAKEFLAGS", raising=False)
    monkeypatch.delenv("MFLAGS", raising=False)
    sentinels = {name: f"/sentinel/{name.lower()}" for name in _GIT_LOCAL_ENV}
    proc, records = _run_with_shims(tmp_path, [str(_ROOT / "scripts" / "hooks" / "pre-push")], _ROOT,
                                    dict.fromkeys(("make", "uv", "docker"), 0), sentinels)
    assert proc.returncode == 0, proc.stdout + proc.stderr
    assert "✓ All checks passed" in proc.stdout
    gate = next(record for record in records if record["command"] == "make")
    assert gate["git_local_env"] == dict.fromkeys(_GIT_LOCAL_ENV)

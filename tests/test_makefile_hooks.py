"""Execute real hooks in real Git worktrees with recording PATH shims.

Pre-commit must lint staged Python bytes and raw paths, skip an empty scope,
and propagate lint failure. Pre-push must scrub inherited Git environment
so its gate cannot mutate the pushing worktree. Shims avoid external tools, Docker, and network."""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
from pathlib import Path
from typing import TYPE_CHECKING, Any

from tests.harness.git_helpers import git as _git

if TYPE_CHECKING:
    import pytest

_ROOT = Path(__file__).resolve().parents[1]
type _Proc = subprocess.CompletedProcess[str]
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


def _run_with_shims(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, command: list[str], cwd: Path,
                    shims: dict[str, int], env: dict[str, str] | None = None) -> tuple[_Proc, list[dict[str, Any]]]:
    """Run *command* with recording shims (name -> exit code) first on PATH; Git stays the real binary."""
    fakebin, log = tmp_path / "fakebin", tmp_path / "command-log.jsonl"
    fakebin.mkdir(exist_ok=True)
    log.unlink(missing_ok=True)
    for name, exit_code in shims.items():
        (fakebin / name).write_text(f"#!{sys.executable}\n{_SHIM}sys.exit({exit_code})\n", encoding="utf-8")
        (fakebin / name).chmod(0o755)
    monkeypatch.setenv("DAYDREAM_COMMAND_LOG", str(log))
    monkeypatch.setenv("PATH", f"{fakebin}:{os.environ['PATH'].removeprefix(f'{fakebin}:')}")
    proc = subprocess.run(command, cwd=cwd, capture_output=True, text=True, input="", timeout=60, check=False,
                          env=None if env is None else {**os.environ, **env})
    records = [json.loads(line) for line in log.read_text(encoding="utf-8").splitlines()] if log.exists() else []
    return proc, records


def _stage_file(worktree: Path, relpath: str, content: str) -> None:
    (worktree / relpath).parent.mkdir(parents=True, exist_ok=True)
    (worktree / relpath).write_text(content, encoding="utf-8")
    _git(worktree, "add", relpath)


def test_pre_commit_lints_only_staged_python_bytes_and_propagates_failure(
    tmp_path: Path, linked_worktree: tuple[Path, Path], monkeypatch: pytest.MonkeyPatch,
) -> None:
    _main_repo, worktree = linked_worktree
    hook = worktree / "scripts" / "hooks" / "pre-commit"
    hook.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy(_ROOT / "scripts" / "hooks" / "pre-commit", hook)
    # An empty scope skips Ruff entirely.
    proc, records = _run_with_shims(tmp_path, monkeypatch, [str(hook)], worktree, {"uv": 0})
    assert proc.returncode == 0, proc.stdout + proc.stderr
    assert records == []
    staged = {"daydream/spike_a.py": "x = 1\n", "tests/spike_b.py": "y = 2\n", "daydream/scope.py": "STAGED = 1\n",
              # NUL-delimited paths must bypass Git's C-quoting for non-ASCII names.
              "daydream/\u00e9t\u00e9.py": "x = 4\n"}
    for path, content in {**staged, "notes.md": "not python\n", "scripts/out_of_scope.py": "y = 2\n",
                          "mypy_stubs/out_of_scope.py": "z = 3\n"}.items():
        _stage_file(worktree, path, content)
    # Only staged bytes may reach Ruff.
    (worktree / "daydream" / "scope.py").write_text("STAGED = import os  # unstaged experiment\n", encoding="utf-8")
    (worktree / "daydream" / "unstaged.py").write_text("z = 3\n", encoding="utf-8")
    proc, records = _run_with_shims(tmp_path, monkeypatch, [str(hook)], worktree, {"uv": 0})
    assert proc.returncode == 0, proc.stdout + proc.stderr
    by_path = {record["args"][4]: record for record in records}
    assert {path: record["stdin"] for path, record in by_path.items()} == staged
    assert [(r["command"], r["args"], r["cwd"]) for r in by_path.values()] == [
        ("uv", ["run", "ruff", "check", "--stdin-filename", path, "-"], str(worktree)) for path in by_path]
    # A simulated Ruff failure must propagate through the hook.
    proc, _ = _run_with_shims(tmp_path, monkeypatch, [str(hook)], worktree, {"uv": 1})
    assert proc.returncode != 0
    assert "ruff" in (proc.stdout + proc.stderr).lower()


def test_pre_push_scrubs_inherited_git_env_from_the_gate(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Inherited Git-local variables can redirect gate fixtures into the pushing worktree's index;
    the hook must scrub them before the gate builds throwaway repositories."""
    monkeypatch.delenv("MAKEFLAGS", raising=False)
    monkeypatch.delenv("MFLAGS", raising=False)
    sentinels = {name: f"/sentinel/{name.lower()}" for name in _GIT_LOCAL_ENV}
    proc, records = _run_with_shims(tmp_path, monkeypatch, [str(_ROOT / "scripts" / "hooks" / "pre-push")], _ROOT,
                                    dict.fromkeys(("make", "uv", "docker"), 0), sentinels)
    assert proc.returncode == 0, proc.stdout + proc.stderr
    assert "✓ All checks passed" in proc.stdout
    gate = next(record for record in records if record["command"] == "make")
    assert gate["git_local_env"] == dict.fromkeys(_GIT_LOCAL_ENV)

"""Improve test fixtures: the root suite's isolation fixtures, a monorepo, and one prompt-dispatch fake backend."""

from __future__ import annotations

import json
import re
from collections.abc import AsyncIterator, Callable
from dataclasses import replace
from typing import TYPE_CHECKING, Any, cast

import pytest
from daydream_improve.models import EFFORT_TIERS
from daydream_improve.state import ImproveState

from daydream.backends import AgentEvent, AgentRequest, InputTransport, ResultEvent
from daydream.workspace import AuditWorkspace, WorkContext
from tests.conftest import (  # noqa: F401 - the root suite's autouse isolation applies here too
    _hermetic_skill_availability,
    _isolate_github_app_env,
    _isolate_github_cli,
    _isolate_trace_environment,
    _reset_trajectory_recorder,
    dataset_store,
    fake_gh,
    make_spec,
    workspaces_root,
)
from tests.harness.backend import harness_capabilities
from tests.harness.git_helpers import commit, git, init_repo
from tests.harness.specs import make_session

if TYPE_CHECKING:
    from pathlib import Path

    from pydantic import JsonValue

type Responder = Callable[[str], object]


def finding(title: str, path: str = "apps/billing/api.py", **overrides: Any) -> dict[str, Any]:  # noqa: ANN401
    """One schema-valid audit finding citing ``path:1``."""
    return {"title": title, "category": "ignored", "path": path, "line": 1, "body": f"{title}: concrete impact.",
            "impact": "HIGH", "effort": "S", "risk": "LOW", "confidence": "HIGH", "evidence": [f"{path}:1"],
            "maintenance_signals": [], "change_shape": "unknown", "reuse_target": None, "provenance": None,
            **overrides}


def ref(command_id: str = "test-suite", appended: str | None = None) -> dict[str, Any]:
    return {"recon_command_id": command_id, "appended_args": appended, "note": None}


def authored_plan(member_ids: list[str], **overrides: Any) -> dict[str, Any]:  # noqa: ANN401
    """A complete plan editing ``apps/billing/api.py`` and adding one named test."""
    plan: dict[str, Any] = {
        "title": "Harden the billing service name contract",
        "covered_ids": member_ids,
        "why_this_matters": {"problem": "The billing service name is hard-coded in one place today.",
                             "concrete_cost": "Renaming the service silently breaks every caller of the API.",
                             "intended_outcome": "The billing service name is a named constant with a test."},
        "scope": {"existing_paths": [{"path": "apps/billing/api.py", "role": "Owns the billing service name."}],
                  "new_paths": [{"path": "apps/billing/test_api.py", "role": "Holds the new regression test."}],
                  "out_of_scope_paths": [{"path": "apps/catalog/", "reason": "The catalog service is unaffected."}],
                  "out_of_scope_behaviors": [{"behavior": "Changing the returned service name value",
                                              "reason": "Callers depend on the exact billing string."}]},
        "context_excerpts": [{"path": "apps/billing/api.py", "start_line": 1, "end_line": 2,
                              "file_role": "The function returning the billing name."}],
        "git_workflow": {"commit_boundaries": "one commit for the whole plan",
                         "commit_message_example": "refactor(billing): name the service constant"},
        "steps": [{"title": "Introduce the service name constant", "verification": ref("test-suite", "-q"),
                   "changes": [{"path": "apps/billing/api.py", "symbol": "service_name", "operation": "modify",
                                "instruction": "Add SERVICE_NAME = 'billing' above service_name and return it.",
                                "target_state": "service_name returns the SERVICE_NAME module constant."},
                               {"path": "apps/billing/test_api.py", "symbol": "test_service_name",
                                "operation": "create",
                                "instruction": "Create test_service_name asserting service_name() == 'billing'.",
                                "target_state": "test_service_name exists and asserts the billing name."}]}],
        "test_plan": {"mode": "new-or-updated-tests", "rationale": "The constant must keep the returned name.",
                      "exemplars": [], "cases": [{
                          "name": "service name stays billing", "test_file": "apps/billing/test_api.py",
                          "test_symbol": "test_service_name", "kind": "unit",
                          "setup": "Import service_name from apps.billing.api directly.",
                          "action": "Call service_name() with no arguments.",
                          "assertions": ["The returned value equals 'billing'."], "verification": ref()}]},
        "done_criteria": [{"kind": "behavior", "description": "service_name() still returns the string billing.",
                           "verification": None}],
        "false_assumption": {"condition": "service_name is imported under another name by a caller module.",
                             "evidence_to_report": "The importing module and the alias it uses.",
                             "related_paths": ["apps/billing/api.py"], "related_step_numbers": [1]},
        "additional_command_refs": [],
    }
    return {**plan, **overrides}


RECON_COMMANDS: list[dict[str, Any]] = [{
    "id": "test-suite", "purpose": "Run the repository test suite", "command": "uv run pytest",
    "working_directory": ".", "expected_success": {"exit_code": 0, "observable_result": "exit 0 and tests pass"},
    "applicability": {"scope": {"kind": "whole-repository"}, "preconditions": [],
                      "rationale": "The root configuration declares the test command."},
    "evidence": {"kind": "literal-command", "source_path": "pyproject.toml",
                 "line_anchor": {"start_line": 5, "end_line": 5}, "verbatim_excerpt": None}}]


class ImproveBackend:
    """Classify each Improve turn by its prompt and answer from a per-phase responder; record every call."""

    input_transport = InputTransport.INLINE
    model = "fake-model"
    capabilities = property(harness_capabilities)

    def __init__(self) -> None:
        self.calls: list[tuple[str, str]] = []
        self.audit_root: Path | None = None
        self.efforts: set[str | None] = set()
        self.responders: dict[str, Responder] = {
            "recon": lambda _prompt: {"languages": ["python"], "commands": RECON_COMMANDS, "conventions": [],
                                      "intent_docs": ["README.md"], "guidelines": []},
            "audit": lambda prompt: {"findings": [finding("Correctness defect")] if "## Correctness" in prompt
                                     else []},
            "vet": lambda prompt: {"verdicts": [verdict(item["vet_id"]) for item in candidates(prompt)]},
            "plan": lambda prompt: authored_plan(selected(prompt)["member_ids"]),
        }

    @staticmethod
    def phase(prompt: str) -> str:
        if prompt.startswith("IMPROVE_RECON"):
            return "recon"
        if "read-only improve audit specialist" in prompt:
            return "audit"
        return "vet" if "You are the improve vet." in prompt else "plan"

    async def _turn(self, prompt: str) -> AsyncIterator[AgentEvent]:
        phase = self.phase(prompt)
        self.calls.append((phase, prompt))
        output = self.responders[phase](prompt)
        if isinstance(output, BaseException):
            raise output
        yield ResultEvent(structured_output=cast("JsonValue", output), continuation=None)

    def execute(self, _cwd: Path, request: AgentRequest) -> AsyncIterator[AgentEvent]:
        return self._turn(request.prompt)

    async def cancel(self) -> None:
        return None

    def prompts(self, phase: str) -> list[str]:
        return [prompt for name, prompt in self.calls if name == phase]


def selected(prompt: str) -> dict[str, Any]:
    """The finding a plan-writer prompt hands over."""
    return dict(json.loads(prompt.split("Selected vetted finding:\n```json\n")[1].split("\n```", maxsplit=1)[0]))


def candidates(prompt: str) -> list[dict[str, Any]]:
    match = re.search(r"Candidates:\n```json\n(.*?)\n```", prompt, re.DOTALL)
    assert match is not None
    return list(json.loads(match.group(1)))


def verdict(vet_id: int, *, keep: bool = True, **corrections: Any) -> dict[str, Any]:  # noqa: ANN401
    fields = ("impact", "effort", "risk", "confidence", "path", "line", "maintenance_signals", "change_shape",
              "reuse_target", "provenance")
    return {"vet_id": vet_id, "keep": keep, "reason": "Confirmed at the cited line." if keep else "Not a defect.",
            **dict.fromkeys(fields), **corrections}


@pytest.fixture
def improve_repo(tmp_path: Path) -> Path:
    """A committed apps/{billing,catalog} monorepo with a declared test command."""
    project = tmp_path / "monorepo"
    for service in ("billing", "catalog"):
        root = project / "apps" / service
        root.mkdir(parents=True)
        (root / "pyproject.toml").write_text(f'[project]\nname = "{service}"\n')
        (root / "api.py").write_text(f'def service_name():\n    return "{service}"\n')
    (project / "README.md").write_text("# Improve monorepo\n")
    (project / "pyproject.toml").write_text('[project]\nname = "monorepo"\n\n[tool.commands]\n'
                                            'test-command = "uv run pytest"\n')
    (project / "Makefile").write_text("check:\n\tuv run pytest\n\ninstall:\n\tuv sync\n")
    init_repo(project)
    git(project, "add", ".")
    commit(project, "initial")
    return project


@pytest.fixture
def backend(monkeypatch: pytest.MonkeyPatch) -> ImproveBackend:
    """One fake for every phase, bound to the session's audit root as a capable backend would be."""
    fake = ImproveBackend()

    def factory(*_args: Any, **kwargs: Any) -> ImproveBackend:  # noqa: ANN401
        fake.audit_root = kwargs.get("audit_root")
        fake.efforts.add(kwargs.get("reasoning_effort"))
        return fake

    monkeypatch.setattr("daydream.run_session.create_backend", factory)
    return fake


def improve_artifact(repo: Path, name: str) -> dict[str, Any]:
    return dict(json.loads((repo / ".daydream" / "improve" / name).read_text(encoding="utf-8")))


def make_state(repo: Path, **fields: Any) -> ImproveState:  # noqa: ANN401
    """An Improve state whose audit snapshot is ``repo`` itself, for host-only steps."""
    work = WorkContext(repo=repo, source=repo, base_branch="main", base_sha="1" * 40, head_branch="feature",
                       head_sha="2" * 40, run_id="run-1")
    session = replace(make_session(work), audit_workspace=AuditWorkspace(repo=repo, outward_symlinks=frozenset()))
    (repo / ".improve").mkdir(exist_ok=True)
    return ImproveState(session=session, improve_dir=repo / ".improve", tier=EFFORT_TIERS["standard"],
                        effort="standard", **fields)

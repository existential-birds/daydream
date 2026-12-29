"""Improve through the real runner: snapshot isolation, fan-out, fail-closed vetting, plan landing, the index."""

from __future__ import annotations

import json
import tempfile
from typing import TYPE_CHECKING, Any

import anyio
import pytest
from conftest import ImproveBackend, authored_plan, candidates, finding, improve_artifact, selected, verdict
from daydream_improve import audit
from daydream_improve.orchestrator import ImproveAuditMode, ImprovePlanMode, command, open_audit_workspace

from daydream.backends.pi import PiError
from daydream.git.models import GitError, SnapshotPreparationError
from daydream.git.repo import GitRepo
from daydream.run_spec import PinnedRepo, RunSpec, Unattended
from daydream.runner import run
from tests.harness.git_helpers import commit, git, init_repo

if TYPE_CHECKING:
    from collections.abc import Callable
    from pathlib import Path

    from tests.harness.fake_gh import FakeGitHubClient

pytestmark = pytest.mark.usefixtures("fake_gh")


def _spec(make_spec: Callable[..., RunSpec], repo: Path, mode: Any) -> RunSpec:  # noqa: ANN401
    return make_spec(repo, mode, interaction=Unattended("yes"))


async def test_audit_lands_a_vetted_plan_in_the_index_from_an_isolated_snapshot(
    improve_repo: Path, backend: ImproveBackend, make_spec: Callable[..., RunSpec],
) -> None:
    """One audit run: snapshot-bound phases, a grounded and vetted finding, a landed plan and a generated README."""
    head = GitRepo(improve_repo).head_sha()
    assert await run(_spec(make_spec, improve_repo, ImproveAuditMode(effort="quick"))) == 0

    assert backend.audit_root is not None
    assert not backend.audit_root.is_relative_to(improve_repo.resolve())
    assert {phase for phase, _ in backend.calls} == {"recon", "audit", "vet", "plan"}
    assert backend.efforts == {"low", "high", "xhigh", "max"}  # Improve's per-phase defaults: vet xhigh, plans max
    recon = improve_artifact(improve_repo, "recon.json")
    assert [command["id"] for command in recon["commands"]] == ["test-suite", "make-check"]
    assert recon["commands"][1]["evidence"]["kind"] == "host-derived"  # `make install` is not a gate
    vetted = improve_artifact(improve_repo, "vetted-findings.json")["findings"]
    assert [item["title"] for item in vetted] == ["Correctness defect"]
    assert vetted[0]["category"] == "correctness"

    plans = improve_repo / "daydream_plans"
    index = json.loads((plans / ".index.json").read_text())
    [entry] = index["plans"]
    assert entry | {"member_ids": None} == {
        "number": 1, "slug": "harden-the-billing-service-name-contract", "title": "Harden the billing service name "
        "contract", "package_id": vetted[0]["id"], "member_ids": None, "priority": "P1", "effort": "S",
        "planned_at": head, "status": "TODO"}
    plan = (plans / "001-harden-the-billing-service-name-contract.md").read_text()
    assert f"commit `{head}`" in plan
    assert "`uv run pytest -q`" in plan
    assert "def service_name():" in plan
    assert "[001](001-harden-the-billing-service-name-contract.md)" in (plans / "README.md").read_text()
    report = (improve_repo / ".daydream" / "improve" / "report.md").read_text()
    assert "- Plans written: 1" in report
    assert "Correctness defect" in report

    # A second run recognizes the planned member and spends no plan-writing turn on it.
    backend.calls.clear()
    assert await run(_spec(make_spec, improve_repo, ImproveAuditMode(effort="quick"))) == 0
    assert backend.prompts("plan") == []
    assert "- Findings skipped as already planned or rejected: 1" in (
        improve_repo / ".daydream" / "improve" / "report.md").read_text()


async def test_vet_rejections_persist_and_missing_verdicts_fail_closed(
    improve_repo: Path, backend: ImproveBackend, make_spec: Callable[..., RunSpec],
) -> None:
    backend.responders["audit"] = lambda prompt: {"findings": [
        finding("Kept defect"), finding("Phantom loop", "apps/catalog/api.py"), finding("Unverified claim", line=2,
                                                                                       evidence=["README.md:1"]),
        finding("Ungrounded", evidence=["apps/billing/api.py:99"])]} if "## Correctness" in prompt else {"findings": []}
    backend.responders["vet"] = lambda prompt: {"verdicts": [
        verdict(item["vet_id"], keep=item["title"] != "Phantom loop",
                line=2 if item["title"] == "Kept defect" else None)
        for item in candidates(prompt) if item["title"] != "Unverified claim"]}
    assert await run(_spec(make_spec, improve_repo, ImproveAuditMode(effort="quick"))) == 0

    [kept] = improve_artifact(improve_repo, "vetted-findings.json")["findings"]
    assert (kept["line"], kept["evidence"]) == (2, ["apps/billing/api.py:2"])  # the correction is re-grounded
    counts = (improve_repo / ".daydream" / "improve" / "report.md").read_text()
    assert "without `path:line` evidence discarded: 1" in counts
    assert "without a usable vet verdict: 1" in counts
    index = json.loads((improve_repo / "daydream_plans" / ".index.json").read_text())
    assert [(item["title"], item["reason"]) for item in index["rejected"]] == [("Phantom loop", "Not a defect.")]
    assert "Phantom loop" in (improve_repo / "daydream_plans" / "README.md").read_text()

    # A previously rejected finding is suppressed before vetting on the next run.
    backend.calls.clear()
    assert await run(_spec(make_spec, improve_repo, ImproveAuditMode(effort="quick"))) == 0
    assert all("Phantom loop" not in prompt for prompt in backend.prompts("vet"))


async def test_failing_assignments_record_truthful_coverage_and_all_failed_stops(
    improve_repo: Path, backend: ImproveBackend, make_spec: Callable[..., RunSpec],
) -> None:
    backend.responders["audit"] = lambda prompt: RuntimeError("audit crashed") if "## Security" in prompt else {
        "findings": []}
    assert await run(_spec(make_spec, improve_repo, ImproveAuditMode(effort="quick"))) == 0
    coverage = improve_artifact(improve_repo, "coverage.json")
    assert coverage["stage"] == "audited"
    assert coverage["groups"][0]["status"] == "partial"
    assert list(coverage["failed_assignments"]) == ["security:group-01"]
    assert "**security / group-01** — RuntimeError: audit crashed" in (
        improve_repo / ".daydream" / "improve" / "report.md").read_text()

    backend.responders["audit"] = lambda _prompt: RuntimeError("audit crashed")
    assert await run(_spec(make_spec, improve_repo, ImproveAuditMode(effort="quick"))) == 1
    assert improve_artifact(improve_repo, "coverage.json")["groups"][0]["status"] == "failed"


async def test_plan_repairs_once_then_blocks_and_a_retry_reuses_the_number(
    improve_repo: Path, backend: ImproveBackend, make_spec: Callable[..., RunSpec],
) -> None:
    """The repair names every issue; a second failure blocks the plan; the next run retries under the same number."""
    member = command(["plan", "name the billing constant", str(improve_repo)])
    assert isinstance(member.mode, ImprovePlanMode)
    unquoted = authored_plan(["wrong-id"], context_excerpts=[])
    backend.responders["plan"] = lambda _prompt: unquoted
    assert await run(_spec(make_spec, improve_repo, member.mode)) == 1

    [first, repair] = backend.prompts("plan")
    assert "Fix every one of these host authoring issues" in repair
    assert "Fix every" not in first
    assert "COVERED_IDS_MISMATCH" in repair
    assert "EXISTING_PATH_NOT_QUOTED" in repair
    assert {"recon", "plan"} == {phase for phase, _ in backend.calls}
    [entry] = json.loads((improve_repo / "daydream_plans" / ".index.json").read_text())["plans"]
    assert entry["status"] == "BLOCKED (PLAN_VALIDATION_FAILED: COVERED_IDS_MISMATCH,EXISTING_PATH_NOT_QUOTED)"
    diagnostics = improve_artifact(improve_repo, "plan-write-diagnostics.json")["attempts"]
    assert [attempt["disposition"] for attempt in diagnostics] == ["retried", "blocked"]

    backend.responders["plan"] = lambda prompt: authored_plan(selected(prompt)["member_ids"])
    assert await run(_spec(make_spec, improve_repo, member.mode)) == 0
    [entry] = json.loads((improve_repo / "daydream_plans" / ".index.json").read_text())["plans"]
    assert (entry["number"], entry["status"]) == (1, "TODO")


async def test_a_plan_writer_refused_for_a_spent_provider_limit_blocks_with_that_reason(
    improve_repo: Path, backend: ImproveBackend, make_spec: Callable[..., RunSpec],
) -> None:
    member = command(["plan", "name the billing constant", str(improve_repo)])
    backend.responders["plan"] = lambda _prompt: PiError(
        "403: limit_source: openrouter_key_limit", category="SPENDING_LIMIT", status=403, retryable=False)
    assert await run(_spec(make_spec, improve_repo, member.mode)) == 1
    [entry] = json.loads((improve_repo / "daydream_plans" / ".index.json").read_text())["plans"]
    assert entry["status"] == "BLOCKED (PLAN_WRITER_FAILED: SPENDING_LIMIT)"


async def test_isolation_preflight_and_unborn_anchors_fail_before_any_model_turn(
    improve_repo: Path, tmp_path: Path, backend: ImproveBackend, make_spec: Callable[..., RunSpec],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr("daydream.run_session.create_backend", lambda *_a, **_k: backend)
    for bound in (None, improve_repo):  # no audit-root binding, then one bound to the public checkout
        backend.audit_root = bound
        assert await run(_spec(make_spec, improve_repo, ImproveAuditMode())) == 1
    assert backend.calls == []

    unborn = tmp_path / "unborn"
    init_repo(unborn)
    (unborn / "a.py").write_text("x = 1\n")
    git(unborn, "add", "a.py")
    for mode in (ImproveAuditMode(focus="branch"), ImprovePlanMode(description="add a feature flag")):
        assert await run(_spec(make_spec, unborn, mode)) == 1
    assert backend.calls == []

    # A whole-repository audit admits the unborn checkout: it runs in the snapshot, but no plan can be anchored.
    staged = git(unborn, "diff", "--cached", "--name-status")
    monkeypatch.setattr("daydream.run_session.create_backend", _bind_audit_root(backend))
    backend.responders["audit"] = lambda prompt: {
        "findings": [finding("Unbound name", "a.py")] if "## Correctness" in prompt else []}
    assert await run(_spec(make_spec, unborn, ImproveAuditMode(effort="quick"))) == 1
    assert git(unborn, "diff", "--cached", "--name-status") == staged  # the public index is untouched
    [attempt] = improve_artifact(unborn, "plan-write-diagnostics.json")["attempts"]
    assert attempt["errors"][0]["code"] == "UNBORN_PLAN_ANCHOR_UNAVAILABLE"


async def test_branch_focus_audits_only_the_change_and_tags_provenance(
    improve_repo: Path, backend: ImproveBackend, make_spec: Callable[..., RunSpec],
) -> None:
    git(improve_repo, "checkout", "-b", "feature")
    (improve_repo / "apps" / "billing" / "api.py").write_text('def service_name():\n    return "billing-v2"\n')
    git(improve_repo, "add", ".")
    commit(improve_repo, "change billing")
    backend.responders["audit"] = lambda prompt: {"findings": [finding("Branch defect", provenance="introduced")]} \
        if "## Correctness" in prompt else {"findings": []}
    assert await run(_spec(make_spec, improve_repo, ImproveAuditMode(focus="branch", effort="quick"))) == 0
    [audit] = [prompt for prompt in backend.prompts("audit") if "## Correctness" in prompt]
    assert "billing-v2" in audit
    assert '"primary_files":["apps/billing/api.py"]' in audit.replace(" ", "")
    assert all("billing-v2" in prompt for prompt in backend.prompts("vet"))
    assert "### Introduced by this branch" in (improve_repo / ".daydream" / "improve" / "report.md").read_text()


def _configure(repo: Path, body: str) -> None:
    (repo / "pyproject.toml").write_text((repo / "pyproject.toml").read_text() + body)
    git(repo, "add", "pyproject.toml")
    commit(repo, "configure improve")


_ISSUES = "repos/acme/widgets/issues"


def _bind_audit_root(backend: ImproveBackend) -> Callable[..., ImproveBackend]:
    def factory(*_args: object, audit_root: Path | None = None, **_kwargs: object) -> ImproveBackend:
        backend.audit_root = audit_root
        return backend

    return factory


@pytest.mark.usefixtures("backend")
async def test_publication_copies_landed_plans_and_reports_local_failures(
    improve_repo: Path, make_spec: Callable[..., RunSpec], fake_gh: FakeGitHubClient,
) -> None:
    _configure(improve_repo, "\n[tool.daydream.improve.github]\npublish_issues = true\n")
    fake_gh.set_response("GET", _ISSUES, [])
    fake_gh.set_response("POST", _ISSUES, lambda payload: {"number": 4, "state": "open", **payload,
                                                           "html_url": "https://github.com/acme/widgets/issues/4"})
    spec = make_spec(improve_repo, ImproveAuditMode(effort="quick"), github=PinnedRepo("acme/widgets"))
    assert await run(spec) == 0
    publication = improve_artifact(improve_repo, "published-issues.json")
    assert (publication["status"], publication["published"][0]["disposition"]) == ("complete", "created")
    [created] = fake_gh.calls("POST", _ISSUES)
    plan = next((improve_repo / "daydream_plans").glob("001-*.md"))
    assert created.payload["body"].endswith(plan.read_text())

    # An indexed plan whose file vanished fails locally, before any GitHub reconciliation.
    plan.unlink()
    listed = len(fake_gh.calls("GET", _ISSUES))
    assert await run(spec) == 1
    assert len(fake_gh.calls("GET", _ISSUES)) == listed
    assert [entry["stage"] for entry in improve_artifact(improve_repo, "published-issues.json")["failed"]] == [
        "local-plan"]
    assert "- Packages without a validated local plan: 1" in (
        improve_repo / ".daydream" / "improve" / "report.md").read_text()


async def test_scope_slices_services_and_large_manifests_spill_into_the_snapshot(
    improve_repo: Path, backend: ImproveBackend, make_spec: Callable[..., RunSpec], monkeypatch: pytest.MonkeyPatch,
) -> None:
    _configure(improve_repo, '\n[tool.daydream.improve]\nservice_roots = ["apps/*"]\n')
    monkeypatch.setattr(audit, "MANIFEST_INLINE_MAX_BYTES", 10)
    assert await run(_spec(make_spec, improve_repo, ImproveAuditMode(scope="billing"))) == 0
    prompts = backend.prompts("audit")
    assert prompts
    assert all("apps/catalog" not in prompt and '"path":".daydream-audit-inputs-' in prompt.replace(" ", "")
               for prompt in prompts)
    manifests = improve_repo / ".daydream" / "improve" / "primary-manifests"
    durable = json.loads(next(manifests.glob("*.json")).read_text())
    assert durable == {"primary_files": ["apps/billing/api.py", "apps/billing/pyproject.toml"]}
    report = (improve_repo / ".daydream" / "improve" / "report.md").read_text()
    assert "Service scope `billing`; not audited: `catalog`" in report

    monkeypatch.setattr(audit, "MANIFEST_MAX_BYTES", 10)
    assert await run(_spec(make_spec, improve_repo, ImproveAuditMode(scope="billing", effort="quick"))) == 1
    assert "byte limit" in json.dumps(improve_artifact(improve_repo, "coverage.json")["failed_assignments"])
    assert await run(_spec(make_spec, improve_repo, ImproveAuditMode(scope="nowhere"))) == 1
    assert await run(_spec(make_spec, improve_repo, ImproveAuditMode(focus="branch"))) == 1  # on the base branch


async def test_audit_workspace_refuses_a_raced_head_and_redacts_probe_failures(
    monkeypatch: pytest.MonkeyPatch, improve_repo: Path,
) -> None:
    repo, recorded = improve_repo, git(improve_repo, "rev-parse", "HEAD")
    git(repo, "commit", "--allow-empty", "-m", "advance after workspace open")
    head = git(repo, "rev-parse", "HEAD")

    def signature() -> tuple[object, ...]:
        return (git(repo, "show-ref"), GitRepo(repo).status_porcelain(), git(repo, "ls-files", "--stage"),
                git(repo, "worktree", "list", "--porcelain"))

    before = signature()
    with pytest.raises(SnapshotPreparationError, match="HEAD changed") as raced:
        async with open_audit_workspace(repo, run_id="race", branch_base_ref="main", expected_head_sha=recorded):
            pytest.fail("raced source yielded an audit workspace")

    def leaky(_git: GitRepo, *_args: object) -> str:
        raise GitError(f"PRIVATE_STDOUT_SENTINEL in {repo} at {head}")

    monkeypatch.setattr(GitRepo, "resolve_diff_merge_base", leaky)
    with pytest.raises(SnapshotPreparationError, match=r"^cannot resolve branch-focus diff merge-base$"):
        async with open_audit_workspace(repo, run_id="probe", branch_base_ref="main", expected_head_sha=head):
            pytest.fail("failed source probe yielded an audit workspace")
    assert str(repo) not in str(raced.value)
    assert signature() == before


async def test_audit_workspace_cleanup_failure_preserves_primary(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture, improve_repo: Path,
) -> None:
    """A cleanup failure surfaces alone, but never replaces a primary error; cancellation still cleans up."""
    with anyio.CancelScope() as scope:
        async with open_audit_workspace(improve_repo, run_id="cleanup-cancel") as workspace:
            scope.cancel()
            await anyio.lowlevel.checkpoint()
    assert not workspace.repo.exists()
    real_cleanup = tempfile.TemporaryDirectory.cleanup

    def failing_cleanup(instance: tempfile.TemporaryDirectory[str]) -> None:
        real_cleanup(instance)
        raise OSError("injected cleanup failure")

    monkeypatch.setattr(tempfile.TemporaryDirectory, "cleanup", failing_cleanup)
    with pytest.raises(GitError, match="cleanup failed"):
        async with open_audit_workspace(improve_repo, run_id="cleanup-alone"):
            pass
    with pytest.raises(RuntimeError, match="primary"):
        async with open_audit_workspace(improve_repo, run_id="cleanup-primary"):
            raise RuntimeError("primary")
    assert "cleanup failed during primary error" in caplog.text

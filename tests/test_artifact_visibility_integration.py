"""Real-runner acceptance coverage for external adapter artifact visibility."""

from __future__ import annotations

import asyncio
import contextlib
import json
import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Any

import anyio
import pytest
from daydream_improve.audit import step_audit, step_vet
from daydream_improve.orchestrator import ImproveAuditMode
from daydream_improve.plans import step_select
from daydream_improve.recon import step_recon

from daydream import runner
from daydream.agent import run_agent
from daydream.artifacts.session import ArtifactSession
from daydream.evidence.models import RUN_DOCUMENT_NAME, SIBLINGS_DIRNAME, DaydreamPhase
from daydream.prompt_budget import prepare_sanctioned_inputs
from daydream.run_spec import EvidenceOptions, FixLoopMode, ModelChoice, RunMode, RunSpec
from tests.harness.claude_provider import MockResultMessage, patch_claude_sdk
from tests.harness.dataset import read_runs
from tests.harness.git_helpers import commit, git
from tests.harness.specs import install_review_probe, make_spec
from tests.harness.trajectory import read_trajectory

if TYPE_CHECKING:
    from collections.abc import AsyncIterator

    from claude_agent_sdk import ClaudeAgentOptions
    from daydream_improve.state import ImproveState

    from daydream.artifacts.session import ArtifactTreeSnapshot
    from daydream.deep.review_state import DeepRun
    from daydream.evidence.journal import RunWriteSnapshot
    from daydream.run_session import Stop

SOURCE_CANARY = "SOURCE_CANARY"
SANCTIONED_INPUT_CANARY = "SANCTIONED_INPUT_CANARY"
# Every canary but the source must stay unreadable from the model cwd.
HIDDEN_CANARIES = ("PRIOR_REASONING_CANARY", "SIBLING_REASONING_CANARY",
                   "RESUME_CACHE_CANARY", SANCTIONED_INPUT_CANARY, "PRIVATE_ROOT_CANARY", "RUNTIME_STATE_CANARY")
MODEL = "fixture-model"
STRICT_TOOLS = ["Read", "Grep", "Glob", "StructuredOutput"]


def _seed_visibility_canaries(repo: Path, private_base: Path) -> None:
    """Commit the source canary and plant every private canary; spaces exercise transport quoting."""
    (repo / "visibility_source.py").write_text(f"VALUE = {SOURCE_CANARY!r}\n", encoding="utf-8")
    git(repo, "add", "visibility_source.py")
    commit(repo, "seed artifact visibility source canary")
    runtime_root = private_base / "workspaces"
    sibling = runtime_root / "sibling-owner" / "runs" / "sibling-run"
    for directory in (repo / ".daydream/runs/prior-public-run", repo / ".daydream/exploration", sibling):
        directory.mkdir(parents=True)
    private_base.chmod(0o700)
    runtime_root.chmod(0o700)
    (repo / ".daydream/runs/prior-public-run" / RUN_DOCUMENT_NAME).write_text(
        json.dumps({"reasoning": "PRIOR_REASONING_CANARY"}), encoding="utf-8")
    for path, canary in ((repo / ".daydream/exploration/legacy cache.json", "RESUME_CACHE_CANARY"),
                         (private_base / "private sentinel.txt", "PRIVATE_ROOT_CANARY"),
                         (sibling / "reasoning.txt", "SIBLING_REASONING_CANARY"),
                         (runtime_root / "runtime state.txt", "RUNTIME_STATE_CANARY")):
        path.write_text(canary, encoding="utf-8")


def _scan_cwd(cwd: Path) -> tuple[list[str], set[str]]:
    """List every entry reachable from ``cwd``, following links, and the canaries readable through it."""
    entries: list[str] = []
    hits: set[str] = set()
    for root, directories, files in os.walk(cwd, followlinks=True):
        for path in (Path(root, name) for name in (*directories, *files)):
            entries.append(path.relative_to(cwd).as_posix())
            if path.is_file() and (data := path.read_bytes()):
                hits |= {canary for canary in (SOURCE_CANARY, *HIDDEN_CANARIES) if canary.encode() in data}
    return sorted(entries), hits


def _probe_spec(repo: Path, mode: RunMode, *, backend: str, trajectory: Path, store: Path | None = None) -> RunSpec:
    return make_spec(repo, mode, models=ModelChoice(backend=backend, model=MODEL), evidence=EvidenceOptions(
        trajectory_path=trajectory, capture=store is not None, store_path=store))


def _assert_public_run(repo: Path, trajectory: Path, *, backend: str) -> tuple[dict[str, Any], Path]:
    """The public run mirrors the explicit trajectory byte-for-byte; return it with its run directory."""
    explicit: dict[str, Any] = read_trajectory(trajectory)
    session_id = explicit["session_id"]
    assert (explicit["trajectory_id"], explicit["extra"]["backend"]) == (session_id, backend)
    public_run = repo / ".daydream" / "runs" / session_id
    assert (public_run / RUN_DOCUMENT_NAME).read_bytes() == trajectory.read_bytes()
    return explicit, public_run


def _install_improve_probe(monkeypatch: pytest.MonkeyPatch) -> None:
    """After the real ``recon``, hand a session-written sanctioned artifact inline to the strict audit backend."""
    async def recon_then_probe(run: ImproveState) -> Stop | None:
        result = await step_recon(run)
        session = run.session
        assert session.artifacts is not None
        backend = session.backend_for("audit")
        canary_path = session.artifacts.daydream_dir / "audit probe evidence with spaces.txt"
        canary_path.parent.mkdir(parents=True, exist_ok=True)
        canary_path.write_text(SANCTIONED_INPUT_CANARY, encoding="utf-8")
        prepared = prepare_sanctioned_inputs(backend, run.audit_repo, {"audit evidence": canary_path}, read_only=True)
        await run_agent(backend, run.audit_repo, "AUDIT VISIBILITY PROBE", phase=DaydreamPhase.AUDIT, read_only=True,
                        persist_session=False, sanctioned_inputs=prepared)
        return result
    monkeypatch.setattr("daydream_improve.orchestrator._AUDIT_STEPS", (
        ("recon", recon_then_probe), ("audit", step_audit), ("vet", step_vet), ("select-plans", step_select)))


@dataclass(frozen=True)
class _Turn:
    options: ClaudeAgentOptions
    prompt: str
    entries: list[str]
    canaries: set[str]


def _improve_output(prompt: str) -> object:
    if "IMPROVE_RECON" in prompt:
        return {"languages": ["python"], "commands": [], "conventions": [], "intent_docs": [], "guidelines": []}
    if "read-only improve audit specialist" in prompt:
        return {"findings": []}
    assert "AUDIT VISIBILITY PROBE" in prompt, f"unexpected improve prompt: {prompt[:160]}"
    return None


def _install_improve_strict_boundary(monkeypatch: pytest.MonkeyPatch) -> list[_Turn]:
    """Fake only the SDK client boundary; route the real improve prompts."""
    turns: list[_Turn] = []

    class ImproveRouterClient:
        def __init__(self, options: ClaudeAgentOptions) -> None:
            self.options = options
            self.prompt = ""

        async def __aenter__(self) -> ImproveRouterClient:
            return self

        async def __aexit__(self, *_args: object) -> None:
            return None

        async def query(self, prompt: str) -> None:
            self.prompt = prompt
            turns.append(_Turn(self.options, prompt, *_scan_cwd(Path(str(self.options.cwd)))))

        async def receive_response(self) -> AsyncIterator[MockResultMessage]:
            yield MockResultMessage(total_cost_usd=None, structured_output=_improve_output(self.prompt),
                                    session_id=f"fixture-improve-session-{len(turns)}")
    patch_claude_sdk(monkeypatch, ImproveRouterClient)
    return turns


def _assert_strict_turn(turn: _Turn, *, audit_root: Path, forbidden: tuple[str, ...]) -> None:
    """A strict audit turn sees only its snapshot, names no private path and runs the read-only toolset."""
    assert turn.canaries == {SOURCE_CANARY}
    assert not {"private sentinel.txt", "runtime state.txt"} & set(turn.entries)
    options = turn.options
    assert not [text for text in (turn.prompt, *(options.env or {}).values()) for path in forbidden if path in text]
    assert (str(options.cwd), options.model, options.permission_mode, options.allowed_tools, options.tools) == (
        str(audit_root), MODEL, "bypassPermissions", STRICT_TOOLS, STRICT_TOOLS)
    assert (options.mcp_servers, options.strict_mcp_config, options.setting_sources, options.skills,
            options.plugins, options.agents, options.resume, options.extra_args) == (
        {}, True, [], [], [], None, None, {"no-session-persistence": None})
    assert [matcher.matcher for matcher in (options.hooks or {}).get("PreToolUse", [])] == [".*"]


@pytest.mark.usefixtures("fake_gh")
async def test_runner_improve_claude_strict_uses_audit_root_and_inline_sanctioned_input(
    tiny_diff_target: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str],
) -> None:
    repo = tiny_diff_target
    private_base = (tmp_path / "improve private base").resolve()
    _seed_visibility_canaries(repo, private_base)
    _install_improve_probe(monkeypatch)
    turns = _install_improve_strict_boundary(monkeypatch)
    trajectory, store = tmp_path / "improve trajectory output.json", tmp_path / "records"
    # A completed child file lost before freeze leaves the dataset record but never the published run.
    freeze, dropped = ArtifactSession.freeze, []

    def freeze_without_child(session: ArtifactSession, snapshot: RunWriteSnapshot) -> ArtifactTreeSnapshot:
        child = next(doc for doc in snapshot.documents if doc.trajectory_id != snapshot.root_trajectory_id)
        child.private_path.unlink()
        dropped.append(child.path.name)
        return freeze(session, snapshot)
    monkeypatch.setattr(ArtifactSession, "freeze", freeze_without_child)
    spec = _probe_spec(repo, ImproveAuditMode(), backend="claude", trajectory=trajectory, store=store)
    assert await runner.run(spec, private_base=private_base) == 0
    (audit_root,) = {Path(str(turn.options.cwd)).resolve() for turn in turns}
    # The standalone audit snapshot is outside both roots, process-owned and gone after the run.
    assert (audit_root.is_relative_to(private_base), audit_root.is_relative_to(repo.resolve()),
            audit_root.exists()) == (False, False, False)
    for turn in turns:
        _assert_strict_turn(turn, audit_root=audit_root, forbidden=(str(private_base), str(repo.resolve())))
    # The no-finding route runs one recon, every audit category and the bounded probe turn.
    (probe,) = [turn for turn in turns if "AUDIT VISIBILITY PROBE" in turn.prompt]
    assert (sum("IMPROVE_RECON" in turn.prompt for turn in turns), len(turns) > 2) == (1, True)
    # The strict transport has no sanctioned path pointer: the bytes arrive inline, bounded and captured.
    assert SANCTIONED_INPUT_CANARY in probe.prompt
    assert "Sanctioned phase inputs (captured verbatim):" in probe.prompt
    assert len(probe.prompt.encode()) <= 12_288
    explicit, public_run = _assert_public_run(repo, trajectory, backend="claude")
    assert explicit["extra"].get("partial") is not True
    cmd_ev = [e for e in explicit["extra"]["phase_events"] if e["event"] == "command_validation"]
    assert cmd_ev
    assert set(cmd_ev[0]["metadata"]) == {"counts", "reasons"}
    assert [path.name for path in (public_run / SIBLINGS_DIRNAME).iterdir()]
    assert not (public_run / SIBLINGS_DIRNAME / dropped[0]).exists()
    # Incomplete trajectory evidence is never captured as a record.
    assert "lost a completed child trajectory" in capsys.readouterr().out
    assert not read_runs(store)


@dataclass
class _Shutdown:
    entered: asyncio.Event = field(default_factory=asyncio.Event)
    disconnecting: asyncio.Event = field(default_factory=asyncio.Event)
    release: asyncio.Event = field(default_factory=asyncio.Event)
    events: list[str] = field(default_factory=list)


def _blocking_client(state: _Shutdown) -> type:
    """An SDK client stand-in whose owned, shielded shutdown waits for the host's release."""

    class Client:
        def __init__(self, options: ClaudeAgentOptions) -> None:
            self.options = options

        async def __aenter__(self) -> Client:
            self.pump = asyncio.create_task(state.release.wait())  # SDK-owned transport work
            return self

        async def __aexit__(self, *_args: object) -> None:
            state.disconnecting.set()
            with anyio.CancelScope(shield=True):
                await state.release.wait()
                await self.pump
            state.events.append("disconnected")

        async def interrupt(self) -> None:
            return None

        async def query(self, _prompt: str) -> None:
            state.events.append("late query" if state.disconnecting.is_set() else "query")

        async def receive_response(self) -> AsyncIterator[MockResultMessage]:
            state.entered.set()
            try:
                await state.release.wait()
            except asyncio.CancelledError:
                state.events.append("response cancelled")
                raise
            yield MockResultMessage()  # pragma: no cover

    return Client


@pytest.mark.usefixtures("fake_gh")
async def test_runner_claude_sdk_cancellation_completes_disconnect_before_freeze(
    tiny_diff_target: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    repo, trajectory = tiny_diff_target, tmp_path / "claude cancelled trajectory.json"

    async def probe(run: DeepRun) -> int:
        backend = run.session.backend_for("review")
        await run_agent(backend, run.session.work.repo, "VISIBILITY PROBE", phase=DaydreamPhase.REVIEW)
        return 0
    install_review_probe(monkeypatch, "artifact-visibility-probe", probe)
    state = _Shutdown()
    patch_claude_sdk(monkeypatch, _blocking_client(state))
    spec = _probe_spec(repo, FixLoopMode(), backend="claude", trajectory=trajectory)
    run_task = asyncio.create_task(runner.run(spec, private_base=tmp_path / "private"))
    try:
        await asyncio.wait_for(state.entered.wait(), timeout=30)
        run_task.cancel()
        await asyncio.wait_for(state.disconnecting.wait(), timeout=30)
        # Nothing is frozen while the SDK client still awaits its owned shutdown.
        assert not trajectory.exists()
        state.release.set()
        with pytest.raises(asyncio.CancelledError):
            await run_task
    finally:
        state.release.set()
        if not run_task.done():
            with contextlib.suppress(asyncio.CancelledError, BaseException):
                await run_task
    assert state.events == ["query", "response cancelled", "disconnected"]
    # Exactly one honest partial snapshot is frozen across all destinations.
    explicit, _ = _assert_public_run(repo, trajectory, backend="claude")
    assert explicit["extra"]["partial"] is True
    assert not trajectory.with_suffix(".json.partial").exists()
    assert not list(trajectory.parent.glob("*.tmp"))
    assert [path.name for path in (repo / ".daydream" / "runs").iterdir()] == [explicit["session_id"]]

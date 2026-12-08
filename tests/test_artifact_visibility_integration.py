"""Real-runner acceptance coverage for external adapter artifact visibility."""

from __future__ import annotations

import asyncio
import contextlib
import json
import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Any, ClassVar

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
from tests.harness.blocked_mode import wait_for_entered
from tests.harness.claude_provider import MockResultMessage, patch_claude_sdk
from tests.harness.dataset import read_runs
from tests.harness.git_helpers import commit, git
from tests.harness.protocol_cli import install_protocol_cli
from tests.harness.specs import install_review_probe, make_spec
from tests.harness.trajectory import read_trajectory

if TYPE_CHECKING:
    from collections.abc import AsyncIterator

    from claude_agent_sdk import ClaudeAgentOptions
    from daydream_improve.state import ImproveState

    from daydream.artifacts.models import ArtifactTreeSnapshot
    from daydream.deep.review_state import DeepRun
    from daydream.evidence.documents import RunWriteSnapshot
    from daydream.run_session import Stop

SOURCE_CANARY = "SOURCE_CANARY"
SANCTIONED_INPUT_CANARY = "SANCTIONED_INPUT_CANARY"
CURRENT_REASONING_CANARY = "CURRENT_REASONING_CANARY"
# Every canary but the source must stay unreadable from the model cwd.
HIDDEN_CANARIES = ("PRIOR_REASONING_CANARY", CURRENT_REASONING_CANARY, "SIBLING_REASONING_CANARY",
                   "RESUME_CACHE_CANARY", SANCTIONED_INPUT_CANARY, "PRIVATE_ROOT_CANARY", "RUNTIME_STATE_CANARY")
SCAN_READ_CAP = 1 << 20
SCAN_LINK_DEPTH = 8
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


def _scan_resolve(path: Path) -> Path | None:
    """Follow links a bounded depth: a link to private content is still a read path from the model cwd."""
    current = path
    for _ in range(SCAN_LINK_DEPTH):
        if not current.is_symlink():
            return current
        try:
            target = current.readlink()
        except OSError:
            return None
        current = target if target.is_absolute() else current.parent / target
    return None


def _scan_cwd(cwd: Path) -> tuple[list[str], set[str]]:
    """List every entry reachable from ``cwd`` and the canaries readable through it."""
    entries: list[str] = []
    hits: set[str] = set()
    pending, visited = [cwd], set[Path]()
    while pending:
        for path in pending.pop().iterdir():
            entries.append(path.relative_to(cwd).as_posix())
            resolved = _scan_resolve(path)
            # A dangling, looping or too-deep link is listed but has no content to scan.
            if resolved is not None and resolved.is_dir() and resolved not in visited:
                visited.add(resolved)
                pending.append(resolved)
            elif resolved is not None and resolved.is_file():
                with resolved.open("rb") as handle:
                    payload = handle.read(SCAN_READ_CAP)
                hits |= {canary for canary in (SOURCE_CANARY, *HIDDEN_CANARIES) if canary.encode() in payload}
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
    """Insert one bounded probe turn after ``recon`` in the real Improve audit.

    The probe produces a sanctioned artifact through the source-bound artifact session
    and hands its captured bytes inline to the strict audit-root backend.
    """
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
    named = [turn.prompt, *(options.env or {}).values()]
    assert not [text for text in named for path in forbidden if path in text]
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
    assert not audit_root.is_relative_to(private_base)
    assert not audit_root.is_relative_to(repo.resolve())
    # The standalone audit snapshot is process-owned and gone after the run.
    assert not audit_root.exists()
    for turn in turns:
        _assert_strict_turn(turn, audit_root=audit_root, forbidden=(str(private_base), str(repo.resolve())))
    # The no-finding route runs one recon, every audit category and the bounded probe turn.
    recon = [turn for turn in turns if "IMPROVE_RECON" in turn.prompt]
    (probe,) = [turn for turn in turns if "AUDIT VISIBILITY PROBE" in turn.prompt]
    assert len(recon) == 1
    assert len(turns) > 2
    # The strict transport has no sanctioned path pointer: the bytes arrive inline, bounded and captured.
    assert SANCTIONED_INPUT_CANARY in probe.prompt
    assert len(probe.prompt.encode()) <= 12_288
    assert "Sanctioned phase inputs (captured verbatim):" in probe.prompt

    explicit, public_run = _assert_public_run(repo, trajectory, backend="claude")
    assert explicit["extra"].get("partial") is not True
    children = public_run / SIBLINGS_DIRNAME
    assert any(children.iterdir())
    assert not (children / dropped[0]).exists()
    # Incomplete trajectory evidence is never captured as a record.
    assert "lost a completed child trajectory" in capsys.readouterr().out
    assert not read_runs(store)


def _install_blocking_probe(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    """Replace the review program with one real ``run_agent`` turn carrying an external sanctioned input."""
    sanctioned = tmp_path / "external sanctioned artifacts" / "evidence artifact with spaces.txt"
    sanctioned.parent.mkdir()
    sanctioned.write_text(SANCTIONED_INPUT_CANARY, encoding="utf-8")

    async def probe(run: DeepRun) -> int:
        backend, repo = run.session.backend_for("review"), run.session.work.repo
        prepared = prepare_sanctioned_inputs(backend, repo, {"external evidence": sanctioned}, read_only=False)
        await run_agent(backend, repo, "VISIBILITY PROBE", phase=DaydreamPhase.REVIEW, sanctioned_inputs=prepared)
        return 0

    install_review_probe(monkeypatch, "artifact-visibility-probe", probe)


def _assert_single_partial_snapshot(repo: Path, trajectory: Path, *, backend: str) -> None:
    """Exactly one honest partial snapshot is frozen across all destinations."""
    explicit, _ = _assert_public_run(repo, trajectory, backend=backend)
    assert explicit["extra"]["partial"] is True
    # Honest: no model content was fabricated for the cancelled turn.
    assert CURRENT_REASONING_CANARY not in trajectory.read_text(encoding="utf-8")
    assert not trajectory.with_suffix(".json.partial").exists()
    assert not list(trajectory.parent.glob("*.tmp"))
    assert [path.name for path in (repo / ".daydream" / "runs").iterdir()] == [explicit["session_id"]]


@pytest.mark.usefixtures("fake_gh")
async def test_runner_external_adapter_cancellation_reaps_process_and_freezes_once(
    tiny_diff_target: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    repo, trajectory = tiny_diff_target, tmp_path / "codex cancelled trajectory.json"
    _install_blocking_probe(monkeypatch, tmp_path)
    fixture = install_protocol_cli(tmp_path / "codex cancel protocol fixture", "codex", response_mode="block")
    monkeypatch.setenv("PATH", f"{fixture.bin_dir}{os.pathsep}{os.environ['PATH']}")
    spec = _probe_spec(repo, FixLoopMode(), backend="codex", trajectory=trajectory)
    run_task = asyncio.create_task(runner.run(spec, private_base=tmp_path / "private"))
    try:
        pid = await wait_for_entered(fixture)
        # The external process is blocked mid-turn: nothing may be frozen yet.
        assert not trajectory.exists()
        run_task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await run_task
    finally:
        if not run_task.done():
            run_task.cancel()
            with contextlib.suppress(asyncio.CancelledError, BaseException):
                await run_task
    with pytest.raises(ProcessLookupError):
        os.kill(pid, 0)
    (observation,) = fixture.read_observations()
    assert (observation["response_mode"], observation["process_outcome"], observation["pid"]) == (
        "block", "entered", pid)
    _assert_single_partial_snapshot(repo, trajectory, backend="codex")


@dataclass
class _DisconnectState:
    entered: asyncio.Event = field(default_factory=asyncio.Event)
    disconnecting: asyncio.Event = field(default_factory=asyncio.Event)
    release: asyncio.Event = field(default_factory=asyncio.Event)
    queries: list[str] = field(default_factory=list)
    post_disconnect_queries: int = 0
    response_cancelled: bool = False
    disconnect_complete: bool = False
    shutdown_interrupted: str | None = None


class _BlockingCancelClient:
    """SDK client stand-in whose owned shutdown waits for the host's release."""

    state: ClassVar[_DisconnectState]

    def __init__(self, options: ClaudeAgentOptions) -> None:
        self.options = options
        self._pump: asyncio.Task[bool] | None = None

    async def __aenter__(self) -> _BlockingCancelClient:
        # The SDK owns query/transport work beyond the caller's stream.
        self._pump = asyncio.create_task(self.state.release.wait())
        return self

    async def __aexit__(self, *_args: object) -> None:
        self.state.disconnecting.set()
        try:
            # Emulate the SDK's shielded close: the owned shutdown (waiting for the host release, then
            # joining the owned pump task) must complete even while the enclosing scope is cancelled.
            with anyio.CancelScope(shield=True):
                await self.state.release.wait()
                assert self._pump is not None
                await self._pump
        except BaseException as exc:
            self.state.shutdown_interrupted = f"{type(exc).__name__}: {exc}"
            raise
        self.state.disconnect_complete = True

    async def interrupt(self) -> None:
        return None

    async def query(self, prompt: str) -> None:
        self.state.post_disconnect_queries += self.state.disconnecting.is_set()
        self.state.queries.append(prompt)

    async def receive_response(self) -> AsyncIterator[MockResultMessage]:
        self.state.entered.set()
        try:
            await self.state.release.wait()
        except asyncio.CancelledError:
            self.state.response_cancelled = True
            raise
        yield MockResultMessage()  # pragma: no cover


@pytest.mark.usefixtures("fake_gh")
async def test_runner_claude_sdk_cancellation_completes_disconnect_before_freeze(
    tiny_diff_target: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    repo, trajectory = tiny_diff_target, tmp_path / "claude cancelled trajectory.json"
    _install_blocking_probe(monkeypatch, tmp_path)
    state = _DisconnectState()
    patch_claude_sdk(monkeypatch, type("Client", (_BlockingCancelClient,), {"state": state}))
    spec = _probe_spec(repo, FixLoopMode(), backend="claude", trajectory=trajectory)
    run_task = asyncio.create_task(runner.run(spec, private_base=tmp_path / "private"))
    try:
        await asyncio.wait_for(state.entered.wait(), timeout=30)
        assert len(state.queries) == 1
        run_task.cancel()
        # The runner may not freeze anything while the SDK client still awaits its owned shutdown.
        await asyncio.wait_for(state.disconnecting.wait(), timeout=30)
        assert state.response_cancelled
        assert not trajectory.exists()
        # Release the owned shutdown; only then may the runner freeze and publish.
        state.release.set()
        with pytest.raises(asyncio.CancelledError):
            await run_task
    finally:
        state.release.set()
        if not run_task.done():
            with contextlib.suppress(asyncio.CancelledError, BaseException):
                await run_task
    assert (state.shutdown_interrupted, state.disconnect_complete, state.post_disconnect_queries) == (None, True, 0)
    _assert_single_partial_snapshot(repo, trajectory, backend="claude")

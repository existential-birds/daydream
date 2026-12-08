"""Artifact session contracts: lock, parking, freeze, publication, refusals, hosted isolation and retention."""

from __future__ import annotations

import os
import shutil
import stat
from contextlib import nullcontext
from functools import partial
from pathlib import Path
from typing import TYPE_CHECKING

import pytest

from daydream import run_artifacts, runner
from daydream.agent import run_agent
from daydream.artifacts.models import (
    ArtifactSourceUnavailableError,
    ArtifactTreeSnapshot,
    ArtifactVisibilityError,
    BundleDestination,
    DumpBundle,
    HostedOutputDir,
    PrivateOnly,
    PublicationTarget,
    PublicCheckoutTarget,
    TrajectoryOutputRoute,
)
from daydream.artifacts.retention import prune_runs
from daydream.artifacts.session import ArtifactSession, assert_model_cwd_clean, open_artifact_session
from daydream.artifacts.workspace_owner import CodeWorkspace, park_public_roots, resolve_private_workspace_owner
from daydream.backends import ResultEvent
from daydream.deep.orchestrator import run_deep
from daydream.trajectory import (
    DaydreamPhase,
    DaydreamRunFlow,
    RunWriteSnapshot,
    TrajectoryDocumentReference,
    TrajectoryDocumentSnapshot,
    run_document_path,
    sibling_document_path,
)
from daydream.workspace import WorkContext
from tests.harness.backend import ScriptedBackend
from tests.harness.git_helpers import commit, git
from tests.harness.trajectory import evidence_document, read_trajectory
from tests.harness.tree_manifest import public_tree, tree_entries

if TYPE_CHECKING:
    from collections.abc import Callable
    from contextlib import AbstractAsyncContextManager

    from daydream.run_config import RunConfig

HIDE = PublicCheckoutTarget(hide_during_run=True)
PRIOR = {".daydream/deep/prior.txt": b"prior deep\n", ".daydream/runs/earlier/evidence.jsonl": b"earlier\n",
         ".review-output.md": b"prior review\n"}


@pytest.fixture
def repo(git_repo: Path) -> Path:
    """A checkout holding an earlier run's public tree."""
    for relative, content in PRIOR.items():
        (git_repo / relative).parent.mkdir(parents=True, exist_ok=True)
        (git_repo / relative).write_bytes(content)
    return git_repo


def _session(repo: Path, publication: PublicationTarget = HIDE, session_id: str = "run-1",
             bundle: BundleDestination | None = None) -> AbstractAsyncContextManager[ArtifactSession]:
    return open_artifact_session(repo, session_id=session_id, owner=resolve_private_workspace_owner(repo),
                                 publication=publication, bundle=bundle)


def _document(path: Path, trajectory_id: str, session_id: str) -> TrajectoryDocumentReference:
    payload = evidence_document(trajectory_id, session_id=session_id)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(payload)
    return TrajectoryDocumentReference.written(trajectory_id, path, path, payload)


def _snapshot(session_id: str, *documents: TrajectoryDocumentReference) -> RunWriteSnapshot:
    return RunWriteSnapshot("complete", "2026-12-08T00:00:00Z", session_id, documents)


def _freeze(session: ArtifactSession, route: TrajectoryOutputRoute | None = None) -> ArtifactTreeSnapshot:
    route = session.register_trajectory_output(None) if route is None else route
    root = _document(run_document_path(route.run_dir), session.session_id, session.session_id)
    return session.freeze(_snapshot(session.session_id, root))


async def test_hidden_run_starts_empty_and_publishes_over_the_parked_tree(repo: Path) -> None:
    async with _session(repo) as session:
        assert not any(os.path.lexists(repo / name) for name in (".daydream", ".review-output.md"))
        assert_model_cwd_clean(repo)
        assert list(session.daydream_dir.iterdir()) == []
        live = session.daydream_dir / "deep" / "new.txt"
        live.parent.mkdir()
        live.write_bytes(b"new deep\n")
        session.review_output.write_bytes(b"new review\n")
        assert session.durable_path_for(live, repo=repo) == repo / ".daydream/deep/new.txt"
        assert session.live_path_for(repo / ".review-output.md", repo=repo) == session.review_output
        with pytest.raises(ArtifactVisibilityError, match="not owned"):
            session.durable_path_for(repo / "elsewhere", repo=repo)
        frozen = _freeze(session)
        with pytest.raises(ArtifactVisibilityError, match="no longer writable"):
            session.register_destination(repo.parent / "late.json")
        session.finalize(frozen, action="publish")
    published = {**PRIOR, ".daydream/deep/new.txt": b"new deep\n", ".review-output.md": b"new review\n"}
    assert {name: (repo / name).read_bytes() for name in published} == published
    assert read_trajectory(run_document_path(repo / ".daydream/runs/run-1"))["session_id"] == "run-1"


@pytest.mark.parametrize("ending", ["rollback", "body-failure"])
async def test_rollback_only_unparks_and_leaves_explicit_outputs_untouched(
    repo: Path, tmp_path: Path, ending: str,
) -> None:
    before = public_tree(repo)
    findings = tmp_path.parent / f"{tmp_path.name}-findings.json"
    findings.write_bytes(b"operator bytes\n")
    with pytest.raises(RuntimeError) if ending == "body-failure" else nullcontext():
        async with _session(repo) as session:
            session.register_destination(findings).write_path.parent.mkdir(parents=True)
            session.destinations[0].write_path.write_bytes(b"generated\n")
            (session.daydream_dir / "generated.txt").write_bytes(b"x")
            frozen = _freeze(session)
            if ending == "body-failure":
                raise RuntimeError("run failed")
            session.finalize(frozen, action="rollback")
    assert public_tree(repo) == before
    assert findings.read_bytes() == b"operator bytes\n"


async def test_crash_recovery_and_competing_tree_refusal(repo: Path) -> None:
    owner = resolve_private_workspace_owner(repo)
    before = public_tree(repo)
    park_public_roots(owner)  # a run that crashed while its tree was parked
    (repo / ".daydream").mkdir()
    (repo / ".daydream" / "competing.txt").write_bytes(b"user bytes\n")
    with pytest.raises(ArtifactVisibilityError, match=r"appeared while the earlier one was parked.*both are kept"):
        async with _session(repo, PrivateOnly()):
            pass
    assert (repo / ".daydream/competing.txt").read_bytes() == b"user bytes\n"
    shutil.rmtree(repo / ".daydream")
    async with _session(repo, PrivateOnly()):
        assert public_tree(repo) == before


async def test_publication_refuses_a_tree_that_appeared_while_parked(repo: Path) -> None:
    async with _session(repo) as session:
        frozen = _freeze(session)
        (repo / ".daydream").mkdir()
        with pytest.raises(ArtifactVisibilityError, match="appeared while"):
            session.finalize(frozen, action="publish")
        (repo / ".daydream").rmdir()  # still empty: nothing was published into it
    # Closing returns the parked tree once the competing one is gone.
    assert (repo / ".daydream/deep/prior.txt").read_bytes() == PRIOR[".daydream/deep/prior.txt"]


async def test_lock_names_its_holder_and_release_clears_it(repo: Path) -> None:
    lock = resolve_private_workspace_owner(repo).root / ".artifact.lock"
    async with _session(repo, PrivateOnly(), session_id="holder"):
        assert stat.S_IMODE(lock.stat().st_mode) == 0o600
        with pytest.raises(ArtifactVisibilityError,
                           match=rf"\(PID {os.getpid()}, run holder\); wait .*git worktree add"):
            async with _session(repo, PrivateOnly(), session_id="contender"):
                pass
    assert lock.read_bytes() == b""
    async with _session(repo, PrivateOnly(), session_id="next"):
        pass


@pytest.mark.parametrize(("unsafe", "message"), [
    (".review-output.md", "tracked artifact collision"), (".daydream", "symlinked component")])
async def test_open_refuses_tracked_or_linked_public_roots(
    git_repo: Path, tmp_path: Path, unsafe: str, message: str,
) -> None:
    if unsafe == ".review-output.md":
        (git_repo / unsafe).write_bytes(b"tracked\n")
        git(git_repo, "add", unsafe)
        commit(git_repo, "track review output")
    else:
        (git_repo / unsafe).symlink_to(tmp_path.parent, target_is_directory=True)
    before = tree_entries(git_repo, git_repo / unsafe)
    with pytest.raises(ArtifactVisibilityError, match=message):
        async with _session(git_repo):
            pass
    assert tree_entries(git_repo, git_repo / unsafe) == before


@pytest.mark.parametrize(("name", "message"), [
    ("linked/out.json", "symlinked component"), ("tracked.txt", "tracked artifact destination"),
    (".daydream/out.json", "overlaps protected"), ("private", "overlaps protected"), ("taken.json", "overlaps"),
])
async def test_register_refuses_unsafe_destinations(git_repo: Path, tmp_path: Path, name: str, message: str) -> None:
    (git_repo / "tracked.txt").write_bytes(b"tracked\n")
    git(git_repo, "add", "tracked.txt")
    commit(git_repo, "track a file")
    outside = tmp_path.parent / f"{tmp_path.name}-outputs"
    outside.mkdir()
    (outside / "linked").symlink_to(outside, target_is_directory=True)
    async with _session(git_repo, PublicCheckoutTarget(hide_during_run=False)) as session:
        session.register_destination(outside / "taken.json")
        requested = {"private": session.owner.root / "x.json", "tracked.txt": git_repo / "tracked.txt",
                     ".daydream/out.json": git_repo / ".daydream/out.json"}.get(name, outside / name)
        with pytest.raises(ArtifactVisibilityError, match=message):
            session.register_destination(requested)


async def test_hosted_output_dir_isolates_publication(repo: Path, tmp_path: Path) -> None:
    output = tmp_path.parent / f"{tmp_path.name}-hosted"
    before = public_tree(repo)
    async with _session(repo, HostedOutputDir(output)) as session:
        assert stat.S_IMODE(output.stat().st_mode) == 0o700
        report = session.register_destination(output / "review-output.md")
        report.write_path.parent.mkdir(parents=True)
        report.write_path.write_bytes(b"hosted report\n")
        route = session.register_trajectory_output(output / "run.json")
        assert (route.explicit, route.full.live, route.partial.write_path) == (True, True, route.partial.requested)
        live = evidence_document("run-1", session_id="run-1")
        session.write_trajectory_document(route, TrajectoryDocumentSnapshot("run-1", Path("run.json"), live), "partial")
        assert (route.partial.requested.read_bytes(), report.requested.exists()) == (live, False)
        session.review_output.write_bytes(b"private review\n")
        session.finalize(_freeze(session, route), action="publish")
    assert report.requested.read_bytes() == b"hosted report\n"
    assert public_tree(repo) == before
    with pytest.raises(ArtifactVisibilityError, match="initially absent"):
        async with _session(repo, HostedOutputDir(output), session_id="run-2"):
            pass


async def test_bundle_and_findings_publish_only_at_finalization(repo: Path, tmp_path: Path) -> None:
    dump, findings = tmp_path.parent / f"{tmp_path.name}-dump", tmp_path.parent / f"{tmp_path.name}-out/f.json"
    dump.mkdir()
    (dump / "unrelated.txt").write_bytes(b"keep\n")
    async with _session(repo, PublicCheckoutTarget(hide_during_run=False), bundle=DumpBundle(dump)) as session:
        assert (repo / ".review-output.md").exists()  # a model working elsewhere sees no reason to hide it
        route = session.register_destination(findings)
        route.write_path.parent.mkdir(parents=True)
        route.write_path.write_bytes(b"{}\n")
        frozen = _freeze(session)
        (session.bundle_stage(frozen) / "bundle.txt").write_bytes(b"x")
        assert not any(path.exists() for path in (findings, dump / "bundle.txt"))
        session.finalize(frozen, action="publish")
    assert findings.read_bytes() == b"{}\n"
    assert {path.name: path.read_bytes() for path in dump.iterdir()} == {"unrelated.txt": b"keep\n", "bundle.txt": b"x"}


async def test_freeze_checks_prefixes_in_place(repo: Path, capsys: pytest.CaptureFixture[str]) -> None:
    async with _session(repo, PrivateOnly()) as session:
        route = session.register_trajectory_output(None)
        root = _document(run_document_path(route.run_dir), "run-1", "run-1")
        child = _document(sibling_document_path(route.run_dir, "child.otlp.jsonl"), "child", "run-1")
        child.private_path.write_bytes(b"changed")
        frozen = session.freeze(_snapshot("run-1", root, child))
        assert frozen.trajectories is not None
        assert frozen.trajectories.documents == (root,)
        assert "child trajectory file is missing or changed" in capsys.readouterr().err
    async with _session(repo, PrivateOnly(), session_id="run-2") as session:
        route = session.register_trajectory_output(None)
        root = _document(run_document_path(route.run_dir), "run-2", "run-2")
        root.private_path.write_bytes(b"changed")
        with pytest.raises(ArtifactVisibilityError, match="run snapshot root"):
            session.freeze(_snapshot("run-2", root))


def test_code_workspace_reports_loss_and_replacement(git_repo: Path) -> None:
    code = CodeWorkspace(git_repo)
    with pytest.raises(ArtifactSourceUnavailableError):
        code.run(lambda: shutil.rmtree(git_repo))
    git_repo.mkdir()  # a checkout recreated in place cannot reuse the guarded inode
    with pytest.raises(ArtifactVisibilityError, match="replaced"):
        code.validate()


def test_retention_keeps_the_newest_runs_and_never_follows_links(tmp_path: Path) -> None:
    runs = tmp_path / "runs"
    for index, name in enumerate(("oldest", "older", "newest", "current")):
        (runs / name).mkdir(parents=True)
        os.utime(runs / name, ns=(index, index))
    outside = tmp_path / "outside"
    outside.mkdir()
    (runs / "linked").symlink_to(outside, target_is_directory=True)
    assert prune_runs(runs, current="current", retained=2) == 0
    assert sorted(path.name for path in runs.iterdir()) == ["current", "linked", "newest"]
    assert prune_runs(tmp_path / "absent" / "runs", current="current", retained=1) == 0


async def test_standalone_routing_is_explicit_and_refuses_an_active_session(
    tiny_diff_target: Path, monkeypatch: pytest.MonkeyPatch, make_config: Callable[..., RunConfig],
) -> None:
    repo, config = tiny_diff_target, make_config(tiny_diff_target)
    standalone = partial(run_artifacts._open_recorder, config=config, target_dir=repo, work=None,  # noqa: SLF001
                         flow_kind=DaydreamRunFlow.CUSTOM)
    with pytest.raises(ArtifactVisibilityError, match="allow_standalone=True"):
        standalone()
    async with standalone(allow_standalone=True) as recorder:
        await run_agent(ScriptedBackend(events=[ResultEvent(structured_output=None, continuation=None)]), repo,
                        "Record one standalone turn.", phase=DaydreamPhase.REVIEW)
    assert read_trajectory(recorder.path)["session_id"] == recorder.session_id
    backend = ScriptedBackend(events=[ResultEvent(structured_output=None, continuation=None)])
    monkeypatch.setattr(runner, "create_backend", lambda *_args, **_kwargs: backend)
    async with _session(repo, session_id="bound") as session:
        with pytest.raises(ArtifactVisibilityError, match="inside an active artifact session"):
            standalone(allow_standalone=True)
        work = WorkContext(repo=repo, source=repo, base_branch="main", base_sha=git(repo, "rev-parse", "main"),
                           head_branch="feature", head_sha=git(repo, "rev-parse", "HEAD"), is_ephemeral=False,
                           run_id="bound")
        with pytest.raises(ArtifactVisibilityError, match=r"standalone.*active artifact session"):
            await run_deep(config, work, allow_standalone=True)
        assert list(session.daydream_dir.iterdir()) == []
    assert backend.call_count == 0

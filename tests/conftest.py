from __future__ import annotations

import os
import re
import sys
import tempfile
from pathlib import Path
from typing import TYPE_CHECKING
from unittest.mock import AsyncMock

import pytest

from daydream.artifacts import storage as artifact_ownership
from daydream.evidence.recorder import ACTIVE_SIGNAL_RUNS, CURRENT_RECORDER
from daydream.fix.models import ExecutionKey, ResolvedCommand, TestPassed
from daydream.fix.testing import head_sha
from daydream.workspace import WorkContext
from tests.harness.fake_clock import FakeClock
from tests.harness.fake_gh import FakeGitHubClient, install_fake_gh, install_gh_guard
from tests.harness.git_helpers import bare_remote, commit, git, repo_with_main, seed_feature_branch, write_and_stage
from tests.harness.remote_ci import NoCIRemote
from tests.harness.specs import make_spec as _make_spec
from tests.harness.trajectory import make_recorder

if TYPE_CHECKING:
    from collections.abc import Callable, Iterator

    from _typeshed import FileDescriptorLike

    from daydream.evidence.recorder import EvidenceRecorder
    from daydream.fix.models import TestRecipe
    from daydream.run_spec import RunSpec
_GIT_ENV = re.compile(r"GIT_(DIR|INDEX_FILE|WORK_TREE|PREFIX|OBJECT_DIRECTORY|COMMON_DIR|NAMESPACE|"
                      r"CONFIG_(COUNT|KEY_\d+|VALUE_\d+))")
for _name in [name for name in os.environ if _GIT_ENV.fullmatch(name)]:
    os.environ.pop(_name)
os.environ.update(GIT_CONFIG_COUNT="3",GIT_CONFIG_KEY_0="commit.gpgsign",GIT_CONFIG_VALUE_0="false",GIT_CONFIG_KEY_1="core.excludesFile",
    GIT_CONFIG_VALUE_1="/dev/null",GIT_CONFIG_KEY_2="maintenance.auto",GIT_CONFIG_VALUE_2="false")
_HOST_ENV_PREFIXES = ("OTEL_", "LANGSMITH_", "HH_", "DAYDREAM_TRACE_", "_OTEL_", "DAYDREAM_SYSTEM1_")
_HOST_ENV = {"DAYDREAM_APP_ID", "DAYDREAM_APP_PRIVATE_KEY", "GH_TOKEN", "GITHUB_TOKEN", "GH_ENTERPRISE_TOKEN",
             "GITHUB_ENTERPRISE_TOKEN", "GH_HOST", "GH_REPO"}
def _fsync_without_durability(fd: FileDescriptorLike) -> None:
    os.fstat(fd if isinstance(fd, int) else fd.fileno())
os.fsync = _fsync_without_durability
@pytest.hookimpl(wrapper=True)
def pytest_sessionstart() -> Iterator[None]:
    yield
    for name, package in list(sys.modules.items()):
        loaded: object = package
        if loaded is None or not (name == "daydream" or name.startswith("daydream.")):
            continue
        for attr, value in list(vars(package).items()):
            child = f"{name}.{attr}"
            if getattr(value, "__name__", None) == child and sys.modules.get(child) is not value:
                delattr(package, attr)
_HELLO = ("def hello():\n    return 'world'\n", "def hello():\n    return 'universe'\n")
_APP = ('import React from "react"; export const App = () => <div>hello</div>;\n',
        'import React from "react"; export const App = () => <div>universe</div>;\n')
@pytest.fixture
def git_repo(tmp_path: Path) -> Path: return repo_with_main(tmp_path)
@pytest.fixture
def feature_branch_repo(tmp_path: Path) -> Path:
    seed_feature_branch(repo := tmp_path / "loop_project", base={"base.txt": "base\n", "main.py": _HELLO[0]},
                        feature={"main.py": _HELLO[1]})
    return repo
@pytest.fixture
def linked_worktree(tmp_path: Path) -> tuple[Path, Path]:
    main_repo = repo_with_main(tmp_path, name="main_repo")
    git(main_repo, "checkout", "-b", "feature")
    write_and_stage(main_repo, {f"services/taste/{name}.go": f"package taste\n\nfunc {name.title()}() {{}}\n"
                                for name in ("parser", "lexer", "token", "ast")})
    commit(main_repo, "add taste service")
    git(main_repo, "checkout", "main")
    git(main_repo, "worktree", "add", str(linked := tmp_path / "linked_worktree"), "feature")
    return main_repo, linked
@pytest.fixture
def repo_with_origin(tmp_path: Path, tmp_path_factory: pytest.TempPathFactory) -> Path:
    origin, repo = bare_remote(tmp_path_factory.mktemp("origin") / "remote.git"), repo_with_main(tmp_path)
    for args in (("remote", "add", "origin", str(origin)), ("push", "-u", "origin", "main"),
                 ("remote", "set-head", "origin", "main")):
        git(repo, *args)
    return repo
def _stack(repo: Path, *, readme: bool) -> Path:
    docs = ({"README.md": "# Project\n"}, {"README.md": "# Project\n\nUpdated.\n"}) if readme else ({}, {})
    seed_feature_branch(repo, base={"api.py": _HELLO[0], "App.tsx": _APP[0], **docs[0]},
                        feature={"api.py": _HELLO[1], "App.tsx": _APP[1], **docs[1]})
    return repo
@pytest.fixture
def multi_stack_target(tmp_path: Path) -> Path: return _stack(tmp_path / "multi_stack", readme=True)
@pytest.fixture
def tiny_diff_target(tmp_path: Path) -> Path: return _stack(tmp_path / "tiny_diff", readme=False)
@pytest.fixture
def make_work() -> Callable[..., WorkContext]:
    return lambda repo: WorkContext(repo=repo, source=repo, base_branch="main", base_sha="DEADBEEF",
                                    head_branch="feat/x", head_sha="CAFEBABE", run_id="20260101000000-deadbeef")
@pytest.fixture
def make_spec() -> Callable[..., RunSpec]: return _make_spec
@pytest.fixture
def install_backend(monkeypatch: pytest.MonkeyPatch) -> Callable[[object], object]:
    def _install(backend: object) -> object:
        monkeypatch.setattr("daydream.run_session.create_backend", lambda *_args, **_kwargs: backend)
        return backend
    return _install
@pytest.fixture
def mute_side_effects(monkeypatch: pytest.MonkeyPatch) -> Callable[..., None]:
    async def _passed(repo: Path, recipe: TestRecipe, *, session_id: str, tree_key: Callable[[], str]) -> TestPassed:
        key, command = tree_key(), recipe.command
        assert isinstance(command, ResolvedCommand)
        return TestPassed(key=ExecutionKey(session_id=session_id, argv=command.argv, package=recipe.package,
                                           tree_key=key, head_sha=head_sha(repo)), output_tree_key=key)
    def _mute(*, post: bool = True, heal: bool = True, commit: bool = True) -> None:
        if post:
            monkeypatch.setattr("daydream.review_publish.publish.publish_sealed_review", lambda *_a, **_k: None)
        if heal:
            monkeypatch.setattr("daydream.fix.heal.run_suite", _passed)
        if commit:
            monkeypatch.setattr("daydream.fix.finalize.commit_push", AsyncMock(return_value=None))
    return _mute
@pytest.fixture(autouse=True)
def _hermetic_environment(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Iterator[None]:
    for key in [k for k in os.environ if k.startswith(_HOST_ENV_PREFIXES) or k in _HOST_ENV]:
        monkeypatch.delenv(key)
    monkeypatch.setenv("GH_CONFIG_DIR", str(tmp_path / "gh-config"))
    guard = install_gh_guard(tmp_path.parent / f"{tmp_path.name}-gh-guard", monkeypatch)
    cfg = Path(tempfile.mkdtemp(prefix=f"{tmp_path.name}-claude-config-", dir=tmp_path.parent))
    (cfg / "plugins").mkdir()
    (cfg / "plugins" / "installed_plugins.json").write_text('{"plugins": {}}')
    monkeypatch.setenv("CLAUDE_CONFIG_DIR", str(cfg))
    CURRENT_RECORDER.set(None)
    ACTIVE_SIGNAL_RUNS.clear()
    yield
    CURRENT_RECORDER.set(None)
    ACTIVE_SIGNAL_RUNS.clear()
    guard.finish()
@pytest.fixture(autouse=True)
def dataset_store(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    destination = tmp_path.parent / f"{tmp_path.name}-dataset"
    monkeypatch.setattr("daydream.run_record.capture.default_store_path", lambda: destination)
    return destination
@pytest.fixture(autouse=True)
def workspaces_root(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    base = tmp_path.parent / f"{tmp_path.name}-artifact-private"
    monkeypatch.setattr(artifact_ownership, "_default_private_base", lambda: base)
    return base / "workspaces"
@pytest.fixture
def recorder(tmp_path: Path) -> EvidenceRecorder: return make_recorder(tmp_path)
@pytest.fixture
def fake_clock(monkeypatch: pytest.MonkeyPatch) -> FakeClock:
    return FakeClock(monotonic_value=100.0).install(monkeypatch)
@pytest.fixture
def fake_gh(monkeypatch: pytest.MonkeyPatch) -> FakeGitHubClient: return install_fake_gh(monkeypatch)
@pytest.fixture
def no_ci_remote(fake_gh: FakeGitHubClient, monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> Iterator[NoCIRemote]:
    harness = NoCIRemote(fake_gh, monkeypatch, tmp_path)
    yield harness
    harness.finish()

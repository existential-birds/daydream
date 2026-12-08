"""Shared pytest fixtures for the daydream test suite."""

from __future__ import annotations

import importlib
import os
import re
import sys
import tempfile
from pathlib import Path
from typing import TYPE_CHECKING

import pytest

from daydream.artifacts import workspace_owner as artifact_ownership
from daydream.evidence.documents import ACTIVE_SIGNAL_RUNS
from daydream.evidence.recorder import CURRENT_RECORDER
from daydream.fix.models import ExecutionKey, ResolvedCommand, TestPassed
from daydream.fix.testing import head_sha
from daydream.workspace import WorkContext
from tests.harness.fake_gh import FakeGh, install_fake_gh, install_gh_guard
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

# Hooks can export paths to the live repository, and host config (signing, global ignores,
# URL rewrites that snapshot capture refuses) must not reach temporary test repositories.
for _git_env_var in [name for name in os.environ if re.fullmatch(
        r"GIT_(DIR|INDEX_FILE|WORK_TREE|PREFIX|OBJECT_DIRECTORY|COMMON_DIR|NAMESPACE|CONFIG_(COUNT|KEY_\d+|VALUE_\d+))",
        name)]:
    os.environ.pop(_git_env_var)
os.environ.update({"GIT_CONFIG_COUNT": "2", "GIT_CONFIG_KEY_0": "commit.gpgsign", "GIT_CONFIG_VALUE_0": "false",
                   "GIT_CONFIG_KEY_1": "core.excludesFile", "GIT_CONFIG_VALUE_1": "/dev/null"})
_HOST_ENV_PREFIXES = ("OTEL_", "LANGSMITH_", "HH_", "DAYDREAM_TRACE_", "_OTEL_", "DAYDREAM_SYSTEM1_")
_HOST_ENV = {"DAYDREAM_APP_ID", "DAYDREAM_APP_PRIVATE_KEY", "GH_TOKEN", "GITHUB_TOKEN", "GH_ENTERPRISE_TOKEN",
             "GITHUB_ENTERPRISE_TOKEN", "GH_HOST", "GH_REPO"}


def _fsync_without_durability(fd: FileDescriptorLike) -> None:
    """Keep fsync's bad-descriptor failure; no test can observe power-loss durability (fault tests patch this)."""
    os.fstat(fd if isinstance(fd, int) else fd.fileno())


os.fsync = _fsync_without_durability


@pytest.hookimpl(wrapper=True)
def pytest_sessionstart() -> Iterator[None]:
    """Drop package attributes naming submodules that coverage imported and then unloaded.

    In an xdist worker a dotted ``--cov`` source reimports ``daydream`` after this conftest did, so a
    stale attribute would bind while ``patch()`` targets the reimported module."""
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
def git_repo(tmp_path: Path) -> Path:
    """A fresh repository with one initial commit on ``main``."""
    return repo_with_main(tmp_path)


@pytest.fixture
def feature_branch_repo(tmp_path: Path) -> Path:
    """Clean feature branch with a committed one-file Python diff and no review output file."""
    repo = tmp_path / "loop_project"
    seed_feature_branch(repo, base={"base.txt": "base\n", "main.py": _HELLO[0]}, feature={"main.py": _HELLO[1]})
    return repo


@pytest.fixture
def linked_worktree(tmp_path: Path) -> tuple[Path, Path]:
    """Main and linked feature worktrees sharing one Git directory; only the feature has services/taste.

    Re-rooting through Git topology would therefore resolve relative paths against the wrong tree."""
    main_repo = repo_with_main(tmp_path, name="main_repo")
    git(main_repo, "checkout", "-b", "feature")
    write_and_stage(main_repo, {f"services/taste/{name}.go": f"package taste\n\nfunc {name.title()}() {{}}\n"
                                for name in ("parser", "lexer", "token", "ast")})
    commit(main_repo, "add taste service")
    git(main_repo, "checkout", "main")
    linked = tmp_path / "linked_worktree"
    git(main_repo, "worktree", "add", str(linked), "feature")
    return main_repo, linked


@pytest.fixture
def repo_with_origin(tmp_path: Path, tmp_path_factory: pytest.TempPathFactory) -> Path:
    """A working repo pushed to a bare ``origin``, ready for push/fetch."""
    origin = bare_remote(tmp_path_factory.mktemp("origin") / "remote.git")
    repo = repo_with_main(tmp_path)
    git(repo, "remote", "add", "origin", str(origin))
    git(repo, "push", "-u", "origin", "main")
    git(repo, "remote", "set-head", "origin", "main")
    return repo


@pytest.fixture
def multi_stack_target(tmp_path: Path) -> Path:
    """Feature-branch diff with one Python, React, and Markdown file."""
    repo = tmp_path / "multi_stack"
    seed_feature_branch(repo, base={"api.py": _HELLO[0], "App.tsx": _APP[0], "README.md": "# Project\n"},
                        feature={"api.py": _HELLO[1], "App.tsx": _APP[1], "README.md": "# Project\n\nUpdated.\n"})
    return repo


@pytest.fixture
def tiny_diff_target(tmp_path: Path) -> Path:
    """Two-language diff of two small files."""
    repo = tmp_path / "tiny_diff"
    seed_feature_branch(repo, base={"api.py": _HELLO[0], "App.tsx": _APP[0]},
                        feature={"api.py": _HELLO[1], "App.tsx": _APP[1]})
    return repo


@pytest.fixture
def make_work() -> Callable[..., WorkContext]:
    """Build a synthetic WorkContext anchored at repo, with stable fake SHAs."""

    def _make(repo: Path, *, base_branch: str = "main", base_sha: str = "DEADBEEF", head_sha: str = "CAFEBABE",
              head_branch: str | None = "feat/x") -> WorkContext:
        return WorkContext(repo=repo, source=repo, base_branch=base_branch, base_sha=base_sha, head_branch=head_branch,
                           head_sha=head_sha, run_id="20260101000000-deadbeef")

    return _make


@pytest.fixture
def make_spec() -> Callable[..., RunSpec]:
    return _make_spec


@pytest.fixture
def install_backend(monkeypatch: pytest.MonkeyPatch) -> Callable[[object], object]:
    """Install and return a fake at the run_session.create_backend seam."""

    def _install(backend: object) -> object:
        monkeypatch.setattr("daydream.run_session.create_backend", lambda *_args, **_kwargs: backend)
        return backend

    return _install


@pytest.fixture
def silence_console(monkeypatch: pytest.MonkeyPatch) -> Callable[..., None]:
    """Silence a module's callable print_* helpers and console, preserving names passed in keep."""

    def _silence(module: str, *, keep: tuple[str, ...] = ()) -> None:
        mod = importlib.import_module(module)
        for name in dir(mod):
            if name.startswith("print_") and name not in keep and callable(getattr(mod, name, None)):
                monkeypatch.setattr(f"{module}.{name}", lambda *_a, **_kw: None)
        if "console" not in keep and hasattr(getattr(mod, "console", None), "print"):
            monkeypatch.setattr(f"{module}.console", type("C", (), {"print": lambda *_a, **_kw: None})())

    return _silence


@pytest.fixture
def mute_side_effects(monkeypatch: pytest.MonkeyPatch) -> Callable[..., None]:
    """Stub publication, healing and commit for flow tests; pass post/heal/commit=False for the one under test."""

    async def _no_post(*_args: object, **_kwargs: object) -> None:
        return None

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
            monkeypatch.setattr("daydream.fix.finalize.commit_push", _no_post)

    return _mute


@pytest.fixture(autouse=True)
def _hermetic_environment(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Iterator[None]:
    """Hide host GitHub, tracing and System 1 credentials, fail any unfaked ``gh``/GitHub call,
    give Claude a fresh empty plugin registry, and clear recorder state around each test."""
    for key in os.environ:
        if key.startswith(_HOST_ENV_PREFIXES) or key in _HOST_ENV:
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
    """Redirect only the home-store fallback to a sibling outside tmp_path repositories."""
    destination = tmp_path.parent / f"{tmp_path.name}-dataset"
    monkeypatch.setattr("daydream.run_record.capture.default_store_path", lambda: destination)
    return destination


@pytest.fixture(autouse=True)
def workspaces_root(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """Per-test private storage, a sibling of tmp_path outside source ownership, with real checks and IO."""
    base = tmp_path.parent / f"{tmp_path.name}-artifact-private"
    monkeypatch.setattr(artifact_ownership, "_default_private_base", lambda: base)
    return base / "workspaces"


@pytest.fixture
def recorder(tmp_path: Path) -> EvidenceRecorder:
    return make_recorder(tmp_path)


@pytest.fixture
def fake_gh(monkeypatch: pytest.MonkeyPatch) -> FakeGh:
    """Answer GitHub in process at the transport boundary; real Git still runs."""
    return install_fake_gh(monkeypatch)


@pytest.fixture
def no_ci_remote(fake_gh: FakeGh, monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> Iterator[NoCIRemote]:
    """A real bare transport behind a GitHub URL with external no-CI evidence."""
    harness = NoCIRemote(fake_gh, monkeypatch, tmp_path)
    yield harness
    harness.finish()

"""Shared pytest fixtures for the daydream test suite."""

from __future__ import annotations

import importlib
import os
import re
import sys
import tempfile
from io import StringIO
from pathlib import Path
from typing import TYPE_CHECKING, Literal, TypedDict, Unpack

import pytest
from rich.console import Console

import daydream.agent as agent_mod
from daydream.artifacts import workspace_owner as artifact_ownership
from daydream.evidence.documents import ACTIVE_SIGNAL_RUNS
from daydream.evidence.recorder import CURRENT_RECORDER
from daydream.fix.models import ExecutionKey, ResolvedCommand, TestPassed
from daydream.fix.testing import head_sha
from daydream.workspace import WorkContext
from tests.harness.fake_gh import FakeGh, install_fake_gh, install_gh_guard
from tests.harness.git_helpers import bare_remote, commit as _commit, git as _git, init_repo
from tests.harness.remote_ci import NoCIRemote
from tests.harness.specs import make_spec as _make_spec
from tests.harness.trajectory import make_recorder

if TYPE_CHECKING:
    from collections.abc import Callable, Iterator

    from _typeshed import FileDescriptorLike

    from daydream.evidence.recorder import EvidenceRecorder
    from daydream.fix.models import TestRecipe
    from daydream.run_spec import RunSpec

# Git hooks can export paths to the live repository. Clear them at collection
# so temporary-repo tests cannot mutate the user's worktree instead.
for _git_env_var in (
    "GIT_DIR", "GIT_INDEX_FILE", "GIT_WORK_TREE", "GIT_PREFIX", "GIT_OBJECT_DIRECTORY", "GIT_COMMON_DIR",
    "GIT_NAMESPACE",
):
    os.environ.pop(_git_env_var, None)

# Temporary test repositories must not inherit signing, global ignores, or
# host-injected config such as URL rewrites, which snapshot capture refuses.
# Replace environment config with scoped overrides for descendant Git processes.
for _git_env_var in [name for name in os.environ if re.fullmatch(r"GIT_CONFIG_(COUNT|KEY_\d+|VALUE_\d+)", name)]:
    os.environ.pop(_git_env_var)
os.environ.update({
    "GIT_CONFIG_COUNT": "2",
    "GIT_CONFIG_KEY_0": "commit.gpgsign", "GIT_CONFIG_VALUE_0": "false",
    "GIT_CONFIG_KEY_1": "core.excludesFile", "GIT_CONFIG_VALUE_1": "/dev/null",
})


def _fsync_without_durability(fd: FileDescriptorLike) -> None:
    """Keep fsync's bad-descriptor failure; no test can observe power-loss durability."""
    os.fstat(fd if isinstance(fd, int) else fd.fileno())


# Fsync is a large share of a real-path run. Fault tests patch over this seam.
os.fsync = _fsync_without_durability


@pytest.hookimpl(wrapper=True)
def pytest_sessionstart() -> Iterator[None]:
    """Drop package attributes naming submodules that coverage imported and then unloaded.

    A dotted ``--cov`` source makes coverage import its parent package and then remove it
    from ``sys.modules``. In an xdist worker coverage starts after this conftest imported
    ``daydream``, so the stale attribute would bind while ``patch()`` targets the reimported
    module. Without the attribute, later imports bind the live module."""
    yield
    for name, package in list(sys.modules.items()):
        loaded: object = package
        if loaded is None or not (name == "daydream" or name.startswith("daydream.")):
            continue
        for attr, value in list(vars(package).items()):
            child = f"{name}.{attr}"
            if getattr(value, "__name__", None) == child and sys.modules.get(child) is not value:
                delattr(package, attr)


def _make_repo_with_main(tmp_path: Path, name: str = "repo") -> Path:
    repo = tmp_path / name
    init_repo(repo)
    (repo / "base.txt").write_text("base\n")
    _git(repo, "add", "base.txt")
    _commit(repo, "initial")
    return repo


def _feature_repo(tmp_path: Path, name: str, initial: dict[str, str], changed: dict[str, str]) -> Path:
    """Commit initial files on main, then changed files on feature."""
    repo = tmp_path / name
    for path, content in initial.items():
        (repo / path).parent.mkdir(parents=True, exist_ok=True)
        (repo / path).write_text(content)
    init_repo(repo)
    _git(repo, "add", ".")
    _commit(repo, "init")
    _git(repo, "checkout", "-b", "feature")
    for path, content in changed.items():
        (repo / path).write_text(content)
    _git(repo, "add", ".")
    _commit(repo, "change")
    return repo


_HELLO = ("def hello():\n    return 'world'\n", "def hello():\n    return 'universe'\n")
_APP = ('import React from "react"; export const App = () => <div>hello</div>;\n',
        'import React from "react"; export const App = () => <div>universe</div>;\n')


@pytest.fixture
def git_repo(tmp_path: Path) -> Path:
    """Initialize a fresh git repo at tmp_path with one initial commit on `main`."""
    return _make_repo_with_main(tmp_path)


@pytest.fixture
def feature_branch_repo(tmp_path: Path) -> Path:
    """Clean feature branch with a committed Python diff and no review output file."""
    repo = _make_repo_with_main(tmp_path, name="loop_project")
    (repo / "main.py").write_text(_HELLO[0])
    _git(repo, "add", "main.py")
    _commit(repo, "add main.py")
    _git(repo, "checkout", "-b", "feature")
    (repo / "main.py").write_text(_HELLO[1])
    _git(repo, "add", "main.py")
    _commit(repo, "modify main.py")
    return repo


@pytest.fixture
def deep_target(tmp_path: Path) -> Path:
    """Single-file Python diff that exercises the deep-review skip tier."""
    return _feature_repo(tmp_path, "deep_repo", {"foo.py": "def foo():\n    return 1\n"},
                         {"foo.py": "def foo():\n    return 2\n"})


@pytest.fixture
def linked_worktree(tmp_path: Path) -> tuple[Path, Path]:
    """Return main and linked feature worktrees sharing one Git directory.

    Only the feature worktree contains services/taste. Re-rooting through Git
    topology would therefore resolve its relative paths against the wrong tree."""
    main_repo = _make_repo_with_main(tmp_path, name="main_repo")
    _git(main_repo, "checkout", "-b", "feature")
    taste = main_repo / "services" / "taste"
    taste.mkdir(parents=True, exist_ok=True)
    for name in ("parser.go", "lexer.go", "token.go", "ast.go"):
        (taste / name).write_text(f"package taste\n\n// {name}\nfunc {name[:-3].title()}() {{}}\n")
    _git(main_repo, "add", "services/taste")
    _commit(main_repo, "add taste service")
    # Return the main worktree to `main` so it does NOT contain services/taste/.
    _git(main_repo, "checkout", "main")
    linked = tmp_path / "linked_worktree"
    _git(main_repo, "worktree", "add", str(linked), "feature")
    return main_repo, linked


@pytest.fixture
def repo_with_origin(tmp_path: Path, tmp_path_factory: pytest.TempPathFactory) -> Path:
    """A working repo pushed to a bare `origin`, ready for push/fetch."""
    origin = bare_remote(tmp_path_factory.mktemp("origin") / "remote.git")
    repo = _make_repo_with_main(tmp_path)
    _git(repo, "remote", "add", "origin", str(origin))
    _git(repo, "push", "-u", "origin", "main")
    _git(repo, "remote", "set-head", "origin", "main")
    return repo


@pytest.fixture
def multi_stack_target(tmp_path: Path) -> Path:
    """Feature-branch diff with one Python, React, and Markdown file."""
    return _feature_repo(tmp_path, "multi_stack",
                         {"api.py": _HELLO[0], "App.tsx": _APP[0], "README.md": "# Project\n"},
                         {"api.py": _HELLO[1], "App.tsx": _APP[1], "README.md": "# Project\n\nUpdated.\n"})


@pytest.fixture
def tiny_diff_target(tmp_path: Path) -> Path:
    """Two-language diff of two small files."""
    return _feature_repo(tmp_path, "tiny_diff", {"api.py": _HELLO[0], "App.tsx": _APP[0]},
                         {"api.py": _HELLO[1], "App.tsx": _APP[1]})


@pytest.fixture
def make_work() -> Callable[..., WorkContext]:
    """Build a synthetic WorkContext anchored at repo, with stable fake SHAs."""

    def _make(repo: Path, *, base_branch: str = "main", base_sha: str = "DEADBEEF", head_sha: str = "CAFEBABE",
              head_branch: str | None = "feat/x", is_ephemeral: bool = False) -> WorkContext:
        return WorkContext(repo=repo, source=repo, base_branch=base_branch, base_sha=base_sha, head_branch=head_branch,
                           head_sha=head_sha, is_ephemeral=is_ephemeral, run_id="20260101000000-deadbeef")

    return _make


@pytest.fixture
def make_spec() -> Callable[..., RunSpec]:
    """Build an unattended RunSpec that never cleans up; fixing runs get a real passing test command."""
    return _make_spec


@pytest.fixture
def install_backend(monkeypatch: pytest.MonkeyPatch) -> Callable[[object], object]:
    """Install and return a fake at the run_session.create_backend seam."""

    def _install(backend: object) -> object:
        monkeypatch.setattr("daydream.run_session.create_backend", lambda *_args, **_kwargs: backend)
        return backend

    return _install


class _ConsoleOptions(TypedDict, total=False):
    force_terminal: bool
    no_color: bool
    width: int
    record: bool
    color_system: Literal["auto", "standard", "256", "truecolor", "windows"]


def capture_agent_console(monkeypatch: pytest.MonkeyPatch, **options: Unpack[_ConsoleOptions]) -> tuple[Console,
                                                                                                         StringIO]:
    """Point the shared agent console at a buffer for this test only.

    Modules bind ``daydream.agent.console`` when imported, so replacing the object would
    leave them holding a test's buffer; configure it in place."""
    output = StringIO()
    for name, value in vars(Console(file=output, **options)).items():
        monkeypatch.setattr(agent_mod.console, name, value)
    return agent_mod.console, output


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
    """Stub publication, healing, and commit phases for flow tests.

    All stubs default on. Set post=False, heal=False, or commit=False when that action is under
    test and install its recording fake explicitly. Publication is patched on
    daydream.review_publish.publish."""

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
def _isolate_github_app_env(monkeypatch: pytest.MonkeyPatch) -> None:
    """Remove real GitHub App credentials so tests cannot mint live tokens."""
    monkeypatch.delenv("DAYDREAM_APP_ID", raising=False)
    monkeypatch.delenv("DAYDREAM_APP_PRIVATE_KEY", raising=False)


@pytest.fixture(autouse=True)
def _isolate_github_cli(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Iterator[None]:
    """Hide host gh credentials and fail any test that reaches GitHub or ``gh`` with no fake."""
    for name in ("GH_TOKEN", "GITHUB_TOKEN", "GH_ENTERPRISE_TOKEN", "GITHUB_ENTERPRISE_TOKEN", "GH_HOST", "GH_REPO"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("GH_CONFIG_DIR", str(tmp_path / "gh-config"))
    guard = install_gh_guard(tmp_path.parent / f"{tmp_path.name}-gh-guard", monkeypatch)
    yield
    guard.finish()


@pytest.fixture(autouse=True)
def dataset_store(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """Redirect only the home-store fallback to a sibling outside tmp_path repositories."""
    destination = tmp_path.parent / f"{tmp_path.name}-dataset"
    monkeypatch.setattr("daydream.run_record.capture.default_store_path", lambda: destination)
    return destination


@pytest.fixture(autouse=True)
def _isolate_trace_environment(monkeypatch: pytest.MonkeyPatch) -> None:
    """Strip host tracing endpoints, credentials and System 1 settings for every test."""
    for key in os.environ:
        if key.startswith(("OTEL_", "LANGSMITH_", "HH_", "DAYDREAM_TRACE_", "_OTEL_", "DAYDREAM_SYSTEM1_")):
            monkeypatch.delenv(key)


@pytest.fixture(autouse=True)
def _hermetic_skill_availability(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Give native Claude clients a fresh private configuration with an empty registry."""
    cfg = Path(tempfile.mkdtemp(prefix=f"{tmp_path.name}-claude-config-", dir=tmp_path.parent))
    (cfg / "plugins").mkdir()
    (cfg / "plugins" / "installed_plugins.json").write_text('{"plugins": {}}')
    monkeypatch.setenv("CLAUDE_CONFIG_DIR", str(cfg))


@pytest.fixture(autouse=True)
def _reset_trajectory_recorder() -> Iterator[None]:
    """Clear recorder and signal-run state before and after each test."""
    CURRENT_RECORDER.set(None)
    ACTIVE_SIGNAL_RUNS.clear()
    yield
    CURRENT_RECORDER.set(None)
    ACTIVE_SIGNAL_RUNS.clear()


@pytest.fixture
def recorder(tmp_path: Path) -> EvidenceRecorder:
    return make_recorder(tmp_path)


@pytest.fixture(autouse=True)
def workspaces_root(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """Per-test private storage, a sibling of tmp_path outside source ownership, with real checks and IO."""
    base = tmp_path.parent / f"{tmp_path.name}-artifact-private"
    monkeypatch.setattr(artifact_ownership, "_default_private_base", lambda: base)
    return base / "workspaces"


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

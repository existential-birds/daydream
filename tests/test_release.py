"""Release publication at its CLI boundary: real Git repositories and remote, gh stubbed."""

from __future__ import annotations

import re
import runpy
import subprocess
from pathlib import Path
from typing import TYPE_CHECKING, Any

import pytest
import yaml

from tests.harness.git_helpers import bare_remote, git, workflow_triggers

if TYPE_CHECKING:
    from collections.abc import Callable

_ROOT = Path(__file__).resolve().parents[1]
_SCRIPT = _ROOT / "scripts" / "release.py"
_WORKFLOW = _ROOT / ".github" / "workflows" / "release.yml"
_PINNED_ACTION_RE = re.compile(r"^[A-Za-z0-9_.-]+/[A-Za-z0-9_./-]+@[0-9a-f]{40}$")
_NOTES = "### Fixed\n\n- A fixture fix (#2).\n"
type Calls = list[tuple[tuple[str, ...], str | None]]
type ReleaseResult = tuple[Calls, dict[str, str]]
type Release = Callable[..., ReleaseResult]
type Repos = tuple[Path, Path]
_VIEW = (("release", "view", "v0.2.0", "--json", "tagName"), None)
_CREATE = (("release", "create", "v0.2.0", "--verify-tag", "--title", "v0.2.0", "--notes-file", "-"), _NOTES)
_CHANGELOG = (f"# Changelog\n\n## [Unreleased]\n\n## [0.2.0] - 2026-11-23\n\n{_NOTES}\n"
              "## [0.1.0] - 2026-11-01\n\n### Added\n\n- The first release.\n")


def _commit(repo: Path, version: str, changelog: str = _CHANGELOG, declared: str | None = None) -> str:
    (repo / "daydream").mkdir(exist_ok=True)
    (repo / "pyproject.toml").write_text(f'[project]\nname = "daydream-review"\nversion = "{version}"\n')
    (repo / "daydream" / "__init__.py").write_text(f'"""Fixture."""\n\n__version__ = "{declared or version}"\n')
    (repo / "CHANGELOG.md").write_text(changelog)
    git(repo, "add", "pyproject.toml", "daydream/__init__.py", "CHANGELOG.md")
    git(repo, "commit", "--allow-empty", "-m", f"fixture {version}")
    git(repo, "push", "--quiet", "origin", "HEAD:main")
    return git(repo, "rev-parse", "HEAD")


@pytest.fixture
def repos(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Repos:
    origin, work = tmp_path / "origin.git", tmp_path / "work"
    bare_remote(origin)
    git(tmp_path, "clone", "--quiet", str(origin), str(work))
    for key, value in {"GIT_AUTHOR_NAME": "Fixture", "GIT_AUTHOR_EMAIL": "fixture@example.com",
                       "GIT_COMMITTER_NAME": "Release Bot", "GIT_COMMITTER_EMAIL": "bot@example.com",
                       "GIT_CONFIG_GLOBAL": "/dev/null", "GIT_CONFIG_NOSYSTEM": "1"}.items():
        monkeypatch.setenv(key, value)
    git(work, "tag", "--annotate", "v0.1.0", "--message", "Release v0.1.0", _commit(work, "0.1.0"))
    git(work, "push", "--quiet", "origin", "refs/tags/v0.1.0")
    monkeypatch.chdir(work)
    return origin, work


@pytest.fixture
def release(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Release:
    """Run the script with a stubbed gh and optional GITHUB_OUTPUT; return gh calls and parsed outputs."""
    output_file = tmp_path / "github-output"

    def run(*, published: bool = False, create_fails: bool = False, capture_output: bool = True) -> ReleaseResult:
        calls: Calls = []
        output_file.write_text("", encoding="utf-8")
        if capture_output:
            monkeypatch.setenv("GITHUB_OUTPUT", str(output_file))
        else:
            monkeypatch.delenv("GITHUB_OUTPUT", raising=False)

        def gh(*args: str, stdin: str | None = None) -> subprocess.CompletedProcess[str]:
            calls.append((args, stdin))
            failed = (args[1] == "view" and not published) or (args[1] == "create" and create_fails)
            return subprocess.CompletedProcess(["gh", *args], 1 if failed else 0, "", "HTTP 403" if failed else "")

        namespace: dict[str, Any] = runpy.run_path(str(_SCRIPT))
        monkeypatch.setitem(namespace["main"].__globals__, "gh", gh)
        namespace["main"]()
        lines = [line for line in output_file.read_text(encoding="utf-8").splitlines() if line]
        outputs = dict(line.split("=", 1) for line in lines)
        return calls, outputs

    return run


def _remote_tags(origin: Path) -> dict[str, str]:
    lines = git(origin, "for-each-ref", "refs/tags", "--format=%(refname:short) %(*objectname)").splitlines()
    return dict(line.split(" ") for line in lines)


def test_a_release_is_tagged_once_when_consistent_and_published_from_its_tagged_notes_until_released(
        repos: Repos, release: Release, tmp_path: Path) -> None:
    origin, work = repos
    output_file = tmp_path / "github-output"
    # An inconsistent release commit is refused before anything is tagged or written to GITHUB_OUTPUT.
    for changelog, declared, message in (
        (_CHANGELOG, "0.1.9", r'does not declare __version__ = "0.2.0"'),
        (_CHANGELOG.replace("## [0.2.0] - 2026-11-23", "## [0.2.0]"), None, r"no dated section '## \[0.2.0\]"),
        (_CHANGELOG.replace(_NOTES, "### Fixed\n"), None, "section 0.2.0 has no entries"),
    ):
        _commit(work, "0.2.0", changelog, declared)
        with pytest.raises(SystemExit, match=message):
            release()
        assert output_file.read_text(encoding="utf-8") == ""
        assert (list(_remote_tags(origin)), git(work, "tag", "--list", "v0.2.0")) == (["v0.1.0"], ""), message
    head = _commit(work, "0.2.0")
    with pytest.raises(SystemExit, match=r"gh release create v0\.2\.0 failed: HTTP 403"):
        release(create_fails=True)
    assert output_file.read_text(encoding="utf-8") == ""
    assert _remote_tags(origin)["v0.2.0"] == head
    assert git(origin, "for-each-ref", "refs/tags/v0.2.0",
                "--format=%(objecttype) %(contents:subject) %(taggername)") == "tag Release v0.2.0 Release Bot"
    # Retrying after tag creation reports created=false (tag already existed) on both publish and no-op paths.
    assert release() == ([_VIEW, _CREATE], {"tag": "v0.2.0", "created": "false"})
    assert release(published=True) == ([_VIEW], {"tag": "v0.2.0", "created": "false"})
    # A later merge (a dependency bump) keeps the version and rewrites its section; the tag and notes stay.
    _commit(work, "0.2.0", _CHANGELOG.replace(_NOTES, "### Fixed\n\n- Rewritten later.\n"))
    assert release() == ([_VIEW, _CREATE], {"tag": "v0.2.0", "created": "false"})
    assert release(published=True) == ([_VIEW], {"tag": "v0.2.0", "created": "false"})
    assert _remote_tags(origin)["v0.2.0"] == head
    # A clean new release sets created=true only on the run that created its tag, and works without GITHUB_OUTPUT.
    changelog_030 = _CHANGELOG.replace(
        "## [0.2.0] - 2026-11-23",
        "## [0.3.0] - 2026-11-24\n\n### Fixed\n\n- New.\n\n## [0.2.0] - 2026-11-23",
    )
    _commit(work, "0.3.0", changelog_030)
    assert release()[1] == {"tag": "v0.3.0", "created": "true"}
    assert release(published=True, capture_output=False)[1] == {}


def test_release_workflow_enforces_trusted_publishing_and_least_privilege() -> None:
    wf = yaml.safe_load(_WORKFLOW.read_text(encoding="utf-8"))
    triggers = workflow_triggers(wf)
    assert set(triggers) == {"push", "workflow_dispatch"}
    assert triggers["push"] == {"branches": ["main"], "paths": ["pyproject.toml"]}
    assert wf["permissions"] == {}
    jobs = wf["jobs"]
    assert {name: job["permissions"] for name, job in jobs.items()} == {
        "release": {"contents": "write"},
        "build": {"contents": "read"},
        "publish": {"id-token": "write"},
    }
    assert jobs["release"]["if"] == "github.ref == 'refs/heads/main'"
    build, publish = jobs["build"], jobs["publish"]
    assert (build["needs"], publish["needs"]) == ("release", "build")
    assert "always()" not in build["if"]
    assert all(part in build["if"] for part in (
        "github.ref == 'refs/heads/main'", "needs.release.outputs.created == 'true'",
        "github.event_name == 'workflow_dispatch'"))
    checkout = next(step for step in build["steps"] if "actions/checkout@" in step.get("uses", ""))
    setup_uv = next(step for step in build["steps"] if "astral-sh/setup-uv@" in step.get("uses", ""))
    assert checkout["with"] == {"ref": "refs/tags/${{ needs.release.outputs.tag }}", "persist-credentials": False}
    assert setup_uv["with"]["enable-cache"] is False
    assert publish["environment"] == {"name": "pypi", "url": "https://pypi.org/p/daydream-review"}
    assert not any("actions/checkout" in step.get("uses", "") for step in publish["steps"])
    pypi_step = next(step for step in publish["steps"] if "gh-action-pypi-publish@" in step.get("uses", ""))
    assert pypi_step["with"]["skip-existing"] is True
    assert pypi_step["with"].get("attestations") is not False
    for job in jobs.values():
        for step in job["steps"]:
            if uses := step.get("uses"):
                assert _PINNED_ACTION_RE.fullmatch(uses), uses

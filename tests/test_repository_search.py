from __future__ import annotations

import contextlib
import json
from typing import TYPE_CHECKING

import pytest

from daydream.commands.search import handle_search_command, search_repository
from daydream.repository_paths import is_test_path
from tests.harness.git_helpers import git

if TYPE_CHECKING:
    from pathlib import Path


def test_search_preserves_git_membership_and_rejects_bad_requests(
    git_repo: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str],
) -> None:
    contents = {
        "src/nested/main.py": b"x" * 500 + b"needle" + b"y" * 500 + b"\n",
        "src/untracked.py": b"needle" + b"y" * 500 + b"\n",
        ".rules/policy": b"x" * 500 + b"needle\n",
        "deps/tracked.py": b"needle tracked ignored\n",
        "deps/package/generated.py": b"\xff" * 500 + b"needle" + b"y" * 500 + b"\n",
        "services/api/src/[literal]\nfile.py": b"needle nested root\n",
    }
    (git_repo / ".gitignore").write_text("deps/\nbuild/\n")
    for name, content in contents.items():
        (git_repo / name).parent.mkdir(parents=True, exist_ok=True)
        (git_repo / name).write_bytes(content)
    git(git_repo, "add", "src/nested", ".rules", "services")
    git(git_repo, "add", "-f", "deps/tracked.py")
    roots = ["src", ".rules", "deps", "services/api/src"]
    normal = search_repository(git_repo, "needle", roots, expand=[], reason="")
    expected = set(contents) - {"deps/package/generated.py"}
    assert (set(normal["visited_files"]), {hit["path"] for hit in normal["matches"]},
            normal["incomplete"], normal["skipped_files"]) == (expected, expected, [], 0)
    monkeypatch.chdir(git_repo)
    assert handle_search_command(["needle", *roots, "--expand", "deps/package", "--reason", "trace generated use"]) == 0
    expanded = json.loads(capsys.readouterr().out)
    assert ({hit["path"] for hit in expanded["matches"]}, expanded["expansion"],
            all("needle" in hit["text"] and len(hit["text"].encode()) <= 240 for hit in expanded["matches"])) == (
        set(contents), {"paths": ["deps/package"], "reason": "trace generated use"}, True)
    assert {hit["path"]: (hit["line"], hit["text"].startswith("..."), hit["text"].endswith("..."))
            for hit in expanded["matches"]} == {
        "src/nested/main.py": (1, True, True), "src/untracked.py": (1, False, True),
        ".rules/policy": (1, True, False), "deps/package/generated.py": (1, True, True),
        "deps/tracked.py": (1, False, False), "services/api/src/[literal]\nfile.py": (1, False, False),
    }
    with pytest.raises(ValueError, match="requires a concrete"):
        search_repository(git_repo, "needle", roots, expand=["deps/package"], reason=" ")
    root = git_repo / "meta"
    root.mkdir()
    (root / "config").write_text("source\n")
    git(git_repo, "add", "meta/config")
    (root / "config").unlink()
    root.rmdir()
    root.symlink_to(git_repo / ".git", target_is_directory=True)
    result = search_repository(git_repo, "repositoryformatversion", ["."], expand=[], reason="")
    assert (result["matches"], result["skipped_files"] >= 1) == ([], True)
    (git_repo / "deps/pkg").mkdir(parents=True)
    sibling = git_repo.parent / "sibling"
    sibling.mkdir()
    (git_repo / "outward").symlink_to(sibling, target_is_directory=True)
    escaping = "outside the working tree or names Git metadata"
    cases = [
        *(([escape], escaping) for escape in ("../sibling", ".git", "outward")),
        *(([".", "--expand", escape, "--reason", "trace caller"], escaping) for escape in ("../sibling", ".git")),
        (["--expand", "deps/pkg", "--reason", "trace caller"], "the following arguments are required: roots"),
        (["deps/pkg", "--expand", "deps/pkg"], "--expand requires a concrete --reason"),
        (["deps/pkg", "--expand", "deps/pkg", "--reason", " "], "--expand requires a concrete --reason")]
    for args, error in cases:
        with contextlib.suppress(SystemExit):
            assert handle_search_command(["needle", *args]) == 2, args
        captured = capsys.readouterr()
        assert error in captured.err + captured.out, args


@pytest.mark.parametrize(("prefix", "needle", "suffix", "omissions"), [
    ("é".encode() * 250, "針🔍", "🙂".encode() * 250, (True, True)),
    (b"x" * 500, "n" * 234, b"y" * 500, (True, True)),
    (b"", "針" * 80, b"", (False, False)),
])
def test_search_cli_bounds_excerpts_around_the_hit(  # noqa: PLR0913, PLR0917 - one parametrized excerpt case
    git_repo: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str],
    prefix: bytes, needle: str, suffix: bytes, omissions: tuple[bool, bool],
) -> None:
    """A hit inside a minified expanded dependency stays visible in its bounded excerpt."""
    monkeypatch.chdir(git_repo)
    (git_repo / ".gitignore").write_text("deps/\n")
    generated = git_repo / "deps/pkg/generated.js"
    generated.parent.mkdir(parents=True)
    generated.write_bytes(prefix + needle.encode() + suffix + b"\n")
    assert handle_search_command([needle, ".", "--expand", "deps/pkg", "--reason", "inspect the caller"]) == 0
    (hit,) = json.loads(capsys.readouterr().out)["matches"]
    assert (hit["path"], hit["line"]) == ("deps/pkg/generated.js", 1)
    text = hit["text"]
    fits = len(needle.encode()) <= 240 - 3 * sum(omissions)
    assert needle in text if fits else (text[3:-3] and needle.startswith(text[3:-3]))
    assert len(text.encode("utf-8")) <= 240
    assert (text.startswith("..."), text.endswith("...")) == omissions
    if omissions == (True, True) and len(needle.encode()) < 234:
        before, after = text.split(needle)
        assert min(len(before), len(after)) > 3
    assert any(omissions) or text == needle


@pytest.mark.parametrize("limit", ["matches", "output", "bytes", "files"])
def test_search_reports_bounded_scope_instead_of_clean_absence(git_repo: Path, limit: str) -> None:
    root = git_repo / "src"
    root.mkdir()
    if limit == "matches":
        (root / "many.py").write_text("needle\n" * 150)
    elif limit == "output":
        (root / "wide.py").write_text(("needle" + "x" * 400 + "\n") * 90)
    elif limit == "bytes":
        (root / "large.py").write_bytes(b"x" * (1024 * 1024 + 2) + b"needle\n")
    else:
        for index in range(2001):
            (root / f"{index:04}.py").write_text("pass\n")
    result = search_repository(git_repo, "needle", ["src"], expand=[], reason="")
    assert (bool(result["incomplete"]), len(result["matches"]) <= 100, len(result["visited_files"]) <= 2000) == (
        True, True, True)
    assert (limit != "bytes" or result["matches"] == [], limit != "output" or len(result["matches"]) < 90) == (
        True, True)
def test_test_path_classification_uses_names_and_directories() -> None:
    paths = ("app/spec/user.py", "app/specs.py", "src/WidgetTest.java", "src/widgettest.java", "SRC/Tests/widget.java")
    assert tuple(map(is_test_path, paths)) == (True, False, True, False, True)

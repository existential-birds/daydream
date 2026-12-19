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
    contents = {".rules/policy": b"x" * 500 + b"needle\n", "deps/tracked.py": b"needle tracked\n",
                "deps/package/generated.py": b"\xff" * 500 + b"needle" + b"y" * 500 + b"\n"}
    (git_repo / ".gitignore").write_text("deps/\n")
    for name, content in contents.items():
        (git_repo / name).parent.mkdir(parents=True, exist_ok=True)
        (git_repo / name).write_bytes(content)
    git(git_repo, "add", ".rules")
    git(git_repo, "add", "-f", "deps/tracked.py")
    roots = [".rules", "deps"]
    normal = search_repository(git_repo, "needle", roots, expand=[], reason="")
    expected = {".rules/policy", "deps/tracked.py"}
    assert (set(normal["visited_files"]), {hit["path"] for hit in normal["matches"]},
            normal["incomplete"], normal["skipped_files"]) == (expected, expected, [], 0)
    monkeypatch.chdir(git_repo)
    assert handle_search_command(["needle", *roots, "--expand", "deps/package", "--reason", "trace generated use"]) == 0
    expanded = json.loads(capsys.readouterr().out)
    assert ({hit["path"] for hit in expanded["matches"]}, expanded["expansion"],
            all("needle" in hit["text"] and len(hit["text"].encode()) <= 240 for hit in expanded["matches"])) == (
        set(contents), {"paths": ["deps/package"], "reason": "trace generated use"}, True)
    with pytest.raises(ValueError, match="requires a concrete"):
        search_repository(git_repo, "needle", roots, expand=["deps/package"], reason=" ")
    root = git_repo / "src"
    root.mkdir()
    (root / "config").write_text("source\n")
    git(git_repo, "add", "src/config")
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

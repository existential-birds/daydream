"""Smart-quote scrubbing of fix-owned hunks against real Git attribution."""

from __future__ import annotations

import os
from typing import TYPE_CHECKING

import pytest

from daydream.generated_files import scrub_smart_quotes_changed_files
from daydream.git.models import GitError
from daydream.git.repo import GitRepo
from tests.harness.git_helpers import git, init_repo

if TYPE_CHECKING:
    from collections.abc import Callable
    from pathlib import Path

LQ, RQ, LS, RS = "\u201c", "\u201d", "\u2018", "\u2019"


def _baseline_repo(tmp_path: Path, files: dict[str, str | bytes], *, symlinks: dict[str, str] | None = None) -> Path:
    repo = tmp_path / "repo"
    init_repo(repo)
    for name, content in files.items():
        (repo / name).write_bytes(content if isinstance(content, bytes) else content.encode())
    for name, target in (symlinks or {}).items():
        (repo / name).symlink_to(target)
    git(repo, "add", ".")
    git(repo, "commit", "-m", "baseline")
    return repo


def test_scrub_driver_never_rewrites_baseline_smart_quotes_in_literals(tmp_path: Path) -> None:
    """A real mixed fix batch attributes both hunks and preserves every unowned byte."""
    name = "naïve ve.go"
    padding = "// stable padding\n" * 20
    baseline = f"package main\nconst s = 'it{RS}s'\n" + padding + "// end\n"
    repo = _baseline_repo(tmp_path, {name: baseline, "keep.py": "x = 1\n",
        "models_generated.go": f"// generated {RQ}\n", "blob.bin": b"\x00\x01", "real.go": "// baseline\n"},
        symlinks={"link.go": "real.go"})
    git(repo, "config", "core.quotepath", "true")
    git(repo, "config", "diff.noprefix", "true")
    git(repo, "config", "diff.external", "echo")  # Attribution must ignore external diff drivers.
    source = repo / name
    source.write_text(f"package main\nconst s = 'it{RS}s'\n// {LQ}added{RQ} {LS}single{RS}\n" + padding
                      + f"+ b/not-a-header\n// {LQ}tail{RQ}\n// end\n", encoding="utf-8")
    (repo / "new.go").write_text(f"// {LQ}new{RQ} {LS}single{RS}\n", encoding="utf-8")
    (repo / "keep.py").write_text("x = 1\nprint('ascii')\n", encoding="utf-8")
    (repo / "outside.go").write_text(f"// {LQ}operator{RQ}\n", encoding="utf-8")
    (repo / "blob.bin").write_bytes(b"\x00\x02")
    (repo / "real.go").write_text(f"// baseline\n// added {LQ}quote{RQ}\n", encoding="utf-8")
    scrubbed = scrub_smart_quotes_changed_files(
        repo, [name, "new.go", "keep.py", "models_generated.go", "blob.bin", "gone.go", "link.go"], pre_fix_ref="HEAD",
    )
    assert scrubbed == [name, "new.go", "link.go"]
    assert source.read_text(encoding="utf-8") == (
        f"package main\nconst s = 'it{RS}s'\n// \"added\" 'single'\n" + padding
        + "+ b/not-a-header\n// \"tail\"\n// end\n")
    assert {name: (repo / name).read_text() for name in ("new.go", "keep.py", "models_generated.go", "outside.go",
                                                           "real.go")} == {
        "new.go": "// \"new\" 'single'\n", "keep.py": "x = 1\nprint('ascii')\n",
        "models_generated.go": f"// generated {RQ}\n", "outside.go": f"// {LQ}operator{RQ}\n",
        "real.go": '// baseline\n// added "quote"\n'}
    assert (repo / "blob.bin").read_bytes() == b"\x00\x02"
    assert not (repo / "gone.go").exists()
    assert (repo / "link.go").is_symlink()  # A rewrite through a symlink keeps the link.


def test_scrub_driver_fails_safe_on_write_and_attribution_errors(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A failed atomic write leaves the original intact; unattributable diffs raise GitError for the caller's
    fail-open guard, including undecodable attribution."""
    repo = _baseline_repo(tmp_path / "write", {"README": "x\n"})
    (repo / "main.go").write_text(f"// not {RQ}\n", encoding="utf-8")

    def fail(error: Exception) -> Callable[..., None]:
        def raise_(*_args: object, **_kwargs: object) -> None:
            raise error
        return raise_

    with monkeypatch.context() as failing:
        failing.setattr(os, "replace", fail(OSError("No space left on device")))
        assert scrub_smart_quotes_changed_files(repo, ["main.go"], pre_fix_ref="HEAD") == []
    assert (repo / "main.go").read_text(encoding="utf-8") == f"// not {RQ}\n"
    with monkeypatch.context() as failing:
        failing.setattr(GitRepo, "diff", fail(GitError("git diff failed")))
        with pytest.raises(GitError):
            scrub_smart_quotes_changed_files(repo, ["main.go"], pre_fix_ref="HEAD")
    repo = _baseline_repo(tmp_path / "latin", {"latin.go": b"// caf\xe9\n"})
    (repo / "latin.go").write_bytes(b"// caf\xe9\n// \xe2\x80\x9cadded\xe2\x80\x9d\n")
    with pytest.raises(GitError):
        scrub_smart_quotes_changed_files(repo, ["latin.go"], pre_fix_ref="HEAD")

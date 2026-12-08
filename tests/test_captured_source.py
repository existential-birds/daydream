"""Real Git/filesystem proofs at the accepted-source owner.

Snapshot tests cover copy independence and index preservation. These cases add
net source identity, stable acceptance and later integrity, which a copy alone
cannot establish; source consumers exercise dispatch and coverage separately.
"""

from __future__ import annotations

import os
import shutil
from typing import TYPE_CHECKING

import pytest

from daydream.git.models import (
    FrozenSourceRejected,
    GitError,
    PathAbsentError,
    SnapshotPreparationError,
    TooLargeSource,
    blob_bytes,
)
from daydream.git.repo import GitRepo
from daydream.git.snapshot import capture_source
from daydream.git.worktree_state import writable_copy
from tests.harness.git_helpers import commit, git, init_repo, write_and_stage

if TYPE_CHECKING:
    import subprocess
    from pathlib import Path


@pytest.fixture
def source(tmp_path: Path) -> tuple[Path, str, str]:
    repo = tmp_path / "source"
    init_repo(repo)
    write_and_stage(repo, "subject.py", "value = 0\n")
    write_and_stage(repo, "helper.py", "helper = 0\n")
    write_and_stage(repo, "unchanged/helper.py", "support = 0\n")
    write_and_stage(repo, ".gitignore", "ignored/\n")
    base = commit(repo, "base")
    write_and_stage(repo, "subject.py", "value = 1\n")
    head = commit(repo, "feature")
    return repo, base, head


def test_capture_uses_working_bytes_of_a_staged_addition(source: tuple[Path, str, str], tmp_path: Path) -> None:
    """A staged added file is captured from its working bytes and has no old side."""
    repo, base, head = source
    write_and_stage(repo, "added.py", b"value = 2\n")
    write_and_stage(repo, "oversized.bin", bytes(8 * 1024 * 1024 + 1))
    captured = capture_source(repo, tmp_path / "captured", base_sha=base, head_sha=head, local=True)
    assert "added.py" in captured.files
    # A changed file over the retrieval limit is classified by size, never read back whole.
    oversized = captured.read("new", "oversized.bin")
    assert isinstance(oversized, TooLargeSource)
    assert oversized.size == 8 * 1024 * 1024 + 1
    with pytest.raises(FrozenSourceRejected, match="bounded retrieval limit"):
        blob_bytes(oversized)
    assert "+value = 2\n" in captured.diff
    with pytest.raises(PathAbsentError):
        blob_bytes(captured.read("old", "added.py"))
    assert blob_bytes(captured.read("new", "added.py"))[1] == b"value = 2\n"
    assert (captured.root / "added.py").read_bytes() == b"value = 2\n"


def test_capture_of_a_shallow_clone_stays_copyable(source: tuple[Path, str, str], tmp_path: Path) -> None:
    """Shallow history ends at a boundary; the capture keeps it, so writable copies still clone."""
    origin, _, head = source
    write_and_stage(origin, "subject.py", "value = 2\n")
    latest = commit(origin, "latest")
    shallow = tmp_path / "shallow"
    git(tmp_path, "clone", "--quiet", "--depth=2", origin.as_uri(), str(shallow))
    assert git(shallow, "rev-parse", "--is-shallow-repository") == "true"
    captured = capture_source(shallow, tmp_path / "captured", base_sha=head, head_sha=latest, local=True)
    copy = writable_copy(captured.root, tmp_path / "copy", include_untracked=True)
    assert (copy.repo / "subject.py").read_text() == "value = 2\n"


@pytest.mark.parametrize("persistent", [False, True])
def test_capture_retries_working_tree_instability(
    source: tuple[Path, str, str], tmp_path: Path, monkeypatch: pytest.MonkeyPatch, *, persistent: bool,
) -> None:
    """A write during capture retries finitely and never accepts torn source."""
    repo, base, head = source
    destination = tmp_path / "captured"
    original = GitRepo.run
    writes = 0

    def changing_run(self: GitRepo, *args: str, input: bytes | None = None,
                     timeout: float | None = 30, retries: int = 0, check: str | None = None,
                     ) -> subprocess.CompletedProcess[bytes]:
        nonlocal writes
        result = original(self, *args, input=input, timeout=timeout, retries=retries, check=check)
        if args[0] == "hash-object" and args[-1] == str(repo / "subject.py") and (persistent or writes == 0):
            writes += 1
            (repo / "subject.py").write_bytes(f"value = {writes + 10}\n".encode())
        return result

    monkeypatch.setattr(GitRepo, "run", changing_run)
    if persistent:
        with pytest.raises(SnapshotPreparationError, match="stop concurrent writers and rerun"):
            capture_source(repo, destination, base_sha=base, head_sha=head, local=True)
        assert writes == 3
        assert not destination.exists()
    else:
        captured = capture_source(repo, destination, base_sha=base, head_sha=head, local=True)
        assert writes == 1
        assert blob_bytes(captured.read("new", "subject.py"))[1] == b"value = 11\n"


@pytest.mark.parametrize("corruption", ["missing", "population-gitignore", "metadata", "skip"])
def test_capture_integrity_never_falls_back_to_original(
    source: tuple[Path, str, str], tmp_path: Path, corruption: str,
) -> None:
    """Required damaged capture evidence stays a failure even while original bytes remain available."""
    repo, base, head = source
    captured = capture_source(repo, tmp_path / "captured", base_sha=base, head_sha=head, local=True,
                              exclude=["unchanged"])
    captured.validate()  # A preceding success must never authorize later corruption.
    if corruption == "missing":
        (captured.root / "subject.py").unlink()
    elif corruption == "population-gitignore":
        (captured.root / "generated").mkdir()
        (captured.root / "generated/.gitignore").write_text("*\n")
        (captured.root / "generated/injected.py").write_text("tampered")
    elif corruption == "metadata":
        (captured.root / ".git/HEAD").write_text(base + "\n")
    else:
        git(captured.root, "update-index", "--skip-worktree", "subject.py")
        (captured.root / "subject.py").write_text("tampered")
    with pytest.raises(GitError) as failure:
        captured.validate()
    if corruption == "population-gitignore":
        assert "generated/.gitignore" in str(failure.value)
    assert (repo / "subject.py").read_bytes() == b"value = 1\n"


def test_capture_integrity_rejects_tampered_content_until_restored(
    source: tuple[Path, str, str], tmp_path: Path,
) -> None:
    """Tampered subject bytes, a same-length support rewrite with its mtime restored (defeating
    stat-only checks), and an injected file each fail validation; restoring the bytes revalidates."""
    repo, base, head = source
    captured = capture_source(repo, tmp_path / "captured", base_sha=base, head_sha=head, local=True,
                              exclude=["unchanged"])
    captured.validate()
    subject, helper = captured.root / "subject.py", captured.root / "unchanged/helper.py"
    injected = captured.root / "injected.py"

    def restore_bytes(path: Path, original: bytes, info: os.stat_result) -> None:
        path.write_bytes(original)
        os.utime(path, ns=(info.st_atime_ns, info.st_mtime_ns))

    for name in ("bytes", "support-bytes", "population"):
        saved: tuple[Path, bytes, os.stat_result] | None = None
        if name == "population":
            injected.write_text("tampered")
        else:
            target = subject if name == "bytes" else helper
            original, info = target.read_bytes(), target.stat()
            saved = (target, original, info)
            restore_bytes(target, b"value = 9\n" if name == "bytes" else b"support = 9\n", info)
        with pytest.raises(GitError) as failure:
            captured.validate()
        if name == "population":
            assert "injected.py" in str(failure.value), name
            injected.unlink()
        else:
            assert saved is not None
            restore_bytes(*saved)
        captured.validate()
    assert (repo / "subject.py").read_bytes() == b"value = 1\n"


def _seed_gitlinks(repo: Path, tmp_path: Path) -> tuple[str, str, str, str]:
    """A checked-out submodule, an uninitialized gitlink and outward symlinks; returns base, head and module commits."""
    module_origin = tmp_path / "module-origin"
    init_repo(module_origin)
    write_and_stage(module_origin, "secret.py", "nested = 0\n")
    module_base = commit(module_origin, "module base")
    write_and_stage(module_origin, "secret.py", "nested = 1\n")
    module_head = commit(module_origin, "module feature")
    git(repo, "-c", "protocol.file.allow=always", "submodule", "add", "--", str(module_origin), "module")
    git(repo / "module", "checkout", "--detach", module_base)
    git(repo, "add", "module")
    write_and_stage(repo, ".gitignore", "ignored/\nlinked.py\n")
    base = commit(repo, "gitlink base")
    write_and_stage(repo, "subject.py", "value = 2\n")
    head = commit(repo, "feature after gitlink base")
    (repo / "linked.py").symlink_to(tmp_path / "private.py")
    (tmp_path / "private.py").write_text("outside")
    (repo / ".daydream").symlink_to(tmp_path / "private.py")
    git(repo, "add", "--force", "linked.py")
    git(repo, "update-index", "--add", "--cacheinfo", f"160000,{module_base},uninitialized")
    (repo / "uninitialized").mkdir()
    (repo / "uninitialized/secret.py").write_text("uninitialized nested bytes")
    return base, head, module_base, module_head


def _source_state(repo: Path, *nested: str) -> tuple[object, ...]:
    """HEAD, refs, index and nested checkout state a capture must never change."""
    return tuple((git(root, "rev-parse", "HEAD"), git(root, "show-ref"), (repo / index).read_bytes())
                 for root, index in ((repo, ".git/index"), *((repo / name, f".git/modules/{name}/index")
                                                             for name in nested)))


def test_capture_preserves_metadata_without_native_symlink_or_gitlink_expansion(
    source: tuple[Path, str, str], tmp_path: Path,
) -> None:
    """Working gitlink HEAD, unlike its index entry, binds metadata without exposing nested contents."""
    repo = source[0]
    base, head, module_base, module_head = _seed_gitlinks(repo, tmp_path)
    unchanged = capture_source(repo, tmp_path / "unchanged", base_sha=base, head_sha=head, local=True)
    assert set(unchanged.files) == {"linked.py", "subject.py", "uninitialized"}
    git(repo / "module", "checkout", "--detach", module_head)
    (repo / "module/secret.py").write_text("dirty nested bytes")
    before = _source_state(repo, "module")
    captured = capture_source(repo, tmp_path / "captured", base_sha=base, head_sha=head, local=True)
    assert set(captured.files) == {"linked.py", "module", "subject.py", "uninitialized"}
    assert f"-Subproject commit {module_base}\n+Subproject commit {module_head}\n" in captured.diff
    assert captured.source_id != unchanged.source_id
    assert not any((captured.root / path).exists() for path in (".daydream", "linked.py", "module", "uninitialized"))
    assert "120000" in git(captured.root, "ls-tree", "HEAD", "linked.py")
    assert f"160000 commit {module_head}" in git(captured.root, "ls-tree", "HEAD", "module")
    assert f"160000 commit {module_base}" in git(captured.root, "ls-tree", "HEAD", "uninitialized")
    for side, path in (*(("new", path) for path in ("linked.py", "module", "uninitialized", "../private.py")),
                       ("old", "module")):
        with pytest.raises(FrozenSourceRejected):
            blob_bytes(captured.read(side, path))
    captured.validate()
    (captured.root / "linked.py").mkdir()  # Ignore rules cannot hide files beneath accepted metadata paths.
    (captured.root / "linked.py/injected.py").write_text("shadow")
    with pytest.raises(GitError):
        captured.validate()
    shutil.rmtree(captured.root / "linked.py")
    (captured.root / "linked.py").write_text("shadow")  # Nor the accepted metadata path itself.
    with pytest.raises(GitError):
        captured.validate()
    assert _source_state(repo, "module") == before
    assert (repo / "module/secret.py").read_text() == "dirty nested bytes"
    assert (repo / "uninitialized/secret.py").read_text() == "uninitialized nested bytes"
    (repo / ".daydream").unlink()
    (repo / ".daydream").symlink_to(tmp_path / "different-private-target")
    repeated = capture_source(repo, tmp_path / "repeated", base_sha=base, head_sha=head, local=True)
    assert repeated.source_id == captured.source_id


@pytest.mark.parametrize("state", ["noncone", "deleted"])
def test_local_capture_requires_materialized_skip_worktree_contents(
    source: tuple[Path, str, str], tmp_path: Path, state: str,
) -> None:
    """Sparse omission must fail preparation without erasing real working edits or deletions."""
    repo, _, _ = source
    (repo / "visible").mkdir()
    (repo / "support").mkdir()
    git(repo, "mv", "subject.py", "visible/subject.py")
    git(repo, "mv", "helper.py", "support/helper.py")
    base = commit(repo, "organized source")
    write_and_stage(repo, "visible/subject.py", "value = 2\n")
    head = commit(repo, "feature")
    if state == "noncone":
        git(repo, "sparse-checkout", "set", "--no-cone", "/visible/", "/.gitignore")
    else:
        (repo / "support/helper.py").unlink()
    flags = git(repo, "ls-files", "-t", "--", "support/helper.py")
    assert flags == ("H" if state == "deleted" else "S") + " support/helper.py"
    before = _source_state(repo)
    destination = tmp_path / "captured"
    if state == "noncone":
        with pytest.raises(SnapshotPreparationError, match=r"skip-worktree.*materialize.*rerun"):
            capture_source(repo, destination, base_sha=base, head_sha=head, local=True)
        assert not destination.exists()
    else:
        captured = capture_source(repo, destination, base_sha=base, head_sha=head, local=True)
        assert set(captured.files) == {"visible/subject.py", "support/helper.py"}
        with pytest.raises(PathAbsentError):
            blob_bytes(captured.read("new", "support/helper.py"))
        assert "deleted file mode" in captured.diff
        captured.validate()
    assert _source_state(repo) == before
    assert (repo / "visible/subject.py").read_bytes() == b"value = 2\n"
    assert not (repo / "support/helper.py").exists()


def test_capture_allows_native_index_stat_refresh(source: tuple[Path, str, str], tmp_path: Path) -> None:
    """Allowed native Git inspection may refresh index stat/cache bytes without changing source."""
    repo, base, head = source
    before = _source_state(repo)
    captured = capture_source(repo, tmp_path / "captured", base_sha=base, head_sha=head, local=True)
    inventory = git(captured.root, "ls-files", "-t", "-v", "--stage", "-z")
    assert git(captured.root, "status", "--porcelain", env={"GIT_OPTIONAL_LOCKS": "1"}) == ""
    assert git(captured.root, "ls-files", "-t", "-v", "--stage", "-z") == inventory
    assert blob_bytes(captured.read("new", "subject.py"))[1] == b"value = 1\n"
    captured.validate()
    assert _source_state(repo) == before
    assert (repo / "subject.py").read_bytes() == b"value = 1\n"

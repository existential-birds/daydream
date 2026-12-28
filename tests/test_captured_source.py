"""Real Git/filesystem proofs at the accepted-source owner."""

from __future__ import annotations

import hashlib
import io
import os
import selectors
import shutil
import subprocess
from dataclasses import replace
from pathlib import Path
from typing import TYPE_CHECKING

import pytest

from daydream.git import blob_reader
from daydream.git.blob_reader import close_reader, reader_for
from daydream.git.models import (
    BinarySource,
    FrozenSourceRejected,
    GitError,
    GitTimeoutError,
    MissingSource,
    PathAbsentError,
    SnapshotPreparationError,
    SourceTooLargeError,
    TextSource,
    TooLargeSource,
    blob_bytes,
)
from daydream.git.repo import GitRepo
from daydream.git.snapshot import (
    capture_source,
    inert_env,
    prepare_immutable_source,
    read_blob,
    validate_prepared_immutable_source,
)
from daydream.git.worktree_state import writable_copy
from daydream.review_result import ImmutableReviewInput
from tests.harness.git_helpers import commit, git, init_repo, write_and_stage

if TYPE_CHECKING:
    from daydream.git.snapshot import IsolatedRepo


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


def test_capture_uses_working_bytes_of_a_staged_addition(
    source: tuple[Path, str, str], tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A staged added file is captured from its working bytes and has no old side, in a repository of any size."""
    repo, base, head = source
    # The hosted input's bounds never refuse a repository the user already has on disk.
    for bound, value in (("_MAX_FILES", 1), ("_MAX_OBJECT_BYTES", 1), ("_MAX_SOURCE_BYTES", 8 * 1024 * 1024)):
        monkeypatch.setattr(f"daydream.git.snapshot.{bound}", value)
    write_and_stage(repo, "added.py", b"value = 2\n")
    awkward = 'quo"te\\back\nline\r'
    write_and_stage(repo, awkward, b"named = 1\n")
    write_and_stage(repo, "oversized.bin", bytes(8 * 1024 * 1024 + 1))
    captured = capture_source(repo, tmp_path / "captured", base_sha=base, head_sha=head, local=True)
    # A changed file over the retrieval limit is classified by size, never read back whole.
    oversized = captured.read("new", "oversized.bin")
    assert (isinstance(oversized, TooLargeSource) and oversized.size) == 8 * 1024 * 1024 + 1
    with pytest.raises(FrozenSourceRejected, match="bounded retrieval limit"):
        blob_bytes(oversized)
    with pytest.raises(PathAbsentError):
        blob_bytes(captured.read("old", "added.py"))
    assert (captured.root / awkward).read_bytes() == b"named = 1\n"
    committed = commit(repo, "oversized")
    assert set(capture_source(repo, tmp_path / "committed", base_sha=base, head_sha=committed, local=False).files) == {
        "subject.py", "added.py", "oversized.bin", awkward}
    monkeypatch.setattr("daydream.git.snapshot._MAX_SOURCE_BYTES", 1)  # The diff alone stays bounded.
    with pytest.raises(SourceTooLargeError, match="review diff unavailable: output exceeds"):
        capture_source(repo, tmp_path / "oversized", base_sha=base, head_sha=committed, local=False)
    assert ("added.py" in captured.files, "+value = 2\n" in captured.diff, (captured.root / "added.py").read_bytes(),
            blob_bytes(captured.read("new", "added.py"))[1]) == (True, True, b"value = 2\n", b"value = 2\n")


def test_bounded_git_output_is_stopped_while_it_is_produced(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Git that would never exit is stopped at the output limit, the timeout or an interrupt; other failures say why."""
    shim = tmp_path / "bin/git"
    shim.parent.mkdir()
    shim.write_text("#!/bin/sh\ncase $1 in\n  full) exec head -c 1024 /dev/zero ;;\n"
                    "  excess) head -c 1025 /dev/zero; exec tail -f /dev/null ;;\n"
                    "  shared) head -c 600 /dev/zero; head -c 600 /dev/zero >&2; exec tail -f /dev/null ;;\n"
                    "  trickle) while :; do echo; sleep 0.02; done ;;\n"
                    "  noisy) exec yes >&2 ;;\n  silent) exec tail -f /dev/null ;;\n"
                    "  closed) exec sleep 3600 >&- 2>&- ;;\nesac\necho 'fatal: broken' >&2\nexit 128\n")
    shim.chmod(0o755)
    repo = GitRepo(tmp_path, {"PATH": f"{shim.parent}{os.pathsep}{os.environ['PATH']}"})
    assert repo.run_bounded("full", limit=1024, check="output unavailable") == bytes(1024)
    absent = GitRepo(tmp_path, {"PATH": str(tmp_path / "absent")})
    for git_repo, command, timeout, error, message in (
        (repo, "excess", 30, SourceTooLargeError, "exceeds the supported size"),
        (repo, "noisy", 30, SourceTooLargeError, "exceeds the supported size"),
        (repo, "shared", 30, SourceTooLargeError, "exceeds the supported size"),
        (repo, "trickle", 0.1, GitTimeoutError, "timed out after 0.1s"),  # Twenty seconds short of the limit.
        (repo, "silent", 0.1, GitTimeoutError, "timed out after 0.1s"),
        (repo, "closed", 0.1, GitTimeoutError, "timed out after 0.1s"),
        (repo, "broken", 30, GitError, "output unavailable: fatal: broken"),
        (absent, "missing", 30, GitError, "FileNotFoundError"),
    ):
        with pytest.raises(error, match=message):
            git_repo.run_bounded(command, limit=1024, check="output unavailable", timeout=timeout)

    def interrupted() -> None:
        raise SystemExit

    monkeypatch.setattr(selectors, "DefaultSelector", interrupted)
    with pytest.raises(SystemExit):
        repo.run_bounded("silent", limit=1024, check="output unavailable")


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


def test_capture_reads_an_object_store_that_maintenance_repacks_mid_copy(
    source: tuple[Path, str, str], tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Git's transient files are skipped, and a repack that removes listed files makes the walk repeat (#2048)."""
    repo, base, head = source
    git(repo, "commit-graph", "write", "--reachable")
    (repo / ".git/objects/maintenance.lock").write_text("")
    (repo / ".git/objects/pack/tmp_pack_x").write_text("")
    link, run, events = os.link, GitRepo.run, []

    def repacking_link(source_file: str, destination: str, **flags: bool) -> None:
        if "repack" not in events:
            events.append("repack")
            git(repo, "repack", "-a", "-d", "-q")
            git(repo, "prune-packed")
        link(source_file, destination, **flags)

    def counting_run(self: GitRepo, *args: str, input: bytes | None = None, timeout: float | None = 30,
                     retries: int = 0, check: str | None = None) -> subprocess.CompletedProcess[bytes]:
        events.extend(args[:1] if args[0] == "init" else ())
        return run(self, *args, input=input, timeout=timeout, retries=retries, check=check)

    monkeypatch.setattr(os, "link", repacking_link)
    monkeypatch.setattr(GitRepo, "run", counting_run)
    captured = capture_source(repo, tmp_path / "captured", base_sha=base, head_sha=head, local=False)
    copied = {path.name for path in (captured.root / ".git/objects").rglob("*")}
    # One capture attempt: the object walk itself recovered, not the whole-capture retry.
    assert ("+value = 1\n" in captured.diff, events, {"maintenance.lock", "tmp_pack_x", "commit-graph"} & copied
            ) == (True, ["init", "repack"], set())


@pytest.mark.parametrize("change", ["write", "persistent", "removal"])
def test_capture_retries_working_tree_instability(
    source: tuple[Path, str, str], tmp_path: Path, monkeypatch: pytest.MonkeyPatch, change: str,
) -> None:
    """A write or removal during capture retries finitely and never accepts torn source."""
    repo, base, head = source
    destination = tmp_path / "captured"
    original = GitRepo.run
    writes = 0

    def changing_run(self: GitRepo, *args: str, input: bytes | None = None,
                     timeout: float | None = 30, retries: int = 0, check: str | None = None,
                     ) -> subprocess.CompletedProcess[bytes]:
        nonlocal writes
        if args[0] == "hash-object" or "checkout-index" in args:  # Each writes every file of the repository.
            assert timeout is not None
            assert timeout > 30
        changing = args[0] == "hash-object" and "--stdin-paths" in args and (change == "persistent" or writes == 0)
        writes += changing
        if changing and change == "removal":
            (repo / "helper.py").unlink()
        result = original(self, *args, input=input, timeout=timeout, retries=retries, check=check)
        if changing and change != "removal":
            (repo / "subject.py").write_bytes(f"value = {writes + 10}\n".encode())
        return result

    monkeypatch.setattr(GitRepo, "run", changing_run)
    if change == "persistent":
        with pytest.raises(SnapshotPreparationError, match="stop concurrent writers and rerun"):
            capture_source(repo, destination, base_sha=base, head_sha=head, local=True)
        assert (writes, destination.exists()) == (3, False)
    else:
        captured = capture_source(repo, destination, base_sha=base, head_sha=head, local=True)
        assert (writes, blob_bytes(captured.read("new", "subject.py"))[1], "helper.py" in captured.files) == (
            (1, b"value = 11\n", False) if change == "write" else (1, b"value = 1\n", True))


def _corrupt(root: Path, base: str, corruption: str) -> None:
    if corruption == "bytes":
        # A same-length rewrite with its mtime restored defeats stat-only checks.
        info = (root / "subject.py").stat()
        (root / "subject.py").write_bytes(b"value = 9\n")
        os.utime(root / "subject.py", ns=(info.st_atime_ns, info.st_mtime_ns))
    elif corruption == "missing":
        (root / "subject.py").unlink()
    elif corruption == "metadata":
        (root / ".git/HEAD").write_text(base + "\n")
    elif corruption == "skip":
        git(root, "update-index", "--skip-worktree", "subject.py")
        (root / "subject.py").write_text("tampered")
    else:
        (root / corruption).parent.mkdir(exist_ok=True)
        (root / corruption).write_text("*\n")
        (root / corruption).with_name("injected.py").write_text("tampered")


@pytest.mark.parametrize("corruption", ["missing", "bytes", "generated/.gitignore", "metadata", "skip"])
def test_capture_integrity_never_falls_back_to_original(
    source: tuple[Path, str, str], tmp_path: Path, corruption: str,
) -> None:
    """Damaged capture evidence fails validation even after a success and while original bytes remain."""
    repo, base, head = source
    captured = capture_source(repo, tmp_path / "captured", base_sha=base, head_sha=head, local=True,
                              exclude=["unchanged"])
    captured.validate()  # A preceding success must never authorize later corruption.
    _corrupt(captured.root, base, corruption)
    with pytest.raises(GitError) as failure:
        captured.validate()
    if corruption.endswith((".py", "gitignore")):
        assert corruption in str(failure.value)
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
    assert (set(captured.files), captured.source_id != unchanged.source_id) == (
        {"linked.py", "module", "subject.py", "uninitialized"}, True)
    assert f"-Subproject commit {module_base}\n+Subproject commit {module_head}\n" in captured.diff
    assert not any((captured.root / path).exists() for path in (".daydream", "linked.py", "module", "uninitialized"))
    for path, entry in (("linked.py", "120000"), ("module", f"160000 commit {module_head}"),
                        ("uninitialized", f"160000 commit {module_base}")):
        assert entry in git(captured.root, "ls-tree", "HEAD", path)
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
    assert (_source_state(repo, "module"), (repo / "module/secret.py").read_text(),
            (repo / "uninitialized/secret.py").read_text()) == (
        before, "dirty nested bytes", "uninitialized nested bytes")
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
        assert (set(captured.files), "deleted file mode" in captured.diff) == (
            {"visible/subject.py", "support/helper.py"}, True)
        with pytest.raises(PathAbsentError):
            blob_bytes(captured.read("new", "support/helper.py"))
        captured.validate()
    assert (_source_state(repo), (repo / "visible/subject.py").read_bytes(), (repo / "support/helper.py").exists()) == (
        before, b"value = 2\n", False)


def test_capture_allows_native_index_stat_refresh(
    source: tuple[Path, str, str], tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Allowed native Git inspection may refresh index stat/cache bytes without changing source."""
    repo, base, head = source
    before = _source_state(repo)
    captured = capture_source(repo, tmp_path / "captured", base_sha=base, head_sha=head, local=True)
    ls_files_calls = 0
    real_run = GitRepo.run

    def counting_run(self: GitRepo, *args: str, input: bytes | None = None, timeout: float | None = 30,
                     retries: int = 0, check: str | None = None) -> subprocess.CompletedProcess[bytes]:
        nonlocal ls_files_calls
        if args and args[0] == "ls-files":
            ls_files_calls += 1
        return real_run(self, *args, input=input, timeout=timeout, retries=retries, check=check)

    monkeypatch.setattr(GitRepo, "run", counting_run)
    # Unchanged .git/index bytes skip spawning git ls-files on repeated validate() calls.
    captured.validate()
    captured.validate()
    assert ls_files_calls == 0
    inventory = git(captured.root, "ls-files", "-t", "-v", "--stage", "-z")
    # Force an index stat refresh by touching mtime without altering bytes, then running git status.
    subject = captured.root / "subject.py"
    info = subject.stat()
    os.utime(subject, ns=(info.st_atime_ns, info.st_mtime_ns + 1_000_000_000))
    assert git(captured.root, "status", "--porcelain", env={"GIT_OPTIONAL_LOCKS": "1"}) == ""
    assert (git(captured.root, "ls-files", "-t", "-v", "--stage", "-z"),
            blob_bytes(captured.read("new", "subject.py"))[1]) == (inventory, b"value = 1\n")
    captured.validate()
    assert ls_files_calls == 1
    captured.validate()
    assert ls_files_calls == 1
    captured.close()
    assert (_source_state(repo), (repo / "subject.py").read_bytes()) == (before, b"value = 1\n")


def _build_immutable_input(
    repo: Path, base: str, head: str, *, requested_base: str | None = None,
    bundle_sha256: str | None = None, kind: str = "exact",
) -> ImmutableReviewInput:
    req_base = base if requested_base is None else requested_base
    env = inert_env(repo)
    diff = GitRepo(repo, env).run(
        f"--attr-source={head}", "diff", "--no-ext-diff", "--no-textconv", "--no-color",
        "--src-prefix=a/", "--dst-prefix=b/", base, head, "--", check="diff failed",
    ).stdout.decode("utf-8", errors="replace").replace("\r\n", "\n").replace("\r", "\n")
    return ImmutableReviewInput({
        "schema_version": 1,
        "provenance": {
            "repository": "acme/widget", "pr_number": 7, "head_sha": head,
            "requested_base_sha": req_base, "comparison_base_sha": base,
            "title": "Fix bug", "body": "", "context": "",
        },
        "materialization": {
            "kind": kind, "head_sha": head, "requested_base_sha": req_base, "comparison_base_sha": base,
            "head_tree_sha": git(repo, "rev-parse", f"{head}^{{tree}}"),
            "comparison_tree_sha": git(repo, "rev-parse", f"{base}^{{tree}}"),
            "review_diff_key": hashlib.sha256(diff.encode()).hexdigest(),
            "bundle_sha256": bundle_sha256,
        },
    })


class _StubBatchProc:
    def __init__(self, payload: bytes = b"") -> None:
        self.stdin = io.BytesIO()
        self.stdout = io.BytesIO(payload)
        self.stderr = io.BytesIO(b"")

    def poll(self) -> int | None:
        return None

    def kill(self) -> None:
        pass

    def wait(self, timeout: float | None = None) -> int:
        del timeout
        return 0


def _assert_blob_classifications(captured: IsolatedRepo, max_blob: int) -> None:
    text = captured.read("new", "subject.py")
    empty = captured.read("new", "empty.txt")
    exe = captured.read("new", "run.sh")
    old_text = captured.read("old", "subject.py")
    binary = captured.read("new", "bin.dat")
    oversized = captured.read("new", "huge.bin")
    assert isinstance(text, TextSource)
    assert isinstance(empty, TextSource)
    assert isinstance(exe, TextSource)
    assert isinstance(old_text, TextSource)
    assert isinstance(binary, BinarySource)
    assert isinstance(oversized, TooLargeSource)
    assert (text.content, text.mode, empty.content, exe.mode, old_text.content, binary.content, oversized.size) == (
        b"value = 1\n", "100644", b"", "100755", b"value = 0\n", b"\x80\xff\x00", max_blob + 1)
    assert (captured.read("new", "unchanged"), captured.read("new", "missing.py"),
            captured.read("new", "link.py"), captured.read("new", "submod")) == (
        MissingSource(absent=False), MissingSource(absent=True),
        MissingSource(absent=False), MissingSource(absent=False))
    with pytest.raises(GitError, match="invalid frozen source revision"):
        read_blob(captured.git, "not-a-sha", "subject.py")
    with pytest.raises(FrozenSourceRejected, match="invalid frozen source selector"):
        captured.read("new", "../subject.py")


def _seed_blob_variety(repo: Path, base: str, max_blob: int) -> str:
    files: dict[str, str | bytes] = {"bin.dat": b"\x80\xff\x00", "empty.txt": "", "run.sh": "#!/bin/sh\necho hi\n",
                                     "huge.bin": bytes(max_blob + 1)}
    write_and_stage(repo, files)
    git(repo, "update-index", "--chmod=+x", "run.sh")
    (repo / "link.py").symlink_to("subject.py")
    git(repo, "add", "link.py")
    git(repo, "update-index", "--add", "--cacheinfo", f"160000,{base},submod")
    return commit(repo, "blob variety")


def _assert_batch_protocol_edges(direct: GitRepo, head: str, oid: str, max_blob: int,
                                 monkeypatch: pytest.MonkeyPatch) -> None:
    real_popen = subprocess.Popen
    for payload in (b"", f"{oid} missing\n".encode(), f"{oid} tree 10\n".encode(), f"{oid} blob 10\nshort".encode()):
        monkeypatch.setattr(subprocess, "Popen", lambda *a, _p=payload, **kw: (
            _StubBatchProc(_p) if a and isinstance(a[0], list) and "cat-file" in a[0] else real_popen(*a, **kw)))
        with pytest.raises(GitError, match="frozen source blob unavailable"):
            read_blob(direct, head, "subject.py")
    over = f"{oid} blob {max_blob + 1}\n".encode()
    monkeypatch.setattr(subprocess, "Popen", lambda *a, **kw: (
        _StubBatchProc(over) if a and isinstance(a[0], list) and "cat-file" in a[0] else real_popen(*a, **kw)))
    too_large = read_blob(direct, head, "subject.py")
    assert isinstance(too_large, TooLargeSource)
    assert (too_large.oid, too_large.size) == (oid, max_blob + 1)


def _assert_prepared_worker_isolation(prepared: IsolatedRepo, monkeypatch: pytest.MonkeyPatch) -> None:
    spawn_kwargs: list[dict[str, object]] = []
    real_popen = subprocess.Popen

    def spy_popen(*args: object, **kwargs: object) -> subprocess.Popen[bytes]:
        if args and isinstance(args[0], list) and "cat-file" in args[0]:
            spawn_kwargs.append(dict(kwargs))
        proc: subprocess.Popen[bytes] = real_popen(*args, **kwargs)  # type: ignore[call-overload]
        return proc

    with monkeypatch.context() as scoped:
        scoped.setattr(subprocess, "Popen", spy_popen)
        assert isinstance(prepared.read("new", "subject.py"), TextSource)
    assert len(spawn_kwargs) == 1
    assert spawn_kwargs[0]["cwd"] == os.sep
    child_env = spawn_kwargs[0]["env"]
    assert isinstance(child_env, dict)
    assert "GIT_DIR" in child_env
    assert "GIT_WORK_TREE" not in child_env


def _assert_flaky_retry_and_protocol_edges(
    repo: Path, head: str, max_blob: int, monkeypatch: pytest.MonkeyPatch,
    spy_popen: object, ls_tree_calls_fn: object,
) -> None:
    real_popen = subprocess.Popen
    eof_remaining = 1
    direct = GitRepo(repo)

    def flaky_popen(*args: object, **kwargs: object) -> object:
        nonlocal eof_remaining
        if args and isinstance(args[0], list) and "cat-file" in args[0] and eof_remaining > 0:
            eof_remaining -= 1
            return _StubBatchProc()
        assert callable(spy_popen)
        return spy_popen(*args, **kwargs)

    try:
        monkeypatch.setattr(subprocess, "Popen", flaky_popen)
        retried = read_blob(direct, head, "subject.py")
        assert isinstance(retried, TextSource)
        assert callable(ls_tree_calls_fn)
        assert (retried.content, ls_tree_calls_fn()) == (b"value = 1\n", 1)
        monkeypatch.setattr(subprocess, "Popen", real_popen)
        close_reader(direct)
        _assert_batch_protocol_edges(direct, head, retried.oid, max_blob, monkeypatch)
    finally:
        close_reader(direct)


def test_blob_reader_caches_trees_reuses_and_recovers_batch_worker(
    source: tuple[Path, str, str], tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """read_blob caches ls-tree per revision, reuses one cat-file --batch worker, recovers EOF, and closes cleanly."""
    repo, base, _ = source
    max_blob = 64
    monkeypatch.setattr(blob_reader, "MAX_BLOB_BYTES", max_blob)
    head = _seed_blob_variety(repo, base, max_blob)
    captured = capture_source(repo, tmp_path / "captured", base_sha=base, head_sha=head, local=False)

    ls_tree_calls = 0
    real_run, real_popen = GitRepo.run, subprocess.Popen
    procs: list[subprocess.Popen[bytes]] = []

    def spy_run(self: GitRepo, *args: str, input: bytes | None = None, timeout: float | None = 30,
                retries: int = 0, check: str | None = None) -> subprocess.CompletedProcess[bytes]:
        nonlocal ls_tree_calls
        if args and args[0] == "ls-tree":
            ls_tree_calls += 1
        return real_run(self, *args, input=input, timeout=timeout, retries=retries, check=check)

    def spy_popen(*args: object, **kwargs: object) -> subprocess.Popen[bytes]:
        proc: subprocess.Popen[bytes] = real_popen(*args, **kwargs)  # type: ignore[call-overload]
        if args and isinstance(args[0], list) and "cat-file" in args[0]:
            procs.append(proc)
        return proc

    monkeypatch.setattr(GitRepo, "run", spy_run)
    monkeypatch.setattr(subprocess, "Popen", spy_popen)

    # Trees were seeded during capture: multiple blob reads spawn 0 ls-tree calls and 1 cat-file --batch worker.
    _assert_blob_classifications(captured, max_blob)
    assert (ls_tree_calls, len(procs)) == (0, 1)

    # Killing the worker between reads cleanly restarts it on the next read.
    procs[0].kill()
    procs[0].wait(timeout=5)
    recovered = captured.read("new", "helper.py")
    assert isinstance(recovered, TextSource)
    assert (recovered.content, len(procs)) == (b"helper = 0\n", 2)

    # Mid-flight EOF retries cleanly; persistent EOF and protocol edge cases fail closed on one reused GitRepo.
    _assert_flaky_retry_and_protocol_edges(repo, head, max_blob, monkeypatch, spy_popen, lambda: ls_tree_calls)

    # IsolatedRepo.close() terminates and reaps the live worker and is idempotent.
    captured.close()
    assert procs[1].poll() is not None
    captured.close()


def _forged_baseline(prepared: IsolatedRepo) -> IsolatedRepo:
    """Recompute ``_metadata`` and ``_index_cache`` from the current (possibly tampered) storage on disk."""
    assert prepared.git.env is not None
    storage = Path(prepared.git.env["GIT_DIR"])
    head_files = tuple((storage / name).read_bytes() for name in ("HEAD", "config", "info/exclude"))
    flags = prepared.git.run("ls-files", "-t", "-v", "--stage", "-z", check="index failed").stdout
    return replace(prepared, _metadata=(*head_files, flags), _index_cache=[(storage / "index").read_bytes()])


def _assert_prepared_relative_path_rejections(
    prepared: IsolatedRepo, repo: Path, identity: ImmutableReviewInput,
    private_base: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Relative env or repo paths must be rejected before resolution, even if they resolve inside private_base."""
    base_env = dict(prepared.git.env or {})
    storage_dir = Path(base_env["GIT_DIR"])
    with monkeypatch.context() as scoped:
        scoped.chdir(private_base)
        rel_git_dir = os.path.relpath(storage_dir, private_base)
        rel_root = Path(os.path.relpath(prepared.root, private_base))
        assert not Path(rel_git_dir).is_absolute()
        assert Path(rel_git_dir).resolve(strict=True) == storage_dir.resolve(strict=True)
        for candidate in (
            replace(prepared, git=GitRepo(prepared.root, {**base_env, "GIT_DIR": rel_git_dir})),
            replace(prepared, git=GitRepo(prepared.root, {**base_env, "GIT_WORK_TREE": str(rel_root)})),
            replace(prepared, git=GitRepo(prepared.root, {**base_env, "HOME": "."})),
            replace(prepared, git=GitRepo(prepared.root, {**base_env, "XDG_CONFIG_HOME": ".inert-config"})),
            replace(prepared, root=rel_root),
            replace(prepared, git=GitRepo(rel_root, base_env)),
        ):
            with pytest.raises(GitError, match="must be absolute"):
                validate_prepared_immutable_source(candidate, repo, identity, private_base=private_base)


def _assert_prepared_forged_baseline_rejections(
    prepared: IsolatedRepo, repo: Path, base: str, identity: ImmutableReviewInput, private_base: Path,
) -> None:
    """Forged _metadata/_index_cache cannot hide skip-worktree, assume-unchanged, config, HEAD, or exclude tampering."""
    assert prepared.git.env is not None
    storage = Path(prepared.git.env["GIT_DIR"])
    with pytest.raises(GitError, match="metadata baseline mismatch"):
        validate_prepared_immutable_source(replace(prepared, _metadata=()), repo, identity, private_base=private_base)

    # 1. Forged _metadata with injected .git/config key (hooksPath), include.path, or core.bare = true.
    orig_config = (storage / "config").read_bytes()
    for injected in (b"[core]\n\thooksPath = /tmp/evil\n", b"[include]\n\tpath = /tmp/evil\n"):
        (storage / "config").write_bytes(orig_config + injected)
        with pytest.raises(GitError, match="disallowed key"):
            validate_prepared_immutable_source(_forged_baseline(prepared), repo, identity, private_base=private_base)
    (storage / "config").write_bytes(orig_config.replace(b"bare = false", b"bare = true"))
    with pytest.raises(GitError, match="safety checks"):
        validate_prepared_immutable_source(_forged_baseline(prepared), repo, identity, private_base=private_base)
    (storage / "config").write_bytes(orig_config)

    # 2. Forged _metadata with altered info/exclude, HEAD, or symlinked HEAD.
    orig_exclude, orig_head = (storage / "info/exclude").read_bytes(), (storage / "HEAD").read_bytes()
    (storage / "info/exclude").write_bytes(orig_exclude + b"injected.py\n")
    with pytest.raises(GitError, match="storage metadata is invalid"):
        validate_prepared_immutable_source(_forged_baseline(prepared), repo, identity, private_base=private_base)
    (storage / "info/exclude").write_bytes(orig_exclude)
    (storage / "HEAD").write_text(base + "\n")
    with pytest.raises(GitError, match="storage metadata is invalid"):
        validate_prepared_immutable_source(_forged_baseline(prepared), repo, identity, private_base=private_base)
    head_target = storage / "HEAD.target"
    head_target.write_bytes(orig_head)
    (storage / "HEAD").unlink()
    (storage / "HEAD").symlink_to(head_target)
    with pytest.raises(GitError, match="cannot be symlinks"):
        validate_prepared_immutable_source(prepared, repo, identity, private_base=private_base)
    (storage / "HEAD").unlink()
    head_target.unlink()
    (storage / "HEAD").write_bytes(orig_head)

    # 3. Edited tracked file hidden via --skip-worktree or --assume-unchanged with forged _metadata/_index_cache.
    orig_subject = (prepared.root / "subject.py").read_bytes()
    (prepared.root / "subject.py").write_text("value = 999\n")
    for flag, undo in (("--skip-worktree", "--no-skip-worktree"), ("--assume-unchanged", "--no-assume-unchanged")):
        prepared.git.run("update-index", flag, "subject.py", check="update-index failed")
        with pytest.raises(GitError, match="index does not match head tree"):
            validate_prepared_immutable_source(_forged_baseline(prepared), repo, identity, private_base=private_base)
        prepared.git.run("update-index", undo, "subject.py", check="update-index restore failed")
    (prepared.root / "subject.py").write_bytes(orig_subject)


def _assert_prepared_rejections(
    prepared: IsolatedRepo, source: tuple[Path, str, str], identity: ImmutableReviewInput,
    private_base: Path, tmp_path: Path,
) -> None:
    repo, _, _ = source
    other_private = tmp_path / "other-private"
    other_private.mkdir()
    base_env = prepared.git.env or {}
    wrong_tree_data = identity.to_dict()
    wrong_tree_data["materialization"]["head_tree_sha"] = "0" * 40
    wrong_tree = ImmutableReviewInput(wrong_tree_data)
    cases: list[tuple[object, ImmutableReviewInput, Path, str]] = [
        ("bad", identity, private_base, "IsolatedRepo"),
        (prepared, identity, other_private, "not confined"),
        (replace(prepared, git=GitRepo(prepared.root, None)), identity, private_base, "not inert"),
        (replace(prepared, git=GitRepo(prepared.root, {**base_env, "GIT_CONFIG_NOSYSTEM": "0"})),
         identity, private_base, "not inert"),
        (replace(prepared, git=GitRepo(prepared.root, {**base_env, "LC_ALL": "en_US.UTF-8"})),
         identity, private_base, "not inert"),
        (replace(prepared, git=GitRepo(prepared.root, {**base_env, "GIT_CONFIG_PARAMETERS": "'core.fsmonitor=true'"})),
         identity, private_base, "not inert"),
        (replace(prepared, git=GitRepo(tmp_path, base_env)), identity, private_base, "do not match storage"),
        (replace(prepared, diff=prepared.diff + "\n"), identity, private_base, "identity mismatch"),
        (replace(prepared, source_id="a" * 64), identity, private_base, "identity mismatch"),
        (replace(prepared, files=()), identity, private_base, "tree, commit, or file identity mismatch"),
        (prepared, wrong_tree, private_base, "tree, commit, or file identity mismatch"),
    ]
    for candidate, ident, pbase, pattern in cases:
        with pytest.raises(GitError, match=pattern):
            validate_prepared_immutable_source(candidate, repo, ident, private_base=pbase)  # type: ignore[arg-type]
    (prepared.root / "subject.py").write_text("value = 999\n")
    with pytest.raises(GitError, match="changed"):
        validate_prepared_immutable_source(prepared, repo, identity, private_base=private_base)


def _assert_prepared_bounds_cache_and_storage_confinement(
    prepared: IsolatedRepo, source: tuple[Path, str, str], identity: ImmutableReviewInput,
    private_base: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Prepared validation resets stale blob-reader caches, enforces tree bounds, and confines .git/objects."""
    repo, _, head = source
    assert prepared.git.env is not None
    storage = Path(prepared.git.env["GIT_DIR"])

    # Stale/forged BlobReader tree cache is overwritten on validate_prepared_immutable_source().
    reader_for(prepared.git).seed_tree(head, [])
    assert prepared.read("new", "subject.py") == MissingSource(absent=True)
    validate_prepared_immutable_source(prepared, repo, identity, private_base=private_base)
    restored = prepared.read("new", "subject.py")
    assert isinstance(restored, TextSource)
    assert restored.content == b"value = 1\n"

    # Immutable blob bounds are enforced on head and comparison base trees.
    with monkeypatch.context() as scoped:
        scoped.setattr(blob_reader, "MAX_BLOB_BYTES", 4)
        with pytest.raises(SourceTooLargeError, match="supported size or count"):
            validate_prepared_immutable_source(prepared, repo, identity, private_base=private_base)

    # Forbidden commondir/alternates and symlinked object store entries fail closed.
    for rel in ("commondir", "objects/info/alternates"):
        target = storage / rel
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text("/tmp\n")
        with pytest.raises(GitError, match="forbidden alternate or commondir"):
            validate_prepared_immutable_source(prepared, repo, identity, private_base=private_base)
        target.unlink()

    pack_link = storage / "objects/pack/evil.pack"
    pack_link.parent.mkdir(parents=True, exist_ok=True)
    pack_link.symlink_to(repo / "subject.py")
    with pytest.raises(GitError, match="cannot contain symlinks"):
        validate_prepared_immutable_source(prepared, repo, identity, private_base=private_base)
    pack_link.unlink()

    real_objects = storage / "objects.real"
    (storage / "objects").rename(real_objects)
    (storage / "objects").symlink_to(real_objects)
    try:
        with pytest.raises(GitError, match="cannot be symlinks"):
            validate_prepared_immutable_source(prepared, repo, identity, private_base=private_base)
    finally:
        (storage / "objects").unlink()
        real_objects.rename(storage / "objects")


def _assert_prepared_metadata_hardening(
    prepared: IsolatedRepo, repo: Path, identity: ImmutableReviewInput, private_base: Path,
) -> None:
    """FIFOs at HEAD/index and oversized config fail closed immediately without blocking."""
    assert prepared.git.env is not None
    storage = Path(prepared.git.env["GIT_DIR"])
    orig_head, orig_config, orig_index = ((storage / name).read_bytes() for name in ("HEAD", "config", "index"))
    try:
        (storage / "HEAD").unlink()
        os.mkfifo(storage / "HEAD")
        with pytest.raises(GitError, match="bounded regular file"):
            validate_prepared_immutable_source(prepared, repo, identity, private_base=private_base)
    finally:
        (storage / "HEAD").unlink(missing_ok=True)
        (storage / "HEAD").write_bytes(orig_head)
    try:
        (storage / "config").write_bytes(orig_config + b"#" * (65 * 1024) + b"\n")
        with pytest.raises(GitError, match="bounded regular file"):
            validate_prepared_immutable_source(prepared, repo, identity, private_base=private_base)
    finally:
        (storage / "config").write_bytes(orig_config)
    try:
        (storage / "index").unlink()
        os.mkfifo(storage / "index")
        with pytest.raises(GitError, match="must be a regular file"):
            validate_prepared_immutable_source(prepared, repo, identity, private_base=private_base)
    finally:
        (storage / "index").unlink(missing_ok=True)
        (storage / "index").write_bytes(orig_index)


def _assert_prepared_info_and_object_hardening(
    prepared: IsolatedRepo, repo: Path, identity: ImmutableReviewInput,
    private_base: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Object-store non-regular files, object-store size limit, and info/attributes all fail closed."""
    assert prepared.git.env is not None
    storage = Path(prepared.git.env["GIT_DIR"])
    pack_fifo = storage / "objects/pack/evil.fifo"
    pack_fifo.parent.mkdir(parents=True, exist_ok=True)
    os.mkfifo(pack_fifo)
    try:
        with pytest.raises(GitError, match="non-regular files"):
            validate_prepared_immutable_source(prepared, repo, identity, private_base=private_base)
    finally:
        pack_fifo.unlink(missing_ok=True)
    with monkeypatch.context() as scoped:
        scoped.setattr("daydream.git._prepared_validation._MAX_OBJECT_BYTES", 1)
        with pytest.raises(SourceTooLargeError, match="supported size or count"):
            validate_prepared_immutable_source(prepared, repo, identity, private_base=private_base)
    with monkeypatch.context() as scoped:
        scoped.setattr("daydream.git._prepared_validation._MAX_SOURCE_BYTES", 1)
        with pytest.raises(SourceTooLargeError, match="index exceeds"):
            validate_prepared_immutable_source(prepared, repo, identity, private_base=private_base)
    dir_link = storage / "objects/zz"
    dir_link.symlink_to(repo)
    try:
        with pytest.raises(GitError, match="non-regular files"):
            validate_prepared_immutable_source(prepared, repo, identity, private_base=private_base)
    finally:
        dir_link.unlink(missing_ok=True)
    attrs = storage / "info/attributes"
    attrs.write_text("* -diff\n")
    try:
        with pytest.raises(GitError, match="disallowed entries"):
            validate_prepared_immutable_source(prepared, repo, identity, private_base=private_base)
    finally:
        attrs.unlink(missing_ok=True)


def _assert_prepared_commit_and_synthetic_rejections(tmp_path: Path, private_base: Path) -> None:
    """Prepared validation rejects non-merge-base comparisons and synthetic bundles with extra commits."""
    history_repo = tmp_path / "merge-base-repo"
    init_repo(history_repo)
    write_and_stage(history_repo, "subject.py", "value = 0\n")
    c0 = commit(history_repo, "c0")
    write_and_stage(history_repo, "subject.py", "value = 1\n")
    c1 = commit(history_repo, "c1")
    write_and_stage(history_repo, "subject.py", "value = 2\n")
    c2 = commit(history_repo, "c2")
    valid_history = _build_immutable_input(history_repo, c0, c2)
    wrong_merge_base = _build_immutable_input(history_repo, c0, c2, requested_base=c1)
    with prepare_immutable_source(
        history_repo, valid_history, private_base / "immutable-inputs" / "merge-base",
    ) as prepared, pytest.raises(GitError, match="does not match the local merge base"):
        validate_prepared_immutable_source(prepared, history_repo, wrong_merge_base, private_base=private_base)

    synth_repo = tmp_path / "synth-repo"
    init_repo(synth_repo)
    write_and_stage(synth_repo, "subject.py", "value = 0\n")
    s_base = commit(synth_repo, "base")
    write_and_stage(synth_repo, "subject.py", "value = 1\n")
    s_head = commit(synth_repo, "head")
    git(synth_repo, "update-ref", "refs/heads/base", s_base)
    git(synth_repo, "update-ref", "refs/heads/head", s_head)
    synth_bundle = tmp_path / "synth.bundle"
    git(synth_repo, "bundle", "create", str(synth_bundle), "refs/heads/base", "refs/heads/head")
    synth_tree = tmp_path / "synth-tree"
    synth_tree.mkdir()
    (synth_tree / "subject.py").write_bytes((synth_repo / "subject.py").read_bytes())
    (synth_tree / ".git").mkdir()
    synth_identity = _build_immutable_input(
        synth_repo, s_base, s_head,
        bundle_sha256=hashlib.sha256(synth_bundle.read_bytes()).hexdigest(), kind="synthetic",
    )
    with prepare_immutable_source(
        synth_tree, synth_identity, private_base / "immutable-inputs" / "synthetic", bundle=synth_bundle,
    ) as synth:
        validate_prepared_immutable_source(synth, synth_tree, synth_identity, private_base=private_base)
        head_tree = git(synth_repo, "rev-parse", f"{s_head}^{{tree}}")
        author_env = {**(synth.git.env or {}), "GIT_AUTHOR_NAME": "Daydream", "GIT_AUTHOR_EMAIL": "t@invalid",
                      "GIT_COMMITTER_NAME": "Daydream", "GIT_COMMITTER_EMAIL": "t@invalid"}
        GitRepo(synth.root, author_env).run("commit-tree", head_tree, "-m", "extra", check="commit-tree failed")
        with pytest.raises(GitError, match="extra commit history"):
            validate_prepared_immutable_source(synth, synth_tree, synth_identity, private_base=private_base)


def _assert_preparation_bounds(
    repo: Path, identity: ImmutableReviewInput, private_base: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Hosted preparation refuses oversized storage and blobs itself, before validation can."""
    for bound, refused in (("_MAX_FILES", "object population"), ("_MAX_OBJECT_BYTES", "object population"),
                           ("_MAX_SOURCE_BYTES", "files"), ("MAX_BLOB_BYTES", "files")):
        with monkeypatch.context() as scoped:
            scoped.setattr(f"daydream.git.snapshot.{bound}", 1)
            with (pytest.raises(SourceTooLargeError, match=f"^source {refused} exceed"),
                  prepare_immutable_source(repo, identity, private_base / "immutable-inputs" / "oversized")):
                pass


def test_validate_prepared_immutable_source(
    source: tuple[Path, str, str], tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """validate_prepared_immutable_source accepts valid prepared repos, isolates worker cwd, and fails closed."""
    repo, base, head = source
    private_base = tmp_path / "private"
    private_base.mkdir()
    identity = _build_immutable_input(repo, base, head)
    _assert_preparation_bounds(repo, identity, private_base, monkeypatch)
    with prepare_immutable_source(repo, identity, private_base / "immutable-inputs" / "non-bundle") as prepared:
        validate_prepared_immutable_source(prepared, repo, identity, private_base=private_base)
        _assert_prepared_worker_isolation(prepared, monkeypatch)
        _assert_prepared_bounds_cache_and_storage_confinement(prepared, source, identity, private_base, monkeypatch)
        _assert_prepared_metadata_hardening(prepared, repo, identity, private_base)
        _assert_prepared_info_and_object_hardening(prepared, repo, identity, private_base, monkeypatch)
        _assert_prepared_relative_path_rejections(prepared, repo, identity, private_base, monkeypatch)
        _assert_prepared_forged_baseline_rejections(prepared, repo, base, identity, private_base)
        _assert_prepared_rejections(prepared, source, identity, private_base, tmp_path)
    _assert_prepared_commit_and_synthetic_rejections(tmp_path, private_base)

    # A failing close() during teardown never masks the active exception or leaves destination behind.
    failing_dest = private_base / "immutable-inputs" / "failing-close"

    def fail_inside_prepared() -> None:
        with monkeypatch.context() as scoped, prepare_immutable_source(repo, identity, failing_dest):
            scoped.setattr("daydream.git.snapshot.close_reader", lambda _git: (_ for _ in ()).throw(OSError("close")))
            raise RuntimeError("caller failure")

    with pytest.raises(RuntimeError, match="caller failure"):
        fail_inside_prepared()
    assert not failing_dest.exists()

    # Bundle mode: in-place materialized tree with empty .git passes, non-empty .git fails closed.
    bundle_path = tmp_path / "input.bundle"
    git(repo, "bundle", "create", str(bundle_path), "HEAD", base)
    bundle_identity = _build_immutable_input(
        repo, base, head, bundle_sha256=hashlib.sha256(bundle_path.read_bytes()).hexdigest())
    materialized = tmp_path / "materialized"
    materialized.mkdir()
    for rel in git(repo, "ls-tree", "-r", "--name-only", head).splitlines():
        target = materialized / rel
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes((repo / rel).read_bytes())
    (materialized / ".git").mkdir()
    with prepare_immutable_source(materialized, bundle_identity, private_base / "immutable-inputs" / "bundled",
                                  bundle=bundle_path) as bundled:
        validate_prepared_immutable_source(bundled, materialized, bundle_identity, private_base=private_base)
        (materialized / ".git/stray").write_text("x")
        with pytest.raises(GitError, match=r"empty \.git"):
            validate_prepared_immutable_source(bundled, materialized, bundle_identity, private_base=private_base)

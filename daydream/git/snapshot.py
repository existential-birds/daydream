"""``IsolatedRepo``: fresh inert Git storage built from copied objects, a frozen bundle, or a local snapshot."""

from __future__ import annotations

import hashlib
import json
import math
import os
import shutil
import stat
from contextlib import contextmanager, suppress
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Literal

from pydantic import BaseModel

from daydream.git._prepared_validation import (
    INERT_REQUIRED,
    empty_git_marker,
    validate_prepared_paths,
    verify_prepared_index,
    verify_prepared_storage,
)
from daydream.git.blob_reader import MAX_BLOB_BYTES, close_reader, reader_for
from daydream.git.models import (
    FULL_SHA_RE,
    FrozenSourceRejected,
    GitError,
    SnapshotPreparationError,
    SourceTooLargeError,
    source_git_dir,
    source_head,
)
from daydream.git.object_store import RERUN, SourceUnstable, copy_object_store
from daydream.git.repo import GitRepo, decode_diff, is_runtime_artifact, require_confined

if TYPE_CHECKING:
    from collections.abc import Iterator, Mapping, Sequence

    from daydream.git.models import CapturedFile
    from daydream.review_result import ImmutableReviewInput

_MAX_SOURCE_BYTES = 256 * 1024 * 1024
_MAX_OBJECT_BYTES = 2 * 1024 * 1024 * 1024
_MAX_FILES = 100_000
_WRITE_TIMEOUT_S = 300  # every file of a repository of any size
_REGULAR = frozenset({"100644", "100755"})
_DIFF = ("diff", "--no-ext-diff", "--no-textconv", "--no-color", "--src-prefix=a/", "--dst-prefix=b/")
_EXCLUDES = ("--", ".", ":(exclude).daydream", ":(exclude).review-output.md")
_EMPTY_TREE = {40: "4b825dc642cb6eb9a060e54bf8d69288fbee4904",
               64: "6ef19b41225c5369f1c104d45d8d85efa9b057b53b14b4b9b939dd74decc5321"}
_SYNTHETIC = {f"GIT_{who}_{key}": value for who in ("AUTHOR", "COMMITTER")
              for key, value in (("NAME", "Daydream"), ("EMAIL", "source@daydream.invalid"), ("DATE", "@0 +0000"))}


def inert_env(home: Path, *, base: Mapping[str, str] | None = None, git_dir: Path | None = None,
              work_tree: Path | None = None) -> dict[str, str]:
    """A clean Git environment: only ``PATH`` survives from ``base``; storage may be named explicitly."""
    env = {"PATH": (os.environ if base is None else base).get("PATH", os.defpath), "HOME": str(home),
           "XDG_CONFIG_HOME": str(home / ".inert-config"), **INERT_REQUIRED}
    if git_dir is not None:
        env |= {"GIT_DIR": str(git_dir), "GIT_WORK_TREE": str(work_tree or git_dir.parent)}
    return env


def _init(root: Path, sha: str, base: Mapping[str, str] | None = None) -> GitRepo:
    root.mkdir(mode=0o700, parents=True, exist_ok=True)
    git = GitRepo(root, inert_env(root, base=base))
    git.run("init", "--quiet", "--template=", f"--object-format={'sha256' if len(sha) == 64 else 'sha1'}", ".",
            check="git init failed")
    (root / ".git" / "info").mkdir()
    (root / ".git" / "info" / "exclude").write_text(".daydream/\n.review-output.md\n")
    return git


def _inventory(git: GitRepo, revision: str, *, bounded: bool = False) -> list[tuple[str, str, str]]:
    """``(mode, oid, path)`` entries of a commit; ``bounded`` applies an immutable input's limits, by blob size."""
    entries = git.entries("ls-tree", "-r", "-l", revision)
    if bounded and (len(entries) > _MAX_FILES or sum(e.size or 0 for e in entries) > _MAX_SOURCE_BYTES
                    or any((e.size or 0) > MAX_BLOB_BYTES for e in entries)):
        raise SourceTooLargeError("source files exceed the supported size or count")
    reader_for(git).seed_tree(revision, entries)
    return [(entry.mode, entry.oid, entry.path) for entry in entries]


def read_blob(git: GitRepo, revision: str, path: str) -> CapturedFile:
    """Classify one exact path at a full commit ID, reading bytes only for bounded regular blobs."""
    return reader_for(git).read_blob(revision, path)


@dataclass(frozen=True)
class IsolatedRepo:
    """Accepted source identity, its reviewed tree, and inert storage reads without live fallback."""
    root: Path
    git: GitRepo = field(repr=False)
    base_sha: str
    head_sha: str
    revision: str
    diff: str
    files: tuple[str, ...]
    source_id: str | None = None
    _metadata: tuple[bytes, ...] = field(default=(), repr=False)
    _index_cache: list[bytes] = field(default_factory=list, repr=False, compare=False)

    def revision_for(self, side: str) -> str:
        """The identity label refs use: base for ``old``; captured working identity or head for ``new``."""
        if side not in {"old", "new"}:
            raise FrozenSourceRejected("invalid captured source side")
        return self.base_sha if side == "old" else self.source_id or self.head_sha

    def read(self, side: str, path: str) -> CapturedFile:
        self.revision_for(side)
        return read_blob(self.git, self.base_sha if side == "old" else self.revision, path)

    def close(self) -> None:
        close_reader(self.git)

    def verify_baseline(self, expected: tuple[bytes, ...]) -> None:
        """Require the stored metadata baseline to match *expected* and drop any caller-supplied index cache."""
        if self._metadata != expected:
            raise GitError("prepared immutable source metadata baseline mismatch")
        self._index_cache.clear()

    def _verify_metadata(self) -> None:
        try:
            head_files, index_bytes = _storage_bytes(self.git)
            if len(self._metadata) != 4 or head_files != self._metadata[:3]:
                raise GitError("isolated source Git metadata integrity failed")
            if not self._index_cache or index_bytes != self._index_cache[0]:
                flags = self.git.run("ls-files", "-t", "-v", "--stage", "-z", check="isolated index unavailable").stdout
                if flags != self._metadata[-1]:
                    raise GitError("isolated source Git metadata integrity failed")
                if (_storage(self.git) / "index").read_bytes() == index_bytes:
                    self._index_cache[:] = [index_bytes]
        except OSError as exc:
            raise GitError("isolated source storage is unavailable") from exc

    def validate(self) -> None:
        """Reject reviewed-tree or storage changes; ignored output passes only under the accepted rules."""
        self._verify_metadata()
        status = self.git.run("--no-optional-locks", f"--attr-source={_EMPTY_TREE[len(self.head_sha)]}",
                              "status", "--porcelain=v1", "-z", "--untracked-files=all", "--ignored=matching",
                              "--ignore-submodules=all", check="isolated source status unavailable").stdout
        changed = sorted(os.fsdecode(item[3:]) for item in status.split(b"\0") if item and (
            not item.startswith(b"!! ") or item.rstrip(b"/").rsplit(b"/", 1)[-1] in {b"!! .gitignore", b".gitignore"}))
        # Metadata-only entries (skip-worktree) are never materialized; anything at their path is a change.
        changed += [os.fsdecode(path) for flag, _, path in (record.partition(b"\t") for record in self._metadata[-1]
                    .split(b"\0")) if flag[:2] == b"S " and os.path.lexists(self.root / os.fsdecode(path))]
        if changed:
            raise GitError(f"captured native source population changed at {changed[0]!r}")


def _storage(git: GitRepo) -> Path:
    return Path(git.env["GIT_DIR"]) if git.env and "GIT_DIR" in git.env else git.root / ".git"


def _storage_bytes(git: GitRepo) -> tuple[tuple[bytes, ...], bytes]:
    s = _storage(git)
    return tuple((s / name).read_bytes() for name in ("HEAD", "config", "info/exclude")), (s / "index").read_bytes()


def _nul(paths: Sequence[str]) -> bytes:
    return b"".join(os.fsencode(path) + b"\0" for path in paths)


def _materialize(git: GitRepo, revision: str, *, write: bool = True) -> None:
    """Check out raw blobs of ``revision`` with no attributes; unwritten entries become skip-worktree."""
    inventory = _inventory(git, revision)
    git.run("read-tree", revision, check="isolated read-tree failed")
    written = {p for mode, _, p in inventory if mode in _REGULAR or (not write and mode == "120000")}
    if hidden := [p for _, _, p in inventory if p not in written]:
        git.run("update-index", "-z", "--skip-worktree", "--stdin", input=_nul(hidden), check="index update failed")
    attrs = f"--attr-source={_EMPTY_TREE[len(revision)]}"
    if write:
        git.run(attrs, "checkout-index", "-u", "-z", "--stdin", input=_nul(sorted(written)),
                timeout=_WRITE_TIMEOUT_S, check="isolated checkout failed")
    else:
        git.run(attrs, "update-index", "-q", "--refresh", "--ignore-submodules")
    (_storage(git) / "HEAD").write_text(revision + "\n")


def _accept(git: GitRepo, base: str, head: str, revision: str, *, exclude: Sequence[str] | None,
            write: bool = True) -> IsolatedRepo:
    """Materialize ``revision`` (or adopt a tree in place) and freeze its diff; ``exclude=None`` is immutable."""
    _materialize(git, revision, write=write)
    paths = ["--"] if exclude is None else [*_EXCLUDES, *(f":(exclude){path}" for path in exclude)]
    diff, files = _review_diff(git, base, revision, paths), git.paths("diff", "--name-only", base, revision, *paths)
    source_id = None if revision == head else hashlib.sha256(json.dumps(
        {"version": 2, "base": base, "revision": revision, "exclude": list(exclude or ())}).encode()).hexdigest()
    head_files, index_bytes = _storage_bytes(git)
    flags = git.run("ls-files", "-t", "-v", "--stage", "-z", check="isolated index unavailable").stdout
    accepted = IsolatedRepo(git.root, git, base, head, revision, diff, tuple(files), source_id,
                            (*head_files, flags), [index_bytes])
    accepted.validate()
    return accepted


def _review_diff(git: GitRepo, base: str, revision: str, paths: Sequence[str]) -> str:
    """The bounded review diff, reading attributes from the reviewed revision itself."""
    return decode_diff(git.run_bounded(f"--attr-source={revision}", *_DIFF, base, revision, *paths,
                                       limit=_MAX_SOURCE_BYTES, check="review diff unavailable"))


def _require_commits(git: GitRepo, *shas: str) -> None:
    if any(not FULL_SHA_RE.fullmatch(sha) or git.sha(sha) != sha for sha in shas):
        raise GitError("captured source revision is not an available full commit ID")


def _fingerprint(path: Path) -> tuple[int, ...] | None:
    with suppress(FileNotFoundError):
        info = path.lstat()
        return info.st_mode, info.st_size, info.st_ino, info.st_mtime_ns, info.st_ctime_ns
    return None


def _population(source: GitRepo) -> tuple[list[str], dict[str, str]]:
    """Tracked and nonignored untracked paths, minus runtime output; refuse omitted sparse files."""
    index = source.entries("ls-files", "--stage")
    skipped = [line[2:] for line in source.paths("ls-files", "-t") if line.startswith("S ")]
    if any(not (source.root / path).exists() for path in skipped):
        raise SnapshotPreparationError(
            "local capture has omitted skip-worktree files; materialize those working contents and rerun the review")
    paths = sorted({e.path for e in index} | set(source.untracked()), key=os.fsencode)
    selected = [p for p in paths if not is_runtime_artifact(p)]
    return selected, {e.path: e.oid for e in index if e.mode == "160000"}


def _native_entry(git: GitRepo, source: Path, path: str, gitlinks: Mapping[str, str]) -> tuple[str, str | None] | None:
    """A path's mode and object, which is ``None`` for a regular file still to be stored."""
    absolute = source / path
    require_confined(source, path, allow_leaf_symlink=True)
    info = absolute.lstat() if absolute.is_symlink() or absolute.exists() else None
    if info is None or (stat.S_ISDIR(info.st_mode) and path not in gitlinks):
        return None
    if stat.S_ISLNK(info.st_mode):
        link = git.run("hash-object", "-w", "--stdin", input=os.fsencode(absolute.readlink()), check="hash failed")
        return "120000", link.stdout.decode().strip()
    if stat.S_ISDIR(info.st_mode):
        nested = (absolute / ".git").exists() or (absolute / ".git").is_symlink()
        return "160000", GitRepo(absolute).head_sha() if nested else gitlinks[path]
    if not stat.S_ISREG(info.st_mode):
        raise FrozenSourceRejected("captured source entry is not a regular file, symlink or gitlink")
    return "100755" if info.st_mode & stat.S_IXUSR else "100644", None


def _store_files(git: GitRepo, files: Sequence[Path]) -> Iterator[str]:
    """Store the files' raw bytes with one Git process; names are C-quoted, since one may hold a newline."""
    names = (os.fsencode(file).replace(b"\\", b"\\\\").replace(b'"', b'\\"').replace(b"\n", b"\\n") for file in files)
    stored = git.run("hash-object", "-w", "--no-filters", "--stdin-paths", timeout=_WRITE_TIMEOUT_S,
                     input=b"".join(b'"' + name + b'"\n' for name in names), check="hash failed").stdout
    return iter(stored.decode().split())


def _local_revision(git: GitRepo, source: Path, head_sha: str) -> str:
    """Commit the stable working tree (raw bytes, no filters) as a deterministic child of HEAD."""
    user = GitRepo(source)
    if user.head_sha() != head_sha:
        raise SourceUnstable(RERUN)
    population, gitlinks = _population(user)
    before = {path: _fingerprint(source / path) for path in population}
    entries = {path: entry for path in population if (entry := _native_entry(git, source, path, gitlinks)) is not None}
    try:
        stored = _store_files(git, [source / path for path, (_, oid) in entries.items() if oid is None])
    finally:  # A file removed before it was stored fails the store, and is a change to retry.
        if _population(user)[0] != population or user.head_sha() != head_sha or any(
                _fingerprint(source / path) != fingerprint for path, fingerprint in before.items()):
            raise SourceUnstable(RERUN)
    lines = [f"{mode} {oid or next(stored)}\t{path}".encode("utf-8", "surrogateescape") + b"\0"
             for path, (mode, oid) in entries.items()]
    index = _storage(git) / "capture-index"
    staged = GitRepo(git.root, {**(git.env or {}), "GIT_INDEX_FILE": str(index)})
    staged.run("update-index", "-z", "--index-info", input=b"".join(lines), check="captured index failed")
    tree = staged.read("write-tree", check="captured tree failed")
    index.unlink()
    synthetic = GitRepo(git.root, {**(git.env or {}), **_SYNTHETIC})
    return synthetic.read("commit-tree", tree, "-p", head_sha, "-m", "Captured local source",
                          check="captured commit failed")


def _refuse_tracked_artifacts(git: GitRepo, *revisions: str) -> None:
    if any(is_runtime_artifact(path) for revision in revisions for _, _, path in _inventory(git, revision)):
        raise GitError("captured source contains tracked generated Daydream artifacts")


def _capture_once(source: Path, destination: Path, base_sha: str, head_sha: str, scope: Sequence[str], *,
                  local: bool) -> IsolatedRepo:
    git = _init(destination, head_sha)
    copy_object_store(source_git_dir(source)[1], destination / ".git", max_files=math.inf, max_bytes=math.inf)
    _require_commits(git, base_sha, head_sha)
    _refuse_tracked_artifacts(git, base_sha, head_sha)
    revision = _local_revision(git, source, head_sha) if local else head_sha
    return _accept(git, base_sha, head_sha, revision, exclude=scope)


def capture_source(source: Path, destination: Path, *, base_sha: str, head_sha: str, local: bool,
                   exclude: Sequence[str] = ()) -> IsolatedRepo:
    """Capture pinned committed bytes, or a stable net base-to-working-tree change, into fresh storage."""
    source = source.resolve(strict=True)
    if destination.resolve() != destination.absolute() or destination.exists() or destination.is_symlink():
        raise SnapshotPreparationError("captured source destination must be absent without symlink parents")
    if source.is_relative_to(destination) or destination.is_relative_to(source):
        raise SnapshotPreparationError("snapshot paths must be disjoint")
    scope = sorted({path.rstrip("/") for path in exclude})
    for attempt in range(3):
        try:
            return _capture_once(source, destination, base_sha, head_sha, scope, local=local)
        except SourceUnstable as exc:
            shutil.rmtree(destination)
            if attempt == 2:
                raise SnapshotPreparationError(RERUN) from exc
        except BaseException:
            shutil.rmtree(destination, ignore_errors=True)
            raise
    raise AssertionError("unreachable")


def _objects(git: GitRepo) -> list[list[str]]:
    """Bound reconstructed object sizes before any body is inflated or validated."""
    listing = git.read("cat-file", "--batch-all-objects", "--batch-check=%(objectname) %(objecttype) %(objectsize)")
    objects = [line.split() for line in listing.splitlines()]
    if len(objects) > _MAX_FILES or sum(int(size) for *_, size in objects) > _MAX_OBJECT_BYTES:
        raise SourceTooLargeError("immutable source reconstructed object population exceeds the supported size")
    return objects


class _Materialization(BaseModel):
    """The local objects an immutable input names; ``ImmutableReviewInput`` already validated the envelope."""
    kind: Literal["exact", "synthetic"]
    head_sha: str
    requested_base_sha: str
    comparison_base_sha: str
    head_tree_sha: str
    comparison_tree_sha: str
    review_diff_key: str
    bundle_sha256: str | None

    def frozen_bundle(self, bundle: Path | None) -> bytes | None:
        """The bundle's bytes, present exactly when attested and matching their digest."""
        if (self.bundle_sha256 is None) != (bundle is None):
            raise GitError("immutable frozen bundle evidence is missing or unexpected")
        data = None if bundle is None else bundle.read_bytes()
        if data is not None and hashlib.sha256(data).hexdigest() != self.bundle_sha256:
            raise GitError("immutable frozen bundle digest mismatch")
        return data


def _restore_identity(git: GitRepo, local: _Materialization, bundle: bytes | None) -> None:
    """Populate storage from a frozen bundle, then prove every captured identity before any tree is used."""
    synthetic = {local.comparison_base_sha, local.head_sha} if local.kind == "synthetic" else None
    if bundle is not None:
        frozen = _storage(git) / "input.bundle"
        frozen.write_bytes(bundle)
        heads = set(git.read("bundle", "list-heads", str(frozen), check="bundle unreadable").splitlines())
        if synthetic and heads != {f"{local.comparison_base_sha} refs/heads/base", f"{local.head_sha} refs/heads/head"}:
            raise GitError("immutable synthetic bundle must advertise exactly base and head")
        git.run("bundle", "unbundle", str(frozen), check="bundle unbundle failed")
        frozen.unlink()
    objects = _objects(git)
    git.run("fsck", "--full", "--strict", "--no-reflogs", "--no-dangling", check="immutable source fsck failed")
    _require_commits(git, local.head_sha, local.requested_base_sha, local.comparison_base_sha)
    if git.read("merge-base", local.requested_base_sha, local.head_sha) != local.comparison_base_sha:
        raise GitError("immutable comparison does not match the local merge base")
    for commit, tree in ((local.head_sha, local.head_tree_sha), (local.comparison_base_sha, local.comparison_tree_sha)):
        _inventory(git, commit, bounded=True)
        if git.read("rev-parse", f"{commit}^{{tree}}") != tree:
            raise GitError("immutable source tree identity mismatch")
    if synthetic and sorted(name for name, kind, _ in objects if kind == "commit") != sorted(synthetic):
        raise GitError("immutable synthetic bundle contains extra commit history")


def _cleanup_immutable(isolated: IsolatedRepo | None, destination: Path) -> None:
    try:
        if isolated is not None:
            with suppress(Exception):
                isolated.close()
    finally:
        shutil.rmtree(destination, ignore_errors=True)


@contextmanager
def prepare_immutable_source(source: Path, identity: ImmutableReviewInput, destination: Path, *,
                             bundle: Path | None = None,
                             environment: Mapping[str, str] | None = None) -> Iterator[IsolatedRepo]:
    """Prove *identity* and yield the reviewed isolated source (in place with a bundle, else a private copy)."""
    local = _Materialization.model_validate(identity.to_dict()["materialization"])
    data, head = local.frozen_bundle(bundle), local.head_sha
    isolated: IsolatedRepo | None = None
    try:
        _init(destination, head, environment)
        work_tree = source if bundle is not None else destination
        env = inert_env(destination, base=environment, git_dir=destination / ".git", work_tree=work_tree)
        git = GitRepo(work_tree, env)
        if bundle is None:
            git_dir, common = source_git_dir(source)
            copy_object_store(common, destination / ".git", max_files=_MAX_FILES, max_bytes=_MAX_OBJECT_BYTES)
            if source_head(git_dir, common) != head:
                raise GitError("immutable source checkout HEAD differs from requested local head")
        _restore_identity(git, local, data)
        del data
        if bundle is None:
            checkout = GitRepo(source, {**env, "GIT_WORK_TREE": str(source)})
            attrs = f"--attr-source={_EMPTY_TREE[len(head)]}"
            checkout.run("read-tree", head, check="immutable source head unavailable")
            checkout.run(attrs, "update-index", "-q", "--refresh", "--ignore-submodules")
            if checkout.run(attrs, "diff-files", "--quiet", "--ignore-submodules=all").returncode != 0:
                raise GitError("immutable source checkout differs from captured raw bytes or modes")
        elif not empty_git_marker(source):
            raise GitError("an in-place source must be the materialized head tree with an empty .git")
        isolated = _accept(git, local.comparison_base_sha, head, head, exclude=None, write=bundle is None)
        if hashlib.sha256(isolated.diff.encode()).hexdigest() != local.review_diff_key:
            raise GitError("immutable review diff identity mismatch")
        yield isolated
    finally:
        _cleanup_immutable(isolated, destination)


def _verify_prepared_commits(prepared: IsolatedRepo, local: _Materialization) -> None:
    objects = _objects(prepared.git)
    oids = prepared.git.read(
        "rev-parse", "HEAD", f"{local.head_sha}^{{commit}}", f"{local.comparison_base_sha}^{{commit}}",
        f"{local.requested_base_sha}^{{commit}}", f"{local.head_sha}^{{tree}}",
        f"{local.comparison_base_sha}^{{tree}}", check="prepared immutable commits unavailable").splitlines()
    expected = [local.head_sha, local.head_sha, local.comparison_base_sha, local.requested_base_sha,
                local.head_tree_sha, local.comparison_tree_sha]
    if (oids != expected
            or tuple(prepared.git.paths("diff", "--name-only", local.comparison_base_sha, local.head_sha, "--"))
            != prepared.files):
        raise GitError("prepared immutable source tree, commit, or file identity mismatch")
    if prepared.git.read("merge-base", local.requested_base_sha, local.head_sha) != local.comparison_base_sha:
        raise GitError("immutable comparison does not match the local merge base")
    if (local.kind == "synthetic"
            and sorted(name for name, kind, _ in objects if kind == "commit")
            != sorted({local.comparison_base_sha, local.head_sha})):
        raise GitError("immutable synthetic bundle contains extra commit history")


def validate_prepared_immutable_source(prepared: IsolatedRepo, source: Path, identity: ImmutableReviewInput, *,
                                       private_base: Path) -> None:
    """Verify a caller-prepared ``IsolatedRepo`` matches *identity*, stays confined, and passes live validation."""
    if not isinstance(prepared, IsolatedRepo):
        raise GitError("prepared immutable source must be an IsolatedRepo")
    local = _Materialization.model_validate(identity.to_dict()["materialization"])
    bundled = local.bundle_sha256 is not None
    storage_dir = validate_prepared_paths(prepared.git, prepared.root, source, private_base, bundled=bundled)
    if ((prepared.base_sha, prepared.head_sha, prepared.revision, prepared.source_id)
            != (local.comparison_base_sha, local.head_sha, local.head_sha, None)
            or hashlib.sha256(prepared.diff.encode()).hexdigest() != local.review_diff_key):
        raise GitError("prepared immutable source identity mismatch")
    head_bytes, config_bytes, exclude_bytes = verify_prepared_storage(prepared.git, storage_dir, local.head_sha)
    _verify_prepared_commits(prepared, local)
    flags = verify_prepared_index(prepared.git, local.head_sha, local.comparison_base_sha, bundled=bundled)
    prepared.verify_baseline((head_bytes, config_bytes, exclude_bytes, flags))
    prepared.validate()

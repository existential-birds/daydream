"""``IsolatedRepo``: fresh Git storage under an inert environment (no system/global config, hooks or filters;
raw checkout reads attributes from the empty tree), built from copied objects (committed capture, operator
checkout), a frozen bundle (immutable input) or a stable synthetic working-tree commit (local capture)."""

from __future__ import annotations

import hashlib
import json
import os
import shutil
import stat
import tempfile
from contextlib import contextmanager, suppress
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Any

from daydream.git.models import (
    FULL_SHA_RE,
    BinarySource,
    CapturedFile,
    FrozenSourceRejected,
    GitError,
    MissingSource,
    SnapshotPreparationError,
    SourceTooLargeError,
    TextSource,
    TooLargeSource,
    source_git_dir,
    source_head,
)
from daydream.git.repo import GitRepo, decode_diff, is_runtime_artifact, literal, require_confined

if TYPE_CHECKING:
    from collections.abc import Iterator, Mapping, Sequence

    from daydream.immutable_review import ImmutableReviewInput

MAX_BLOB_BYTES = 8 * 1024 * 1024
_MAX_SOURCE_BYTES = 256 * 1024 * 1024
_MAX_OBJECT_BYTES = 2 * 1024 * 1024 * 1024
_MAX_FILES = 100_000
_RERUN = "source changed during capture; stop concurrent writers and rerun the review"
_REGULAR = frozenset({"100644", "100755"})
_DIFF = ("diff", "--no-ext-diff", "--no-textconv", "--no-color", "--src-prefix=a/", "--dst-prefix=b/")
_EXCLUDES = ("--", ".", ":(exclude).daydream", ":(exclude).review-output.md")
_EMPTY_TREE = {40: "4b825dc642cb6eb9a060e54bf8d69288fbee4904",
               64: "6ef19b41225c5369f1c104d45d8d85efa9b057b53b14b4b9b939dd74decc5321"}
_SYNTHETIC = {f"GIT_{who}_{key}": value for who in ("AUTHOR", "COMMITTER")
              for key, value in (("NAME", "Daydream"), ("EMAIL", "source@daydream.invalid"), ("DATE", "@0 +0000"))}


class _Unstable(GitError):
    pass


def inert_env(home: Path, *, base: Mapping[str, str] | None = None, git_dir: Path | None = None,
              work_tree: Path | None = None) -> dict[str, str]:
    """A clean Git environment: only ``PATH`` survives from ``base``; storage may be named explicitly."""
    env = {
        "PATH": (os.environ if base is None else base).get("PATH", os.defpath), "HOME": str(home),
        "XDG_CONFIG_HOME": str(home / ".inert-config"), "GIT_CONFIG_NOSYSTEM": "1",
        "GIT_CONFIG_GLOBAL": os.devnull, "GIT_NO_REPLACE_OBJECTS": "1", "GIT_TERMINAL_PROMPT": "0",
        "GIT_ATTR_NOSYSTEM": "1", "LC_ALL": "C",
    }
    if git_dir is not None:
        env |= {"GIT_DIR": str(git_dir), "GIT_WORK_TREE": str(work_tree or git_dir.parent)}
    return env


def _init(root: Path, sha: str, base: Mapping[str, str] | None = None) -> GitRepo:
    root.mkdir(mode=0o700, parents=True, exist_ok=True)
    git = GitRepo(root, inert_env(root, base=base))
    algorithm = "sha256" if len(sha) == 64 else "sha1"
    git.run("init", "--quiet", "--template=", f"--object-format={algorithm}", ".", check="git init failed")
    (root / ".git" / "info").mkdir()
    (root / ".git" / "info" / "exclude").write_text(".daydream/\n.review-output.md\n")
    return git


def _copy_objects(common: Path, git_dir: Path) -> None:
    """Copy a bounded object store (and shallow boundary); alternates and symlinks are refused."""
    objects = common / "objects"
    if (objects / "info" / "alternates").exists() and (objects / "info" / "alternates").read_bytes().strip():
        raise GitError("source object alternates are unsupported")
    paths = [Path(directory) / name for directory, dirs, files in os.walk(objects) for name in (*dirs, *files)]
    if any(path.is_symlink() or not (path.is_dir() or path.is_file()) for path in paths):
        raise GitError("source object storage must hold only directories and bounded regular files")
    files = [path for path in paths if path.is_file()]
    if len(files) > _MAX_FILES or sum(path.lstat().st_size for path in files) > _MAX_OBJECT_BYTES:
        raise SourceTooLargeError("source object population exceeds the supported size")
    shutil.copytree(objects, git_dir / "objects", dirs_exist_ok=True)
    if (common / "shallow").exists():
        shutil.copyfile(common / "shallow", git_dir / "shallow")


def _inventory(git: GitRepo, revision: str, max_blob: int = _MAX_SOURCE_BYTES) -> list[tuple[str, str, str]]:
    """Bounded ``(mode, oid, path)`` entries of a commit; size limits apply to blobs only."""
    entries = git.entries("ls-tree", "-r", "-l", revision)
    if len(entries) > _MAX_FILES or sum(entry.size or 0 for entry in entries) > _MAX_SOURCE_BYTES or any(
            (entry.size or 0) > max_blob for entry in entries):
        raise SourceTooLargeError("source files exceed the supported size or count")
    return [(entry.mode, entry.oid, entry.path) for entry in entries]


def read_blob(git: GitRepo, revision: str, path: str) -> CapturedFile:
    """Classify one exact path at a full commit ID, reading bytes only for bounded regular blobs."""
    if not FULL_SHA_RE.fullmatch(revision):
        raise GitError("invalid frozen source revision")
    if not path or path.startswith("/") or "\\" in path or "\0" in path or {"", ".", ".."} & set(path.split("/")):
        raise FrozenSourceRejected("invalid frozen source selector")
    found = [e for e in git.entries("ls-tree", "-l", revision, "--", literal(path)) if e.path == path]
    if not found or found[0].mode not in _REGULAR:
        under = found if found else git.entries("ls-tree", revision, "--", literal(path + "/"))
        return MissingSource(absent=not under)
    if ((entry := found[0]).size or 0) > MAX_BLOB_BYTES:
        return TooLargeSource(oid=entry.oid, size=entry.size or 0)
    body = git.run("cat-file", "blob", entry.oid, retries=2, check="frozen source blob unavailable").stdout
    try:
        body.decode("utf-8")
    except UnicodeDecodeError:
        return BinarySource(oid=entry.oid, content=body)
    return TextSource(oid=entry.oid, content=body)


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

    def revision_for(self, side: str) -> str:
        """The identity label refs use: base for ``old``; captured working identity or head for ``new``."""
        if side not in {"old", "new"}:
            raise FrozenSourceRejected("invalid captured source side")
        return self.base_sha if side == "old" else self.source_id or self.head_sha

    def read(self, side: str, path: str) -> CapturedFile:
        self.revision_for(side)
        return read_blob(self.git, self.base_sha if side == "old" else self.revision, path)

    def validate(self) -> None:
        """Reject reviewed-tree or storage changes; ignored output passes only under the accepted rules."""
        try:
            metadata = _metadata(self.git)
        except OSError as exc:
            raise GitError("isolated source storage is unavailable") from exc
        if metadata != self._metadata:
            raise GitError("isolated source Git metadata integrity failed")
        status = self.git.run(f"--attr-source={_EMPTY_TREE[len(self.head_sha)]}", "status", "--porcelain=v1", "-z",
                              "--untracked-files=all", "--ignored=matching", "--ignore-submodules=all",
                              check="isolated source status unavailable").stdout
        changed = sorted(os.fsdecode(item[3:]) for item in status.split(b"\0") if item and (
            not item.startswith(b"!! ") or item.rstrip(b"/").rsplit(b"/", 1)[-1] in {b"!! .gitignore", b".gitignore"}))
        # Metadata-only entries (skip-worktree) are never materialized; anything at their path is a change.
        changed += [os.fsdecode(path) for flag, _, path in (record.partition(b"\t") for record in metadata[-1]
                    .split(b"\0")) if flag[:2] == b"S " and os.path.lexists(self.root / os.fsdecode(path))]
        if changed:
            raise GitError(f"captured native source population changed at {changed[0]!r}")


def _storage(git: GitRepo) -> Path:
    return Path(git.env["GIT_DIR"]) if git.env and "GIT_DIR" in git.env else git.root / ".git"


def _metadata(git: GitRepo) -> tuple[bytes, ...]:
    """Storage files plus the index inventory with its flags (stat refreshes may rewrite the index)."""
    flags = git.run("ls-files", "-t", "-v", "--stage", "-z", check="isolated index unavailable").stdout
    return (*((_storage(git) / name).read_bytes() for name in ("HEAD", "config", "info/exclude")), flags)


def _nul(paths: Sequence[str]) -> bytes:
    return b"".join(os.fsencode(path) + b"\0" for path in paths)


def _materialize(git: GitRepo, revision: str, *, symlinks: bool = False, write: bool = True) -> None:
    """Check out raw blobs of ``revision`` with no attributes; unwritten entries become skip-worktree."""
    inventory = _inventory(git, revision)
    git.run("read-tree", revision, check="isolated read-tree failed")
    written = {p for mode, _, p in inventory if mode in _REGULAR or ((symlinks or not write) and mode == "120000")}
    if write:
        git.run(f"--attr-source={_EMPTY_TREE[len(revision)]}", "checkout-index", "-z", "--stdin",
                input=_nul(sorted(written)), check="isolated checkout failed")
    if hidden := [p for _, _, p in inventory if p not in written]:
        git.run("update-index", "-z", "--skip-worktree", "--stdin", input=_nul(hidden), check="index update failed")
    (_storage(git) / "HEAD").write_text(revision + "\n")


def _accept(git: GitRepo, base: str, head: str, revision: str, *, exclude: Sequence[str] | None,
            write: bool = True) -> IsolatedRepo:
    """Materialize ``revision`` (or adopt a tree in place) and freeze its diff; ``exclude=None`` is the
    immutable form, exactly as ``immutable_review_diff`` computes it."""
    _materialize(git, revision, write=write)
    paths = ["--"] if exclude is None else [*_EXCLUDES, *(f":(exclude){path}" for path in exclude)]
    diff = decode_diff(git.run(f"--attr-source={revision}", *_DIFF, base, revision, *paths,
                               check="isolated source diff unavailable").stdout)
    if len(diff) > _MAX_SOURCE_BYTES:
        raise SourceTooLargeError("review diff exceeds the supported size")
    files = git.paths("diff", "--name-only", base, revision, *paths)
    source_id = None if revision == head else hashlib.sha256(json.dumps(
        {"version": 2, "base": base, "revision": revision, "exclude": list(exclude or ())}).encode()).hexdigest()
    accepted = IsolatedRepo(git.root, git, base, head, revision, diff, tuple(files), source_id, _metadata(git))
    accepted.validate()
    return accepted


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
    if len(selected) > _MAX_FILES:
        raise SourceTooLargeError("captured source file count exceeds the supported size")
    return selected, {e.path: e.oid for e in index if e.mode == "160000"}


def _native_entry(git: GitRepo, source: Path, path: str, gitlinks: Mapping[str, str]) -> tuple[str, str] | None:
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
    mode = "100755" if info.st_mode & stat.S_IXUSR else "100644"
    oid = git.run("hash-object", "-w", "--no-filters", "--", str(absolute), check="hash failed").stdout
    return mode, oid.decode().strip()


def _local_revision(git: GitRepo, source: Path, head_sha: str) -> str:
    """Commit the stable working tree (raw bytes, no filters) as a deterministic child of HEAD."""
    user = GitRepo(source)
    if user.head_sha() != head_sha:
        raise _Unstable(_RERUN)
    population, gitlinks = _population(user)
    before = {path: _fingerprint(source / path) for path in population}
    if sum((source / p).lstat().st_size for p, fp in before.items() if fp and stat.S_ISREG(fp[0])) > _MAX_SOURCE_BYTES:
        raise SourceTooLargeError("captured source population exceeds the supported 256 MiB limit")
    lines = []
    for path in population:
        entry = _native_entry(git, source, path, gitlinks)
        if entry is not None:
            lines.append(f"{entry[0]} {entry[1]}\t{path}".encode("utf-8", "surrogateescape") + b"\0")
    if _population(user)[0] != population or user.head_sha() != head_sha or any(
            _fingerprint(source / path) != fingerprint for path, fingerprint in before.items()):
        raise _Unstable(_RERUN)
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
            git = _init(destination, head_sha)
            _copy_objects(source_git_dir(source)[1], destination / ".git")
            _require_commits(git, base_sha, head_sha)
            _refuse_tracked_artifacts(git, base_sha, head_sha)
            revision = _local_revision(git, source, head_sha) if local else head_sha
            return _accept(git, base_sha, head_sha, revision, exclude=scope)
        except _Unstable as exc:
            shutil.rmtree(destination)
            if attempt == 2:
                raise SnapshotPreparationError(_RERUN) from exc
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


def _restore_identity(git: GitRepo, local: Mapping[str, Any], bundle: bytes | None) -> None:
    """Populate storage from a frozen bundle, then prove every captured identity before any tree is used."""
    if bundle is not None:
        frozen = _storage(git) / "input.bundle"
        frozen.write_bytes(bundle)
        heads = set(git.read("bundle", "list-heads", str(frozen), check="bundle unreadable").splitlines())
        if local["kind"] == "synthetic" and heads != {f"{local['comparison_base_sha']} refs/heads/base",
                                                      f"{local['head_sha']} refs/heads/head"}:
            raise GitError("immutable synthetic bundle must advertise exactly base and head")
        git.run("bundle", "unbundle", str(frozen), check="bundle unbundle failed")
        frozen.unlink()
    objects = _objects(git)
    git.run("fsck", "--full", "--strict", "--no-reflogs", "--no-dangling", check="immutable source fsck failed")
    _require_commits(git, local["head_sha"], local["requested_base_sha"], local["comparison_base_sha"])
    if git.read("merge-base", local["requested_base_sha"], local["head_sha"]) != local["comparison_base_sha"]:
        raise GitError("immutable comparison does not match the local merge base")
    for commit, tree in (("head_sha", "head_tree_sha"), ("comparison_base_sha", "comparison_tree_sha")):
        _inventory(git, local[commit], MAX_BLOB_BYTES)
        if git.read("rev-parse", f"{local[commit]}^{{tree}}") != local[tree]:
            raise GitError("immutable source tree identity mismatch")
    commits = [name for name, kind, _ in objects if kind == "commit"]
    if local["kind"] == "synthetic" and sorted(commits) != sorted({local["comparison_base_sha"], local["head_sha"]}):
        raise GitError("immutable synthetic bundle contains extra commit history")


def _bundle_bytes(local: Mapping[str, Any], bundle: Path | None) -> bytes | None:
    if (local["bundle_sha256"] is None) != (bundle is None):
        raise GitError("immutable frozen bundle evidence is missing or unexpected")
    data = None if bundle is None else bundle.read_bytes()
    if data is not None and hashlib.sha256(data).hexdigest() != local["bundle_sha256"]:
        raise GitError("immutable frozen bundle digest mismatch")
    return data


def materialize_immutable_source(identity: ImmutableReviewInput, bundle: Path, destination: Path, *,
                                 environment: Mapping[str, str] | None = None) -> None:
    """Verify a frozen bundle, then write only its head tree (raw blobs, modes, symlinks) plus an empty ``.git``."""
    local = identity.to_dict()["materialization"]
    data = _bundle_bytes(local, bundle)
    created = not (destination.exists() or destination.is_symlink())
    if not created and (destination.is_symlink() or not destination.is_dir() or any(destination.iterdir())):
        raise GitError("immutable materialization destination must be absent or an empty directory")
    destination.mkdir(exist_ok=True)
    try:
        with tempfile.TemporaryDirectory(prefix="daydream-immutable-materialize-") as directory:
            storage = Path(directory)
            _init(storage, local["head_sha"], environment)
            git = GitRepo(destination, inert_env(storage, base=environment, git_dir=storage / ".git",
                                                 work_tree=destination))
            _restore_identity(git, local, data)
            _materialize(git, local["head_sha"], symlinks=True)
        (destination / ".git").mkdir()
    except BaseException:
        shutil.rmtree(destination)
        if not created:
            destination.mkdir()
        raise


def immutable_review_diff(repo: Path, base_sha: str, head_sha: str) -> str:
    """The review diff of two full commits, reading only ``repo``'s objects under inert configuration."""
    if not (FULL_SHA_RE.fullmatch(base_sha) and FULL_SHA_RE.fullmatch(head_sha)):
        raise GitError("immutable diff requires full commit IDs")
    common = source_git_dir(repo)[1] if (repo / ".git").exists() else repo
    with tempfile.TemporaryDirectory(prefix="daydream-immutable-diff-") as directory:
        git = _init(Path(directory), head_sha)
        (Path(directory) / ".git/objects/info/alternates").write_text(f"{(common / 'objects').resolve()}\n")
        _objects(git)
        diff = decode_diff(git.run(f"--attr-source={head_sha}", *_DIFF, base_sha, head_sha, "--",
                                   check="immutable review diff unavailable").stdout)
    if len(diff) > _MAX_SOURCE_BYTES:
        raise SourceTooLargeError("immutable review diff exceeds the supported size")
    return diff


@contextmanager
def prepare_immutable_source(source: Path, identity: ImmutableReviewInput, destination: Path, *,
                             bundle: Path | None = None,
                             environment: Mapping[str, str] | None = None) -> Iterator[IsolatedRepo]:
    """Prove the supplied identity and yield the reviewed isolated source; storage is removed on exit.

    With a bundle, ``source`` must be exactly the tree ``materialize_immutable_source`` wrote and is
    reviewed in place. Without one, the operator checkout supplies objects and refs (read under the
    inert environment), must hold the head tree's raw bytes, and a private copy is reviewed.
    """
    local, marker = identity.to_dict()["materialization"], source / ".git"
    data = _bundle_bytes(local, bundle)
    try:
        _init(destination, local["head_sha"], environment)
        work_tree = source if bundle is not None else destination
        git = GitRepo(work_tree, inert_env(destination, base=environment, git_dir=destination / ".git",
                                           work_tree=work_tree))
        if bundle is None:
            git_dir, common = source_git_dir(source)
            _copy_objects(common, destination / ".git")
            if source_head(git_dir, common) != local["head_sha"]:
                raise GitError("immutable source checkout HEAD differs from requested local head")
        _restore_identity(git, local, data)
        if bundle is None:
            checkout = GitRepo(source, {**git.env, "GIT_WORK_TREE": str(source)} if git.env else None)
            checkout.run("read-tree", local["head_sha"], check="immutable source head unavailable")
            attrs = f"--attr-source={_EMPTY_TREE[len(local['head_sha'])]}"
            checkout.run(attrs, "update-index", "-q", "--refresh", "--ignore-submodules")
            if checkout.run(attrs, "diff-files", "--quiet", "--ignore-submodules=all").returncode != 0:
                raise GitError("immutable source checkout differs from captured raw bytes or modes")
        elif marker.is_symlink() or not marker.is_dir() or any(marker.iterdir()):
            raise GitError("an in-place source must be the tree materialize_immutable_source writes")
        isolated = _accept(git, local["comparison_base_sha"], local["head_sha"], local["head_sha"],
                           exclude=None, write=bundle is None)
        if hashlib.sha256(isolated.diff.encode()).hexdigest() != local["review_diff_key"]:
            raise GitError("immutable review diff identity mismatch")
        yield isolated
    finally:
        shutil.rmtree(destination, ignore_errors=True)

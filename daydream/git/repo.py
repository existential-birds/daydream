"""Explicit Git repositories: one subprocess runner and every local query or mutation.

``GitRepo(root, env=...)`` names the environment each command runs with; ``None``
inherits the parent process. Reads retry timeouts; mutations never replay.
"""

from __future__ import annotations

import base64
import os
import re
import selectors
import subprocess
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING

from daydream.git.models import (
    FULL_SHA_RE,
    BranchNotFoundError,
    GitError,
    GitTimeoutError,
    PathAbsentError,
    SourceTooLargeError,
)
from daydream.redaction import redact_text
from daydream.repository_paths import git_observed_path_is_confined

if TYPE_CHECKING:
    from collections.abc import Mapping, Sequence

_ABSENT_RE = re.compile(r"does not exist in|exists on disk, but not in")
RUNTIME_ARTIFACTS = (".daydream", ".review-output.md")


def literal(path: str) -> str:
    return f":(literal){path}"


def is_runtime_artifact(path: str) -> bool:
    return path == RUNTIME_ARTIFACTS[0] or path.startswith(".daydream/") or path == RUNTIME_ARTIFACTS[1]


def decode_diff(raw: bytes, *, strict: bool = False) -> str:
    """Read a diff as reviewers see it, with universal newlines: invalid UTF-8 shows as U+FFFD (or raises)."""
    return raw.decode("utf-8", errors="strict" if strict else "replace").replace("\r\n", "\n").replace("\r", "\n")


@dataclass(frozen=True)
class Entry:
    """One ``ls-tree`` (mode type oid [size]) or ``ls-files --stage`` (mode oid stage) record."""
    mode: str
    oid: str
    path: str
    size: int | None = None
    stage: str = "0"


def parse_entries(raw: bytes) -> list[Entry]:
    """Parse NUL-delimited tree or index records, the only listing parser."""
    entries = []
    for record in filter(None, raw.split(b"\0")):
        meta, sep, name = record.partition(b"\t")
        fields = meta.decode("ascii").split()
        if not sep or len(fields) not in (3, 4):
            raise GitError("git returned a malformed tree or index entry")
        mode, kind, third, *size = fields
        tree = kind in {"blob", "tree", "commit"}
        entries.append(Entry(mode, third, os.fsdecode(name), int(size[0]) if size and size[0].isdigit() else None)
                       if tree else Entry(mode, kind, os.fsdecode(name), stage=third))
    return entries


def _drain(proc: subprocess.Popen[bytes], limit: int, timeout: float, check: str) -> tuple[bytes, bytes]:
    """Read stdout and stderr to their end, holding both to one byte limit and one deadline, and reap the process."""
    deadline = time.monotonic() + timeout
    assert proc.stdout is not None
    assert proc.stderr is not None
    output, errors = bytearray(), bytearray()
    with selectors.DefaultSelector() as streams:
        streams.register(proc.stdout, selectors.EVENT_READ, output)
        streams.register(proc.stderr, selectors.EVENT_READ, errors)
        while streams.get_map():
            remaining = deadline - time.monotonic()
            if remaining <= 0 or not (ready := streams.select(remaining)):
                raise subprocess.TimeoutExpired(proc.args, timeout)
            for key, _ in ready:
                chunk = os.read(key.fd, min(1024 * 1024, limit + 1 - len(output) - len(errors)))
                key.data.extend(chunk)
                if not chunk:
                    streams.unregister(key.fileobj)
                if len(output) + len(errors) > limit:
                    raise SourceTooLargeError(f"{check}: output exceeds the supported size")
    proc.wait(max(0.0, deadline - time.monotonic()))
    return bytes(output), bytes(errors)


@dataclass(frozen=True)
class GitRepo:
    """One repository root and the exact environment its commands run with (``None`` inherits)."""
    root: Path
    env: Mapping[str, str] | None = field(default=None, repr=False)

    # --- process boundary ----------------------------------------------------------------

    def run(self, *args: str, input: bytes | None = None, timeout: float | None = 30,
            retries: int = 0, check: str | None = None) -> subprocess.CompletedProcess[bytes]:
        """Run ``git`` from the root; ``check`` names the failure and raises on nonzero exit."""
        for attempt in range(retries + 1):
            try:
                proc = subprocess.run(
                    ["git", *args], cwd=self.root, env=self.env, input=input, capture_output=True,
                    timeout=timeout, check=False,
                )
            except subprocess.TimeoutExpired as exc:
                if attempt == retries:
                    raise GitTimeoutError(f"git {args[0]} timed out after {timeout}s ({retries + 1} attempts)") from exc
                continue
            except OSError as exc:
                raise GitError(f"git {args[0]} failed: {type(exc).__name__}") from exc
            if check is not None and proc.returncode != 0:
                raise GitError(f"{check}: {redact_text(os.fsdecode(proc.stderr).strip())}")
            return proc
        raise AssertionError("unreachable")

    def run_bounded(self, *args: str, limit: int, check: str, timeout: float = 30) -> bytes:
        """The output of ``git``, stopped as soon as its output and errors together pass ``limit`` bytes."""
        try:
            with subprocess.Popen(["git", *args], cwd=self.root, env=self.env, stdin=subprocess.DEVNULL,
                                  stdout=subprocess.PIPE, stderr=subprocess.PIPE) as proc:
                try:
                    output, errors = _drain(proc, limit, timeout, check)
                except BaseException:  # As subprocess.run does: leaving the block waits for Git to exit.
                    proc.kill()
                    raise
        except subprocess.TimeoutExpired as exc:
            raise GitTimeoutError(f"{check}: git timed out after {timeout}s") from exc
        except OSError as exc:
            raise GitError(f"{check}: {type(exc).__name__}") from exc
        if proc.returncode != 0:
            raise GitError(f"{check}: {redact_text(os.fsdecode(errors).strip())}")
        return output

    def read(self, *args: str, check: str | None = None, timeout: float = 30) -> str:
        """Run a retried read and return stripped text; failure raises only with ``check``."""
        return self.run(*args, timeout=timeout, retries=2, check=check).stdout.decode("utf-8", "replace").strip()

    def ok(self, *args: str) -> bool:
        return self.run(*args, retries=2).returncode == 0

    def paths(self, command: str, *args: str, check: str = "git path enumeration failed") -> list[str]:
        return [os.fsdecode(item) for item in self.run(command, "-z", *args, retries=2, check=check).stdout.split(b"\0")
                if item]

    def entries(self, command: str, *args: str) -> list[Entry]:
        return parse_entries(self.run(command, "-z", *args, retries=2, check=f"git {command} failed").stdout)

    # --- identity and references ---------------------------------------------------------

    def sha(self, ref: str) -> str | None:
        """Resolve a commit to its full id; leading-dash, missing and non-commit refs are None."""
        if ref.startswith("-"):
            return None
        proc = self.run("rev-parse", "--verify", "--quiet", f"{ref}^{{commit}}", retries=2)
        out = proc.stdout.decode().strip()
        return out if proc.returncode == 0 and FULL_SHA_RE.fullmatch(out) else None

    def head_sha(self) -> str:
        sha = self.sha("HEAD")
        if sha is None:
            raise GitError(f"cannot resolve HEAD in {self.root}")
        return sha

    def branch_exists(self, name: str) -> bool:
        return self.ok("rev-parse", "--verify", f"refs/heads/{name}") or self.ok(
            "rev-parse", "--verify", f"refs/remotes/origin/{name}")

    def ref_exists(self, ref: str) -> bool:
        return self.branch_exists(ref) or self.sha(ref) is not None

    def current_branch(self) -> str | None:
        return self.read("branch", "--show-current", check=f"cannot read current branch in {self.root}") or None

    def symbolic_head(self, *, strict: bool = False) -> str | None:
        """The short branch HEAD names, or None when detached."""
        proc = self.run("symbolic-ref", "--quiet", "HEAD", retries=2)
        ref = proc.stdout.decode().rstrip("\n")
        if proc.returncode == 0 and ref.startswith("refs/heads/"):
            return ref.removeprefix("refs/heads/")
        if strict and (proc.returncode not in (0, 1) or ref):
            raise GitError(f"cannot resolve symbolic HEAD in {self.root}")
        return None

    def is_unborn_head(self) -> bool:
        branch = self.symbolic_head(strict=True)
        if branch is not None and not self.ok("show-ref", "--verify", "--quiet", f"refs/heads/{branch}"):
            return True
        self.head_sha()
        return False

    def default_branch(self) -> str:
        """``origin/HEAD``, then local ``main``, then ``master``."""
        origin = self.read("symbolic-ref", "refs/remotes/origin/HEAD")
        if origin:
            return origin.rsplit("/", 1)[-1]
        for candidate in ("main", "master"):
            if self.ok("rev-parse", "--verify", f"refs/heads/{candidate}"):
                return candidate
        raise BranchNotFoundError(f"no default branch (origin/HEAD, main, master) found in {self.root}")

    def is_ancestor(self, ancestor: str, descendant: str = "HEAD") -> bool:
        return not (ancestor + descendant).startswith("-") and not descendant.startswith("-") and self.ok(
            "merge-base", "--is-ancestor", ancestor, descendant)

    def upstream_ahead_count(self, branch: str) -> int:
        """Commits the branch's upstream has that the branch lacks; unavailable is zero."""
        upstream = self.read("rev-parse", "--abbrev-ref", "--symbolic-full-name", f"{branch}@{{upstream}}")
        counts = self.read("rev-list", "--left-right", "--count", f"{branch}...{upstream}").split()
        return int(counts[1]) if upstream and len(counts) == 2 and counts[1].isdigit() else 0

    def merge_base(self, base: str, head: str = "HEAD") -> str | None:
        """Merge-base preferring an upstream that is ahead of the local base (avoids stale bases)."""
        if self.sha(head) is None or self.sha(base) is None:
            return None
        if self.upstream_ahead_count(base) > 0:
            base = self.read("rev-parse", "--abbrev-ref", "--symbolic-full-name", f"{base}@{{upstream}}")
        return self.read("merge-base", head, base) or None

    def preferred_base(self, base: str) -> str:
        return f"origin/{base}" if self.ok("rev-parse", "--verify", f"refs/remotes/origin/{base}") else base

    def resolve_diff_merge_base(self, base: str, head_sha: str) -> str:
        """Pin both commits, preferring ``origin/<base>``, before the merge-base ``diff`` uses."""
        head, preferred = self.sha(head_sha), self.sha(self.preferred_base(base))
        if head is None or preferred is None:
            raise GitError("branch-focus diff base or head cannot be resolved")
        merge = self.read("merge-base", head, preferred)
        if FULL_SHA_RE.fullmatch(merge) is None:
            raise GitError("branch-focus diff merge-base cannot be resolved")
        return merge

    def resolve_pr_merge_base(self, remote_refs: Sequence[str], local_ref: str, head_sha: str) -> str:
        """The exact PR head's merge-base against agreeing remote base refs, else the local base."""
        if self.sha(head_sha) != head_sha.lower():
            raise GitError(f"exact PR head {head_sha[:120]!r} is not a local commit in {self.root}")
        refs = sorted(set(remote_refs))
        for ref, prefix in ((local_ref, "refs/heads/"), *((ref, "refs/remotes/") for ref in refs)):
            if not ref.startswith(prefix) or not self.ok("check-ref-format", ref):
                raise GitError(f"invalid PR base ref {ref[:120]!r} in {self.root}")
        bases = {self.read("merge-base", ref, head_sha) for ref in refs if self.sha(ref)}
        if not bases:
            bases = {self.read("merge-base", local_ref, head_sha)} if self.sha(local_ref) else set()
        if len(bases) > 1:
            raise GitError(f"matching PR base remotes disagree in {self.root}; fetch/align the base remote refs")
        merge = next(iter(bases), "")
        if FULL_SHA_RE.fullmatch(merge) is None:
            raise GitError(f"no merge-base for PR head {head_sha} and base {local_ref} in {self.root}")
        return merge

    def validate_branch_name(self, name: str) -> None:
        if not self.ok("check-ref-format", "--branch", name):
            raise GitError(f"invalid branch name {name[:120]!r} in {self.root}")

    def remote_url(self, remote: str = "origin") -> str | None:
        """One unambiguous fetch URL; absent, multiple or unreadable values are None."""
        try:
            urls = self.read("config", "--get-all", f"remote.{remote}.url").splitlines()
        except GitError:
            return None
        return urls[0] if len(urls) == 1 and urls[0] else None

    def remote_urls(self) -> dict[str, str]:
        names = self.read("remote", check=f"cannot list remotes in {self.root}").splitlines()
        urls = {name: self.read("config", "--get", f"remote.{name}.url") for name in names}
        if missing := [name for name, url in urls.items() if not url]:
            raise GitError(f"remote {missing[0]!r} has no readable fetch URL in {self.root}")
        return urls

    def remote_contains_commit(self, branch: str, sha: str, *, remote: str = "origin") -> bool:
        listing = self.read("ls-remote", remote, f"refs/heads/{branch}", check=f"git ls-remote {remote} failed")
        return any(line.split()[0] == sha for line in listing.splitlines() if line.strip())

    def git_path(self, name: str) -> Path:
        path = self.read("rev-parse", "--path-format=absolute", "--git-path", name, check="cannot resolve Git path")
        return Path(path).resolve()

    def git_dirs(self) -> tuple[Path, Path]:
        """The canonical ``(git_dir, git_common_dir)`` pair."""
        lines = self.read("rev-parse", "--path-format=absolute", "--git-dir", "--git-common-dir",
                          check=f"cannot resolve Git directories in {self.root}").splitlines()
        return Path(lines[0]).resolve(strict=True), Path(lines[1]).resolve()

    def has_executable_pre_push_hook(self) -> bool:
        hook = self.git_path("hooks/pre-push")
        return hook.is_file() and os.access(hook, os.X_OK)

    # --- worktree queries ----------------------------------------------------------------

    def is_worktree_root(self) -> bool:
        """Whether the root is a worktree's top level, not a nested directory or bare repository."""
        top = self.read("rev-parse", "--show-toplevel") if self.root.is_dir() else ""
        return bool(top) and Path(top).resolve() == self.root.resolve()

    def assert_is_worktree(self) -> None:
        if not self.is_worktree_root():
            raise GitError(f"{self.root} is not a git worktree root; pass the worktree root")

    def ls_files(self) -> list[str]:
        return self.paths("ls-files")

    def tree_paths(self, ref: str) -> list[str]:
        return self.paths("ls-tree", "-r", "--name-only", ref)

    def untracked(self, *, ignored: bool = False) -> list[str]:
        return self.paths("ls-files", "--others", *(("--ignored",) if ignored else ()), "--exclude-standard")

    def search_files(self, roots: Sequence[str], *, include_ignored: bool = False) -> list[str]:
        """Tracked plus untracked paths under literal roots, honoring ignore rules unless expanded."""
        args = ["ls-files", "--cached", "--others", *(() if include_ignored else ("--exclude-standard",))]
        return list(dict.fromkeys(self.paths(*args, "--", *map(literal, roots))))

    def status_porcelain(self) -> str:
        return self.run("status", "--porcelain", retries=2, check=f"git status failed in {self.root}").stdout.decode()

    def has_worktree_edits(self, *, untracked: bool = False) -> bool:
        """Whether source files differ from HEAD, ignoring Daydream's runtime output."""
        return any(
            (untracked or not line.startswith("??"))
            and not all(is_runtime_artifact(path) for path in line[3:].split(" -> "))
            for line in self.status_porcelain().splitlines()
        )

    def changed_paths(self, *revs: str, untracked: bool = False, runtime_artifacts: bool = True) -> list[str]:
        """Exact NUL-delimited paths differing between revisions (or the worktree), optionally with untracked."""
        paths = self.paths("diff", "--name-only", *revs, "--", check=f"git diff --name-only {' '.join(revs)} failed")
        if untracked:
            paths += [p for p in self.untracked() if runtime_artifacts or not is_runtime_artifact(p)]
        return list(dict.fromkeys(paths))

    def confined_changed_paths(self, ref: str, *, runtime_artifacts: bool = True) -> list[str]:
        """Changed and untracked paths, each proven confined to the root (leaf symlinks allowed)."""
        paths = self.changed_paths(ref, untracked=True, runtime_artifacts=runtime_artifacts)
        for path in paths:
            require_confined(self.root, path, allow_leaf_symlink=True)
        return paths

    def tracked_path_collisions(self, *relatives: str) -> tuple[str, ...]:
        """Tracked entries equal to, inside, or containing any requested output path."""
        return tuple(sorted({
            path for path in self.ls_files() for rel in relatives
            if path == rel or path.startswith(f"{rel}/") or rel.startswith(f"{path}/")
        }))

    def check_ignore(self, path: str) -> bool:
        try:
            return self.run("check-ignore", "--quiet", path, timeout=5).returncode == 0
        except GitError:
            return False

    # --- content and history -------------------------------------------------------------

    def show(self, ref: str, path: str) -> bytes:
        """Raw bytes at a ref; only Git's absence diagnostic raises ``PathAbsentError``."""
        proc = self.run("show", f"{ref}:{path}", retries=2)
        if proc.returncode != 0:
            message = f"git show {ref}:{path} failed: {proc.stderr.decode(errors='replace').strip()}"
            raise (PathAbsentError if _ABSENT_RE.search(proc.stderr.decode(errors="replace")) else GitError)(message)
        return proc.stdout

    def diff(self, *revs: str, paths: Sequence[str] = (".",), args: Sequence[str] = (), strict: bool = False) -> str:
        """Decoded unified diff for revisions (or the worktree) restricted to pathspecs."""
        proc = self.run("diff", "--no-ext-diff", "--no-textconv", "--no-color", "--src-prefix=a/", "--dst-prefix=b/",
                        *args, *revs, "--", *paths, retries=2, check=f"git diff {' '.join(revs)} failed")
        return decode_diff(proc.stdout, strict=strict)

    def branch_diff(self, base: str, head: str = "HEAD", *, exclude: Sequence[str] = ()) -> str:
        """Three-dot committed diff against ``origin/<base>`` when present, plus tracked worktree edits."""
        paths = [".", *(f":(exclude){path.rstrip('/')}" for path in exclude)]
        return self.diff(f"{self.preferred_base(base)}...{head}", paths=paths) + self.diff(head, paths=paths)

    def log_shas(self, since: str, until: str) -> list[str] | None:
        """Full SHAs in ``since..until``; an unanswerable window is None, never an empty walk."""
        try:
            return self.read("log", "--pretty=%H", f"{since}..{until}", check="git log failed").split()
        except GitError:
            return None

    def staged_patch(self) -> bytes:
        return self.run("diff", "--cached", "--binary", retries=2, check="git diff --cached failed").stdout

    def stash_create(self) -> str | None:
        return self.run("stash", "create", check="git stash create failed").stdout.decode().strip() or None

    # --- mutations (never replayed) ------------------------------------------------------

    def fetch(self, remote: str = "origin") -> None:
        self.run("fetch", remote, check=f"git fetch {remote} failed in {self.root}")

    def update_refs(self, ref_oids: Mapping[str, str]) -> None:
        """Validate every pair, then write one atomic ``update-ref --stdin`` transaction."""
        for ref, oid in ref_oids.items():
            if (not FULL_SHA_RE.fullmatch(oid) or ref.startswith("-") or ref.endswith(".lock")
                    or any(ord(ch) <= 0x20 or ord(ch) == 0x7F for ch in ref)):
                raise GitError(f"invalid ref update {ref[:120]!r}")
        if ref_oids:
            lines = "".join(f"update {ref} {oid}\n" for ref, oid in ref_oids.items())
            self.run("update-ref", "--stdin", input=lines.encode(), check=f"git update-ref failed in {self.root}")

    def apply(self, patch: bytes, *flags: str) -> bool:
        """Apply a binary patch (``--cached``, ``--check``, ``--reverse``); ``--check`` answers instead of raising."""
        check = None if "--check" in flags else "git apply failed"
        return self.run("apply", "--binary", *flags, input=patch, check=check).returncode == 0

    def checkout_detach(self, sha: str) -> None:
        self.run("checkout", "--detach", sha, timeout=300, check=f"git checkout --detach {sha} failed in {self.root}")

    def create_branch(self, name: str) -> None:
        self.run("checkout", "-b", name, check=f"git checkout -b {name} failed in {self.root}")

    def checkout_branch(self, name: str) -> None:
        """Check out a local branch, or track ``origin/<name>``."""
        args = ("checkout", name) if self.ok("rev-parse", "--verify", f"refs/heads/{name}") else (
            "checkout", "-b", name, f"origin/{name}")
        self.run(*args, check=f"git checkout {name} failed in {self.root}")

    def stage_paths(self, paths: Sequence[Path]) -> None:
        if not paths:
            raise GitError("stage_paths requires at least one path")
        for path in paths:
            require_confined(self.root, path.as_posix())
        self.run("--literal-pathspecs", "add", "--", *(p.as_posix() for p in paths), check="git add failed")

    def commit_staged(self, message: str) -> None:
        """Commit the index with the user's hooks; a missing identity falls back to daydream's."""
        identity = () if self.ok("config", "user.email") and self.ok("config", "user.name") else (
            "-c", "user.email=daydream@localhost", "-c", "user.name=daydream")
        self.run(*identity, "commit", "-m", message, timeout=None, check=f"git commit failed in {self.root}")

    def push_branch(self, branch: str, *, remote: str = "origin") -> None:
        """Push with upstream tracking and the user's pre-push hook."""
        self.run("push", "-u", remote, branch, timeout=None, check=f"git push -u {remote} {branch} failed")

    def worktree_add(self, path: Path, ref: str) -> None:
        self.run("worktree", "add", "--detach", str(path), ref, check=f"git worktree add {path} failed")

    def worktree_remove(self, path: Path) -> None:
        """Force-remove a linked worktree; Git still refuses a locked one."""
        self.run("worktree", "remove", "--force", str(path), check=f"git worktree remove {path} failed")


def require_confined(root: Path, path: str, *, allow_leaf_symlink: bool = False) -> None:
    """Refuse a Git-observed path that escapes the root through ``..`` or a symlinked parent."""
    if not git_observed_path_is_confined(root, path, allow_leaf_symlink=allow_leaf_symlink):
        raise GitError("Git-observed path is not confined to the repository")


def clone(url: str, target: Path, *, token: str | None = None, blobless: bool = False,
          no_local: bool = False, timeout: float = 300) -> None:
    """Clone without prompts; a token travels in ``GIT_CONFIG_*`` env values, never argv or URL."""
    env = {**os.environ, "GIT_TERMINAL_PROMPT": "0"}
    if token:
        basic = base64.b64encode(f"x-access-token:{token}".encode()).decode()
        env |= {"GIT_CONFIG_COUNT": "1", "GIT_CONFIG_KEY_0": "http.extraHeader",
                "GIT_CONFIG_VALUE_0": f"Authorization: Basic {basic}"}
    flags = [*(["--filter=blob:none"] if blobless else []), *(["--no-local"] if no_local else [])]
    GitRepo(Path.cwd(), env).run("clone", *flags, url, str(target), timeout=timeout,
                                 check=f"git clone {redact_text(url)} failed")

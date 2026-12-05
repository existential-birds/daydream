"""Bounded retrieval of regular-file content from a captured Git revision."""

from __future__ import annotations

import os
import re
from pathlib import Path, PurePosixPath

from daydream.git_ops import process, queries
from daydream.git_ops.models import GitError
from daydream.repository_paths import git_observed_path_is_confined


class FrozenSourceRejected(GitError):
    """A selected path/blob violates the frozen-source policy; another selection can resolve it."""


def _validate_commit(repo: Path, revision: str) -> None:
    if not re.fullmatch(r"[0-9a-f]{40}|[0-9a-f]{64}", revision):
        raise GitError("committed source requires a full commit ID")
    resolved = process._run_git(
        repo, ["rev-parse", "--verify", f"{revision}^{{commit}}"],
        error_context="committed source revision unavailable",
    )
    if resolved.stdout.strip() != revision:
        raise GitError("committed source revision is not a commit ID")


def validate_committed_worktree(repo: Path, revision: str) -> None:
    """Reject native bytes changed by checkout transforms, even in a clean index."""
    _validate_commit(repo, revision)
    tree = process._run_git(
        repo, ["ls-tree", "-r", "-z", revision], capture_bytes=True,
        timeout=30, error_context="committed source inventory unavailable",
    )
    regular: list[tuple[str, bytes]] = []
    for entry in tree.stdout.split(b"\0"):
        if not entry:
            continue
        identity, _, raw_path = entry.partition(b"\t")
        mode, kind, oid = identity.split()
        if (mode, kind) in {(b"120000", b"blob"), (b"160000", b"commit")}:
            continue
        if mode not in {b"100644", b"100755"} or kind != b"blob":
            raise FrozenSourceRejected("committed source inventory has unsupported entry metadata")
        path = os.fsdecode(raw_path)
        if not git_observed_path_is_confined(repo, path) or not (repo / path).is_file():
            raise FrozenSourceRejected(f"committed source {path!r} is not a native regular file")
        regular.append((path, oid))
    # Bound argv size/count and never invoke a clean filter or write an object.
    for offset in range(0, len(regular), 32):
        batch = regular[offset:offset + 32]
        hashed = process._run_git(
            repo, ["hash-object", "--no-filters", "--", *(path for path, _ in batch)],
            capture_bytes=True, timeout=30, error_context="committed native source identity unavailable",
        ).stdout.splitlines()
        if len(hashed) != len(batch):
            raise FrozenSourceRejected("committed native source identities are incomplete")
        for (path, expected_oid), actual_oid in zip(batch, hashed, strict=True):
            if actual_oid != expected_oid:
                raise FrozenSourceRejected(
                    f"committed source {path!r} differs from its captured Git blob; "
                    "checkout filters or EOL conversion must preserve raw bytes for committed review"
                )


def frozen_source(repo: Path, revision: str, path: str) -> tuple[str, bytes]:
    """Resolve one regular blob at a full commit ID, refusing path/ref expansion."""
    relative = PurePosixPath(path)
    if not re.fullmatch(r'[0-9a-f]{40}|[0-9a-f]{64}', revision):
        raise GitError('invalid frozen source revision')
    if (not path or relative.is_absolute() or '..' in relative.parts or '\\' in path
            or '\x00' in path or path != relative.as_posix()):
        raise FrozenSourceRejected('invalid frozen source selector')
    entry = process._run_git(repo, ['ls-tree', '-z', revision, '--', path], capture_bytes=True,
                             timeout=30, error_context='frozen source identity unavailable')
    raw = entry.stdout if isinstance(entry.stdout, bytes) else entry.stdout.encode()
    records = [record for record in raw.split(b'\0') if record]
    if len(records) != 1:
        # show retains the existing typed absence/error distinction.
        queries.show(repo, revision, path)
        raise FrozenSourceRejected('frozen source is not a regular blob')
    identity, _, name = records[0].partition(b'\t')
    mode, kind, oid = identity.split()
    if mode not in {b'100644', b'100755'} or kind != b'blob' or name.decode() != path:
        raise FrozenSourceRejected('frozen source is not a regular blob')
    size = process._run_git(repo, ['cat-file', '-s', oid.decode()], timeout=30,
                            error_context='frozen source size unavailable')
    try:
        blob_size = int(size.stdout.strip())
    except ValueError as exc:
        raise GitError('frozen source size is malformed') from exc
    if blob_size > 8 * 1024 * 1024:
        raise FrozenSourceRejected('captured revision file exceeds the bounded retrieval limit')
    body = queries.show(repo, revision, path)
    if len(body) > 8 * 1024 * 1024:
        raise FrozenSourceRejected('captured revision file exceeds the bounded retrieval limit')
    return oid.decode(), body


def word_matches(repo: Path, revision: str, word: str, *,
                 per_file: int = 200) -> list[tuple[str, int, str]]:
    """Whole-word fixed-string lines of one full commit's tracked text files, as (path, line, text)."""
    if not re.fullmatch(r'[0-9a-f]{40}|[0-9a-f]{64}', revision):
        raise GitError('invalid frozen source revision')
    result = process._run_git(
        repo, ['grep', '-n', '-z', '-I', '-w', '-F', '--no-color', '--full-name', f'--max-count={per_file}',
               '-e', word, revision, '--'],
        capture_bytes=True, timeout=30, max_output_bytes=16 * 1024 * 1024)
    if result.returncode not in {0, 1}:  # Git exits 1 when nothing matches.
        raise GitError('frozen source search unavailable')
    prefix = f'{revision}:'
    matches: list[tuple[str, int, str]] = []
    for record in result.stdout.split(b'\n'):
        fields = record.split(b'\0', 2)
        if len(fields) != 3:
            continue
        path = os.fsdecode(fields[0]).removeprefix(prefix)
        matches.append((path, int(fields[1]), fields[2].decode('utf-8', 'replace')))
    return matches

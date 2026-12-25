"""The frozen canonical change, its complete review targets, their bounded dispatch batches, and the one
resolver of model evidence selectors against the planned sources and captured revision.

References correspond to frozen review inputs; they are never read receipts or proof of understanding.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import threading
from dataclasses import dataclass
from itertools import count
from typing import TYPE_CHECKING, Literal

from daydream import prompt_budget as inputs
from daydream.committed_review_model import (
    AssignedRef,
    AssignedSelector,
    FileTarget,
    HunkTarget,
    LineRange,
    ReviewTarget,
    SourceRef,
    SupportingRef,
    SupportingSelector,
)
from daydream.diff_parser import (
    MINUS_HEADER,
    PLUS_HEADER,
    chunk_diff_hunk,
    iter_diff_blocks,
    split_file_diff_hunks,
    unquote_git_path,
)
from daydream.git.models import FrozenSourceRejected, GitError, PathAbsentError, blob_bytes
from daydream.git.repo import GitRepo
from daydream.git.snapshot import read_blob
from daydream.host_tools import HostToolFatal, HostToolRejected
from daydream.redaction import redact_text
from daydream.repository_paths import git_observed_path_is_confined, is_test_path
from daydream.review_result import LocalSubject, WorktreeSubject, source_revision

if TYPE_CHECKING:
    from collections.abc import Callable, Iterable, Mapping, Sequence
    from pathlib import Path

    from daydream.committed_review_model import Side
    from daydream.git.models import CapturedFile
    from daydream.git.snapshot import IsolatedRepo
    from daydream.review_result import AnalyzedSubject

# A file or hunk payload over this splits into bounded targets; batches also align with the 32 KiB one-shot cap.
TARGET_MAX_BYTES = 24 * 1024
BATCH_MAX_BYTES = 32 * 1024
BATCH_MAX_FILES = 4
MAX_REFS_BYTES = 8192
_RENAME_FROM = re.compile(r"^rename from (.+)$", re.MULTILINE)
_SUPPORTING_HINT = "choose a confined UTF-8 regular file and a range inside its lines, or remove this selector"
type Hunk = tuple[int, int, int, int]


@dataclass(frozen=True)
class StageInputs:
    """One validated canonical patch, its complete target population and each target's exact diff."""

    canonical: inputs.CapturedInput
    text: str
    targets: tuple[ReviewTarget, ...]
    diffs: Mapping[str, str]
    captured: IsolatedRepo | None

    @classmethod
    def capture(cls, diff_path: Path, files: Iterable[str], captured: IsolatedRepo | None) -> StageInputs:
        """Bind the bytes read to their captured identity once, then plan every changed file's targets."""
        canonical = inputs.capture_diff_reference("canonical-diff", diff_path)
        text = captured.diff if captured is not None else None
        if text is None or hashlib.sha256(text.encode()).hexdigest() != canonical.sha256:
            text = diff_path.read_text(encoding="utf-8")
        if hashlib.sha256(text.encode()).hexdigest() != canonical.sha256:
            raise inputs.SanctionedInputUnavailable("canonical change bytes changed during preparation")
        planned = plan_targets(text, files)
        return cls(canonical, text, tuple(target for target, _ in planned),
                   {target.target_id: diff for target, diff in planned}, captured)

    def revalidate(self) -> None:
        """Refuse a captured source or canonical input that changed after capture."""
        if self.captured is not None:
            try:
                self.captured.validate()
            except (GitError, OSError) as exc:
                raise inputs.SanctionedInputUnavailable(f"captured source changed or is unavailable: {exc}") from exc
        if inputs.capture_diff_reference(self.canonical.label, self.canonical.path) != self.canonical:
            raise inputs.SanctionedInputUnavailable("sanctioned canonical diff changed after capture")

    def options(self) -> dict[str, AssignedRef]:
        return {ref.source_id: ref for target in self.targets for ref in target.source_options}

    def fits_inline_batch(self, target_ids: Sequence[str], *,
                          by_id: Mapping[str, ReviewTarget] | None = None) -> bool:
        """Whether *target_ids* fits within one inline batch's file-count and UTF-8 diff-byte bounds."""
        targets = {target.target_id: target for target in self.targets} if by_id is None else by_id
        return (len({targets[member].file for member in target_ids}) <= BATCH_MAX_FILES
                and sum(len(self.diffs[member].encode()) for member in target_ids) <= BATCH_MAX_BYTES)

    def batches(self, target_ids: Iterable[str], graph: Mapping[str, set[str]]) -> list[tuple[str, ...]]:
        """Pack targets into import-coupled batches within the file/byte bounds, isolating large test files."""
        by_id = {target.target_id: target for target in self.targets}
        isolated = self._isolated_test_targets()
        batches: list[list[str]] = []
        for unit in _components([by_id[target_id] for target_id in target_ids], graph):
            preferred: list[str] | None = None
            for target_id in unit:
                batch = self._batch_for(target_id, batches, by_id=by_id, isolated=isolated,
                                        preferred=preferred)
                if batch is None:
                    batch = [target_id]
                    batches.append(batch)
                else:
                    batch.append(target_id)
                preferred = batch
        return [tuple(batch) for batch in batches]

    def _batch_for(
        self, target_id: str, batches: list[list[str]], *, by_id: Mapping[str, ReviewTarget],
        isolated: frozenset[str], preferred: list[str] | None = None,
    ) -> list[str] | None:
        candidates = [*reversed(batches)]
        if preferred is not None:
            candidates.insert(0, preferred)
        return next((batch for batch in candidates
                     if self._fits_batch([*batch, target_id], by_id=by_id, isolated=isolated)), None)

    def _isolated_test_targets(self) -> frozenset[str]:
        sizes: dict[str, int] = {}
        for target in self.targets:
            sizes[target.file] = sizes.get(target.file, 0) + len(self.diffs[target.target_id].encode())
        return frozenset(target.target_id for target in self.targets
                         if is_test_path(target.file) and sizes[target.file] > TARGET_MAX_BYTES)

    def _fits_batch(self, candidate: Sequence[str], *, by_id: Mapping[str, ReviewTarget],
                    isolated: frozenset[str]) -> bool:
        if not self.fits_inline_batch(candidate, by_id=by_id):
            return False
        return not (any(member in isolated for member in candidate)
                    and any(not is_test_path(by_id[member].file) for member in candidate))


def plan_targets(text: str, files: Iterable[str]) -> list[tuple[ReviewTarget, str]]:
    """Plan the same file/hunk identities and diff slices for live and frozen changes."""
    wanted = set(files)
    blocks: dict[str, list[str]] = {}
    for path, block in iter_diff_blocks(text):
        if path in wanted:
            blocks.setdefault(path, []).append(block)
    ids, parts = count(1), count(1)
    return [pair for path in sorted(blocks) for pair in _plan_file(path, blocks[path], ids, parts, wanted)]


def _side_paths(file: str, blocks: list[str]) -> tuple[str, str]:
    """The old side from a path's first block, the new side from its last."""
    paths = []
    for pattern, prefix, block in ((MINUS_HEADER, "a/", blocks[0]), (PLUS_HEADER, "b/", blocks[-1])):
        header = pattern.search(block)
        paths.append(unquote_git_path(header[1].rstrip("\t")).removeprefix(prefix) if header else file)
    renamed = _RENAME_FROM.search(blocks[0])
    return (unquote_git_path(renamed[1]) if renamed else paths[0]), paths[1]


def _plan_file(path: str, blocks: list[str], ids: Iterable[int], parts: Iterable[int],
               reserved: set[str]) -> list[tuple[ReviewTarget, str]]:
    """A whole-file target when its diff fits, else one target per hunk or bounded sub-hunk chunk."""
    old_path, new_path = _side_paths(path, blocks)
    whole = "".join(blocks)
    _, split = split_file_diff_hunks(whole)
    binary = not split and any(line.startswith("Binary files ") for line in whole.split("\n"))
    source_ids = iter(f"source:{n}" for n in ids)

    def refs(target_id: str, hunks: list[Hunk]) -> list[AssignedRef]:
        sides: list[tuple[Literal["old", "new"], str, int, int]] = [
            side for old_start, old_count, new_start, new_count in hunks
            for side in (("old", old_path, old_start, old_count), ("new", new_path, new_start, new_count))]
        found = [AssignedRef(source_id=next(source_ids), target_id=target_id, path=side_path, side=side,
                             source_range=LineRange(start=start, end=start + length - 1))
                 for side, side_path, start, length in sides if length and side_path != "/dev/null"]
        return found or [AssignedRef(source_id=next(source_ids), target_id=target_id, path=path, side="diff",
                                     source_range=None)]

    if len(whole.encode()) <= TARGET_MAX_BYTES or not split:
        return [(FileTarget(target_id=path, file=path, binary=binary,
                            source_options=refs(path, [hunk.bounds for hunk in split])), whole)]
    planned: list[tuple[ReviewTarget, str]] = []
    for hunk in split:
        for chunk, piece in chunk_diff_hunk(hunk.text, hunk.bounds, TARGET_MAX_BYTES):
            target_id = next(name for n in parts if (name := f"part:{n:06d}") not in reserved)
            planned.append((HunkTarget(target_id=target_id, file=path, hunk_index=len(planned),
                                       old_start=chunk[0], old_count=chunk[1], new_start=chunk[2],
                                       new_count=chunk[3], source_options=refs(target_id, [chunk])),
                            hunk.header + piece))
    return planned


def _components(targets: list[ReviewTarget], graph: Mapping[str, set[str]]) -> list[list[str]]:
    """Group targets into import-coupled file components, neighbours adjacent, in first-seen file order."""
    by_file: dict[str, list[str]] = {}
    for target in targets:
        by_file.setdefault(target.file, []).append(target.target_id)
    neighbours: dict[str, set[str]] = {path: set() for path in by_file}
    for source, destination in ((s, d) for s, ds in graph.items() if s in by_file for d in ds & by_file.keys()):
        if destination != source:
            neighbours[source].add(destination)
            neighbours[destination].add(source)
    order = {path: index for index, path in enumerate(by_file)}
    seen: set[str] = set()
    units: list[list[str]] = []
    for root in (path for path in by_file if path not in seen):
        seen.add(root)
        component = [root]
        for current in component:
            fresh = sorted(neighbours[current] - seen, key=order.__getitem__)
            seen.update(fresh)
            component.extend(fresh)
        units.append([target_id for path in component for target_id in by_file[path]])
    return units


class _UnfrozenWorktree(Exception):
    """A worktree subject's new side was never frozen, so only its old side is readable."""


class SourceResolver:
    """One submission's source facts: planned assigned sources, plus supporting line counts read once per file."""

    def __init__(self, subject: AnalyzedSubject, root: Path, options: Mapping[str, AssignedRef], *,
                 captured: IsolatedRepo | None, worktree_snapshot: str | None = None) -> None:
        self.subject, self.root, self.options, self.captured = subject, root, options, captured
        self.worktree_snapshot = worktree_snapshot
        self._lines: dict[tuple[str, str], int] = {}
        self._repo: GitRepo | None = None

    def resolve(self, selectors: list[AssignedSelector | SupportingSelector], *, own: frozenset[str] | None = None,
                require_assigned: bool = True) -> list[SourceRef]:
        """Canonical references, in selector order; *own* limits assigned selectors to one target's sources."""
        size = len(json.dumps([s.model_dump(mode="json", exclude_none=True) for s in selectors],
                              ensure_ascii=False, separators=(",", ":")).encode())
        if size > MAX_REFS_BYTES:
            raise HostToolRejected(f"evidence_refs: {size} bytes exceeds {MAX_REFS_BYTES}; cite fewer or shorter "
                                   "supporting paths")
        refs = [self._assigned(selector, own) if isinstance(selector, AssignedSelector) else self._supporting(selector)
                for selector in selectors]
        if require_assigned and not any(isinstance(ref, AssignedRef) for ref in refs):
            raise HostToolRejected("evidence_refs: include at least one assigned source_id from source_options; "
                                   "supporting paths alone cannot identify assigned work")
        return refs

    def _assigned(self, selector: AssignedSelector, own: frozenset[str] | None) -> AssignedRef:
        option = self.options.get(selector.source_id)
        if option is None or (own is not None and selector.source_id not in own):
            raise HostToolRejected(f"evidence_refs source_id {selector.source_id}: outside this target's assigned "
                                   "sources; choose a source_id from its source_options")
        bounds, offered = selector.source_range, option.source_range
        if bounds is not None and (offered is None or not offered.contains(bounds)):
            allowed = f"{offered.start}..{offered.end}" if offered is not None else "no line range"
            raise HostToolRejected(f"evidence_refs source_range for {selector.source_id}: allowed {allowed}; use null "
                                   "to keep the offered range or choose a contained range with start <= end")
        return option.model_copy(update={"basis": selector.basis, "source_range": bounds or offered})

    def _supporting(self, selector: SupportingSelector) -> SupportingRef:
        label = f"evidence_refs supporting path {redact_text(selector.path)[:160]!r} ({selector.side})"
        if not git_observed_path_is_confined(self.root, selector.path):
            raise HostToolRejected(f"{label}: path must stay inside the repository; {_SUPPORTING_HINT}")
        lines = self.line_count(selector.side, selector.path, label)
        if not lines or not LineRange(start=1, end=lines).contains(selector.source_range):
            raise HostToolRejected(f"{label}: source_range allowed 1..{lines}; {_SUPPORTING_HINT}")
        return SupportingRef(path=selector.path, side=selector.side, source_range=selector.source_range,
                             basis=selector.basis)

    def _has_utf8_old_blob(self, path: str) -> bool:
        try:
            self._contents("old", path).decode("utf-8")
        except (FrozenSourceRejected, PathAbsentError, UnicodeDecodeError, _UnfrozenWorktree):
            return False
        return True

    def _absent_error(self, side: str, path: str, label: str) -> HostToolRejected | HostToolFatal:
        try:
            deleted = side == "new" and self._has_utf8_old_blob(path)
        except (GitError, OSError):
            return HostToolFatal(f"{label}: pinned source storage is unavailable; this review invocation must "
                                 "stop", code="input_unavailable")
        if deleted:
            return HostToolRejected(f"{label}: file is absent from the new side (deleted since base); "
                                    "use side 'old' or the target's assigned source_id")
        return HostToolRejected(f"{label}: no UTF-8 regular blob at the pinned revision; {_SUPPORTING_HINT}")

    def line_count(self, side: str, path: str, label: str) -> int:
        """Lines of the UTF-8 blob at the side's pinned revision; storage failure ends the invocation."""
        key = side, path
        if key not in self._lines:
            try:
                contents = self._contents(side, path)
                contents.decode("utf-8")
            except _UnfrozenWorktree as exc:
                raise HostToolRejected(f"{label}: new-side source is unavailable because the reviewed working edits "
                                       "were not frozen; choose side old") from exc
            except PathAbsentError as exc:
                raise self._absent_error(side, path, label) from exc
            except (FrozenSourceRejected, UnicodeDecodeError) as exc:
                raise HostToolRejected(f"{label}: no UTF-8 regular blob at the pinned revision; "
                                       f"{_SUPPORTING_HINT}") from exc
            except (GitError, OSError) as exc:
                raise HostToolFatal(f"{label}: pinned source storage is unavailable; this review invocation must "
                                    "stop", code="input_unavailable") from exc
            self._lines[key] = contents.count(b"\n") + int(bool(contents) and not contents.endswith(b"\n"))
        return self._lines[key]

    def require_utf8(self, side: Side, path: str) -> str | None:
        """Frozen UTF-8 blob text (``None`` if absent/binary); raises ``GitError``/``OSError`` on storage failure."""
        try:
            raw = self._contents(side, path)
            return None if b"\x00" in raw else raw.decode("utf-8")
        except (FrozenSourceRejected, PathAbsentError, UnicodeDecodeError):
            return None
        except _UnfrozenWorktree as exc:
            raise GitError("unfrozen worktree") from exc

    def read_utf8(self, side: Side, path: str) -> str | None:
        """Frozen UTF-8 regular blob text at the side's pinned revision, or ``None`` if unavailable or binary."""
        try:
            return self.require_utf8(side, path)
        except (GitError, OSError):
            return None

    def pinned(self, side: str) -> tuple[GitRepo, str]:
        """Storage and revision of one side's frozen blobs; raises ``_UnfrozenWorktree`` or ``GitError``."""
        subject = self.subject
        if self.captured is not None:
            if self.captured.revision_for(side) != source_revision(subject, side):
                raise GitError("captured source differs from analyzed revision")
            return self.captured.git, self.captured.base_sha if side == "old" else self.captured.revision
        if isinstance(subject, LocalSubject):
            raise GitError("captured working source is unavailable; restart review")
        revision = source_revision(subject, side)
        if side == "new" and isinstance(subject, WorktreeSubject):
            # The reviewed new side is the tracked worktree as the diff froze it, never HEAD's blob.
            if self.worktree_snapshot is None:
                raise _UnfrozenWorktree
            revision = self.worktree_snapshot
        if self._repo is None:
            self._repo = GitRepo(self.root)
        return self._repo, revision

    def read_captured(self, side: str, path: str) -> CapturedFile:
        """Read one frozen source blob without live fallback; raises ``_UnfrozenWorktree`` or ``GitError``."""
        return read_blob(*self.pinned(side), path)

    def require_files_with_all(self, side: str, words: Sequence[str], *, timeout: float = 60.0) -> list[str]:
        """Text blobs at the side's pinned revision holding every word; raises ``GitError`` if unavailable/timed out."""
        if not words or timeout <= 0:
            raise GitError("frozen grep unavailable")
        if not all(_valid_grep_word(word) for word in words):
            return []
        patterns = [arg for word in words for arg in ("-e", word)]
        try:
            git, revision = self.pinned(side)
        except _UnfrozenWorktree as exc:
            raise GitError("unfrozen worktree") from exc
        found = git.run("grep", "-l", "-z", "-I", "-i", "-w", "-F", "--all-match", *patterns, revision, "--",
                        timeout=timeout)
        if found.returncode not in {0, 1}:
            raise GitError(f"git grep failed with exit code {found.returncode}")
        return [os.fsdecode(item).removeprefix(f"{revision}:") for item in found.stdout.split(b"\0")
                if item and found.returncode == 0]

    def files_with_all(self, side: str, words: Sequence[str], *, timeout: float = 60.0) -> list[str]:
        """Text blobs at the side's pinned revision holding every word (case-insensitive); [] when unavailable."""
        if not words or timeout <= 0:
            return []
        try:
            return self.require_files_with_all(side, words, timeout=timeout)
        except GitError:
            return []

    def _contents(self, side: str, path: str) -> bytes:
        return blob_bytes(self.read_captured(side, path))[1]


def _valid_grep_word(word: str) -> bool:
    if not word or "\x00" in word or "\n" in word or "\r" in word:
        return False
    try:
        word.encode("utf-8")
    except UnicodeEncodeError:
        return False
    return True


_ASCII_LOWER = str.maketrans("ABCDEFGHIJKLMNOPQRSTUVWXYZ", "abcdefghijklmnopqrstuvwxyz")


class FrozenSourceCache:
    """Thread-safe bounded cache of frozen UTF-8 blobs and word-search results, keyed by snapshot."""

    def __init__(self, subject: AnalyzedSubject, root: Path, captured: IsolatedRepo | None,
                 *, max_entries: int = 256) -> None:
        self._subject, self._root, self._captured, self._max = subject, root, captured, max_entries
        self._lock = threading.Lock()
        self._resolver_cache: tuple[str | None, SourceResolver] | None = None
        self._text: dict[tuple[str, str, str | None], str | None] = {}
        self._files: dict[tuple[str, tuple[str, ...], str | None], list[str]] = {}

    def _resolver(self, snapshot: str | None) -> SourceResolver:
        with self._lock:
            if self._resolver_cache is None or self._resolver_cache[0] != snapshot:
                self._resolver_cache = (snapshot, SourceResolver(
                    self._subject, self._root, {}, captured=self._captured, worktree_snapshot=snapshot))
            return self._resolver_cache[1]

    def _cached[K, V](self, cache: dict[K, V], key: K, compute: Callable[[], V]) -> V:
        if self._max <= 0:
            return compute()
        with self._lock:
            if key in cache:
                return cache[key]
        value = compute()
        with self._lock:
            if key not in cache:
                if len(cache) >= self._max:
                    cache.pop(next(iter(cache)))
                cache[key] = value
        return value

    def source_text(self, side: Side, path: str, snapshot: str | None) -> str | None:
        """Frozen UTF-8 regular blob text for *path* on *side* (cached per snapshot), or ``None`` if unavailable."""
        try:
            return self._cached(self._text, (side, path, snapshot),
                                lambda: self._resolver(snapshot).require_utf8(side, path))
        except (GitError, OSError):
            return None

    def files_with_all(
        self, side: Side, words: Sequence[str], snapshot: str | None, *, timeout: float = 60.0,
    ) -> list[str]:
        """Frozen text blobs on *side* holding every word (cached per snapshot); [] if frozen search fails."""
        norm = tuple(sorted({word.translate(_ASCII_LOWER) for word in words}))
        if not norm or timeout <= 0:
            return []
        try:
            return [*self._cached(
                self._files, (side, norm, snapshot),
                lambda: self._resolver(snapshot).require_files_with_all(side, words, timeout=timeout))]
        except (GitError, OSError):
            return []

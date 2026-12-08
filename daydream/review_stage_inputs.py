"""The frozen canonical change, its complete review targets and their bounded dispatch batches."""

from __future__ import annotations

import hashlib
import re
from dataclasses import dataclass
from itertools import count
from typing import TYPE_CHECKING, Literal

from daydream import prompt_budget as inputs
from daydream.committed_review_model import AssignedRef, FileTarget, HunkTarget, LineRange, ReviewTarget
from daydream.diff_parser import HUNK_HEADER, MINUS_HEADER, PLUS_HEADER, iter_diff_blocks, unquote_git_path
from daydream.git.models import GitError

if TYPE_CHECKING:
    from collections.abc import Iterable, Mapping
    from pathlib import Path

    from daydream.git.snapshot import IsolatedRepo

# A file whose diff exceeds this is reviewed hunk by hunk; a larger hunk is paged by review_source.
TARGET_MAX_BYTES = 24 * 1024
BATCH_MAX_BYTES = inputs.STAGED_REVIEW_INLINE_MAX_BYTES
BATCH_MAX_FILES = 4
_RENAME_FROM = re.compile(r"^rename from (.+)$", re.MULTILINE)
type Hunk = tuple[int, int, int, int]


def _side_paths(file: str, blocks: list[str]) -> tuple[str, str]:
    """The old side from a path's first block, the new side from its last."""
    paths = []
    for pattern, prefix, block in ((MINUS_HEADER, "a/", blocks[0]), (PLUS_HEADER, "b/", blocks[-1])):
        header = pattern.search(block)
        paths.append(unquote_git_path(header[1].rstrip("\t")).removeprefix(prefix) if header else file)
    renamed = _RENAME_FROM.search(blocks[0])
    return (unquote_git_path(renamed[1]) if renamed else paths[0]), paths[1]


def _hunks(block: str) -> tuple[str, list[tuple[Hunk, str]]]:
    """A block's header and each hunk's bounds with its exact header-and-body text."""
    pieces = re.split(r"(?m)^(?=@@ )", block)
    found = []
    for piece in pieces[1:]:
        match = HUNK_HEADER.match(piece)
        if match is not None:
            found.append(((int(match[1]), int(match[2] or 1), int(match[3]), int(match[4] or 1)), piece))
    return pieces[0], found


@dataclass(frozen=True)
class StageInputs:
    """One validated canonical patch, its complete target population and each target's exact diff."""

    canonical: inputs.DiffPointerInput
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
        wanted = set(files)
        blocks: dict[str, list[str]] = {}
        for path, block in iter_diff_blocks(text):
            if path in wanted:
                blocks.setdefault(path, []).append(block)
        planned: list[ReviewTarget] = []
        diffs: dict[str, str] = {}
        ids, parts = count(1), count(1)
        for path in sorted(blocks):
            for target, diff in _plan_file(path, blocks[path], ids, parts, wanted):
                planned.append(target)
                diffs[target.target_id] = diff
        return cls(canonical, text, tuple(planned), diffs, captured)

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

    def batches(self, target_ids: Iterable[str], graph: Mapping[str, set[str]]) -> list[tuple[str, ...]]:
        """Pack targets in order into import-coupled batches of at most four files and the inline byte budget."""
        by_id = {target.target_id: target for target in self.targets}
        batches: list[list[str]] = []
        for unit in _components([by_id[target_id] for target_id in target_ids], graph):
            for target_id in unit:
                current = batches[-1] if batches else None
                if current is None or not self._fits([*current, target_id], by_id):
                    batches.append([])
                batches[-1].append(target_id)
        return [tuple(batch) for batch in batches]

    def _fits(self, target_ids: list[str], by_id: Mapping[str, ReviewTarget]) -> bool:
        files = {by_id[target_id].file for target_id in target_ids}
        size = sum(len(self.diffs[target_id].encode()) for target_id in target_ids)
        return len(target_ids) == 1 or (len(files) <= BATCH_MAX_FILES and size <= BATCH_MAX_BYTES)


def _sides(old: str, new: str, hunk: Hunk) -> tuple[tuple[Literal["old", "new"], str, int, int], ...]:
    return (("old", old, hunk[0], hunk[1]), ("new", new, hunk[2], hunk[3]))


def _plan_file(path: str, blocks: list[str], ids: Iterable[int], parts: Iterable[int],
               reserved: set[str]) -> list[tuple[ReviewTarget, str]]:
    """A whole-file target when its diff fits one target, else one target per hunk."""
    old_path, new_path = _side_paths(path, blocks)
    whole = "".join(blocks)
    split = [(header, hunk, body) for header, hunks in map(_hunks, blocks) for hunk, body in hunks]
    binary = not split and any(line.startswith("Binary files ") for line in whole.split("\n"))
    source_ids = iter(f"source:{n}" for n in ids)

    def refs(target_id: str, hunks: list[Hunk]) -> list[AssignedRef]:
        found = [AssignedRef(source_id=next(source_ids), target_id=target_id, path=side_path, side=side,
                             source_range=LineRange(start=start, end=start + length - 1))
                 for hunk in hunks
                 for side, side_path, start, length in _sides(old_path, new_path, hunk)
                 if length and side_path != "/dev/null"]
        return found or [AssignedRef(source_id=next(source_ids), target_id=target_id, path=path, side="diff",
                                     source_range=None)]

    if len(whole.encode()) <= TARGET_MAX_BYTES or not split:
        return [(FileTarget(target_id=path, file=path, binary=binary,
                            source_options=refs(path, [hunk for _, hunk, _ in split])), whole)]
    planned: list[tuple[ReviewTarget, str]] = []
    for index, (header, hunk, body) in enumerate(split):
        target_id = next(name for n in parts if (name := f"part:{n:06d}") not in reserved)
        planned.append((HunkTarget(target_id=target_id, file=path, hunk_index=index, old_start=hunk[0],
                                   old_count=hunk[1], new_start=hunk[2], new_count=hunk[3],
                                   source_options=refs(target_id, [hunk])), header + body))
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

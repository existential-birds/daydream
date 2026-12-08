"""Resolve model evidence selectors once against the planned sources and the captured revision.

References correspond to frozen review inputs; they are never read receipts or proof of understanding.
"""
from __future__ import annotations

import json
from typing import TYPE_CHECKING

from daydream.committed_review_model import (
    AssignedRef,
    AssignedSelector,
    LineRange,
    SourceRef,
    SupportingRef,
    SupportingSelector,
)
from daydream.git.models import FrozenSourceRejected, GitError, PathAbsentError, blob_bytes
from daydream.git.repo import GitRepo
from daydream.git.snapshot import read_blob
from daydream.host_tools import HostToolFatal, HostToolRejected
from daydream.redaction import redact_text
from daydream.repository_paths import git_observed_path_is_confined
from daydream.review_result import LocalSubject, WorktreeSubject, source_revision

if TYPE_CHECKING:
    from collections.abc import Mapping
    from pathlib import Path

    from daydream.git.snapshot import IsolatedRepo
    from daydream.review_result import AnalyzedSubject

MAX_REFS_BYTES = 8192
_SUPPORTING_HINT = "choose a confined UTF-8 regular file and a range inside its lines, or remove this selector"


class _UnfrozenWorktree(Exception):
    """A worktree subject's new side was never frozen, so only its old side is readable."""


class SourceResolver:
    """One submission's source facts: planned assigned sources, plus supporting line counts read once per file."""

    def __init__(self, subject: AnalyzedSubject, root: Path, options: Mapping[str, AssignedRef], *,
                 captured: IsolatedRepo | None, worktree_snapshot: str | None = None) -> None:
        self.subject, self.root, self.options, self.captured = subject, root, options, captured
        self.worktree_snapshot = worktree_snapshot
        self._lines: dict[tuple[str, str], int] = {}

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
        if not LineRange(start=1, end=max(1, lines)).contains(selector.source_range) or not lines:
            raise HostToolRejected(f"{label}: source_range allowed 1..{lines}; {_SUPPORTING_HINT}")
        return SupportingRef(path=selector.path, side=selector.side, source_range=selector.source_range,
                             basis=selector.basis)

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
            except (FrozenSourceRejected, PathAbsentError, UnicodeDecodeError) as exc:
                raise HostToolRejected(f"{label}: no UTF-8 regular blob at the pinned revision; "
                                       f"{_SUPPORTING_HINT}") from exc
            except (GitError, OSError) as exc:
                raise HostToolFatal(f"{label}: pinned source storage is unavailable; this review invocation must "
                                    "stop", code="input_unavailable") from exc
            self._lines[key] = contents.count(b"\n") + int(bool(contents) and not contents.endswith(b"\n"))
        return self._lines[key]

    def _contents(self, side: str, path: str) -> bytes:
        subject = self.subject
        if self.captured is not None:
            if self.captured.revision_for(side) != source_revision(subject, side):
                raise GitError("captured source differs from analyzed revision")
            return blob_bytes(self.captured.read(side, path))[1]
        if isinstance(subject, LocalSubject):
            raise GitError("captured working source is unavailable; restart review")
        revision = source_revision(subject, side)
        if side == "new" and isinstance(subject, WorktreeSubject):
            # The reviewed new side is the tracked worktree as the diff froze it, never HEAD's blob.
            if self.worktree_snapshot is None:
                raise _UnfrozenWorktree
            revision = self.worktree_snapshot
        return blob_bytes(read_blob(GitRepo(self.root), revision, path))[1]

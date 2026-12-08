"""Session-private deep-review artifact paths.

Standalone callers explicitly use target/.daydream/deep; sessions publish the
merged markdown report to target/REVIEW_OUTPUT_FILE.
"""

from __future__ import annotations

import hashlib
from enum import StrEnum
from typing import TYPE_CHECKING

from daydream.artifacts.session import ArtifactSession, artifact_dir_for

if TYPE_CHECKING:
    from pathlib import Path


class DeepArtifact(StrEnum):
    """Fixed session-private review files; the fix loop's own live in ``daydream.fix.models.FixArtifact``."""

    # Canonical merged JSON drives fixes and posting; markdown is a derived view.
    MERGED_REPORT = "review-output.md"
    MERGED_ITEMS = "merged-items.json"
    # Coverage binds positive scope evidence to the analyzed revision.
    REVIEW_COVERAGE = "review-coverage.json"
    DIFF_KEY = "diff-key"

    def at(self, root: Path) -> Path:
        return root / self.value


def deep_dir(
    target: Path, *, session: ArtifactSession | None = None, allow_standalone: bool = False,
) -> Path:
    """Return the `.daydream/deep/` directory for `target`, creating it if absent."""
    d = artifact_dir_for(target, session=session, allow_standalone=allow_standalone) / "deep"
    d.mkdir(parents=True, exist_ok=True)
    return d


def diff_key(diff: str) -> str:
    """Content key for a diff: sha256 hex of its UTF-8 bytes."""
    return hashlib.sha256(diff.encode("utf-8")).hexdigest()

"""Real-run shell writes must obey each fixer's exact assigned footprint."""

from __future__ import annotations

import stat
from typing import TYPE_CHECKING

from daydream.fix.confine import AuthorizedFixFootprint
from daydream.fix.isolation import FixIsolationRound
from daydream.fix.models import FixItem
from daydream.git import worktree_state
from tests.harness.git_helpers import git, work_context

if TYPE_CHECKING:
    from pathlib import Path

_ITEM = FixItem(id=1, item_uid="item:1", description="fix the app", file="App.tsx")


def _round(target: Path, reviewed: set[str]) -> FixIsolationRound:
    return FixIsolationRound(work_context(target, run_id="isolation"),
                             AuthorizedFixFootprint.build(target, reviewed, [_ITEM]))


def _write_through_every_path_type(target: Path, tmp_path: Path, outside: Path) -> None:
    """Replace a file and a directory with symlinks, chmod and rewrite owner files, and stage a write."""
    (target / "README.md").unlink()
    (target / "README.md").symlink_to(outside)
    (target / "pkg/owner.py").unlink()
    (target / "pkg").rmdir()
    (target / "pkg").symlink_to(tmp_path)
    (target / "api.py").write_text("hidden unauthorized write\n")
    (target / "api.py").chmod(0o600)
    (target / "owner.env").write_text("overwritten ignored owner file\n")
    (target / "hidden.py").write_text("new ignored source\n")
    git(target, "add", "App.tsx")


def test_round_restores_parent_types_modes_ignored_owner_files_and_exact_index_then_publishes(
    multi_stack_target: Path, tmp_path: Path,
) -> None:
    """Direct parent writes through any path type are undone before only the assigned retained fix is imported."""
    target, outside = multi_stack_target, tmp_path / "external.txt"
    (target / "pkg").mkdir()
    (target / "pkg/owner.py").write_text("owner source\n")
    (target / ".gitignore").write_text("owner.env\nhidden.py\n")
    git(target, "add", "pkg/owner.py", ".gitignore")
    git(target, "commit", "-m", "test: owner sources")
    (target / "owner.env").write_bytes(b"private ignored owner bytes\x00")
    outside.write_text("external owner content\n")
    (target / "owner-link").symlink_to(outside)
    originals = {name: (target / name).read_bytes() for name in ("README.md", "api.py")}
    (target / "README.md").write_text("owner staged edit\n")
    git(target, "add", "README.md")
    (target / "README.md").write_bytes(originals["README.md"])
    index_before = worktree_state.snapshot_raw_index(target)
    isolation = _round(target, {"api.py", "App.tsx", "README.md"})
    try:
        sibling, baseline = isolation.create_group(frozenset({"App.tsx"}))
        (sibling.repo / "App.tsx").write_text("// retained assigned fix\n")
        (sibling.repo / "api.py").write_text("unassigned sibling write\n")
        isolation.retain_group(sibling.repo, frozenset({"App.tsx"}), baseline)
        _write_through_every_path_type(target, tmp_path, outside)
        isolation.restore_parent()
        isolation.publish()
    finally:
        isolation.close()
    assert worktree_state.snapshot_raw_index(target) == index_before
    assert {name: (target / name).read_bytes() for name in originals} == originals
    assert stat.S_IMODE((target / "api.py").stat().st_mode) == 0o644
    assert (target / "pkg/owner.py").read_text() == "owner source\n"
    assert (target / "owner.env").read_bytes() == b"private ignored owner bytes\x00"
    assert not (target / "hidden.py").exists()
    assert (target / "owner-link").is_symlink()
    assert outside.read_text() == "external owner content\n"
    assert (target / "App.tsx").read_text() == "// retained assigned fix\n"
    discarded = {event.path for event in isolation.footprint.events if event.reason.startswith("discarded")}
    assert discarded == {"api.py"}


def test_round_accepts_owner_deletion_of_a_tracked_directory(multi_stack_target: Path) -> None:
    target = multi_stack_target
    (target / "pkg").mkdir()
    (target / "pkg/removed.py").write_text("owner deleted source\n")
    git(target, "add", "pkg/removed.py")
    git(target, "commit", "-m", "test: deleted directory baseline")
    (target / "pkg/removed.py").unlink()
    (target / "pkg").rmdir()
    isolation = _round(target, {"App.tsx"})
    try:
        isolation.restore_parent()
    finally:
        isolation.close()
    assert not (target / "pkg").exists()

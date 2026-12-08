"""Guidance and docs link only to paths a clean checkout ships."""

import re
from pathlib import Path

from tests.harness.git_helpers import git

ROOT = Path(__file__).resolve().parents[1]
_ENTRYPOINTS = ("README.md", "AGENTS.md", "CONTRIBUTING.md", ".github/workflows/README.md",
                ".agents/skills/test-audit/SKILL.md", "daydream/templates/workflows/README.md",
                "daydream/templates/workflows/single/README.md")


def test_agent_document_reference_paths_exist() -> None:
    # Ignored local tooling must not hide a broken link, so only tracked paths and their parents count.
    tracked = {ROOT / name for name in git(ROOT, "ls-files", "-z").split("\0") if name}
    shipped = tracked | {parent for path in tracked for parent in path.parents if parent.is_relative_to(ROOT)}
    for path in [*(ROOT / name for name in _ENTRYPOINTS), *(ROOT / "docs").rglob("*.md")]:
        for target in re.findall(r"\]\(([^)#]+)(?:#[^)]*)?\)", path.read_text()):
            destination = (path.parent / target).resolve()
            assert "://" in target or (destination in shipped and destination.exists()), (
                f"broken reference {target!r} in {path.relative_to(ROOT)}")

"""Packaged GitHub Actions workflow templates, resolved identically in editable and built installs.

Templates install Daydream at ``DAYDREAM_RELEASE_COMMIT``; ``render_workflow`` pins the commit.
"""

from __future__ import annotations

from importlib.resources import files
from pathlib import Path


def workflow_template_files() -> list[Path]:
    """Return the packaged workflow ``*.yml`` templates, sorted; the README is operator documentation."""
    return sorted(Path(str(entry)) for entry in files("daydream.templates.workflows").iterdir()
                  if entry.name.endswith(".yml"))


def render_workflow(template: Path, commit: str) -> str:
    """Return ``template`` with every Daydream install line pinned to ``commit``."""
    return template.read_text().replace("DAYDREAM_RELEASE_COMMIT", commit)

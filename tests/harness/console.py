"""Console-capture helpers for tests asserting operator-visible sentences."""

from __future__ import annotations

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    import pytest

# Box-drawing glyphs rich emits as panel borders and separators.
_PANEL_GLYPHS = "│╭╮╰╯─║╔╗╚╝═"


def collapse_panel_text(capsys: pytest.CaptureFixture[str]) -> str:
    """Captured stdout without rich panel borders and wrapping, so tests assert the sentence the operator reads."""
    out = capsys.readouterr().out
    return " ".join(out.translate({ord(char): " " for char in _PANEL_GLYPHS}).split())

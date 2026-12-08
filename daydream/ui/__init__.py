"""Themed console helpers; callers pass plain text, never Rich markup. Agent streaming lives in ``ui.stream``."""

from __future__ import annotations

from typing import TYPE_CHECKING

from rich import box
from rich.console import Console
from rich.panel import Panel
from rich.rule import Rule
from rich.table import Table
from rich.text import Text

if TYPE_CHECKING:
    from collections.abc import Mapping, Sequence

_RED, _YELLOW, _CYAN, _GREEN = "#FF5555", "#F1FA8C", "#8BE9FD", "#50FA7B"
_PURPLE, _PINK, _ORANGE = "#BD93F9", "#FF79C6", "#FFB86C"
_FIX_OUTCOMES = {"resolved": ("✔ Fix applied", _GREEN), None: ("Fix attempted", f"bold {_CYAN}")}


def create_console() -> Console:
    return Console()


def print_phase_hero(console: Console, title: str, description: str) -> None:
    console.print()
    console.print(Rule(Text(title, style=f"bold {_PURPLE}"), style=_PURPLE))
    console.print(Text(description, style="dim italic"), justify="center")


def print_error(console: Console, title: str, message: str) -> None:
    console.print(Panel(Text(message, style=_RED), title=Text(title), title_align="left", box=box.DOUBLE_EDGE,
                        border_style=_RED, padding=(0, 1)))


def print_warning(console: Console, message: str) -> None:
    console.print(Panel(Text(message, style=_YELLOW), box=box.ROUNDED, border_style=_YELLOW, padding=(0, 1)))


def print_success(console: Console, message: str) -> None:
    console.print(Text.assemble(("✔ ", f"bold {_GREEN}"), (message, _GREEN)))


def print_info(console: Console, message: str) -> None:
    console.print(Text.assemble(("• ", _CYAN), message))


def print_dim(console: Console, message: str) -> None:
    console.print(Text.assemble((message, "dim")))


def print_menu(console: Console, title: str, options: list[tuple[str, str]]) -> None:
    """Print (key, description) choices in a selection panel."""
    menu = Text.assemble(*((part for key, text in options for part in ((f"  [{key}] ", f"bold {_CYAN}"), f"{text}\n"))))
    console.print(Panel(menu, title=Text(title), title_align="left", box=box.ROUNDED, border_style=_PINK,
                        padding=(0, 1)))


def print_fix_progress(console: Console, item_num: int, total: int, description: str) -> None:
    desc = description[:60] + "..." if len(description) > 60 else description
    console.print(Text.assemble((f"  [{item_num}/{total}] ", f"bold {_CYAN}"), ("Fixing: ", _PINK), desc))


def print_fix_complete(console: Console, item_num: int, total: int, outcome: str | None = None) -> None:
    """Report a fix attempt; only a resolved verdict means the fix was applied."""
    console.print(Text.assemble((f"  [{item_num}/{total}] ", f"bold {_CYAN}"),
                                 _FIX_OUTCOMES.get(outcome, ("Attempted, not fixed", _ORANGE))))


def format_verdict_join(items: Sequence[Mapping[str, object]]) -> Table:
    """Show matched/unmatched item ids, flagged verdicts and the total; omit an empty Unmatched row."""
    verdicts = [item.get("verifier_verdict") for item in items]
    matched = [str(item["id"]) for item, verdict in zip(items, verdicts, strict=True) if verdict is not None]
    unmatched = [str(item["id"]) for item, verdict in zip(items, verdicts, strict=True) if verdict is None]
    contradicts, uncertain = verdicts.count("contradicts"), verdicts.count("uncertain")
    table = Table("Category", "Count", "IDs", title="Verdict Join", title_style=f"bold {_GREEN}", box=box.ROUNDED,
                  border_style=_PURPLE, show_header=False, padding=(0, 1))
    table.add_row("Matched", str(len(matched)), ", ".join(matched))
    if unmatched:
        table.add_row("Unmatched", str(len(unmatched)), ", ".join(unmatched))
    if contradicts or uncertain:
        table.add_row("Flagged", str(contradicts + uncertain), f"{contradicts} contradicts, {uncertain} uncertain")
    table.add_row("Total", str(len(items)), "")
    return table

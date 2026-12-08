"""Themed console, message helpers, menus and fix-progress summaries.

Messages are plain text: helpers wrap caller text in ``Text``, so callers neither
write nor escape Rich markup. Interactive input is owned by ``RunContext.choice``.
"""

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

_RED = "#FF5555"
_YELLOW = "#F1FA8C"
_CYAN = "#8BE9FD"
_GREEN = "#50FA7B"
_PURPLE = "#BD93F9"
_PINK = "#FF79C6"
_ORANGE = "#FFB86C"


def create_console() -> Console:
    """Create the Rich Console Daydream prints through."""
    return Console()


def print_phase_hero(console: Console, title: str, description: str) -> None:
    """Announce a phase with a titled rule and a dim subtitle."""
    console.print()
    console.print(Rule(Text(title, style=f"bold {_PURPLE}"), style=_PURPLE))
    console.print(Text(description, style="dim italic"), justify="center")


def print_error(console: Console, title: str, message: str) -> None:
    """Print an error in a red panel."""
    console.print(
        Panel(
            Text(message, style=_RED),
            title=Text(title),
            title_align="left",
            box=box.DOUBLE_EDGE,
            border_style=_RED,
            padding=(0, 1),
        )
    )


def print_warning(console: Console, message: str) -> None:
    """Print a warning in a yellow panel."""
    console.print(Panel(Text(message, style=_YELLOW), box=box.ROUNDED, border_style=_YELLOW, padding=(0, 1)))


def _print_line(console: Console, icon: str, icon_style: str, message: str, style: str) -> None:
    line = Text(f"{icon} " if icon else "", style=icon_style)
    line.append(message, style=style)
    console.print(line)


def print_success(console: Console, message: str) -> None:
    """Print a green success line."""
    _print_line(console, "✔", f"bold {_GREEN}", message, _GREEN)


def print_info(console: Console, message: str) -> None:
    """Print a cyan info line."""
    _print_line(console, "•", _CYAN, message, "")


def print_dim(console: Console, message: str) -> None:
    """Print a dimmed line for secondary information."""
    _print_line(console, "", "", message, "dim")


def print_menu(console: Console, title: str, options: list[tuple[str, str]]) -> None:
    """Print (key, description) choices in a selection panel."""
    menu = Text()
    for key, description in options:
        menu.append(f"  [{key}] ", style=f"bold {_CYAN}")
        menu.append(f"{description}\n")
    console.print(
        Panel(menu, title=Text(title), title_align="left", box=box.ROUNDED, border_style=_PINK, padding=(0, 1))
    )


def print_fix_progress(console: Console, item_num: int, total: int, description: str) -> None:
    """Print progress for the 1-based item number."""
    desc = description[:60] + "..." if len(description) > 60 else description
    line = Text(f"  [{item_num}/{total}] ", style=f"bold {_CYAN}")
    line.append("Fixing: ", style=_PINK)
    line.append(desc)
    console.print(line)


_FIX_OUTCOMES = {"resolved": ("✔ Fix applied", _GREEN), None: ("Fix attempted", f"bold {_CYAN}")}


def print_fix_complete(console: Console, item_num: int, total: int, outcome: str | None = None) -> None:
    """Report a fix attempt; only a resolved verdict means the fix was applied."""
    label, style = _FIX_OUTCOMES.get(outcome, ("Attempted, not fixed", _ORANGE))
    line = Text(f"  [{item_num}/{total}] ", style=f"bold {_CYAN}")
    line.append(label, style=style)
    console.print(line)


def format_verdict_join(items: Sequence[Mapping[str, object]]) -> Table:
    """Show matched/unmatched item ids, flagged verdicts and the total; omit an empty Unmatched row."""
    verdicts = [item.get("verifier_verdict") for item in items]
    matched = ", ".join(str(item["id"]) for item, verdict in zip(items, verdicts, strict=True) if verdict is not None)
    unmatched = [str(item["id"]) for item, verdict in zip(items, verdicts, strict=True) if verdict is None]
    contradicts, uncertain = verdicts.count("contradicts"), verdicts.count("uncertain")
    table = Table(
        title="Verdict Join",
        title_style=f"bold {_GREEN}",
        box=box.ROUNDED,
        border_style=_PURPLE,
        show_header=False,
        padding=(0, 1),
    )
    for column in ("Category", "Count", "IDs"):
        table.add_column(column)
    table.add_row("Matched", str(len(items) - len(unmatched)), matched)
    if unmatched:
        table.add_row("Unmatched", str(len(unmatched)), ", ".join(unmatched))
    if contradicts or uncertain:
        table.add_row("Flagged", str(contradicts + uncertain), f"{contradicts} contradicts, {uncertain} uncertain")
    table.add_row("Total", str(len(items)), "")
    return table

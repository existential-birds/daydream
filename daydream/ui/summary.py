"""Summary, table, and deep-review status components.

Fix-progress indicators and the verdict-join table.
"""

from typing import TYPE_CHECKING, Any

from rich import box
from rich.style import Style
from rich.table import Table
from rich.text import Text

from daydream.ui.theme import (
    STYLE_BOLD_CYAN,
    STYLE_BOLD_GREEN,
    STYLE_CYAN,
    STYLE_DIM,
    STYLE_FG,
    STYLE_GREEN,
    STYLE_ORANGE,
    STYLE_PINK,
    STYLE_PURPLE,
)

if TYPE_CHECKING:
    from rich.console import Console


def print_fix_progress(
    console: Console, item_num: int, total: int, description: str
) -> None:
    """Print progress for the 1-based item number."""
    text = Text()
    text.append("  ", style=Style())
    text.append(f"[{item_num}/{total}] ", style=STYLE_BOLD_CYAN)
    text.append("Fixing: ", style=STYLE_PINK)
    desc = description[:60] + "..." if len(description) > 60 else description
    text.append(desc, style=STYLE_FG)
    console.print(text)


def print_fix_complete(
    console: Console,
    item_num: int,
    total: int,
    outcome: str | None = None,
) -> None:
    """Report a fix attempt until its verifier returns a terminal verdict.

    Only resolved means applied; other verdicts remain attempted, not fixed."""
    text = Text()
    text.append("  ", style=Style())
    text.append(f"[{item_num}/{total}] ", style=STYLE_BOLD_CYAN)
    if outcome == "resolved":
        text.append("✔ Fix applied", style=STYLE_GREEN)
    elif outcome is None:
        text.append("Fix attempted", style=STYLE_BOLD_CYAN)
    else:
        text.append("Attempted, not fixed", style=STYLE_ORANGE)
    console.print(text)


def format_verdict_join(items: list[dict[str, Any]]) -> Table:
    """Show matched and unmatched item ids, the flagged verdicts, and the total.

    Matched always appears; an empty Unmatched row is omitted."""
    matched: list[int] = []
    unmatched: list[int] = []
    for item in items:
        (matched if item.get("verifier_verdict") is not None else unmatched).append(item["id"])
    contradicts = sum(1 for item in items if item.get("verifier_verdict") == "contradicts")
    uncertain = sum(1 for item in items if item.get("verifier_verdict") == "uncertain")
    table = Table(
        title="Verdict Join",
        title_style=STYLE_BOLD_GREEN,
        box=box.ROUNDED,
        border_style=STYLE_PURPLE,
        show_header=False,
        padding=(0, 1),
    )
    table.add_column("Category", style=STYLE_CYAN)
    table.add_column("Count", style=STYLE_FG)
    table.add_column("IDs", style=STYLE_DIM)

    table.add_row("Matched", str(len(matched)), ", ".join(map(str, matched)))
    if unmatched:
        table.add_row("Unmatched", str(len(unmatched)), ", ".join(map(str, unmatched)))
    if contradicts or uncertain:
        table.add_row("Flagged", str(contradicts + uncertain), f"{contradicts} contradicts, {uncertain} uncertain")
    table.add_row("Total", str(len(items)), "")

    return table

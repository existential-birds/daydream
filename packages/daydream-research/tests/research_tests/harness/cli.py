"""Drive the ``daydream-research`` entry point and return its exit code."""

from daydream_research.cli import main


def cli_main(argv: list[str]) -> int:
    """Run ``main`` with ``argv``; argparse refusals exit with their status."""
    try:
        return main(argv)
    except SystemExit as exc:
        return int(exc.code or 0)

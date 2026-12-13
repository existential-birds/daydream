"""``daydream-atif export RUN_DIR OUT_DIR``: write a run's evidence as Harbor-compatible ATIF.

The exit codes are documented in docs/headless.md (Export as ATIF).
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import TYPE_CHECKING

from daydream_atif.evidence import EvidenceError
from daydream_atif.export import export_path, write_export

if TYPE_CHECKING:
    from collections.abc import Sequence


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="daydream-atif", description="Export Daydream run evidence as ATIF.")
    commands = parser.add_subparsers(dest="command", required=True)
    export = commands.add_parser("export", help="write trajectory.json and one flat file per subagent")
    export.add_argument("run_dir", type=Path, metavar="RUN_DIR",
                        help="a run directory holding evidence.jsonl, or a daydream.run.v6 run-record file")
    export.add_argument("out_dir", type=Path, metavar="OUT_DIR",
                        help="directory receiving trajectory.json and trajectory.subagent-<id>.json files")
    args = parser.parse_args(argv)
    try:
        root = write_export(export_path(args.run_dir), args.out_dir)
    except (EvidenceError, OSError) as exc:
        print(f"daydream-atif: {exc}", file=sys.stderr)
        return 1
    print(root)
    return 0


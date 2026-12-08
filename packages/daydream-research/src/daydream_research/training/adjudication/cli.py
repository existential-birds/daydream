"""Human judgment commands over canonical records and disposable local queues."""

from __future__ import annotations

import argparse
import json
from datetime import UTC, datetime
from pathlib import Path
from typing import TYPE_CHECKING, Any

from daydream.json_utils import canonical_json
from daydream.ui import create_console, print_error, print_success
from daydream_research.store import LocalRecordStore
from daydream_research.training.adjudication.judgments import HUMAN_ROLES, append_observation, has_rater_conflict
from daydream_research.training.adjudication.ledger import SnapshotLedger
from daydream_research.training.adjudication.queue import build_report

if TYPE_CHECKING:
    from collections.abc import Callable, Mapping

LABEL_DISPOSITIONS = ("accepted", "ambiguous", "rejected", "unknown")


def _positive_int(raw: str) -> int:
    try:
        value = int(raw)
    except ValueError:
        raise argparse.ArgumentTypeError("--batch must be a positive integer") from None
    if value < 1:
        raise argparse.ArgumentTypeError("--batch must be a positive integer")
    return value


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="daydream-research adjudicate", description=__doc__)
    sub = parser.add_subparsers(dest="verb", required=True)
    for name in ("build", "materialize", "preview", "export", "report", "harvest-snapshot"):
        p = sub.add_parser(name)
        p.add_argument("--store", type=Path, required=True)
        p.add_argument("--snapshot-id", required=True)
        if name in ("build", "preview", "export"):
            p.add_argument("--state-dir", type=Path, required=True)
        if name == "materialize":
            p.add_argument("--out-dir", type=Path, required=True)
            p.add_argument("--dry-run", action="store_true")
        if name == "harvest-snapshot":
            p.add_argument("--materialize-dir", type=Path, required=True)
        if name == "export":
            p.add_argument("--out", type=Path)
            p.add_argument("--dry-run", action="store_true")
        if name == "report":
            p.add_argument("--conflicts", action="store_true")
    show = sub.add_parser("show")
    show.add_argument("--state-dir", type=Path, required=True)
    label = sub.add_parser("label")
    label.add_argument("--state-dir", type=Path, required=True)
    target = label.add_mutually_exclusive_group(required=True)
    target.add_argument("--record-id")
    target.add_argument("--batch", type=_positive_int)
    label.add_argument("--disposition", required=True, choices=LABEL_DISPOSITIONS)
    label.add_argument("--rationale", required=True)
    label.add_argument("--labeler", required=True)
    label.add_argument("--role", choices=sorted(HUMAN_ROLES), default="rater")
    label.add_argument("--valid-at")
    return parser


def _ledger(args: argparse.Namespace) -> SnapshotLedger:
    return SnapshotLedger(LocalRecordStore(args.store), args.snapshot_id)


def _show(args: argparse.Namespace) -> None:
    ledger, queue = SnapshotLedger.from_state(args.state_dir)
    open_items = ledger.unresolved(queue)
    for item in open_items:
        print(f"{item['record_id'][:12]} {item['disposition']} {item['status']} {item['fingerprint']}")
    print(f"unresolved: {len(open_items)} / {len(queue)}")


def _label(args: argparse.Namespace) -> None:
    ledger, queue = SnapshotLedger.from_state(args.state_dir)
    if args.record_id:
        targets: list[Mapping[str, Any]] = [i for i in queue if i["record_id"] == args.record_id]
        if not targets:
            raise ValueError("unknown --record-id")
    else:
        targets = ledger.unresolved(queue)[: args.batch]
    now = datetime.now(UTC).isoformat()
    for item in targets:
        append_observation(
            ledger.store,
            {
                "record_id": item["record_id"],
                "disposition": args.disposition,
                "rationale": args.rationale,
                "labeler": args.labeler,
                "role": args.role,
                "valid_at": args.valid_at or now,
                "observed_at": now,
                "rubric_version": item["rubric_version"],
                "evidence_digest": item["evidence_digest"],
                "evidence_digest_scheme": item["evidence_digest_scheme"],
                "evidence": item["evidence"],
            },
            run_id=item["session_id"],
            item_uid=item["item_uid"],
        )
    print_success(create_console(), f"Labeled {len(targets)} item(s)")


def _build(args: argparse.Namespace) -> None:
    queue = _ledger(args).build(args.state_dir)
    print_success(create_console(), f"Adjudication queue: {len(queue)} item(s)")


def _export(args: argparse.Namespace) -> None:
    rows = _ledger(args).export(args.state_dir, args.out, dry_run=args.dry_run)
    print_success(create_console(), f"Validated {len(rows)} export row(s)")


def _report(args: argparse.Namespace) -> None:
    items = _ledger(args).resolved_items()
    if not args.conflicts:
        print(json.dumps(build_report(items), sort_keys=True, default=str))
        return
    for item in sorted(items, key=lambda i: str(i["record_id"])):
        if has_rater_conflict(item["observations"]):
            print(item["record_id"])


_VERBS: dict[str, Callable[[argparse.Namespace], None]] = {
    "show": _show,
    "label": _label,
    "build": _build,
    "materialize": lambda a: print(canonical_json(_ledger(a).materialize(a.out_dir, dry_run=a.dry_run))),
    "preview": lambda a: print(canonical_json(_ledger(a).preview(a.state_dir))),
    "harvest-snapshot": lambda a: print(canonical_json(_ledger(a).harvest_snapshot(a.materialize_dir))),
    "export": _export,
    "report": _report,
}


def handle_adjudicate(argv: list[str]) -> int:
    parser = _parser()
    args = parser.parse_args(argv)
    if args.verb == "export" and args.out is None and not args.dry_run:
        parser.error("--out is required unless --dry-run")
    try:
        _VERBS[args.verb](args)
    except (ValueError, OSError, KeyError, TypeError) as exc:
        print_error(create_console(), f"adjudicate {args.verb} failed", str(exc))
        return 1
    return 0

from typing import TYPE_CHECKING, Any

from daydream.run_record.stream import parse_run

if TYPE_CHECKING:
    from pathlib import Path
def run_record(run_id: str = "run-1", **overrides: object) -> dict[str, Any]:
    return {"schema_version": "daydream.run.v6", "run_id": run_id, "captured_at": "2026-10-04T10:00:00Z",
            "outcome": "success", "findings": {"status": "available", "value": {"terminal_coverage": None,
            "items": [{"item_uid": "item:1", "source_uids": [], "fingerprint": "a" * 64}]}}, **overrides}
def read_runs(store:Path)->list[dict[str,Any]]:return[parse_run(path)for path in sorted((store/"runs").glob("*.jsonl"))]

"""Current review-result and findings fixtures shared by unit and consumer tests."""
from collections.abc import Iterable
from typing import Any

from daydream.findings import FINDINGS_SCHEMA_VERSION
from daydream.review_result import analyzed_subject, validate_terminal_result


def terminal_result(state: str = "complete", *, head_sha: str = "h" * 40, run_id: str = "run-1",
                    projection_valid: bool = True) -> dict[str, Any]:
    """A sealed committed terminal result; an unfinished one names its incomplete discovery phase."""
    complete = state == "complete"
    reasons = [] if complete else ["backend_failure"]
    return validate_terminal_result({
        "run_id": run_id, "analyzed_revision": analyzed_subject("committed", head_sha, "b" * 40, "diff-1"),
        "analysis_state": state, "pipeline_state": "completed" if complete else "failed",
        "reason_codes": reasons, "projection_valid": projection_valid, "cause": None,
        "phases": {"discovery": {"status": "complete" if complete else "incomplete", "reason_codes": reasons}},
        "targets": {"reviewed": int(complete), "not_reviewed": int(not complete)},
    }).model_dump(mode="json")


def findings_artifact(
    findings: Iterable[dict[str, Any]] = (), *, kind: str = "review", **fields: Any,
) -> dict[str, Any]:
    artifact = {"schema_version": FINDINGS_SCHEMA_VERSION, "repo": "o/r", "pr_number": 7, "head_sha": "h" * 40,
                "findings": list(findings),
                "kind": kind, "run_info": None, "review_warnings": [], "diagrams": None, **fields}
    if kind == "review":
        artifact.setdefault("terminal_result", terminal_result(head_sha=artifact["head_sha"]))
    return artifact

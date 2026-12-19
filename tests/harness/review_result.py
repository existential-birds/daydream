from typing import TYPE_CHECKING, Any

from daydream.findings import FINDINGS_SCHEMA_VERSION
from daydream.review_publish.models import PRInfo, ReviewFinding
from daydream.review_result import analyzed_subject, validate_terminal_result

if TYPE_CHECKING:
    from collections.abc import Iterable
def terminal_result(state: str = "complete", *, head_sha: str = "h" * 40, run_id: str = "run-1",
                    projection_valid: bool = True) -> dict[str, Any]:
    complete = state == "complete"
    reasons = [] if complete else ["backend_failure"]
    return validate_terminal_result({
        "run_id": run_id, "analyzed_revision": analyzed_subject("committed", head_sha, "b" * 40, "diff-1"),
        "analysis_state": state, "pipeline_state": "completed" if complete else "failed", "cause": None,
        "reason_codes": reasons, "projection_valid": projection_valid,
        "phases": {"discovery": {"status": "complete" if complete else "incomplete", "reason_codes": reasons}},
        "targets": {"reviewed": int(complete), "not_reviewed": int(not complete)}, }).model_dump(mode="json")
def findings_artifact(findings: Iterable[dict[str, Any]] = (), **fields: object) -> dict[str, Any]:
    artifact: dict[str, Any] = {"schema_version": FINDINGS_SCHEMA_VERSION, "repo": "o/r", "pr_number": 7,
        "head_sha": "h" * 40, "findings": list(findings), "run_info": None, "review_warnings": [], **fields}
    artifact.setdefault("terminal_result", terminal_result(head_sha=artifact["head_sha"]))
    return artifact
def finding(fingerprint: str = "a" * 64, **fields: object) -> dict[str, Any]:
    result: dict[str, Any] = {"fingerprint": fingerprint, "path": "a.py", "line": 3, "placement": "inline",
                              "title": "t", "body": "Body text", "severity": "high", "confidence": "HIGH"}
    return result | fields
def review_finding(path:str="a.py",line:int|None=1,title:str="t",body:str="b",**fields:object)->ReviewFinding:
    return ReviewFinding.model_validate({"path": path, "line": line, "title": title, "body": body,
                                         "fingerprint": "f" * 64, **fields})
def pr_info(number: int = 7, **fields: object) -> PRInfo:
    values: dict[str, Any] = {"number": number, "head_sha": "h" * 40, "base_sha": "b" * 40, "base_ref": "main",
                              "head_ref": "feature", "owner": "o", "repo": "r", "url": "", "head_repo": None,
                              "pr_base_sha": None, **fields}
    return PRInfo(**values)

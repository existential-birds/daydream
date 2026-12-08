"""Structured phase outputs, sharing the canonical finding and verdict fields."""

from typing import Literal, get_args

from pydantic import BaseModel

from daydream.output_schema import result_array_schema, severity_enum_schema, strict_model_schema
from daydream.repository_paths import REPOSITORY_FILE_PATH_MAX_LENGTH, REPOSITORY_FILE_PATH_SCHEMA

_FINDING_FIELDS = {
    "id": {"type": "integer"},
    "description": {"type": "string"},
    # A path of the captured change: finalize_review confines it as Git-observed, never by the model grammar.
    "file": {"type": "string", "minLength": 1, "maxLength": REPOSITORY_FILE_PATH_MAX_LENGTH},
    "line": {"type": "integer"},
    "confidence": {"type": "string", "enum": ["HIGH", "MEDIUM"]},
    "rationale": {"type": "string"},
    "evidence": {"type": "string"},
}
MERGED_ITEMS_SCHEMA = result_array_schema("items", {
    **_FINDING_FIELDS,
    "lens": {"type": "string", "enum": ["per-stack"]},
    "severity": severity_enum_schema(),
    # Strict structured output requires both keys. Null means no known related
    # file or provenance; the host validates source_uids against actual records.
    "related_files": {"type": ["array", "null"], "items": REPOSITORY_FILE_PATH_SCHEMA},
    "source_uids": {"type": ["array", "null"], "items": {"type": "string"}},
})
RECOMMENDATION_VERDICTS_SCHEMA = result_array_schema("verdicts", {
    "issue_id": {"type": "integer"},
    "verdict": {"type": "string", "enum": ["consistent", "contradicts", "uncertain"]},
    "evidence": {"type": "string"},
    "unverified_assumptions": {"type": "array", "items": {"type": "string"}},
})

# Host-known deterministic check categories; check_claims resolves each to a repository-declared command.
CheckKind = Literal["lint", "typecheck", "test", "build", "check"]
# The verifier and fix-loop routing share this vocabulary. Only retargetable
# verdicts may provide a corrected path; phase_fix_verify enforces that rule.
FixVerifyVerdict = Literal["resolved", "unresolved", "wrong_target", "regressed"]
FIX_VERIFY_VERDICTS: tuple[str, ...] = get_args(FixVerifyVerdict)
FIX_VERIFY_ACTIONABLE_VERDICTS: tuple[str, ...] = ("unresolved", "wrong_target", "regressed")
FIX_VERIFY_RETARGETABLE_VERDICTS: tuple[str, ...] = ("wrong_target", "regressed")


class _FixVerifyVerdict(BaseModel):
    """One verifier outcome; the check fields select host-known checks, never shell text."""

    issue_id: int
    verdict: FixVerifyVerdict
    path: str | None
    reason: str
    check_command: str | None
    check_kind: CheckKind | None
    check_only: bool


class _FixVerifyVerdicts(BaseModel):
    verdicts: list[_FixVerifyVerdict]


FIX_VERIFY_VERDICTS_SCHEMA = strict_model_schema(_FixVerifyVerdicts)

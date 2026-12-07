"""Canonical claims, revision-sensitive challenge evidence and sealed output."""

from __future__ import annotations

import hashlib
import json
import math
import re
from collections import Counter
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from types import MappingProxyType
from typing import Any

import jsonschema

from daydream.backends import has_unicode_controls
from daydream.deep.diff import assignment_file_sets, diff_file_churn_key
from daydream.host_tools import _MAX_ARGUMENT_BYTES
from daydream.immutable_review import IMMUTABLE_REVIEW_INPUT_SCHEMA, validate_immutable_input
from daydream.json_utils import canonical_json, validate_json_schema
from daydream.operator_instructions import is_valid_operator_instructions_descriptor
from daydream.output_schema import severity_enum_schema, strict_object
from daydream.repository_paths import REPOSITORY_FILE_PATH_MAX_LENGTH
from daydream.review_budget import STOP_SCHEMA
from daydream.review_result import TERMINAL_RESULT_SCHEMA, validate_terminal_result
from daydream.review_source_refs import (
    SOURCE_REF_SCHEMA,
    SOURCE_REFS_SCHEMA,
    SOURCE_SELECTORS_SCHEMA,
    source_id,
    source_revision,
    validate_source_refs,
)
from daydream.severity import model_facing_levels

_TEXT = {"type": "string", "minLength": 1, "maxLength": 4096}
_ID = {"type": "string", "maxLength": 512}
# An unsplit file's target id is its path.
_TARGET_ID = {"type": "string", "maxLength": REPOSITORY_FILE_PATH_MAX_LENGTH}
_NULLABLE_SELECTOR = {"type": ["string", "null"], "maxLength": 4096}
# Each native submission admits a bounded batch; the population itself is unbounded
# here and limited only by capture, retained-coverage and transport bounds below.
# One maximal claim must stay submittable; reuse the existing host argument bound.
COMMITTED_SUBMISSION_MAX_BYTES = _MAX_ARGUMENT_BYTES
# Instructions ask for batches this size; preflight requires one to fit native output.
COMMITTED_BATCH_OUTPUT_BYTES = 32 * 1024
# Reasons stay small enough that a full shard of worst-case decisions (four refs
# each, target ids up to 4096 path bytes without control characters) always fits
# the shared 256 KiB per-scope retained attribution bound.
COMMITTED_REASON_MAX_CHARS = 1024
COVERAGE_SHARD_TARGETS = 12
COVERAGE_MAX_SHARDS = 10000
CATALOG_PAGE_MAX_BYTES = 16 * 1024
LOOKUP_PAGE_MAX_BYTES = 32 * 1024
# Preflight bound for any single tool result: stock Pi read/grep cap output at 50 KB,
# and a lookup page plus its compact mapping stays below this.
LARGEST_TOOL_RESULT_BYTES = 64 * 1024
LOOKUP_TOOL = "review_source"
ADMIT_TOOL = "review_admit"
LOOKUP_SCHEMA = strict_object({
    "target_id": _NULLABLE_SELECTOR, "path": _NULLABLE_SELECTOR,
    # Captured author text, which assignments name by size and digest and never carry.
    "historical_context": {"anyOf": [{"type": "string", "enum": ["title", "body", "context"]}, {"type": "null"}]},
    "cursor": {"type": ["string", "null"], "maxLength": 256},
})


def _array(items: dict[str, Any], limit: int = 128, **constraints: Any) -> dict[str, Any]:
    return {"type": "array", "maxItems": limit, "items": items, **constraints}


def _claim_schema(*, selectors: bool) -> dict[str, Any]:
    return strict_object({
        "uid": _ID,
        "revision": {"type": "integer", "minimum": 0},
        "source_uids": _array(_ID, uniqueItems=True),
        "title": _TEXT,
        "payload": strict_object({
            **{key: _TEXT for key in ("claim", "trigger", "consequence", "grounds", "file")},
            "line": {"type": ["integer", "null"], "minimum": 1},
            "severity": severity_enum_schema(),
            "evidence_refs": SOURCE_SELECTORS_SCHEMA if selectors else SOURCE_REFS_SCHEMA,
        }),
    })


def assignment_schema(kind: str, *, selectors: bool) -> dict[str, Any]:
    """Use the same assignment shape for model selectors and canonical host output."""
    fields: dict[str, Any] = (
        {"target_id": _TARGET_ID, "status": {"enum": ["reviewed", "not_reviewed"]},
         "reason": {"type": "string", "maxLength": COMMITTED_REASON_MAX_CHARS}}
        if kind == "discovery" else
        {"uid": _ID, "revision": {"type": "integer", "minimum": 1},
         "verdict": {"enum": ["confirmed", "rejected", "unresolved"]}, "grounds": _TEXT}
    )
    fields["evidence_refs"] = SOURCE_SELECTORS_SCHEMA if selectors else SOURCE_REFS_SCHEMA
    return strict_object({
        "targets" if kind == "discovery" else "verdicts": _array(strict_object(fields)),
        "claims": _array(_claim_schema(selectors=selectors)),
    })


def receipt_schema(kind: str) -> dict[str, Any]:
    """Compact canonical answer to one admitted batch; Review alone retains whole state."""
    count = {"type": "integer", "minimum": 0}
    return strict_object({
        "assignment": {"const": kind},
        "work_id": _ID,
        "final": {"type": "boolean"},
        "admitted": strict_object({"decisions": count, "claims": _array(strict_object({
            "uid": _ID, "revision": {"type": "integer", "minimum": 1}, "title": _TEXT}))}),
        "progress": strict_object({
            "decided": count, "total": count, "remaining": count,
            "next_undecided": _array(_TARGET_ID, 8), "pending_challenge": count,
        }),
    })


def coverage_shards(assignments: list[dict[str, Any]]) -> list[list[dict[str, Any]]]:
    """Partition planned targets in inventory order into fixed retained-coverage scopes."""
    return [assignments[index:index + COVERAGE_SHARD_TARGETS]
            for index in range(0, len(assignments), COVERAGE_SHARD_TARGETS)]


def shard_scope_id(index: int) -> str:
    return f"committed:{index:05d}"


def _is_finite_number(value: Any) -> bool:
    return not isinstance(value, bool) and isinstance(value, (int, float)) and math.isfinite(value)


def is_valid_system1_triaged(meta: Any, *, file_path: str) -> bool:
    """Validate host-authored System 1 non-behavioral fast-path metadata on one assignment part."""
    if not isinstance(meta, dict) or set(meta) != {"model", "p_non_behavioral", "p_cross_file", "threshold"}:
        return False
    model, p_nb, p_cf, threshold = meta["model"], meta["p_non_behavioral"], meta["p_cross_file"], meta["threshold"]
    if not isinstance(model, str) or not model.strip() or len(model) > 256:
        return False
    if not all(_is_finite_number(v) for v in (p_nb, p_cf, threshold)):
        return False
    if not (0.5 < float(threshold) <= float(p_nb) <= 1.0 and 0.0 <= float(p_cf) <= 0.5):
        return False
    from daydream.system1 import path_is_hard_denied

    return not path_is_hard_denied(file_path)


def _host_decision_reason(part: dict[str, Any]) -> str | None:
    if part.get("binary"):
        return "binary change: no text content"
    meta = part.get("system1_triaged")
    if meta is not None and is_valid_system1_triaged(meta, file_path=str(part.get("file", ""))):
        p_nb = float(meta["p_non_behavioral"])
        return f"system1_triaged: non-behavioral change (p={p_nb:.3f}, model={meta['model']})"
    return None


def is_host_decided_part(part: dict[str, Any]) -> bool:
    """Whether the host, rather than a review model, owns this target's decision."""
    return _host_decision_reason(part) is not None


def host_decision(part: dict[str, Any]) -> dict[str, Any]:
    """The host's decision for a binary target or an opt-in System 1 non-behavioral fast-path target."""
    reason = _host_decision_reason(part)
    if reason is None:
        raise ValueError(f"target {part.get('target_id')!r} is not host-decided")
    return {"target_id": part["target_id"], "status": "reviewed", "reason": reason,
            "evidence_refs": part["source_refs"]}


HOST_SYSTEM1_CHALLENGE_WORK_ID = "host:system1"
HOST_SYSTEM1_REJECTION_PREFIX = "system1_fast_rejected: "


def is_host_system1_rejection_verdict(verdict: Any) -> bool:
    """Whether *verdict* is a valid host System 1 fast-rejection (never a confirmation)."""
    if not isinstance(verdict, dict):
        return False
    return (
        verdict.get("work_id") == HOST_SYSTEM1_CHALLENGE_WORK_ID
        and verdict.get("verdict") == "rejected"
        and isinstance(verdict.get("grounds"), str)
        and verdict["grounds"].startswith(HOST_SYSTEM1_REJECTION_PREFIX)
    )


def all_claims_host_rejected(claims: list[dict[str, Any]]) -> bool:
    """Whether every claim was rejected by host System 1 fast-rejection (so no System 2 challenge was required)."""
    return bool(claims) and all(
        claim.get("disposition") == "rejected"
        and any(
            verdict.get("revision") == claim.get("revision") and is_host_system1_rejection_verdict(verdict)
            for verdict in claim.get("challenge_evidence", [])
        )
        for claim in claims
    )


# Work records, attribution, per-execution capacity evidence, the cross_assignment phase (#1628) and claim severity.
# A committed result over tracked uncommitted edits (#1828) is its own variant, as a captured local source is.
# Each execution entry carries its stop record and the terminal result its cause (#1959).
# Execution entries keep only the dispatch allocation, without start counts (#1992).
# Sealed results carry the review-level confidence score (#2043).
# Sealed results carry the opt-in change summary (#2049) and risk level (#2050).
RESULT_VERSIONS = {"committed": 26, "immutable": 27, "local": 28, "worktree": 29}
REQUIRED_PHASES = ["challenge", "cross_assignment"]
# Investigation kinds decide owned targets and propose new concerns; challenge judges claim revisions.
INVESTIGATION_KINDS = frozenset({"discovery", "follow_up", "cross_assignment"})
WORK_KINDS = [*sorted(INVESTIGATION_KINDS), "challenge"]
CONFIDENCE_SCORER_VERSION = 1
RISK_SCORER_VERSION = 1
REVIEW_RISK_INSTRUCTION = (
    "Classify the inherent operational and security risk level of this code change "
    "based strictly on what the changed code does, not on file names or paths."
)
REVIEW_RISK_CRITERIA: Mapping[str, str] = MappingProxyType({
    "low": (
        "Low risk: isolated, easily reversible change with narrow behavioral impact "
        "(docs, comments, formatting, tests, local refactoring, or non-critical logging/UI "
        "tweaks that cannot corrupt data, weaken security, or disrupt core paths)."
    ),
    "medium": (
        "Medium risk: routine behavioral change with contained blast radius "
        "(application logic, APIs, state handling, or configuration where a defect affects "
        "a feature or subset of users and recovery is straightforward)."
    ),
    "high": (
        "High risk: complex or wide-blast-radius change to core workflows "
        "(concurrency, external contracts, persistence/caching, error recovery, build/deploy "
        "automation, or shared libraries where a mistake could cause outage, silent "
        "corruption, or broad regressions)."
    ),
    "critical": (
        "Critical risk: change to security, auth, billing, or irreversible data boundaries "
        "(authentication, authorization, cryptography, secrets/credentials, financial flows, "
        "irreversible schema/data migrations, or access controls where a mistake could cause "
        "a breach, data loss, or severe irreversible harm)."
    ),
})
RISK_LEVELS: tuple[str, ...] = tuple(REVIEW_RISK_CRITERIA)
CHANGE_SUMMARY_GENERATOR_VERSION = 1
CHANGE_SUMMARY_MAX_FILES = 25
CHANGE_SUMMARY_OVERVIEW_MAX_CHARS = 600
CHANGE_SUMMARY_MAX_BULLETS = 8
CHANGE_SUMMARY_BULLET_MAX_CHARS = 240
CHANGE_SUMMARY_FILE_DESC_MAX_CHARS = 200
_SUMMARY_MARKUP_RE = re.compile(r"--!?>|```|~~~|!\[|\][(:]|<[A-Za-z/!?]")
REVIEW_CONFIDENCE_CRITERIA: tuple[str, ...] = (
    "Critical problems: the change is broken or unsafe on a main path "
    "(data loss, a security hole, or a crash) and needs rework before merge.",
    "Critical problems: at least one confirmed finding is a severe defect "
    "that must be fixed before merge.",
    "Significant bugs: the confirmed findings are real bugs in behaviour "
    "that users or callers depend on.",
    "Implementation issues: the confirmed findings are real but contained "
    "problems with limited impact.",
    "Minor polish: the confirmed findings are small, low-risk improvements.",
)


def unscored_confidence(reason: str) -> dict[str, Any]:
    """Build an unscored sealed confidence object."""
    return {"score": None, "rationale": None, "scorer": None, "unscored": reason}


def scored_confidence(
    score: int,
    findings: Sequence[Mapping[str, Any]],
    *,
    scorer_id: str,
    model: str | None,
) -> dict[str, Any]:
    """Build a scored sealed confidence object with host-composed rationale."""
    if score == 5:
        rationale = "Complete review with no findings."
    else:
        counts = Counter(finding["payload"]["severity"] for finding in findings)
        breakdown = ", ".join(f"{counts[sev]} {sev}" for sev in model_facing_levels() if counts[sev])
        total = len(findings)
        label = REVIEW_CONFIDENCE_CRITERIA[score].split(":", 1)[0]
        rationale = f"{label}: {total} finding{'' if total == 1 else 's'} to resolve ({breakdown})."
    return {
        "score": score,
        "rationale": rationale,
        "scorer": {"id": scorer_id, "version": CONFIDENCE_SCORER_VERSION, "model": model},
        "unscored": None,
    }


def unrated_risk(reason: str) -> dict[str, Any]:
    """Build an unrated sealed risk object."""
    return {"level": None, "rationale": None, "scorer": None, "unrated": reason}


def rated_risk(
    level: str,
    *,
    total_files: int,
    added_lines: int,
    removed_lines: int,
    scorer_id: str,
    model: str | None,
) -> dict[str, Any]:
    """Build a rated sealed risk object with host-composed rationale derived from REVIEW_RISK_CRITERIA."""
    summary = REVIEW_RISK_CRITERIA[level].split(" (", 1)[0]
    rationale = (
        f"{summary} ({total_files} file{'' if total_files == 1 else 's'}, "
        f"+{added_lines}/-{removed_lines} lines)."
    )
    return {
        "level": level,
        "rationale": rationale,
        "scorer": {"id": scorer_id, "version": RISK_SCORER_VERSION, "model": model},
        "unrated": None,
    }


def validate_summary_text(value: str, *, max_chars: int) -> str | None:
    """Return an error reason if *value* violates single-line plain-text summary bounds, else ``None``."""
    if not value.strip():
        return "must not be blank"
    if len(value) > max_chars:
        return f"exceeds {max_chars} characters"
    if has_unicode_controls(value):
        return "must be single-line plain text without control or bidi characters"
    if _SUMMARY_MARKUP_RE.search(value):
        return "must be plain text without HTML tags/comments, code fences, or Markdown links/images"
    return None


def unavailable_change_summary(reason: str) -> dict[str, Any]:
    """Build an unavailable sealed change_summary object."""
    return {
        "overview": None,
        "key_changes": None,
        "files": None,
        "total_files": None,
        "more_files": None,
        "generator": None,
        "unavailable": reason,
    }


def built_change_summary(
    *,
    overview: str,
    key_changes: Sequence[str],
    files: Sequence[Mapping[str, Any]],
    total_files: int,
    model: str | None,
) -> dict[str, Any]:
    """Build a populated sealed change_summary object from validated prose and host stats."""
    rows = [dict(entry) for entry in files]
    return {
        "overview": overview,
        "key_changes": list(key_changes),
        "files": rows,
        "total_files": total_files,
        "more_files": total_files - len(rows),
        "generator": {"id": "model", "version": CHANGE_SUMMARY_GENERATOR_VERSION, "model": model},
        "unavailable": None,
    }


def delivered_findings(claims: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Confirmed claims, less each one that another confirmed claim names in its ``source_uids``.

    A confirmed synthesis delivers its predecessors' defect in their place; a rejected or unresolved one does not.
    """
    confirmed = [claim for claim in claims if claim["disposition"] == "confirmed"]
    subsumed = {uid for claim in confirmed for uid in claim["source_uids"]}
    return [claim for claim in confirmed if claim["uid"] not in subsumed]


def planned_work_id(revision: dict[str, Any], assignments: list[dict[str, Any]]) -> str:
    return hashlib.sha256(canonical_json({"revision": revision, "assignments": assignments}).encode()).hexdigest()


_VERDICT_ITEMS = assignment_schema("challenge", selectors=False)["properties"]["verdicts"]
_RECORD_SCHEMA = strict_object({
    **_claim_schema(selectors=False)["properties"],
    "item_uid": _ID,
    "id": {"type": "integer", "minimum": 1},
    "disposition": {"enum": ["confirmed", "rejected", "unresolved"]},
    # Originating work and the work that authored the current revision.
    "work_id": _ID, "revised_by": _ID,
    "challenge_evidence": {**_VERDICT_ITEMS, "items": strict_object({
        **_VERDICT_ITEMS["items"]["properties"], "work_id": _ID})},
})
_REVISION_REF = strict_object({"uid": _ID, "revision": {"type": "integer", "minimum": 1}})
_WORK_SCHEMA = strict_object({
    "work_id": _ID, "kind": {"enum": WORK_KINDS}, "parents": {"type": "array", "items": _ID},
    "state": {"enum": ["planned", "open", "accepted", "closed", "superseded"]},
    "targets": {"type": "array", "items": _TARGET_ID},
    "claims": {"type": "array", "items": _REVISION_REF},
    "superseded_by": {"type": "array", "items": _ID},
    "admitted_targets": {"type": "array", "items": _TARGET_ID},
    "admitted_claims": {"type": "array", "items": _REVISION_REF},
    "verdicts": {"type": "array", "items": _REVISION_REF},
})
_SCORER_SCHEMA = {"anyOf": [{"type": "null"}, strict_object({
    "id": {"type": "string", "enum": ["system1", "model"]},
    "version": {"type": "integer", "minimum": 1},
    "model": {"type": ["string", "null"]},
})]}
_CONFIDENCE_UNSCORED_REASONS = ("incomplete_coverage", "nothing_reviewed", "scorer_unavailable", "scorer_failed")
_RISK_UNRATED_REASONS = ("not_requested", *_CONFIDENCE_UNSCORED_REASONS)
_CONFIDENCE_SCHEMA = strict_object({
    "score": {"type": ["integer", "null"], "minimum": 0, "maximum": 5},
    "rationale": {"type": ["string", "null"], "minLength": 1, "maxLength": 240},
    "scorer": _SCORER_SCHEMA,
    "unscored": {"anyOf": [
        {"type": "string", "enum": list(_CONFIDENCE_UNSCORED_REASONS)},
        {"type": "null"},
    ]},
})
_RISK_SCHEMA = strict_object({
    "level": {"anyOf": [{"type": "string", "enum": list(RISK_LEVELS)}, {"type": "null"}]},
    "rationale": {"type": ["string", "null"], "minLength": 1, "maxLength": 240},
    "scorer": _SCORER_SCHEMA,
    "unrated": {"anyOf": [
        {"type": "string", "enum": list(_RISK_UNRATED_REASONS)},
        {"type": "null"},
    ]},
})
CHANGE_SUMMARY_KEY_CHANGES_SCHEMA: dict[str, Any] = {
    "type": "array",
    "minItems": 1,
    "maxItems": CHANGE_SUMMARY_MAX_BULLETS,
    "items": {"type": "string", "minLength": 1, "maxLength": CHANGE_SUMMARY_BULLET_MAX_CHARS},
}
CHANGE_SUMMARY_RECEIPT_SCHEMA = strict_object({"status": {"const": "accepted"}})
_SUMMARY_FILE_SCHEMA = strict_object({
    "path": _TARGET_ID,
    "added_lines": {"type": "integer", "minimum": 0},
    "removed_lines": {"type": "integer", "minimum": 0},
    "binary": {"type": "boolean"},
    "description": {"type": "string", "minLength": 1, "maxLength": CHANGE_SUMMARY_FILE_DESC_MAX_CHARS},
})
_CHANGE_SUMMARY_SCHEMA = strict_object({
    "overview": {"type": ["string", "null"], "minLength": 1, "maxLength": CHANGE_SUMMARY_OVERVIEW_MAX_CHARS},
    "key_changes": {"anyOf": [{"type": "null"}, CHANGE_SUMMARY_KEY_CHANGES_SCHEMA]},
    "files": {"anyOf": [
        {"type": "null"},
        {"type": "array", "minItems": 1, "maxItems": CHANGE_SUMMARY_MAX_FILES, "items": _SUMMARY_FILE_SCHEMA},
    ]},
    "total_files": {"type": ["integer", "null"], "minimum": 1},
    "more_files": {"type": ["integer", "null"], "minimum": 0},
    "generator": {"anyOf": [
        {"type": "null"},
        strict_object({
            "id": {"type": "string", "enum": ["model"]},
            "version": {"type": "integer", "minimum": 1},
            "model": {"type": ["string", "null"]},
        }),
    ]},
    "unavailable": {"anyOf": [
        {"type": "null"},
        {"type": "string", "enum": ["not_requested", "no_changes", "incomplete_review", "generation_failed"]},
    ]},
})
COMMITTED_RESULT_SCHEMA = strict_object({
    "schema_version": {"const": RESULT_VERSIONS["committed"]},
    "run_id": _TEXT,
    "analyzed_revision": TERMINAL_RESULT_SCHEMA["properties"]["analyzed_revision"],
    "planned_work_id": {"type": "string", "pattern": "^[0-9a-f]{64}$"},
    "assignments": _array({
        "type": "object",
        "required": ["target_id", "file", "source_refs"],
        "properties": {
            "target_id": _TARGET_ID, "file": _TEXT,
            "source_refs": {"type": "array", "minItems": 1, "items": SOURCE_REF_SCHEMA},
        },
    }, COVERAGE_SHARD_TARGETS * COVERAGE_MAX_SHARDS),
    **{key: {"type": "array", "items": _RECORD_SCHEMA} for key in ("claims", "findings")},
    "work": {"type": "array", "items": _WORK_SCHEMA},
    "terminal_result": TERMINAL_RESULT_SCHEMA,
    "confidence": _CONFIDENCE_SCHEMA,
    "risk": _RISK_SCHEMA,
    "change_summary": _CHANGE_SUMMARY_SCHEMA,
    "settings": {"type": "object"},
    "execution": {"type": "array", "items": strict_object({
        "assignment": _TEXT, "work_id": {"type": ["string", "null"], "maxLength": 512},
        **{key: {"type": "boolean"} for key in ("accepted", "settled", "cleanup_complete")},
        "stop": {"anyOf": [{"type": "null"}, STOP_SCHEMA]},
        # The dispatch's tool-call allocation.
        "allocation": {"type": ["integer", "null"], "minimum": 0},
    })},
})
IMMUTABLE_COMMITTED_RESULT_SCHEMA = strict_object({
    **COMMITTED_RESULT_SCHEMA["properties"],
    "schema_version": {"const": RESULT_VERSIONS["immutable"]},
    "immutable_input": IMMUTABLE_REVIEW_INPUT_SCHEMA,
})
LOCAL_REVIEW_RESULT_SCHEMA = strict_object({
    **COMMITTED_RESULT_SCHEMA['properties'], 'schema_version': {'const': RESULT_VERSIONS['local']},
})
WORKTREE_RESULT_SCHEMA = strict_object({
    **COMMITTED_RESULT_SCHEMA['properties'], 'schema_version': {'const': RESULT_VERSIONS['worktree']},
})


def validate_committed_result(value: dict[str, Any]) -> None:
    """Reject identity drift, unchecked publication and manufactured completion."""
    try:
        version = value.get("schema_version")
        if type(version) is not int or version not in RESULT_VERSIONS.values():
            raise ValueError("unsupported committed review result version; restart review")
        validate_json_schema(value, {RESULT_VERSIONS["committed"]: COMMITTED_RESULT_SCHEMA,
                                    RESULT_VERSIONS["immutable"]: IMMUTABLE_COMMITTED_RESULT_SCHEMA,
                                    RESULT_VERSIONS["local"]: LOCAL_REVIEW_RESULT_SCHEMA,
                                    RESULT_VERSIONS["worktree"]: WORKTREE_RESULT_SCHEMA}[version])
    except jsonschema.ValidationError as exc:
        raise ValueError(f"invalid committed review at {exc.json_path}") from exc
    terminal = value["terminal_result"]
    revision = value["analyzed_revision"]
    if (('source_id' in revision) != (version == RESULT_VERSIONS["local"])
            or ('tracked_worktree_edits' in revision) != (version == RESULT_VERSIONS["worktree"])):
        raise ValueError('result version does not match captured source identity; restart review')
    if version == RESULT_VERSIONS["immutable"]:
        validate_immutable_input(value["immutable_input"])
        materialized = value["immutable_input"]["materialization"]
        if revision != {"head_sha": materialized["head_sha"],
                        "merge_base_sha": materialized["comparison_base_sha"],
                        "diff_key": materialized["review_diff_key"]}:
            raise ValueError("committed result differs from immutable materialization")
    validate_terminal_result(terminal, expected_head_sha=revision["head_sha"])
    if terminal["run_id"] != value["run_id"] or terminal["analyzed_revision"] != revision:
        raise ValueError("committed result differs from terminal run/source identity")
    assignments = value["assignments"]
    if value["planned_work_id"] != planned_work_id(revision, assignments):
        raise ValueError("committed result differs from complete planned work")
    by_target = {part["target_id"]: part for part in assignments}
    if len(by_target) != len(assignments):
        raise ValueError("duplicate assignment identity")
    shards = coverage_shards(assignments)
    if (
        [(scope["scope_id"], scope["stack"], scope["shard"], scope["files"])
            for scope in terminal["planned_scopes"]]
        != [(shard_scope_id(index), "committed", index, sorted({part["file"] for part in shard}))
            for index, shard in enumerate(shards)]
        or terminal["required_phases"] != (REQUIRED_PHASES if assignments else ["no_diff"])
    ):
        raise ValueError("terminal coverage differs from complete planned work")
    shard_targets = {shard_scope_id(index): {part["target_id"] for part in shard}
                     for index, shard in enumerate(shards)}
    expected_refs = [ref for part in assignments for ref in part["source_refs"]]

    def check_refs(refs: list[dict[str, Any]], expected: list[dict[str, Any]], *, assigned: bool = True) -> None:
        if any(
            ref["revision"] != source_revision(revision, ref['side'])
            or ref["role"] == "assigned"
            and ref["artifact_sha256"] != revision["diff_key"]
            for ref in refs
        ):
            raise ValueError("source reference differs from captured revision/diff")
        primary = [ref for ref in refs if ref["role"] == "assigned"]
        if not validate_source_refs(primary, expected, revision=revision, require_assigned=assigned):
            raise ValueError("source reference differs from planned assignment")

    for part in assignments:
        if "system1_triaged" in part and not is_valid_system1_triaged(part["system1_triaged"], file_path=part["file"]):
            raise ValueError("invalid host system1_triaged attribution on assignment")
        # Inventories retain every planned source; only submitted citations
        # share the four-reference bound. Validate each inventory identity.
        for ref in part["source_refs"]:
            check_refs([ref], [ref])
    for outcome in terminal["stack_outcomes"]:
        decisions = outcome.get("target_decisions", [])
        actual = {decision["target_id"] for decision in decisions}
        expected_targets = shard_targets[outcome["scope_id"]]
        # Every planned target retains a typed decision: unfinished work is explicit per target.
        if actual != expected_targets:
            raise ValueError("terminal target decisions differ from planned assignment")
        for decision in decisions:
            check_refs(
                decision["evidence_refs"],
                by_target[decision["target_id"]]["source_refs"],
                assigned=decision["status"] == "reviewed",
            )
    work = {record["work_id"]: record for record in value["work"]}
    _validate_work(value["work"], work, by_target, terminal)
    claims = value["claims"]
    known = {c["uid"] for c in claims}
    if len(known) != len(claims) or len({c["item_uid"] for c in claims}) != len(claims):
        raise ValueError("duplicate claim identity")
    for claim in claims:
        if (
            not claim["uid"]
            or not claim["item_uid"]
            or claim["revision"] < 1
            or claim["uid"] in claim["source_uids"]
            or not set(claim["source_uids"]) <= known
            or {"uid": claim["uid"], "revision": 1} not in work.get(claim["work_id"], {}).get("admitted_claims", [])
            or {"uid": claim["uid"], "revision": claim["revision"]}
            not in work.get(claim["revised_by"], {}).get("admitted_claims", [])
        ):
            raise ValueError("invalid retained claim identity/provenance")
        check_refs(claim["payload"]["evidence_refs"], expected_refs)
        for verdict in claim["challenge_evidence"]:
            check_refs(verdict["evidence_refs"], expected_refs)
            invalid_verdict = (
                verdict["uid"] != claim["uid"]
                or verdict["revision"] > claim["revision"]
                or (
                    # Host System 1 may ONLY fast-reject; it can never confirm or defer a claim.
                    not is_host_system1_rejection_verdict(verdict)
                    if verdict["work_id"] == HOST_SYSTEM1_CHALLENGE_WORK_ID
                    else (
                        not verdict["grounds"].strip()
                        or work.get(verdict["work_id"], {}).get("kind") != "challenge"
                        or {"uid": verdict["uid"], "revision": verdict["revision"]}
                        not in work[verdict["work_id"]]["verdicts"]
                        # A current-revision verdict comes from a context distinct from that revision's author.
                        or verdict["revision"] == claim["revision"] and verdict["work_id"] == claim["revised_by"]
                    )
                )
            )
            if invalid_verdict:
                raise ValueError("invalid retained challenge evidence")
        if claim["disposition"] != "unresolved" and not any(
            verdict["revision"] == claim["revision"] and verdict["verdict"] == claim["disposition"]
            for verdict in claim["challenge_evidence"]
        ):
            raise ValueError("publication/rejection requires current-revision challenge evidence")
    if value["findings"] != delivered_findings(claims):
        raise ValueError("findings differ from challenged publication claims")
    # A decomposed review may only record cross_assignment as noop=True when host System 1 verified decoupled batches.
    if (value["settings"].get("assignment_policy") or {}).get("decomposed"):
        cross_outcome = next(
            (o for o in terminal.get("phase_outcomes", []) if o.get("phase") == "cross_assignment"),
            None,
        )
        if cross_outcome is not None and cross_outcome.get("noop") is True:
            cross_meta = value["settings"].get("system1_cross_assignment")
            if not (
                isinstance(cross_meta, dict)
                and cross_meta.get("action") == "host_noop"
                and type(cross_meta.get("cross_batch_edges")) is int
                and cross_meta["cross_batch_edges"] == 0
                and _is_finite_number(cross_meta.get("p_cross_needed"))
                and _is_finite_number(cross_meta.get("threshold"))
                and 0.0 <= float(cross_meta["p_cross_needed"]) < float(cross_meta["threshold"]) <= 0.5
            ):
                raise ValueError("decomposed cross_assignment noop requires valid host System 1 metadata")
    if "operator_instructions" in value["settings"] and not is_valid_operator_instructions_descriptor(
        value["settings"]["operator_instructions"]
    ):
        raise ValueError("operator instructions are sealed as their size and digest only")
    native_assignments = {e["assignment"] for e in value["execution"]}
    superseded = {wid for wid, record in work.items() if record["state"] == "superseded"}
    # A dispatch the schedule refused stays evidence once later work finished what it held, as superseded work does.
    refused = {index for index, e in enumerate(value["execution"]) if e["work_id"] is None
               and e["assignment"] in WORK_KINDS}
    if any(e["work_id"] is not None and e["work_id"] not in work for e in value["execution"]):
        raise ValueError("execution evidence differs from retained work")
    if terminal["cause"] is not None and terminal["cause"] not in [
            e["stop"] for e in value["execution"] if e["work_id"] not in superseded]:
        raise ValueError("terminal cause is not a retained execution stop")
    # Current accepted work decides completion; superseded attempts remain evidence only.
    if terminal["analysis_state"] == "complete" and (
        any(not is_host_decided_part(part) for part in assignments) and not native_assignments & INVESTIGATION_KINDS
        or claims and not all_claims_host_rejected(claims) and "challenge" not in native_assignments
        or any(c["disposition"] == "unresolved" for c in claims)
        or any(record["state"] != "accepted" for wid, record in work.items() if wid not in superseded)
        or any(
            not e["settled"] or not e["accepted"] or not e["cleanup_complete"] or e["stop"] is not None
            for index, e in enumerate(value["execution"]) if e["work_id"] not in superseded and index not in refused
        )
    ):
        raise ValueError("unfinished obligations/native execution cannot be complete")
    confidence = value["confidence"]
    scored = confidence["score"] is not None
    if (
        scored == (confidence["unscored"] is not None)
        or (confidence["rationale"] is not None) != scored
        or (confidence["scorer"] is not None) != scored
    ):
        raise ValueError("confidence must carry either score/rationale/scorer or an unscored reason")
    complete = terminal["analysis_state"] == "complete"
    if complete and confidence["unscored"] == "incomplete_coverage":
        raise ValueError("complete review confidence cannot be unscored as incomplete_coverage")
    if not complete and confidence["unscored"] != "incomplete_coverage":
        raise ValueError("incomplete review confidence must be unscored as incomplete_coverage")
    if confidence["score"] == 5 and value["findings"]:
        raise ValueError("confidence score 5 requires no delivered findings")
    risk = value["risk"]
    rated = risk["level"] is not None
    if (
        rated == (risk["unrated"] is not None)
        or (risk["rationale"] is not None) != rated
        or (risk["scorer"] is not None) != rated
    ):
        raise ValueError("risk must carry either level/rationale/scorer or an unrated reason")
    if complete and risk["unrated"] == "incomplete_coverage":
        raise ValueError("complete review risk cannot be unrated as incomplete_coverage")
    if not complete and risk["unrated"] not in {"not_requested", "incomplete_coverage"}:
        raise ValueError("incomplete review risk must be unrated as not_requested or incomplete_coverage")
    _validate_change_summary(value["change_summary"], assignments, terminal, native_assignments)


def _validate_change_summary(
    summary: dict[str, Any],
    assignments: list[dict[str, Any]],
    terminal: dict[str, Any],
    native_assignments: set[str],
) -> None:
    populated = summary["overview"] is not None
    summary_fields = ("overview", "key_changes", "files", "total_files", "more_files", "generator")
    if populated == (summary["unavailable"] is not None) or any(
        (summary[key] is not None) != populated for key in summary_fields
    ):
        raise ValueError("change_summary must carry either populated summary fields or an unavailable reason")
    if terminal["pipeline_state"] == "cancelled" or "source_integrity" in native_assignments:
        if summary["unavailable"] not in {"not_requested", "incomplete_review"}:
            raise ValueError(
                "cancelled or source-integrity-failed change_summary must be unavailable as "
                "not_requested or incomplete_review"
            )
    elif not assignments and summary["unavailable"] not in {"not_requested", "no_changes"}:
        raise ValueError("empty diff change_summary must be unavailable as not_requested or no_changes")
    if not populated:
        return
    changed_files, binary_files = assignment_file_sets(assignments)
    rows = summary["files"]
    if (
        summary["total_files"] != len(changed_files)
        or len(rows) != min(len(changed_files), CHANGE_SUMMARY_MAX_FILES)
        or summary["more_files"] != summary["total_files"] - len(rows)
    ):
        raise ValueError("change_summary file counts differ from captured diff")
    paths = [row["path"] for row in rows]
    if len(set(paths)) != len(paths) or not set(paths) <= changed_files:
        raise ValueError("change_summary files must be unique paths from the captured diff")
    if any(row["binary"] != (row["path"] in binary_files) for row in rows):
        raise ValueError("change_summary binary flags differ from captured diff")
    if rows != sorted(rows, key=diff_file_churn_key):
        raise ValueError("change_summary files must be ordered by descending changed lines then path")
    for label, values, limit in (
        ("overview", (summary["overview"],), CHANGE_SUMMARY_OVERVIEW_MAX_CHARS),
        ("key_changes", summary["key_changes"], CHANGE_SUMMARY_BULLET_MAX_CHARS),
        ("file description", (row["description"] for row in rows), CHANGE_SUMMARY_FILE_DESC_MAX_CHARS),
    ):
        if any(validate_summary_text(text, max_chars=limit) is not None for text in values):
            raise ValueError(f"change_summary {label} violates plain-text bounds")


def _validate_work(records: list[dict[str, Any]], work: dict[str, dict[str, Any]],
                   by_target: dict[str, dict[str, Any]], terminal: dict[str, Any]) -> None:
    """Responsibilities are disjoint, transfers are exact and each admission is credited once."""
    if len(work) != len(records):
        raise ValueError("duplicate work identity")
    order = {record["work_id"]: index for index, record in enumerate(records)}
    admitted: dict[str, str] = {}
    held: set[str] = set()
    for index, record in enumerate(records):
        if record["state"] != "superseded":
            if held & set(record["targets"]):
                raise ValueError("current work responsibilities overlap")
            held.update(record["targets"])
        if (
            any(order.get(parent, index) >= index for parent in record["parents"])
            or any(order.get(child, index) <= index for child in record["superseded_by"])
            or (record["state"] == "superseded") != bool(record["superseded_by"])
            or any(record["work_id"] not in work[child]["parents"] for child in record["superseded_by"])
            or not set(record["admitted_targets"]) <= set(record["targets"]) <= by_target.keys()
            or record["kind"] == "challenge" and record["targets"]
            or record["kind"] != "challenge" and (record["claims"] or record["verdicts"])
        ):
            raise ValueError("invalid retained work responsibility or transfer")
        for target in record["admitted_targets"]:
            if admitted.setdefault(target, record["work_id"]) != record["work_id"]:
                raise ValueError("duplicate completion credit for a target decision")
    decided = {d["target_id"]: d for outcome in terminal["stack_outcomes"] for d in outcome.get("target_decisions", [])}
    for target, decision in decided.items():
        if target not in admitted and (decision["status"] != "not_reviewed" or decision["evidence_refs"]
                                       or not decision["reason"].startswith("unsubmitted:")) and not (
                is_host_decided_part(by_target[target]) and decision == host_decision(by_target[target])):
            raise ValueError("target decision lacks admitting work attribution")


@dataclass(frozen=True)
class CommittedReviewResult:
    """Sealed JSON bytes plus independent installation, capture and delivery facts.

    ``summary`` is the validated review summary staged beside the sealed result, or ``None``
    when output staging failed before it was staged (``output_error`` says why).
    """

    json_text: str
    output_installed: bool
    capture_state: str
    delivery_state: str = "not_requested"
    output_error: str | None = None
    summary: dict[str, Any] | None = None

    def to_dict(self) -> dict[str, Any]:
        value: dict[str, Any] = json.loads(self.json_text)
        return value

    @property
    def complete(self) -> bool:
        return self.output_installed and self.to_dict()["terminal_result"]["analysis_state"] == "complete"


def fragment_spans(assignments: list[dict[str, Any]]) -> dict[str, tuple[int, int]]:
    """Summarized complete-line span of each fragment-only reference, which carries no source range."""
    spans: dict[str, tuple[int, int]] = {}
    for part in assignments:
        if part["kind"] == "continuation":
            summary = part["source_summary"][0]
            for ref in part["source_refs"]:
                span = summary.get(ref["side"]) if ref["side"] in {"old", "new"} else None
                if span is not None:
                    spans[source_id(ref)] = (span["start"], span["end"])
    return spans


def reference_covers(ref: dict[str, Any], payload: dict[str, Any], spans: dict[str, tuple[int, int]]) -> bool:
    """Whether a reference of the claim's file covers its line, by range or summarized fragment span."""
    if ref["path"] != payload["file"]:
        return False
    bounds = ref["source_range"]
    if bounds is not None:
        return bool(bounds["start"] <= payload["line"] <= bounds["end"])
    span = spans.get(source_id(ref)) if ref["role"] == "assigned" else None
    return span is not None and span[0] <= payload["line"] <= span[1]


def head_line(claim: dict[str, Any], spans: dict[str, tuple[int, int]]) -> int | None:
    """The claim's line as a head line: only when a new-side reference of its file covers it."""
    payload = claim["payload"]
    if payload["line"] is not None and any(
            ref["side"] == "new" and reference_covers(ref, payload, spans) for ref in payload["evidence_refs"]):
        return int(payload["line"])
    return None

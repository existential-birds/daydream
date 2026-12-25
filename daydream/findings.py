"""Strict findings handoff from unprivileged analysis to privileged posting.

Artifacts carry raw finding fields and placement, never rendered comments. The
poster validates size, schema and event identity, reconciles prior bot comments and
publishes without PR checkout access.
"""

from __future__ import annotations

import copy
import hashlib
import json
import logging
from dataclasses import asdict, dataclass
from typing import TYPE_CHECKING, Annotated, Literal, Self

from pydantic import Field, JsonValue, TypeAdapter, ValidationError, ValidationInfo, model_validator

from daydream.committed_review_model import HOST_STATUSES, head_line
from daydream.git.models import RepoId
from daydream.json_utils import atomic_write_bytes
from daydream.repo_config import StrictModel
from daydream.repository_rules import RuleId
from daydream.review_budget import ReasonCode, StopRecord
from daydream.review_output import ReviewContext
from daydream.review_publish.models import (
    FindingPlacement,
    InlineComment,
    PRInfo,
    ReviewFinding,
    placement_entry,
    placement_from_entry,
)
from daydream.review_publish.placement import place_findings
from daydream.review_result import PhaseOutcome, TerminalResult, validate_immutable_input, validate_terminal_result

if TYPE_CHECKING:
    from collections.abc import Iterator, Mapping, Sequence
    from pathlib import Path

    from daydream.committed_review_model import Claim, SealedReview
    from daydream.git.repo import GitRepo
    from daydream.review_result import AnalyzedSubject

FINDINGS_SCHEMA_VERSION = 8
IMMUTABLE_FINDINGS_SCHEMA_VERSION = 9
RULES_FINDINGS_SCHEMA_VERSION = 10
IMMUTABLE_RULES_FINDINGS_SCHEMA_VERSION = 11
_IMMUTABLE_VERSIONS = frozenset({IMMUTABLE_FINDINGS_SCHEMA_VERSION, IMMUTABLE_RULES_FINDINGS_SCHEMA_VERSION})
_RULES_VERSIONS = frozenset({RULES_FINDINGS_SCHEMA_VERSION, IMMUTABLE_RULES_FINDINGS_SCHEMA_VERSION})
_SUPPORTED_VERSIONS = frozenset({
    FINDINGS_SCHEMA_VERSION,
    IMMUTABLE_FINDINGS_SCHEMA_VERSION,
    RULES_FINDINGS_SCHEMA_VERSION,
    IMMUTABLE_RULES_FINDINGS_SCHEMA_VERSION,
})
MAX_ARTIFACT_BYTES = 1_048_576
# Verification artifacts dropped first to fit the cap; the test verdict goes last.
_KEEP_PRIORITY = {"test-verdict.json": 2, "remote-ci-verdict.json": 1}
_PLACEMENT_ORDER = ("inline", "file", "body")

Artifact = dict[str, JsonValue]
JsonObject = dict[str, JsonValue]


class FindingsValidationError(Exception):
    """Artifact read/write size, parse, schema or event-binding validation failed."""


class _Entry(StrictModel):
    fingerprint: Annotated[str, Field(pattern=r"^[0-9a-f]{64}$")]
    path: str
    title: str
    body: str
    line: int | None
    placement: Literal["inline", "file", "body"]
    severity: str | None
    confidence: str | None
    rule_id: RuleId | None = None

    @model_validator(mode="after")
    def _check_rule_id(self, info: ValidationInfo[object]) -> Self:
        ctx = info.context
        require = bool(isinstance(ctx, dict) and ctx.get("require_rule_id"))
        has_key = "rule_id" in self.model_fields_set
        if require and not has_key:
            raise ValueError("rule_id is required for rules schema versions")
        if not require and has_key:
            raise ValueError("rule_id is not permitted for non-rules schema versions")
        return self


_ENTRIES = TypeAdapter(list[_Entry])


class FindingsArtifact(StrictModel):
    """Event-bound findings for the privileged poster.

    review_warnings block approval/stale resolution but permit surviving findings. The terminal
    result and review context are typed by their owners; immutable input is required exactly
    by immutable schema versions (9 and 11) and binds captured provenance apart from the locally
    analyzed revision. Schema versions 10 and 11 add ``rule_id`` (``null`` when absent) to every
    finding entry; earlier versions 8 and 9 remain readable.
    """

    schema_version: Literal[8, 9, 10, 11]
    repo: str
    pr_number: int
    head_sha: str
    run_info: str | None
    review_warnings: Annotated[tuple[str, ...], Field(strict=False)]
    findings: tuple[FindingPlacement, ...]
    terminal_result: JsonObject
    review_context: JsonObject | None = None
    immutable_input: JsonObject | None = None

    @model_validator(mode="before")
    @classmethod
    def _parse_findings(cls, data: object) -> object:
        if not isinstance(data, dict) or "findings" not in data:
            return data
        version = data.get("schema_version")
        if type(version) is not int or version not in _SUPPORTED_VERSIONS:
            return data
        require_rule_id = version in _RULES_VERSIONS
        entries = _ENTRIES.validate_python(data["findings"], context={"require_rule_id": require_rule_id})
        exclude = set() if require_rule_id else {"rule_id"}
        parsed = tuple(placement_from_entry(entry.model_dump(exclude=exclude)) for entry in entries)
        return {**data, "findings": parsed}

    @property
    def terminal(self) -> TerminalResult:
        return validate_terminal_result(self.terminal_result)

    @property
    def analysis_complete(self) -> bool:
        return self.terminal.analysis_state == "complete"

    @property
    def coverage_notice(self) -> tuple[str, ...]:
        state, reasons = self.terminal.analysis_state, ", ".join(self.terminal.reason_codes)
        return () if state == "complete" else (
            f"Review analysis is {state}; required coverage was not completed ({reasons}).",)

    @model_validator(mode="after")
    def _coverage_semantics(self) -> Self:
        immutable = self.schema_version in _IMMUTABLE_VERSIONS
        terminal = validate_terminal_result(self.terminal_result,
                                            expected_head_sha=None if immutable else self.head_sha)
        if terminal.analyzed_revision.kind in {"local", "worktree"}:
            raise ValueError("working-tree findings cannot be relabeled as a committed PR artifact")
        if immutable != (self.immutable_input is not None):
            raise ValueError("immutable input is required exactly by the immutable schema version")
        if self.immutable_input is not None:
            self._check_immutable_binding(terminal)
        if not terminal.projection_valid and self.findings:
            raise ValueError("untrustworthy projection must not contain findings")
        if self.review_context is not None:
            ReviewContext.model_validate(self.review_context, strict=False)
        return self

    def _check_immutable_binding(self, terminal: TerminalResult) -> None:
        immutable = validate_immutable_input(self.immutable_input)
        provenance, local, revision = immutable["provenance"], immutable["materialization"], terminal.analyzed_revision
        captured = (provenance["repository"], provenance["pr_number"], provenance["head_sha"])
        if (self.repo, self.pr_number, self.head_sha) != captured:
            raise ValueError("findings identity differs from captured provenance")
        materialized = (local["head_sha"], local["comparison_base_sha"], local["review_diff_key"])
        if (revision.head_sha, revision.merge_base_sha, revision.diff_key) != materialized:
            raise ValueError("findings analyzed revision differs from immutable materialization")


@dataclass(frozen=True)
class Handoff:
    """What the analysis hands over besides placed findings; ``frozen_only`` forbids live Git reads."""

    terminal_result: JsonObject
    snapshot_diff: str
    run_info: str | None = None
    review_warnings: tuple[str, ...] = ()
    review_context: JsonObject | None = None
    immutable_input: JsonObject | None = None
    frozen_only: bool = False
    include_rule_id: bool = False


def _validate_artifact(data: object) -> FindingsArtifact:
    version = data.get("schema_version") if isinstance(data, dict) else None
    if type(version) is not int or version not in _SUPPORTED_VERSIONS:
        raise FindingsValidationError(f"artifact failed schema validation: unsupported schema version {version!r}")
    try:
        return FindingsArtifact.model_validate(data)
    except ValidationError as exc:
        error = exc.errors()[0]
        location = ".".join(str(part) for part in error["loc"])
        raise FindingsValidationError(f"artifact failed schema validation: {location}: {error['msg']}") from exc


def _artifact_version(*, immutable: bool, has_rules: bool) -> int:
    if immutable:
        return IMMUTABLE_RULES_FINDINGS_SCHEMA_VERSION if has_rules else IMMUTABLE_FINDINGS_SCHEMA_VERSION
    return RULES_FINDINGS_SCHEMA_VERSION if has_rules else FINDINGS_SCHEMA_VERSION


def build_findings_artifact(git: GitRepo, pr: PRInfo, findings: Sequence[ReviewFinding], handoff: Handoff) -> Artifact:
    """Place findings against the captured diff in ``git`` and produce the handoff artifact.

    Inline findings retain their posted lines; file/body findings have line=None. Immutable
    callers pass the prepared source's repository and the validated input; placement reads
    its local commits while the envelope keeps the captured identity.
    """
    diff_key = hashlib.sha256(handoff.snapshot_diff.encode()).hexdigest()
    if handoff.frozen_only and diff_key != validate_terminal_result(handoff.terminal_result).analyzed_revision.diff_key:
        raise FindingsValidationError("frozen findings placement requires the bound snapshot diff")
    immutable = handoff.immutable_input
    has_rules = handoff.include_rule_id or any(finding.rule_id is not None for finding in findings)
    version = _artifact_version(immutable=immutable is not None, has_rules=has_rules)
    artifact: Artifact = {"schema_version": version, "repo": pr.slug, "pr_number": pr.number, "head_sha": pr.head_sha}
    # asdict deep-copies; optional context and immutable input appear only when present.
    excluded = {"snapshot_diff", "frozen_only", "include_rule_id"}
    copied = {key: value for key, value in asdict(handoff).items() if key not in excluded}
    artifact |= {key: value for key, value in copied.items() if value is not None or key == "run_info"}
    head_sha = pr.head_sha
    if immutable is not None:
        _validate_artifact(artifact | {"findings": []})
        head_sha = validate_immutable_input(immutable)["materialization"]["head_sha"]
    placements = place_findings(git, head_sha, findings, diff=handoff.snapshot_diff, frozen_only=handoff.frozen_only)
    artifact["findings"] = [placement_entry(placement, include_rule_id=has_rules) for placement in _ordered(placements)]
    return artifact


def _ordered(placements: Sequence[FindingPlacement]) -> list[FindingPlacement]:
    return sorted(placements, key=lambda placement: _PLACEMENT_ORDER.index(placement.kind))


def committed_finding_item(claim: Claim) -> dict[str, object]:
    """Project one confirmed claim onto a canonical item at its head line, inventing no confidence or lens.

    Every consumer reads the line as a head line, so a location only the old side has carries none."""
    payload = claim.payload
    rationale = (f"{payload.claim}\n\n**Trigger:** {payload.trigger}\n\n**Consequence:** {payload.consequence}"
                 f"\n\n**Supporting grounds:** {payload.grounds}")
    item: dict[str, object] = {
        "id": claim.id, "uid": claim.uid, "item_uid": claim.item_uid, "source_uids": [claim.uid],
        "file": payload.file, "line": head_line(claim), "description": claim.title, "rationale": rationale,
        "severity": payload.severity,
    }
    if claim.rule_id is not None:
        item["rule_id"] = claim.rule_id
    return item


def _sealed_has_rules(sealed: SealedReview) -> bool:
    return "repository_rules" in sealed.settings or any(claim.rule_id is not None for claim in sealed.findings)


def _committed_findings(sealed: SealedReview) -> list[ReviewFinding]:
    return [finding for claim in sealed.findings if (finding := ReviewFinding.from_item(committed_finding_item(claim)))]


def build_committed_findings_artifact(git: GitRepo, sealed: SealedReview, *, snapshot_diff: str) -> Artifact:
    """Project a sealed immutable review through placement in the prepared source ``git``.

    Unresolved concerns and native diagnostics remain in the paired committed result;
    this handoff retains confirmed findings and typed coverage.
    """
    immutable = sealed.immutable_input
    if sealed.subject.kind != "immutable" or immutable is None:
        raise FindingsValidationError("committed findings require an immutable result")
    if hashlib.sha256(snapshot_diff.encode()).hexdigest() != sealed.subject.diff_key:
        raise FindingsValidationError("committed findings differ from the captured review diff")
    original = validate_immutable_input(immutable)["provenance"]
    repo = RepoId.require(original["repository"])
    pr = PRInfo(original["pr_number"], original["head_sha"], original["comparison_base_sha"], "", "",
                repo.owner, repo.name, "")  # fmt: skip
    terminal = sealed.terminal_result.model_dump(mode="json")
    handoff = Handoff(
        terminal, snapshot_diff, run_info=f"Committed review {sealed.run_id}", immutable_input=immutable,
        include_rule_id=_sealed_has_rules(sealed),
    )
    return build_findings_artifact(git, pr, _committed_findings(sealed), handoff)


def classify_committed_findings(git: GitRepo, sealed: SealedReview, *, snapshot_diff: str) -> list[Artifact]:
    """Project confirmed committed findings onto placed canonical items in ``git``'s analyzed head."""
    has_rules = _sealed_has_rules(sealed)
    placements = place_findings(git, sealed.subject.head_sha, _committed_findings(sealed), diff=snapshot_diff)
    return [{"item_uid": p.finding.item_uid, "source_uids": list(p.finding.source_uids),
             **placement_entry(p, include_rule_id=has_rules)} for p in _ordered(placements)]


def _payload(artifact: object) -> bytes:
    """The exact published encoding, for both capacity checks and final bytes."""
    return (json.dumps(artifact, indent=2, ensure_ascii=False) + "\n").encode("utf-8")


def _worst_case_terminal_result(run_id: str, subject: AnalyzedSubject) -> JsonObject:
    all_reasons = sorted(ReasonCode)
    phases = {name: PhaseOutcome(status="incomplete", reason_codes=list(all_reasons), noop=False)
              for name in ("discovery", "cross_assignment", "challenge")}
    cause = StopRecord.model_validate({
        "code": ReasonCode.HOST_WALL_BUDGET_EXHAUSTION, "owner": "x" * 128, "bound": "x" * 128,
        "limit": 1.2345678901234567e+100, "spent": 1.2345678901234567e+100, "attempts": 999_999_999_999,
        "error": {"type": "E" * 128, "failure_class": "NOT_RETRYABLE", "category": "C" * 64,
                  "status": 599, "retryable": False},
        "progress": {"idle_s": 1.2345678901234567e+100, "active_tools": 999_999_999_999},
        "expired_stage": "preterminal_stream", "returncode": -2147483648, "stdout_eof": False,
        "lines": 999_999_999_999, "elapsed_s": 1.2345678901234567e+100, "retry_suppressed": "possibly_accepted",
    })
    return TerminalResult(
        run_id=run_id, analyzed_revision=subject, analysis_state="incomplete", pipeline_state="cancelled",
        reason_codes=list(all_reasons), projection_valid=False, cause=cause, phases=phases,
        targets=dict.fromkeys(("reviewed", "not_reviewed", *HOST_STATUSES), 999_999_999),
    ).model_dump(mode="json")


def committed_export_envelope_bytes(
    run_id: str, subject: AnalyzedSubject, *, immutable_input: JsonObject | None = None,
    include_rule_id: bool = False,
) -> int:
    """Worst-case UTF-8 byte size of the ``findings.json`` envelope."""
    version = _artifact_version(immutable=immutable_input is not None, has_rules=include_rule_id)
    prov = validate_immutable_input(immutable_input)["provenance"] if immutable_input is not None else None
    repo, pr_number, head_sha = ((prov["repository"], prov["pr_number"], prov["head_sha"]) if prov is not None else
                                 ("o" * 127 + "/" + "r" * 128, 999_999_999, subject.head_sha))
    return len(_payload({
        "schema_version": version, "repo": repo, "pr_number": pr_number, "head_sha": head_sha,
        "terminal_result": _worst_case_terminal_result(run_id, subject),
        "run_info": f"Committed review {run_id}" if prov is not None else "r" * 2048,
        "review_warnings": ([] if prov is not None else [
            f"{n}: {', '.join(sorted(ReasonCode))}" for n in ("challenge", "cross_assignment", "discovery")]),
        **({"immutable_input": immutable_input} if immutable_input is not None else {}), "findings": [],
    }))


def committed_finding_export_bytes(claim: Claim, *, include_rule_id: bool = False) -> int:
    """Worst-case 4-space-indented UTF-8 bytes of one claim's ``findings.json`` entry."""
    if (finding := ReviewFinding.from_item(committed_finding_item(claim))) is None:
        return 0
    posted = 99_999_999 if finding.line != 99_999_999 else 100_000_000
    dumped = json.dumps(placement_entry(InlineComment(finding=finding, posted_line=posted),
                                        include_rule_id=include_rule_id), indent=2, ensure_ascii=False)
    return len(("    " + dumped.replace("\n", "\n    ")).encode("utf-8"))


def committed_findings_array_overhead(count: int) -> int:
    """Additional bytes in ``findings.json`` for ``count`` entries beyond ``[]`` and individual entries."""
    return 2 + 2 * count if count else 0


def _enforce_cap(size: int) -> None:
    if size > (cap := MAX_ARTIFACT_BYTES):
        raise FindingsValidationError(f"artifact size check failed: {size} bytes exceeds the {cap}-byte cap")


def _smaller_contexts(context: JsonObject) -> Iterator[JsonObject]:
    """Successively smaller review contexts: the author's prose, then verification artifacts one by one."""
    context = copy.deepcopy(context)
    if context.get("author_reported") is not None:
        context["author_reported"] = None
        yield context
    verification = context["verification"]
    assert isinstance(verification, dict), "validated by ReviewContext"
    while isinstance(value := verification["value"], dict) and value:
        name = min(value, key=lambda key: (_KEEP_PRIORITY.get(key, 0), key))
        omitted = verification.setdefault("omitted_artifacts", [])
        assert isinstance(omitted, list)
        if name not in omitted:
            if len(omitted) == 16:
                return
            omitted.append(name)
        value.pop(name)
        verification.update(value=value or None, status="failed")
        yield context


def _fitted_payload(artifact: Artifact) -> bytes:
    """Fit the cap by dropping optional parts in order, each only while still over: the review context
    (trimmed, then whole), then warnings. Findings and coverage always stay."""
    payload = _payload(artifact)
    if len(payload) <= MAX_ARTIFACT_BYTES:
        return payload
    core = {key: value for key, value in artifact.items() if key != "review_context"}
    dropped = ["review context"] if "review_context" in artifact else []
    if core["review_warnings"] and len(_payload(core)) > MAX_ARTIFACT_BYTES:
        core["review_warnings"] = []
        dropped.append("review warnings")
    payload = _payload(core)
    _enforce_cap(len(payload))
    logging.getLogger(__name__).warning("Optional %s omitted to fit the findings artifact budget", ", ".join(dropped))
    context = artifact.get("review_context")
    if dropped == ["review context"] and isinstance(context, dict):
        for smaller in _smaller_contexts(context):
            if len(fitted := _payload({**core, "review_context": smaller})) <= MAX_ARTIFACT_BYTES:
                return fitted
    return payload


def write_findings_artifact(path: Path, artifact: Artifact) -> None:
    """Validate and atomically write UTF-8 JSON, enforcing the cap on exact output bytes."""
    try:
        _validate_artifact(artifact)
        atomic_write_bytes(path, _fitted_payload(artifact))
    except (OSError, ValueError, TypeError, RecursionError) as exc:
        raise FindingsValidationError(f"artifact write failed: {path}: {exc}") from exc


def _read_capped(path: Path) -> object:
    try:
        _enforce_cap(path.stat().st_size)
        with path.open("rb", buffering=0) as stream:
            captured = stream.read(MAX_ARTIFACT_BYTES + 1)
        _enforce_cap(len(captured))
        raw = captured.decode("utf-8")
    except (OSError, UnicodeError) as exc:
        raise FindingsValidationError(f"artifact read failed: {path}: {exc}") from exc
    try:
        return json.loads(raw)
    except (ValueError, RecursionError) as exc:
        raise FindingsValidationError(f"artifact JSON parse failed: {exc}") from exc


def _check_bindings(declared: Mapping[str, object], expected: dict[str, object]) -> None:
    for name, value in expected.items():
        if value is None:
            raise FindingsValidationError(f"immutable artifact requires independently trusted {name}")
        if declared[name] != value:
            raise FindingsValidationError(f"artifact {name} {declared[name]!r} does not match trusted {name} {value!r}")


def load_findings_artifact(path: Path, *, expected_repo: str, expected_pr_number: int, expected_head_sha: str,
                           expected_base_sha: str | None = None,
                           expected_comparison_sha: str | None = None) -> FindingsArtifact:
    """Validate untrusted output against event facts before privileged posting.

    Immutable artifacts additionally require requested base and comparison facts;
    their captured provenance never supplies publisher authority.
    """
    data = _read_capped(path)
    artifact = _validate_artifact(data)
    try:
        _enforce_cap(len(_payload(data)))
    except (ValueError, RecursionError) as exc:
        raise FindingsValidationError(f"artifact size encoding failed: {exc}") from exc
    _check_bindings(artifact.model_dump(include={"repo", "pr_number", "head_sha"}),
                    {"repo": expected_repo, "pr_number": expected_pr_number, "head_sha": expected_head_sha})
    if artifact.immutable_input is not None:
        if type(expected_pr_number) is not int or expected_pr_number <= 0:
            raise FindingsValidationError("immutable publisher requires an exact positive trusted PR number")
        _check_bindings(validate_immutable_input(artifact.immutable_input)["provenance"],
                        {"requested_base_sha": expected_base_sha, "comparison_base_sha": expected_comparison_sha})
    return artifact

"""Improve's vocabulary: effort tiers, finding identity, and the strict models every model turn returns.

Every structured-output schema is generated from these models with ``strict_model_schema``.
``Authored`` redacts each model-written string before validation and clamps over-long
display prose; executable instructions are never truncated, so the repair pass fixes them.
"""

from __future__ import annotations

import hashlib
import json
import re
from dataclasses import dataclass, replace
from typing import Annotated, Any, ClassVar, Literal

from pydantic import AfterValidator, Field, StringConstraints, ValidationError, model_validator

from daydream.redaction import redact_text
from daydream.repo_config import StrictModel
from daydream.repository_paths import (
    REPOSITORY_FILE_PATH_MAX_LENGTH as _PATH_MAX,
    REPOSITORY_FILE_PATH_SEGMENTS,
    strip_dot_slash,
)

AUDIT_CATEGORIES = ("correctness", "security", "performance", "tests", "tech-debt", "dependencies", "dx", "docs")


@dataclass(frozen=True)
class EffortTier:
    """Audit breadth for one ``--effort`` value; it never changes a phase's model or reasoning effort."""

    categories: tuple[str, ...] | None
    max_concurrency: int
    high_confidence_only: bool
    max_findings: int | None
    include_investigate: bool
    max_partition_groups: int | None


_BROAD = EffortTier(categories=None, max_concurrency=10, high_confidence_only=False, max_findings=None,
                    include_investigate=False, max_partition_groups=8)
EFFORT_TIERS = {"quick": EffortTier(categories=("correctness", "security", "tests", "tech-debt"), max_concurrency=1,
                                    high_confidence_only=True, max_findings=6, include_investigate=False,
                                    max_partition_groups=None),
                "standard": _BROAD, "deep": replace(_BROAD, include_investigate=True, max_partition_groups=None)}

type Axis = Literal["HIGH", "MED", "LOW"]
type Size = Literal["S", "M", "L"]
type Signal = Literal["overengineered_structure", "reuse_existing", "hand_rolled_substitute",
                      "duplicated_test_structure", "parameterizable_test_matrix", "excessive_comment",
                      "self_evident_comment", "dead_code"]
type ChangeShape = Literal["delete", "reuse", "consolidate", "neutral", "additive", "unknown"]
type Provenance = Literal["introduced", "inherited"]
_ONE_SPELLING = AfterValidator(strip_dot_slash)  # a leading ``./`` is accepted but dropped before host checks
type RepoPath = Annotated[str, StringConstraints(
    min_length=1, max_length=_PATH_MAX, pattern=rf"^(?:\./)?{REPOSITORY_FILE_PATH_SEGMENTS}$"), _ONE_SPELLING]
type DirScope = Annotated[str, StringConstraints(
    min_length=1, max_length=_PATH_MAX, pattern=rf"^(?:\./)?{REPOSITORY_FILE_PATH_SEGMENTS}/?$"), _ONE_SPELLING]


def _text(low: int, high: int, description: str | None = None) -> Any:  # noqa: ANN401 - a Field
    return Field(min_length=low, max_length=high, description=description)


class AuditFinding(StrictModel):
    """One audit candidate; ``provenance`` is set only by a branch-focused audit."""

    title: str
    category: str
    path: str
    line: int | None
    body: str
    impact: Axis
    effort: Size
    risk: Axis
    confidence: Axis
    evidence: list[str]
    maintenance_signals: list[Signal] = Field(description="Codebase-growth pressure; empty when none applies.")
    change_shape: ChangeShape = Field(description="The fix's expected overall shape; a prioritization hint.")
    reuse_target: str | None = Field(max_length=500, description=(
        "repo:<path>#<symbol>, stdlib:<name> or dep:<package>:<api>, cited in evidence; null when none."))
    provenance: Provenance | None = Field(description="Branch audits only; null otherwise.")

    @property
    def leverage(self) -> float:
        """Impact over effort, discounted by confidence and fix risk."""
        return round(_IMPACT[self.impact] / _EFFORT[self.effort] * _CONFIDENCE[self.confidence] * _RISK[self.risk], 2)

    @property
    def priority(self) -> str:
        """The plan index rank, derived from the same axes as leverage so the two never disagree."""
        return "P1" if self.leverage >= 1.2 else "P2" if self.leverage >= 0.8 else "P3"

    def rank(self) -> tuple[float, int, int]:
        """Leverage first, then HIGH-confidence security, then subtractive change shapes."""
        return (-self.leverage, -int(self.category == "security" and self.confidence == "HIGH"),
                _SHAPE_ORDER[self.change_shape])


_IMPACT = {"HIGH": 3.0, "MED": 2.0, "LOW": 1.0}
_EFFORT = {"S": 1.0, "M": 2.0, "L": 3.0}
_CONFIDENCE = {"HIGH": 1.0, "MED": 0.7, "LOW": 0.4}
_RISK = {"LOW": 1.0, "MED": 0.8, "HIGH": 0.6}
_SHAPE_ORDER = {"delete": 0, "reuse": 1, "consolidate": 2, "neutral": 3, "unknown": 3, "additive": 4}


class AuditFindings(StrictModel):
    findings: list[AuditFinding]


class Finding(AuditFinding):
    """A grounded finding or work package: ``id`` is its identity and ``member_ids`` what it covers."""

    id: str
    member_ids: list[str]
    partition: str | None = None
    services: list[str] = Field(default_factory=list)


class VetVerdict(StrictModel):
    """Keep or reject one candidate; non-null fields correct it and ``reuse_target`` is always authoritative."""

    vet_id: int
    keep: bool
    reason: str
    impact: Axis | None
    effort: Size | None
    risk: Axis | None
    confidence: Axis | None
    path: str | None
    line: int | None
    maintenance_signals: list[Signal] | None
    change_shape: ChangeShape | None
    reuse_target: str | None = Field(max_length=500)
    provenance: Provenance | None


class VetVerdicts(StrictModel):
    verdicts: list[VetVerdict]


def normalize_title(text: str) -> str:
    """Lowercase, drop punctuation and stop words: the title form identity and grouping compare."""
    stop = {"the", "a", "an", "is", "on", "in", "of", "to", "for", "and", "or", "with", "by"}
    return " ".join(token for token in re.sub(r"[^a-z0-9\s]+", " ", text.lower()).split() if token not in stop)


def digest(payload: object) -> str:
    return hashlib.sha256(json.dumps(payload, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def member_id(finding: AuditFinding) -> str:
    """A wording-resistant identity: location, category and the structured concern, else the title."""
    target = " ".join((finding.reuse_target or "").split()).casefold()
    concern = target or sorted(finding.maintenance_signals) or normalize_title(finding.title)
    return "m-" + digest([finding.path, finding.line, finding.category, concern])[:40]


class LineAnchor(StrictModel):
    start_line: int = Field(ge=1)
    end_line: int = Field(ge=1)


class LiteralCommandEvidence(StrictModel):
    """A model citation: the host re-reads the slice, which must contain the exact command."""

    kind: Literal["literal-command"]
    source_path: RepoPath
    line_anchor: LineAnchor
    verbatim_excerpt: str | None


class HostDerivedEvidence(StrictModel):
    """A declaration the host enumerated (Make target, package script); never model-claimable."""

    kind: Literal["host-derived"]
    source_path: RepoPath
    line_anchor: LineAnchor
    verbatim_excerpt: str


class WholeRepoScope(StrictModel):
    kind: Literal["whole-repository"]


class InScopePathsScope(StrictModel):
    kind: Literal["in-scope-paths"]
    paths: list[DirScope] = Field(min_length=1)


type CommandScope = WholeRepoScope | InScopePathsScope
type CommandEvidence = LiteralCommandEvidence | HostDerivedEvidence


class ExpectedSuccess(StrictModel):
    exit_code: Literal[0]
    observable_result: str = _text(15, 500)


class Applicability(StrictModel):
    """Where a command applies (``scope``) is independent of what it needs to run (``preconditions``)."""

    scope: CommandScope = Field(discriminator="kind")
    preconditions: list[Annotated[str, StringConstraints(min_length=5, max_length=300)]]
    rationale: str = _text(20, 500)


class _Command(StrictModel):
    id: str = Field(min_length=3, max_length=80, pattern=r"^[a-z0-9]+(?:-[a-z0-9]+)*$")
    purpose: str = _text(10, 200)
    command: str = Field(min_length=3, max_length=1000, pattern=r"^[^\x00-\x1f\x7f]+$")
    working_directory: str = Field(min_length=1, max_length=_PATH_MAX, pattern=(
        rf"^(?:\.|(?:\./)?{REPOSITORY_FILE_PATH_SEGMENTS}|/{REPOSITORY_FILE_PATH_SEGMENTS})$"))
    expected_success: ExpectedSuccess
    applicability: Applicability


class AuthoredCommand(_Command):
    evidence: LiteralCommandEvidence


class ReconCommand(_Command):
    """A host-validated verification command, the only kind a plan may reference."""

    evidence: CommandEvidence = Field(discriminator="kind")


class Discovery(StrictModel):
    languages: list[str]
    commands: list[AuthoredCommand]
    conventions: list[str]
    intent_docs: list[str]
    guidelines: list[str]


class Authored(StrictModel):
    """Redact every authored string and clamp over-long prose; ``_unclamped`` fields block instead."""

    _unclamped: ClassVar[frozenset[str]] = frozenset()

    @model_validator(mode="before")
    @classmethod
    def _scrub(cls, data: object) -> object:
        if not isinstance(data, dict):
            return data
        return {key: cls._scrub_value(key, value) for key, value in data.items()}

    @classmethod
    def _scrub_value(cls, key: str, value: object) -> object:
        if isinstance(value, list) and value and all(isinstance(item, str) for item in value):
            return [redact_text(item) for item in value]
        if not isinstance(value, str):
            return value
        text = redact_text(value)
        field = cls.model_fields.get(key)
        limit = next((m.max_length for m in field.metadata if hasattr(m, "max_length")), None) if field else None
        if limit is not None and key not in cls._unclamped and len(text) > limit:
            return text[: limit - 1] + "…"
        return text


class CommandRef(Authored):
    """Select one verified recon command; ``appended_args`` is a plain argument suffix or null."""

    recon_command_id: str = _text(3, 80)
    appended_args: str | None = Field(max_length=400)
    note: str | None = Field(max_length=300)


class PathRole(Authored):
    path: RepoPath
    role: str = _text(12, 300)


class OutOfScopePath(Authored):
    path: DirScope
    reason: str = _text(20, 500)


class OutOfScopeBehavior(Authored):
    behavior: str = _text(20, 500)
    reason: str = _text(20, 500)


class Scope(Authored):
    """Writable existing and new paths; duplicates and excluded in-scope paths are dropped."""

    existing_paths: list[PathRole]
    new_paths: list[PathRole]
    out_of_scope_paths: list[OutOfScopePath] = Field(min_length=1)
    out_of_scope_behaviors: list[OutOfScopeBehavior] = Field(min_length=1)

    @model_validator(mode="before")
    @classmethod
    def _scrub(cls, data: object) -> object:
        """Every field is a list of authored models that scrub themselves, so this hook only deduplicates.

        A path is declared once: the first of existing, new, then out-of-scope entries keeps it.
        """
        if not isinstance(data, dict):
            return data
        seen: set[object] = set()
        deduped = dict(data)
        for key in ("existing_paths", "new_paths", "out_of_scope_paths"):
            if isinstance(entries := data.get(key), list):
                deduped[key] = [entry for entry in entries if cls._first(entry, seen)]
        return deduped

    @staticmethod
    def _first(entry: object, seen: set[object]) -> bool:
        path = entry.get("path") if isinstance(entry, dict) else None
        path = path.rstrip("/") if isinstance(path, str) else path
        first = path is None or path not in seen
        seen.add(path)
        return first


class Excerpt(Authored):
    """A line-anchored quote of current code; the host reads and renders the canonical text."""

    path: RepoPath
    start_line: int = Field(ge=1)
    end_line: int = Field(ge=1)
    file_role: str = _text(12, 300)


class GitWorkflow(Authored):
    commit_boundaries: str = _text(20, 500, "'one commit', or each commit and the step numbers it covers.")
    commit_message_example: str = _text(5, 200, "The literal commit message to use.")


class Change(Authored):
    _unclamped = frozenset({"instruction", "target_state"})

    path: RepoPath
    symbol: str = _text(1, 300, "The exact function, class, constant or block name, copied verbatim.")
    operation: Literal["create", "modify", "delete", "move", "rename"]
    instruction: str = _text(30, 4000, (
        "Exactly what to do for an executor that cannot infer anything: name every identifier, file, literal "
        "and import, and what must NOT change. Never 'as appropriate', 'as needed', 'etc.' or 'consider'. "
        "Split a longer change into more entries; it is never truncated."))
    target_state: str = _text(30, 4000, "What is literally true of the file afterwards, checkable by re-reading it.")


class Step(Authored):
    title: str = _text(12, 200, "What the step accomplishes; steps run strictly in array order.")
    changes: list[Change] = Field(min_length=1)
    verification: CommandRef | None


class CoverageRef(Authored):
    path: RepoPath
    symbol: str = _text(1, 300)
    behavior: str = _text(20, 700)
    verification: CommandRef | None


class Exemplar(Authored):
    path: RepoPath
    symbol: str = _text(1, 300)
    pattern_to_copy: str = _text(20, 700)


class CaseSpec(Authored):
    name: str = _text(12, 200)
    test_file: RepoPath
    test_symbol: str = _text(1, 300)
    kind: Literal["unit", "integration", "acceptance", "static"]
    setup: str = _text(20, 1000, "The exact fixtures, helpers and starting values, named as in the repository.")
    action: str = _text(20, 1000, "The single call or interaction under test, with its literal arguments.")
    assertions: list[Annotated[str, StringConstraints(min_length=15, max_length=500)]] = Field(min_length=1)
    verification: CommandRef | None


class NewOrUpdatedTestsPlan(Authored):
    """Test code changes: named cases, plus existing tests whose shape they copy (empty when none exists)."""

    mode: Literal["new-or-updated-tests"]
    rationale: str = _text(20, 700)
    exemplars: list[Exemplar]
    cases: list[CaseSpec] = Field(min_length=1)


class ExistingCoveragePlan(Authored):
    """Named existing tests already prove the change; they are read-only evidence."""

    mode: Literal["existing-coverage"]
    rationale: str = _text(20, 700)
    existing_coverage: list[CoverageRef] = Field(min_length=1)


class NotApplicablePlan(Authored):
    """Only documentation, exact comment cleanup or deleting a non-runtime artifact or redundant test."""

    mode: Literal["not-applicable"]
    rationale: str = _text(20, 700)


type TestPlan = NewOrUpdatedTestsPlan | ExistingCoveragePlan | NotApplicablePlan


class DoneCriterion(Authored):
    kind: Literal["behavior", "step-gate", "test-gate", "scope-integrity", "static-invariant"]
    description: str = _text(20, 500, "A statement settled true or false without judgement.")
    verification: CommandRef | None


class FalseAssumption(Authored):
    condition: str = _text(30, 800)
    evidence_to_report: str = _text(20, 500)
    related_paths: list[RepoPath]
    related_step_numbers: list[Annotated[int, Field(ge=1)]]


class WhyThisMatters(Authored):
    problem: str = _text(30, 800)
    concrete_cost: str = _text(30, 800)
    intended_outcome: str = _text(30, 800)


class PlanAuthoring(Authored):
    """The judgment content of one handoff plan; the host owns numbering, commands, excerpts and rendering."""

    title: str = _text(12, 160)
    covered_ids: list[str] = Field(min_length=1, description="Exactly the selected finding's member_ids.")
    why_this_matters: WhyThisMatters
    scope: Scope
    context_excerpts: list[Excerpt]
    git_workflow: GitWorkflow
    steps: list[Step] = Field(min_length=1)
    test_plan: TestPlan = Field(discriminator="mode")
    done_criteria: list[DoneCriterion]
    false_assumption: FalseAssumption
    additional_command_refs: list[CommandRef]

    def command_refs(self) -> list[tuple[str, CommandRef]]:
        """Every non-null command reference with its JSON pointer, in rendering order."""
        tests = self.test_plan
        field = "existing_coverage" if tests.mode == "existing-coverage" else "cases"
        verified = [item.verification for item in tests.existing_coverage] if tests.mode == "existing-coverage" \
            else [case.verification for case in tests.cases] if tests.mode == "new-or-updated-tests" else []
        listed = [*((f"/steps/{i}/verification", step.verification) for i, step in enumerate(self.steps)),
                  *((f"/test_plan/{field}/{i}/verification", ref) for i, ref in enumerate(verified)),
                  *((f"/done_criteria/{i}/verification", item.verification) for i, item in
                    enumerate(self.done_criteria)),
                  *((f"/additional_command_refs/{i}", ref) for i, ref in enumerate(self.additional_command_refs))]
        return [(pointer, ref) for pointer, ref in listed if ref is not None]


class AssemblyIssue(StrictModel):
    """One plan defect; ``stage`` names who can fix it: the author's shape or its claims about the repository."""

    code: str
    pointer: str
    stage: Literal["authoring", "semantic", "transport", "render"]
    detail: str | None = None
    hint: str | None = None


_UNION_TAGS = {"new-or-updated-tests", "existing-coverage", "not-applicable", "literal-command", "host-derived",
               "whole-repository", "in-scope-paths"}


def validation_issues(exc: ValidationError) -> list[AssemblyIssue]:
    """Pointer every schema error without echoing model input: hints come from our own constraints."""
    issues = []
    for error in exc.errors(include_url=False, include_input=False):
        parts = [str(part) for part in error["loc"] if part not in _UNION_TAGS]
        context = error.get("ctx") or {}
        expected = context.get("expected_tags") or context.get("expected")
        hint = f"valid values: {expected}" if expected is not None else error["msg"]
        issues.append(AssemblyIssue(code="AUTHOR_SCHEMA_INVALID", pointer="/" + "/".join(parts), stage="authoring",
                                    detail=error["type"], hint=hint))
    return issues


class PlanEntry(StrictModel):
    """One plan's durable index row; operators edit ``status`` here."""

    number: int = Field(ge=1, le=999)
    slug: str = Field(pattern=r"^[a-z0-9-]*$")
    title: str
    package_id: str
    member_ids: list[str]
    priority: str
    effort: str
    planned_at: str
    status: str

    @property
    def path(self) -> str | None:
        return f"{self.number:03d}-{self.slug}.md" if self.slug else None


class Rejection(StrictModel):
    id: str
    title: str
    path: str
    reason: str
    rejected_at: str | None


class PlanIndex(StrictModel):
    """``daydream_plans/.index.json``: the single source of plan and rejection state; README is a view."""

    schema_version: Literal[2] = 2
    plans: list[PlanEntry] = Field(default_factory=list)
    rejected: list[Rejection] = Field(default_factory=list)


class WrittenPlan(StrictModel):
    status: Literal["written"] = "written"
    finding: Finding
    number: int
    path: str


class SkippedPlan(StrictModel):
    status: Literal["skipped"] = "skipped"
    finding: Finding
    number: int | None
    path: str | None


class BlockedPlan(StrictModel):
    status: Literal["blocked"] = "blocked"
    finding: Finding
    number: int | None
    issues: list[AssemblyIssue]


type PlanAttemptResult = WrittenPlan | SkippedPlan | BlockedPlan

"""Plan-writing outcomes: assembly issues, the durable plan index, and each plan attempt's result."""

from __future__ import annotations

from typing import Literal

from pydantic import Field, ValidationError

from daydream.repo_config import StrictModel
from daydream_improve.models import Finding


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

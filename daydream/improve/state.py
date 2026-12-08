"""Typed state for one Improve run: the session, the requested mode and each phase's results."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, assert_never

from daydream.run_spec import ImproveAuditMode, ImproveMode, ImprovePlanMode

if TYPE_CHECKING:
    from pathlib import Path

    from daydream.config import EffortTier
    from daydream.deep.detection import StackAssignment
    from daydream.improve.partition import Partition, PartitionGroup, PartitionStackOmission
    from daydream.run_session import RunSession
    from daydream.services import Service


@dataclass
class ReconState:
    """Repository facts, the audited service slice and its partitioning."""

    facts: dict[str, Any] = field(default_factory=dict)
    services: list[Service] = field(default_factory=list)
    all_services: list[Service] = field(default_factory=list)
    stacks: list[StackAssignment] = field(default_factory=list)
    partitions: list[Partition] = field(default_factory=list)
    groups: list[PartitionGroup] = field(default_factory=list)
    omissions: list[PartitionStackOmission] = field(default_factory=list)
    branch_diff: str = ""


@dataclass
class AuditState:
    """The persisted audit findings, coverage ledger and filtering counts."""

    findings: dict[str, Any] = field(default_factory=dict)
    coverage: dict[str, Any] = field(default_factory=dict)
    submodule_references: dict[str, str] = field(default_factory=dict)
    discarded_no_evidence: int = 0
    dropped_low_confidence: int = 0
    dropped_by_cap: int = 0


@dataclass
class VetState:
    """Vetted defects in leverage order and how many candidates vetting removed."""

    vetted: dict[str, Any] = field(default_factory=dict)
    defects: list[dict[str, Any]] = field(default_factory=list)
    findings_table: str = ""
    rejected: int = 0
    undecided: int = 0
    system1_prefiltered: int = 0
    previously_rejected: int = 0


@dataclass
class PlanState:
    """Selected findings, plan-writing outcome, issue publication and the resulting exit code."""

    selected: list[dict[str, Any]] = field(default_factory=list)
    selection_mode: str = ""
    write: dict[str, Any] = field(default_factory=dict)
    exit_code: int = 0
    issue_publication: dict[str, Any] | None = None


@dataclass
class ImproveRun:
    """One Improve run: the session bound to its audit snapshot plus every phase's state."""

    session: RunSession
    mode: ImproveMode
    improve_dir: Path
    tier: EffortTier
    recon: ReconState = field(default_factory=ReconState)
    audit: AuditState = field(default_factory=AuditState)
    vet: VetState = field(default_factory=VetState)
    plans: PlanState = field(default_factory=PlanState)

    @property
    def audit_repo(self) -> Path:
        """The independent snapshot every advisory model turn runs in; the session's audit boundary."""
        if self.session.audit_workspace is None:
            raise RuntimeError("improve run has no bound audit workspace")
        return self.session.audit_workspace.repo

    @property
    def focus(self) -> str | None:
        match self.mode:
            case ImproveAuditMode(focus=focus):
                return focus
            case ImprovePlanMode():
                return None
            case unreachable:
                assert_never(unreachable)

    @property
    def description(self) -> str | None:
        """The operator's requested change for a plan run; ``None`` for an audit."""
        match self.mode:
            case ImprovePlanMode(description=description):
                return description
            case ImproveAuditMode():
                return None
            case unreachable:
                assert_never(unreachable)

    @property
    def branch_focus(self) -> bool:
        return self.focus == "branch"

    @property
    def publish_issues(self) -> bool:
        """Issue publication is an explicit repository opt-in."""
        return self.session.repo.improve.github.publish_issues

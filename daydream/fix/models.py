"""Typed fix-loop records: findings, test commands and runs, fix verdicts, repair turns and push receipts.

Unions are discriminated by ``kind`` so callers ``match`` exhaustively. ``ExecutionKey`` is the one
identity evidence reuse compares: a passing run is reused only when its key equals the target's.
"""

from __future__ import annotations

from enum import StrEnum
from typing import TYPE_CHECKING, Annotated, Literal

from pydantic import BaseModel, ConfigDict, Field

if TYPE_CHECKING:
    from pathlib import Path


class Frozen(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")


class FixArtifact(StrEnum):
    """The retained fix-loop evidence files in the run's deep directory."""

    FOOTPRINT = "fix-footprint.json"
    OUTCOMES = "fix-outcomes.json"
    TEST_VERDICT = "test-verdict.json"
    PUSH_VERDICT = "push-verdict.json"
    REMOTE_CI_VERDICT = "remote-ci-verdict.json"
    HANDOFF = "handoff.md"

    def at(self, root: Path) -> Path:
        return root / self.value


type CommandSource = Literal["cli", "config"]
type UnresolvedReason = Literal["missing", "blank", "malformed", "empty-argv", "unavailable", "spawn-failed"]
_REASONS: dict[str, str] = {
    "missing": "No canonical test command is configured",
    "blank": "The canonical test command is whitespace-only",
    "malformed": "The canonical test command has malformed shell argv syntax",
    "empty-argv": "The canonical test command has no executable argv",
    "unavailable": "The canonical test executable is unavailable or not executable",
    "spawn-failed": "The canonical test command could not start",
}


class ResolvedCommand(Frozen):
    kind: Literal["resolved"] = "resolved"
    argv: tuple[str, ...]
    source: CommandSource


class UnresolvedCommand(Frozen):
    """A configuration miss: never a failed suite, and never permission to repair."""

    kind: Literal["unresolved"] = "unresolved"
    reason: UnresolvedReason
    source: CommandSource

    @property
    def message(self) -> str:
        return (f"{_REASONS[self.reason]} (source: {self.source}); test execution is blocked. "
                "Set --test-command or test_command in [tool.daydream] in pyproject.toml "
                "or the root of .daydream.toml to an executable command.")


type TestCommand = Annotated[ResolvedCommand | UnresolvedCommand, Field(discriminator="kind")]


class PackageFacts(Frozen):
    """Root package facts; a ``None`` digest (unreadable configuration) makes every run non-reusable."""

    runner: str | None
    interpreter: str | None
    config_digest: str | None


class TestRecipe(Frozen):
    __test__ = False
    command: TestCommand
    package: PackageFacts
    required_suites: tuple[str, ...] = ()
    wall_s: float


class ExecutionKey(Frozen):
    """Everything a passing run must share with a target before it can be reused."""

    session_id: str
    argv: tuple[str, ...]
    package: PackageFacts
    tree_key: str
    head_sha: str


class TestPassed(Frozen):
    """A host run that exited zero; truncated output keeps it from being reused."""

    __test__ = False
    kind: Literal["passed"] = "passed"
    key: ExecutionKey
    output_tree_key: str
    truncated: bool = False

    @property
    def reusable_key(self) -> ExecutionKey | None:
        """The key a gate may match, only for complete evidence over an unchanged tree."""
        complete = not self.truncated and self.key.package.config_digest is not None
        return self.key if complete and self.output_tree_key == self.key.tree_key else None


class TestFailed(Frozen):
    """A non-zero, timed-out or truncated host run; ``output`` is never persisted."""

    __test__ = False
    kind: Literal["failed"] = "failed"
    key: ExecutionKey
    output_tree_key: str
    outcome: Literal["failed", "timed-out", "truncated"]
    output: str = Field(default="", exclude=True, repr=False)


class TestBlocked(Frozen):
    """Configuration prevented execution; nothing ran."""

    __test__ = False
    kind: Literal["blocked"] = "blocked"
    command: UnresolvedCommand
    tree_key: str


type TestRun = Annotated[TestPassed | TestFailed | TestBlocked, Field(discriminator="kind")]


class CheckResult(Frozen):
    """One repository-declared check the host ran to substantiate a regression claim."""

    command: tuple[str, ...]
    passed: bool
    exit_status: int
    output: str


class FixVerdict(Frozen):
    """``wrong_target``/``regressed`` carry the named ``path``; ``resolved`` carries the last targeted one."""

    verdict: Literal["resolved", "unresolved", "wrong_target", "regressed"]
    issue_id: int
    reason: str = ""
    path: str | None = None
    checks: tuple[CheckResult, ...] = ()

    @property
    def actionable(self) -> bool:
        return self.verdict != "resolved"


class FixItem(BaseModel):
    """One canonical finding as the fix loop reads it, plus the advisory verdicts attached to it."""

    model_config = ConfigDict(frozen=True, extra="ignore")
    id: int
    item_uid: str = Field(min_length=1)
    description: str
    file: str
    line: int | None = None
    evidence: str = ""
    related_files: tuple[str, ...] | None = None
    verifier_verdict: Literal["consistent", "contradicts", "uncertain"] | None = None
    unverified_assumptions: tuple[str, ...] = ()
    previous: FixVerdict | None = None


class RepairRecord(Frozen):
    """The host's record of one bounded test-repair turn, built from Git-observed state."""

    turn: int
    stop_code: str | None
    backend: str
    model: str
    elapsed_s: float
    input_tree_key: str
    output_tree_key: str
    changed_paths: tuple[str, ...]
    requested_paths: tuple[str, ...] = ()
    diagnostics: tuple[str, ...] = ()
    excerpt: str = ""


class RepairTurn(Frozen):
    """``done`` reruns the suite; ``budget_cut`` earns one bounded rerun; ``aborted`` (with ``reason``) never."""

    kind: Literal["done", "budget_cut", "aborted"]
    record: RepairRecord
    reason: str | None = None


class PushReceipt(Frozen):
    """Exact identity of one ordinary push attempt."""

    remote: str
    branch: str
    sha: str
    pushed_repository: str | None

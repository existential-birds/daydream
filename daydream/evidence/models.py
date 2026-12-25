"""Evidence vocabulary, the canonical typed record union, the run-directory layout and usage algebra.

Every evidence line is one :data:`EvidenceRecord`: a strict Pydantic model selected by ``kind``
and stamped by the journal with ``seq``, ``time_unix_nano`` and, while a span is active, its trace
and span ids. Transcript steps and summaries stay JSON objects because their ATIF-shaped bodies
are the consumers' contract.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from enum import StrEnum
from pathlib import Path  # noqa: TC003 - runtime layout helpers
from typing import TYPE_CHECKING, Annotated, Literal

from pydantic import BaseModel, ConfigDict, Field, JsonValue, TypeAdapter, ValidationError, model_validator

from daydream.json_utils import MAX_NONNEG_INT

if TYPE_CHECKING:
    from collections.abc import Mapping

    from daydream.backends import DiagnosticEvent, RequestEvent, ToolResultEvent, ToolStartEvent
    from daydream.evidence.accumulator import AttemptAccumulator

JsonObject = dict[str, JsonValue]


def plain_json(value: object) -> JsonValue:
    """A plain JSON copy of a JSON-shaped Python value; a non-JSON value raises ``TypeError``/``ValueError``."""
    copied: JsonValue = json.loads(json.dumps(value, allow_nan=False))
    return copied


class DaydreamPhase(StrEnum):
    """Phase label stamped on steps (``extra.daydream_phase``); host-side phases carry duration and stop reason."""

    REVIEW = "review"
    FIX = "fix"
    TEST = "test"
    DEEP = "deep"
    EXPLORATION = "exploration"
    VERIFY = "verify"
    CHALLENGE = "challenge"
    RECON = "recon"
    AUDIT = "audit"
    VET = "vet"
    PLAN_WRITE = "plan_write"
    MERGE = "merge"
    TEST_EXECUTION = "test-execution"
    HOOK_RUN = "hook-run"
    COMMIT = "commit"
    PUSH = "push"
    REMOTE_CI = "remote-ci"


class DaydreamRunFlow(StrEnum):
    """Run-flow label set once per recorder and stamped on every step."""

    NORMAL = "normal"
    TTT = "ttt"
    PR = "pr"
    DEEP = "deep"
    CUSTOM = "custom"
    IMPROVE = "improve"
    COMMITTED_REVIEW = "committed-review"


class LifecycleStatus(StrEnum):
    """Closed terminal states for phase and dispatch lifecycle evidence."""

    SUCCEEDED = "succeeded"
    PARTIAL = "partial"
    FAILED = "failed"
    CANCELLED = "cancelled"
    TIMED_OUT = "timed_out"
    SKIPPED = "skipped"


class LifecycleReasonCode(StrEnum):
    """Low-cardinality reasons safe to persist across evidence surfaces."""

    NO_ELIGIBLE_WORK = "no_eligible_work"
    SOME_CHILDREN_FAILED = "some_children_failed"
    ALL_CHILDREN_FAILED = "all_children_failed"
    TIMED_OUT = "timed_out"
    CANCELLED = "cancelled"
    DOMAIN_FAILURE = "domain_failure"
    UNCAUGHT_EXCEPTION = "uncaught_exception"


class _Record(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True, strict=True)

    seq: int = 0
    time_unix_nano: int = 0
    trace_id: str | None = None
    span_id: str | None = None


class OpenRecord(_Record):
    """Run, document and backend identity; always the first record, carrying the document format version
    (docs/observability.md#local-evidence)."""

    kind: Literal["open"] = "open"
    schema_version: Literal["daydream.evidence.v1"] = "daydream.evidence.v1"
    session_id: str
    trajectory_id: str
    descriptor: str = ""
    parent_trajectory_id: str | None = None
    run_flow: str
    agent_version: str
    agent_model_name: str
    extra: JsonObject = {}


class StepRecord(_Record):
    """One finished, redacted transcript step."""

    kind: Literal["step"] = "step"
    step: JsonObject


class ModelRecord(_Record):
    """The first native model name, replacing a generic backend label."""

    kind: Literal["model"] = "model"
    model_name: str


type NonNegInt = Annotated[int, Field(ge=0, le=MAX_NONNEG_INT)]
type NonNegFloat = Annotated[float, Field(ge=0, allow_inf_nan=False)]
type WarningComponent = Literal["change_summary", "diagram", "risk", "confidence", "system1"]
type WarningCode = Literal[
    "stage_error", "judge_failed", "no_usable_answer", "budget_exhausted",
    "system1_disabled", "system1_missing_api_key", "system1_context_limit",
    "system1_timeout", "system1_http_error", "system1_transport_error",
    "system1_malformed_response",
]
type System1FallbackReason = Literal[
    "disabled", "missing_api_key", "context_limit", "timeout", "http_error",
    "transport_error", "malformed_response",
]
type System1Purpose = Literal[
    "triage", "prefetch", "cross_gate", "challenge_triage", "score", "dedup", "decision",
]
type ScheduleEventName = Literal[
    "review_plan", "work_round", "work_dispatch", "fast_route_disabled",
    "one_shot_circuit_open", "fast_tier_failover",
]
type HostEventName = Literal[
    "stop", "tool_veto", "file_group_budget_exceeded", "evidence_reuse", "command_validation",
]


def _is_none(value: object) -> bool:
    return value is None


class _PhaseMeta(BaseModel):
    model_config = ConfigDict(extra="allow", frozen=True, strict=True)


class RetryBackoffMetadata(_PhaseMeta):
    delay_s: NonNegFloat
    attempt: NonNegInt | None = Field(default=None, exclude_if=_is_none)
    failure_class: str | None = Field(default=None, exclude_if=_is_none)


_TRUE_COMPACTION_TOKENS = frozenset({"true", "1", "yes", "on", "t"})
_FALSE_COMPACTION_TOKENS = frozenset({"false", "0", "no", "off", "f"})


def parse_compaction_flag(value: object) -> bool | str | None:
    """Normalize compaction flags: canonical tokens map to bool, unknown non-empty strings stay strings,
    and other non-None values follow Python truthiness."""
    if value is None or isinstance(value, bool):
        return value
    if isinstance(value, str):
        lowered = value.strip().lower()
        if lowered in _TRUE_COMPACTION_TOKENS:
            return True
        if lowered in _FALSE_COMPACTION_TOKENS:
            return False
        return value if lowered else (True if value else None)
    return bool(value)


class CompactionMetadata(_PhaseMeta):
    invocation_id: str | None = Field(default=None, exclude_if=_is_none)
    phase: str | None = Field(default=None, exclude_if=_is_none)
    reason: str | bool | None = Field(default=None, exclude_if=_is_none)
    aborted: bool | str | None = Field(default=None, exclude_if=_is_none)
    willRetry: bool | str | None = Field(default=None, exclude_if=_is_none)
    tokensBefore: NonNegInt | None = Field(default=None, exclude_if=_is_none)
    estimatedTokensAfter: NonNegInt | None = Field(default=None, exclude_if=_is_none)


class System1CallMetadata(_PhaseMeta):
    purpose: System1Purpose
    outcome: Literal["decided", "fallback"]
    reason: System1FallbackReason | None = Field(default=None, exclude_if=_is_none)
    latency_s: NonNegFloat | None = Field(default=None, exclude_if=_is_none)

    @model_validator(mode="after")
    def _require_fallback_reason(self) -> System1CallMetadata:
        if self.outcome == "fallback" and self.reason is None:
            raise ValueError("system1_call with outcome='fallback' requires reason")
        return self


class DiagnosticWarningMetadata(_PhaseMeta):
    component: WarningComponent
    code: WarningCode


class PhaseRecordBase(_Record):
    """A phase boundary or host event; identified scopes pair start and end by ``scope_id``."""

    kind: Literal["phase_event"] = "phase_event"
    phase: Annotated[DaydreamPhase, Field(strict=False)]
    timestamp: str = ""
    session_id: str | None = None
    scope_id: str | None = None
    status: Annotated[LifecycleStatus | None, Field(strict=False)] = None
    reason_code: Annotated[LifecycleReasonCode | None, Field(strict=False)] = None

    def view(self) -> JsonObject:
        return self.model_dump(mode="json", exclude_none=True,
                               exclude={"kind", "seq", "time_unix_nano", "trace_id", "span_id"})


class PhaseBoundary(PhaseRecordBase):
    event: Literal["phase_start", "phase_end"]
    metadata: JsonObject | None = None


class RetryBackoff(PhaseRecordBase):
    event: Literal["retry_backoff"] = "retry_backoff"
    metadata: RetryBackoffMetadata


class Compaction(PhaseRecordBase):
    event: Literal["compaction"] = "compaction"
    metadata: CompactionMetadata


class System1Call(PhaseRecordBase):
    event: Literal["system1_call"] = "system1_call"
    metadata: System1CallMetadata


class DiagnosticWarning(PhaseRecordBase):
    event: Literal["diagnostic_warning"] = "diagnostic_warning"
    metadata: DiagnosticWarningMetadata


class ScheduleEvent(PhaseRecordBase):
    event: ScheduleEventName
    metadata: JsonObject | None = None


class HostEvent(PhaseRecordBase):
    event: HostEventName
    metadata: JsonObject | None = None


class LegacyPhaseEvent(PhaseRecordBase):
    """Historical ``daydream.evidence.v1`` phase event accepted on journal read without breaking its seal."""

    event: str
    metadata: JsonObject | None = None


_PHASE_RECORD_TYPES = (
    PhaseBoundary, RetryBackoff, Compaction, System1Call, DiagnosticWarning, ScheduleEvent, HostEvent,
)
type PhaseRecord = Annotated[
    PhaseBoundary | RetryBackoff | Compaction | System1Call | DiagnosticWarning | ScheduleEvent | HostEvent,
    Field(discriminator="event"),
]
PHASE_RECORD = TypeAdapter[PhaseRecord](PhaseRecord)


def parse_phase_record(raw: object) -> PhaseRecord | None:
    """Validate an in-run fork summary phase-event dict (ignoring ``trajectory_id``) into a typed ``PhaseRecord``."""
    if isinstance(raw, _PHASE_RECORD_TYPES):
        return raw if raw.timestamp else None
    if not isinstance(raw, dict):
        return None
    payload = {key: value for key, value in raw.items() if key != "trajectory_id"}
    try:
        record = PHASE_RECORD.validate_json(json.dumps(payload))
    except (ValidationError, TypeError, ValueError, RecursionError):
        return None
    return record if record.timestamp else None


class SummaryRecord(_Record):
    """A finished invocation's or completed fork's identity, timing and lifecycle summary."""

    kind: Literal["subtrajectory"] = "subtrajectory"
    summary: JsonObject


class RequestContextRecord(_Record):
    """One deduplicated, redacted request context (system prompt and tools) with its digests."""

    kind: Literal["request_context"] = "request_context"
    context_sha256: str
    system_prompt_sha256: str | None = None
    tools_sha256: str | None = None
    system_prompt: str | None = None
    tools: list[JsonValue] | None = None
    extra: JsonObject | None = None


class ProfileRecord(_Record):
    """The resolved review profile's attribution identity."""

    kind: Literal["profile"] = "profile"
    profile_schema_version: int
    profile_name: str
    profile_source_kind: str
    profile_digest: str


class SnapshotRecord(_Record):
    """A signal flush's in-flight invocations, dispatches and forks at one common cutoff."""

    kind: Literal["snapshot"] = "snapshot"
    snapshot_at: str
    active_invocations: list[JsonObject] = []
    active_dispatches: list[JsonObject] = []
    active_forks: list[JsonObject] = []
    final_metrics: JsonObject


class SealRecord(_Record):
    """The last record: totals, completeness, and the count and SHA-256 of every preceding byte."""

    kind: Literal["seal"] = "seal"
    run_ended_at: str
    aborted: bool = False
    capture_complete: bool = True
    failed_documents: list[str] = []
    final_metrics: JsonObject
    record_count: int = 0
    sha256: str = ""


type EvidenceRecord = Annotated[
    OpenRecord | StepRecord | ModelRecord | PhaseRecord | SummaryRecord | RequestContextRecord | ProfileRecord
    | SnapshotRecord | SealRecord, Field(discriminator="kind")]
type JournalRecord = EvidenceRecord | LegacyPhaseEvent
RECORD = TypeAdapter[EvidenceRecord](EvidenceRecord)

# Layout: <root>/runs/<session_id>/evidence.jsonl plus <root>/runs/<session_id>/forks/<name>.jsonl,
# shared by the live <target>/.daydream root, the public live root, bundles and hydrated indexes.
RUNS_DIRNAME = "runs"
DOCUMENT_SUFFIX = ".jsonl"
RUN_DOCUMENT_NAME = "evidence" + DOCUMENT_SUFFIX
SIBLINGS_DIRNAME = "forks"
DAYDREAM_DIRNAME = ".daydream"
#: Generic backend labels replaced by the first native model name.
GENERIC_MODEL_LABELS = frozenset({"antigravity", "claude", "codex", "osprey", "pi-native", "unknown", ""})


def run_directory(root: Path, session_id: str) -> Path:
    return root / RUNS_DIRNAME / session_id


def run_document_path(run_dir: Path) -> Path:
    return run_dir / RUN_DOCUMENT_NAME


def siblings_directory(run_dir: Path) -> Path:
    return run_dir / SIBLINGS_DIRNAME


def sibling_document_path(run_dir: Path, name: str) -> Path:
    return siblings_directory(run_dir) / name


def partial_document_path(document: Path) -> Path:
    """``a.b.json`` -> ``a.b.json.partial``; the caller decides when a document is partial."""
    return document.with_suffix(document.suffix + ".partial")


def collect_trajectory_paths(run_dir: Path) -> list[Path]:
    """The root document first, then its siblings; else the newest ``runs/<session_id>/`` beneath *run_dir*."""
    def documents(directory: Path) -> list[Path]:
        siblings = sorted(siblings_directory(directory).glob(f"*{DOCUMENT_SUFFIX}"))
        return [path for path in (run_document_path(directory), *siblings) if path.is_file()]

    candidates = list(run_dir.glob(f"{RUNS_DIRNAME}/*/{RUN_DOCUMENT_NAME}"))
    return documents(run_dir) or (documents(max(candidates, key=lambda path: path.stat().st_mtime).parent)
                                  if candidates else [])


def step_id(step: JsonObject) -> int:
    """A transcript step's integer identity."""
    value = step.get("step_id")
    if not isinstance(value, int):
        raise TypeError("evidence step has no integer identity")
    return value


#: Ledger dimensions, their usage/step-metric keys and their final-metric totals; reasoning and
#: cache-write totals have no ATIF top-level total and are emitted in ``final_metrics.extra``.
_DIMENSIONS = (("prompt", "prompt_tokens", "total_prompt_tokens"), ("completion", "completion_tokens",
               "total_completion_tokens"), ("cached", "cached_tokens", "total_cached_tokens"),
               ("reasoning", "reasoning_tokens", ""), ("cache_creation", "cache_write_tokens", ""),
               ("cost", "cost_usd", "total_cost_usd"))


@dataclass
class UsageLedger:
    """Host-owned usage: one charge per observation, unknown never zero, forks folded once.

    Each evidence document owns one ledger, charged per phase so the phase shares sum to the
    total; a completed fork folds its shares into its parent once. Each attempt owns another,
    so its span reports exactly what it charged. Cached tokens stay a subset of prompt tokens."""

    prompt: int | None = None
    completion: int | None = None
    cached: int | None = None
    cost: float | None = None
    reasoning: int | None = None
    cache_creation: int | None = None
    folded_forks: bool = False
    phases: dict[str, UsageLedger] = field(default_factory=dict)
    cost_sources: set[str] = field(default_factory=set)

    def charge(self, phase: str, *, cost_source: str | None = None, **values: float | None) -> None:
        """Add each observed dimension to the total and to *phase*'s share; an absent one changes nothing.

        A cost charge carrying a known ``cost_source`` records its provenance on both ledgers.
        """
        share = self.phases.setdefault(phase, UsageLedger())
        for ledger in (self, share):
            for name, value in values.items():
                if value is not None:
                    setattr(ledger, name, (getattr(ledger, name) or 0) + value)
            if cost_source in {"reported", "estimated"} and values.get("cost") is not None:
                ledger.cost_sources.add(cost_source)

    def fold(self, child: UsageLedger) -> None:
        """Fold one completed fork's phase shares, and so its total, into this ledger exactly once."""
        for phase, share in child.phases.items():
            self.charge(phase, **{name: getattr(share, name) for name, _metric, _total in _DIMENSIONS})
            self.phases[phase].cost_sources.update(share.cost_sources)
        self.cost_sources.update(child.cost_sources)
        self.folded_forks = True

    def final_metrics(self, total_steps: int) -> JsonObject:
        """Project the document totals; folded fork totals carry an explicit scope label.

        Top-level keys stay limited to Harbor's ATIF ``FinalMetrics``; observed reasoning and
        cache-write totals live in ``extra`` alongside any scope labels and are omitted when absent.
        """
        metrics: JsonObject = {total: getattr(self, name) for name, _metric, total in _DIMENSIONS
                               if total and getattr(self, name) is not None}
        metrics["total_steps"] = total_steps
        extra: JsonObject = {metric: getattr(self, name) for name, metric, total in _DIMENSIONS
                             if not total and getattr(self, name) is not None}
        if self.folded_forks:
            # Token and cost totals include successful forks; total_steps stays this document's own count.
            extra = {"daydream_metric_scope": "whole_run_including_forks",
                     "total_steps_scope": "local_trajectory", **extra}
        if extra:
            metrics["extra"] = extra
        return metrics

    def usage(self) -> JsonObject:
        """The run usage handed to embedders, without elapsed time."""
        usage: JsonObject = {metric: value for name, metric, _total in _DIMENSIONS
                             if metric and (value := getattr(self, name)) is not None}
        if self.prompt is not None and self.completion is not None:
            usage["total_tokens"] = self.prompt + self.completion
        return usage


class TraceSink:
    """One attempt's optional span projection; this base records nothing (tracing off)."""

    def request(self, event: RequestEvent) -> None:
        """Project the effective request."""

    def diagnostic(self, event: DiagnosticEvent) -> None:
        """Project one backend diagnostic in observed order."""

    def tool_started(self, event: ToolStartEvent) -> object:
        """Open a tool span and return its handle."""
        return event.id

    def tool_finished(self, handle: object, event: ToolResultEvent | None, reason: str) -> None:
        """Close a tool span with its result, or with *reason* when none arrived."""

    def attributes(self, prefix: str, values: Mapping[str, object]) -> None:
        """Attach host measurements (lifecycle, dispatch) under *prefix*."""

    def abort(self, reason: str) -> None:
        """Mark the attempt stopped by the host."""

    def finish(self, attempt: AttemptAccumulator, error: BaseException | None) -> None:
        """Project the reduced attempt: usage, identity, transcript content and outcome."""

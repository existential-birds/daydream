"""Plan one committed review on caller-owned backends: settings, native bindings, targets and the schedule."""
from __future__ import annotations

import json
import math
import os
from dataclasses import dataclass
from typing import TYPE_CHECKING, Literal

import anyio
from pydantic import JsonValue, TypeAdapter

from daydream.committed_review_model import ADMIT_TOOL, LOOKUP_TOOL, HostStop, SealedReview, section
from daydream.config import REVIEWER_BATCHES_PER_ALLOWANCE, system1_flag_enabled
from daydream.first_message_context import CATALOG_PAGE_MAX_BYTES, LOOKUP_PAGE_MAX_BYTES
from daydream.git.models import GitError
from daydream.hosted_review import UnsupportedHostedPolicy
from daydream.review_budget import ReasonCode, StopRecord, review_scale_for_diff
from daydream.review_engine import SUBMISSION_MAX_BYTES, Review
from daydream.review_profile import ResolvedProfile, build_default_profile
from daydream.review_scheduler import FINALIZATION_S, ReviewPlan, Schedule, Window
from daydream.review_seal import seal
from daydream.review_stage_inputs import StageInputs
from daydream.review_system1_hooks import triage_skips

if TYPE_CHECKING:
    from collections.abc import Mapping
    from pathlib import Path

    from daydream.backends import Backend, BackendExecutionInput
    from daydream.committed_review_model import Settings
    from daydream.evidence.recorder import EvidenceRecorder
    from daydream.review_result import JsonObject
    from daydream.run_spec import ModelPolicy
    from daydream.workspace import WorkContext

_JSON_OBJECT: TypeAdapter[dict[str, JsonValue]] = TypeAdapter(dict[str, JsonValue])
# Each required kind of work and the configuration phase that selects its backend.
REVIEW_PHASES = (("discovery", "review"), ("challenge", "arbiter"))
_FAST_PHASES: tuple[tuple[str, str, Literal["review", "arbiter"]], ...] = (
    ("discovery_fast", "review_fast", "review"), ("challenge_fast", "arbiter_fast", "arbiter"))


def review_settings(profile: ResolvedProfile) -> Settings:
    """Validate the resolved profile's allowances; return the recorded settings."""
    pipeline = profile.profile.pipeline
    if min(pipeline.reviewer_investigation_budget_s + FINALIZATION_S, pipeline.review_wall_budget_s) <= FINALIZATION_S:
        raise ValueError("profile investigation and wall allowances cannot preserve finalization capacity")
    if pipeline.reviewer_tool_call_budget < 2:
        raise ValueError("pipeline.reviewer_tool_call_budget must preserve both discovery and challenge "
                         "submission capacity")
    strategies = build_default_profile().strategies | profile.profile.strategies
    return {
        "profile_name": profile.name, "profile_digest": profile.digest, "profile_source": profile.source_kind,
        "permissions": "read_only",
        "limits": {"investigation_s": pipeline.reviewer_investigation_budget_s, "finalization_s": FINALIZATION_S,
                   "tool_calls": pipeline.reviewer_tool_call_budget},
        "native_contexts": {},
        "navigation": {"lookup_tool": LOOKUP_TOOL, "admission_tool": ADMIT_TOOL,
                       "catalog_page_max_bytes": CATALOG_PAGE_MAX_BYTES, "lookup_page_max_bytes": LOOKUP_PAGE_MAX_BYTES,
                       "submission_max_bytes": SUBMISSION_MAX_BYTES},
        "strategies": {"discovery": strategies["discovery.generic_fallback"].content,
                       "challenge": strategies["challenge"].content},
    }


def host_tools_refusal(kind: str, name: str) -> str:
    return (f"committed review {kind} requires a backend with native host tools (pi, claude, codex or antigravity); "
            f"{name!r} does not serve them")


def bind_native_context(settings: Settings, kind: str, phase: str, name: str, backend: Backend,
                        source: Path) -> None:
    """Refuse a backend without host tools, else record its opaque native configuration identity."""
    if not backend.capabilities.host_tools:
        raise ValueError(host_tools_refusal(kind, name))
    identity = _JSON_OBJECT.validate_python(backend.bind_review_context(source))
    section(settings, "native_contexts")[kind] = {"backend": name, **identity, "phase": phase}


async def validate_hosted(backend: Backend) -> None:
    """Hosted review is Pi-only: its backend must accept the operator policy before any source preparation."""
    from daydream.backends.pi import PiBackend  # noqa: PLC0415 -- adapters stay lazy

    if not isinstance(backend, PiBackend):
        raise UnsupportedHostedPolicy("Hosted review supports only Pi")
    await backend.validate_hosted_policy()


async def bind_optional_fast_backends(models: ModelPolicy, settings: Settings, backends: dict[str, Backend],
                                      source: Path, *, env: Mapping[str, str] | None = None,
                                      hosted_input: BackendExecutionInput | None = None) -> None:
    """Bind optional fast discovery/arbiter backends when System 1 tier routing is configured."""
    effective_env = os.environ if env is None else env
    if not system1_flag_enabled(effective_env):
        return
    from daydream.backends import BackendExecutionInput, create_backend  # noqa: PLC0415 -- System 1 only
    from daydream.review_system1 import resolve_fast_phase_spec  # noqa: PLC0415
    from daydream.system1 import System1Config  # noqa: PLC0415

    config = System1Config.from_environment(effective_env)
    for kind, label, phase in _FAST_PHASES:
        # resolve_fast_phase_spec already refuses a hosted non-Pi harness.
        spec = resolve_fast_phase_spec(models, config, phase, hosted=hosted_input is not None)
        if spec is None:
            continue
        name, model, effort = spec
        try:
            execution = hosted_input or BackendExecutionInput.from_environment(dict(effective_env), backend=name)
        except ValueError:
            raise ValueError(host_tools_refusal(kind, name)) from None
        backend = create_backend(name, model, reasoning_effort=effort, execution_input=execution, cwd=source)
        bind_native_context(settings, kind, label, name, backend, source)
        if hosted_input is not None:
            await validate_hosted(backend)
        backends[kind] = backend


@dataclass
class ReviewProgram:
    """Planned review work on a caller-owned workspace, artifact session, recorder and backends."""

    review: Review
    schedule: Schedule
    settings: Settings
    backends: dict[str, Backend]
    finish: float
    immutable_input: JsonObject | None = None

    async def dispatch(self, recorder: EvidenceRecorder | None) -> None:
        if self.review.targets:
            await self.schedule.run(recorder)

    async def quiesce(self) -> None:
        """Stop every native context before sealing; a failed cleanup is retained as unfinished evidence."""
        for backend in self.backends.values():
            with anyio.CancelScope(shield=True):
                try:
                    await backend.cancel()
                except Exception:  # noqa: BLE001 -- retained as evidence, never raised past sealing
                    self.review.host_stop("cleanup", StopRecord(code=ReasonCode.BACKEND_FAILURE, owner="cleanup"),
                                          cleanup_complete=False)

    def fail(self, stop: StopRecord) -> None:
        """Retain a run-wide host failure; every phase it could affect stays unfinished."""
        self.review.host_stop(stop.owner, stop)

    def seal(self, *, projection_valid: bool = True) -> SealedReview:
        """Freeze coverage once; a reviewed source that changed makes every phase unfinished."""
        captured = self.review.inputs.captured
        try:
            if captured is not None:
                captured.validate()
        except (GitError, OSError):
            self.fail(StopRecord(code=ReasonCode.EVIDENCE_INCOMPLETE, owner="source_integrity"))
        return seal(self.review, self.settings, projection_valid=projection_valid,
                    requested=self.schedule.plan.requested, immutable_input=self.immutable_input)

    @property
    def integrity_failed(self) -> bool:
        return any(isinstance(entry, HostStop) and entry.kind == "source_integrity" for entry in self.review.log)


async def plan_review(profile: ResolvedProfile, work: WorkContext, backends: dict[str, Backend], settings: Settings,
                      plan: ReviewPlan) -> ReviewProgram:
    """Plan the complete target population, its allowances and its schedule before any model work."""
    pipeline, change = profile.profile.pipeline, plan.change
    graph, graph_complete = (change.import_graph if change.import_graph is not None
                             else await anyio.to_thread.run_sync(_import_graph, change.files, work.repo))
    # Full captured-source checks run off-loop so host-tool timers are never starved.
    inputs = await anyio.to_thread.run_sync(StageInputs.capture, change.diff_path, change.files, work.captured_source)
    system1 = await triage_skips(inputs, plan.system1_env, plan.run_id, settings)
    system1.import_graph, system1.graph_complete = graph, graph_complete
    review = Review(inputs, plan.run_id, plan.subject, root=work.repo, historical=plan.historical_context,
                    skipped=system1.skipped)
    review.allowed_tools, review.worktree_snapshot = plan.allowed_tools, change.worktree_snapshot
    batches = inputs.batches(review.undecided(), graph)
    # Both allowances grow with the change; only the default profile's wall grows, with the diff tier.
    tier = review_scale_for_diff(inputs.text)
    scale = max(tier, math.ceil(len(batches) / REVIEWER_BATCHES_PER_ALLOWANCE))
    tool_calls = pipeline.reviewer_tool_call_budget * scale
    section(settings, "limits").update(scale=scale, effective_tool_calls=tool_calls)
    finish = plan.started + min(pipeline.reviewer_investigation_budget_s * scale + FINALIZATION_S,
                                pipeline.review_wall_budget_s * (tier if profile.source_kind == "default" else 1))
    if review.navigator.descriptor is not None:
        # Assignments and the sealed result carry what review_source serves, never the text itself.
        settings["historical_context"] = review.navigator.descriptor
    if plan.operator is not None:
        settings["operator_instructions"] = dict(plan.operator.descriptor)
    schedule = Schedule(review, backends, settings, plan, system1,
                        Window(plan.started, finish - FINALIZATION_S, tool_calls, batches))
    immutable: JsonObject | None = None if plan.immutable_input is None else json.loads(plan.immutable_input.json_text)
    return ReviewProgram(review, schedule, settings, backends, finish, immutable)


def _import_graph(files: list[str], repo: Path) -> tuple[dict[str, set[str]], bool]:
    if not files:
        return {}, True
    try:
        from daydream.tree_sitter_index import build_import_graph_with_status  # noqa: PLC0415

        return build_import_graph_with_status(list(files), repo)
    except Exception:  # noqa: BLE001 -- an unknown graph only loses batching precision
        return {}, False

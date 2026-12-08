"""The review state: the only writer of target decisions, claim revisions, challenge verdicts and attempts.

Every planned target holds exactly one typed decision at sealing. Live attempts hold disjoint targets and
pending claim revisions; a closed attempt releases what it left unfinished. A claim is settled only by a
current-revision verdict from a context other than the one that authored that revision.
"""
from __future__ import annotations

import hashlib
import threading
from typing import TYPE_CHECKING

from daydream.committed_review_model import (
    ADMIT_TOOL,
    COVERED_STATUSES,
    HOST_SYSTEM1_ATTEMPT,
    INVESTIGATION_KINDS,
    LOOKUP_TOOL,
    MAX_REFS,
    AttemptKind,
    AttemptRecord,
    ChallengeSubmission,
    ChangeSummaryResult,
    Claim,
    ConfidenceResult,
    DiscoverySubmission,
    HostBinaryDecision,
    HostStop,
    LookupRequest,
    RejectedVerdict,
    RiskResult,
    SourceRef,
    System1SkippedDecision,
    TargetDecision,
)
from daydream.committed_review_prompts import oversized_submission_message
from daydream.committed_review_telemetry import ClaimProvenance
from daydream.first_message_context import Navigator
from daydream.host_tools import HostTool, HostToolBinding, HostToolFatal, HostToolRejected, NativeCapacityRequirement
from daydream.json_utils import canonical_json
from daydream.output_schema import strict_model_schema
from daydream.prompt_budget import SanctionedInputUnavailable
from daydream.review_admission import Attempt, Batch, ReviewTables, apply_claims, apply_verdicts, validate
from daydream.review_stage_inputs import SourceResolver

if TYPE_CHECKING:
    from collections.abc import Iterable, Mapping
    from pathlib import Path

    from pydantic import JsonValue

    from daydream.review_budget import BudgetLedger, StopRecord
    from daydream.review_result import AnalyzedSubject, JsonObject
    from daydream.review_stage_inputs import StageInputs
    from daydream.system1_triage import FastPath

SCHEMAS = {kind: strict_model_schema(model) for kind, model in (("discovery", DiscoverySubmission),
                                                                 ("challenge", ChallengeSubmission))}
SUBMISSION_MAX_BYTES = 128 * 1024
CLAIMS_MAX_BYTES = 512 * 1024
LARGEST_TOOL_RESULT_BYTES = 64 * 1024
BATCH_OUTPUT_BYTES = 32 * 1024
SYSTEM1_REJECTION_PREFIX = "system1_fast_rejected: "


class Review(ReviewTables):
    """Planned targets, decisions, claims and attempts of one review; see the module docstring."""

    def __init__(self, inputs: StageInputs, run_id: str, subject: AnalyzedSubject, *, root: Path,
                 historical: Mapping[str, str] | None = None,
                 skipped: Mapping[str, FastPath] | None = None) -> None:
        self.inputs, self.run_id, self.subject, self.root = inputs, run_id, subject, root
        self.worktree_snapshot: str | None = None
        self.targets = {target.target_id: target for target in inputs.targets}
        self.files = {target.file for target in inputs.targets}
        self.decisions: dict[str, TargetDecision] = {}
        for target in inputs.targets:
            refs: list[SourceRef] = list(target.source_options[:MAX_REFS])
            fast = (skipped or {}).get(target.target_id)
            if target.binary:
                self.decisions[target.target_id] = HostBinaryDecision(evidence_refs=refs)
            elif fast is not None:
                self.decisions[target.target_id] = System1SkippedDecision(
                    model=fast.model, p_non_behavioral=fast.probability, p_cross_file=fast.secondary,
                    threshold=fast.threshold, evidence_refs=refs)
        self.claims: dict[str, Claim] = {}
        self.attempts: dict[str, Attempt] = {}
        self.log: list[AttemptRecord | HostStop] = []
        self.owners: dict[str, str] = {}
        self.calibrated: dict[tuple[str, int], str] = {}
        self.cross_noop: JsonObject | None = None
        self.allowed_tools: frozenset[str] | None = None
        self.confidence: ConfidenceResult | None = None
        self.risk: RiskResult | None = None
        self.change_summary: ChangeSummaryResult | None = None
        self.sealed = False
        self.provenance = ClaimProvenance()
        self.navigator = Navigator(self, historical or {})
        self._checking = threading.Lock()

    def check(self) -> None:
        """The complete input check, one worker thread at a time."""
        with self._checking:
            self.inputs.revalidate()

    def undecided(self) -> list[str]:
        return [target_id for target_id in self.targets if target_id not in self.decisions]

    def pending(self) -> list[Claim]:
        return [claim for claim in self.claims.values() if claim.disposition == "unresolved"]

    def _claim_key(self, uid: str, revision: int) -> str:
        return f"{uid}@{revision}"

    # Planning ----------------------------------------------------------------------------------

    def plan(self, kind: AttemptKind, groups: Iterable[Iterable[str]] = ((),),
             claims: Iterable[Mapping[str, int]] = ()) -> list[str]:
        """New attempts over undecided targets (investigation) or pending revisions (challenge) nobody holds."""
        if self.sealed:
            raise ValueError("Review is sealed")
        planned: list[tuple[tuple[str, ...], dict[str, int]]] = (
            [(tuple(group), {}) for group in groups] if kind != "challenge"
            else [((), dict(chunk)) for chunk in claims])
        for targets, held in planned:
            if any(t not in self.targets or t in self.decisions or t in self.owners for t in targets) or any(
                    self._claim_key(uid, rev) in self.owners or self.claims[uid].revision != rev
                    or self.claims[uid].disposition != "unresolved" for uid, rev in held.items()):
                raise ValueError("attempts take only undecided targets and pending revisions no live work holds")
        identifiers = []
        for targets, held in planned:
            attempt = Attempt(f"attempt:{len(self.attempts) + 1}", kind, targets, held)
            self.attempts[attempt.attempt_id] = attempt
            self.owners.update(dict.fromkeys(targets, attempt.attempt_id))
            self.owners.update({self._claim_key(uid, rev): attempt.attempt_id for uid, rev in held.items()})
            identifiers.append(attempt.attempt_id)
        return identifiers

    def host_reject_claim(self, uid: str, fast: FastPath) -> None:
        """Opt-in asymmetric System 1 fast rejection of a pending claim: the host never confirms."""
        claim = self.claims[uid]
        grounds = (f"{SYSTEM1_REJECTION_PREFIX}invalid/unsupported claim (p={fast.probability:.3f}, "
                   f"threshold={fast.threshold:.3f}, model={fast.model})")
        verdict = RejectedVerdict(uid=uid, revision=claim.revision, grounds=grounds, attempt_id=HOST_SYSTEM1_ATTEMPT,
                                  evidence_refs=claim.payload.evidence_refs)
        self.claims[uid] = claim.model_copy(update={"disposition": "rejected", "verdicts": [*claim.verdicts, verdict]})

    def record_cross_noop(self, meta: JsonObject) -> None:
        """Host System 1 verified decoupled batches: cross_assignment is complete without a dispatch."""
        if self.undecided() or any(a.kind == "cross_assignment" for a in self.attempts.values()):
            raise ValueError("cross_assignment can be skipped only after every local target is decided")
        self.cross_noop = meta

    # Admission ---------------------------------------------------------------------------------

    def open(self, attempt_id: str, *, budget: BudgetLedger, reserves: Mapping[str, float] | None,
             incremental: bool) -> tuple[HostToolBinding, JsonObject]:
        """The single native capability of one planned attempt, with charged host navigation."""
        attempt = self.attempts[attempt_id]
        if self.sealed or attempt.binding is not None:
            raise ValueError("Review is sealed or this attempt already opened")
        schema = SCHEMAS["challenge" if attempt.kind == "challenge" else "discovery"]
        tools = {LOOKUP_TOOL: HostTool(strict_model_schema(LookupRequest), self.navigator.lookup)}
        allowed = self.allowed_tools
        if incremental:
            tools[ADMIT_TOOL] = HostTool(schema, lambda value: self._admit(attempt, value, final=False), mutating=True)
        elif allowed is not None:
            allowed = allowed - {ADMIT_TOOL}
        binding = HostToolBinding(
            budget=budget, accept=lambda value: self._admit(attempt, value, final=True), allowed_tools=allowed,
            reserves=reserves, protected_submission=True, validate=self.check, host_tools=tools,
            native_requirement=NativeCapacityRequirement(LARGEST_TOOL_RESULT_BYTES, BATCH_OUTPUT_BYTES))
        binding.configure_schema(schema)
        attempt.binding = binding
        return binding, schema

    def _admit(self, attempt: Attempt, value: JsonObject, *, final: bool) -> JsonObject:
        assert attempt.binding is not None
        attempt.binding.ensure_open()
        if len(canonical_json(value).encode()) > SUBMISSION_MAX_BYTES:
            incremental = ADMIT_TOOL in attempt.binding.host_tools
            raise HostToolRejected(oversized_submission_message(SUBMISSION_MAX_BYTES,
                                                                incremental_admission=incremental))
        model = ChallengeSubmission if attempt.kind == "challenge" else DiscoverySubmission
        sources = SourceResolver(self.subject, self.root, self.inputs.options(), captured=self.inputs.captured,
                                 worktree_snapshot=self.worktree_snapshot)
        batch = validate(self, attempt, model.model_validate(value, strict=False), sources)
        try:
            if not attempt.binding.validated:
                self.inputs.revalidate()
        except SanctionedInputUnavailable as exc:
            raise HostToolFatal("Captured review input is unavailable", code="input_unavailable") from exc
        return self._install(attempt, batch, final=final)

    def _install(self, attempt: Attempt, batch: Batch, *, final: bool) -> JsonObject:
        """Install a validated batch with no await or I/O between its last checks and the state change."""
        assert attempt.binding is not None
        attempt.binding.ensure_open()
        if self.sealed:
            raise HostToolFatal("Review authority has closed", code="authority_closed")
        if any(t in self.decisions or self.owners.get(t) != attempt.attempt_id for t in batch.decisions):
            raise HostToolRejected("targets: decided or released before installation; resubmit without them")
        claims = apply_verdicts(self, batch)
        revised = apply_claims(self, attempt, batch, claims)
        if sum(len(canonical_json(claim.model_dump()).encode()) for claim in claims.values()) > CLAIMS_MAX_BYTES:
            raise HostToolRejected("claims: retained claims exceed the shared byte capacity; reduce optional prose")
        self.claims = claims
        self.decisions.update(batch.decisions)
        for target_id in batch.decisions:
            del self.owners[target_id]
        settled = [uid for uid, verdict in batch.verdicts.items() if verdict.verdict != "unresolved"]
        for uid in settled:
            self.owners.pop(self._claim_key(uid, batch.verdicts[uid].revision), None)
        for uid in revised:
            self.owners.pop(self._claim_key(uid, claims[uid].revision - 1), None)
        attempt.judged.update(batch.verdicts)
        attempt.admitted_claims.extend(revised)
        self.provenance.record(attempt.origin() if attempt.origin is not None else (None, None), attempt.attempt_id,
                               batch.verdicts, claims, revised)
        attempt.progress += len(batch.decisions) + len(revised) + len(settled)
        undecided = [t for t in attempt.targets if t not in self.decisions]
        return {"assignment": attempt.kind, "attempt_id": attempt.attempt_id, "final": final,
                "admitted": {"decisions": len(batch.decisions) or len(batch.verdicts),
                             "claims": [{"uid": uid, "revision": claims[uid].revision} for uid in revised]},
                "progress": {"decided": len(attempt.targets) - len(undecided), "total": len(attempt.targets),
                             "next_undecided": [*undecided[:8]], "pending_challenge": len(self.pending())}}

    def close(self, attempt_id: str) -> None:
        """Close one attempt's authority for good; whatever it left unfinished is released."""
        attempt = self.attempts[attempt_id]
        if attempt.binding is not None:
            attempt.binding.close_authority()
        for key in [key for key, owner in self.owners.items() if owner == attempt_id]:
            del self.owners[key]

    def finish(self, attempt_id: str, stop: StopRecord | None, *, settled: bool, allocation: int | None,
               route: str | None = None) -> None:
        """Retain one dispatch's evidence in execution order."""
        attempt = self.attempts[attempt_id]
        binding = attempt.binding
        self.log.append(AttemptRecord(
            attempt_id=attempt_id, kind=attempt.kind, targets=list(attempt.targets), claims=dict(attempt.claims),
            accepted=binding is not None and binding.accepted, settled=settled, stop=stop, allocation=allocation,
            cleanup_complete=binding is not None and binding.cleanup_complete, route=route))

    def host_stop(self, kind: str, stop: StopRecord, *, cleanup_complete: bool = True) -> None:
        self.log.append(HostStop(kind=kind, stop=stop, cleanup_complete=cleanup_complete))

    # Projections -------------------------------------------------------------------------------

    def findings(self) -> list[Claim]:
        return [claim for claim in self.claims.values() if claim.disposition == "confirmed"]

    def stopped(self, attempt_id: str) -> StopRecord | None:
        return next((entry.stop for entry in self.log
                     if isinstance(entry, AttemptRecord) and entry.attempt_id == attempt_id), None)

    def unfinished(self) -> bool:
        """Whether sealing can no longer call this review complete."""
        return bool(self.pending() or any(self.decisions.get(t) is None or self.decisions[t].status
                                          not in COVERED_STATUSES for t in self.targets)
                    or any(entry.stop is not None for entry in self.log if isinstance(entry, HostStop)))

    def summaries(self, claims: Iterable[Claim], limit: int = 16 * 1024) -> list[JsonValue]:
        """One page of claim summaries, without their text."""
        page: list[JsonValue] = []
        size = 2
        for claim in claims:
            row: JsonObject = {"uid": claim.uid, "revision": claim.revision, "title": claim.title,
                               "file": claim.payload.file, "line": claim.payload.line,
                               "disposition": claim.disposition}
            size += len(canonical_json(row).encode()) + 1
            if page and size > limit:
                break
            page.append(row)
        return page

    def context(self, attempt_id: str) -> JsonObject:
        """Bounded host context for one dispatch: its responsibilities and, by kind, retained conclusions."""
        attempt = self.attempts[attempt_id]
        context: JsonObject = {"attempt_id": attempt_id, "kind": attempt.kind,
                                   "targets": {"total": len(attempt.targets), "ids": list(attempt.targets[:256])}}
        if attempt.kind == "cross_assignment":
            summaries = self.summaries(self.claims.values())
            context["retained_conclusions"] = {"claims": summaries,
                                               "claims_omitted": len(self.claims) - len(summaries)}
        elif attempt.kind == "challenge":
            others = [c for c in self.pending() if attempt.claims.get(c.uid) != c.revision]
            summaries = self.summaries(others)
            context["other_pending"] = {"claims": summaries, "omitted": len(others) - len(summaries)}
        return context

    def admitted(self, attempt_id: str) -> JsonObject:
        """What earlier tries of one attempt installed, as its retry's first message shows it."""
        attempt = self.attempts[attempt_id]
        return {"undecided_targets": [*[t for t in attempt.targets if t not in self.decisions][:256]],
                "claims": self.summaries(self.claims[uid] for uid in dict.fromkeys(attempt.admitted_claims)),
                "verdicts": [*sorted(attempt.judged)]}

    def planned_work_id(self) -> str:
        identity = {"subject": self.subject.model_dump(mode="json"),
                    "targets": [target.model_dump(mode="json") for target in self.inputs.targets]}
        return hashlib.sha256(canonical_json(identity).encode()).hexdigest()

    def executed(self) -> set[str]:
        return {entry.kind for entry in self.log if isinstance(entry, AttemptRecord)}

    def investigated(self) -> bool:
        return bool(self.executed() & INVESTIGATION_KINDS)

    def phase_stops(self, kinds: Iterable[str]) -> list[StopRecord]:
        wanted = set(kinds)
        return [entry.stop for entry in self.log if entry.stop is not None and entry.kind in wanted]


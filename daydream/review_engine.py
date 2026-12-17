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
    HOST_STATUSES,
    HOST_SYSTEM1_ATTEMPT,
    INVESTIGATION_KINDS,
    LOOKUP_TOOL,
    MAX_REFS,
    AssignedRef,
    AttemptKind,
    AttemptRecord,
    ChallengeSubmission,
    Claim,
    DiscoverySubmission,
    DuplicateVerdict,
    HostBinaryDecision,
    HostStop,
    LookupRequest,
    RejectedVerdict,
    RuleChallengeSubmission,
    RuleDiscoverySubmission,
    SourceRef,
    System1SkippedDecision,
    TargetDecision,
)
from daydream.first_message_context import Navigator
from daydream.host_tools import HostTool, HostToolBinding, HostToolFatal, HostToolRejected, NativeCapacityRequirement
from daydream.json_utils import canonical_json
from daydream.output_schema import strict_model_schema
from daydream.prompt_budget import SanctionedInputUnavailable
from daydream.review_admission import NO_CONTEXT, Attempt, Batch, ReviewTables, apply_claims, apply_verdicts, validate
from daydream.review_stage_inputs import SourceResolver

if TYPE_CHECKING:
    from collections.abc import Iterable, Mapping, Sequence
    from pathlib import Path

    from pydantic import JsonValue

    from daydream.committed_review_model import (
        ChallengeVerdict,
        HostCachedUnchangedDecision,
        HostNonBehavioralDecision,
        SealedReview,
        Side,
    )
    from daydream.repository_rules import RepositoryRules
    from daydream.review_admission import EvidenceContext
    from daydream.review_budget import BudgetLedger, StopRecord
    from daydream.review_diagram import DiagramResult
    from daydream.review_enrichment_models import ChangeSummaryResult, ConfidenceResult, RiskResult
    from daydream.review_result import AnalyzedSubject, JsonObject
    from daydream.review_stage_inputs import StageInputs
    from daydream.system1_triage import FastPath

SCHEMAS = {kind: strict_model_schema(model) for kind, model in (("discovery", DiscoverySubmission),
                                                                 ("challenge", ChallengeSubmission))}
RULE_SCHEMAS = {kind: strict_model_schema(model) for kind, model in (("discovery", RuleDiscoverySubmission),
                                                                     ("challenge", RuleChallengeSubmission))}
SUBMISSION_MAX_BYTES = 128 * 1024
CLAIMS_MAX_BYTES = 512 * 1024
LARGEST_TOOL_RESULT_BYTES = 64 * 1024
BATCH_OUTPUT_BYTES = 32 * 1024
SYSTEM1_REJECTION_PREFIX = "system1_fast_rejected: "
_SOURCE_CACHE_MAX_ENTRIES = 128


def _key(uid: str, revision: int) -> str:
    return f"{uid}@{revision}"


class ClaimProvenance:
    """The originating ``(trajectory_id, invocation_id)`` of each claim, latest revision and verdict."""

    def __init__(self) -> None:
        self.created: dict[str, EvidenceContext] = {}
        self.revised: dict[str, EvidenceContext] = {}
        self.verdicts: dict[tuple[str, int, str], EvidenceContext] = {}

    def record(self, origin: EvidenceContext, attempt_id: str, verdicts: Mapping[str, ChallengeVerdict],
               claims: Mapping[str, Claim], revised: Iterable[str]) -> None:
        for uid, verdict in verdicts.items():
            self.verdicts[uid, verdict.revision, attempt_id] = origin
        for uid in revised:
            if claims[uid].revision == 1:
                self.created[uid] = origin
            self.revised[uid] = origin

    def candidate(self, claim: Claim, *, survived: bool) -> JsonObject:
        """One ``candidate_claims`` entry: the claim, its disposition, its verdicts and where each originated."""
        created, revised = self.created.get(claim.uid, NO_CONTEXT), self.revised.get(claim.uid, NO_CONTEXT)
        latest = claim.verdicts[-1] if claim.verdicts else None
        verdicts: list[JsonValue] = []
        for verdict in claim.verdicts:
            origin = self.verdicts.get((claim.uid, verdict.revision, verdict.attempt_id), NO_CONTEXT)
            verdicts.append({**verdict.model_dump(mode="json", exclude={"uid"}),
                             "trajectory_id": origin[0], "invocation_id": origin[1]})
        return {**claim.model_dump(mode="json", include={"uid", "item_uid", "id", "revision", "title"}),
                **claim.payload.model_dump(mode="json"), "disposition": claim.disposition, "survived": survived,
                "subsumed_by": [latest.duplicate_of] if isinstance(latest, DuplicateVerdict) else [],
                "attempt_id": claim.attempt_id, "revised_by": claim.revised_by,
                "trajectory_id": created[0], "invocation_id": created[1],
                "revised_trajectory_id": revised[0], "revised_invocation_id": revised[1],
                "challenge_verdicts": verdicts}


def hosted_findings_value(items: Sequence[JsonObject], sealed: SealedReview,
                          provenance: ClaimProvenance | None) -> JsonObject:
    """Line-1 run-envelope ``findings.value``: canonical items, coverage, every candidate claim and scorers."""
    known, delivered = provenance or ClaimProvenance(), {claim.uid for claim in sealed.findings}
    value: JsonObject = {
        "items": list(items), "terminal_coverage": sealed.terminal_result.model_dump(mode="json"),
        "candidate_claims": [known.candidate(claim, survived=claim.uid in delivered) for claim in sealed.claims]}
    for key in ("system1_triage", "system1_cross_assignment", "system1_challenge_triage"):
        if isinstance(rows := sealed.settings.get(key), dict):
            value[key] = rows
    for name, scorer in (("confidence", sealed.confidence), ("risk", sealed.risk)):
        dumped: JsonObject = scorer.model_dump(mode="json")
        if isinstance(system1 := sealed.settings.get(f"system1_{name}"), dict):
            dumped["system1"] = dict(system1)
        value[name] = dumped
    return value


class Review(ReviewTables):
    """Planned targets, decisions, claims and attempts of one review; see the module docstring."""

    def __init__(  # noqa: PLR0913 - review state accepts optional host pre-decisions alongside subject inputs
        self, inputs: StageInputs, run_id: str, subject: AnalyzedSubject, *, root: Path,
        historical: Mapping[str, str] | None = None,
        non_behavioral: Mapping[str, HostNonBehavioralDecision] | None = None,
        cached: Mapping[str, HostCachedUnchangedDecision] | None = None,
        skipped: Mapping[str, FastPath] | None = None, repository_rules: RepositoryRules | None = None,
    ) -> None:
        self.inputs, self.run_id, self.subject, self.root, self.repository_rules = (
            inputs, run_id, subject, root, repository_rules)
        self.worktree_snapshot: str | None = None
        self.allowed_rule_ids = frozenset() if repository_rules is None else repository_rules.ids
        self.targets = {target.target_id: target for target in inputs.targets}
        self.files, self.decisions = {target.file for target in inputs.targets}, dict[str, TargetDecision]()
        non_behavioral, cached, skipped = non_behavioral or {}, cached or {}, skipped or {}
        for target in inputs.targets:
            refs: list[SourceRef] = list(target.source_options[:MAX_REFS])
            if target.binary:
                self.decisions[target.target_id] = HostBinaryDecision(evidence_refs=refs)
            elif (decision := non_behavioral.get(target.target_id)) is not None:
                self.decisions[target.target_id] = decision
            elif (cached_decision := cached.get(target.target_id)) is not None:
                self.decisions[target.target_id] = cached_decision
            elif (fast := skipped.get(target.target_id)) is not None:
                self.decisions[target.target_id] = System1SkippedDecision(
                    model=fast.model, p_non_behavioral=fast.probability, p_cross_file=fast.secondary,
                    threshold=fast.threshold, evidence_refs=refs)
        self.claims: dict[str, Claim] = {}
        self.attempts, self.log = dict[str, Attempt](), list[AttemptRecord | HostStop]()
        self.owners, self.calibrated = dict[str, str](), dict[tuple[str, int], str]()
        self.cross_noop: JsonObject | None = None
        self.allowed_tools: frozenset[str] | None = None
        self.confidence: ConfidenceResult | None = None
        self.risk: RiskResult | None = None
        self.change_summary: ChangeSummaryResult | None = None
        self.diagram: DiagramResult | None = None
        self.sealed, self.provenance, self.navigator = False, ClaimProvenance(), Navigator(self, historical or {})
        self._check_lock, self._source_lock = threading.Lock(), threading.Lock()
        self._inflight: tuple[threading.Event, list[BaseException]] | None = None
        self._source_cache: dict[tuple[Side, str, str | None], str | None] = {}

    def check(self) -> None:
        """The complete input check, coalescing concurrent worker threads into one flight."""
        with self._check_lock:
            if leader := (flight := self._inflight) is None:
                self._inflight = flight = (threading.Event(), [])
        if not leader:
            flight[0].wait()
            if flight[1]:
                err = flight[1][0]
                raise SanctionedInputUnavailable(str(err)) if isinstance(err, SanctionedInputUnavailable) else err
            return
        try:
            self.inputs.revalidate()
        except BaseException as exc:
            flight[1].append(exc)
            raise
        finally:
            with self._check_lock:
                self._inflight = None
            flight[0].set()

    def source_text(self, side: Side, path: str) -> str | None:
        """Frozen UTF-8 regular blob text for *path* on *side* (cached per snapshot), or ``None`` if unavailable."""
        key = (side, path, self.worktree_snapshot)
        with self._source_lock:
            if key in self._source_cache:
                return self._source_cache[key]
        sources = SourceResolver(self.subject, self.root, {}, captured=self.inputs.captured,
                                 worktree_snapshot=self.worktree_snapshot)
        text = sources.read_utf8(side, path)
        with self._source_lock:
            if key not in self._source_cache:
                if len(self._source_cache) >= _SOURCE_CACHE_MAX_ENTRIES:
                    self._source_cache.pop(next(iter(self._source_cache)))
                self._source_cache[key] = text
        return text

    def undecided(self) -> list[str]:
        return [target_id for target_id in self.targets if target_id not in self.decisions]

    def unfinished_target_count(self) -> int:
        """Count undecided targets and final decisions that left their target unreviewed."""
        return len(self.targets) - sum(d.status in COVERED_STATUSES for d in self.decisions.values())

    def pending(self) -> list[Claim]:
        return [claim for claim in self.claims.values() if claim.disposition == "unresolved"]

    def _register_attempt(self, kind: AttemptKind, targets: tuple[str, ...], held: dict[str, int]) -> str:
        attempt = Attempt(f"attempt:{len(self.attempts) + 1}", kind, targets, held,
                          repository_rules=self._match_attempt_rules(kind, targets, held))
        self.attempts[attempt.attempt_id] = attempt
        self.owners.update(dict.fromkeys([*targets, *(_key(uid, rev) for uid, rev in held.items())],
                                         attempt.attempt_id))
        return attempt.attempt_id

    def _valid_items(self, targets: Sequence[str], held: Mapping[str, int], *, owner: str | None) -> bool:
        return not (any(t not in self.targets or t in self.decisions or self.owners.get(t) != owner for t in targets)
                    or any(self.owners.get(_key(uid, rev)) != owner or self.claims[uid].revision != rev
                           or self.claims[uid].disposition != "unresolved" for uid, rev in held.items()))

    def plan(self, kind: AttemptKind, groups: Iterable[Iterable[str]] = ((),),
             claims: Iterable[Mapping[str, int]] = ()) -> list[str]:
        """New attempts over undecided targets (investigation) or pending revisions (challenge) nobody holds."""
        if self.sealed:
            raise ValueError("Review is sealed")
        planned: list[tuple[tuple[str, ...], dict[str, int]]] = (
            [((), dict(chunk)) for chunk in claims] if kind == "challenge" else [(tuple(g), {}) for g in groups])
        if any(not self._valid_items(targets, held, owner=None) for targets, held in planned):
            raise ValueError("attempts take only undecided targets and pending revisions no live work holds")
        return [self._register_attempt(kind, targets, held) for targets, held in planned]

    def continue_attempt(self, attempt_id: str, targets: Sequence[str] = (),
                         claims: Mapping[str, int] | None = None) -> str:
        """Transfer undecided ownership from *attempt_id* to a new continuation before closing the old attempt."""
        held, items = dict(claims or {}), tuple(targets)
        if self.sealed or not self._valid_items(items, held, owner=attempt_id):
            raise ValueError("continuation takes only undecided targets and pending revisions held by the attempt")
        continuation_id = self._register_attempt(self.attempts[attempt_id].kind, items, held)
        self.close(attempt_id)
        return continuation_id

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
        if self.unfinished_target_count() or any(a.kind == "cross_assignment" for a in self.attempts.values()):
            raise ValueError("cross_assignment can be skipped only after every local target is covered")
        self.cross_noop = meta

    def _match_attempt_rules(self, kind: AttemptKind, targets: Sequence[str],
                             claim_uids: Iterable[str]) -> RepositoryRules | None:
        """Snapshot repository rules whose scope matches at least one changed file assigned to an attempt."""
        if self.repository_rules is None:
            return None
        if kind == "challenge":
            claims = [self.claims[uid] for uid in claim_uids if uid in self.claims]
            files = {c.payload.file for c in claims} | {
                ref.path for c in claims for ref in c.payload.evidence_refs if isinstance(ref, AssignedRef)}
        else:
            files = {self.targets[t].file for t in targets}
            if kind == "cross_assignment":
                files |= {target.file for tid, target in self.targets.items()
                          if (d := self.decisions.get(tid)) is None or d.status not in HOST_STATUSES}
        return self.repository_rules.for_files(files)

    def open(self, attempt_id: str, *, budget: BudgetLedger, reserves: Mapping[str, float] | None,
             incremental: bool) -> tuple[HostToolBinding, JsonObject]:
        """The single native capability of one planned attempt, with charged host navigation."""
        attempt = self.attempts[attempt_id]
        if self.sealed or attempt.binding is not None:
            raise ValueError("Review is sealed or this attempt already opened")
        schemas = RULE_SCHEMAS if attempt.repository_rules is not None else SCHEMAS
        schema = schemas["challenge" if attempt.kind == "challenge" else "discovery"]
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

    def _check_binding(self, binding: HostToolBinding) -> None:
        if binding.validation_error is not None:
            raise binding.validation_error
        if not binding.validated:
            self.check()

    def _admit(self, attempt: Attempt, value: JsonObject, *, final: bool) -> JsonObject:
        binding = attempt.bound()
        binding.ensure_open()
        if len(canonical_json(value).encode()) > SUBMISSION_MAX_BYTES:
            remedy = ("split it into smaller review_admit batches and finish with a smaller structured_output batch"
                      if ADMIT_TOOL in binding.host_tools
                      else "reduce optional prose or selectors so structured_output fits")
            raise HostToolRejected(f"submission exceeds {SUBMISSION_MAX_BYTES} UTF-8 bytes; {remedy}")
        has_rules = attempt.repository_rules is not None
        model = ((RuleChallengeSubmission if has_rules else ChallengeSubmission) if attempt.kind == "challenge"
                 else (RuleDiscoverySubmission if has_rules else DiscoverySubmission))
        sources = SourceResolver(self.subject, self.root, self.inputs.options(), captured=self.inputs.captured,
                                 worktree_snapshot=self.worktree_snapshot)
        batch = validate(self, attempt, model.model_validate(value, strict=False), sources)
        try:
            self._check_binding(binding)
        except SanctionedInputUnavailable as exc:
            raise HostToolFatal("Captured review input is unavailable", code="input_unavailable") from exc
        return self._install(attempt, batch, final=final)

    def _install(self, attempt: Attempt, batch: Batch, *, final: bool) -> JsonObject:
        """Install a validated batch with no await or I/O between its last checks and the state change."""
        attempt.bound().ensure_open()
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
        settled = [uid for uid, verdict in batch.verdicts.items() if verdict.verdict != "unresolved"]
        for key in [*batch.decisions, *(_key(uid, batch.verdicts[uid].revision) for uid in settled),
                    *(_key(uid, claims[uid].revision - 1) for uid in revised)]:
            self.owners.pop(key, None)
        attempt.judged.update(batch.verdicts)
        attempt.admitted_claims.extend(revised)
        self.provenance.record(attempt.origin(), attempt.attempt_id, batch.verdicts, claims, revised)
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
        self.owners = {key: owner for key, owner in self.owners.items() if owner != attempt_id}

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

    def findings(self) -> list[Claim]:
        return [claim for claim in self.claims.values() if claim.disposition == "confirmed"]

    def stopped(self, attempt_id: str) -> StopRecord | None:
        return next((entry.stop for entry in self.log
                     if isinstance(entry, AttemptRecord) and entry.attempt_id == attempt_id), None)

    def unfinished(self) -> bool:
        """Whether sealing can no longer call this review complete."""
        return bool(self.pending() or self.unfinished_target_count()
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

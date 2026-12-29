"""Post-challenge deduplication over confirmed claims from distinct challenge attempts."""
from __future__ import annotations

from heapq import nsmallest
from itertools import zip_longest
from typing import TYPE_CHECKING

from daydream.evidence.lifecycle import phase_scope
from daydream.evidence.models import DaydreamPhase
from daydream.severity import SEVERITY_RANK

if TYPE_CHECKING:
    from collections.abc import Collection, Iterator, Mapping, Sequence

    from daydream.committed_review_model import Claim
    from daydream.review_budget import BudgetLedger
    from daydream.review_engine import Review
    from daydream.system1 import DecisionOutcome, System1Client

_DEDUP_LINE_RADIUS, _DEDUP_S1_THRESHOLD, _DEDUP_S1_BUDGET_S = 2, 0.90, 0.9


def target_paths(review: Review) -> dict[str, frozenset[str]]:
    """Map each reviewed file to all original/renamed paths referenced by its targets."""
    by_file: dict[str, set[str]] = {}
    for target in review.targets.values():
        by_file.setdefault(target.file, {target.file}).update(opt.path for opt in target.source_options)
    return {file: frozenset(paths) for file, paths in by_file.items()}


def _norm_text(claim: Claim) -> str:
    return " ".join(f"{claim.payload.claim} {claim.payload.trigger} {claim.payload.consequence}".lower().split())


def _claim_sides(claim: Claim, paths: Collection[str]) -> frozenset[str]:
    on_file = frozenset(r.side for r in claim.payload.evidence_refs if r.path in paths)
    return on_file or frozenset(r.side for r in claim.payload.evidence_refs)


def _sides_compatible(left: Claim, right: Claim, paths: Collection[str]) -> bool:
    ls, rs = _claim_sides(left, paths), _claim_sides(right, paths)
    return not (ls and rs) or bool(ls & rs)


def _ranges_overlap(left: Claim, right: Claim, paths: Collection[str]) -> bool:
    if not _sides_compatible(left, right, paths):
        return False
    if left.payload.line is not None and right.payload.line is not None:
        return abs(left.payload.line - right.payload.line) <= _DEDUP_LINE_RADIUS
    left_ranges = [(r.path, r.side, r.source_range) for r in left.payload.evidence_refs
                   if r.path in paths and r.source_range is not None]
    right_ranges = [(r.path, r.side, r.source_range) for r in right.payload.evidence_refs
                    if r.path in paths and r.source_range is not None]
    return any(lp == rp and ls == rs and a.start <= b.end and b.start <= a.end
               for lp, ls, a in left_ranges for rp, rs, b in right_ranges)


def _is_text_duplicate(keeper: Claim, candidate: Claim, paths: Collection[str]) -> bool:
    return (keeper.payload.file == candidate.payload.file and keeper.payload.rule_id == candidate.payload.rule_id
            and _ranges_overlap(keeper, candidate, paths) and _norm_text(keeper) == _norm_text(candidate))


def _confirmed_attempt(claim: Claim) -> str:
    return next((v.attempt_id for v in reversed(claim.verdicts)
                 if v.revision == claim.revision and v.verdict == "confirmed"), "")


def _same_group_pairs(
    group: Sequence[Claim], paths: Collection[str], attempts: Mapping[str, set[str]],
) -> Iterator[tuple[Claim, Claim]]:
    return ((group[i], group[i + gap]) for gap in range(1, len(group)) for i in range(len(group) - gap)
            if (_sides_compatible(group[i], group[i + gap], paths)
                and not (attempts[group[i].uid] & attempts[group[i + gap].uid])))


def _cross_attempt_same_file_pairs(
    keepers: Sequence[Claim], limit: int, file_paths: Mapping[str, frozenset[str]],
    attempts: Mapping[str, set[str]],
) -> list[tuple[Claim, Claim]]:
    groups: dict[tuple[str, str | None], list[Claim]] = {}
    for claim in keepers:
        groups.setdefault((claim.payload.file, claim.payload.rule_id), []).append(claim)

    def distant(pair: tuple[Claim, Claim]) -> bool:
        file = pair[0].payload.file
        return not _ranges_overlap(pair[0], pair[1], file_paths.get(file, frozenset({file})))

    streams = [_same_group_pairs(g, file_paths.get(file, frozenset({file})), attempts)
               for (file, _), g in groups.items() if len(g) >= 2]
    interleaved = (p for slot in zip_longest(*streams) for p in slot if p is not None)
    return nsmallest(limit, interleaved, key=distant)  # Distant pairs never take a nearby pair's place under the cap.


def _uf_root(parent: dict[str, str], uid: str) -> str:
    while parent.get(uid, uid) != uid:
        parent[uid] = parent.get(parent[uid], parent[uid])
        uid = parent[uid]
    return uid


def _pair_sides_compatible(left: Claim, right: Claim, file_paths: Mapping[str, frozenset[str]]) -> bool:
    return _sides_compatible(left, right, file_paths.get(left.payload.file, frozenset({left.payload.file})))


def _dup_prob(outcome: DecisionOutcome) -> float | None:
    from daydream.system1 import usable  # noqa: PLC0415

    decided = usable(outcome)
    prob = None if decided is None else decided.noul("is_duplicate")
    return prob if prob is not None and prob >= _DEDUP_S1_THRESHOLD else None


def _apply_semantic_dedup(
    review: Review, keepers: Sequence[Claim], pairs: Sequence[tuple[Claim, Claim]],
    outcomes: Sequence[DecisionOutcome], file_paths: Mapping[str, frozenset[str]],
    attempts: Mapping[str, set[str]],
) -> None:
    by_uid, rank = {c.uid: c for c in keepers}, {c.uid: idx for idx, c in enumerate(keepers)}
    parent, probs = dict[str, str](), dict[str, float]()
    comp_attempts = {c.uid: set(attempts[c.uid]) for c in keepers}
    for (keeper, candidate), outcome in zip(pairs, outcomes, strict=True):
        if (prob := _dup_prob(outcome)) is None:
            continue
        rk, rc = _uf_root(parent, keeper.uid), _uf_root(parent, candidate.uid)
        winner, loser = (rk, rc) if rank[rk] < rank[rc] else (rc, rk)
        if (rk != rc and not (comp_attempts[winner] & comp_attempts[loser])
                and _pair_sides_compatible(by_uid[winner], by_uid[loser], file_paths)):
            parent[loser], probs[loser] = winner, max(probs.get(loser, 0.0), prob)
            comp_attempts[winner] |= comp_attempts[loser]
    for claim in keepers:
        if ((canonical := _uf_root(parent, claim.uid)) != claim.uid
                and _pair_sides_compatible(by_uid[canonical], claim, file_paths)):
            review.mark_confirmed_duplicate(
                claim.uid, duplicate_of=canonical,
                grounds=f"confirmed_set_dedup: semantic duplicate of {canonical} (p={probs[claim.uid]:.3f})")


async def _dedup_confirmed_system1(
    review: Review, ledger: BudgetLedger, client: System1Client | None, keepers: Sequence[Claim],
    file_paths: Mapping[str, frozenset[str]], attempts: Mapping[str, set[str]],
) -> None:
    """Optional sub-second System 1 semantic dedup for same-file pairs from distinct challenge attempts."""
    if client is None:
        return
    from daydream.system1_triage import MAX_DUPLICATE_PAIRS, duplicate_pair_item  # noqa: PLC0415

    if not (capped := _cross_attempt_same_file_pairs(keepers, MAX_DUPLICATE_PAIRS, file_paths, attempts)):
        return
    remaining_s = ledger.remaining_s()
    budget_s = _DEDUP_S1_BUDGET_S if remaining_s is None else min(_DEDUP_S1_BUDGET_S, remaining_s)
    if (ready := client.with_remaining_budget(budget_s)) is None:
        return
    items = [duplicate_pair_item(left, right, allowed_paths=file_paths.get(left.payload.file))
             for left, right in capped]
    async with phase_scope(DaydreamPhase.CHALLENGE, stage="system1-confirmed-dedup"):
        outcomes = await ready.evaluate_many(items, phase=DaydreamPhase.CHALLENGE, session_id=review.run_id,
                                             purpose="dedup")
    _apply_semantic_dedup(review, keepers, capped, outcomes, file_paths, attempts)


async def dedup_confirmed_claims(review: Review, ledger: BudgetLedger, *, client: System1Client | None) -> None:
    """Lightweight (<1s) deduplication over confirmed claims from distinct challenge attempts."""
    confirmed = sorted(review.findings(), key=lambda c: (SEVERITY_RANK[c.payload.severity], c.id))
    if len(confirmed) < 2:
        return
    file_paths, attempts = target_paths(review), dict[str, set[str]]()
    keepers: list[Claim] = []
    for candidate in confirmed:
        cand_tag = _confirmed_attempt(candidate)
        paths = file_paths.get(candidate.payload.file, frozenset({candidate.payload.file}))
        dup_of = next((k for k in keepers if cand_tag not in attempts[k.uid]
                       and _is_text_duplicate(k, candidate, paths)), None)
        if dup_of is not None:
            attempts[dup_of.uid].add(cand_tag)
            review.mark_confirmed_duplicate(
                candidate.uid, duplicate_of=dup_of.uid,
                grounds=f"confirmed_set_dedup: restates confirmed finding {dup_of.uid}")
        else:
            keepers.append(candidate)
            attempts[candidate.uid] = {cand_tag}
    await _dedup_confirmed_system1(review, ledger, client, keepers, file_paths, attempts)

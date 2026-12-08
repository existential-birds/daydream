"""Issue-sized work packages: compatible vetted findings merged under one identity covering every member."""

from __future__ import annotations

from typing import TYPE_CHECKING

from daydream_improve.models import Finding, digest, normalize_title

if TYPE_CHECKING:
    from collections.abc import Sequence

PACKAGE_MAX_MEMBERS = 5
PACKAGE_MAX_PATHS = 8


def _bigrams(title: str) -> set[str]:
    text = normalize_title(title)
    return {text[i:i + 2] for i in range(len(text) - 1)} if len(text) > 1 else {text} - {""}


def _compatible(left: Finding, right: Finding) -> bool:
    """Two findings form one coherent implementation unit: one reuse migration, or a corroborated similar title."""
    if left.reuse_target and right.reuse_target:
        return left.reuse_target.casefold() == right.reuse_target.casefold()
    a, b = _bigrams(left.title), _bigrams(right.title)
    similarity = len(a & b) / len(a | b) if a and b else 0.0
    corroborated = left.path == right.path or bool(set(left.maintenance_signals) & set(right.maintenance_signals))
    localities = {*left.services, left.partition} - {None}, {*right.services, right.partition} - {None}
    distinct = bool(localities[0] and localities[1] and not localities[0] & localities[1])
    if left.category == right.category and similarity >= 0.5:
        return corroborated or distinct
    return similarity >= 0.7 and corroborated


def _merge(members: list[Finding]) -> Finding:
    """One package: the strongest member's prose, conservative axes, and every member's identity."""
    lead = members[0]
    if len(members) == 1:
        return lead
    order = {"LOW": 0, "MED": 1, "HIGH": 2}
    shapes = {member.change_shape for member in members}
    shape = next(iter(shapes)) if len(shapes) == 1 else next(
        (candidate for candidate in ("additive", "unknown", "neutral") if candidate in shapes), "consolidate")
    units = sum({"S": 1, "M": 2, "L": 3}[member.effort] for member in members)
    targets = {member.reuse_target for member in members} - {None}
    locations = "\n".join(f"- `{member.path}:{member.line}` — {member.title}" for member in members)
    member_ids = sorted(identity for member in members for identity in member.member_ids)
    return lead.model_copy(update={
        "id": "p-" + digest(member_ids)[:40], "member_ids": member_ids,
        "body": f"{lead.body.rstrip()}\n\nCombined work-package locations:\n{locations}",
        "evidence": sorted({entry for member in members for entry in member.evidence}),
        "services": sorted({service for member in members for service in member.services}),
        "maintenance_signals": sorted({signal for member in members for signal in member.maintenance_signals}),
        "reuse_target": next(iter(targets)) if len(targets) == 1 else None, "change_shape": shape,
        "impact": max((member.impact for member in members), key=order.__getitem__),
        "risk": max((member.risk for member in members), key=order.__getitem__),
        "confidence": min((member.confidence for member in members), key=order.__getitem__),
        "effort": "S" if units <= 1 else "M" if units <= 3 else "L"})


def package(findings: Sequence[Finding]) -> list[Finding]:
    """Issue-sized work packages: each member is compatible with every other, never transitively bridged."""
    groups: list[list[Finding]] = []
    for finding in sorted(findings, key=lambda item: (*item.rank(), item.id)):
        target = next((group for group in groups if len(group) < PACKAGE_MAX_MEMBERS
                       and len({member.path for member in [*group, finding]}) <= PACKAGE_MAX_PATHS
                       and all(_compatible(finding, member) for member in group)), None)
        if target is None:
            groups.append([finding])
        else:
            target.append(finding)
    return [_merge(group) for group in groups]

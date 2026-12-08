"""Per-finding projection rules: profile, tier, split, share caps and posterior-evidence refusal."""

from __future__ import annotations

import hashlib
import math
from collections import Counter
from collections.abc import Callable, Mapping
from datetime import datetime
from typing import TYPE_CHECKING, Any, Literal, NoReturn, cast

from daydream_research.training.models import (
    DECISIVE_DISPOSITIONS,
    NON_DECISIVE_DISPOSITIONS,
    record_finding_id,
)

if TYPE_CHECKING:
    from collections.abc import Sequence

    from daydream_research.training.corpus_record import Split


Record = dict[str, object]
Tier = Literal["gold", "silver", "task-only"]

_SHARE_DIMENSIONS: tuple[tuple[str, Callable[[Record], Any]], ...] = (
    # The one dimension table: selection, the report, config validation, the
    # projector's limits and the CLI flags all derive their keys from it. Only
    # the public ``BuildFrozenCorpusConfig.max_<name>_share`` fields repeat the
    # names, and reading a missing field by name fails loudly.
    ("repo", lambda r: cast("dict[str, Any]", r.get("lineage") or {}).get("repo_slug")),
    ("profile", lambda r: cast("dict[str, Any]", r.get("profile") or {}).get("profile_name")),
)
SHARE_DIMENSION_NAMES: tuple[str, ...] = tuple(name for name, _getter in _SHARE_DIMENSIONS)


class GoldGateError(ValueError):
    """A decisive disposition without human/developer evidence is an error, never a silent demotion."""


_PROFILE_FIELDS = ("profile_schema_version", "profile_name", "profile_source_kind", "profile_digest")


class ShareCapRangeError(ValueError):
    """A ``max_<dimension>_share`` outside (0, 1]; ``dimension`` names the capped field."""

    def __init__(self, dimension: str, share: float) -> None:
        super().__init__(f"max_{dimension}_share must be in (0.0, 1.0], got {share}")
        self.dimension = dimension


def extract_profile(manifest_or_record: Mapping[str, Any]) -> dict[str, Any]:
    """Carry native profile fields, using None when absent."""
    profile: dict[str, Any] = {field: manifest_or_record.get(field) for field in _PROFILE_FIELDS}
    nested = manifest_or_record.get("profile")
    if isinstance(nested, Mapping):
        profile.update({name: nested.get(name) for name in _PROFILE_FIELDS if name in nested})
    effective = manifest_or_record.get("effective_configuration")
    native = effective.get("profile") if isinstance(effective, Mapping) else None
    if isinstance(native, Mapping) and not any(profile.values()):
        profile = {f"profile_{name}": native.get(name) for name in ("schema_version", "name", "source_kind", "digest")}
    return profile


def classify_tier(resolution: Mapping[str, object]) -> Tier:
    """Nondecisive findings are task-only and go to adjudication.

    Decisive findings require a nonempty evidence list or raise GoldGateError. Evidence after as_of
    is retained as silver; eligible decisive findings are gold.
    """
    if not isinstance(resolution, Mapping):
        raise TypeError(f"resolution must be a mapping, got {type(resolution).__name__}")
    disposition = resolution.get("disposition")
    if not isinstance(disposition, str):
        raise TypeError(f"disposition must be a string, got {type(disposition).__name__}")
    if disposition in NON_DECISIVE_DISPOSITIONS:
        return "task-only"
    if disposition not in DECISIVE_DISPOSITIONS:
        raise TypeError(f"unknown disposition {disposition!r}")
    evidence = resolution.get("evidence")
    if not isinstance(evidence, list):
        raise TypeError(f"evidence must be a list, got {type(evidence).__name__}")
    if not evidence:
        raise GoldGateError(
            f"decisive disposition {disposition!r} for fingerprint {resolution.get('fingerprint')!r} has empty "
            "evidence; gold requires human/developer reply evidence"
        )
    return "silver" if resolution.get("evidence_after_as_of") is True else "gold"


def assign_split(record_id: str, *, holdout_rate: float, val_rate: float, salt: str) -> Split:
    """Map sha256(salt <US> record_id) uniformly to [0, 1), partitioned at holdout_rate and holdout_rate + val_rate."""
    digest = hashlib.sha256(f"{salt}\x1f{record_id}".encode()).digest()
    u = int.from_bytes(digest[:32], "big") / 2**256
    if u < holdout_rate:
        return "holdout"
    if u < holdout_rate + val_rate:
        return "validation"
    return "train"


def first_segment_trajectory(trajectory: Mapping[str, Any]) -> str:
    """Return the first fork's trajectory id in registration order, or the root id without forks.

    Segmentation must be a total order, so a duplicate fork trajectory_id raises ValueError naming it.
    """
    summaries = (trajectory.get("extra") or {}).get("subtrajectories") or []
    refs = [
        str(summary.get("trajectory_id", ""))
        for summary in summaries
        if "invocation_id" not in summary and summary.get("trajectory_id") != trajectory.get("trajectory_id")
    ]
    for index, trajectory_id in enumerate(refs):
        if trajectory_id in refs[:index]:
            descriptor = trajectory_id.partition(":")[2] or trajectory_id
            raise ValueError(
                f"duplicate segmentation key (descriptor={descriptor!r}): {trajectory_id!r} "
                "— segmentation must be a total order"
            )
    return refs[0] if refs else str(trajectory.get("trajectory_id", ""))


def _retain_group_limits(
    records: list[Record],
    key: Callable[[Record], Any],
    limits: Mapping[Any, int],
) -> tuple[list[Record], dict[Any, int]]:
    """Keep the first records within each configured group limit, counting drops."""
    kept: list[Record] = []
    taken: Counter[Any] = Counter()
    excluded: Counter[Any] = Counter()
    for record in records:
        group = key(record)
        limit = limits.get(group)
        if limit is not None and taken[group] >= limit:
            excluded[group] += 1
        else:
            kept.append(record)
            taken[group] += 1
    return kept, dict(excluded)


def _max_keep_count(total: int, limit: float) -> int:
    """Largest ``allowed`` with ``allowed / total <= limit`` (float-safety
    guards around the floor; the same arithmetic runs on every pass, so the
    result is deterministic and order-invariant)."""
    allowed = math.floor(limit * total)
    while (allowed + 1) / total <= limit:
        allowed += 1
    while allowed > 0 and allowed / total > limit:
        allowed -= 1
    return allowed


def _refuse_emptying_value(limit: float, dimension: str, population: int, value: object) -> NoReturn:
    raise ValueError(
        f"max_{dimension}_share={limit} for {dimension}={value!r} would reduce the total population "
        f"to zero (population {population}) — fail-closed"
    )


def _over_limit_keep_counts(
    population: list[Record],
    dimension: str,
    getter: Callable[[Record], Any],
    limit: float,
) -> dict[Any, int]:
    """Largest keep-count for every value whose share exceeds ``limit``.

    Trimming a sole remaining value would empty the population, so fail closed
    (never emit a lone value above its cap)."""
    total = len(population)
    over: dict[Any, int] = {}
    for value, count in Counter(map(getter, population)).items():
        if count / total > limit:
            allowed = _max_keep_count(total, limit)
            if allowed == 0 and count == total:
                _refuse_emptying_value(limit, dimension, total, value)
            over[value] = allowed
    return over


def _trim_dimension(
    population: list[Record],
    dimension: str,
    getter: Callable[[Record], Any],
    limit: float,
    exclusions: dict[str, int],
) -> list[Record]:
    """Trim one dimension until none of its values exceeds ``limit``, counting exclusions by value."""
    while over := _over_limit_keep_counts(population, dimension, getter, limit):
        kept, dropped = _retain_group_limits(population, getter, over)
        for value, count in dropped.items():
            key = f"{dimension}:{str(value) if value is not None else '(none)'}"
            exclusions[key] = exclusions.get(key, 0) + count
        if not kept:
            raise ValueError(
                f"max_{dimension}_share={limit} would reduce the total population to zero across "
                f"{dimension} values {sorted(str(v) for v in over)} — fail-closed"
            )
        population = kept
    return population


def apply_share_caps(
    records: list[Record],
    limits: Mapping[str, float | None],
) -> tuple[list[Record], dict[str, int]]:
    """Keep lowest record ids until all configured output shares satisfy their caps.

    Apply repo, then profile, repeating the sequence to a fixed point:
    correlated dimensions can make an earlier cap exceed its limit again.
    None values form their own (none) bucket. Count each exclusion by dimension
    and value. An initially empty corpus stays empty, but trimming a nonempty
    population to zero raises ValueError. Input order never affects selection."""
    dimensions = [
        (name, getter, limit) for name, getter in _SHARE_DIMENSIONS if (limit := limits.get(name)) is not None
    ]
    exclusions: dict[str, int] = {}
    population = sorted(records, key=lambda r: str(r["record_id"]))
    if not population:
        # Empty population (no decisive findings): configured caps exclude
        # nothing — a previously completing zero-record build stays completing.
        return population, exclusions
    for dimension, getter, limit in dimensions:
        # Entry check for every dimension: earlier trims would otherwise make a different dimension refuse,
        # or report a smaller population.
        entry_values = set(map(getter, population))
        if len(entry_values) == 1 and _max_keep_count(len(population), limit) == 0:
            _refuse_emptying_value(limit, dimension, len(population), next(iter(entry_values)))
    previous_size = -1
    while len(population) != previous_size:
        previous_size = len(population)
        for dimension, getter, limit in dimensions:
            population = _trim_dimension(population, dimension, getter, limit, exclusions)
    return population, exclusions


def share_caps_report(
    records: list[Record],
    exclusions: dict[str, int],
    limits: Mapping[str, float | None],
) -> dict[str, Any]:
    """Report configured limits, final group counts/shares, and exclusions.

    Summary and lineage share this block and the selection dimension vocabulary."""
    total = len(records)
    applied = {
        name: {
            str(value) if value is not None else "(none)": {"count": count, "share": (count / total) if total else 0.0}
            for value, count in sorted(
                Counter(map(getter, records)).items(), key=lambda kv: (kv[0] is None, str(kv[0]))
            )
        }
        for name, getter in _SHARE_DIMENSIONS
    }
    return {
        "version": 2,
        "configured": {name: limits.get(name) for name in SHARE_DIMENSION_NAMES if limits.get(name) is not None},
        "applied": applied,
        "exclusions": dict(sorted(exclusions.items())),
    }


def _project_resolution(session: Mapping[str, object], index: int, resolution: object) -> tuple[Record, Record | None]:
    """Project one resolution into its record and, for a task-only tier, its adjudication entry."""
    session_id = session["session_id"]
    if not isinstance(resolution, Mapping):
        raise ValueError(
            f"project_findings: session {session_id!r} resolutions[{index}] "
            f"is not a mapping (got {type(resolution).__name__})"
        )
    fingerprint = resolution.get("fingerprint")
    if not fingerprint:
        raise ValueError(
            f"project_findings: session {session_id!r} resolutions[{index}] missing required key 'fingerprint'"
        )
    tier = classify_tier(resolution)
    if tier == "gold" and resolution.get("gold_eligible") is False:
        tier = "silver"
    item_uid = resolution.get("item_uid")
    if not isinstance(item_uid, str) or not item_uid:
        raise ValueError(f"project_findings: session {session_id!r} resolution missing host item_uid")
    disposition = resolution.get("disposition")
    evidence = list(resolution.get("evidence") or [])
    retained = {"reply_captures": resolution.get("reply_captures", []), "correction": resolution.get("correction")}
    record = {
        "record_id": record_finding_id(
            str(session_id), str(session["trajectory_id"]), str(session["segment_id"]), item_uid
        ),
        "record_type": "outcome-finding",
        "session_id": session_id,
        "trajectory_id": session["trajectory_id"],
        "task_segment": session["segment_id"],
        "finding_fingerprint": fingerprint,
        "tier": tier,
        "disposition": disposition,
        "outcome_label": disposition if tier == "gold" else None,
        "evidence": evidence,
        **retained,
        "profile": extract_profile(resolution),
        "item_uid": item_uid,
    }
    if tier != "task-only":
        return record, None
    return record, {
        "fingerprint": fingerprint,
        "item_uid": item_uid,
        "disposition": disposition,
        "evidence": evidence,
        **retained,
        "exclusion_reason": (
            f"non-decisive disposition {disposition!r} — missing decisive "
            "human verdict (evidence carried for the adjudication pass)"
        ),
    }


def project_findings(session: Mapping[str, object]) -> tuple[list[Record], list[Record]]:
    """Project one segmented session's per-finding resolutions into records.

    Returns ``(records, adjudication_entries)``. Raises ``ValueError`` naming the
    session and the offending key on a malformed resolution.
    """
    # A run without findings projects to nothing; only an absent resolutions key is malformed.
    for name in ("session_id", "trajectory_id", "segment_id", "resolutions"):
        if session.get(name) is None if name == "resolutions" else not session.get(name):
            raise ValueError(f"project_findings: session missing required key {name!r}")
    resolutions = session["resolutions"]
    if not isinstance(resolutions, list):
        raise ValueError(
            f"project_findings: session {session['session_id']!r} key 'resolutions' "
            f"must be a list, got {type(resolutions).__name__}"
        )
    projected = [_project_resolution(session, index, resolution) for index, resolution in enumerate(resolutions)]
    return [record for record, _ in projected], [entry for _, entry in projected if entry is not None]


def refuse_posterior_evidence(
    session_id: str,
    fingerprint: str,
    evidence: Sequence[object],
    as_of: str | None,
) -> None:
    """Refuse evidence whose valid_at is later than the as_of pin.

    The snapshot already filters observed_at. Compare parsed datetimes so offsets,
    Z/+00:00 spelling and subsecond precision cannot reorder evidence. Equality
    is in-time; a missing pin or valid_at applies no exclusion."""
    if as_of is None:
        return
    for item in evidence:
        valid_at = item.get("valid_at") if isinstance(item, Mapping) else None
        if valid_at is not None and datetime.fromisoformat(str(valid_at)) > datetime.fromisoformat(as_of):
            raise ValueError(f"session {session_id!r} finding {fingerprint!r}: refusing posterior outcome evidence")

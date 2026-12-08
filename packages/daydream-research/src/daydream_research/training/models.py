"""Shared training vocabulary: version axes, dispositions, record identity and C5 exclusions.

Import only core and store modules here so projection, harvest and adjudication can
share these values without adjudication's import chain.
"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any, Final

from daydream_research.observation import reply_evidence_digest

# Reply-labeling and evidence-digest version axes evolve independently.
RUBRIC_SCHEMA_VERSION = "980-rubric-r2"
LABELER_POLICY_VERSION = "980-policy-r1"
REPLY_CLASSIFIER_VERSION = "980-classifier-r1"
ADJUDICATION_LABELER_VERSION = "984-adjudicate-r1"
HUMAN_LABELER_VERSION = "1055-human-r1"
ANNOTATION_SNAPSHOT_SCHEMA_VERSION = "1055-snapshot-r2"

NON_DECISIVE_DISPOSITIONS: Final[frozenset[str]] = frozenset({"ambiguous", "unanswered", "missing"})
DECISIVE_DISPOSITIONS: Final[frozenset[str]] = frozenset({"accepted", "rejected"})

# Resolve relative to this module for installed use. Re-read on every call to avoid
# stale state; do not add a process cache.
EXCLUSION_PATH = Path(__file__).parent / "schema" / "exclusion.txt"


def is_decisive(disposition: str) -> bool:
    """Return True when ``disposition`` is a decisive outcome (accepted/rejected)."""
    return disposition in DECISIVE_DISPOSITIONS


def record_finding_id(run_id: str, trajectory_id: str, segment_id: str, item_uid: str) -> str:
    """Versioned record identity preserves host findings independently of fingerprints."""
    components: tuple[tuple[str, object], ...] = (
        ("run_id", run_id),
        ("trajectory_id", trajectory_id),
        ("segment_id", segment_id),
        ("item_uid", item_uid),
    )
    for name, value in components:
        if not isinstance(value, str) or not value:
            raise ValueError(f"record_finding_id: missing required component {name!r}")
    payload = json.dumps(["record-snapshot-v1", run_id, trajectory_id, segment_id, item_uid], separators=(",", ":"))
    return hashlib.sha256(payload.encode()).hexdigest()


def normalize_repo_slug(raw: str) -> str:
    """Canonicalize producer URLs, .git suffixes, and whitespace to owner/repo.

    Return an empty string for invalid shapes so spelling cannot bypass benchmark isolation.
    """
    slug = raw.strip()
    if "://" in slug:
        remainder = slug.split("://", 1)[1]
        slug = remainder.split("/", 1)[1] if "/" in remainder else ""
    elif "@" in slug and ":" in slug:
        # SCP spelling 'git@host:owner/repo(.git)' has no scheme. Strip the
        # user@host prefix so the remainder reduces to 'owner/repo' below.
        userhost, __, scp_path = slug.rpartition(":")
        slug = scp_path if "@" in userhost else ""
    if slug.casefold().endswith(".git"):
        slug = slug[: -len(".git")]
    owner, sep, repo = slug.strip().partition("/")
    if not sep or not owner.strip() or not repo.strip() or "/" in repo:
        return ""
    return f"{owner.strip()}/{repo.strip()}"


def load_exclusion_list() -> frozenset[str]:
    """Load the always-enforced C5 ``owner/repo`` exclusions, skipping blanks and ``#`` comments.

    These slugs never appear in the exported training corpus, regardless of CLI flags.
    """
    with EXCLUSION_PATH.open("r", encoding="utf-8") as fh:
        return frozenset(line for raw in fh if (line := raw.strip()) and not line.startswith("#"))


def thaw_json(value: Any) -> Any:  # noqa: ANN401 - any JSON value
    """Copy immutable JSON containers back to ordinary dictionaries and lists."""
    if isinstance(value, Mapping):
        return {key: thaw_json(child) for key, child in value.items()}
    if isinstance(value, (list, tuple)):
        return [thaw_json(child) for child in value]
    return value


def record_evidence_digest(per_finding_evidence_lists: Sequence[Sequence[Mapping[str, Any]]]) -> str | None:
    """Use the shared reply-evidence digest over flattened session evidence.

    No replies yields None, retaining the distinct digest-less dedup identity.
    """
    evidence = [thaw_json(entry) for per_finding in per_finding_evidence_lists for entry in per_finding]
    return reply_evidence_digest(evidence) if evidence else None

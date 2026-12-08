"""Versioned trusted identity for offline exact and synthetic committed reviews.

This host-only envelope is evidence, never publication authority or model policy.
The local revision and source references always identify the materialized objects.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from typing import Annotated, Literal, TypedDict, cast

from pydantic import ConfigDict, Field, TypeAdapter, ValidationError, with_config

from daydream.json_utils import canonical_json

# Captured author text is bounded before any of it reaches a model assignment: a pull request's title and
# body by GitHub's own limits in characters, so every pull request GitHub accepts parses, and other
# captured context by UTF-8 bytes.
HISTORICAL_CONTEXT_MAX_BYTES = 65536
_STRICT = ConfigDict(extra="forbid", strict=True)
_Sha = Annotated[str, Field(pattern=r"^(?:[0-9a-f]{40}|[0-9a-f]{64})$")]
_Digest = Annotated[str, Field(pattern=r"^[0-9a-f]{64}$")]


@with_config(_STRICT)
class Provenance(TypedDict):
    repository: Annotated[str, Field(pattern=r"^[A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+$", max_length=256)]
    pr_number: Annotated[int, Field(ge=1)]
    head_sha: _Sha
    requested_base_sha: _Sha
    comparison_base_sha: _Sha
    title: Annotated[str, Field(max_length=256)]
    body: Annotated[str, Field(max_length=65536)]
    context: Annotated[str, Field(max_length=HISTORICAL_CONTEXT_MAX_BYTES)]


@with_config(_STRICT)
class Materialization(TypedDict):
    kind: Literal["exact", "synthetic"]
    head_sha: _Sha
    requested_base_sha: _Sha
    comparison_base_sha: _Sha
    head_tree_sha: _Sha
    comparison_tree_sha: _Sha
    review_diff_key: _Digest
    bundle_sha256: _Digest | None


@with_config(_STRICT)
class ImmutableInput(TypedDict):
    schema_version: Annotated[int, Field(ge=1, le=1)]
    provenance: Provenance
    materialization: Materialization


_ADAPTER = TypeAdapter(ImmutableInput)


def _identity(side: Provenance | Materialization) -> tuple[str, str, str]:
    return side["head_sha"], side["requested_base_sha"], side["comparison_base_sha"]


def validate_immutable_input(value: object) -> ImmutableInput:
    """Reject unknown fields/versions and contradictory original/local identities."""
    try:
        valid = _ADAPTER.validate_python(value)
    except ValidationError as exc:
        location = "".join(f"[{part}]" if isinstance(part, int) else f".{part}" for part in exc.errors()[0]["loc"])
        raise ValueError(f"invalid immutable review input at ${location}") from None
    original, local = valid["provenance"], valid["materialization"]
    if any(part in {".", ".."} for part in original["repository"].split("/")):
        raise ValueError("immutable repository identity is malformed")
    # Strict strings already refuse text that is not well-formed Unicode; only context has a byte bound.
    if len(original["context"].encode()) > HISTORICAL_CONTEXT_MAX_BYTES:
        raise ValueError("immutable historical context exceeds its UTF-8 bound")
    if local["kind"] == "exact" and _identity(original) != _identity(local):
        raise ValueError("exact immutable objects differ from captured original identity")
    if local["kind"] == "synthetic" and (
        local["requested_base_sha"] != local["comparison_base_sha"] or local["bundle_sha256"] is None
    ):
        raise ValueError("synthetic immutable input requires a two-commit base and frozen bundle evidence")
    return valid


@dataclass(frozen=True, init=False)
class ImmutableReviewInput:
    """Freeze a validated envelope as canonical bytes, returning independent copies."""

    json_text: str

    def __init__(self, value: object) -> None:
        object.__setattr__(self, "json_text", canonical_json(validate_immutable_input(value)))

    def to_dict(self) -> ImmutableInput:
        return cast("ImmutableInput", json.loads(self.json_text))

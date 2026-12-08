"""Shared default-profile strategy lookup for prompt tests."""

from __future__ import annotations

from daydream.review_profile import build_default_profile
from daydream.review_publish.models import PRInfo


def sample_pr() -> PRInfo:
    """The canonical test PRInfo used across submission/review/severity tests."""
    return PRInfo(number=42, head_sha="head123", base_sha="base456", base_ref="main", head_ref="feature", owner="acme",
        repo="widgets", url="https://github.com/acme/widgets/pull/42",
    )


def default_strategy(stage: str) -> str:
    return build_default_profile().strategies[stage].content

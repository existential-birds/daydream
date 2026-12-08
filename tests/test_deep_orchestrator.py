"""Shared deep-orchestrator helpers: profiles with pipeline overrides and a pinned findings PR."""

from __future__ import annotations

import json
from typing import TYPE_CHECKING

from daydream.review_profile import ResolvedProfile, build_default_profile, parse_profile
from daydream.review_publish.models import PRInfo
from tests.harness.git_helpers import git
from tests.harness.stub_backend import install_stub_backend, silence

if TYPE_CHECKING:
    from pathlib import Path

    import pytest

_silence = silence
_install_stub_backend = install_stub_backend
PR_SENTINEL = "DELIBERATE_RATIO_PASS_THROUGH_IS_INTENTIONAL"


def _profile_with_pipeline(**overrides: object) -> ResolvedProfile:
    pipeline = "\n".join(f"{key} = {json.dumps(value)}" for key, value in overrides.items())
    parsed = parse_profile(f"[pipeline]\n{pipeline}")
    return ResolvedProfile(build_default_profile().model_copy(update={"pipeline": parsed.pipeline}), "test")


def _pin_findings_pr(monkeypatch: pytest.MonkeyPatch, target: Path) -> PRInfo:
    base = git(target, "rev-parse", "main")
    pr = PRInfo(number=7, head_sha=git(target, "rev-parse", "HEAD"), base_sha=base, base_ref="main",
                head_ref="feature", owner="o", repo="r", url="https://example.invalid/pr/7", pr_base_sha=base)
    monkeypatch.setattr("daydream.review_publish.placement.find_pr_by_number", lambda _target_dir, _n, **_kwargs: pr)
    return pr

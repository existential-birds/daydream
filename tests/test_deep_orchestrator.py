from __future__ import annotations

from typing import TYPE_CHECKING

from daydream.review_publish.models import PRInfo
from tests.harness.git_helpers import git
from tests.harness.review_helpers import profile_with_pipeline as _profile_with_pipeline
from tests.harness.stub_backend import install_stub_backend, silence

if TYPE_CHECKING:
    from pathlib import Path

    import pytest

__all__ = ["_profile_with_pipeline"]
_silence = silence
_install_stub_backend = install_stub_backend
PR_SENTINEL = "DELIBERATE_RATIO_PASS_THROUGH_IS_INTENTIONAL"


def _pin_findings_pr(monkeypatch: pytest.MonkeyPatch, target: Path) -> PRInfo:
    base = git(target, "rev-parse", "main")
    pr = PRInfo(number=7, head_sha=git(target, "rev-parse", "HEAD"), base_sha=base, base_ref="main",
                head_ref="feature", owner="o", repo="r", url="https://example.invalid/pr/7", pr_base_sha=base)
    monkeypatch.setattr("daydream.review_publish.placement.find_pr_by_number", lambda _target_dir, _n, **_kwargs: pr)
    return pr

"""Pin cache endpoint isolation, response TTL, versioned completion markers, and marker aging."""

from __future__ import annotations

import json
import os
from datetime import UTC, datetime
from types import SimpleNamespace
from typing import TYPE_CHECKING

from daydream_research.training import backfill_cache, models
from daydream_research.training.backfill_cache import CACHE_TTL_SECONDS, BackfillCache, GHApiFn

if TYPE_CHECKING:
    from pathlib import Path

    import pytest

_FROZEN_EPOCH = 1_760_000_000.0
_FROZEN_ISO = datetime.fromtimestamp(_FROZEN_EPOCH, UTC).strftime("%Y-%m-%dT%H:%M:%SZ")


def _counting_gh(calls: list[tuple[str, str]]) -> GHApiFn:
    def real_gh(repo: str, endpoint: str, **_kwargs: object) -> dict[str, object]:
        calls.append((repo, endpoint))
        return {"merged": True, "n": len(calls)}

    return real_gh


def test_cache_refetches_stale_response(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """A real response cache separates endpoints, reuses fresh bytes and refetches stale evidence."""
    monkeypatch.setattr(backfill_cache, "time", SimpleNamespace(time=lambda: _FROZEN_EPOCH))
    calls: list[tuple[str, str]] = []
    cache = BackfillCache(cache_dir=tmp_path, inner=_counting_gh(calls))
    first = cache("org/repo", "repos/org/repo/pulls/42")
    path = next(tmp_path.glob("*.json"))
    os.utime(path, (_FROZEN_EPOCH, _FROZEN_EPOCH))
    assert first == cache("org/repo", "repos/org/repo/pulls/42") == {"merged": True, "n": 1}
    assert calls == [("org/repo", "repos/org/repo/pulls/42")]
    assert cache("org/repo", "pulls/43") == {"merged": True, "n": 2}
    relative_path = next(candidate for candidate in tmp_path.glob("*.json") if candidate != path)
    assert relative_path.name.startswith("org__repo__pulls__43__")
    assert len(list(tmp_path.glob("*.json"))) == 2
    old = _FROZEN_EPOCH - CACHE_TTL_SECONDS - 60
    os.utime(path, (old, old))
    assert cache("org/repo", "repos/org/repo/pulls/42") == {"merged": True, "n": 3}
    assert calls == [("org/repo", "repos/org/repo/pulls/42"), ("org/repo", "pulls/43"),
                     ("org/repo", "repos/org/repo/pulls/42")]


def test_completed_sessions_resume(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """One progress population admits only fresh current-policy records, then appends new completions."""
    monkeypatch.setattr(backfill_cache, "time", SimpleNamespace(time=lambda: _FROZEN_EPOCH))
    monkeypatch.setattr(backfill_cache, "now_iso_utc", lambda: _FROZEN_ISO)
    current = models.LABELER_POLICY_VERSION
    now = _FROZEN_ISO
    stale = datetime.fromtimestamp(_FROZEN_EPOCH - CACHE_TTL_SECONDS - 60, UTC).strftime("%Y-%m-%dT%H:%M:%SZ")
    path = tmp_path / "progress.jsonl"
    path.write_text(json.dumps({"session_id": "s1", "labeler_policy_version": current, "completed_at": now}) + "\n"
        + json.dumps({"session_id": "s-legacy", "completed_at": now}) + "\n"
        + json.dumps({"session_id": "s-old", "labeler_policy_version": "980-policy-r0", "completed_at": now}) + "\n"
        + json.dumps({"session_id": "s-stale", "labeler_policy_version": current, "completed_at": stale}) + "\n")
    cache = BackfillCache(cache_dir=tmp_path, inner=lambda _r, _e, **_kw: {})
    assert cache.completed_sessions() == {"s1"}
    cache.mark_session_done("session-abc")
    cache.mark_session_done("session-xyz")
    rows = [json.loads(line) for line in path.read_text().splitlines()]
    assert len(rows) == 6
    assert [row["session_id"] for row in rows[-2:]] == ["session-abc", "session-xyz"]
    assert all(set(row) == {"session_id", "labeler_policy_version", "completed_at"}
               and row["labeler_policy_version"] == current for row in rows[-2:])
    assert cache.completed_sessions() == {"s1", "session-abc", "session-xyz"}

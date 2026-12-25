"""Host SQL lock analysis: transaction grouping and hazards, and the verified context a review dispatch carries."""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, cast

import pytest

from daydream.committed_review import CommittedReviewRequest, run_committed_review
from daydream.committed_review_model import FileTarget
from daydream.hooks import Hooks
from daydream.review_precompiled import PRECOMPILED_CONTEXT_LABEL
from daydream.review_sql_locks import migration_lock_context
from daydream.run_context import InteractionPolicy, RunContext, bind_run_context
from tests.harness.git_helpers import git, seed_feature_branch
from tests.harness.review_agent import Reviewer, install

if TYPE_CHECKING:
    from collections.abc import Sequence
    from pathlib import Path

    from daydream.review_stage_inputs import SourceResolver

# The #2137 migration: heavy locks on two tables, a backfill under the first, golang-migrate's one transaction.
_MIGRATION = """-- Backfill x on both tables.
SET LOCAL lock_timeout = '5s';
ALTER TABLE hot_a ADD COLUMN IF NOT EXISTS x TEXT;
ALTER TABLE hot_a DISABLE TRIGGER touch_updated_at;
UPDATE hot_a SET x = s.v
  FROM (SELECT id, substring(body FROM 'a;b') AS v FROM child_of_a) s WHERE s.id = hot_a.id;
ALTER TABLE hot_a ENABLE TRIGGER touch_updated_at;
ALTER TABLE hot_b ADD COLUMN IF NOT EXISTS x TEXT;
UPDATE hot_b SET x = hot_a.x FROM hot_a WHERE hot_b.a_id = hot_a.id;
"""
_FLUSH = """package store

const flushCounters = `
WITH drained AS (
  DELETE FROM pending WHERE EXISTS (SELECT 1 FROM hot_b WHERE hot_b.id = pending.b_id)
  RETURNING b_id
), pruned AS (
  SELECT id FROM hot_a WHERE stale
)
UPDATE hot_b SET n = n + 1 FROM drained WHERE hot_b.id = drained.b_id`
"""


@dataclass(frozen=True)
class _Migration:
    """A resolver over one changed migration file and no other repository SQL."""

    text: str

    def read_utf8(self, _side: str, _path: str) -> str:
        return self.text

    def files_with_all(self, _side: str, _words: Sequence[str]) -> list[str]:
        return []


@pytest.mark.parametrize(("sql", "notes"), [
    # Each statement commits alone, so no transaction holds two heavy locks.
    ("-- +goose NO TRANSACTION\nALTER TABLE a ADD c int;\nALTER TABLE b ADD c int;\n", []),
    # Explicit COMMIT splits the file; weak ALTER actions, plain inserts and a down section never count.
    ("BEGIN;\nALTER TABLE a ADD c int;\nCOMMIT;\nALTER TABLE b VALIDATE CONSTRAINT k;\nUPDATE b SET c = 1;\n"
     "INSERT INTO a VALUES (1);\n-- +goose Down\nALTER TABLE b DROP c;\n", []),
    ("LOCK TABLE a, b IN SHARE MODE;\nUPDATE a SET c = 1;\n", []),
    ("LOCK a;\nTRUNCATE b;\nWITH s AS (SELECT 1) DELETE FROM c USING s;\n", [
        "- ACCESS EXCLUSIVE on a (line 1), b (line 2): one transaction holds 2 heavy locks until it commits.",
        "- line 3 rewrites rows of c while ACCESS EXCLUSIVE is held on a (line 1), b (line 2): every read and write "
        "of those tables waits for the whole backfill.",
    ]),
])
def test_migration_transactions_and_lock_hazards(sql: str, notes: list[str]) -> None:
    target = FileTarget(target_id="m.sql", file="m.sql", source_options=[])
    blocks = migration_lock_context([target], cast("SourceResolver", _Migration(sql)))
    assert [line for block in blocks for line in block.body.splitlines() if line.startswith("- ")] == notes


async def test_review_dispatch_carries_migration_lock_diagnostic_and_reversed_sql(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The migration's reviewer sees each hazard and the code SQL that takes the tables in reverse (#2137)."""
    repo = tmp_path / "service"
    base = {"store/flush.go": _FLUSH, "migrations/0001_init.up.sql": "CREATE TABLE hot_a (id int);\n"}
    seed_feature_branch(repo, base=base, feature={**base, "migrations/0002_x.up.sql": _MIGRATION})
    reviewer = Reviewer(claimed=lambda _file: False)
    install(monkeypatch, reviewer)
    default_result = await run_committed_review(CommittedReviewRequest(repo, git(repo, "rev-parse", "main")))
    (default_prompt,) = [call["prompt"] for call in reviewer.calls if call["kind"] == "discovery"]
    default_settings = cast("dict[str, object]", default_result.to_dict()["settings"])
    assert "host_analyzer_diagnostics" not in default_settings
    assert PRECOMPILED_CONTEXT_LABEL not in default_prompt
    reviewer.calls.clear()
    with bind_run_context(RunContext(
        InteractionPolicy(interactive=False),
        hooks=Hooks(precompiled_analyzers=(migration_lock_context,)),
    )):
        result = await run_committed_review(CommittedReviewRequest(repo, git(repo, "rev-parse", "main")))
    (prompt,) = [call["prompt"] for call in reviewer.calls if call["kind"] == "discovery"]
    settings = cast("dict[str, object]", result.to_dict()["settings"])
    assert (settings["host_analyzer_diagnostics"], PRECOMPILED_CONTEXT_LABEL in prompt) == (1, True)
    for expected in ("lines 2-9 run as one transaction",
                     "ACCESS EXCLUSIVE on hot_a (line 3), hot_b (line 8)",
                     "line 5 rewrites rows of hot_a while ACCESS EXCLUSIVE is held on hot_a since line 3",
                     "store/flush.go:5-8 reaches hot_b before hot_a",
                     "SELECT id FROM hot_a WHERE stale"):
        assert expected in prompt

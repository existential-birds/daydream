from types import SimpleNamespace
from typing import TYPE_CHECKING, cast

import pytest

from daydream.committed_review import CommittedReviewRequest, run_committed_review
from daydream.committed_review_model import FileTarget
from daydream.review_precompiled import PRECOMPILED_CONTEXT_LABEL
from daydream.review_sql_locks import migration_lock_context
from tests.harness.git_helpers import git, seed_feature_branch
from tests.harness.review_agent import Reviewer, install

if TYPE_CHECKING:
    from pathlib import Path

    from daydream.review_stage_inputs import SourceResolver

_MIGRATION = (
    "-- Backfill x on both tables.\nSET LOCAL lock_timeout = '5s';\n"
    "ALTER TABLE hot_a ADD COLUMN IF NOT EXISTS x TEXT;\nALTER TABLE hot_a DISABLE TRIGGER touch_updated_at;\n"
    "UPDATE hot_a SET x = s.v\n"
    "  FROM (SELECT id, substring(body FROM 'a;b') AS v FROM child_of_a) s WHERE s.id = hot_a.id;\n"
    "ALTER TABLE hot_a ENABLE TRIGGER touch_updated_at;\nALTER TABLE hot_b ADD COLUMN IF NOT EXISTS x TEXT;\n"
    "UPDATE hot_b SET x = hot_a.x FROM hot_a WHERE hot_b.a_id = hot_a.id;\n"
)
_FLUSH = (
    "package store\n\nconst flushCounters = `\nWITH drained AS (\n"
    "  DELETE FROM pending WHERE EXISTS (SELECT 1 FROM hot_b WHERE hot_b.id = pending.b_id)\n  RETURNING b_id\n"
    "), pruned AS (\n  SELECT id FROM hot_a WHERE stale\n)\n"
    "UPDATE hot_b SET n = n + 1 FROM drained WHERE hot_b.id = drained.b_id`\n"
)


@pytest.mark.parametrize(("sql", "notes"), [
    ("-- +goose NO TRANSACTION\nALTER TABLE a ADD c int;\nALTER TABLE b ADD c int;\n", []),
    ("BEGIN;\nALTER TABLE a ADD c int;\nCOMMIT;\nALTER TABLE b VALIDATE CONSTRAINT k;\nUPDATE b SET c = 1;\n"
     "INSERT INTO a VALUES (1);\n-- +goose Down\nALTER TABLE b DROP c;\n", []),
    ("LOCK TABLE a, b IN SHARE MODE;\nUPDATE a SET c = 1;\n", []),
    ("LOCK a;\nTRUNCATE b;\nWITH s AS (SELECT 1) DELETE FROM c USING s;\n", [
        "- ACCESS EXCLUSIVE on a (line 1), b (line 2): one transaction holds 2 heavy locks until it commits.",
        "- line 3 rewrites rows of c while ACCESS EXCLUSIVE is held on a (line 1), b (line 2): every read and write "
        "of those tables waits for the whole backfill."]),
])
def test_migration_transactions_and_lock_hazards(sql: str, notes: list[str]) -> None:
    target = FileTarget(target_id="m.sql", file="m.sql", source_options=[])
    resolver = cast("SourceResolver", SimpleNamespace(read_utf8=lambda _s, _p: sql, files_with_all=lambda _s, _w: []))
    blocks = migration_lock_context([target], resolver)
    assert [line for block in blocks for line in block.body.splitlines() if line.startswith("- ")] == notes


async def test_review_dispatch_carries_migration_lock_diagnostic_and_reversed_sql(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    repo = tmp_path / "service"
    base = {"store/flush.go": _FLUSH, "migrations/0001_init.up.sql": "CREATE TABLE hot_a (id int);\n"}
    seed_feature_branch(repo, base=base, feature={**base, "migrations/0002_x.up.sql": _MIGRATION})
    reviewer = Reviewer(claimed=lambda _file: False)
    install(monkeypatch, reviewer)
    result = await run_committed_review(CommittedReviewRequest(repo, git(repo, "rev-parse", "main")))
    (prompt,) = [call["prompt"] for call in reviewer.calls if call["kind"] == "discovery"]
    settings = cast("dict[str, object]", result.to_dict()["settings"])
    assert (settings["migration_lock_diagnostics"], PRECOMPILED_CONTEXT_LABEL in prompt) == (1, True)
    for expected in ("lines 2-9 run as one transaction", "ACCESS EXCLUSIVE on hot_a (line 3), hot_b (line 8)",
                     "line 5 rewrites rows of hot_a while ACCESS EXCLUSIVE is held on hot_a since line 3",
                     "store/flush.go:5-8 reaches hot_b before hot_a", "SELECT id FROM hot_a WHERE stale"):
        assert expected in prompt

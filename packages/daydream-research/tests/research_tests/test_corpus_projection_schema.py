"""The ``CorpusRecord`` model gates every emitted corpus line before any output is written."""

from typing import TYPE_CHECKING

import pytest
from daydream_research.training.corpus import build_frozen_corpus
from daydream_research.training.corpus_record import TaskIdentity

from research_tests.harness.record_projection import projection_config, projection_run, seed_projection_store

if TYPE_CHECKING:
    from pathlib import Path


def test_build_refuses_short_task_sha_before_output_and_admits_content_stamps(tmp_path: Path) -> None:
    """Run records admit any head SHA; the corpus requires full-length hex: 40-hex Git or 64-hex content stamps."""
    run = projection_run()
    run["original_task"]["value"]["analyzed_revision"]["head_sha"] = "short"
    store = seed_projection_store(tmp_path, original_task=run["original_task"])
    config = projection_config(store, tmp_path)
    with pytest.raises(ValueError, match=r"schema violation in \['task_identity.head_sha'\]"):
        build_frozen_corpus(config)
    assert not config.out_dir.exists()
    identity = TaskIdentity.model_validate({"repo_slug": "owner/repo", "base_sha": "f" * 64, "head_sha": "e" * 40})
    assert (identity.base_sha, identity.head_sha) == ("f" * 64, "e" * 40)

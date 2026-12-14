"""CLI summarization, renderer parity, and user price overrides."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from daydream import cli
from daydream.commands.admin import summarize
from daydream.evidence.models import DOCUMENT_SUFFIX, RUN_DOCUMENT_NAME, UsageLedger
from daydream.pricing import MODEL_PRICES
from daydream.review_publish.models import render_run_info, usage_from_documents
from tests.harness.trajectory import evidence_document

_FIXTURE_DIR = Path(__file__).parent / "fixtures" / "trajectories"


def test_missing_empty_unparseable_or_non_json_input_returns_nonzero(
    tmp_path: Path, capsys: pytest.CaptureFixture[str],
) -> None:
    assert summarize(tmp_path / "no-such-thing.json") != 0
    assert "does not exist" in capsys.readouterr().err
    empty = tmp_path / "empty-run"
    empty.mkdir()
    assert summarize(empty) != 0
    assert f"no {RUN_DOCUMENT_NAME}" in capsys.readouterr().err
    run_dir = tmp_path / "broken-run"
    run_dir.mkdir()
    (run_dir / RUN_DOCUMENT_NAME).write_text("{not json", encoding="utf-8")
    assert summarize(run_dir) != 0
    assert "*run details unavailable*" in capsys.readouterr().out
    bad = tmp_path / "trajectory.json"
    bad.write_text(json.dumps({"schema_version": "ATIF-v1.6"}), encoding="utf-8")
    assert summarize(bad) != 0
    assert DOCUMENT_SUFFIX in capsys.readouterr().err


def test_run_info_applies_price_overrides_folds_forks_and_never_shows_unknown_cost_as_zero(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str],
) -> None:
    """A model absent from MODEL_PRICES renders a dollar cost only through the user price file; fork documents
    fold into one per-phase table, and a ledger's unobserved cost renders a dash."""
    phase = {"daydream_phase": "review", "daydream_run_flow": "normal"}
    steps = ({"step_id": 1, "timestamp": "2026-05-02T00:00:00.000000Z", "source": "user", "message": "review",
              "extra": phase},
             {"step_id": 2, "timestamp": "2026-05-02T00:00:01.000000Z", "source": "agent",
              "model_name": "my-custom-model", "message": "Reviewed.", "extra": phase,
              "metrics": {"prompt_tokens": 100_000, "completion_tokens": 50_000, "cached_tokens": 0, "cost_usd": None}})
    trajectory = tmp_path / RUN_DOCUMENT_NAME
    trajectory.write_bytes(evidence_document("custom-model", session_id="custom-model", steps=steps))
    prices = tmp_path / "prices.toml"
    prices.write_text('[prices."my-custom-model"]\ninput = 10.0\noutput = 20.0\n', encoding="utf-8")
    monkeypatch.setenv("DAYDREAM_PRICES_FILE", str(prices))

    outputs = []
    for verb in (["evidence", "summarize"], ["summarize"]):  # the hidden alias behaves identically
        with pytest.raises(SystemExit) as caught:
            cli.main([*verb, str(trajectory)])
        assert caught.value.code == 0
        outputs.append(capsys.readouterr().out)
    out = outputs[0]
    assert outputs[1] == out
    assert "- **Cost:** $2.00" in out
    review_row = next(line for line in out.splitlines() if line.startswith("| Review |"))
    assert "$2.00" in review_row
    assert "| — |" not in review_row
    assert "not in the price table" not in out

    views = [json.loads((_FIXTURE_DIR / f"deep_mode_{name}.json").read_text())
             for name in ("parent", "fork_a", "fork_b")]
    out = render_run_info(usage_from_documents(views, MODEL_PRICES))
    for line in ("- **Cost:** $0.19", "- **Tokens:** 14,000 in (7,300 cached, 52% hit) → 3,000 out",
                 "| Review | 8,000 (50%) | 1,500 | $0.10 |", "| Fix | 5,000 (50%) | 1,300 | $0.07 |"):
        assert line in out
    ledger = UsageLedger()
    ledger.charge("review", prompt=10, completion=-1, cached=20, cost=0.001)
    ledger.charge("fix", prompt=None, completion=None, cached=None, cost=None)
    live = render_run_info(ledger)
    for line in ("- **Cost:** —", "- **Tokens:** 10 in (10 cached, 100% hit) → 0 out",
                 "| Review | 10 (100%) | 0 | <$0.01 |", "| Fix | 0 | 0 | — |"):
        assert line in live

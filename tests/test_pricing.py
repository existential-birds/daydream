"""Tests for the cost-synthesis price table and user overrides."""

from datetime import date
from typing import TYPE_CHECKING

import pytest

from daydream.pricing import MODEL_PRICES, ModelPrice, compute_cost_from_totals, effective_prices

if TYPE_CHECKING:
    from pathlib import Path


def test_dated_and_long_context_rates_apply_to_the_usage() -> None:
    """Introductory pricing lasts through 2026-08-31; an omitted date uses standard rates."""
    def cost(model: str = "claude-sonnet-5", effective_date: date | None = None) -> float | None:
        return compute_cost_from_totals(model, total_input_tokens=2_000_000, cached_input_tokens=1_000_000,
                                        output_tokens=1_000_000, effective_date=effective_date)

    assert cost(effective_date=date(2026, 8, 31)) == pytest.approx(12.20)
    assert cost(effective_date=date(2026, 9, 1)) == cost() == pytest.approx(18.30)
    # 2M > 272k context doubles input rates and scales output by 1.5; unknown models are unpriced.
    assert cost("gpt-6.1-sol") == pytest.approx(1 * 2.00 * 2 + 1 * 0.10 * 2 + 1 * 10.00 * 1.5)
    assert cost("deepseek/deepseek-v4.1-flash-1017") == cost("deepseek-v4.1-flash-1017") == pytest.approx(
        1 * 0.30 + 1 * 0.006 + 1 * 1.20)
    assert cost("deepseek/deepseek-v4.1-flash-1214") == cost("deepseek-v4.1-flash-1214") == pytest.approx(
        1 * 0.10 + 1 * 0.10 + 1 * 0.40)
    assert cost("unknown-model") is None


def test_z_ai_glm_5_3_flash_fallback_pricing_is_effective() -> None:
    expected = ModelPrice(input=0.30, cached_input=0.03, output=1.20)
    assert MODEL_PRICES["z-ai/glm-5.3-flash"] == expected
    assert effective_prices({})["z-ai/glm-5.3-flash"] == expected
    assert compute_cost_from_totals(
        "z-ai/glm-5.3-flash", total_input_tokens=2_000_000, cached_input_tokens=1_000_000, output_tokens=1_000_000,
    ) == pytest.approx(1.53)


def test_effective_prices_merge_valid_overrides_and_skip_invalid_entries(
    tmp_path: Path, caplog: pytest.LogCaptureFixture,
) -> None:
    prices_file = tmp_path / "prices.toml"
    prices_file.write_text(
        '[prices."has-output"]\noutput = 5.0\n[prices."neg"]\ninput = -1.0\noutput = 2.0\n'
        '[prices."nan-model"]\ninput = nan\noutput = 2.0\n[prices."flag"]\ninput = true\noutput = 2.0\n'
        '[prices."ok"]\ninput = 1\noutput = 2.0\n[prices."gpt-5.5"]\ninput = 1.0\ncached_input = 0.5\noutput = 2.0\n',
        encoding="utf-8")
    with caplog.at_level("WARNING"):
        loaded = effective_prices({"DAYDREAM_PRICES_FILE": str(prices_file)})
    assert loaded == {**MODEL_PRICES, "ok": ModelPrice(input=1.0, cached_input=1.0, output=2.0),
                      "gpt-5.5": ModelPrice(input=1.0, cached_input=0.5, output=2.0)}
    skipped = {model for model in ("has-output", "neg", "nan-model", "flag")
               if any(f"{model!r} is invalid" in record.message for record in caplog.records)}
    assert skipped == {"has-output", "neg", "nan-model", "flag"}
    (tmp_path / ".daydream").mkdir()
    prices_file.rename(tmp_path / ".daydream" / "prices.toml")
    assert effective_prices({"HOME": str(tmp_path)})["ok"] == ModelPrice(1.0, 1.0, 2.0)
    assert effective_prices({}) == MODEL_PRICES

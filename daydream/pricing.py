"""Static reviewed prices for synthesizing cost when backend USD usage is absent.

Lookup uses exact model ids and archived timestamps. Keep retired ids for old
trajectories. A user override replaces a built-in price together with its dated
and long-context policy; Claude SDK costs bypass this table."""

from __future__ import annotations

import logging
import os
from dataclasses import dataclass
from datetime import date
from pathlib import Path
from typing import TYPE_CHECKING

from pydantic import BaseModel, ConfigDict, NonNegativeFloat, ValidationError

from daydream.config import DEFAULT_PI_MODEL, DEFAULT_SYSTEM1_MODEL
from daydream.repo_config import load_toml_or_empty

if TYPE_CHECKING:
    from collections.abc import Mapping

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class ModelPrice:
    """USD per million uncached-input, cached-input, and output tokens, plus optional policy.

    ``long_context_threshold`` doubles input rates and scales output by 1.5 once a
    request's complete input context exceeds it. ``introductory`` is the first day of
    this standard rate and the rate in effect before it."""
    input: float
    cached_input: float
    output: float
    long_context_threshold: int | None = None
    introductory: tuple[date, ModelPrice] | None = None

    def effective(self, *, total_input_tokens: int, effective_date: date) -> ModelPrice:
        """Return the rate for this usage date and complete input context."""
        intro = self.introductory
        price = intro[1] if intro is not None and effective_date < intro[0] else self
        if self.long_context_threshold is None or total_input_tokens <= self.long_context_threshold:
            return price
        return ModelPrice(price.input * 2.0, price.cached_input * 2.0, price.output * 1.5)


_GPT_SOL = ModelPrice(input=5.00, cached_input=0.50, output=30.00, long_context_threshold=272_000)
_GPT_6_1_SOL = ModelPrice(input=2.00, cached_input=0.10, output=10.00, long_context_threshold=272_000)
_DEEPSEEK_V4_1_FLASH = ModelPrice(input=0.30, cached_input=0.006, output=1.20)
# Cached input is unpublished for the 1214 checkpoint; it falls back to the input price.
_DEEPSEEK_V4_1_FLASH_1214 = ModelPrice(input=0.10, cached_input=0.10, output=0.40)

# Per 1M tokens, USD. May 2026 snapshot; users override per model via ~/.daydream/prices.toml.
# Lookup is exact-match: aliases and provider-qualified ids carry their own entries.
MODEL_PRICES: dict[str, ModelPrice] = {
    "gpt-5.5": ModelPrice(input=5.00, cached_input=0.50, output=30.00),
    # The next three fall back to the input price for cached_input (unpublished at build time).
    "gpt-5.5-pro": ModelPrice(input=30.00, cached_input=30.00, output=180.00),
    "gpt-5-codex": ModelPrice(input=1.25, cached_input=1.25, output=10.00),
    "gpt-5.3-codex": ModelPrice(input=1.75, cached_input=1.75, output=14.00),
    "gpt-5.6-sol": _GPT_SOL,
    "gpt-5.6-terra": ModelPrice(input=2.50, cached_input=0.25, output=15.00, long_context_threshold=272_000),
    "gpt-5.6-luna": ModelPrice(input=1.00, cached_input=0.10, output=6.00, long_context_threshold=272_000),
    "gpt-5.6": _GPT_SOL,
    # https://developers.openai.com/api/docs/models/gpt-6.1-sol (reviewed 2026-10-12).
    "openai/gpt-6.1-sol": _GPT_6_1_SOL,
    "gpt-6.1-sol": _GPT_6_1_SOL,
    # Standard rate from 2026-09-01; the $2/$0.20/$10 introductory rate applies before it.
    "claude-sonnet-5": ModelPrice(input=3.00, cached_input=0.30, output=15.00,
                                  introductory=(date(2026, 9, 1), ModelPrice(2.00, 0.20, 10.00))),
    # https://platform.claude.com/docs/en/about-claude/pricing (reviewed 2026-11-01).
    "claude-sonnet-5-5": ModelPrice(input=2.00, cached_input=0.10, output=10.00),
    "glm-5.2": ModelPrice(input=1.40, cached_input=0.26, output=4.40),
    # OpenRouter z-ai fallback pricing for one-shot structured output.
    "z-ai/glm-5.3-flash": ModelPrice(input=0.30, cached_input=0.03, output=1.20),
    # Nous-hosted DeepSeek V4 Flash (Pi default) and OpenRouter TypeSafe Jev, keyed by their defaults.
    DEFAULT_PI_MODEL: ModelPrice(input=0.28, cached_input=0.028, output=0.42),
    DEFAULT_SYSTEM1_MODEL: ModelPrice(input=0.042, cached_input=0.042, output=0.0),
    # https://api-docs.deepseek.com/quick_start/pricing (reviewed 2026-12-09; standard/peak rate).
    "deepseek/deepseek-v4.1-flash-1017": _DEEPSEEK_V4_1_FLASH,
    "deepseek-v4.1-flash-1017": _DEEPSEEK_V4_1_FLASH,
    "deepseek/deepseek-v4.1-flash-1214": _DEEPSEEK_V4_1_FLASH_1214,
    "deepseek-v4.1-flash-1214": _DEEPSEEK_V4_1_FLASH_1214,
}


class _PriceOverride(BaseModel):
    """One ``[prices."<model>"]`` table: input/output are required and cached_input defaults to input."""
    model_config = ConfigDict(strict=True, allow_inf_nan=False)
    input: NonNegativeFloat
    output: NonNegativeFloat
    cached_input: NonNegativeFloat | None = None


def _override(model: str, table: object) -> ModelPrice | None:
    try:
        price = _PriceOverride.model_validate(table)
    except ValidationError as exc:
        logger.warning("daydream prices: %r is invalid — skipping (%s)", model,
                       "; ".join(f"{'.'.join(map(str, error['loc']))}: {error['msg']}" for error in exc.errors()))
        return None
    cached = price.input if price.cached_input is None else price.cached_input
    return ModelPrice(input=price.input, cached_input=cached, output=price.output)


def effective_prices(environ: Mapping[str, str] | None = None) -> dict[str, ModelPrice]:
    """Return built-in prices merged with user overrides; an override replaces the built-in policy too.

    Overrides come from ``DAYDREAM_PRICES_FILE`` or ``$HOME/.daydream/prices.toml`` in ``environ``
    (default: the process environment); without either, built-ins apply. Invalid entries are
    logged and skipped; absent/malformed TOML adds nothing."""
    environment = os.environ if environ is None else environ
    if prices_file := environment.get("DAYDREAM_PRICES_FILE"):
        path = Path(prices_file)
    elif home := environment.get("HOME"):
        path = Path(home) / ".daydream" / "prices.toml"
    else:
        return dict(MODEL_PRICES)
    raw_prices = load_toml_or_empty(path).get("prices", {})
    if not isinstance(raw_prices, dict):
        logger.warning("daydream prices: [prices] is not a table in %s — ignoring", path)
        raw_prices = {}
    overrides = {str(model): _override(str(model), table) for model, table in raw_prices.items()}
    return {**MODEL_PRICES, **{model: price for model, price in overrides.items() if price is not None}}


def compute_cost_from_totals(model: str, *, total_input_tokens: int, cached_input_tokens: int, output_tokens: int,
                             prices: dict[str, ModelPrice] | None = None,
                             effective_date: date | None = None) -> float | None:
    """Price usage whose total input includes cached tokens; unknown models return None.

    Uncached input is clamped at zero; an omitted usage date uses standard rates."""
    price = (MODEL_PRICES if prices is None else prices).get(model)
    if price is None:
        return None
    rate = price.effective(total_input_tokens=total_input_tokens, effective_date=effective_date or date.max)
    uncached = max(total_input_tokens - cached_input_tokens, 0)
    return (uncached * rate.input + cached_input_tokens * rate.cached_input + output_tokens * rate.output) / 1e6

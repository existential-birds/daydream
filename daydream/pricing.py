"""Static reviewed prices for synthesizing cost when backend USD usage is absent.

Lookup uses exact model ids and archived timestamps. Keep retired ids for old
trajectories. A user override replaces a built-in price together with its dated
and long-context policy; Claude SDK costs bypass this table."""

from __future__ import annotations

import logging
import math
import os
from dataclasses import dataclass
from datetime import date
from pathlib import Path
from typing import TYPE_CHECKING

from daydream.config import DEFAULT_PI_MODEL, DEFAULT_SYSTEM1_MODEL
from daydream.repo_config import load_toml_or_empty

if TYPE_CHECKING:
    from collections.abc import Mapping

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class ModelPrice:
    """USD per million uncached-input, cached-input, and output tokens, plus optional policy.

    ``long_context_threshold`` scales the rate by ``_LONG_CONTEXT_MULTIPLIER`` once a
    request's complete input context exceeds it. ``introductory`` is the first day of
    this standard rate and the rate in effect before it."""

    input: float
    cached_input: float
    output: float
    long_context_threshold: int | None = None
    introductory: tuple[date, ModelPrice] | None = None

    def effective(self, *, total_input_tokens: int, effective_date: date) -> ModelPrice:
        """Return the rate for this usage date and complete input context."""
        price = self
        if self.introductory is not None and effective_date < self.introductory[0]:
            price = self.introductory[1]
        if self.long_context_threshold is None or total_input_tokens <= self.long_context_threshold:
            return price
        scale = _LONG_CONTEXT_MULTIPLIER
        return ModelPrice(
            input=price.input * scale.input,
            cached_input=price.cached_input * scale.cached_input,
            output=price.output * scale.output,
        )


_LONG_CONTEXT_MULTIPLIER = ModelPrice(input=2.0, cached_input=2.0, output=1.5)
_GPT_LONG_CONTEXT = 272_000

# Per 1M tokens, USD. May 2026 snapshot.
# Users can override these per-model via ~/.daydream/prices.toml (see effective_prices).
MODEL_PRICES: dict[str, ModelPrice] = {
    "gpt-5.5": ModelPrice(input=5.00, cached_input=0.50, output=30.00),
    # cached_input fallback to input price — unpublished USD value at build time
    "gpt-5.5-pro": ModelPrice(input=30.00, cached_input=30.00, output=180.00),
    # cached_input fallback to input price — unpublished USD value at build time
    "gpt-5-codex": ModelPrice(input=1.25, cached_input=1.25, output=10.00),
    # cached_input fallback to input price — unpublished USD value at build time
    "gpt-5.3-codex": ModelPrice(input=1.75, cached_input=1.75, output=14.00),
    "gpt-5.6-sol": ModelPrice(input=5.00, cached_input=0.50, output=30.00, long_context_threshold=_GPT_LONG_CONTEXT),
    "gpt-5.6-terra": ModelPrice(input=2.50, cached_input=0.25, output=15.00, long_context_threshold=_GPT_LONG_CONTEXT),
    "gpt-5.6-luna": ModelPrice(input=1.00, cached_input=0.10, output=6.00, long_context_threshold=_GPT_LONG_CONTEXT),
    # Bare alias routes to gpt-5.6-sol; priced identically (lookup is exact-match, no prefix fallback).
    "gpt-5.6": ModelPrice(input=5.00, cached_input=0.50, output=30.00, long_context_threshold=_GPT_LONG_CONTEXT),
    # https://developers.openai.com/api/docs/models/gpt-6.1-sol (reviewed 2026-10-12).
    # Preserve both the configured provider-qualified id and native response id.
    "openai/gpt-6.1-sol": ModelPrice(
        input=2.00, cached_input=0.10, output=10.00, long_context_threshold=_GPT_LONG_CONTEXT
    ),
    "gpt-6.1-sol": ModelPrice(input=2.00, cached_input=0.10, output=10.00, long_context_threshold=_GPT_LONG_CONTEXT),
    # Standard rate from 2026-09-01; the $2/$0.20/$10 introductory rate applies before it.
    "claude-sonnet-5": ModelPrice(
        input=3.00, cached_input=0.30, output=15.00,
        introductory=(date(2026, 9, 1), ModelPrice(input=2.00, cached_input=0.20, output=10.00)),
    ),
    # https://platform.claude.com/docs/en/about-claude/pricing (reviewed 2026-11-01).
    "claude-sonnet-5-5": ModelPrice(input=2.00, cached_input=0.10, output=10.00),
    "glm-5.2": ModelPrice(input=1.40, cached_input=0.26, output=4.40),
    # Nous-hosted DeepSeek V4 Flash — the Pi backend default (DEFAULT_PI_MODEL).
    # Keyed by the constant so the default model and its price entry cannot drift apart.
    DEFAULT_PI_MODEL: ModelPrice(input=0.28, cached_input=0.028, output=0.42),
    # OpenRouter Decisions API — TypeSafe Jev (DEFAULT_SYSTEM1_MODEL): $0.042/1M input, $0 output.
    DEFAULT_SYSTEM1_MODEL: ModelPrice(input=0.042, cached_input=0.042, output=0.0),
}


def _price_field(model: str, table: dict[str, object], name: str) -> float | None:
    """Return a finite nonnegative price, or log why the entry is skipped. Booleans are not prices."""
    if name not in table:
        logger.warning("daydream prices: %r missing required field %r — skipping", model, name)
        return None
    value = table[name]
    if isinstance(value, bool) or not isinstance(value, int | float):
        problem = "non-numeric"
    elif not math.isfinite(value):
        problem = "non-finite"
    elif value < 0:
        problem = "negative"
    else:
        return float(value)
    logger.warning("daydream prices: %r field %r is %s (%r) — skipping", model, name, problem, value)
    return None


def _coerce_price(model: str, table: object) -> ModelPrice | None:
    """Validate a model table; input/output are required and cached_input defaults to input."""
    if not isinstance(table, dict):
        logger.warning("daydream prices: entry %r is not a table — skipping", model)
        return None
    input_price, output_price = _price_field(model, table, "input"), _price_field(model, table, "output")
    if input_price is None or output_price is None:
        return None
    cached_price = _price_field(model, table, "cached_input") if "cached_input" in table else input_price
    if cached_price is None:
        return None
    return ModelPrice(input=input_price, cached_input=cached_price, output=output_price)


def effective_prices(environ: Mapping[str, str] | None = None) -> dict[str, ModelPrice]:
    """Return built-in prices merged with user overrides; an override replaces the built-in policy too.

    Overrides come from ``DAYDREAM_PRICES_FILE`` or ``~/.daydream/prices.toml`` in
    ``environ`` (default: the process environment). An injected environment lacking
    both a prices path and HOME uses built-ins. Invalid entries are logged and
    skipped; absent/malformed TOML adds nothing."""
    environment = os.environ if environ is None else environ
    if prices_file := environment.get("DAYDREAM_PRICES_FILE"):
        path = Path(prices_file)
    elif environ is not None:
        if not (home := environ.get("HOME")):
            return dict(MODEL_PRICES)
        path = Path(home) / ".daydream" / "prices.toml"
    else:
        try:
            path = Path.home() / ".daydream" / "prices.toml"
        except RuntimeError as exc:
            logger.warning("daydream prices: could not resolve home directory — ignoring (%s)", exc)
            return dict(MODEL_PRICES)
    raw_prices = load_toml_or_empty(path).get("prices")
    if not isinstance(raw_prices, dict):
        if raw_prices is not None:
            logger.warning("daydream prices: [prices] is not a table in %s — ignoring", path)
        return dict(MODEL_PRICES)
    coerced = {str(model): _coerce_price(str(model), table) for model, table in raw_prices.items()}
    return {**MODEL_PRICES, **{model: price for model, price in coerced.items() if price is not None}}


def compute_cost_from_totals(
    model: str,
    *,
    total_input_tokens: int,
    cached_input_tokens: int,
    output_tokens: int,
    prices: dict[str, ModelPrice] | None = None,
    effective_date: date | None = None,
) -> float | None:
    """Price usage whose total input includes cached tokens; unknown models return None.

    Uncached input is clamped at zero. An omitted usage date uses standard rates;
    an explicit table controls lookup."""
    price = (MODEL_PRICES if prices is None else prices).get(model)
    if price is None:
        return None
    rate = price.effective(
        total_input_tokens=total_input_tokens, effective_date=date.max if effective_date is None else effective_date
    )
    uncached_input = max(total_input_tokens - cached_input_tokens, 0)
    per_token = 1_000_000.0
    return (
        uncached_input * rate.input / per_token
        + cached_input_tokens * rate.cached_input / per_token
        + output_tokens * rate.output / per_token
    )

"""Host-owned System 1 settings parsed from ``DAYDREAM_SYSTEM1_*`` environment variables.

Operational failures fail open to System 2 behavior; settings default to disabled.
"""

from __future__ import annotations

import logging
import os
from typing import TYPE_CHECKING, Annotated, Literal

from pydantic import Field, StringConstraints, ValidationError

from daydream.config import DEFAULT_SYSTEM1_MODEL
from daydream.redaction import redact_structured_text
from daydream.repo_config import Positive, StrictModel, Timeout

if TYPE_CHECKING:
    from collections.abc import Mapping

logger = logging.getLogger(__name__)
type _NonEmpty = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1)]
type _Threshold = Annotated[float, Field(gt=0.5, le=1.0)]
type _SmallFraction = Annotated[float, Field(ge=0.0, le=0.5)]


class ClientConfig(StrictModel):
    """Decisions endpoint, credentials, deadlines, and privacy routing."""

    enabled: bool = False
    model: _NonEmpty = DEFAULT_SYSTEM1_MODEL
    endpoint: _NonEmpty = "https://openrouter.ai/api/alpha/decisions"
    api_key: str | None = Field(default=None, repr=False, exclude=True)
    timeout_s: Timeout = 5.0
    batch_timeout_s: Timeout = 15.0
    max_concurrency: Positive = 8
    # Conservative Jev context ceilings (total request vs state + single longest question).
    max_request_tokens: Positive = 64_000
    max_question_tokens: Positive = 32_000
    zdr: bool = False
    data_collection: Literal["allow", "deny"] | None = None


class GateThresholds(StrictModel):
    """Opt-in System 1 gates and their calibrated probability thresholds."""

    skip_non_behavioral: bool = False
    skip_threshold: _Threshold = 0.98
    cross_file_max: _SmallFraction = 0.05
    fast_reject_claims: bool = False
    claim_reject_threshold: _Threshold = 0.95
    local_challenge_search_max: _SmallFraction = 0.15
    gate_cross_assignment: bool = False
    cross_assignment_threshold: Annotated[float, Field(gt=0.0, le=0.5)] = 0.10
    improve_prefilter: bool = False
    improve_reject_threshold: _Threshold = 0.95


class FastPhase(StrictModel):
    """Optional fast-tier ``(backend, model, effort)`` override for one phase."""

    backend: str | None = None
    model: str | None = None
    effort: str | None = None


class FastTierConfig(StrictModel):
    review: FastPhase = Field(default_factory=FastPhase)
    arbiter: FastPhase = Field(default_factory=FastPhase)


# Environment names that do not follow ``<prefix><FIELD>``; ``None`` means not environment-settable.
_ENV_NAMES: Mapping[str, str | None] = {"api_key": "OPENROUTER_API_KEY", "max_request_tokens": None,
                                        "max_question_tokens": None}
_TRUE_FLAG_TOKENS = frozenset({"1", "true", "yes", "on"})
_FALSE_FLAG_TOKENS = frozenset({"0", "false", "no", "off"})
_DIAGNOSTIC_VALUE_LIMIT = 128


def _invalid_value_warning(env_var: str, raw: str) -> str:
    value = redact_structured_text(raw.strip())[:_DIAGNOSTIC_VALUE_LIMIT]
    return f"daydream system1: invalid {env_var}={value!r} — using its default"


def _bool_from_env(env_var: str, raw: str) -> bool:
    token = raw.strip().lower()
    if token in _TRUE_FLAG_TOKENS:
        return True
    if token and token not in _FALSE_FLAG_TOKENS:
        logger.warning("%s", _invalid_value_warning(env_var, raw))
    return False


def _section_from_env[M: StrictModel](cls: type[M], source: Mapping[str, str], prefix: str) -> M:
    values: dict[str, object] = {}
    for name, info in cls.model_fields.items():
        if (env_var := _ENV_NAMES.get(name, f"{prefix}{name.upper()}")) is None:
            continue
        if info.annotation is bool:
            values[name] = _bool_from_env(env_var, source.get(env_var, ""))
        elif raw := source.get(env_var, "").strip():
            try:
                parsed = cls.model_validate_strings({name: raw.lower() if name == "data_collection" else raw},
                                                    strict=False)
            except ValidationError:
                logger.warning("%s", _invalid_value_warning(env_var, raw))
                continue
            values[name] = getattr(parsed, name)
    return cls.model_validate(values)


class System1Config(StrictModel):
    """Host-owned System 1 settings: client, opt-in gates, and fast-tier overrides."""

    client: ClientConfig = Field(default_factory=ClientConfig)
    gates: GateThresholds = Field(default_factory=GateThresholds)
    fast: FastTierConfig = Field(default_factory=FastTierConfig)

    @property
    def model(self) -> str:
        return self.client.model

    @classmethod
    def from_environment(cls, env: Mapping[str, str] | None = None) -> System1Config:
        """Resolve host-owned settings from environment variables (disabled by default)."""
        source, prefix = (os.environ if env is None else env), "DAYDREAM_SYSTEM1_"
        return cls(client=_section_from_env(ClientConfig, source, prefix),
                   gates=_section_from_env(GateThresholds, source, prefix),
                   fast=FastTierConfig(review=_section_from_env(FastPhase, source, f"{prefix}FAST_REVIEW_"),
                                       arbiter=_section_from_env(FastPhase, source, f"{prefix}FAST_ARBITER_")))

"""One-shot structured-output submission models and strict schema decoding."""

from __future__ import annotations

import json
from typing import TYPE_CHECKING, Annotated, Literal

from pydantic import Field

from daydream.committed_review_model import (
    ChallengeSubmission,
    DiscoverySubmission,
    Identifier,
    RuleChallengeSubmission,
    RuleDiscoverySubmission,
)
from daydream.output_schema import strict_model_schema
from daydream.repo_config import StrictModel
from daydream.repository_paths import RepoPath

if TYPE_CHECKING:
    from daydream.host_tool_state import JsonObject


class ContextNeed(StrictModel):
    """Structured escalation signal emitted when one-shot context is insufficient to decide safely."""

    reason: Annotated[str, Field(min_length=1, max_length=1024)]
    paths: Annotated[list[RepoPath], Field(max_length=16)] = Field(default_factory=list)
    symbols: Annotated[list[Identifier], Field(max_length=16)] = Field(default_factory=list)


class OneShotDiscoverySubmission(DiscoverySubmission):
    need_more_context: ContextNeed | None = None


class OneShotChallengeSubmission(ChallengeSubmission):
    need_more_context: ContextNeed | None = None


class OneShotRuleDiscoverySubmission(RuleDiscoverySubmission):
    need_more_context: ContextNeed | None = None


class OneShotRuleChallengeSubmission(RuleChallengeSubmission):
    need_more_context: ContextNeed | None = None


type OneShotSubmission = (
    OneShotDiscoverySubmission
    | OneShotChallengeSubmission
    | OneShotRuleDiscoverySubmission
    | OneShotRuleChallengeSubmission
)

ONE_SHOT_SCHEMAS: dict[Literal["discovery", "challenge"], JsonObject] = {
    "discovery": strict_model_schema(OneShotDiscoverySubmission),
    "challenge": strict_model_schema(OneShotChallengeSubmission),
}
ONE_SHOT_RULE_SCHEMAS: dict[Literal["discovery", "challenge"], JsonObject] = {
    "discovery": strict_model_schema(OneShotRuleDiscoverySubmission),
    "challenge": strict_model_schema(OneShotRuleChallengeSubmission),
}


def _reject_json_constant(token: str) -> object:
    raise ValueError(f"non-finite JSON constant: {token}")


def _schema_has_rule_id(props: object) -> bool:
    claims = props.get("claims") if isinstance(props, dict) else None
    items = claims.get("items") if isinstance(claims, dict) else None
    claim_props = items.get("properties") if isinstance(items, dict) else None
    payload = claim_props.get("payload") if isinstance(claim_props, dict) else None
    payload_props = payload.get("properties") if isinstance(payload, dict) else None
    return isinstance(payload_props, dict) and "rule_id" in payload_props


def parse_one_shot_submission(content: str, schema: JsonObject) -> OneShotSubmission:
    """Decode and strictly validate one-shot structured JSON against the matching submission model."""
    if not isinstance(json.loads(content, parse_constant=_reject_json_constant), dict):
        raise TypeError("one-shot structured response must be a JSON object")
    props = schema.get("properties")
    is_challenge = isinstance(props, dict) and "verdicts" in props
    has_rules = _schema_has_rule_id(props)
    if is_challenge:
        return (OneShotRuleChallengeSubmission.model_validate_json(content) if has_rules
                else OneShotChallengeSubmission.model_validate_json(content))
    return (OneShotRuleDiscoverySubmission.model_validate_json(content) if has_rules
            else OneShotDiscoverySubmission.model_validate_json(content))

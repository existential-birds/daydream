"""Recommendation verification and post-fix verification turns for the fix loop."""

import json
from pathlib import Path
from typing import Any, get_args

from daydream import agent, config as phase_config, review_profile as _rp
from daydream.backends import (
    Backend,
)
from daydream.check_claims import substantiate_check_claims
from daydream.deep.artifacts import DeepArtifact
from daydream.deep.verification_prompts import build_fix_verify_prompt, build_verification_prompt
from daydream.evidence.models import DaydreamPhase
from daydream.phases.inputs import append_extended_facts
from daydream.phases.schemas import (
    FIX_VERIFY_RETARGETABLE_VERDICTS,
    FIX_VERIFY_VERDICTS,
    FIX_VERIFY_VERDICTS_SCHEMA,
    RECOMMENDATION_VERDICTS_SCHEMA,
    CheckKind,
)
from daydream.review_budget import BudgetLedger
from daydream.test_execution import TestRecipe
from daydream.workspace import WorkContext

_CHECK_CLAIM_FIELDS = ("check_command", "check_kind", "check_only")


def _coerce_verdicts_payload(value: Any) -> dict[str, Any]:
    """Return a verdicts list of dictionaries, dropping malformed entries individually."""
    if not isinstance(value, dict):
        return {"verdicts": []}
    raw = value.get("verdicts")
    if not isinstance(raw, list):
        return {"verdicts": []}
    return {"verdicts": [entry for entry in raw if isinstance(entry, dict)]}


def _json_or_none(value: Any) -> Any:
    """Parse *value* as JSON when it is a string, else pass it through."""
    if not isinstance(value, str):
        return value
    try:
        return json.loads(value)
    except (json.JSONDecodeError, ValueError):
        return None


async def _run_verifier(
    backend: Backend,
    work: WorkContext,
    prompt: str,
    schema: dict[str, Any],
) -> Any:
    """Run one read-only VERIFY turn and return its JSON-decoded result."""
    outcome = await agent.run_agent(
        backend,
        work.repo,
        prompt,
        output_schema=schema,
        budget=BudgetLedger("verify", wall_s=phase_config.DEFAULT_WALL_BUDGET_S),
        phase=DaydreamPhase.VERIFY,
        read_only=True,
    )
    result = outcome.output
    return _json_or_none(result)


async def phase_verify_recommendations(
    backend: Backend,
    work: WorkContext,
    items: list[dict[str, Any]],
    *,
    deep_dir: Path,
    strategy: str | None = None,
    recipe: TestRecipe | None = None,
) -> dict[str, Any]:
    """Classify the gate-validated canonical items and persist the verdicts returned for them."""
    output_path = DeepArtifact.VERDICTS.at(deep_dir)

    prompt = build_verification_prompt(
        strategy=strategy if strategy is not None else _rp.build_default_profile().strategies["verification"].content,
        items=items,
        cwd=work.repo,
        output_path=output_path,
    )
    prompt = append_extended_facts(prompt, recipe)

    candidate = await _run_verifier(
        backend, work, prompt, RECOMMENDATION_VERDICTS_SCHEMA,
    )
    payload = _coerce_verdicts_payload(candidate)
    payload["verdicts"] = _asked_verdicts(payload["verdicts"], items)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(payload, indent=2))
    return payload


def _asked_verdicts(fresh_verdicts: list[dict[str, Any]], items: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Keep only the verdicts for the findings this turn was asked to verify."""
    asked = {item["id"] for item in items}
    return [verdict for verdict in fresh_verdicts if verdict.get("issue_id") in asked]


async def phase_fix_verify(
    backend: Backend,
    work: WorkContext,
    items: list[dict[str, Any]],
    changed_hunks: str,
    *,
    round_number: int = 1,
    recipe: TestRecipe | None = None,
) -> list[dict[str, Any]]:
    """Read-only audit of the supplied retained patch, with one outcome per canonical finding.

    Return resolved, unresolved, wrong_target, or regressed outcomes keyed by the
    supplied item IDs, in order. Missing verdicts become unresolved; path-bearing
    outcomes are cleaned/defaulted here because the schema cannot require paths
    conditionally. The prompt comes from ``build_fix_verify_prompt``.

    This phase never reverts changes. Orchestration may continue exhausted unresolved
    or wrong-target findings through tests, but blocks regressions and new actionable
    outcomes during post-test stabilization. Empty changed_hunks remains a valid
    input; the prompt limits inspection to the supplied hunks.
    """
    if not items:
        return []

    prompt = build_fix_verify_prompt(
        items=items,
        changed_hunks=changed_hunks,
        cwd=work.repo,
        round_number=round_number,
    )
    prompt = append_extended_facts(prompt, recipe)
    prompt += (
        "\nIf regressed relies on a deterministic check failure, set check_kind to its category "
        f"({', '.join(get_args(CheckKind))}) and check_command to the repository-declared command, "
        "each null if unknown or not check-based. The host resolves and runs only repository-declared "
        "checks; do not invent diagnostic failures. "
        "Set check_only true only when the entire regressed verdict relies solely on that check failure; "
        "set it false for any semantic or additional defect.\n"
    )

    candidate = await _run_verifier(
        backend, work, prompt, FIX_VERIFY_VERDICTS_SCHEMA,
    )
    payload = _coerce_verdicts_payload(candidate)
    by_id: dict[int, dict[str, Any]] = {}
    for entry in payload["verdicts"]:
        issue_id = entry.get("issue_id")
        if not isinstance(issue_id, int):
            continue
        verdict = entry.get("verdict")
        if verdict not in FIX_VERIFY_VERDICTS:
            continue
        cleaned: dict[str, Any] = {
            "issue_id": issue_id,
            "verdict": verdict,
            "reason": entry.get("reason") or "",
        }
        cleaned.update({key: entry[key] for key in _CHECK_CLAIM_FIELDS if key in entry})
        path = entry.get("path")
        if verdict in FIX_VERIFY_RETARGETABLE_VERDICTS and isinstance(path, str) and path.strip():
            cleaned["path"] = path.strip()
        by_id[issue_id] = cleaned

    # Invariant: dispatched-count == outcome-count. Findings the agent omitted
    # get the honest non-fixed terminal, never a silent drop.
    verdicts: list[dict[str, Any]] = []
    for item in items:
        entry = by_id.get(item["id"])
        if entry is None:
            entry = {"issue_id": item["id"], "verdict": "unresolved", "reason": "no verifier verdict"}
        verdicts.append(entry)
    return await substantiate_check_claims(work.repo, verdicts, recipe=recipe)

"""Strict terminal-result parsing, unfinished-phase warnings, item identities and exception classification."""
import copy
from typing import TYPE_CHECKING, Any

import pytest
from pydantic import ValidationError

from daydream.review_budget import ReasonCode, StopRecord, reason_for_exception
from daydream.review_result import (
    item_source_uids,
    render_review_warnings,
    review_warnings,
    stamp_item_uids,
    validate_terminal_result,
)
from tests.harness.review_result import terminal_result

if TYPE_CHECKING:
    from collections.abc import Callable


def test_terminal_result_is_strict_and_bound_to_the_outer_head() -> None:
    mutations: list[Callable[[dict[str, Any]], None]] = [
        lambda r: r["reason_codes"].append("invented_reason"),
        lambda r: r.update(schema_version=2),
        lambda r: r.update(planned_scopes=[]),
        lambda r: r["phases"]["discovery"].update(status="failed"),
        lambda r: r["analyzed_revision"].update(kind="unknown"),
        lambda r: r["analyzed_revision"].update(kind="local"),  # A local subject must name its source_id.
        lambda r: r["analyzed_revision"].update(source_id="a" * 64),  # Only a local subject carries one.
    ]
    valid = terminal_result("incomplete")
    assert validate_terminal_result(copy.deepcopy(valid), expected_head_sha="h" * 40).model_dump(mode="json") == valid
    for mutate in mutations:
        result = copy.deepcopy(valid)
        mutate(result)
        with pytest.raises(ValidationError):
            validate_terminal_result(result)
    with pytest.raises(ValueError, match="head"):
        validate_terminal_result(valid, expected_head_sha="different-head")


def test_only_unfinished_phases_become_review_warnings() -> None:
    assert review_warnings(None) == review_warnings(terminal_result()) == ()
    assert render_review_warnings(()) == ""
    warnings = review_warnings(terminal_result("incomplete"))
    assert warnings == ("discovery: backend_failure",)
    rendered = render_review_warnings(warnings)
    assert rendered.startswith("⚠️ **Review incomplete.**")
    assert rendered.endswith("- discovery: backend_failure")


def test_exception_classification_uses_host_attributes() -> None:
    class ProviderError(RuntimeError):
        reason_code: str | None = "provider-specific-error"

    error = ProviderError("invalid api key")
    assert reason_for_exception(error) == ReasonCode.BACKEND_FAILURE
    error.reason_code = None
    error.category = "AUTH_CONFIG"  # type: ignore[attr-defined]
    error.status = 401  # type: ignore[attr-defined]
    # The one exception-to-code mapping also records the failure's content-free facts.
    assert StopRecord.of(error, "pipeline").to_dict() == {
        "code": "authentication_failure", "owner": "pipeline", "bound": None, "limit": None, "spent": None,
        "attempts": 0, "progress": None, "error": {"type": "ProviderError", "failure_class": "AUTH_CONFIG",
                                                   "category": "AUTH_CONFIG", "status": 401, "retryable": False}}
    # A value outside its bounded vocabulary is not recorded, so no free text reaches the result.
    error.category, error.status = "invalid api key sk-123", 99  # type: ignore[attr-defined]
    facts = StopRecord.of(error, "pipeline").error
    assert facts is not None
    assert (facts["category"], facts["status"]) == (None, None)


def test_item_identities_survive_renumbering_and_name_their_sources() -> None:
    # A minted item identity never repeats one that an item already carries out of position.
    items: list[dict[str, Any]] = [{"id": 1}, {"id": 2, "item_uid": "item:1"}, {"id": 3}]
    stamp_item_uids(items)
    assert [item["item_uid"] for item in items] == ["item:2", "item:1", "item:3"]
    assert item_source_uids({"uid": "own", "source_uids": ["python:1", "", None, "python:1"]}) == ["python:1"]
    assert item_source_uids({"uid": "own", "source_uids": []}) == ["own"]
    assert item_source_uids({}) == []

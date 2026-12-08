"""Backend-neutral JSON extraction and the strict structured-output schema gate."""

import json
from typing import Annotated, Literal

import pytest
from pydantic import BaseModel, Field, JsonValue

from daydream.json_utils import extract_json, extract_json_by_schema, validates_schema
from daydream.output_schema import strict_model_schema


class _Issue(BaseModel):
    id: int


class _Answer(BaseModel):
    name: Annotated[str, Field(min_length=1, max_length=3, pattern="^[a-z]+$")]
    count: Annotated[int, Field(ge=0, le=9)]
    kind: Literal["a", "b"]
    tags: Annotated[list[str], Field(max_length=1)]
    note: str | None
    issues: list[_Issue]


_ISSUES: dict[str, JsonValue] = {"type": "object", "required": ["issues"], "properties": {"issues": {"type": "array"}},
           "additionalProperties": False}  # fmt: skip
_SCHEMA = strict_model_schema(_Answer)
_VALID = {"name": "ab", "count": 1, "kind": "a", "tags": [], "note": None, "issues": [{"id": 1}]}


@pytest.mark.parametrize("change", [
    {"name": ""}, {"name": "abcd"}, {"name": "A"}, {"count": True}, {"count": 10}, {"kind": "c"},
    {"tags": ["x", "y"]}, {"note": 3}, {"issues": [{"id": 1.5}]}, {"extra": 1},
])  # fmt: skip
def test_strict_gate_rejects_each_violation_of_generated_schemas(change: dict[str, object]) -> None:
    """Validation follows the schemas we generate, keyword by keyword, including nested records."""
    assert validates_schema(_VALID, _SCHEMA)
    assert not validates_schema(_VALID | change, _SCHEMA)
    assert not validates_schema({key: value for key, value in _VALID.items() if key != "count"}, _SCHEMA)
    with pytest.raises(ValueError, match="unsupported"):
        validates_schema({}, {"oneOf": []})


def test_schema_selection_prefers_the_last_accepted_candidate() -> None:
    """Selection is driven by the boundary's acceptance predicate, never span size."""
    assert extract_json("") is None
    assert extract_json("```json\n42\n```") == 42  # Only a stripped fence leaves a bare scalar to parse.
    assert extract_json('prefix [1] then {"a": [1, 2]}') == {"a": [1, 2]}
    for text in ('["module", "moduleVersion", "surface"]', 'Reviewed ["module", "surface"] without findings.'):
        assert extract_json_by_schema(text, schema=_ISSUES, accept=validates_schema).value is None
    text = '{"issues": [{"big": "incidental"}], "x": 1} then {"issues": []}'
    assert extract_json_by_schema(text, schema=_ISSUES, accept=validates_schema).value == {"issues": []}
    selection = extract_json_by_schema('{"issues": []}', schema=_ISSUES, accept=lambda _value, _schema: False)
    assert (selection.value, selection.candidate_count) == (None, 2)


def test_staged_decoder_consumes_outer_spans_and_bounds_packaging() -> None:
    nested = {"issues": ['braces } ] and escaped " quotes \\']}
    cases = [
        ('```\n{"issues": []}\n```', {"issues": []}),
        (json.dumps({"result": nested}), nested),
        ('[{"issues": []}] followed by {"issues": []}', {"issues": []}),
        ('{"result": {"issues": []} tail', None),
        ("[] " * 128 + '{"issues": []}', None),
        ('{"issues": []} }', None),
        ("```\n{}", None),
        ('{"a": 1} {"b": 2}', None),
        ('{"issues": 1} {"issues": []}', None),
    ]
    for text, expected in cases:
        selection = extract_json_by_schema(text, schema=_ISSUES, accept=validates_schema, require_complete_root=True)
        assert selection.value == expected, text
        assert selection.candidate_count <= 128

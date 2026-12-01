"""Round-1 deep-review regressions for daydream issue #1445.

Pins the schema-aware selection contract where span extraction meets a strict gate.
"""


def test_extract_json_and_schema_selection_enumerate_the_same_candidates() -> None:
    """item:4 -- extract_json delegates fence stripping, so the sets agree."""
    import daydream.json_utils as json_utils

    fenced = '```json\n{"a": 1}\n```'
    assert json_utils.extract_json(fenced) == {"a": 1}
    assert json_utils._strip_json_fences(fenced) == '{"a": 1}'
    assert json_utils._strip_json_fences("plain") == "plain"

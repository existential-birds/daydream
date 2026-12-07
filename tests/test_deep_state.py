from __future__ import annotations

import pytest

from daydream.deep.state import DeepState


def test_accessors_preserve_missing_key_semantics_and_documented_defaults() -> None:
    state = DeepState({})
    with pytest.raises(KeyError, match="diff_path"):
        _ = state.diff_path
    assert state.diff_path_or_none is None
    with pytest.raises(KeyError, match="merged_report"):
        _ = state.merged_report
    assert state.merged_report_or_none is None

    assert state.mode == "loop"
    assert state.diff_or_empty == ""
    assert state.diff_truncated is False
    assert state.diagrams is None
    assert state.import_graph == {}
    assert state.import_graph_complete is False
    assert state.iteration is None
    assert state.fix_outcomes == {}
    assert state.fix_round_snapshot is None
    assert state.push_receipt is None
    assert state.items_or_empty == []

    with pytest.raises(RuntimeError, match="fix cycle was not initialized at the accepted gate"):
        _ = state.fix_cycle_state
    # A wrong push receipt preserves remote-CI-disabled semantics.
    assert DeepState({"push_receipt": object()}).push_receipt is None


def test_accessors_reject_wrong_outer_types_at_access() -> None:
    original: dict[str, object] = {"diff_truncation": {}}
    state = DeepState(original)
    expected = r"deep state key 'diff_truncation' expected DeepDiffBoundInfo or None, got dict"
    with pytest.raises(TypeError, match=expected):
        _ = state.diff_truncation
    assert original["diff_truncation"] == {}

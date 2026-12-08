"""Tests for the dependency-neutral prompt-size policy."""


from typing import TYPE_CHECKING

from daydream.backends.pi import PiBackend
from daydream.prompt_budget import DiffPointerInput, prepare_sanctioned_inputs

if TYPE_CHECKING:
    from pathlib import Path


def test_pi_diff_reference_falls_back_to_a_pointer(tmp_path: Path) -> None:
    diff = tmp_path / "diff.patch"
    diff.write_text("UNIQUE_DIFF_SENTINEL\n" + "x" * 3_690_129)
    backend = PiBackend(model="fixture")
    prepared = prepare_sanctioned_inputs(backend, tmp_path, {"diff": diff}, read_only=True)
    assert str(diff) in prepared.render()
    assert "UNIQUE_DIFF_SENTINEL" not in prepared.render()
    assert isinstance(prepared.inputs[0], DiffPointerInput)

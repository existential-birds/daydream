"""Tests for the dependency-neutral prompt-size policy."""

from pathlib import Path

from daydream.backends.pi import PiBackend
from daydream.prompt_budget import inline_context_file, prepare_sanctioned_inputs


def test_pi_diff_reference_and_inline_context_fall_back_to_pointers(tmp_path: Path) -> None:
    diff = tmp_path / "diff.patch"
    diff.write_text("UNIQUE_DIFF_SENTINEL\n" + "x" * 3_690_129)
    backend = PiBackend(model="fixture")
    prepared = prepare_sanctioned_inputs(backend, tmp_path, {"diff": diff}, read_only=True)
    assert str(diff) in prepared.render()
    assert "UNIQUE_DIFF_SENTINEL" not in prepared.render()
    assert prepared.inputs[0].text is None
    # Inline context falls back to its pointer without truncating large, undecodable or missing artifacts.
    artifact = tmp_path / "context.md"
    artifact.write_text("é" * 2049)
    assert inline_context_file(artifact) is None
    artifact.write_bytes(b"\xff")
    assert inline_context_file(artifact) is None
    artifact.unlink()
    assert inline_context_file(artifact) is None

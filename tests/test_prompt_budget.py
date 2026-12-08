"""Sanctioned prompt inputs: transport selection, resource caps and revalidation before dispatch."""

import os
from typing import TYPE_CHECKING

import pytest

from daydream.agent import run_agent
from daydream.backends import InputTransport
from daydream.evidence.models import DaydreamPhase
from daydream.prompt_budget import (
    SANCTIONED_EXACT_INPUT_AGGREGATE_MAX_BYTES as AGGREGATE,
    SANCTIONED_EXACT_INPUT_FILE_MAX_BYTES as FILE_MAX,
    SANCTIONED_EXACT_INPUT_MAX_FILES,
    SANCTIONED_INLINE_INPUT_AGGREGATE_MAX_BYTES,
    SanctionedInputUnavailable,
    prepare_sanctioned_inputs,
)
from tests.harness.backend import ScriptedBackend

if TYPE_CHECKING:
    from pathlib import Path


def test_transport_selection_inline_scrubbing_and_aggregate_bytes(tmp_path: Path) -> None:
    first, second, diff = tmp_path / "first.txt", tmp_path / "second.txt", tmp_path / "diff.patch"
    first.write_text("x" * (SANCTIONED_INLINE_INPUT_AGGREGATE_MAX_BYTES - 2), encoding="utf-8")
    second.write_text("¢", encoding="utf-8")
    diff.write_text("UNIQUE_DIFF_SENTINEL\n" + "x" * SANCTIONED_INLINE_INPUT_AGGREGATE_MAX_BYTES)
    exact = prepare_sanctioned_inputs(ScriptedBackend(), tmp_path, {"zeta": second, "alpha": first}, read_only=False)
    prompt = exact.render_prompt("Review src/app.py")
    assert (exact.inline, [(item.label, item.text) for item in exact.inputs], exact.render_prompt(prompt)) == (
        False, [("alpha", None), ("zeta", None)], prompt)
    assert (prompt.startswith("Review src/app.py"), prompt.endswith(f"- zeta: {second.resolve()}"),
            "x" * 100 in prompt) == (True, True, False)
    inline = prepare_sanctioned_inputs(ScriptedBackend(input_transport=InputTransport.INLINE), tmp_path,
                                       {"alpha": first, "zeta": second}, read_only=True)
    scrubbed = inline.render_prompt(f"Read {first.resolve()}")
    assert (inline.inline, "x" * 100 in inline.render(), str(first.resolve()) in scrubbed,
            "sanctioned input 'alpha'" in scrubbed) == (True, True, False, True)
    # A diff-reference transport passes the diff as a path pointer and never inlines its contents.
    pointer = prepare_sanctioned_inputs(ScriptedBackend(input_transport=InputTransport.DIFF_REFERENCE), tmp_path,
                                        {"diff": diff}, read_only=True)
    assert (pointer.inputs[0].text, str(diff) in pointer.render(), "UNIQUE_DIFF_SENTINEL" in pointer.render()) == (
        None, True, False)
    # One byte over the inline aggregate: exact paths still admit it, inline refuses.
    second.write_text("¢x", encoding="utf-8")
    assert not prepare_sanctioned_inputs(ScriptedBackend(), tmp_path, {"a": first, "z": second}, read_only=False).inline
    with pytest.raises(SanctionedInputUnavailable, match="byte budget"):
        prepare_sanctioned_inputs(ScriptedBackend(input_transport=InputTransport.INLINE_WHEN_READ_ONLY), tmp_path,
                                  {"alpha": first, "zeta": second}, read_only=True)


def test_exact_inputs_enforce_resource_caps_and_regular_utf8_files(tmp_path: Path) -> None:
    backend = ScriptedBackend()
    maximum = tmp_path / "maximum.txt"
    maximum.write_bytes(b"x" * FILE_MAX)
    assert prepare_sanctioned_inputs(backend, tmp_path, {"m": maximum}, read_only=False).inputs[0].size == FILE_MAX
    maximum.write_bytes(b"x" * (FILE_MAX + 1))
    with pytest.raises(SanctionedInputUnavailable, match="file byte limit"):
        prepare_sanctioned_inputs(backend, tmp_path, {"m": maximum}, read_only=False)
    count = AGGREGATE // FILE_MAX + 1
    size, remainder = divmod(AGGREGATE, count)
    files = {f"input-{index}": tmp_path / f"input-{index}.txt" for index in range(count)}
    for index, path in enumerate(files.values()):
        path.write_bytes(b"x" * (size + (remainder if index == count - 1 else 0)))
    boundary = prepare_sanctioned_inputs(backend, tmp_path, files, read_only=False)
    assert sum(item.size for item in boundary.inputs) == AGGREGATE
    files["overflow"] = tmp_path / "overflow.txt"
    files["overflow"].write_text("x", encoding="utf-8")
    with pytest.raises(SanctionedInputUnavailable, match="aggregate byte limit"):
        prepare_sanctioned_inputs(backend, tmp_path, files, read_only=False)
    too_many = {f"input-{i:03d}": files["overflow"] for i in range(SANCTIONED_EXACT_INPUT_MAX_FILES + 1)}
    with pytest.raises(SanctionedInputUnavailable, match="file count"):
        prepare_sanctioned_inputs(backend, tmp_path, too_many, read_only=False)
    invalid, link, fifo = tmp_path / "invalid.txt", tmp_path / "link.txt", tmp_path / "fifo"
    invalid.write_bytes(b"\xff")
    link.symlink_to(maximum)
    os.mkfifo(fifo)
    for path, reason in ((invalid, "UTF-8"), (link, "regular file"), (fifo, "regular file")):
        with pytest.raises(SanctionedInputUnavailable, match=reason):
            prepare_sanctioned_inputs(backend, tmp_path, {"input": path}, read_only=False)


@pytest.mark.anyio
async def test_revalidation_binds_call_identity_and_captured_revisions_without_rereading(tmp_path: Path) -> None:
    artifact = tmp_path / "artifact.txt"
    artifact.write_text("captured", encoding="utf-8")
    backend = ScriptedBackend()
    prepared = prepare_sanctioned_inputs(backend, tmp_path, {"artifact": artifact}, read_only=False)
    with pytest.raises(SanctionedInputUnavailable, match="backend changed"):
        prepared.revalidate(ScriptedBackend(), tmp_path, read_only=False)
    with pytest.raises(SanctionedInputUnavailable, match="call mode changed"):
        prepared.revalidate(backend, tmp_path, read_only=True)
    artifact.chmod(0)  # An unchanged revision is accepted without reopening it.
    prepared.revalidate(backend, tmp_path, read_only=False)
    artifact.chmod(0o600)
    backend.input_transport = InputTransport.INLINE
    with pytest.raises(SanctionedInputUnavailable, match="transport mode changed"):
        await run_agent(backend, tmp_path, "inspect", phase=DaydreamPhase.REVIEW, sanctioned_inputs=prepared)
    assert backend.call_count == 0
    backend.input_transport = InputTransport.EXACT_PATHS
    artifact.write_text("replaced!", encoding="utf-8")
    with pytest.raises(SanctionedInputUnavailable, match="'artifact' changed or became unavailable"):
        prepared.revalidate(backend, tmp_path, read_only=False)
    artifact.unlink()
    with pytest.raises(SanctionedInputUnavailable, match="'artifact' changed or became unavailable"):
        prepared.revalidate(backend, tmp_path, read_only=False)

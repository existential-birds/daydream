"""Tests for agent execution and supporting helpers."""

import os
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import pytest

from daydream.agent import (
    _RedactedSupervisorError,
    _scrubbed_supervisor_error,
    run_agent,
)
from daydream.backends import InputTransport, ResultEvent, ToolStartEvent
from daydream.evidence.models import DaydreamPhase
from daydream.hooks import Hooks, ToolDecision
from daydream.prompt_budget import (
    SANCTIONED_EXACT_INPUT_AGGREGATE_MAX_BYTES,
    SANCTIONED_EXACT_INPUT_FILE_MAX_BYTES,
    SANCTIONED_EXACT_INPUT_MAX_FILES,
    SANCTIONED_INLINE_INPUT_AGGREGATE_MAX_BYTES,
    ExactPathInput,
    PreparedSanctionedInputs,
    SanctionedInputTransport,
    SanctionedInputUnavailable,
    prepare_sanctioned_inputs,
)
from daydream.run_context import InteractionPolicy, RunContext, bind_run_context
from tests.conftest import capture_agent_console
from tests.harness.backend import ScriptedBackend


def _strict_backend() -> ScriptedBackend:
    """A backend whose strict audit-root isolation declares the inline transport."""
    return ScriptedBackend(input_transport=InputTransport.INLINE)


def _captured_artifact(
    tmp_path: Path, *, backend: ScriptedBackend | None = None
) -> tuple[Path, ScriptedBackend, PreparedSanctionedInputs]:
    """A captured exact input file with its backend and prepared input set."""
    artifact = tmp_path / "artifact.txt"
    artifact.write_text("captured", encoding="utf-8")
    backend = backend or ScriptedBackend()
    prepared = prepare_sanctioned_inputs(backend, tmp_path, {"artifact": artifact}, read_only=False)
    return artifact, backend, prepared


async def _run_with_inputs(backend: Any, root: Path, prepared: Any) -> Any:
    """Enter ``run_agent`` with *prepared* sanctioned inputs attached."""
    return await run_agent(backend, root, "inspect", phase=DaydreamPhase.REVIEW, sanctioned_inputs=prepared)


def _sized_inputs(tmp_path: Path, count: int, size: int) -> dict[str, Path]:
    """*count* real files of exactly *size* bytes, labelled ``input-<n>``."""
    inputs: dict[str, Path] = {}
    for index in range(count):
        path = tmp_path / f"input-{index}.txt"
        path.write_bytes(b"x" * size)
        inputs[f"input-{index}"] = path
    return inputs


def test_prepare_sanctioned_inputs_selects_transport_and_enforces_aggregate_bytes(tmp_path: Path) -> None:
    first = tmp_path / "first.txt"
    second = tmp_path / "second.txt"
    first.write_text("x" * (SANCTIONED_INLINE_INPUT_AGGREGATE_MAX_BYTES - 2), encoding="utf-8")
    second.write_text("¢", encoding="utf-8")
    ordinary = ScriptedBackend()
    prepared = prepare_sanctioned_inputs(ordinary, tmp_path, {"zeta": second, "alpha": first}, read_only=False)
    assert prepared.transport is SanctionedInputTransport.EXACT_PATHS
    assert [item.label for item in prepared.inputs] == ["alpha", "zeta"]
    assert all(type(item) is ExactPathInput for item in prepared.inputs)
    assert str(first.resolve()) in prepared.render()
    prompt = prepared.render_prompt("Review src/app.py")
    assert prompt.startswith("Review src/app.py") and prompt.endswith(f"- zeta: {second.resolve()}")
    assert prepared.render_prompt(prompt) == prompt
    assert "x" * 100 not in prepared.render()
    strict = _strict_backend()
    inline = prepare_sanctioned_inputs(strict, tmp_path, {"alpha": first, "zeta": second}, read_only=True)
    assert inline.transport is SanctionedInputTransport.INLINE
    assert "x" * 100 in inline.render()
    assert str(first.resolve()) not in inline.render()
    assert str(first.resolve()) not in inline.render_prompt(f"Read {first.resolve()}")
    assert "sanctioned input 'alpha'" in inline.render_prompt(f"Read {first.resolve()}")
    # One byte over the inline aggregate: exact paths still admit it, inline refuses.
    second.write_text("¢x", encoding="utf-8")
    over = prepare_sanctioned_inputs(ordinary, tmp_path, {"alpha": first, "zeta": second}, read_only=False)
    assert over.transport is SanctionedInputTransport.EXACT_PATHS
    with pytest.raises(SanctionedInputUnavailable, match="byte budget"):
        prepare_sanctioned_inputs(strict, tmp_path, {"alpha": first, "zeta": second}, read_only=True)


def test_prepare_sanctioned_exact_inputs_enforces_resource_caps(tmp_path: Path) -> None:
    backend = ScriptedBackend()
    maximum = tmp_path / "maximum.txt"
    maximum.write_bytes(b"x" * SANCTIONED_EXACT_INPUT_FILE_MAX_BYTES)
    admitted = prepare_sanctioned_inputs(backend, tmp_path, {"maximum": maximum}, read_only=False)
    assert admitted.inputs[0].size == SANCTIONED_EXACT_INPUT_FILE_MAX_BYTES
    maximum.write_bytes(b"x" * (SANCTIONED_EXACT_INPUT_FILE_MAX_BYTES + 1))
    with pytest.raises(SanctionedInputUnavailable, match="file byte limit"):
        prepare_sanctioned_inputs(backend, tmp_path, {"maximum": maximum}, read_only=False)
    count = SANCTIONED_EXACT_INPUT_AGGREGATE_MAX_BYTES // SANCTIONED_EXACT_INPUT_FILE_MAX_BYTES + 1
    size, remainder = divmod(SANCTIONED_EXACT_INPUT_AGGREGATE_MAX_BYTES, count)
    files = _sized_inputs(tmp_path, count, size)
    files[f"input-{count - 1}"].write_bytes(b"x" * (size + remainder))
    boundary = prepare_sanctioned_inputs(backend, tmp_path, files, read_only=False)
    assert len(boundary.inputs) == count
    assert sum(item.size for item in boundary.inputs) == SANCTIONED_EXACT_INPUT_AGGREGATE_MAX_BYTES
    assert all(item.size < SANCTIONED_EXACT_INPUT_FILE_MAX_BYTES for item in boundary.inputs)
    files["overflow"] = tmp_path / "overflow.txt"
    files["overflow"].write_text("x", encoding="utf-8")
    with pytest.raises(SanctionedInputUnavailable, match="aggregate byte limit"):
        prepare_sanctioned_inputs(backend, tmp_path, files, read_only=False)
    same = tmp_path / "same.txt"
    same.write_text("x", encoding="utf-8")
    too_many = {f"input-{i:03d}": same for i in range(SANCTIONED_EXACT_INPUT_MAX_FILES + 1)}
    with pytest.raises(SanctionedInputUnavailable, match="file count"):
        prepare_sanctioned_inputs(backend, tmp_path, too_many, read_only=False)
    invalid = tmp_path / "invalid.txt"
    invalid.write_bytes(b"\xff")
    link = tmp_path / "link.txt"
    link.symlink_to(same)
    fifo = tmp_path / "fifo"
    os.mkfifo(fifo)
    for path, reason in ((invalid, "UTF-8"), (link, "regular file"), (fifo, "regular file")):
        with pytest.raises(SanctionedInputUnavailable, match=reason):
            prepare_sanctioned_inputs(backend, tmp_path, {"input": path}, read_only=False)


def test_revalidate_binds_call_identity_and_captured_revisions_without_rereading(tmp_path: Path) -> None:
    """Revalidation refuses another backend or call mode, accepts an unchanged captured revision
    without reopening it, and refuses a replaced or vanished input."""
    artifact, backend, prepared = _captured_artifact(tmp_path)
    with pytest.raises(SanctionedInputUnavailable, match="backend changed"):
        prepared.revalidate(ScriptedBackend(), tmp_path, read_only=False)
    with pytest.raises(SanctionedInputUnavailable, match="call mode changed"):
        prepared.revalidate(backend, tmp_path, read_only=True)
    artifact.chmod(0)
    prepared.revalidate(backend, tmp_path, read_only=False)
    artifact.chmod(0o600)
    artifact.write_text("replaced!", encoding="utf-8")
    with pytest.raises(SanctionedInputUnavailable, match="'artifact' changed or became unavailable"):
        prepared.revalidate(backend, tmp_path, read_only=False)
    artifact.unlink()
    with pytest.raises(SanctionedInputUnavailable, match="'artifact' changed or became unavailable"):
        prepared.revalidate(backend, tmp_path, read_only=False)


@pytest.mark.anyio
async def test_run_agent_rejects_same_backend_object_when_transport_mode_changes(tmp_path: Path) -> None:
    artifact, backend, prepared = _captured_artifact(tmp_path)
    backend.input_transport = InputTransport.INLINE
    with pytest.raises(SanctionedInputUnavailable, match="transport mode changed"):
        await _run_with_inputs(backend, tmp_path, prepared)
    assert backend.call_count == 0


def test_scrubbed_supervisor_error_scrubs_all_str_surfaces() -> None:
    """Scrub OSError fields and custom str/repr surfaces while preserving retryability."""
    credential = "ZAI_API_KEY=credential-shaped-supervisor-value"
    # OSError-family: real (sub)type preserved, str() scrubbed
    err = OSError(2, f"failed auth with {credential}")
    rebuilt = _scrubbed_supervisor_error(err)
    assert type(rebuilt) is type(err)
    assert isinstance(rebuilt, OSError)
    assert credential not in str(rebuilt)
    assert "[REDACTED_ENV_VAR]" in str(rebuilt)
    # custom __str__ override: fail closed to the already-redacted stand-in
    class CustomLeak(Exception):
        def __str__(self) -> str:
            return f"boom {self.args}"
    custom = CustomLeak((credential,))
    stand_in = _scrubbed_supervisor_error(custom)
    assert type(stand_in) is _RedactedSupervisorError
    assert credential not in str(stand_in)
    assert stand_in.original_type_name == "CustomLeak"
    # reconstruction path must preserve retryable even when it is an
    # instance attribute set from a non-args kwarg (e.g. BackendError).
    class RetryableBackendError(RuntimeError):
        def __init__(self, message: str, *, retryable: bool = False) -> None:
            super().__init__(message)
            self.retryable = retryable
    backend = RetryableBackendError(f"boom {credential}", retryable=True)
    rebuilt_retryable = _scrubbed_supervisor_error(backend)
    assert type(rebuilt_retryable) is RetryableBackendError
    assert credential not in str(rebuilt_retryable)
    assert getattr(rebuilt_retryable, "retryable", False) is True


class ExplodingStrError(RuntimeError):
    """A hostile supervisor exception: its ``__str__`` itself raises."""

    def __str__(self) -> str:
        raise RuntimeError("boom in str")


@pytest.mark.anyio
async def test_hostile_supervisor_str_surfaces_as_scrubbed_extension_failure(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _, output = capture_agent_console(monkeypatch, force_terminal=False)
    def hostile_supervisor(
        tool_name: str, tool_input: Mapping[str, Any], phase: DaydreamPhase
    ) -> ToolDecision:
        raise ExplodingStrError("secret-shaped-payload")
    with bind_run_context(RunContext(InteractionPolicy(), hooks=Hooks(tool_supervisor=hostile_supervisor))):
        with pytest.raises(_RedactedSupervisorError) as excinfo:
            await run_agent(
                ScriptedBackend(
                    events=[
                        ToolStartEvent(id="t1", name="bash", input={"command": "opaque-not-included"}),
                        ResultEvent(structured_output=None, continuation=None),
                    ]
                ), tmp_path, "inspect", phase=DaydreamPhase.REVIEW,
            )
        raised = excinfo.value
    assert type(raised) is _RedactedSupervisorError
    assert raised.original_type_name == "ExplodingStrError"
    assert "secret-shaped-payload" not in str(raised)
    assert "boom in str" not in str(raised)
    rendered = output.getvalue()
    assert "Tool Supervisor Failure" in rendered
    assert "secret-shaped-payload" not in rendered
    assert "boom in str" not in rendered

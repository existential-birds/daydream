"""Native review admission authority and bounded callbacks at their HTTP owner."""

from __future__ import annotations

import json
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from typing import Annotated, Any

import httpx
import pytest
from pydantic import Field

from daydream import host_tools as policy
from daydream.backends.host_endpoint import McpHostEndpoint
from daydream.committed_review_model import Selectors
from daydream.host_tools import (
    NATIVE_SUBMIT,
    HostTool,
    HostToolBinding,
    HostToolCallBudgetExceeded,
    HostToolEndpoint,
    HostToolFatal,
    HostToolRejected,
    NativeCapacityRequirement,
)
from daydream.output_schema import strict_model_schema
from daydream.repo_config import StrictModel
from daydream.review_budget import BudgetLedger
from tests.harness.fake_clock import FakeClock

_SCHEMA = {"type": "object", "additionalProperties": False,
    "properties": {"verdict": {"type": "string"}, "findings": {"type": "array"}},
    "required": ["verdict", "findings"]}
_RESULT = {"verdict": "complete", "findings": []}


@pytest.fixture(autouse=True)
def _freeze_clock(monkeypatch: pytest.MonkeyPatch) -> FakeClock:
    return FakeClock(monotonic_value=100.0).install(monkeypatch)


def _binding(*, return_value: Any = None, **kwargs: Any) -> tuple[HostToolBinding, list[Any]]:
    installed: list[Any] = []
    def accept(value: dict[str, Any]) -> Any:
        installed.append(value)
        return value if return_value is None else return_value
    if "budget" not in kwargs and "deadline" not in kwargs:
        kwargs["deadline"] = 110.0
    return HostToolBinding(accept=accept, **kwargs), installed


def _authority_open(binding: HostToolBinding) -> bool:
    return binding.authority_open


def _schemas(schema: dict[str, Any], host_tools: dict[str, Any] | None = None) -> dict[str, Any]:
    return {**(host_tools or {}), NATIVE_SUBMIT: schema}


@asynccontextmanager
async def _endpoint(binding: HostToolBinding, schema: dict[str, Any] = _SCHEMA) -> AsyncIterator[httpx.AsyncClient]:
    binding.configure_schema(schema)
    async with binding.attempt(lambda b: McpHostEndpoint(b, native_owner="Pi")) as server:
        async with httpx.AsyncClient(base_url=server.url, trust_env=False, timeout=30,
                                     headers={"Authorization": "Bearer " + server.token}) as client:
            yield client


async def _ready(client: httpx.AsyncClient, schema: dict[str, Any] = _SCHEMA, **extra: Any) -> dict[str, Any]:
    host_tools = extra.pop("host_tools", None)
    response: dict[str, Any] = (await client.post("/ready", json={
        "schemas": _schemas(schema, host_tools), **extra})).json()
    return response


async def _submit(client: httpx.AsyncClient, call_id: str, arguments: Any, *, terminal: bool = True) -> dict[str, Any]:
    response: dict[str, Any] = (await client.post("/call", content=json.dumps({
        "id": call_id, "name": NATIVE_SUBMIT, "arguments": arguments, "terminal": terminal}).encode())).json()
    return response


def _accepted(response: dict[str, Any]) -> Any:
    assert response["is_error"] is False, response
    return json.loads(response["content"][0])


async def _http_terminal_schema_rejection_does_not_call_acceptance_case(fault: str) -> None:
    """Schema-invalid callback arguments cannot cross the synchronous acceptance boundary.

    Installed-Pi validation rejects earlier, so it cannot prove the callback owner
    independently rejects malformed input before any admitted-state mutation.
    """
    binding, installed = _binding()
    arguments: Any = {"missing": {}, "extra": {**_RESULT, "other": True}, "number": 42,
                      "array": [], "null": None}[fault]
    async with _endpoint(binding) as client:
        assert (await _ready(client))["ready"]
        rejected = await _submit(client, "invalid", arguments)
        assert rejected["is_error"] is True
        assert "schema" in rejected["content"][0].lower()
        assert {"missing": '"verdict"', "extra": "undeclared", "number": "JSON object",
                "array": "JSON object", "null": "JSON object"}[fault] in rejected["content"][0]
        assert binding.authority_open and installed == [] and not binding.accepted
        assert _accepted(await _submit(client, "corrected", _RESULT)) == _RESULT
    assert installed == [_RESULT] and binding.calls == 2 and binding.rejections == 1 and binding.cleanup_complete


async def test_http_terminal_schema_rejection_does_not_call_acceptance() -> None:
    for fault in ["missing", "extra", "number", "array", "null"]:
        await _http_terminal_schema_rejection_does_not_call_acceptance_case(fault=fault)


class _Judgment(StrictModel):
    judgment: Annotated[str, Field(min_length=1)]
    evidence_refs: Selectors


class _Judgments(StrictModel):
    judgments: list[_Judgment]


async def _http_schema_feedback_identifies_nested_fields_and_concrete_corrections_case(fault: str) -> None:
    """Nested schema failures explain the relevant judgment or selector correction.

    Root-object schema tests miss anyOf branch selection and nested source range
    constraints; a generic validator name leaves a valid model unable to correct
    those payloads and raw validator messages can disclose submitted contents.
    """
    schema = strict_model_schema(_Judgments)
    selector: dict[str, Any] = {"source_id": "source:1", "basis": "supplied_diff", "source_range": None}
    judgment: dict[str, Any] = {"judgment": "checked", "evidence_refs": [selector.copy()]}
    if fault == "judgment":
        del judgment["judgment"]
    elif fault == "selector-shape":
        judgment["evidence_refs"] = [{"basis": "supplied_diff"}]
    else:
        judgment["evidence_refs"][0]["source_range"] = ("private-token" if fault == "range-shape" else
                                                        {"start": 0, "end": 1})
    binding, installed = _binding(return_value=_RESULT)
    async with _endpoint(binding, schema) as client:
        assert (await _ready(client, schema))["ready"]
        response = await _submit(client, "invalid", {"judgments": [judgment]})
        error = response["content"][0]
        assert response["is_error"] is True
        assert "judgments" in error and "private-token" not in error
        assert {"judgment": '"judgment"', "range-shape": "object", "range-bound": "at least 1",
                "selector-shape": '"source_id"'}[fault] in error
        if fault.startswith("range-"):
            assert "source_range" in error
        valid = {"judgments": [{"judgment": "checked", "evidence_refs": [selector]}]}
        assert installed == [] and binding.authority_open
        _accepted(await _submit(client, "corrected", valid))
    assert installed == [valid] and binding.calls == 2 and binding.cleanup_complete


async def test_http_schema_feedback_identifies_nested_fields_and_concrete_corrections() -> None:
    for fault in ["judgment", "range-shape", "range-bound", "selector-shape"]:
        await _http_schema_feedback_identifies_nested_fields_and_concrete_corrections_case(fault=fault)


@pytest.mark.parametrize("fault", ["json", "frame", "depth", "argument-bytes", "unauthorized", "get",
                                   "unicode-argument", "unicode-id"])
async def test_http_admission_bounds_reject_before_acceptance(fault: str) -> None:
    """Raw frames cannot bypass finite bounds, credentials or strict UTF-8 charging.

    Normal native JSON and schema checks cannot exercise malformed HTTP bodies or
    invalid Unicode; the endpoint owns these pre-mutation bounds. Malformed frames
    cannot be correlated, so they fail the binding; payload faults stay correctable.
    """
    binding, installed = _binding()
    async with _endpoint(binding) as client:
        assert (await _ready(client))["ready"]
        frame = {"id": fault, "name": NATIVE_SUBMIT, "arguments": _RESULT, "terminal": True}
        if fault == "argument-bytes":
            frame["arguments"] = {"verdict": "x" * policy.MAX_ARGUMENT_BYTES, "findings": []}
        elif fault == "unicode-argument":
            frame["arguments"] = {"verdict": "\ud800", "findings": []}
        elif fault == "unicode-id":
            frame["id"] = "\ud800"
        content = {"json": b"{broken", "frame": b"x" * (policy.MAX_FRAME_BYTES + 1),
                   "depth": b"[" * 100_000 + b"]" * 100_000}.get(fault, json.dumps(frame).encode())
        if fault == "get":
            response = await client.get("/call")
        else:
            response = await client.post("/call", content=content, headers={"Authorization": "Bearer wrong"}
                                         if fault == "unauthorized" else None)
        assert response.status_code == {"unauthorized": 403, "get": 405}.get(fault, 200)
        fatal = fault in {"json", "frame", "depth", "unicode-id"}
        if fault in {"unauthorized", "get"}:
            assert binding.calls == 0 and binding.authority_open
        elif fatal:
            assert response.json()["outcome"] == "fatal" and not binding.authority_open
        else:
            assert response.json()["is_error"] is True and binding.authority_open
            assert binding.calls == 1
        if fault == "argument-bytes":
            assert "entire" in response.json()["content"][0]
        assert installed == [] and not binding.accepted
    assert binding.cleanup_complete


async def _http_readiness_requires_matching_terminal_definition_before_submission_case(fault: str) -> None:
    """A reachable endpoint cannot stand in for the active model-facing native schema.

    The installed success journey cannot detect an endpoint that accepts a terminal
    call before the extension confirms its exact active definition. A broken
    readiness contract would invite payload correction and could reopen later.
    """
    binding, installed = _binding()
    async with _endpoint(binding) as client:
        if fault == "schema":
            response = await _ready(client, {"type": "object"})
        elif fault == "admit":
            response = (await client.post("/admit", json={"id": "not-ready", "name": "read"})).json()
        else:
            response = await _submit(client, "not-ready", _RESULT)
        assert not binding.authority_open and installed == []
        assert response["outcome"] == "fatal" and response["code"] == "native_readiness"
        assert "cannot resolve" in response["error"]
        corrected = await _ready(client)
        assert corrected["outcome"] == "fatal" and corrected["code"] == "native_readiness"
    with pytest.raises(HostToolFatal, match="cannot resolve"):
        async with binding.attempt(HostToolEndpoint):
            pytest.fail("fatal readiness must not reopen")
    assert installed == [] and binding.calls == 0 and binding.cleanup_complete


async def test_http_readiness_requires_matching_terminal_definition_before_submission() -> None:
    for fault in ["schema", "admit", "submit"]:
        await _http_readiness_requires_matching_terminal_definition_before_submission_case(fault=fault)


async def test_binding_charges_one_ledger_that_only_a_refund_renews() -> None:
    """Admissions charge the invocation ledger and its parent; only a refund renews calls.

    The one proof of ledger arithmetic: invalid terminal calls still spend; a later
    transport (a retry) cannot renew; over-limit starts are
    observed, never charged; a refund restores calls but never time. Native event
    observers charge after starts, so admission must charge before a corrected call.
    """
    parent = BudgetLedger("committed", deadline=110.0, limit=5)
    ledger = parent.carve("committed:discovery", limit=2)
    binding, installed = _binding(budget=ledger)
    binding.configure_schema(_SCHEMA)
    deadline = binding.deadline
    assert deadline == parent.deadline
    snapshot = ledger.dispatch()
    async with binding.attempt(HostToolEndpoint):
        with pytest.raises(HostToolRejected, match="alone"):
            binding.admit("mixed", NATIVE_SUBMIT, _RESULT, terminal=False)
        binding.admit("ordinary", "read", {"path": "/source", "offset": 1, "limit": 2})
    assert (ledger.charged, parent.charged, binding.remaining_tool_calls) == (2, 2, 0)
    async with binding.attempt(HostToolEndpoint):
        with pytest.raises(HostToolCallBudgetExceeded, match="allocation exhausted") as exhausted:
            binding.admit("corrected", NATIVE_SUBMIT, _RESULT, terminal=True)
        with pytest.raises(HostToolCallBudgetExceeded, match="allocation exhausted") as repeated:
            binding.submit("corrected", _RESULT)
        assert repeated.value is exhausted.value
    assert binding.calls == 3 and (ledger.charged, parent.charged) == (2, 2)
    assert installed == [] and binding.cleanup_complete
    ledger.refund(snapshot)
    assert (ledger.charged, parent.charged, parent.remaining_tool_calls) == (0, 0, 5)
    assert binding.deadline == deadline

    # Arguments that cannot be canonical JSON are a correctable rejection, never an admitted start.
    unencodable, _ = _binding()
    unencodable.configure_schema(_SCHEMA)
    async with unencodable.attempt(HostToolEndpoint):
        with pytest.raises(HostToolRejected, match="Invalid structured_output arguments"):
            unencodable.admit("nan", NATIVE_SUBMIT, {"verdict": float("nan"), "findings": []}, terminal=True)
        assert unencodable.authority_open and not unencodable.accepted


async def test_http_operator_grants_are_frozen_and_retries_only_narrow_them() -> None:
    """Caller mutation or a retry must not authorize an ungranted native effect.

    The host endpoint independently denies their starts and preserves narrowed
    authority across attempt-local readiness sessions.
    """
    grants = {"read", NATIVE_SUBMIT}
    binding, installed = _binding(allowed_tools=grants)
    grants.add("write")
    async with _endpoint(binding) as client:
        assert (await _ready(client))["ready"]
        rejected = (await client.post("/admit", json={"id": "write", "name": "write"})).json()
        assert rejected["outcome"] == "correctable" and rejected["code"] == "permission_denied"
        assert binding.authority_open and installed == []
    binding.restrict(allowed_tools=frozenset({NATIVE_SUBMIT}))
    binding.restrict(allowed_tools=frozenset({"read", "write", NATIVE_SUBMIT}))
    async with _endpoint(binding) as client:
        assert (await _ready(client))["ready"]
        rejected = (await client.post("/admit", json={"id": "read", "name": "read"})).json()
        assert rejected["code"] == "permission_denied"
        assert _authority_open(binding) and installed == []
        _accepted(await _submit(client, "submit", _RESULT))
    assert installed == [_RESULT] and binding.calls == 3 and binding.rejections == 2 and binding.cleanup_complete


@pytest.mark.parametrize("fault", ["schema", "semantic", "unicode", "none"])
async def test_last_available_native_call_cannot_invite_an_impossible_correction(fault: str) -> None:
    """The final call accepts valid output or terminates an unrepairable allowance.

    Cumulative-budget coverage only rejects the next start; it misses schema or domain
    rejection inviting another provider turn after the last authorized start was used.
    """
    installed: list[Any] = []

    def accept(value: dict[str, Any]) -> dict[str, Any]:
        if fault == "semantic":
            raise HostToolRejected('target "target.py": add the required judgment; '
                                   "Authorization: Bearer callback-secret-123; " + "é" * 1024)
        installed.append(value)
        return value

    binding = HostToolBinding(budget=BudgetLedger("review", deadline=110.0, limit=1), accept=accept)
    arguments = {"schema": {"verdict": "complete", "findings": False},
                 "unicode": {"verdict": "\ud800", "findings": []}}.get(fault, _RESULT)
    async with _endpoint(binding) as client:
        assert (await _ready(client))["ready"]
        response = await _submit(client, "last", arguments)
        if fault == "none":
            assert _accepted(response) == _RESULT
            assert binding.accepted and installed == [_RESULT] and binding.fatal_error is None
        else:
            assert response["outcome"] == "fatal" and response["code"] == "capacity_exhausted"
            assert "no calls remain" in response["error"] and not binding.authority_open
            expected = {"schema": "findings", "semantic": "required judgment", "unicode": "UTF-8"}[fault]
            assert expected in response["error"]
            assert len(response["error"].encode()) <= 1024
            if fault == "semantic":
                assert "callback-secret" not in response["error"] and "REDACTED" in response["error"]
            assert installed == [] and not binding.accepted and not binding.possibly_accepted
            assert isinstance(binding.fatal_error, HostToolCallBudgetExceeded)
            assert fault == "unicode" or isinstance(binding.fatal_error.__cause__, HostToolRejected)
            assert (await _submit(client, "retry", _RESULT))["code"] == "capacity_exhausted"
    assert binding.calls == 1 and binding.cleanup_complete


@pytest.mark.parametrize("fault", ["duplicate-start", "unmatched-submit", "changed-submit"])
async def test_broken_native_correlation_is_terminal_without_acceptance(fault: str) -> None:
    """Correlation faults cannot be repaired through another model submission.

    The ordinary correction journey only uses fresh, matching tool IDs; it does
    not catch reusing an ID or changing arguments after host authorization.
    """
    binding, installed = _binding()
    binding.configure_schema(_SCHEMA)
    async with binding.attempt(HostToolEndpoint):
        binding.admit("terminal", NATIVE_SUBMIT, _RESULT, terminal=True)
        with pytest.raises(HostToolFatal, match="cannot resolve") as raised:
            if fault == "duplicate-start":
                binding.admit("terminal", NATIVE_SUBMIT, _RESULT, terminal=True)
            else:
                binding.submit("foreign" if fault == "unmatched-submit" else "terminal",
                               {**_RESULT, "verdict": "changed"} if fault == "changed-submit" else _RESULT)
        assert raised.value.code == "native_correlation"
        assert not _authority_open(binding) and not binding.possibly_accepted and installed == []
    assert binding.calls == 1 and binding.cleanup_complete


@pytest.mark.parametrize("fault", ["known-input", "value-error", "mutated-value-error"])
async def test_callback_failure_guarantees_are_host_owned_and_preserve_causes(fault: str) -> None:
    """Only explicit callback guarantees can certify no acceptance occurred.

    Earlier cases fail before callback entry; they cannot catch arbitrary ValueError
    being mislabeled correctable after a callback has installed state, or a known
    input outage losing its cause and inviting selector corrections.
    """
    installed: list[Any] = []
    original = FileNotFoundError("private-captured-input") if fault == "known-input" else ValueError("private-token")

    def accept(value: dict[str, Any]) -> dict[str, Any]:
        if fault == "known-input":
            raise HostToolFatal(
                "Frozen input for target.py is unavailable; TOKEN=callback-secret-123", code="input_unavailable"
            ) from original
        if fault == "mutated-value-error":
            installed.append(value)
        raise original

    binding = HostToolBinding(deadline=110.0, accept=accept)
    async with _endpoint(binding) as client:
        assert (await _ready(client))["ready"]
        response = await _submit(client, "terminal", _RESULT)
        preacceptance = fault == "known-input"
        assert binding.possibly_accepted is not preacceptance and not binding.accepted and not binding.authority_open
        assert response["outcome"] == ("fatal" if preacceptance else "indeterminate")
        assert response["code"] == ("input_unavailable" if preacceptance else "callback_failed")
        if not preacceptance:
            assert "do not resubmit" in response["error"]
        assert "private-" not in response["error"] and "callback-secret" not in response["error"]
        assert len(response["error"].encode()) <= 1024
        assert binding.fatal_error is not None and binding.fatal_error.__cause__ is original
    with pytest.raises(HostToolFatal):
        async with binding.attempt(HostToolEndpoint):
            pytest.fail("terminal callback outcome must not reopen")
    assert installed == ([_RESULT] if fault == "mutated-value-error" else []) and binding.cleanup_complete


@pytest.mark.parametrize("order", ["closure-first", "deadline-first", "acceptance-first"])
async def test_acceptance_and_authority_closure_have_one_synchronous_order(
    monkeypatch: pytest.MonkeyPatch, order: str,
) -> None:
    """Closure/expiry deny mutation, while accepted work survives closure and duplicate callbacks.

    Native process success cannot prove which operation won this boundary; the
    host callback owner must enforce it independently of later native settlement.
    """
    fake = FakeClock(monotonic_value=100).install(monkeypatch)
    binding, installed = _binding()
    binding.configure_schema(_SCHEMA)
    async with binding.attempt(HostToolEndpoint):
        binding.admit("terminal", NATIVE_SUBMIT, _RESULT, terminal=True)
        if order == "acceptance-first":
            assert binding.submit("terminal", _RESULT) == _RESULT
            binding.close_authority()
            fake.advance(10)
            assert binding.submit("terminal", _RESULT) == _RESULT
            with pytest.raises(HostToolFatal, match="closed|expired"):
                binding.submit("different-terminal", _RESULT)
        else:
            if order == "closure-first":
                binding.close_authority()
            else:
                fake.advance(10)
            with pytest.raises(HostToolFatal, match="closed|expired"):
                binding.submit("terminal", _RESULT)
    assert installed == ([_RESULT] if order == "acceptance-first" else [])
    assert binding.accepted is (order == "acceptance-first") and binding.calls == 1
    assert not binding.authority_open and not binding.native_settled and binding.cleanup_complete


async def test_oversized_canonical_result_cannot_be_truncated_into_native_success(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """An unexpected oversized callback result preserves uncertain acceptance and forbids replay.

    Source payload bounds run before admission; they do not protect a faulty
    trusted callback or prove the transport never presents a truncated success.
    """
    monkeypatch.setattr(policy, "_MAX_RESULT_BYTES", 512)
    calls: list[Any] = []

    def accept(value: Any) -> dict[str, Any]:
        calls.append(value)
        return {"result": "界" * 300}

    binding = HostToolBinding(deadline=110.0, accept=accept)
    binding.configure_schema(_SCHEMA)
    async with binding.attempt(HostToolEndpoint):
        binding.admit("terminal", NATIVE_SUBMIT, _RESULT, terminal=True)
        with pytest.raises(HostToolFatal, match="invalid canonical result"):
            binding.submit("terminal", _RESULT)
        assert binding.possibly_accepted and not binding.accepted and not binding.authority_open
        with pytest.raises(HostToolFatal, match="invalid canonical result"):
            binding.submit("terminal", _RESULT)
    with pytest.raises(HostToolFatal, match="invalid canonical result"):
        async with binding.attempt(HostToolEndpoint):
            pytest.fail("uncertain acceptance must not reopen")
    assert calls == [_RESULT] and binding.cleanup_complete


async def test_retired_endpoint_cannot_serve_or_revoke_a_retry() -> None:
    """A retired attempt's endpoint stops serving, and a retry's fresh endpoint accepts normally."""
    binding, installed = _binding()
    binding.configure_schema(_SCHEMA)
    async with binding.attempt(lambda b: McpHostEndpoint(b, native_owner="Pi")) as retired:
        async with httpx.AsyncClient(base_url=retired.url, trust_env=False, timeout=30,
                                     headers={"Authorization": "Bearer " + retired.token}) as client:
            assert (await _ready(client))["ready"]
            binding.close_attempt()
            stale = await client.post("/call", json={"id": "stale", "name": NATIVE_SUBMIT, "arguments": _RESULT,
                                                     "terminal": True})
            assert stale.status_code == 404 and binding.calls == 0
    assert not binding.closed and binding.fatal_error is None
    async with _endpoint(binding) as client:
        assert (await _ready(client))["ready"]
        retired.fatal("late fault on the retired endpoint", code="invalid_frame")
        assert binding.authority_open  # no late fault revoked the retry
        _accepted(await _submit(client, "retry", _RESULT))
    assert installed == [_RESULT] and binding.calls == 1 and binding.cleanup_complete


async def test_correctable_callback_keeps_its_code_and_accepts_only_the_correction() -> None:
    """Callback-authored correction details survive binding and transport intact.

    Schema errors originate in the binding, and terminal-callback tests never
    reach another accepted submission; neither catches reconstructing a callback
    rejection with a generic code or forbidding an ordinary semantic correction.
    """
    installed: list[Any] = []
    rejected = 0

    def accept(value: dict[str, Any]) -> dict[str, Any]:
        nonlocal rejected
        if rejected < 2:
            rejected += 1
            raise HostToolRejected("target.py judgment: add the required explanation; "
                                   "Authorization: Bearer callback-secret-123", code="missing_judgment")
        installed.append(value)
        return value

    binding = HostToolBinding(deadline=110.0, accept=accept)
    async with _endpoint(binding) as client:
        assert (await _ready(client))["ready"]
        binding.admit("direct", NATIVE_SUBMIT, _RESULT, terminal=True)
        with pytest.raises(HostToolRejected) as direct:
            binding.submit("direct", _RESULT)
        assert direct.value.code == "missing_judgment"
        response = await _submit(client, "invalid", _RESULT)
        assert response["is_error"] is True and "target.py judgment" in response["content"][0]
        assert "callback-secret" not in response["content"][0] and "REDACTED" in response["content"][0]
        assert binding.authority_open and not binding.possibly_accepted and installed == []
        assert _accepted(await _submit(client, "corrected", _RESULT)) == _RESULT
    assert installed == [_RESULT] and binding.calls == 3 and binding.rejections == 2 and binding.cleanup_complete


_LOOKUP_SCHEMA = {"type": "object", "additionalProperties": False,
                  "properties": {"target_id": {"type": "string"}}}


def _lookup_binding(callback: Any, *, mutating: bool = False, **kwargs: Any) -> HostToolBinding:
    return HostToolBinding(deadline=110.0, accept=lambda value: value,
                           host_tools={"review_source": HostTool(_LOOKUP_SCHEMA, callback, mutating)}, **kwargs)


async def _lookup_ready(client: httpx.AsyncClient, **extra: Any) -> dict[str, Any]:
    return await _ready(client, host_tools={"review_source": _LOOKUP_SCHEMA}, **extra)


async def test_http_host_tool_call_serves_each_identity_once() -> None:
    """A host tool is served once per native identity; its frozen bytes stay a separate block."""
    served: list[Any] = []

    def lookup(arguments: dict[str, Any]) -> dict[str, Any]:
        served.append(arguments)
        return {"target_id": arguments["target_id"], "content": "exact\n\"bytes\""}

    binding = _lookup_binding(lookup)
    async with _endpoint(binding) as client:
        assert (await _lookup_ready(client))["ready"] is True
        call = {"id": "lookup", "name": "review_source", "arguments": {"target_id": "t1"}}
        response = (await client.post("/call", json=call)).json()
        assert response["is_error"] is False and response["content"][1] == "exact\n\"bytes\""
        assert json.loads(response["content"][0])["capacity"]["remaining_s"] > 0
        replay = (await client.post("/call", json=call)).json()
        assert replay["outcome"] == "fatal" and replay["code"] == "native_correlation"
        assert not binding.authority_open
    assert served == [{"target_id": "t1"}]


@pytest.mark.parametrize("mutating", [False, True], ids=["read-only", "mutating"])
async def test_http_host_tool_unexpected_failure_is_indeterminate_only_when_mutating(mutating: bool) -> None:
    """An unexpected callback failure prohibits replay only for a mutating host tool.

    Terminal callback tests cover submission only; they cannot catch a host call
    presenting a possibly installed batch admission as a fatal preacceptance outcome.
    """
    invoked: list[dict[str, Any]] = []

    def broken(arguments: dict[str, Any]) -> dict[str, Any]:
        invoked.append(arguments)
        raise ValueError("private-token")

    binding = _lookup_binding(broken, mutating=mutating)
    async with _endpoint(binding) as client:
        assert (await _lookup_ready(client))["ready"]
        call = {"id": "x", "name": "review_source", "arguments": {"target_id": "t1"}}
        response = (await client.post("/call", json=call)).json()
        replay = (await client.post("/call", json={**call, "id": "y"})).json()
    assert response["outcome"] == ("indeterminate" if mutating else "fatal")
    assert response["code"] == "callback_failed" and "private-token" not in response["error"]
    assert binding.fatal_error is not None and binding.fatal_error.preacceptance is not mutating
    assert not binding.authority_open and replay["outcome"] in {"fatal", "indeterminate"}
    assert invoked == [{"target_id": "t1"}]


@pytest.mark.parametrize("case", ["unavailable", "host-schema"])
async def test_http_readiness_refuses_native_limits_or_host_schemas_before_provider_work(case: str) -> None:
    """Readiness refuses undeclared native limits, or a drifted host tool, before any admission."""
    binding = _lookup_binding(lambda value: value,
                              native_requirement=NativeCapacityRequirement(largest_tool_result_bytes=90_000,
                                                                           submission_bytes=30_000))
    binding.prompt_bytes = 3_000
    limits: dict[str, Any] = {"model": {}}
    async with _endpoint(binding) as client:
        if case == "host-schema":
            response = await _ready(client, host_tools={"review_source": {"type": "object"}}, native_limits=limits)
            assert response["code"] == "native_readiness"
        else:
            response = await _lookup_ready(client, native_limits=limits)
            assert response["outcome"] == "fatal" and response["code"] == "native_capacity"
            assert binding.native_limits is not None
            assert binding.native_limits["keep_recent_tokens_source"] == "pi_1.6.0_default"
            # 41,000 prompt/result/submission tokens plus Pi's default compaction allowances.
            assert binding.native_limits["required_context_tokens"] == 41_000 + 16_384 + 20_000
        admitted = (await client.post("/admit", json={"id": "late", "name": "read"})).json()
        assert admitted["outcome"] == "fatal" and not binding.authority_open
    assert binding.calls == 0


@pytest.mark.parametrize("case", [
    "protected", "denial-bound", "rejection-bound", "uncorrelated", "host-call", "unprotected"])
async def test_http_parallel_batch_cannot_consume_the_protected_submission_start(case: str) -> None:
    """With 95 of 96 starts charged, a two-member batch is denied and submission stays possible.

    Before the protected slot, member 1 took start 96 and member 2 was fatal, so the
    final batch could never be submitted. Existing allowance tests admit one call at a
    time and only prove that over-limit starts close authority; they miss an endpoint
    that charges or fatally rejects a correctable denial, renews remaining capacity,
    loops on denials forever, or changes the unprotected deep-review behavior. A final
    submission rejected on the reserved start used to be fatal, losing the whole batch;
    it is refunded and correctable under the same bound as the denials. That refund was
    also given to a rejection that was not the final submission's own.
    """
    installed: list[Any] = []
    invalid = {**_RESULT, "verdict": "invalid"}
    def accept(value: dict[str, Any]) -> dict[str, Any]:
        if value == invalid:
            raise HostToolRejected("verdict: choose complete")
        installed.append(value)
        return value
    binding = HostToolBinding(budget=BudgetLedger("review", deadline=110.0, limit=96), accept=accept,
                              host_tools={"review_source": HostTool(_LOOKUP_SCHEMA, lambda value: value)},
                              protected_submission=case != "unprotected")
    async with _endpoint(binding) as client:
        assert (await _lookup_ready(client))["ready"] is True
        for index in range(95):
            binding.admit(f"read-{index}", "read" if index else "review_source", None)
        members = [(await client.post("/admit", json={"id": f"member-{name}", "name": name})).json()
                   for name in ("read", "grep")]
        if case == "unprotected":
            assert members[0] == {"allowed": True}
            assert members[1]["outcome"] == "fatal" and members[1]["code"] == "capacity_exhausted"
            assert not binding.authority_open and binding.calls == 97
            assert binding.budget.charged == 96
            return
        for member in members:
            assert member["outcome"] == "correctable"
            assert member["code"] == "capacity_protected" and "reserved for structured_output" in member["error"]
        assert binding.authority_open and binding.fatal_error is None
        assert (binding.calls, binding.denied_starts, binding.budget.charged) == (97, 2, 95)
        assert binding.remaining_tool_calls == 1
        assert binding.capacity()["protected_submission_calls"] == 1 and binding.capacity()["denied_starts"] == 2
        if case in {"uncorrelated", "host-call"}:
            # Only a final submission's own start is refunded. One refused at its admission is,
            with pytest.raises(HostToolRejected, match="Invalid structured_output arguments"):
                binding.admit("unkeyable", NATIVE_SUBMIT, float("nan"), terminal=True)
            assert (binding.remaining_tool_calls, binding.budget.charged) == (1, 95)
            # but while the next one is admitted and pending, a rejection that is not its own stays fatal
            # and refunds nothing: a submission matching no admitted call, or an earlier host tool's call.
            binding.admit("final", NATIVE_SUBMIT, invalid, terminal=True)
            with pytest.raises(HostToolFatal, match="no calls remain for correction"):
                if case == "uncorrelated":
                    binding.submit("stray", float("nan"))
                else:
                    binding.call("read-0", "review_source", {"undeclared": 1})
            assert binding.budget.charged == 96
            return
        if case != "protected":
            # Denied starts and rejected final submissions share the one bound, whichever event passes it.
            for index in range(policy.PROTECTED_DENIAL_LIMIT - 2):
                with pytest.raises(HostToolRejected):
                    # The last event inside the bound is of the kind that then passes it. A denied
                    # structured_output that is not the sole final call counts as a submission start too.
                    if index % 2 == (case == "denial-bound"):
                        binding.admit(f"retry-{index}", NATIVE_SUBMIT, None)
                    else:
                        binding.admit(f"final-{index}", NATIVE_SUBMIT, invalid, terminal=True)
                        binding.submit(f"final-{index}", invalid)
            assert (binding.remaining_tool_calls, binding.budget.charged) == (1, 95)
            assert binding.submissions == policy.PROTECTED_DENIAL_LIMIT - 2
            if case == "rejection-bound":
                final = await _submit(client, "one-too-many", invalid)
                assert "no calls remain for correction" in final["error"] and "choose complete" in final["error"]
            else:
                final = (await client.post("/admit", json={"id": "one-too-many", "name": "read"})).json()
            assert final["outcome"] == "fatal" and final["code"] == "capacity_exhausted"
            assert not _authority_open(binding) and binding.denied_starts == policy.PROTECTED_DENIAL_LIMIT + 1
            assert binding.budget.charged == 95 + (case == "rejection-bound") and installed == []
            return
        response = await _submit(client, "rejected", invalid)
        # The reserved start is kept: the charge is refunded and the rejection stays correctable.
        assert response["is_error"] is True and "choose complete" in response["content"][0]
        assert _authority_open(binding)
        assert (binding.remaining_tool_calls, binding.denied_starts, binding.budget.charged) == (1, 3, 95)
        assert _accepted(await _submit(client, "submit", _RESULT)) == _RESULT
        # Neither the refunded start nor the two denials stays charged: only the accepted submission is.
        assert (binding.budget.charged, binding.remaining_tool_calls) == (96, 0)
        extra = (await client.post("/admit", json={"id": "extra", "name": "read"})).json()
        # Acceptance ended the assignment: a later start is denied, never charged or failed.
        assert extra["outcome"] == "correctable" and extra["code"] == "authority_closed"
        assert not _authority_open(binding) and binding.accepted and binding.fatal_error is None
    assert installed == [_RESULT] and binding.calls == 99 and binding.denied_starts == 3

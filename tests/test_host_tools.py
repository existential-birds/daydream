"""Native review admission authority and bounded callbacks at their HTTP owner."""

from __future__ import annotations

import asyncio
import json
import threading
from contextlib import asynccontextmanager
from typing import TYPE_CHECKING, Annotated, Unpack

import anyio
import httpx
import pytest
from pydantic import Field, JsonValue, ValidationError

from daydream import host_tools as policy
from daydream.backends.host_endpoint import McpHostEndpoint
from daydream.host_tool_state import MAX_REJECTION_BYTES, rejection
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
from daydream.review_budget import BudgetLedger, ReasonCode, reason_for_exception
from tests.harness.fake_clock import FakeClock

if TYPE_CHECKING:
    from collections.abc import AsyncIterator, Callable

    from daydream.host_tool_state import BindingOptions

type Json = dict[str, JsonValue]


class _Claim(StrictModel):
    title: str


class _Result(StrictModel):
    verdict: str
    findings: list[_Claim]


class _Lookup(StrictModel):
    target_id: str


def _validation_error(model: type[StrictModel], payload: Json) -> ValidationError:
    with pytest.raises(ValidationError) as raised:
        model.model_validate(payload)
    return raised.value


def _assert_validation_rejection_packing() -> None:
    """Validation rejections pack whole details within MAX_REJECTION_BYTES and fall back cleanly."""
    p300, p450 = "^" + "a" * 300 + "$", "^" + "a" * 450 + "$"
    p_expand_pair = "^" + "/Users/a/" * 10 + "b" * 350 + "$"
    p_expand_single = "^" + "/Users/a/" * 10 + "x" * 850 + "$"

    class _Five(StrictModel):
        f0: str
        f1: str
        f2: str
        f3: str
        f4: str

    class _Wide(StrictModel):
        f0: Annotated[str, Field(pattern=p300)]
        f1: Annotated[str, Field(pattern=p300)]
        f2: Annotated[str, Field(pattern=p300)]
        f3: Annotated[str, Field(pattern=p300)]

    class _RedactPair(StrictModel):
        f0: Annotated[str, Field(pattern=p450)]
        f1: Annotated[str, Field(pattern=p_expand_pair)]

    class _Oversized(StrictModel):
        a: Annotated[str, Field(pattern="^" + "a" * 1050 + "$")]

    class _ShrinkOversized(StrictModel):
        a: Annotated[str, Field(pattern="^/Users/" + "u" * 1050 + "$")]

    class _RedactSingle(StrictModel):
        a: Annotated[str, Field(pattern=p_expand_single)]

    five = str(rejection("tool", _validation_error(_Five, {})))
    assert five == ('Invalid tool arguments at $["f0"]: Field required; $["f1"]: Field required; '
                    '$["f2"]: Field required; $["f3"]: Field required; +1 more')
    wide = str(rejection("tool", _validation_error(_Wide, {"f0": "x", "f1": "x", "f2": "x", "f3": "x"})))
    assert wide == (f'Invalid tool arguments at $["f0"]: String should match pattern {p300!r}; '
                    f'$["f1"]: String should match pattern {p300!r}; +2 more')
    pair = str(rejection("tool", _validation_error(_RedactPair, {"f0": "x", "f1": "x"})))
    assert pair == f'Invalid tool arguments at $["f0"]: String should match pattern {p450!r}; +1 more'
    small_err = _validation_error(_Lookup, {})
    assert str(rejection("tool", _validation_error(_Oversized, {"a": "x"}))) == "Invalid tool arguments"
    assert str(rejection("tool", _validation_error(_ShrinkOversized, {"a": "x"}))) == "Invalid tool arguments"
    assert str(rejection("tool", _validation_error(_RedactSingle, {"a": "x"}))) == "Invalid tool arguments"
    assert str(rejection("x" * MAX_REJECTION_BYTES, small_err)) == "Invalid arguments"
    assert str(rejection("/Users/a/" * 50, small_err)) == "Invalid arguments"
    assert all(len(text.encode()) <= MAX_REJECTION_BYTES for text in (five, wide, pair))


_SCHEMA: Json = strict_model_schema(_Result)
_LOOKUP: Json = strict_model_schema(_Lookup)
_RESULT: Json = {"verdict": "complete", "findings": []}
_INVALID: Json = {**_RESULT, "verdict": "invalid"}


@pytest.fixture(autouse=True)
def _freeze_clock(monkeypatch: pytest.MonkeyPatch) -> FakeClock:
    return FakeClock(monotonic_value=100.0).install(monkeypatch)


def _acceptor(installed: list[Json], *,
              reject: Callable[[Json], str | None] = lambda _: None) -> Callable[[Json], Json]:
    """Validate with Pydantic, reject ``reject``'s semantic correction, else install the value."""
    def accept(value: Json) -> Json:
        _Result.model_validate(value)
        if (correction := reject(value)) is not None:
            raise HostToolRejected(correction)
        installed.append(value)
        return value
    return accept


def _binding(installed: list[Json], **options: Unpack[BindingOptions]) -> HostToolBinding:
    return HostToolBinding(accept=_acceptor(installed), deadline=110.0, **options)


@asynccontextmanager
async def _endpoint(binding: HostToolBinding, schema: Json = _SCHEMA) -> AsyncIterator[httpx.AsyncClient]:
    binding.configure_schema(schema)
    async with binding.attempt(lambda b: McpHostEndpoint(b, native_owner="Pi")) as server, _client(server) as client:
        yield client


def _client(server: McpHostEndpoint) -> httpx.AsyncClient:
    return httpx.AsyncClient(base_url=server.url, trust_env=False, timeout=30,
                             headers={"Authorization": "Bearer " + server.token})


async def _post(client: httpx.AsyncClient, path: str, body: object) -> Json:
    response: Json = (await client.post(path, content=json.dumps(body).encode())).json()
    return response


async def _ready(client: httpx.AsyncClient, schema: Json = _SCHEMA, *, lookup: Json | None = None,
                 native_limits: Json | None = None) -> Json:
    schemas: Json = {NATIVE_SUBMIT: schema}
    if lookup is not None:
        schemas["review_source"] = lookup
    return await _post(client, "/ready", {"schemas": schemas} | ({} if native_limits is None else
                                                                 {"native_limits": native_limits}))


async def _submit(client: httpx.AsyncClient, call_id: str, arguments: object) -> Json:
    return await _post(client, "/call", {"id": call_id, "name": NATIVE_SUBMIT, "arguments": arguments,
                                         "terminal": True})


def _text(response: Json) -> str:
    content = response["content"]
    assert isinstance(content, list)
    return str(content[0])


def _accepted(response: Json) -> JsonValue:
    assert response["is_error"] is False, response
    value: JsonValue = json.loads(_text(response))
    return value


@pytest.mark.parametrize("fault", ["json", "frame", "depth", "argument-bytes", "unauthorized", "get",
                                   "unicode-argument", "unicode-id"])
async def test_http_admission_bounds_reject_before_acceptance(fault: str) -> None:
    """Malformed frames fail the binding; credentials refuse; payload bounds stay correctable."""
    installed: list[Json] = []
    binding = _binding(installed)
    frame: Json = {"id": fault, "name": NATIVE_SUBMIT, "arguments": _RESULT, "terminal": True}
    overrides: dict[str, Json] = {
        "argument-bytes": {"arguments": {"verdict": "x" * policy.MAX_ARGUMENT_BYTES, "findings": []}},
        "unicode-argument": {"arguments": {"verdict": "\ud800", "findings": []}}, "unicode-id": {"id": "\ud800"}}
    frame |= overrides.get(fault, {})
    content = {"json": b"{broken", "frame": b"x" * (policy.MAX_FRAME_BYTES + 1),
               "depth": b"[" * 100_000 + b"]" * 100_000}.get(fault, json.dumps(frame).encode())
    headers = {"Authorization": "Bearer wrong"} if fault == "unauthorized" else None
    async with _endpoint(binding) as client:
        assert (await _ready(client))["ready"]
        response = await (client.get("/call") if fault == "get" else
                          client.post("/call", content=content, headers=headers))
        if fault in {"unauthorized", "get"}:
            assert (response.status_code, binding.calls, binding.authority_open) == (
                {"unauthorized": 403, "get": 405}[fault], 0, True)
        elif fault in {"json", "frame", "depth", "unicode-id"}:
            assert (response.json()["outcome"], binding.authority_open) == ("fatal", False)
        else:
            body = response.json()
            assert (body["is_error"], binding.authority_open, binding.calls) == (True, True, 1)
            assert ("entire" if fault == "argument-bytes" else "UTF-8") in body["content"][0]
    assert (installed, binding.accepted, binding.cleanup_complete) == ([], False, True)


async def test_binding_charges_one_ledger_that_only_a_refund_renews() -> None:
    """Admissions charge the invocation ledger and its parent; only a refund renews calls, never time.

    Invalid terminal calls still spend, a retry's transport cannot renew, over-limit starts are
    observed but never charged.
    """
    parent = BudgetLedger("committed", deadline=110.0, limit=5)
    ledger = parent.carve("committed:discovery", limit=2)
    installed: list[Json] = []
    binding = HostToolBinding(accept=_acceptor(installed), budget=ledger)
    binding.configure_schema(_SCHEMA)
    snapshot = ledger.dispatch()
    async with binding.attempt(HostToolEndpoint):
        with pytest.raises(HostToolRejected, match="alone"):
            binding.admit("mixed", NATIVE_SUBMIT, _RESULT, terminal=False)
        binding.admit("ordinary", "read", {"path": "/source"})
    assert (ledger.charged, parent.charged, ledger.remaining_tool_calls) == (2, 2, 0)
    async with binding.attempt(HostToolEndpoint):
        with pytest.raises(HostToolCallBudgetExceeded, match="allocation exhausted") as exhausted:
            binding.admit("corrected", NATIVE_SUBMIT, _RESULT, terminal=True)
        with pytest.raises(HostToolCallBudgetExceeded, match="allocation exhausted") as repeated:
            binding.submit("corrected", _RESULT)
        assert repeated.value is exhausted.value
    assert (binding.calls, ledger.charged, parent.charged, installed) == (3, 2, 2, [])
    ledger.refund(snapshot)
    assert (ledger.charged, parent.charged, parent.remaining_tool_calls, binding.deadline) == (0, 0, 5, 110.0)


async def test_http_operator_grants_are_frozen_and_retries_only_narrow_them() -> None:
    """Caller mutation or a retry's widened grant cannot authorize an ungranted native start."""
    grants = {"read", NATIVE_SUBMIT}
    installed: list[Json] = []
    binding = _binding(installed, allowed_tools=grants)
    grants.add("write")
    async with _endpoint(binding) as client:
        assert (await _ready(client))["ready"]
        rejected = await _post(client, "/admit", {"id": "write", "name": "write"})
        assert (rejected["outcome"], rejected["code"]) == ("correctable", "permission_denied")
    binding.restrict(allowed_tools=frozenset({NATIVE_SUBMIT}))
    binding.restrict(allowed_tools=frozenset({"read", "write", NATIVE_SUBMIT}))
    async with _endpoint(binding) as client:
        assert (await _ready(client))["ready"]
        assert (await _post(client, "/admit", {"id": "read", "name": "read"}))["code"] == "permission_denied"
        assert (binding.authority_open, installed) == (True, [])
        _accepted(await _submit(client, "submit", _RESULT))
    assert (installed, binding.calls, binding.rejections) == ([_RESULT], 3, 2)


@pytest.mark.parametrize(("arguments", "expected"), [
    ({"verdict": "complete", "findings": False}, '$["findings"]: Input should be a valid list'),
    (_INVALID, "required judgment"), ({"verdict": "\ud800", "findings": []}, "UTF-8"), (42, "JSON object"),
    (_RESULT, None),
], ids=["schema", "semantic", "unicode", "non-object", "none"])
async def test_last_available_native_call_cannot_invite_an_impossible_correction(arguments: Json,
                                                                                 expected: str | None) -> None:
    """The final call accepts valid output, or a bounded, redacted rejection ends the allowance."""
    if arguments == {"verdict": "complete", "findings": False}:
        _assert_validation_rejection_packing()
    installed: list[Json] = []
    correction = ('target "target.py": add the required judgment; Authorization: Bearer callback-secret-123; '
                  + "é" * 1024)
    binding = HostToolBinding(budget=BudgetLedger("review", deadline=110.0, limit=1),
                              accept=_acceptor(installed, reject=lambda v: correction if v == _INVALID else None))
    async with _endpoint(binding) as client:
        assert (await _ready(client))["ready"]
        response = await _submit(client, "last", arguments)
        if expected is None:
            assert (_accepted(response), installed, binding.fatal_error) == (_RESULT, [_RESULT], None)
            return
        error = str(response["error"])
        assert (response["outcome"], response["code"], binding.authority_open) == ("fatal", "capacity_exhausted", False)
        assert ("no calls remain" in error, expected in error, "callback-secret" in error) == (True, True, False)
        assert len(error.encode()) <= 1024
        assert (installed, binding.possibly_accepted) == ([], False)
        assert isinstance(binding.fatal_error, HostToolCallBudgetExceeded)
        assert (await _submit(client, "retry", _RESULT))["code"] == "capacity_exhausted"
    assert (binding.calls, binding.cleanup_complete) == (1, True)


@pytest.mark.parametrize("fault", ["duplicate-start", "unmatched-submit", "changed-submit"])
async def test_broken_native_correlation_is_terminal_without_acceptance(fault: str) -> None:
    """Reusing an identity or changing arguments after admission cannot be repaired by resubmitting."""
    installed: list[Json] = []
    binding = _binding(installed)
    binding.configure_schema(_SCHEMA)
    attempts: dict[str, Callable[[], object]] = {
        "duplicate-start": lambda: binding.admit("terminal", NATIVE_SUBMIT, _RESULT, terminal=True),
        "unmatched-submit": lambda: binding.submit("foreign", _RESULT),
        "changed-submit": lambda: binding.submit("terminal", _INVALID)}
    async with binding.attempt(HostToolEndpoint):
        binding.admit("terminal", NATIVE_SUBMIT, _RESULT, terminal=True)
        with pytest.raises(HostToolFatal, match="cannot resolve") as raised:
            attempts[fault]()
        assert (raised.value.code, binding.authority_open, binding.possibly_accepted) == (
            "native_correlation", False, False)
    assert (installed, binding.calls, binding.cleanup_complete) == ([], 1, True)


@pytest.mark.parametrize("fault", ["known-input", "value-error", "mutated-value-error"])
async def test_callback_failure_guarantees_are_host_owned_and_preserve_causes(fault: str) -> None:
    """Only a callback's explicit fatal certifies no acceptance; any other failure prohibits replay."""
    installed: list[Json] = []
    original = FileNotFoundError("private-captured-input") if fault == "known-input" else ValueError("private-token")

    def accept(value: Json) -> Json:
        if fault == "known-input":
            raise HostToolFatal("Frozen input for target.py is unavailable; TOKEN=callback-secret-123",
                                code="input_unavailable") from original
        if fault == "mutated-value-error":
            installed.append(value)
        raise original

    binding = HostToolBinding(deadline=110.0, accept=accept)
    preacceptance = fault == "known-input"
    async with _endpoint(binding) as client:
        assert (await _ready(client))["ready"]
        response = await _submit(client, "terminal", _RESULT)
        error = str(response["error"])
        assert (binding.possibly_accepted, binding.accepted, binding.authority_open) == (not preacceptance, False,
                                                                                         False)
        assert (response["outcome"], response["code"]) == (("fatal", "input_unavailable") if preacceptance else
                                                          ("indeterminate", "callback_failed"))
        assert ("private-" in error, "callback-secret" in error, "do not resubmit" in error) == (
            False, False, not preacceptance)
        assert binding.fatal_error is not None
        assert binding.fatal_error.__cause__ is original
    with pytest.raises(HostToolFatal):
        async with binding.attempt(HostToolEndpoint):
            pytest.fail("terminal callback outcome must not reopen")
    assert installed == ([_RESULT] if fault == "mutated-value-error" else [])


@pytest.mark.parametrize("order", ["deadline-first", "acceptance-first"])
async def test_acceptance_and_authority_closure_have_one_synchronous_order(
    monkeypatch: pytest.MonkeyPatch, order: str,
) -> None:
    """Expiry denies mutation; accepted work survives closure and replays only its own identity."""
    fake, installed = FakeClock(monotonic_value=100).install(monkeypatch), list[Json]()
    binding = _binding(installed)
    binding.configure_schema(_SCHEMA)
    accepted = order == "acceptance-first"
    async with binding.attempt(HostToolEndpoint):
        binding.admit("terminal", NATIVE_SUBMIT, _RESULT, terminal=True)
        if accepted:
            assert binding.submit("terminal", _RESULT) == _RESULT
            binding.close_authority()
        fake.advance(10)
        assert not accepted or binding.submit("terminal", _RESULT) == _RESULT
        with pytest.raises(HostToolFatal, match=r"closed|expired"):
            binding.submit("other" if accepted else "terminal", _RESULT)
    assert (installed, binding.accepted, binding.calls) == ([_RESULT] if accepted else [], accepted, 1)


async def test_oversized_canonical_result_cannot_be_truncated_into_native_success(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """An oversized callback result keeps acceptance uncertain and forbids replay or a retry."""
    monkeypatch.setattr(policy, "MAX_RESULT_BYTES", 512)
    calls: list[Json] = []

    def accept(value: Json) -> Json:
        calls.append(value)
        return {"result": "界" * 300}

    binding = HostToolBinding(deadline=110.0, accept=accept)
    binding.configure_schema(_SCHEMA)
    async with binding.attempt(HostToolEndpoint):
        binding.admit("terminal", NATIVE_SUBMIT, _RESULT, terminal=True)
        for _ in range(2):
            with pytest.raises(HostToolFatal, match="invalid canonical result"):
                binding.submit("terminal", _RESULT)
        assert (binding.possibly_accepted, binding.accepted, binding.authority_open) == (True, False, False)
    with pytest.raises(HostToolFatal, match="invalid canonical result"):
        async with binding.attempt(HostToolEndpoint):
            pytest.fail("uncertain acceptance must not reopen")
    assert calls == [_RESULT]


async def test_retired_endpoint_cannot_serve_or_revoke_a_retry() -> None:
    """A retired attempt's endpoint stops serving, and its late fault cannot revoke the retry."""
    installed: list[Json] = []
    binding = _binding(installed)
    binding.configure_schema(_SCHEMA)
    async with binding.attempt(lambda b: McpHostEndpoint(b, native_owner="Pi")) as retired, _client(retired) as client:
        assert (await _ready(client))["ready"]
        binding.close_attempt()
        stale = await client.post("/call", json={"id": "stale", "name": NATIVE_SUBMIT, "arguments": _RESULT,
                                                 "terminal": True})
        assert (stale.status_code, binding.calls) == (404, 0)
    assert (binding.closed, binding.fatal_error) == (False, None)
    async with _endpoint(binding) as client:
        assert (await _ready(client))["ready"]
        retired.fatal("late fault on the retired endpoint", code="invalid_frame")
        assert binding.authority_open
        _accepted(await _submit(client, "retry", _RESULT))
    assert (installed, binding.calls) == ([_RESULT], 1)


def _lookup_binding(callback: Callable[[Json], object], *, mutating: bool = False,
                    native_requirement: NativeCapacityRequirement | None = None) -> HostToolBinding:
    return HostToolBinding(deadline=110.0, accept=lambda value: value, native_requirement=native_requirement,
                           host_tools={"review_source": HostTool(_LOOKUP, callback, mutating)})


@pytest.mark.parametrize("case", ["unavailable", "host-schema"])
async def test_http_readiness_refuses_native_limits_or_host_schemas_before_provider_work(case: str) -> None:
    """Readiness refuses undeclared native limits, or a drifted host tool, before any admission."""
    binding = _lookup_binding(lambda value: value, native_requirement=NativeCapacityRequirement(
        largest_tool_result_bytes=90_000, submission_bytes=30_000))
    binding.prompt_bytes = 3_000
    async with _endpoint(binding) as client:
        response = await _ready(client, lookup={"type": "object"} if case == "host-schema" else _LOOKUP,
                                native_limits={"model": {}})
        if case == "host-schema":
            assert response["code"] == "native_readiness"
        else:
            assert (response["outcome"], response["code"]) == ("fatal", "native_capacity")
            assert binding.native_limits is not None
            # 41,000 prompt/result/submission tokens plus Pi's default compaction allowances.
            assert (binding.native_limits["keep_recent_tokens_source"],
                    binding.native_limits["required_context_tokens"]) == ("pi_1.10.0_default", 41_000 + 16_384 + 20_000)
        admitted = await _post(client, "/admit", {"id": "late", "name": "read"})
        assert (admitted["outcome"], binding.authority_open, binding.calls) == ("fatal", False, 0)


@asynccontextmanager
async def _reserved(installed: list[Json], *, protected: bool = True) -> AsyncIterator[
        tuple[HostToolBinding, httpx.AsyncClient]]:
    """95 of 96 starts charged, then a two-member parallel batch."""
    binding = HostToolBinding(budget=BudgetLedger("review", deadline=110.0, limit=96),
                              accept=_acceptor(installed, reject=lambda v: (
                                  "verdict: choose complete; TOKEN=callback-secret-123" if v == _INVALID else None)),
                              host_tools={"review_source": HostTool(_LOOKUP, _Lookup.model_validate)},
                              protected_submission=protected)
    async with _endpoint(binding) as client:
        assert (await _ready(client, lookup=_LOOKUP))["ready"] is True
        for index in range(95):
            binding.admit(f"read-{index}", "read" if index else "review_source", None)
        members = [await _post(client, "/admit", {"id": f"member-{name}", "name": name}) for name in ("read", "grep")]
        if protected:
            assert [(m["outcome"], m["code"]) for m in members] == [("correctable", "capacity_protected")] * 2
            assert "reserved for structured_output" in str(members[0]["error"])
            assert (binding.authority_open, binding.calls, binding.denied_starts, binding.budget.charged) == (
                True, 97, 2, 95)
        else:
            assert members[0] == {"allowed": True}
            assert (members[1]["code"], binding.authority_open, binding.budget.charged) == (
                "capacity_exhausted", False, 96)
        yield binding, client


def _pooled_binding(ledger: BudgetLedger, *, reject_once: bool = False) -> HostToolBinding:
    rejected = False

    def accept(value: Json) -> Json:
        nonlocal rejected
        if reject_once and not rejected:
            rejected = True
            raise HostToolRejected("fix field")
        return value

    binding = HostToolBinding(budget=ledger, accept=accept, protected_submission=True)
    binding.configure_schema(_SCHEMA)
    return binding


async def _assert_pooled_surplus_and_protection() -> None:
    """B=7, N=3: A reads twice, 3rd read denied while B/C queued, rejected last submit refunded, then B/C finish."""
    parent = BudgetLedger("committed:local", deadline=110.0, limit=7, start_floor=1)
    assert parent.carve_pool("committed:discovery", 4, minimum=2) is None
    a_led, b_led, c_led = parent.carve_pool("committed:discovery", 3, minimum=2) or []
    a_bind, b_bind, c_bind = _pooled_binding(a_led, reject_once=True), _pooled_binding(b_led), _pooled_binding(c_led)
    async with a_bind.attempt(HostToolEndpoint):
        assert (a_led.limit, a_led.remaining_tool_calls, b_led.remaining_tool_calls) == (None, 3, 3)
        a_bind.admit("a-r1", "read", None)
        assert (a_led.remaining_tool_calls, b_led.remaining_tool_calls, c_led.remaining_tool_calls) == (2, 3, 3)
        a_bind.admit("a-r2", "read", None)
        assert (a_led.remaining_tool_calls, b_led.remaining_tool_calls, c_led.remaining_tool_calls) == (1, 2, 2)
        with pytest.raises(HostToolRejected) as denied:
            a_bind.admit("a-r3", "read", None)
        assert (denied.value.code, a_led.charged, a_bind.denied_starts) == ("capacity_protected", 2, 1)
        a_bind.admit("a-sub1", NATIVE_SUBMIT, _RESULT, terminal=True)
        assert (a_led.remaining_tool_calls, b_led.remaining_tool_calls, c_led.remaining_tool_calls) == (0, 2, 2)
        with pytest.raises(HostToolRejected) as blocked:
            a_bind.admit("a-during", "read", None)
        assert (blocked.value.code, a_led.charged, a_bind.denied_starts) == ("capacity_protected", 3, 2)
        with pytest.raises(HostToolRejected, match="fix field"):
            a_bind.submit("a-sub1", _RESULT)
        assert (a_led.charged, a_led.remaining_tool_calls, a_bind.denied_starts) == (2, 1, 3)
        a_bind.admit("a-sub2", NATIVE_SUBMIT, _RESULT, terminal=True)
        assert a_bind.submit("a-sub2", _RESULT) == _RESULT
    a_led.release()
    for name, binding, led in (("b", b_bind, b_led), ("c", c_bind, c_led)):
        async with binding.attempt(HostToolEndpoint):
            binding.admit(f"{name}-r1", "read", None)
            with pytest.raises(HostToolRejected) as sib_denied:
                binding.admit(f"{name}-r2", "read", None)
            assert sib_denied.value.code == "capacity_protected"
            binding.admit(f"{name}-sub", NATIVE_SUBMIT, _RESULT, terminal=True)
            assert binding.submit(f"{name}-sub", _RESULT) == _RESULT
        led.release()
    assert (parent.charged, parent.remaining_tool_calls) == (7, 0)


async def _assert_pooled_race(first: str, second: str) -> None:
    """With B=7, N=3, let A and B each read once then race for the single surplus call in an explicit order."""
    parent = BudgetLedger("committed:local", deadline=110.0, limit=7, start_floor=1)
    la, lb, lc = parent.carve_pool("committed:discovery", 3, minimum=2) or []
    ledgers = {"A": la, "B": lb}
    bindings = {k: HostToolBinding(budget=v, accept=lambda x: x, protected_submission=True) for k, v in ledgers.items()}
    for binding in bindings.values():
        binding.configure_schema(_SCHEMA)
    both_read, first_done, second_tried = anyio.Event(), anyio.Event(), anyio.Event()
    reads_done, winners, denied_who = 0, list[str](), list[str]()

    async def racer(who: str) -> None:
        nonlocal reads_done
        async with bindings[who].attempt(HostToolEndpoint):
            bindings[who].admit(f"{who}-r1", "read", None)
            reads_done += 1
            if reads_done == 2:
                both_read.set()
            await both_read.wait()
            if who == second:
                await first_done.wait()
            try:
                bindings[who].admit(f"{who}-r2", "read", None)
                winners.append(who)
            except HostToolRejected as exc:
                denied_who.append(f"{who}:{exc.code}")
            if who == first:
                first_done.set()
                await second_tried.wait()
            else:
                second_tried.set()
            bindings[who].admit(f"{who}-sub", NATIVE_SUBMIT, _RESULT, terminal=True)
            bindings[who].submit(f"{who}-sub", _RESULT)
        ledgers[who].release()

    async with anyio.create_task_group() as group:
        group.start_soon(racer, "A")
        group.start_soon(racer, "B")
    assert (winners, denied_who, lc.remaining_tool_calls) == ([first], [f"{second}:capacity_protected"], 2)
    lc.release()


async def _assert_pooled_reclaim_and_floor() -> None:
    """Prove early reclaim, queued cancellation, ordinary invalid charge and B=6 floor."""
    p1 = BudgetLedger("committed:local", deadline=110.0, limit=7, start_floor=1)
    a1, b1, c1 = p1.carve_pool("committed:discovery", 3, minimum=2) or []
    a_bind = _pooled_binding(a1)
    async with a_bind.attempt(HostToolEndpoint):
        with pytest.raises(HostToolRejected, match="Submit structured_output alone"):
            a_bind.admit("a-ord", NATIVE_SUBMIT, _RESULT, terminal=False)
        assert (a1.charged, a_bind.denied_starts, a1.remaining_tool_calls) == (1, 0, 2)
        a_bind.admit("a-ok", NATIVE_SUBMIT, _RESULT, terminal=True)
        a_bind.submit("a-ok", _RESULT)
    a1.release()
    assert (b1.remaining_tool_calls, c1.remaining_tool_calls) == (3, 3)
    c1.release()
    assert b1.remaining_tool_calls == 5
    b1.release()

    p_early = BudgetLedger("committed:local", deadline=110.0, limit=7, start_floor=1)
    ea, eb, ec = p_early.carve_pool("committed:discovery", 3, minimum=2) or []
    assert ea.charge(terminal=True)
    ea.clear_held_terminal()
    ea.release()
    assert (eb.remaining_tool_calls, ec.remaining_tool_calls) == (4, 4)
    eb.release()
    ec.release()

    p_floor = BudgetLedger("committed:local", deadline=110.0, limit=6, start_floor=1)
    for idx, led in enumerate(p_floor.carve_pool("committed:discovery", 3, minimum=2) or []):
        bind = _pooled_binding(led)
        async with bind.attempt(HostToolEndpoint):
            bind.admit(f"r-{idx}", "read", None)
            with pytest.raises(HostToolRejected) as exc_info:
                bind.admit(f"r2-{idx}", "read", None)
            assert exc_info.value.code == "capacity_protected"
            bind.admit(f"s-{idx}", NATIVE_SUBMIT, _RESULT, terminal=True)
            bind.submit(f"s-{idx}", _RESULT)
        led.release()
    assert (p_floor.charged, p_floor.remaining_tool_calls) == (6, 0)


async def _assert_pooled_exhaustion_and_concurrent_release() -> None:
    """Zero spendable fails closed as capacity_exhausted; rejected last submit restores reservation after release."""
    empty = HostToolBinding(budget=BudgetLedger("empty", deadline=110.0, limit=0),
                            accept=lambda x: x, protected_submission=True)
    async with empty.attempt(HostToolEndpoint):
        with pytest.raises(HostToolCallBudgetExceeded) as exhausted:
            empty.admit("r0", "read", None)
        assert (exhausted.value.code, empty.authority_open) == ("capacity_exhausted", False)

    p_rel = BudgetLedger("committed:local", deadline=110.0, limit=7, start_floor=1)
    sa, sb, sc = p_rel.carve_pool("committed:discovery", 3, minimum=2) or []
    a4 = _pooled_binding(sa, reject_once=True)
    async with a4.attempt(HostToolEndpoint):
        a4.admit("r1", "read", None)
        a4.admit("r2", "read", None)
        a4.admit("sub", NATIVE_SUBMIT, _RESULT, terminal=True)
        sb.release()
        with pytest.raises(HostToolRejected, match="fix field"):
            a4.submit("sub", _RESULT)
        # Refund restored A's reservation: total remaining is 5 (7 - 2), so C sees 4 (5 - A's 1).
        assert (sa.charged, sa.remaining_tool_calls, sc.remaining_tool_calls) == (2, 3, 4)
        assert sa.refund_held_terminal() is False
    with pytest.raises(ValueError, match="nested pool"):
        sa.carve_pool("nested", 2, minimum=2)
    sa.release()
    sc.release()
    with pytest.raises(ValueError, match="released"):
        sa.transfer("late")
    with pytest.raises(ValueError, match="at least 1"):
        p_rel.carve_pool("bad", 2, minimum=0)
    assert p_rel.carve_pool("empty", 0, minimum=2) == []


async def _assert_async_validate_blocks_concurrent_start() -> None:
    """Async validate window in McpHostEndpoint.admitted() blocks concurrent starts without charging."""
    loop = asyncio.get_running_loop()
    val_started, release_val = asyncio.Event(), threading.Event()

    def slow_validate() -> None:
        loop.call_soon_threadsafe(val_started.set)
        release_val.wait(timeout=5.0)

    v_led = BudgetLedger("validate-guard", deadline=110.0, limit=4)
    v_bind = HostToolBinding(budget=v_led, accept=lambda v: v, protected_submission=True, validate=slow_validate)
    v_bind.configure_schema(_SCHEMA)
    with anyio.fail_after(5):
        async with _endpoint(v_bind) as client:
            assert (await _ready(client))["ready"] is True

            async def submit_later() -> None:
                assert _accepted(await _submit(client, "sub-v", _RESULT)) == _RESULT

            try:
                async with anyio.create_task_group() as group:
                    group.start_soon(submit_later)
                    await val_started.wait()
                    blocked = await _post(client, "/admit", {"id": "concurrent-read", "name": "read"})
                    assert (blocked["outcome"], blocked["code"], v_led.charged) == (
                        "correctable", "capacity_protected", 0)
                    release_val.set()
            finally:
                release_val.set()
    assert v_led.charged == 1
    await _assert_protected_denial_limit()


async def _assert_protected_denial_limit() -> None:
    """Past 32 denied starts (via _deny_protected or refunded protected admissions), the 33rd fails closed."""
    p_lim = BudgetLedger("committed:local", deadline=110.0, limit=4, start_floor=1)
    la, lb = p_lim.carve_pool("committed:discovery", 2, minimum=2) or []
    always_reject = HostToolBinding(budget=la, accept=lambda _v: (_ for _ in ()).throw(HostToolRejected("bad")),
                                    protected_submission=True)
    always_reject.configure_schema(_SCHEMA)
    async with always_reject.attempt(HostToolEndpoint):
        always_reject.admit("r1", "read", None)
        for idx in range(policy.PROTECTED_DENIAL_LIMIT):
            with pytest.raises(HostToolRejected) as denied_read:
                always_reject.admit(f"denied-{idx}", "read", None)
            assert denied_read.value.code == "capacity_protected"
        with pytest.raises(HostToolCallBudgetExceeded) as over:
            always_reject.admit("denied-33rd", "read", None)
        assert (over.value.code, always_reject.denied_starts, la.charged, lb.remaining_tool_calls) == (
            "capacity_exhausted", policy.PROTECTED_DENIAL_LIMIT + 1, 1, 2)
    la.release()
    lb.release()

    disallowed = HostToolBinding(
        budget=BudgetLedger("perm", deadline=110.0, limit=1),
        accept=lambda v: v, protected_submission=True, allowed_tools=frozenset(),
    )
    disallowed.configure_schema(_SCHEMA)
    async with disallowed.attempt(HostToolEndpoint):
        for idx in range(policy.PROTECTED_DENIAL_LIMIT):
            with pytest.raises(HostToolRejected) as perm_err:
                disallowed.admit(f"perm-{idx}", NATIVE_SUBMIT, _RESULT, terminal=True)
            assert perm_err.value.code == "permission_denied"
        with pytest.raises(HostToolCallBudgetExceeded) as perm_over:
            disallowed.admit("perm-33rd", NATIVE_SUBMIT, _RESULT, terminal=True)
        assert (perm_over.value.code, disallowed.denied_starts, disallowed.consecutive_submission_rejections,
                disallowed.budget.charged) == ("capacity_exhausted", policy.PROTECTED_DENIAL_LIMIT + 1, 0, 1)


async def test_http_parallel_batch_cannot_consume_the_protected_submission_start() -> None:
    """With the last start reserved, batch members are denied without charge and the submission still lands.

    A final submission rejected on the reserved start is refunded and stays correctable; only the
    accepted submission stays charged, and acceptance then denies later starts without failing.
    """
    installed: list[Json] = []
    async with _reserved(installed, protected=False):
        pass
    async with _reserved(installed) as (binding, client):
        assert (binding.capacity()["protected_submission_calls"], binding.capacity()["denied_starts"]) == (1, 2)
        response = await _submit(client, "rejected", _INVALID)
        text = _text(response)
        assert (response["is_error"], "choose complete" in text, "callback-secret" in text) == (True, True, False)
        extra_payload: Json = {
            "verdict": "complete", "top_secret_canary": 1,
            "findings": [{"title": "ok", "nested_secret_canary": 1, "n" * 1200: 2}],
        }
        extra_response = await _submit(client, "extra-keys", extra_payload)
        extra_text = _text(extra_response)
        assert extra_response["is_error"] is True
        assert extra_text == ('Invalid structured_output arguments at '
                              '$["findings"][0]: unexpected field; $: unexpected field')
        assert all(secret not in extra_text for secret in ("top_secret_canary", "nested_secret_canary", "n" * 32))
        assert len(extra_text.encode()) <= MAX_REJECTION_BYTES
        assert binding.authority_open
        assert (binding.budget.remaining_tool_calls, binding.denied_starts, binding.budget.charged) == (1, 4, 95)
        assert _accepted(await _submit(client, "submit", _RESULT)) == _RESULT
        assert (binding.budget.charged, binding.budget.remaining_tool_calls) == (96, 0)
        extra = await _post(client, "/admit", {"id": "extra", "name": "read"})
        assert (extra["outcome"], extra["code"], binding.accepted) == ("correctable", "authority_closed", True)
    assert (installed, binding.calls, binding.denied_starts) == ([_RESULT], 100, 4)
    await _assert_pooled_surplus_and_protection()
    await _assert_pooled_race("A", "B")
    await _assert_pooled_race("B", "A")
    await _assert_pooled_reclaim_and_floor()
    await _assert_pooled_exhaustion_and_concurrent_release()
    await _assert_async_validate_blocks_concurrent_start()


@pytest.mark.parametrize("stray", ["uncorrelated", "host-call"])
async def test_protected_refund_is_only_for_the_final_submissions_own_rejection(stray: str) -> None:
    """An admission-time refusal charges nothing, but another call's rejection stays fatal and refunds nothing."""
    installed: list[Json] = []
    async with _reserved(installed) as (binding, _client):
        with pytest.raises(HostToolRejected, match="Invalid structured_output arguments"):
            binding.admit("unkeyable", NATIVE_SUBMIT, float("nan"), terminal=True)
        assert (binding.budget.remaining_tool_calls, binding.budget.charged) == (1, 95)
        binding.admit("final", NATIVE_SUBMIT, _INVALID, terminal=True)
        calls: dict[str, Callable[[], object]] = {
            "uncorrelated": lambda: binding.submit("stray", float("nan")),
            "host-call": lambda: binding.call("read-0", "review_source",
                                              {"undeclared_secret_canary": 1, "k" * 1200: 2})}
        with pytest.raises(HostToolFatal, match="no calls remain for correction") as raised:
            calls[stray]()
        if stray == "host-call":
            message = str(raised.value)
            assert 'Invalid review_source arguments at $["target_id"]: Field required; $: unexpected field' in message
            assert all(secret not in message for secret in ("undeclared_secret_canary", "k" * 32))
            assert len(message.encode()) <= MAX_REJECTION_BYTES
        assert binding.budget.charged == 96


def _exercise_non_last_read_and_reset(binding: HostToolBinding) -> None:
    for idx in range(2):
        binding.admit(f"ra-bad-{idx}", "review_admit", None)
        with pytest.raises(HostToolRejected, match="bad batch"):
            binding.call(f"ra-bad-{idx}", "review_admit", {"verdict": "bad", "findings": []})
    binding.admit("rs-bad", "review_source", None)
    with pytest.raises(HostToolRejected, match="bad lookup"):
        binding.call("rs-bad", "review_source", {"target_id": "a.py"})
    binding.admit("rs-ok", "review_source", None)
    rs_ok = binding.call("rs-ok", "review_source", {"target_id": "ok.py"})
    assert isinstance(rs_ok["capacity"], dict)
    assert (rs_ok["ok"], rs_ok["capacity"]["consecutive_submission_rejections"],
            binding.capacity()["consecutive_submission_rejections"],
            binding.consecutive_submission_rejections) == (True, 2, 2, 2)
    binding.admit("ra-ok", "review_admit", None)
    ra_ok = binding.call("ra-ok", "review_admit", _RESULT)
    assert isinstance(ra_ok["capacity"], dict)
    assert (ra_ok["capacity"]["consecutive_submission_rejections"], binding.consecutive_submission_rejections,
            binding.capacity()["consecutive_submission_rejections"]) == (0, 0, 0)


async def _assert_three_rejections_then_accept(*, protected_last: bool) -> None:
    installed: list[Json] = []

    def admit_batch(value: Json) -> Json:
        if value.get("verdict") == "bad":
            raise HostToolRejected("bad batch")
        return {"ok": True}

    def accept(value: Json) -> Json:
        if value == _INVALID:
            raise HostToolRejected("bad final")
        installed.append(value)
        return value

    binding = HostToolBinding(
        budget=BudgetLedger("reset", deadline=110.0, limit=1 if protected_last else 20),
        accept=accept, protected_submission=protected_last,
        host_tools={
            "review_admit": HostTool(_SCHEMA, admit_batch, mutating=True),
            "review_source": HostTool(
                _LOOKUP,
                lambda v: {"ok": True} if v.get("target_id") == "ok.py" else (_ for _ in ()).throw(
                    HostToolRejected("bad lookup")),
            ),
        },
    )
    binding.configure_schema(_SCHEMA)
    async with binding.attempt(HostToolEndpoint):
        if not protected_last:
            _exercise_non_last_read_and_reset(binding)
        for idx in range(3):
            binding.admit(f"so-bad-{idx}", NATIVE_SUBMIT, _INVALID, terminal=True)
            with pytest.raises(HostToolRejected, match="bad final"):
                binding.submit(f"so-bad-{idx}", _INVALID)
        binding.admit("so-ok", NATIVE_SUBMIT, _RESULT, terminal=True)
        assert binding.submit("so-ok", _RESULT) == _RESULT
        assert binding.consecutive_submission_rejections == 0
    assert installed == [_RESULT]


@pytest.mark.parametrize("mode", ["protected-last", "non-last"])
async def test_consecutive_submission_rejection_limit_bounds_retries_and_resets_on_acceptance(mode: str) -> None:
    """3 consecutive mutating rejections allow a 4th valid submission; a 4th consecutive rejection fails closed."""
    assert policy.CONSECUTIVE_SUBMISSION_REJECTION_LIMIT == 4
    protected_last = mode == "protected-last"
    await _assert_three_rejections_then_accept(protected_last=protected_last)
    fail_binding = HostToolBinding(
        budget=BudgetLedger("fail", deadline=110.0, limit=1 if protected_last else 20),
        accept=lambda _v: (_ for _ in ()).throw(HostToolRejected("bad final")),
        protected_submission=protected_last,
        host_tools={"review_admit": HostTool(
            _SCHEMA, lambda _v: (_ for _ in ()).throw(HostToolRejected("bad batch")), mutating=True)},
    )
    fail_binding.configure_schema(_SCHEMA)
    async with fail_binding.attempt(HostToolEndpoint):
        if not protected_last:
            fail_binding.admit("ra-0", "review_admit", None)
            with pytest.raises(HostToolRejected, match="bad batch"):
                fail_binding.call("ra-0", "review_admit", {"verdict": "bad", "findings": []})
        for idx in range(int(not protected_last), 3):
            fail_binding.admit(f"so-{idx}", NATIVE_SUBMIT, _INVALID, terminal=True)
            with pytest.raises(HostToolRejected, match="bad final"):
                fail_binding.submit(f"so-{idx}", _INVALID)
        fail_binding.admit("so-4th", NATIVE_SUBMIT, _INVALID, terminal=True)
        with pytest.raises(HostToolFatal) as fatal:
            fail_binding.submit("so-4th", _INVALID)
        assert (fatal.value.code, fatal.value.preacceptance, reason_for_exception(fatal.value),
                fail_binding.authority_open, fail_binding.possibly_accepted) == (
            "evidence_incomplete", True, ReasonCode.EVIDENCE_INCOMPLETE, False, False)
    malformed = HostToolBinding(budget=BudgetLedger("malformed", deadline=110.0, limit=10), accept=lambda v: v)
    malformed.configure_schema(_SCHEMA)
    async with malformed.attempt(HostToolEndpoint):
        for idx in range(3):
            with pytest.raises(HostToolRejected):
                malformed.admit(f"bad-args-{idx}", NATIVE_SUBMIT, ["not-a-dict"], terminal=True)
        assert malformed.consecutive_submission_rejections == 3
        with pytest.raises(HostToolFatal) as arg_fatal:
            malformed.admit("bad-args-3", NATIVE_SUBMIT, {"verdict": "x" * (129 * 1024), "findings": []}, terminal=True)
        assert (arg_fatal.value.code, arg_fatal.value.preacceptance, reason_for_exception(arg_fatal.value),
                malformed.authority_open) == ("evidence_incomplete", True, ReasonCode.EVIDENCE_INCOMPLETE, False)

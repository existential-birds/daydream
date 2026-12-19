"""Tests for Seam 3: opt-in stateless one-shot HTTP backend and escalation fast path (#2114)."""
from __future__ import annotations

import asyncio
import hashlib
import json
from types import SimpleNamespace
from typing import TYPE_CHECKING, Any, cast

import httpx
import pytest

from daydream import clock
from daydream.agent import run_agent
from daydream.backends import (
    AgentEvent,
    AgentRequest,
    DiagnosticEvent,
    HostToolOutput,
    JsonOutput,
    RequestEvent,
    TurnEndEvent,
    UsageEvent,
)
from daydream.backends.openai_compat import (
    ONE_SHOT_MAX_RESPONSE_BYTES,
    ONE_SHOT_SCHEMAS,
    ONE_SHOT_SEARCH_GUIDANCE,
    ContextNeed,
    OneShotConfig,
    OneShotHttpBackend,
)
from daydream.committed_review_model import AttemptRecord, ReviewedDecision, Settings
from daydream.committed_review_prompts import (
    DispatchPromptOptions,
    build_dispatch_instructions,
    instruction_json,
    validate_operator_instructions,
)
from daydream.context_fulfillment import FULFILL_BLOCK_MAX_BYTES, FULFILL_TOTAL_MAX_BYTES, fulfill_context_need
from daydream.evidence.models import DAYDREAM_DIRNAME, DaydreamPhase, DaydreamRunFlow, run_directory, run_document_path
from daydream.evidence.recorder import EvidenceRecorder
from daydream.evidence.steps import step_generation
from daydream.git.models import GitTimeoutError
from daydream.host_tools import HostToolBinding, HostToolEndpoint, HostToolFatal
from daydream.redaction_filters import HOST_TOKEN_FRAMING_PREFIX
from daydream.review_budget import BudgetLedger, ReasonCode
from daydream.review_oneshot import (
    OneShotOutcome,
    create_one_shot_backend,
    is_one_shot_eligible,
    plan_one_shot_fallback,
    record_one_shot_settings,
    run_one_shot_attempt,
    validate_one_shot_config,
)
from daydream.review_stage_inputs import FrozenSourceCache, SourceResolver
from tests.harness.events import of as _events
from tests.harness.git_helpers import commit, git, init_repo, seed_feature_branch, write_and_stage
from tests.harness.review_helpers import review_claim, review_from_repo as _review_from_repo, subject_review
from tests.harness.system1 import chat_response as _chat_response, mock_one_shot as _mock

if TYPE_CHECKING:
    from collections.abc import AsyncIterator, Callable, Sequence
    from pathlib import Path

    from daydream.host_tool_state import JsonObject
    from daydream.review_admission import Attempt
    from daydream.review_engine import Review
    from tests.harness.fake_clock import FakeClock


pytestmark = pytest.mark.usefixtures('fake_clock')


BASE: dict[str, str | bytes] = {"api.py": "VALUE = 1\nOTHER = 1\n", "caller.py": "TOTAL = 10 / 1\n"}
FEATURE: dict[str, str | bytes] = {"api.py": "VALUE = 0\nOTHER = 1\n", "caller.py": "TOTAL = 10 / 0\n"}
_MODEL, _KEY, _URL = "deepseek/deepseek-v4.1-flash-1214", "sk-test-secret-123456", "https://api.example.com/v1"
_PAYLOAD: dict[str, object] = {"targets": [], "claims": [], "need_more_context": None}
_PLAIN_SCHEMA: dict[str, Any] = {
"type": "object", "properties": {"answer": {"type": "string"}}, "required": ["answer"],
    "additionalProperties": False}
_BASE_CFG: dict[str, Any] = {"endpoint_url": _URL, "model": _MODEL}
_CFG_INVALID: list[dict[str, object]] = [
{"endpoint_url": "http://api.example.com/v1"}, {"endpoint_url": "ftp://localhost/v1"},
{"endpoint_url": "https://user:pass@api.example.com/v1"}, {"endpoint_url": "https://token@api.example.com/v1"},
{"endpoint_url": _URL + "?api_key=abc"}, {"endpoint_url": _URL + "#frag"}, {"endpoint_url": "https:///v1"},
{"model": "   "}, {"provider": ""}, {"timeout_s": 0.0}, {"timeout_s": float("nan")}, {"timeout_s": True},
{"max_discovery_targets": 0}, {"max_discovery_targets": True}, {"max_discovery_bytes": -1},
{"discovery": 1}, {"challenge": 0}, {"api_key_env": "  "}, {"api_key": 123},
{"headers": ["not-a-mapping"]}, {"headers": {" ": "val"}}, {"reasoning_effort": "turbo"},
{"reasoning_effort": 123}, {"timeout_s": 10**400}]


def _make_review(
tmp_path: Path, base: dict[str, str | bytes] | None = None, feature: dict[str, str | bytes] | None = None,
) -> tuple[Review, Path]:
    return subject_review(tmp_path, base or BASE, feature or FEATURE)


def _make_renamed_review(tmp_path: Path, old_path: str, new_path: str, content: str) -> Review:
    repo = tmp_path / "subject"
    init_repo(repo)
    write_and_stage(repo, old_path, content)
    commit(repo, "base")
    git(repo, "checkout", "-b", "feature")
    git(repo, "mv", old_path, new_path)
    commit(repo, "rename")
    return _review_from_repo(repo, tmp_path)[0]


class _TrackingStream(httpx.AsyncByteStream):
    def __init__(self, total_chunks: int = 1, chunk: bytes = b"x" * 16, delay: float = 0.0) -> None:
        self._total_chunks, self._chunk, self._delay = total_chunks, chunk, delay
        self.started, self.yielded = False, 0
    async def __aiter__(self) -> AsyncIterator[bytes]:
        self.started = True
        for _ in range(self._total_chunks):
            self.yielded += 1
            yield self._chunk
            if self._delay:
                await asyncio.sleep(self._delay)


def _budget(limit: int = 20, wall_s: float = 60.0) -> BudgetLedger:
    return BudgetLedger("committed:oneshot", deadline=clock.monotonic() + wall_s, limit=limit, start_floor=1)


def _claim_payload(review: Review, *, file: str = "api.py", source_id: str | None = None) -> dict[str, Any]:
    return review_claim(review, title="Zero divisor introduced", file=file, cited=source_id, claim=(
        "VALUE changes to zero, triggering ZeroDivisionError in callers."), trigger="caller.py divides by zero.",
        consequence="Unhandled ZeroDivisionError at runtime.", grounds="api.py sets VALUE = 0 on line 1.",
        severity="high")


def _reviewed(*targets: str) -> list[dict[str, Any]]:
    return [{"target_id": t, "status": "reviewed", "reason": "", "evidence_refs": []} for t in targets]


def _binding(accept: Callable[[Any], Any] = lambda value: value, deadline_in: float = 30.0) -> HostToolBinding:
    return HostToolBinding(accept=accept, deadline=clock.monotonic() + deadline_in)


async def _attempt( cfg: OneShotConfig, review: Review, attempt_id: str, *, instructions: str = "Discover.",
prompt: str = "Check.", budget: BudgetLedger | None = None, ) -> OneShotOutcome:
    return await run_one_shot_attempt(
    cfg, review, review.attempts[attempt_id], instructions=instructions, prompt=prompt,
    budget=_budget() if budget is None else budget, reserves={})


async def _run_backend( tmp_path: Path, config: OneShotConfig, *, binding: HostToolBinding | None = None,
backend: OneShotHttpBackend | None = None, ) -> tuple[list[Any], HostToolBinding, OneShotHttpBackend]:
    owned = backend is None
    active = OneShotHttpBackend(config) if backend is None else backend
    binding = _binding() if binding is None else binding
    try:
        events = [ev async for ev in active.execute(
        tmp_path, AgentRequest("go", output=HostToolOutput(ONE_SHOT_SCHEMAS["discovery"], binding)))]
    finally:
        if owned:
            await active.cancel()
    return events, binding, active


def _assert_escalated_log(review: Review, *, accepted: bool) -> None:
    assert isinstance(review.log[-1], AttemptRecord)
    assert (review.log[-1].route, review.log[-1].accepted, review.log[-1].stop) == (
        "one_shot_escalated", accepted, None)


@pytest.mark.parametrize("overrides", _CFG_INVALID)
def test_one_shot_config_rejects_invalid_inputs(overrides: dict[str, object]) -> None:
    with pytest.raises(ValueError,
        match=r"timeout_s" if "timeout_s" in overrides and overrides["timeout_s"] == 10**400 else "one-shot"):
        OneShotConfig(**{**_BASE_CFG, **overrides})


def test_one_shot_config_allows_https_and_loopback_and_hides_secrets() -> None:
    for url in ("https://api.example.com/v1", "http://127.0.0.1:8080/v1", "http://localhost:9000", "http://[::1]:8000"):
        cfg = OneShotConfig(endpoint_url=url, model=_MODEL, provider="openai-compatible",
                            api_key="sk-super-secret-value", api_key_env="FALLBACK_KEY",
                            headers={"X-Secret-Header": "hdr-secret-value"})
        assert not any(secret in repr(cfg) for secret in ("sk-super-secret-value", "hdr-secret-value",
                                                           "X-Secret-Header"))
        assert cfg.bind_identity() == {"endpoint_url": url, "model": _MODEL, "provider": "openai-compatible"}
        assert cfg.resolve_api_key({"FALLBACK_KEY": "env-key"}) == "sk-super-secret-value"
    env_cfg = OneShotConfig(endpoint_url=_URL, model=_MODEL, api_key="", api_key_env="MY_KEY")
    assert (env_cfg.resolve_api_key({"MY_KEY": "from-env"}), env_cfg.resolve_api_key({}),
            OneShotConfig(endpoint_url=_URL, model=_MODEL).resolve_api_key({}),
            validate_one_shot_config(None), validate_one_shot_config(env_cfg) is env_cfg) == (
        "from-env", None, None, None, True)
    with pytest.raises(ValueError, match="OneShotConfig"):
        validate_one_shot_config("not-a-config")


async def test_eligibility_gates_for_discovery_challenge_and_other_kinds(tmp_path: Path) -> None:
    review, _ = _make_review(tmp_path)
    (disc_id,) = review.plan("discovery", [("api.py", "caller.py")])
    disc, cfg = review.attempts[disc_id], OneShotConfig(endpoint_url=_URL, model=_MODEL)
    def eligible(config: OneShotConfig | None, attempt: Attempt, *, supply: bool = True,
    incremental: bool = False) -> bool:
        return is_one_shot_eligible(config, attempt, review, supply=supply, incremental=incremental,
        has_omitted_claims=False)
    assert [eligible(c, disc, supply=su, incremental=inc) for c, su, inc in (
    (None, True, False), (cfg, True, False), (cfg, False, False), (cfg, True, True))] == [ False, True, False,
        False]
    for config in (OneShotConfig(endpoint_url=_URL, model=_MODEL, discovery=False),
                   OneShotConfig(endpoint_url=_URL, model=_MODEL, max_discovery_targets=1),
                   OneShotConfig(endpoint_url=_URL, model=_MODEL, max_discovery_bytes=10)):
        assert not eligible(config, disc)
    review.close(disc_id)
    for kind in ("follow_up", "cross_assignment"):
        (other_id,) = review.plan(kind, [("api.py",)])
        assert not eligible(cfg, review.attempts[other_id])
        review.close(other_id)
    auth_review, _ = _make_review(
        tmp_path / "auth", base={"auth/login.py": "OK = True\n"}, feature={"auth/login.py": "OK = False\n"})
    (auth_id,) = auth_review.plan("discovery", [("auth/login.py",)])
    rename_review = _make_renamed_review(tmp_path / "rename_auth", "auth/login.py", "plain.py", "OK = True\n")
    (rename_id,) = rename_review.plan("discovery", [("plain.py",)])
    assert all(not is_one_shot_eligible(cfg, rev.attempts[aid], rev, supply=True, incremental=False,
                                        has_omitted_claims=False)
               for rev, aid in ((auth_review, auth_id), (rename_review, rename_id)))
    (seed_id,) = review.plan("discovery", [("api.py", "caller.py")])
    binding, _ = review.open(seed_id, budget=_budget(), reserves={}, incremental=False)
    async with binding.attempt(HostToolEndpoint):
        payload: dict[str, Any] = {"targets": _reviewed("api.py", "caller.py"), "claims": [_claim_payload(review)]}
        binding.admit("seed-1", "structured_output", payload, terminal=True)
        binding.submit("seed-1", payload)
    review.close(seed_id)
    claim = next(iter(review.claims.values()))
    (chal_id,) = review.plan("challenge", claims=[{claim.uid: claim.revision}])
    chal, no_chal = review.attempts[chal_id], OneShotConfig(endpoint_url=_URL, model=_MODEL, challenge=False)
    assert (is_one_shot_eligible(cfg, chal, review, supply=False, incremental=False, has_omitted_claims=False),
    is_one_shot_eligible(cfg, chal, review, supply=False, incremental=False, has_omitted_claims=True),
    is_one_shot_eligible(no_chal, chal, review, supply=False, incremental=False,
    has_omitted_claims=False)) == (True, False, False)


def _assert_discovery_evidence(recorder: EvidenceRecorder, review: Review, claim_uid: str) -> None:
    _, raw_doc = recorder.reference().validated("run-oneshot")
    doc = cast("dict[str, Any]", raw_doc)
    extra = doc["extra"]
    (context,) = extra["request_contexts"].values()
    assert (context["tools"], context["tools_sha256"]) == ([], hashlib.sha256(b"[]").hexdigest())
    assert ("SECRET_OPERATOR_CANARY_RULE_99" in context["system_prompt"],
            "[withheld:" in context["system_prompt"]) == (False, True)
    (invocation,) = extra["subtrajectories"]
    assert (invocation["requests"][0]["backend"],
            invocation["requests"][0]["controls"]["tool_count"]) == ("one_shot_http", 0)
    assert review.provenance.created[claim_uid] == (recorder.trajectory_id, invocation["invocation_id"])
    agent_step = next(step for step in doc["steps"] if step["source"] == "agent")
    result = agent_step["observation"]["results"][0]
    assert (agent_step["tool_calls"][0]["function_name"], result["source_call_id"],
            result["extra"]["is_error"]) == (
        "structured_output", agent_step["tool_calls"][0]["tool_call_id"], False)
    metrics = agent_step["metrics"]
    assert (metrics["prompt_tokens"], metrics["completion_tokens"], metrics["cached_tokens"],
            metrics["extra"]["reasoning_tokens"], metrics["cost_usd"]) == (
        1000, 200, 400, 40, pytest.approx(0.00018))


async def test_discovery_one_shot_direct_admission_records_evidence_and_provenance(tmp_path: Path) -> None:
    review, _ = _make_review(tmp_path)
    (attempt_id,) = review.plan("discovery", [("api.py", "caller.py")])
    captured: list[tuple[str, dict[str, str], dict[str, Any]]] = []
    def handler(req: httpx.Request) -> httpx.Response:
        captured.append((str(req.url), dict(req.headers), json.loads(req.content)))
        return _chat_response({"targets": _reviewed("api.py", "caller.py"), "claims": [_claim_payload(review)],
        "need_more_context": None}, usage={"prompt_tokens": 1000, "completion_tokens": 200,
        "prompt_tokens_details": {"cached_tokens": 400}, "completion_tokens_details": {"reasoning_tokens": 40}})
    operator = validate_operator_instructions("SECRET_OPERATOR_CANARY_RULE_99")
    assert operator is not None
    instructions = build_dispatch_instructions( "discovery", "Check correctness.", "tok-frame-1",
    DispatchPromptOptions(supplied=True, incremental_admission=False, focused_cross=False,
    advisory_hints=False, operator=operator))
    cfg = _mock(handler, headers={"X-Custom-Header": "ok"})
    recorder = EvidenceRecorder(
    path=run_document_path(run_directory(tmp_path / "evidence" / DAYDREAM_DIRNAME, "run-oneshot")),
    run_flow=DaydreamRunFlow.COMMITTED_REVIEW, target_dir=tmp_path / "evidence", session_id="run-oneshot")
    async with recorder:
        outcome = await run_one_shot_attempt( cfg, review, review.attempts[attempt_id], instructions=instructions,
        prompt="tok-frame-1 Review api.py and caller.py", budget=_budget(),
        reserves={"challenge_s": 30.0}, recorded_system_prompt=operator.recorded)
    req_url, req_headers, req_body = captured[0]
    assert (len(captured), req_url, req_headers["authorization"], req_headers["x-custom-header"],
            req_body["model"], req_body["temperature"], "tools" in req_body) == (
        1, f"{_URL}/chat/completions", f"Bearer {_KEY}", "ok", _MODEL, 0, False)
    assert req_body["response_format"]["json_schema"]["schema"] == ONE_SHOT_SCHEMAS["discovery"]
    assert ONE_SHOT_SEARCH_GUIDANCE in req_body["messages"][0]["content"]
    assert "SECRET_OPERATOR_CANARY_RULE_99" in req_body["messages"][0]["content"]
    assert all(isinstance(review.decisions[target], ReviewedDecision) for target in ("api.py", "caller.py"))
    claim, record = next(iter(review.claims.values())), review.log[0]
    assert isinstance(record, AttemptRecord)
    assert (claim.attempt_id, record.route, record.accepted, record.settled, record.cleanup_complete,
    record.stop) == ( attempt_id, "one_shot", True, True, True, None)
    _assert_discovery_evidence(recorder, review, claim.uid)
    settings: Settings = {}
    record_one_shot_settings(settings, cfg, outcome, "discovery")
    assert settings["one_shot"] == {
    "endpoint_url": _URL, "provider": "deepseek", "model": _MODEL, "attempts": 1, "settled": 1,
    "escalations": 0, "by_kind": {"discovery": {"attempts": 1, "settled": 1, "escalations": 0}}}


async def _assert_escalation_fallback(review: Review, cfg: OneShotConfig, attempt_id: str, outcome: OneShotOutcome,
) -> None:
    attempt = review.attempts[attempt_id]
    is_challenge = attempt.kind == "challenge"
    keys = (tuple(f"{uid}@{rev}" for uid, rev in outcome.remaining_claims.items())
            if is_challenge else outcome.remaining_targets)
    def _plan_same() -> str:
        return (review.plan("challenge", claims=[outcome.remaining_claims])[0] if is_challenge
                else review.plan("discovery", [outcome.remaining_targets])[0])
    def _assigned(new_id: str | None, old_id: str) -> str:
        assert (new_id is not None, new_id != old_id) == (True, True)
        new = review.attempts[cast("str", new_id)]
        expected = outcome.remaining_claims if is_challenge else outcome.remaining_targets
        assert (new.kind, new.claims if is_challenge else new.targets, review.owners) == (
            attempt.kind, expected, dict.fromkeys(keys, new_id))
        return cast("str", new_id)
    fallback_id = _assigned(plan_one_shot_fallback(review, attempt, outcome), attempt_id)
    with pytest.raises(ValueError, match="attempts take only"):
        plan_one_shot_fallback(review, attempt, outcome)
    review.close(fallback_id)
    assert review.owners == {}
    held_id = _plan_same()
    held_out = await run_one_shot_attempt(
        cfg, review, review.attempts[held_id], instructions="Retry.", prompt="Check.",
        budget=_budget(), reserves={}, keep_ownership=True)
    assert (review.owners == dict.fromkeys(keys, held_id), held_out.settled, held_out.escalate,
            held_out.stop) == (True, False, True, None)
    with pytest.raises(ValueError, match="attempts take only"):
        _plan_same()
    held_fb = _assigned(plan_one_shot_fallback(review, review.attempts[held_id], held_out), held_id)
    with pytest.raises(ValueError, match="attempts take only"):
        plan_one_shot_fallback(review, review.attempts[held_id], held_out)
    review.close(held_fb)
    assert review.owners == {}


async def test_need_more_context_escalation_is_atomic_for_discovery_and_challenge(tmp_path: Path) -> None:
    review, _ = _make_review(tmp_path)
    (disc_id,) = review.plan("discovery", [("api.py", "caller.py")])
    disc_cfg = _mock(lambda _req: _chat_response({
    "targets": _reviewed("api.py", "caller.py"), "claims": [_claim_payload(review)],
    "need_more_context": {"reason": "Need full caller graph across untouched modules.",
    "paths": ["caller.py"], "symbols": ["TOTAL"]}}))
    disc_out = await _attempt(disc_cfg, review, disc_id)
    assert (disc_out.settled, disc_out.escalate, disc_out.stop, disc_out.remaining_targets,
    review.decisions, review.claims, review.owners) == ( False, True, None, ("api.py", "caller.py"), {}, {}, {})
    _assert_escalated_log(review, accepted=False)
    await _assert_escalation_fallback(review, disc_cfg, disc_id, disc_out)
    (seed_id,) = review.plan("discovery", [("api.py", "caller.py")])
    seed_cfg = _mock(lambda _req: _chat_response({
    "targets": _reviewed("api.py", "caller.py"), "claims": [_claim_payload(review)], "need_more_context": None}))
    assert plan_one_shot_fallback(review, review.attempts[seed_id], await _attempt(seed_cfg, review,
        seed_id)) is None
    claim = next(iter(review.claims.values()))
    (chal_id,) = review.plan("challenge", claims=[{claim.uid: claim.revision}])
    chal_cfg = _mock(lambda _req: _chat_response({
    "verdicts": [{"uid": claim.uid, "revision": claim.revision, "verdict": "rejected", "duplicate_of": None,
    "grounds": "Premature guess.", "evidence_refs": []}],
    "claims": [], "need_more_context": {"reason": "Need caller tests.", "paths": ["tests/test_api.py"],
    "symbols": []}}))
    chal_out = await _attempt(chal_cfg, review, chal_id, instructions="Challenge.", prompt="Verify.")
    _assert_escalated_log(review, accepted=False)
    await _assert_escalation_fallback(review, chal_cfg, chal_id, chal_out)
    settings: Settings = {}
    record_one_shot_settings(settings, disc_cfg, disc_out, "discovery")
    record_one_shot_settings(settings, chal_cfg, chal_out, "challenge")
    one_shot = cast("dict[str, Any]", settings["one_shot"])
    assert (one_shot["attempts"], one_shot["settled"], one_shot["escalations"]) == (2, 0, 2)


async def test_operational_and_domain_failures_fail_open_to_escalation(tmp_path: Path) -> None:
    review, _ = _make_review(tmp_path)
    def _connect_error(req: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError(f"refused {_KEY}", request=req)
    def _read_timeout(req: httpx.Request) -> httpx.Response:
        raise httpx.ReadTimeout("timed out before wall deadline", request=req)
    unread, oversized = _TrackingStream(), _TrackingStream(20, b"a" * (64 * 1024))
    cases: tuple[tuple[str, Callable[[httpx.Request], httpx.Response]], ...] = (
    ("http_500", lambda _req: httpx.Response(500, text=f"server error {_KEY}")),
    ("connect_error", _connect_error), ("read_timeout", _read_timeout),
    ("oversized_content_length", lambda _req: httpx.Response(
    200, headers={"Content-Length": str(ONE_SHOT_MAX_RESPONSE_BYTES + 1)}, stream=unread)),
    ("oversized_stream", lambda _req: httpx.Response(200, stream=oversized)),
    ("non_json_body", lambda _req: httpx.Response(200, content=b"<html>502</html>",
    headers={"Content-Length": "invalid"})),
    ("empty_choices", lambda _req: httpx.Response(200, json={"id": "x", "choices": [], "usage": {}})),
    ("missing_content", lambda _req: httpx.Response(200, json={"id": "x", "choices": [{"message": {}}]})),
    ("malformed_json", lambda _req: _chat_response("{not valid json")),
    ("non_dict_json", lambda _req: _chat_response("[1, 2]")),
    ("nan_json", lambda _req: _chat_response('{"targets": NaN}')),
    ("schema_error", lambda _req: _chat_response({"targets": _reviewed("api.py"), "unexpected_extra": True})),
    ("bad_source_id", lambda _req: _chat_response({ "targets": _reviewed("api.py", "caller.py"),
    "claims": [_claim_payload(review, source_id="source:99999")], "need_more_context": None})))
    for case, handler in cases:
        (attempt_id,) = review.plan("discovery", [("api.py", "caller.py")])
        outcome = await _attempt(_mock(handler), review, attempt_id)
        assert (outcome.settled, outcome.escalate, outcome.stop, outcome.remaining_targets,
        review.decisions, review.claims, review.owners) == (
        False, True, None, ("api.py", "caller.py"), {}, {}, {}), case
        _assert_escalated_log(review, accepted=False)
    assert (unread.started, 1 <= oversized.yielded < 20) == (False, True)
    with pytest.raises(ValueError, match="headers"):
        OneShotConfig(endpoint_url=_URL, model="m", headers={"X-Bad": "a\r\nb"})
    opaque_key, opaque_hdr = "OPAQUE-KEY-98765", "OPAQUE-HDR-43210"
    def _leaky_error(req: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError(f"leaked {opaque_key} and {opaque_hdr}", request=req)
    leaky_cfg = OneShotConfig(endpoint_url=_URL, model="m", api_key=opaque_key,
    headers={"Authorization": f"Bearer {opaque_hdr}"}, transport=httpx.MockTransport(_leaky_error))
    scrub_binding, scrub_backend = _binding(lambda _v: {"ok": True}), OneShotHttpBackend(leaky_cfg)
    try:
        scrub_events = [ev async for ev in scrub_backend.execute(
        tmp_path, AgentRequest("go", output=HostToolOutput(ONE_SHOT_SCHEMAS["discovery"], scrub_binding)))]
    finally:
        await scrub_backend.cancel()
    (diag,) = _events(scrub_events, DiagnosticEvent)
    assert (opaque_key in diag.message, opaque_hdr in diag.message) == (False, False)


async def test_hard_stops_cancellation_and_backend_guards_fail_closed( tmp_path: Path, fake_clock: FakeClock,
    ) -> None:
    review, diff_path = _make_review(tmp_path)
    cfg = _mock(lambda _req: _chat_response({"targets": [], "claims": []}))
    (expired_id,) = review.plan("discovery", [("api.py",)])
    expired_out = await _attempt(cfg, review, expired_id, budget=_budget(wall_s=0.0))
    (timeout_id,) = review.plan("discovery", [("api.py",)])
    def deadline_timeout(req: httpx.Request) -> httpx.Response:
        fake_clock.advance(10.0)
        raise httpx.ReadTimeout("deadline hit", request=req)
    timeout_out = await _attempt(_mock(deadline_timeout), review, timeout_id, budget=_budget(wall_s=5.0))
    assert (expired_out.settled, expired_out.escalate, expired_out.stop.code if expired_out.stop else None,
    timeout_out.settled, timeout_out.escalate, timeout_out.stop.code if timeout_out.stop else None) == (
    False, False, ReasonCode.HOST_WALL_BUDGET_EXHAUSTION, False, False, ReasonCode.HOST_WALL_BUDGET_EXHAUSTION)
    (cancel_id,) = review.plan("discovery", [("caller.py",)])
    def cancel(_req: httpx.Request) -> httpx.Response: raise asyncio.CancelledError
    with pytest.raises(asyncio.CancelledError):
        await _attempt(_mock(cancel), review, cancel_id)
    assert (isinstance(r := review.log[-1], AttemptRecord), r.stop and r.stop.code) == (True, ReasonCode.INTERRUPTION)
    def _tamper(_req: httpx.Request) -> httpx.Response:
        diff_path.write_text("tampered\n", encoding="utf-8")
        return _chat_response({"targets": _reviewed("api.py"), "claims": [], "need_more_context": None})
    for tamper_cfg in (_mock(_tamper), cfg):
        (drift_id,) = review.plan("discovery", [("api.py",)])
        drift_out = await _attempt(tamper_cfg, review, drift_id)
        fatal = binding.fatal_error if (binding := review.attempts[drift_id].binding) else None
        assert (drift_out.settled, drift_out.escalate, "api.py" in review.decisions, fatal is not None,
                fatal.code if fatal else None) == (False, False, False, True, "input_unavailable")
    review_post, _ = _make_review(tmp_path / "post_accept")
    (post_id,) = review_post.plan("discovery", [("api.py",)])
    orig_open = review_post.open
    def _failing_open(*args: object, **kwargs: object) -> tuple[HostToolBinding, JsonObject]:
        b, s = orig_open(*args, **kwargs)  # type: ignore[arg-type]
        replacement = HostToolBinding( accept=lambda _args: (_ for _ in
            ()).throw(RuntimeError("post-accept crash")),
        budget=b.budget, host_tools=b.host_tools, allowed_tools=b.allowed_tools,
        protected_submission=b.protected_submission, validate=b.validate, reserves=b.reserves)
        review_post.attempts[post_id].binding = replacement
        return replacement, s
    review_post.open = _failing_open  # type: ignore[method-assign]
    post_out = await _attempt(_mock(lambda _req: _chat_response({
    "targets": _reviewed("api.py"), "claims": [], "need_more_context": None})), review_post, post_id)
    post_binding = review_post.attempts[post_id].binding
    fatal = post_binding.fatal_error if post_binding is not None else None
    assert (post_out.settled, post_out.escalate, post_out.stop is not None, fatal is not None,
    fatal.preacceptance if fatal else None) == (False, False, True, True, False)


async def test_backend_guards_unknown_model_pricing_and_active_cancel(tmp_path: Path) -> None:
    started, release = asyncio.Event(), asyncio.Event()
    async def slow_handler(_req: httpx.Request) -> httpx.Response:
        started.set()
        await release.wait()
        return _chat_response(_PAYLOAD, model="unpriced-custom-model",
        usage={"prompt_tokens": 10, "completion_tokens": 5})
    cfg = OneShotConfig(endpoint_url=_URL, model="unpriced-custom-model", provider="custom", api_key=None,
    transport=httpx.MockTransport(slow_handler))
    backend = OneShotHttpBackend(cfg)
    assert backend.bind_review_context(tmp_path) == {
    "backend": "one_shot_http", "endpoint_url": _URL, "model": "unpriced-custom-model", "provider": "custom"}
    binding = _binding(lambda _v: {"ok": True})
    for request in (AgentRequest("hello"), AgentRequest("hello", output=JsonOutput(ONE_SHOT_SCHEMAS["discovery"])),
    AgentRequest("hello", output=HostToolOutput({}, binding))):
        with pytest.raises(ValueError, match="host_tools"):
            backend.execute(tmp_path, request)
    stream = backend.execute(
    tmp_path, AgentRequest("go", output=HostToolOutput(ONE_SHOT_SCHEMAS["discovery"], binding), instructions="sys"))
    task = asyncio.create_task(_consume(stream))
    await started.wait()
    await backend.cancel()
    release.set()
    usage_events = _events(await task, UsageEvent)
    assert (len(usage_events), usage_events[0].cost_usd, usage_events[0].cost_source, binding.accepted) == (
    1, None, None, True)


async def _consume(stream: AsyncIterator[AgentEvent]) -> list[AgentEvent]: return [ev async for ev in stream]


def _make_twoshot_review(tmp_path: Path) -> Review:
    repo = tmp_path / "twoshot"
    base: dict[str, str | bytes] = {"api.py": ("from helper import compute_fee\n\ndef charge(amount: int) -> int:\n"
                   "    return compute_fee(amount)\n"),
        "helper.py": "def compute_fee(amount: int) -> int:\n    return amount // 20\n",
        "extra.py": "def lookup_rate(tier: str) -> int:\n    return 5 if tier == 'pro' else 10\n",
        "notes.txt": "plain text note about lookup_rate\n", "auth/secrets.py": "API_SECRET = 'never-expose-me'\n",
        "deleted_mod.py": "def legacy_rule() -> int:\n    return 42\n"}
    feature = {**base, "api.py": ("from helper import compute_fee\n\n"
                                  "def charge(amount: int) -> int:\n    return compute_fee(amount) + 1\n")}
    del feature["deleted_mod.py"]
    seed_feature_branch(repo, base=base, feature=feature)
    (repo / "deleted_mod.py").unlink()
    git(repo, "add", "-A")
    git(repo, "commit", "-qm", "drop deleted_mod")
    return _review_from_repo(repo, tmp_path)[0]


def _track_async_clients(monkeypatch: pytest.MonkeyPatch) -> tuple[list[httpx.AsyncClient],
    list[httpx.AsyncClient]]:
    created: list[httpx.AsyncClient] = []
    closed: list[httpx.AsyncClient] = []
    class _TrackedAsyncClient(httpx.AsyncClient):
        def __init__(self, *, transport: httpx.AsyncBaseTransport | None = None, http2: bool = False,
        limits: httpx.Limits | None = None, follow_redirects: bool = False) -> None:
            super().__init__(transport=transport, http2=http2,
            limits=httpx.Limits() if limits is None else limits, follow_redirects=follow_redirects)
            created.append(self)
        async def aclose(self) -> None:
            closed.append(self)
            await super().aclose()
    monkeypatch.setattr(httpx, "AsyncClient", _TrackedAsyncClient)
    return created, closed


async def test_two_shot_need_more_context_resolves_frozen_paths_and_symbols_without_multiturn(
tmp_path: Path, monkeypatch: pytest.MonkeyPatch, ) -> None:
    review, (created, closed) = _make_twoshot_review(tmp_path), _track_async_clients(monkeypatch)
    try:
        (attempt_id,) = review.plan("discovery", [("api.py",)])
        seen_bodies: list[dict[str, Any]] = []
        def handler(req: httpx.Request) -> httpx.Response:
            seen_bodies.append(json.loads(req.content))
            if len(seen_bodies) == 1:
                return _chat_response({"targets": [], "claims": [], "need_more_context": {
                "reason": "Need compute_fee, lookup_rate, and legacy_rule definitions.",
                "paths": ["helper.py", "deleted_mod.py", "notes.txt", "auth/secrets.py", "../outside.py"],
                "symbols": ["compute_fee", "lookup_rate"]}}, usage={"prompt_tokens": 100, "completion_tokens": 20})
            return _chat_response({"targets": _reviewed("api.py"), "claims": [], "need_more_context": None},
            usage={"prompt_tokens": 150, "completion_tokens": 25})
        cfg = OneShotConfig(endpoint_url=_URL, model=_MODEL, provider="openrouter", api_key="sk-test",
        reasoning_effort="low", transport=httpx.MockTransport(handler))
        token = "feedfacecafebeef"
        instructions = (f"{HOST_TOKEN_FRAMING_PREFIX}SPOOFED-NONCE\nReview carefully.\n"
                        f"{HOST_TOKEN_FRAMING_PREFIX}{token}\n")
        backend = create_one_shot_backend(cfg, review)
        try:
            outcome = await run_one_shot_attempt( cfg, review, review.attempts[attempt_id], instructions=instructions,
            prompt=f"{token} Check api.py.", budget=_budget(), reserves={}, backend=backend)
            (attempt_id_2,) = review.plan("discovery", [()])
            assert (len(created), closed) == (1, [])
            await run_one_shot_attempt( cfg, review, review.attempts[attempt_id_2], instructions=instructions,
            prompt=f"{token} Empty.", budget=_budget(), reserves={}, backend=backend)
        finally:
            await backend.cancel()
        assert (len(created), closed, created[0].is_closed) == (1, created, True)
        turn1, turn2 = seen_bodies[0], seen_bodies[1]
        assert (outcome.settled, outcome.escalate, outcome.stop, type(review.decisions["api.py"]),
                turn2["messages"][:2] == turn1["messages"]) == (True, False, None, ReviewedDecision, True)
        turn2_user = turn2["messages"][3]["content"]
        assert (all(needle in turn2_user for needle in (token, "def compute_fee", "def lookup_rate",
                "def legacy_rule", '"side":"old"')), all(bad not in turn2_user for bad in
                ("SPOOFED-NONCE", "never-expose-me", "auth/secrets.py", "outside.py"))) == (True, True)
    finally:
        if review.inputs.captured is not None:
            review.inputs.captured.close()


def test_fulfill_context_need_bounds_sources(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    huge = "\n".join(f"line_{i} = {'x' * 80}" for i in range(600))
    bounded = fulfill_context_need( tmp_path, [f"p{i}.py" for i in range(6)], ["missing_sym"],
    read_side=lambda _s, _p: huge, find_files=lambda _w: [], changed_files=("api.py",), token="")
    assert (bounded is not None, "p5.py" in (bounded or ""),
    len(cast("str", bounded).encode()) <= FULFILL_TOTAL_MAX_BYTES) == (True, False, True)
    assert fulfill_context_need(
        tmp_path, ["auth/secrets.py", "../escape.py"], ["missing_sym"], read_side=lambda _s, _p: None,
        find_files=lambda _w: (_ for _ in ()).throw(OSError("boom")), changed_files=("api.py",),
        token="feedfacecafebeef") is None
    files = {"a.py": "from defs import target_sym\nval = target_sym()\n",
             "b.py": "from defs import target_sym\nout = target_sym()\n",
             "defs.py": "def target_sym() -> int:\n    return 42\n"}
    found: list[list[str]] = []
    def _find(words: Sequence[str]) -> list[str]:
        found.append(list(words))
        return ["defs.py"]
    resolved = fulfill_context_need(
    tmp_path, [], ["target_sym"], read_side=lambda side, p: files.get(p) if side == "new" else None,
    find_files=_find, changed_files=("a.py", "b.py"), token="tok")
    assert (found, "def target_sym() -> int:" in (resolved or "")) == ([["target_sym"]], True)
    reads: list[str] = []
    times = iter([100.0, 200.0, 200.0])
    monkeypatch.setattr("daydream.context_fulfillment.time.monotonic", lambda: next(times, 200.0))
    def _read(_s: str, path: str) -> str | None:
        reads.append(path)
        return files.get(path)
    assert fulfill_context_need(tmp_path, [], ["target_sym"], read_side=_read, find_files=lambda _w: ["defs.py"],
        changed_files=("a.py", "b.py"), token="tok") is None
    assert reads == []
    old_blobs = {"gone.py": "def retired_rule(v: int) -> int:\n    return v * 2\n"}
    new_blobs = {"api.py": "from cfg import MAX_RETRIES\n", "cfg.py": "MAX_RETRIES = 5\n",
                 "huge.py": ("# " + ("x" * 98) + "\n") * 2800 + "def giant() -> int:\n    return 1\n"}
    old_res = cast("str", fulfill_context_need( tmp_path, [], ["retired_rule", "MAX_RETRIES", "giant"],
    read_side=lambda side, p: (old_blobs if side == "old" else new_blobs).get(p),
    find_files=lambda words: [p for p, body in new_blobs.items() if words[0] in body],
    changed_files=("api.py",), old_files=("gone.py",), token="tok"))
    assert all(text in old_res for text in ("def retired_rule", '"side":"old"', "MAX_RETRIES = 5"))
    assert all(text not in old_res for text in ("from cfg import MAX_RETRIES", "huge.py"))
    meta = {"context": "requested_path", "path": "exact.py", "side": "new", "source_range": {"start": 1, "end": 1}}
    overhead = len(f"\ntok Fulfilled context block:\ntok {instruction_json(meta)}\n\n".encode())
    exact_line = "x" * (FULFILL_BLOCK_MAX_BYTES - overhead)
    exact_res = fulfill_context_need(
    tmp_path, ["exact.py"], [], read_side=lambda side, p: exact_line if side == "new" and p == "exact.py" else None,
    find_files=lambda _w: [], changed_files=(), token="tok")
    assert (exact_res is not None, exact_line in (exact_res or "")) == (True, True)
    repo = tmp_path / "cache_repo"
    seed_feature_branch(repo, base={"a.py": "ss = 1\n", "b.py": "bb = 1\n"},
                        feature={"a.py": "ss = 2\n", "b.py": "bb = 2\n"})
    review, _ = _review_from_repo(repo, tmp_path / "cache_state")
    try:
        assert [review.files_with_all("new", term) for term in (["ss"], ["SS"], ["ß"], ["bad\x00word"])] == [
            ["a.py"], ["a.py"], [], []]
        assert FrozenSourceCache(review.subject, repo, captured=None, max_entries=0).source_text(
            "new", "a.py", None) == "ss = 2\n"
        tiny = FrozenSourceCache(review.subject, repo, captured=None, max_entries=1)
        assert (tiny.source_text("new", "a.py", None), tiny.source_text("new", "b.py", None)) == (
            "ss = 2\n", "bb = 2\n")
    finally:
        if review.inputs.captured is not None:
            review.inputs.captured.close()


async def test_reasoning_effort_wire_identity_and_deadline_cap(tmp_path: Path) -> None:
    seen: list[dict[str, Any]] = []
    def handler(req: httpx.Request) -> httpx.Response:
        seen.append(json.loads(req.content))
        return _chat_response({"targets": [], "claims": [], "need_more_context": {
        "reason": "Need runtime trace.", "paths": [], "symbols": []}} if len(seen) == 1 else _PAYLOAD)
    for provider, url, effort, expected_key, absent_key, expected_val in (
    ("openrouter", _URL, "off", "reasoning", "reasoning_effort", {"effort": "none"}),
    ("openai-compatible", "https://openrouter.ai/api/v1", "medium", "reasoning", "reasoning_effort",
    {"effort": "medium"}),
    ("openai-compatible", "https://api.openai.com/v1", "max", "reasoning_effort", "reasoning", "xhigh")):
        cfg = OneShotConfig(endpoint_url=url, model=_MODEL, provider=provider, reasoning_effort=effort,
        transport=httpx.MockTransport(handler))
        backend, binding = OneShotHttpBackend(cfg), _binding()
        try:
            _ = [ev async for ev in backend.execute(
            tmp_path, AgentRequest("go", output=HostToolOutput(ONE_SHOT_SCHEMAS["discovery"], binding)))]
        finally:
            await backend.cancel()
        assert (seen[-1][expected_key], absent_key in seen[-1]) == (expected_val, False)
    cfg = OneShotConfig(endpoint_url=_URL, model=_MODEL, reasoning_effort="high",
    transport=httpx.MockTransport(lambda _r: _chat_response({ "targets": [], "claims": [],
    "need_more_context": {"reason": "need", "paths": ["pkg/h.py"], "symbols": []}})))
    settings: dict[str, Any] = {}
    record_one_shot_settings(settings, cfg, OneShotOutcome(settled=True, escalate=False, reason=None, stop=None),
    "discovery")
    assert (cfg.bind_identity()["reasoning_effort"], settings["one_shot"]["reasoning_effort"]) == ("high", "high")
    seen_budgets: list[float | None] = []
    def _cap_resolver(_need: ContextNeed, _tok: str, budget_s: float | None = None) -> str | None:
        seen_budgets.append(budget_s)
        return None
    backend = OneShotHttpBackend(cfg, context_resolver=_cap_resolver)
    binding = HostToolBinding(accept=lambda v: v, deadline=clock.monotonic() + 0.5)
    try:
        _ = [ev async for ev in backend.execute(
        tmp_path, AgentRequest("go", output=HostToolOutput(ONE_SHOT_SCHEMAS["discovery"], binding)))]
        assert (len(seen_budgets), seen_budgets[0] is not None) == (1, True)
        assert 0.0 < cast("float", seen_budgets[0]) <= 0.5
        expired = HostToolBinding(accept=lambda v: v, deadline=clock.monotonic() - 1.0)
        with pytest.raises(HostToolFatal) as expired_failure:
            await backend._resolve_followup(  # noqa: SLF001
                1, ContextNeed(reason="x", paths=["a.py"]), "{}",
                SimpleNamespace(binding=expired, request=AgentRequest("go")))  # type: ignore[arg-type]
        assert (expired_failure.value.code, expired.fatal_error is expired_failure.value, len(seen_budgets)) == (
        "deadline_expired", True, 1)
    finally:
        await backend.cancel()


def test_source_resolver_files_with_all_returns_empty_on_git_timeout( tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,) -> None:
    repo = tmp_path / "timeout_repo"
    seed_feature_branch(repo, base={"a.py": "alpha = 1\n"}, feature={"a.py": "alpha = 2\n"})
    review, _ = _review_from_repo(repo, tmp_path / "timeout_state")
    try:
        assert review.inputs.captured is not None
        git_cls, real_run = type(review.inputs.captured.git), type(review.inputs.captured.git).run
        resolver, calls = SourceResolver(review.subject, repo, {}, captured=review.inputs.captured), 0
        def _timeout_once(self: object, *args: object, **kwargs: object) -> object:
            nonlocal calls
            calls += 1
            if calls in {1, 2}:
                raise GitTimeoutError("grep timed out")
            return real_run(self, *args, **kwargs)  # type: ignore[arg-type]
        monkeypatch.setattr(git_cls, "run", _timeout_once)
        assert resolver.files_with_all("new", ["alpha"], timeout=0.05) == []
        assert review.files_with_all("new", ["alpha"], timeout=0.05) == []
        assert review.files_with_all("new", ["alpha"], timeout=5.0) == ["a.py"]
        assert (calls, review.files_with_all("new", ["alpha"], timeout=5.0), calls) == (3, ["a.py"], 3)
    finally:
        if review.inputs.captured is not None:
            review.inputs.captured.close()


async def test_followup_deadline_expiry_between_turns_fails_closed(tmp_path: Path, fake_clock: FakeClock) -> None:
    review, _ = _make_review(tmp_path)
    (attempt_id,) = review.plan("discovery", [("api.py", "caller.py")])
    resolver_calls: list[tuple[ContextNeed, str, float | None]] = []
    def resolver(need: ContextNeed, token: str, budget_s: float | None) -> str:
        resolver_calls.append((need, token, budget_s))
        return "resolved context"
    def handler(_req: httpx.Request) -> httpx.Response:
        fake_clock.advance(61.0)
        return _chat_response({"targets": [], "claims": [], "need_more_context": {
        "reason": "Need caller context.", "paths": ["caller.py"], "symbols": []}})
    cfg = _mock(handler)
    backend = OneShotHttpBackend(cfg, context_resolver=resolver)
    try:
        outcome = await run_one_shot_attempt(
        cfg, review, review.attempts[attempt_id], instructions="Discover.", prompt="Check.",
        budget=_budget(wall_s=60.0), reserves={}, backend=backend)
    finally:
        await backend.cancel()
    binding = review.attempts[attempt_id].binding
    fatal = binding.fatal_error if binding else None
    assert (resolver_calls, outcome.settled, outcome.escalate, outcome.reason,
    outcome.stop.code if outcome.stop else None, isinstance(review.log[-1], AttemptRecord),
    review.log[-1].stop.code if isinstance(review.log[-1], AttemptRecord) and review.log[-1].stop else None,
    fatal.code if fatal else None) == ([], False, False, "host_wall_budget_exhaustion",
    ReasonCode.HOST_WALL_BUDGET_EXHAUSTION, True, ReasonCode.HOST_WALL_BUDGET_EXHAUSTION, "deadline_expired")
    settings: Settings = {}
    record_one_shot_settings(settings, cfg, outcome, "discovery")
    one_shot = cast("dict[str, Any]", settings["one_shot"])
    assert (one_shot["attempts"], one_shot["settled"], one_shot["escalations"], "by_reason" in one_shot) == (
    1, 0, 0, False)


async def test_plain_and_custom_schemas_rewrite_guidance_and_bypass_coercion(tmp_path: Path) -> None:
    seen_bodies: list[dict[str, Any]] = []
    custom_payload: dict[str, object] = {"diagram": "sequenceDiagram\n  A->>B: hi",
                                         "need_more_context": {"note": "optional"}}
    def handler(req: httpx.Request) -> httpx.Response:
        seen_bodies.append(json.loads(req.content))
        return _chat_response({"answer": "ok"} if len(seen_bodies) == 1 else custom_payload)
    backend, binding = OneShotHttpBackend(_mock(handler)), _binding()
    try:
        await run_agent(backend, tmp_path, "Summarize packet.", phase=DaydreamPhase.REVIEW,
        output_schema=_PLAIN_SCHEMA, read_only=True, persist_session=False, host_tools=binding)
        assert binding.accepted_result == {"answer": "ok"}
        user_msg = seen_bodies[0]["messages"][1]["content"]
        assert ("need_more_context" in user_msg, "Answer directly from the supplied packet." in user_msg) == (
            False, True)
        req_events = _events([ev async for ev in backend.execute(
            tmp_path, AgentRequest(f"Summarize.\n\n{ONE_SHOT_SEARCH_GUIDANCE}",
                                   output=HostToolOutput(_PLAIN_SCHEMA, _binding())))], RequestEvent)
        assert (len(req_events), "need_more_context" in req_events[0].prompt,
                req_events[0].system_prompt) == (1, False, None)
        custom_schema: dict[str, Any] = { "type": "object", "properties": { "diagram": {"type": "string"},
        "need_more_context": {"type": ["object", "null"], "properties": {"note": {"type": "string"}}}},
        "required": ["diagram", "need_more_context"], "additionalProperties": False}
        custom_binding = _binding()
        _ = [ev async for ev in backend.execute(
            tmp_path, AgentRequest("go", instructions=f"Build diagram.\n{ONE_SHOT_SEARCH_GUIDANCE}",
                                   output=HostToolOutput(custom_schema, custom_binding)))]
        assert (custom_binding.accepted_result,
            "need_more_context" in seen_bodies[2]["messages"][0]["content"]) == (custom_payload, False)
    finally:
        await backend.cancel()


async def test_slow_stream_hits_total_wall_deadline(tmp_path: Path) -> None:
    backend = OneShotHttpBackend(OneShotConfig( endpoint_url=_URL, model=_MODEL, timeout_s=5.0,
    transport=httpx.MockTransport(lambda _req: httpx.Response(
    200, stream=_TrackingStream(20, b" ", 0.05), headers={"content-type": "application/json"}))))
    binding = HostToolBinding(accept=lambda v: v, deadline=clock.monotonic() + 0.12)
    try:
        with pytest.raises(HostToolFatal) as exc_info:
            _ = [ev async for ev in backend.execute(
            tmp_path, AgentRequest("go", output=HostToolOutput(ONE_SHOT_SCHEMAS["discovery"], binding)))]
    finally:
        await backend.cancel()
    assert exc_info.value.code == "deadline_expired"


@pytest.mark.parametrize(("cost", "tokens", "expected_cost", "expected_source"), [
    (0, True, 0.0, "reported"),
    (0.0042, True, 0.0042, "reported"),
    (2, True, 2.0, "reported"),
    (0.25, False, 0.25, "reported"),
    (None, True, 3e-6, "estimated"),
    (-0.01, True, 3e-6, "estimated"),
    (True, True, 3e-6, "estimated"),
    ("0.01", True, 3e-6, "estimated"),
    ({}, True, 3e-6, "estimated"),
    pytest.param(10**400, True, 3e-6, "estimated", id="overflowing-int"),
    pytest.param(float("inf"), True, 3e-6, "estimated", id="infinite"),
    pytest.param(float("-inf"), True, 3e-6, "estimated", id="negative-infinite"),
    pytest.param(float("nan"), True, 3e-6, "estimated", id="nan"),
])
async def test_one_shot_reported_cost_and_estimate_fallback(
    tmp_path: Path, cost: object, *, tokens: bool, expected_cost: float, expected_source: str,
) -> None:
    """Finite non-negative provider cost wins; invalid or absent cost falls back to static pricing."""
    usage: dict[str, object] = {"cost": cost}
    if tokens:
        usage |= {"prompt_tokens": 10, "completion_tokens": 5}
    payload: dict[str, object] = {"targets": [], "claims": [], "need_more_context": None}
    events, _, _ = await _run_backend(
        tmp_path, _mock(lambda _req: _chat_response(payload, usage=usage)))
    usage_event = next(ev for ev in events if isinstance(ev, UsageEvent))
    # 10 input * $0.10/1M + 5 output * $0.40/1M for deepseek/deepseek-v4.1-flash-1214.
    assert usage_event.cost_usd == pytest.approx(expected_cost)
    assert usage_event.cost_source == expected_source
    if not tokens:
        assert (usage_event.usage.input_tokens, usage_event.usage.output_tokens) == (None, None)


async def test_one_shot_estimate_prefers_priced_response_model_then_falls_back_to_request_model(
    tmp_path: Path,
) -> None:
    payload: dict[str, object] = {"targets": [], "claims": [], "need_more_context": None}
    usage: dict[str, object] = {"prompt_tokens": 10, "completion_tokens": 5}
    response_model = "deepseek/deepseek-v4.1-flash-1017"
    events, _, _ = await _run_backend(
        tmp_path, _mock(lambda _req: _chat_response(payload, model=response_model, usage=usage)))
    usage_event = next(ev for ev in events if isinstance(ev, UsageEvent))
    # 10 input * $0.30/1M + 5 output * $1.20/1M at the response model rate, not the requested 1214 rate.
    assert usage_event.cost_usd == pytest.approx(9e-6)
    assert usage_event.cost_source == "estimated"

    unpriced_response = "unpriced-custom-model"
    events, _, _ = await _run_backend(
        tmp_path, _mock(lambda _req: _chat_response(payload, model=unpriced_response, usage=usage)))
    usage_event = next(ev for ev in events if isinstance(ev, UsageEvent))
    assert usage_event.cost_usd == pytest.approx(3e-6)
    assert usage_event.cost_source == "estimated"

    unpriced_cfg = OneShotConfig(
        endpoint_url="https://api.example.com/v1", model=unpriced_response,
        transport=httpx.MockTransport(lambda _req: _chat_response(payload, model=unpriced_response, usage=usage)),
    )
    events, _, _ = await _run_backend(tmp_path, unpriced_cfg)
    usage_event = next(ev for ev in events if isinstance(ev, UsageEvent))
    assert (usage_event.cost_usd, usage_event.cost_source) == (None, None)


@pytest.mark.parametrize("cost", [
    "bad", pytest.param(10**400, id="overflowing-int"), pytest.param(float("inf"), id="infinite"),
    pytest.param(float("-inf"), id="negative-infinite"), pytest.param(float("nan"), id="nan")])
async def test_one_shot_unpriced_invalid_cost_has_no_cost(tmp_path: Path, cost: object) -> None:
    payload: dict[str, object] = {"targets": [], "claims": [], "need_more_context": None}
    config = OneShotConfig(
        endpoint_url="https://api.example.com/v1", model="unpriced-custom",
        transport=httpx.MockTransport(lambda _req: _chat_response(payload, model="unpriced-custom", usage={
            "prompt_tokens": 10, "completion_tokens": 5, "cost": cost})))
    events, _, _ = await _run_backend(tmp_path, config)
    usage_event = next(ev for ev in events if isinstance(ev, UsageEvent))
    assert (usage_event.cost_usd, usage_event.cost_source) == (None, None)


async def test_one_shot_generation_metadata_success_and_routing(tmp_path: Path) -> None:
    secret = _KEY
    response = _chat_response( _PAYLOAD, headers={
    "X-Request-Id": f"OPENAI_API_KEY={secret} {'r' * 600}", "X-OpenRouter-Provider": "HeaderProvider",
    "X-Upstream-Provider": "LowerPriority-leak", "Set-Cookie": "session=secret",
    "Authorization": "Bearer header-secret", "X-Not-Allowed": "ignored"},
    usage={"prompt_tokens": 10, "completion_tokens": 5, "cost": 0.0042},
    extra={"upstream_provider": f"Reported-{secret}-leak"})
    events, binding, backend = await _run_backend(tmp_path, _mock(lambda _req: response, headers={"Cookie": "leak"}))
    assert (binding.accepted, binding.native_settled, backend.take_escalation_reason(binding)) == (True, True, None)
    usage = next(ev for ev in events if isinstance(ev, UsageEvent))
    turn_end = next(ev for ev in events if isinstance(ev, TurnEndEvent))
    generation = turn_end.generation
    assert generation is not None
    assert (usage.cost_usd, usage.cost_source, generation["response_status"], generation["upstream_provider"],
            generation["sampling"], generation["headers_truncated"], "ttft_ns" in generation) == (0.0042, "reported",
            200, "Reported-[REDACTED_CREDENTIAL]-[REDACTED_CREDENTIAL]", {"temperature": 0}, True, False)
    headers = cast("dict[str, str]", generation["response_headers"])
    assert (set(headers), len(headers["x-request-id"])) == (
        {"x-request-id", "x-openrouter-provider", "x-upstream-provider"}, 512)
    step = step_generation(turn_end)
    gen_json, step_json = json.dumps(generation), json.dumps(step)
    assert ("[REDACTED_CREDENTIAL]" in gen_json and "[REDACTED_CREDENTIAL]" in step_json, all(leak not in
            gen_json + step_json for leak in (secret, "header-secret", "session=secret", "leak"))) == (True, True)
    assert (step is not None, step["sampling"] if step else None, "ttft_ns" in (step or {})) == (
        True, {"temperature": 0}, False)
    events, _, _ = await _run_backend(tmp_path, _mock(lambda _req: _chat_response(
    _PAYLOAD, headers={"X-Provider": "Lowest", "X-Upstream-Provider": "Routed"})))
    routed_generation = next(ev for ev in events if isinstance(ev, TurnEndEvent)).generation
    assert routed_generation is not None
    assert (routed_generation["upstream_provider"], routed_generation["response_headers"],
            "headers_truncated" in routed_generation) == (
        "Routed", {"x-provider": "Lowest", "x-upstream-provider": "Routed"}, False)
    events, binding, backend = await _run_backend(tmp_path, _mock(lambda _req: httpx.Response(
    503, json={"error": "unavailable"},
    headers={"X-Request-Id": "req-503", "X-Upstream-Provider": "Routed503", "Set-Cookie": "secret=1"})))
    non_200_generation = next(ev for ev in events if isinstance(ev, TurnEndEvent)).generation
    assert non_200_generation == {
        "sampling": {"temperature": 0},
        "response_status": 503,
        "response_headers": {"x-request-id": "req-503", "x-upstream-provider": "Routed503"},
        "upstream_provider": "Routed503",
    }
    assert "ttft_ns" not in (non_200_generation or {})
    assert (backend.take_escalation_reason(binding), backend.take_escalation_reason(binding)) == ("http_5xx", None)
    events, binding, backend = await _run_backend(tmp_path, _mock(lambda _req: _chat_response(
    _PAYLOAD, usage={"prompt_tokens": 1, "completion_tokens": 1, "cost": 10**400})))
    overflow_usage = next(ev for ev in events if isinstance(ev, UsageEvent))
    assert overflow_usage.cost_usd == pytest.approx(5e-7)
    assert overflow_usage.cost_source == "estimated"
    _, binding, backend = await _run_backend(
    tmp_path, _mock(lambda _req: httpx.Response(429, json={"error": "rate"})))
    assert backend.take_escalation_reason(binding) == "http_429"


async def test_one_shot_escalation_reason_timeout_and_generation_without_response(
tmp_path: Path, fake_clock: FakeClock, ) -> None:
    def read_timeout(req: httpx.Request) -> httpx.Response: raise httpx.ReadTimeout("slow", request=req)
    events, binding, backend = await _run_backend(tmp_path, _mock(read_timeout))
    assert backend.take_escalation_reason(binding) == "timeout"
    generation = next(ev for ev in events if isinstance(ev, TurnEndEvent)).generation
    assert (generation is not None, generation["sampling"] if generation else None,
            "response_status" in (generation or {}), "ttft_ns" in (generation or {})) == (
        True, {"temperature": 0}, False, False)
    expired = HostToolBinding(accept=lambda value: value, deadline=clock.monotonic() - 1.0)
    expired_backend = OneShotHttpBackend(_mock(lambda _req: _chat_response(_PAYLOAD)))
    try:
        with pytest.raises(HostToolFatal) as exc_info:
            _ = [ev async for ev in expired_backend.execute(
            tmp_path, AgentRequest("go", output=HostToolOutput(ONE_SHOT_SCHEMAS["discovery"], expired)))]
    finally:
        await expired_backend.cancel()
    def wall_timeout(req: httpx.Request) -> httpx.Response:
        fake_clock.advance(10.0)
        raise httpx.ReadTimeout("deadline hit", request=req)
    wall_binding = HostToolBinding(accept=lambda value: value, deadline=clock.monotonic() + 5.0)
    wall_backend = OneShotHttpBackend(_mock(wall_timeout))
    try:
        with pytest.raises(HostToolFatal) as wall_exc:
            _ = [ev async for ev in wall_backend.execute(
            tmp_path, AgentRequest("go", output=HostToolOutput(ONE_SHOT_SCHEMAS["discovery"], wall_binding)))]
    finally:
        await wall_backend.cancel()
    assert (exc_info.value.code, expired_backend.take_escalation_reason(expired), wall_exc.value.code,
    wall_backend.take_escalation_reason(wall_binding)) == (
    "deadline_expired", "timeout", "deadline_expired", "timeout")

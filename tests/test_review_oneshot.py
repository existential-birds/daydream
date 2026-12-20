"""Tests for Seam 3: opt-in stateless one-shot HTTP backend and escalation fast path (#2114)."""

from __future__ import annotations

import asyncio
import gc
import hashlib
import json
import weakref
from typing import TYPE_CHECKING, Any, cast

import httpx
import pytest

from daydream import clock
from daydream.backends import AgentRequest, DiagnosticEvent, HostToolOutput, JsonOutput, TurnEndEvent, UsageEvent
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
    validate_operator_instructions,
)
from daydream.context_fulfillment import FULFILL_TOTAL_MAX_BYTES, fulfill_context_need
from daydream.evidence.models import DAYDREAM_DIRNAME, DaydreamRunFlow, run_directory, run_document_path
from daydream.evidence.recorder import EvidenceRecorder
from daydream.evidence.steps import step_generation
from daydream.git.snapshot import capture_source
from daydream.host_tools import HostToolBinding, HostToolEndpoint, HostToolFatal, HostToolRejected
from daydream.redaction_filters import HOST_TOKEN_FRAMING_PREFIX
from daydream.review_budget import BudgetLedger, ReasonCode
from daydream.review_engine import Review
from daydream.review_oneshot import (
    OneShotOutcome,
    create_one_shot_backend,
    is_one_shot_eligible,
    plan_one_shot_fallback,
    record_one_shot_settings,
    run_one_shot_attempt,
    validate_one_shot_config,
)
from daydream.review_result import analyzed_subject
from daydream.review_stage_inputs import StageInputs
from tests.harness.fake_clock import FakeClock
from tests.harness.git_helpers import commit, git, init_repo, seed_feature_branch, write_and_stage
from tests.harness.trajectory import make_recorder, read_trajectory

if TYPE_CHECKING:
    from collections.abc import AsyncIterator, Callable, Mapping
    from pathlib import Path

    from daydream.backends import AgentEventStream
    from daydream.host_tool_state import JsonObject

BASE: dict[str, str | bytes] = {
    "api.py": "VALUE = 1\nOTHER = 1\n",
    "caller.py": "TOTAL = 10 / 1\n",
}
FEATURE: dict[str, str | bytes] = {
    "api.py": "VALUE = 0\nOTHER = 1\n",
    "caller.py": "TOTAL = 10 / 0\n",
}
_MODEL = "deepseek/deepseek-v4.1-flash-1214"


@pytest.fixture(autouse=True)
def fake_clock(monkeypatch: pytest.MonkeyPatch) -> FakeClock:
    return FakeClock(monotonic_value=100.0).install(monkeypatch)


def _review_from_repo(repo: Path, work_dir: Path) -> tuple[Review, Path]:
    base_sha, head = git(repo, "rev-parse", "main"), git(repo, "rev-parse", "HEAD")
    captured = capture_source(repo, work_dir / "captured", base_sha=base_sha, head_sha=head, local=False, exclude=[])
    diff_path = work_dir / "diff.patch"
    diff_path.write_text(captured.diff, encoding="utf-8")
    inputs = StageInputs.capture(diff_path, captured.files, captured)
    subject = analyzed_subject("committed", head, base_sha, hashlib.sha256(captured.diff.encode()).hexdigest())
    return Review(inputs, "run-oneshot", subject, root=captured.root), diff_path


def _make_review(
    tmp_path: Path,
    base: dict[str, str | bytes] | None = None,
    feature: dict[str, str | bytes] | None = None,
) -> tuple[Review, Path]:
    repo = tmp_path / "subject"
    seed_feature_branch(repo, base=base or BASE, feature=feature or FEATURE)
    return _review_from_repo(repo, tmp_path)


def _make_renamed_review(tmp_path: Path, old_path: str, new_path: str, content: str) -> Review:
    repo = tmp_path / "subject"
    init_repo(repo)
    write_and_stage(repo, old_path, content)
    commit(repo, "base")
    git(repo, "checkout", "-b", "feature")
    git(repo, "mv", old_path, new_path)
    commit(repo, "rename")
    review, _ = _review_from_repo(repo, tmp_path)
    return review


class _ReusableTransport(httpx.AsyncBaseTransport):
    def __init__(self, handler: Callable[[httpx.Request], httpx.Response]) -> None:
        self._handler = handler
        self.closed = False
        self.calls = 0

    async def handle_async_request(self, request: httpx.Request) -> httpx.Response:
        if self.closed:
            raise RuntimeError("shared transport was closed")
        self.calls += 1
        return self._handler(request)

    async def aclose(self) -> None:
        self.closed = True


class _UnreadStream(httpx.AsyncByteStream):
    def __init__(self) -> None:
        self.read_started = False

    async def __aiter__(self) -> AsyncIterator[bytes]:
        self.read_started = True
        yield b"x" * 16


class _OversizedStream(httpx.AsyncByteStream):
    def __init__(self, total_chunks: int = 20, chunk_size: int = 64 * 1024) -> None:
        self._total_chunks = total_chunks
        self._chunk_size = chunk_size
        self.chunks_yielded = 0

    async def __aiter__(self) -> AsyncIterator[bytes]:
        for _ in range(self._total_chunks):
            self.chunks_yielded += 1
            yield b"a" * self._chunk_size


def _source(review: Review, file: str, side: str = "new") -> str:
    return next(opt.source_id for opt in review.targets[file].source_options if opt.side == side)


def _chat_response(  # noqa: PLR0913 -- test response builder mirrors OpenAI chat shapes
    content: Mapping[str, object] | str,
    *,
    status_code: int = 200,
    usage: dict[str, object] | None = None,
    finish_reason: str = "stop",
    msg_id: str = "chatcmpl-oneshot-1",
    model: str = _MODEL,
    headers: dict[str, str] | None = None,
    extra: dict[str, object] | None = None,
) -> httpx.Response:
    text = content if isinstance(content, str) else json.dumps(content)
    body: dict[str, object] = {
        "id": msg_id,
        "model": model,
        "choices": [{"index": 0, "message": {"role": "assistant", "content": text}, "finish_reason": finish_reason}],
    }
    if usage is not None:
        body["usage"] = usage
    if extra is not None:
        body.update(extra)
    try:
        return httpx.Response(status_code, json=body, headers=headers)
    except ValueError:
        # Non-finite provider costs use JSON wire tokens (Infinity/NaN), not standard finite JSON.
        return httpx.Response(status_code, content=json.dumps(body, allow_nan=True), headers=headers)


def _budget(limit: int = 20, wall_s: float = 60.0) -> BudgetLedger:
    return BudgetLedger("committed:oneshot", deadline=clock.monotonic() + wall_s, limit=limit, start_floor=1)


def _config(
    transport: httpx.AsyncBaseTransport,
    *,
    endpoint_url: str = "https://api.example.com/v1",
    api_key: str | None = "sk-test-secret-123456",
    headers: dict[str, str] | None = None,
) -> OneShotConfig:
    return OneShotConfig(
        endpoint_url=endpoint_url,
        model=_MODEL,
        provider="deepseek",
        api_key=api_key,
        headers=headers or {},
        transport=transport,
    )


def _claim_payload(review: Review, *, file: str = "api.py", source_id: str | None = None) -> dict[str, Any]:
    cited = source_id or _source(review, file)
    return {
        "uid": "",
        "revision": 0,
        "title": "Zero divisor introduced",
        "payload": {
            "claim": "VALUE changes to zero, triggering ZeroDivisionError in callers.",
            "trigger": "caller.py divides by zero.",
            "consequence": "Unhandled ZeroDivisionError at runtime.",
            "grounds": "api.py sets VALUE = 0 on line 1.",
            "file": file,
            "line": 1,
            "severity": "high",
            "evidence_refs": [{"source_id": cited, "basis": "supplied_diff", "source_range": None}],
        },
    }


def _reviewed(*targets: str) -> list[dict[str, Any]]:
    return [{"target_id": t, "status": "reviewed", "reason": "", "evidence_refs": []} for t in targets]


@pytest.mark.parametrize(
    "kwargs",
    [
        {"endpoint_url": "http://api.example.com/v1", "model": _MODEL},
        {"endpoint_url": "ftp://localhost/v1", "model": _MODEL},
        {"endpoint_url": "https://user:pass@api.example.com/v1", "model": _MODEL},
        {"endpoint_url": "https://token@api.example.com/v1", "model": _MODEL},
        {"endpoint_url": "https://api.example.com/v1?api_key=abc", "model": _MODEL},
        {"endpoint_url": "https://api.example.com/v1#frag", "model": _MODEL},
        {"endpoint_url": "https:///v1", "model": _MODEL},
        {"endpoint_url": "https://api.example.com/v1", "model": "   "},
        {"endpoint_url": "https://api.example.com/v1", "model": _MODEL, "provider": ""},
        {"endpoint_url": "https://api.example.com/v1", "model": _MODEL, "timeout_s": 0.0},
        {"endpoint_url": "https://api.example.com/v1", "model": _MODEL, "timeout_s": float("nan")},
        {"endpoint_url": "https://api.example.com/v1", "model": _MODEL, "timeout_s": True},
        {"endpoint_url": "https://api.example.com/v1", "model": _MODEL, "max_discovery_targets": 0},
        {"endpoint_url": "https://api.example.com/v1", "model": _MODEL, "max_discovery_targets": True},
        {"endpoint_url": "https://api.example.com/v1", "model": _MODEL, "max_discovery_bytes": -1},
        {"endpoint_url": "https://api.example.com/v1", "model": _MODEL, "discovery": 1},
        {"endpoint_url": "https://api.example.com/v1", "model": _MODEL, "challenge": 0},
        {"endpoint_url": "https://api.example.com/v1", "model": _MODEL, "api_key_env": "  "},
        {"endpoint_url": "https://api.example.com/v1", "model": _MODEL, "api_key": 123},
        {"endpoint_url": "https://api.example.com/v1", "model": _MODEL, "headers": ["not-a-mapping"]},
        {"endpoint_url": "https://api.example.com/v1", "model": _MODEL, "headers": {" ": "val"}},
        {"endpoint_url": "https://api.example.com/v1", "model": _MODEL, "reasoning_effort": "turbo"},
        {"endpoint_url": "https://api.example.com/v1", "model": _MODEL, "reasoning_effort": 123},
    ],
)
def test_one_shot_config_rejects_invalid_inputs(kwargs: dict[str, Any]) -> None:
    with pytest.raises(ValueError, match="one-shot"):
        OneShotConfig(**kwargs)


def test_one_shot_config_rejects_overflowing_timeout_s() -> None:
    with pytest.raises(ValueError, match="timeout_s"):
        OneShotConfig(endpoint_url="https://api.example.com/v1", model=_MODEL, timeout_s=10**400)


def test_one_shot_config_allows_https_and_loopback_and_hides_secrets() -> None:
    for url in ("https://api.example.com/v1", "http://127.0.0.1:8080/v1", "http://localhost:9000", "http://[::1]:8000"):
        cfg = OneShotConfig(
            endpoint_url=url,
            model=_MODEL,
            provider="openai-compatible",
            api_key="sk-super-secret-value",
            api_key_env="FALLBACK_KEY",
            headers={"X-Secret-Header": "hdr-secret-value"},
        )
        rendered = repr(cfg)
        assert "sk-super-secret-value" not in rendered
        assert "hdr-secret-value" not in rendered
        assert "X-Secret-Header" not in rendered
        assert cfg.bind_identity() == {"endpoint_url": url, "model": _MODEL, "provider": "openai-compatible"}
        assert cfg.resolve_api_key({"FALLBACK_KEY": "env-key"}) == "sk-super-secret-value"

    env_cfg = OneShotConfig(endpoint_url="https://api.example.com/v1", model=_MODEL, api_key="", api_key_env="MY_KEY")
    assert env_cfg.resolve_api_key({"MY_KEY": "from-env"}) == "from-env"
    assert env_cfg.resolve_api_key({}) is None
    assert OneShotConfig(endpoint_url="https://api.example.com/v1", model=_MODEL).resolve_api_key({}) is None
    assert validate_one_shot_config(None) is None
    assert validate_one_shot_config(env_cfg) is env_cfg
    with pytest.raises(ValueError, match="OneShotConfig"):
        validate_one_shot_config("not-a-config")


async def test_eligibility_gates_for_discovery_challenge_and_other_kinds(tmp_path: Path) -> None:
    review, _ = _make_review(tmp_path)
    (disc_id,) = review.plan("discovery", [("api.py", "caller.py")])
    disc = review.attempts[disc_id]
    cfg = OneShotConfig(endpoint_url="https://api.example.com/v1", model=_MODEL)

    assert not is_one_shot_eligible(None, disc, review, supply=True, incremental=False, has_omitted_claims=False)
    assert is_one_shot_eligible(cfg, disc, review, supply=True, incremental=False, has_omitted_claims=False)
    assert not is_one_shot_eligible(cfg, disc, review, supply=False, incremental=False, has_omitted_claims=False)
    assert not is_one_shot_eligible(cfg, disc, review, supply=True, incremental=True, has_omitted_claims=False)

    disabled = OneShotConfig(endpoint_url="https://api.example.com/v1", model=_MODEL, discovery=False)
    assert not is_one_shot_eligible(disabled, disc, review, supply=True, incremental=False, has_omitted_claims=False)

    small_count = OneShotConfig(endpoint_url="https://api.example.com/v1", model=_MODEL, max_discovery_targets=1)
    assert not is_one_shot_eligible(small_count, disc, review, supply=True, incremental=False, has_omitted_claims=False)

    small_bytes = OneShotConfig(endpoint_url="https://api.example.com/v1", model=_MODEL, max_discovery_bytes=10)
    assert not is_one_shot_eligible(small_bytes, disc, review, supply=True, incremental=False, has_omitted_claims=False)

    review.close(disc_id)
    for kind in ("follow_up", "cross_assignment"):
        (other_id,) = review.plan(kind, [("api.py",)])
        assert not is_one_shot_eligible(
            cfg, review.attempts[other_id], review, supply=True, incremental=False, has_omitted_claims=False
        )
        review.close(other_id)

    # Hard-denied security paths (current and pre-rename) fail discovery eligibility
    auth_review, _ = _make_review(
        tmp_path / "auth", base={"auth/login.py": "OK = True\n"}, feature={"auth/login.py": "OK = False\n"}
    )
    (auth_id,) = auth_review.plan("discovery", [("auth/login.py",)])
    assert not is_one_shot_eligible(
        cfg, auth_review.attempts[auth_id], auth_review, supply=True, incremental=False, has_omitted_claims=False
    )
    rename_review = _make_renamed_review(tmp_path / "rename_auth", "auth/login.py", "plain.py", "OK = True\n")
    (rename_id,) = rename_review.plan("discovery", [("plain.py",)])
    assert not is_one_shot_eligible(
        cfg, rename_review.attempts[rename_id], rename_review, supply=True, incremental=False, has_omitted_claims=False
    )

    # Challenge eligibility requires challenge=True, non-empty claims, and zero omitted claims
    (seed_id,) = review.plan("discovery", [("api.py", "caller.py")])
    binding, _ = review.open(seed_id, budget=_budget(), reserves={}, incremental=False)
    async with binding.attempt(HostToolEndpoint):
        payload: dict[str, Any] = {"targets": _reviewed("api.py", "caller.py"), "claims": [_claim_payload(review)]}
        binding.admit("seed-1", "structured_output", payload, terminal=True)
        binding.submit("seed-1", payload)
    review.close(seed_id)
    claim = next(iter(review.claims.values()))
    (chal_id,) = review.plan("challenge", claims=[{claim.uid: claim.revision}])
    chal = review.attempts[chal_id]
    no_chal = OneShotConfig(endpoint_url="https://api.example.com/v1", model=_MODEL, challenge=False)
    assert is_one_shot_eligible(cfg, chal, review, supply=False, incremental=False, has_omitted_claims=False)
    assert not is_one_shot_eligible(cfg, chal, review, supply=False, incremental=False, has_omitted_claims=True)
    assert not is_one_shot_eligible(no_chal, chal, review, supply=False, incremental=False, has_omitted_claims=False)


def _assert_discovery_evidence(
    recorder: EvidenceRecorder, review: Review, claim_uid: str
) -> None:
    _, raw_doc = recorder.reference().validated("run-oneshot")
    doc = cast("dict[str, Any]", raw_doc)
    extra = doc["extra"]
    (context,) = extra["request_contexts"].values()
    assert (context["tools"], context["tools_sha256"]) == ([], hashlib.sha256(b"[]").hexdigest())
    recorded_prompt = context["system_prompt"]
    assert "SECRET_OPERATOR_CANARY_RULE_99" not in recorded_prompt
    assert "[withheld:" in recorded_prompt

    subtrajectories = extra["subtrajectories"]
    assert len(subtrajectories) == 1
    invocation = subtrajectories[0]
    assert invocation["requests"][0]["backend"] == "one_shot_http"
    assert invocation["requests"][0]["controls"]["tool_count"] == 0
    assert review.provenance.created[claim_uid] == (recorder.trajectory_id, invocation["invocation_id"])

    agent_step = next(step for step in doc["steps"] if step["source"] == "agent")
    assert agent_step["tool_calls"][0]["function_name"] == "structured_output"
    tool_call_id = agent_step["tool_calls"][0]["tool_call_id"]
    assert agent_step["observation"]["results"][0]["source_call_id"] == tool_call_id
    assert agent_step["observation"]["results"][0]["extra"]["is_error"] is False
    metrics = agent_step["metrics"]
    assert (metrics["prompt_tokens"], metrics["completion_tokens"], metrics["cached_tokens"]) == (1000, 200, 400)
    assert metrics["extra"]["reasoning_tokens"] == 40
    # 1000 input (cached falls back to input) @ $0.10/1M + 200 output @ $0.40/1M = $0.00018
    assert metrics["cost_usd"] == pytest.approx(0.00018)


async def test_discovery_one_shot_direct_admission_records_evidence_and_provenance(tmp_path: Path) -> None:
    review, _ = _make_review(tmp_path)
    (attempt_id,) = review.plan("discovery", [("api.py", "caller.py")])
    captured_requests: list[tuple[str, dict[str, str], dict[str, Any]]] = []

    def handler(req: httpx.Request) -> httpx.Response:
        captured_requests.append((str(req.url), dict(req.headers), json.loads(req.content)))
        return _chat_response(
            {"targets": _reviewed("api.py", "caller.py"), "claims": [_claim_payload(review)],
             "need_more_context": None},
            usage={"prompt_tokens": 1000, "completion_tokens": 200,
                   "prompt_tokens_details": {"cached_tokens": 400},
                   "completion_tokens_details": {"reasoning_tokens": 40}},
        )

    operator = validate_operator_instructions("SECRET_OPERATOR_CANARY_RULE_99")
    assert operator is not None
    instructions = build_dispatch_instructions(
        "discovery", "Check correctness.", "tok-frame-1",
        DispatchPromptOptions(supplied=True, incremental_admission=False, focused_cross=False,
                              advisory_hints=False, operator=operator),
    )
    cfg = _config(httpx.MockTransport(handler), headers={"X-Custom-Header": "ok"})
    recorder = EvidenceRecorder(
        path=run_document_path(run_directory(tmp_path / "evidence" / DAYDREAM_DIRNAME, "run-oneshot")),
        run_flow=DaydreamRunFlow.COMMITTED_REVIEW, target_dir=tmp_path / "evidence", session_id="run-oneshot",
    )

    async with recorder:
        outcome = await run_one_shot_attempt(
            cfg, review, review.attempts[attempt_id], instructions=instructions,
            prompt="tok-frame-1 Review api.py and caller.py", budget=_budget(),
            reserves={"challenge_s": 30.0}, recorded_system_prompt=operator.recorded,
        )

    assert outcome == OneShotOutcome(settled=True, escalate=False, reason=None, stop=None)
    assert len(captured_requests) == 1
    req_url, req_headers, req_body = captured_requests[0]
    assert (req_url, req_headers["authorization"], req_headers["x-custom-header"]) == (
        "https://api.example.com/v1/chat/completions", "Bearer sk-test-secret-123456", "ok"
    )
    assert (req_body["model"], req_body["temperature"]) == (_MODEL, 0)
    assert "tools" not in req_body
    assert req_body["response_format"]["json_schema"]["schema"] == ONE_SHOT_SCHEMAS["discovery"]
    assert ONE_SHOT_SEARCH_GUIDANCE in req_body["messages"][0]["content"]
    assert "SECRET_OPERATOR_CANARY_RULE_99" in req_body["messages"][0]["content"]

    assert isinstance(review.decisions["api.py"], ReviewedDecision)
    assert isinstance(review.decisions["caller.py"], ReviewedDecision)
    claim = next(iter(review.claims.values()))
    assert claim.attempt_id == attempt_id
    record = review.log[0]
    assert isinstance(record, AttemptRecord)
    assert (record.route, record.accepted, record.settled, record.cleanup_complete, record.stop) == (
        "one_shot", True, True, True, None
    )
    _assert_discovery_evidence(recorder, review, claim.uid)

    settings: Settings = {}
    record_one_shot_settings(settings, cfg, outcome, "discovery")
    assert settings["one_shot"] == {
        "endpoint_url": "https://api.example.com/v1", "provider": "deepseek", "model": _MODEL,
        "attempts": 1, "settled": 1, "escalations": 0,
        "by_kind": {"discovery": {"attempts": 1, "settled": 1, "escalations": 0}},
    }


async def test_challenge_one_shot_direct_admission_judges_fresh(tmp_path: Path) -> None:
    review, _ = _make_review(tmp_path)
    (disc_id,) = review.plan("discovery", [("api.py", "caller.py")])

    def _shared_handler(req: httpx.Request) -> httpx.Response:
        schema_props = json.loads(req.content)["response_format"]["json_schema"]["schema"]["properties"]
        if "verdicts" not in schema_props:
            return _chat_response({
                "targets": _reviewed("api.py", "caller.py"),
                "claims": [_claim_payload(review)],
                "need_more_context": None,
            })
        claim = next(iter(review.claims.values()))
        return _chat_response({
            "verdicts": [{
                "uid": claim.uid,
                "revision": claim.revision,
                "verdict": "confirmed",
                "duplicate_of": None,
                "grounds": "Verified division by zero in caller.py against api.py.",
                "evidence_refs": [],
            }],
            "claims": [],
            "need_more_context": None,
        })

    # Reusing one caller-supplied transport across consecutive attempts on the same OneShotConfig must not close it.
    transport = _ReusableTransport(_shared_handler)
    shared_cfg = _config(transport, endpoint_url="https://api.example.com/v1/chat/completions")
    disc_out = await run_one_shot_attempt(
        shared_cfg, review, review.attempts[disc_id],
        instructions="Discover.", prompt="Check.", budget=_budget(), reserves={},
    )
    assert disc_out.settled is True
    assert transport.closed is False
    claim = next(iter(review.claims.values()))

    (chal_id,) = review.plan("challenge", claims=[{claim.uid: claim.revision}])
    assert chal_id != claim.revised_by
    chal_out = await run_one_shot_attempt(
        shared_cfg, review, review.attempts[chal_id],
        instructions="Challenge.", prompt="Verify claim.", budget=_budget(), reserves={},
    )

    assert chal_out == OneShotOutcome(settled=True, escalate=False, reason=None, stop=None)
    assert (transport.closed, transport.calls) == (False, 2)
    judged = review.claims[claim.uid]
    assert judged.disposition == "confirmed"
    assert judged.judged_fresh() is True
    assert isinstance(review.log[-1], AttemptRecord)
    assert (review.log[-1].route, review.log[-1].accepted) == ("one_shot", True)
    await transport.aclose()
    assert transport.closed is True


async def _assert_escalation_fallback(
    review: Review, cfg: OneShotConfig, attempt_id: str, outcome: OneShotOutcome
) -> None:
    attempt = review.attempts[attempt_id]
    is_challenge = attempt.kind == "challenge"
    keys = (
        tuple(f"{uid}@{rev}" for uid, rev in outcome.remaining_claims.items())
        if is_challenge
        else outcome.remaining_targets
    )

    def _plan_same() -> str:
        if is_challenge:
            return review.plan("challenge", claims=[outcome.remaining_claims])[0]
        return review.plan("discovery", [outcome.remaining_targets])[0]

    def _assert_assigned(new_id: str | None, old_id: str) -> str:
        assert new_id is not None
        assert new_id != old_id
        assert review.attempts[new_id].kind == attempt.kind
        if is_challenge:
            assert review.attempts[new_id].claims == outcome.remaining_claims
        else:
            assert review.attempts[new_id].targets == outcome.remaining_targets
        assert review.owners == dict.fromkeys(keys, new_id)
        return new_id

    # Default keep_ownership=False released ownership; fallback replans and fails closed if already held.
    fallback_id = _assert_assigned(plan_one_shot_fallback(review, attempt, outcome), attempt_id)
    with pytest.raises(ValueError, match="attempts take only"):
        plan_one_shot_fallback(review, attempt, outcome)
    review.close(fallback_id)
    assert review.owners == {}

    # keep_ownership=True preserves ownership on the original attempt until atomic continue_attempt transfer.
    held_id = _plan_same()
    held_out = await run_one_shot_attempt(
        cfg, review, review.attempts[held_id], instructions="Retry.", prompt="Check.",
        budget=_budget(), reserves={}, keep_ownership=True,
    )
    assert (held_out.settled, held_out.escalate, held_out.stop) == (False, True, None)
    assert review.owners == dict.fromkeys(keys, held_id)
    with pytest.raises(ValueError, match="attempts take only"):
        _plan_same()
    held_fb = _assert_assigned(plan_one_shot_fallback(review, review.attempts[held_id], held_out), held_id)
    with pytest.raises(ValueError, match="attempts take only"):
        plan_one_shot_fallback(review, review.attempts[held_id], held_out)
    review.close(held_fb)
    assert review.owners == {}


async def test_need_more_context_escalation_is_atomic_for_discovery_and_challenge(tmp_path: Path) -> None:
    review, _ = _make_review(tmp_path)
    (disc_id,) = review.plan("discovery", [("api.py", "caller.py")])
    # Even when targets and claims are populated alongside need_more_context, NOTHING may install.
    disc_cfg = _config(
        httpx.MockTransport(
            lambda _req: _chat_response({
                "targets": _reviewed("api.py", "caller.py"),
                "claims": [_claim_payload(review)],
                "need_more_context": {
                    "reason": "Need full caller graph across untouched modules.",
                    "paths": ["caller.py"],
                    "symbols": ["TOTAL"],
                },
            })
        )
    )
    disc_out = await run_one_shot_attempt(
        disc_cfg, review, review.attempts[disc_id],
        instructions="Discover.", prompt="Check.", budget=_budget(), reserves={},
    )
    assert (disc_out.settled, disc_out.escalate, disc_out.stop) == (False, True, None)
    assert disc_out.remaining_targets == ("api.py", "caller.py")
    assert review.decisions == {}
    assert review.claims == {}
    assert review.owners == {}
    assert isinstance(review.log[-1], AttemptRecord)
    assert (review.log[-1].route, review.log[-1].accepted, review.log[-1].stop) == ("one_shot_escalated", False, None)
    await _assert_escalation_fallback(review, disc_cfg, disc_id, disc_out)

    # Seed one claim, then escalate challenge with verdicts populated alongside need_more_context
    (seed_id,) = review.plan("discovery", [("api.py", "caller.py")])
    seed_cfg = _config(
        httpx.MockTransport(
            lambda _req: _chat_response({
                "targets": _reviewed("api.py", "caller.py"),
                "claims": [_claim_payload(review)],
                "need_more_context": None,
            })
        )
    )
    seed_out = await run_one_shot_attempt(
        seed_cfg, review, review.attempts[seed_id],
        instructions="Discover.", prompt="Check.", budget=_budget(), reserves={},
    )
    assert plan_one_shot_fallback(review, review.attempts[seed_id], seed_out) is None
    claim = next(iter(review.claims.values()))
    (chal_id,) = review.plan("challenge", claims=[{claim.uid: claim.revision}])
    chal_cfg = _config(
        httpx.MockTransport(
            lambda _req: _chat_response({
                "verdicts": [{
                    "uid": claim.uid,
                    "revision": claim.revision,
                    "verdict": "rejected",
                    "duplicate_of": None,
                    "grounds": "Premature guess.",
                    "evidence_refs": [],
                }],
                "claims": [],
                "need_more_context": {"reason": "Need caller tests.", "paths": ["tests/test_api.py"], "symbols": []},
            })
        )
    )
    chal_out = await run_one_shot_attempt(
        chal_cfg, review, review.attempts[chal_id],
        instructions="Challenge.", prompt="Verify.", budget=_budget(), reserves={},
    )
    assert (chal_out.settled, chal_out.escalate, chal_out.stop) == (False, True, None)
    assert chal_out.remaining_claims == {claim.uid: claim.revision}
    assert review.claims[claim.uid].disposition == "unresolved"
    assert review.claims[claim.uid].verdicts == []
    assert review.owners == {}
    assert isinstance(review.log[-1], AttemptRecord)
    assert (review.log[-1].route, review.log[-1].accepted, review.log[-1].stop) == ("one_shot_escalated", False, None)
    await _assert_escalation_fallback(review, chal_cfg, chal_id, chal_out)


async def test_operational_and_domain_failures_fail_open_to_escalation(tmp_path: Path) -> None:
    review, _ = _make_review(tmp_path)

    def _connect_error(req: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError("refused sk-test-secret-123456", request=req)

    def _read_timeout(req: httpx.Request) -> httpx.Response:
        raise httpx.ReadTimeout("timed out before wall deadline", request=req)

    unread_stream = _UnreadStream()
    oversized_stream = _OversizedStream()

    cases = (
        ("http_500", lambda _req: httpx.Response(500, text="server error sk-test-secret-123456")),
        ("connect_error", _connect_error),
        ("read_timeout", _read_timeout),
        ("oversized_content_length", lambda _req: httpx.Response(
            200, headers={"Content-Length": str(ONE_SHOT_MAX_RESPONSE_BYTES + 1)}, stream=unread_stream)),
        ("oversized_stream", lambda _req: httpx.Response(200, stream=oversized_stream)),
        ("non_json_body", lambda _req: httpx.Response(
            200, content=b"<html>502</html>", headers={"Content-Length": "invalid"})),
        ("empty_choices", lambda _req: httpx.Response(200, json={"id": "x", "choices": [], "usage": {}})),
        ("missing_content", lambda _req: httpx.Response(200, json={"id": "x", "choices": [{"message": {}}]})),
        ("malformed_json", lambda _req: _chat_response("{not valid json")),
        ("non_dict_json", lambda _req: _chat_response("[1, 2]")),
        ("nan_json", lambda _req: _chat_response('{"targets": NaN}')),
        ("schema_error", lambda _req: _chat_response({"targets": _reviewed("api.py"), "unexpected_extra": True})),
        ("bad_source_id", lambda _req: _chat_response({
            "targets": _reviewed("api.py", "caller.py"),
            "claims": [_claim_payload(review, source_id="source:99999")],
            "need_more_context": None,
        })),
    )

    for case, handler in cases:
        (attempt_id,) = review.plan("discovery", [("api.py", "caller.py")])
        outcome = await run_one_shot_attempt(
            _config(httpx.MockTransport(handler)),
            review,
            review.attempts[attempt_id],
            instructions="Discover.",
            prompt="Check.",
            budget=_budget(),
            reserves={},
        )
        assert (outcome.settled, outcome.escalate, outcome.stop) == (False, True, None), case
        assert outcome.remaining_targets == ("api.py", "caller.py"), case
        assert review.decisions == {}, case
        assert review.claims == {}, case
        assert review.owners == {}, case
        assert isinstance(review.log[-1], AttemptRecord)
        assert (review.log[-1].route, review.log[-1].accepted, review.log[-1].stop) == (
            "one_shot_escalated", False, None
        )
    assert unread_stream.read_started is False
    assert 1 <= oversized_stream.chunks_yielded < 20

    # CR/LF headers are refused; opaque api_key and bare bearer tokens in headers are scrubbed from diagnostics.
    with pytest.raises(ValueError, match="headers"):
        OneShotConfig(endpoint_url="https://api.example.com/v1", model="m", headers={"X-Bad": "a\r\nb"})
    opaque_key, opaque_hdr = "OPAQUE-KEY-98765", "OPAQUE-HDR-43210"

    def _leaky_error(req: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError(f"leaked {opaque_key} and {opaque_hdr}", request=req)

    leaky_cfg = OneShotConfig(
        endpoint_url="https://api.example.com/v1", model="m", api_key=opaque_key,
        headers={"Authorization": f"Bearer {opaque_hdr}"}, transport=httpx.MockTransport(_leaky_error),
    )
    scrub_binding = HostToolBinding(accept=lambda _v: {"ok": True}, deadline=clock.monotonic() + 30.0)
    scrub_backend = OneShotHttpBackend(leaky_cfg)
    try:
        scrub_events = [ev async for ev in scrub_backend.execute(
            tmp_path, AgentRequest("go", output=HostToolOutput(ONE_SHOT_SCHEMAS["discovery"], scrub_binding)))]
    finally:
        await scrub_backend.cancel()
    diags = [ev for ev in scrub_events if isinstance(ev, DiagnosticEvent)]
    assert len(diags) == 1
    assert opaque_key not in diags[0].message
    assert opaque_hdr not in diags[0].message


async def test_partial_submission_escalates_remaining_targets_only(tmp_path: Path) -> None:
    review, _ = _make_review(tmp_path)
    (attempt_id,) = review.plan("discovery", [("api.py", "caller.py")])
    cfg = _config(
        httpx.MockTransport(
            lambda _req: _chat_response({"targets": _reviewed("api.py"), "claims": [], "need_more_context": None})
        )
    )
    rec = make_recorder(tmp_path / "rec_partial")
    async with rec:
        outcome = await run_one_shot_attempt(
            cfg, review, review.attempts[attempt_id],
            instructions="Discover.", prompt="Check.", budget=_budget(), reserves={},
        )
    assert [(ev["status"], ev.get("reason_code"))
            for ev in read_trajectory(rec.path)["extra"]["phase_events"] if ev["event"] == "phase_end"] == [
        ("succeeded", None)]
    assert (outcome.settled, outcome.escalate, outcome.reason) == (False, True, "partial_submission")
    assert outcome.remaining_targets == ("caller.py",)
    assert isinstance(review.decisions["api.py"], ReviewedDecision)
    assert "caller.py" not in review.decisions
    assert review.owners == {}


async def _assert_tampered_one_shot_fails_closed(
    review: Review, diff_path: Path, cfg: OneShotConfig, monkeypatch: pytest.MonkeyPatch,
) -> None:
    from daydream.observability import spans as obs_spans  # noqa: PLC0415

    for tamper in (True, False):
        (drift_id,) = review.plan("discovery", [("api.py",)])
        tamper_traces: list[tuple[str, Mapping[str, object]]] = []
        with monkeypatch.context() as mp:
            if tamper:
                def _tamper(_req: httpx.Request) -> httpx.Response:
                    diff_path.write_text("tampered\n", encoding="utf-8")
                    return _chat_response({"targets": _reviewed("api.py"), "claims": [], "need_more_context": None})
                drift_cfg = _config(httpx.MockTransport(_tamper))
            else:
                drift_cfg = cfg
                mp.setattr(obs_spans, "record_active_event",
                           lambda name, attrs, out=tamper_traces: out.append((name, dict(attrs))))
            drift_out = await run_one_shot_attempt(
                drift_cfg, review, review.attempts[drift_id],
                instructions="Discover.", prompt="Check.", budget=_budget(), reserves={},
            )
        assert (drift_out.settled, drift_out.escalate) == (False, False)
        assert "api.py" not in review.decisions
        binding = review.attempts[drift_id].binding
        assert binding is not None
        assert binding.fatal_error is not None
        assert binding.fatal_error.code == "input_unavailable"
        if not tamper:
            assert [(n, a.get("daydream.stop.code")) for n, a in tamper_traces] == [
                ("daydream.stop", "backend_failure")]


async def _assert_unclean_one_shot_fails_closed(
    review: Review, cfg: OneShotConfig, monkeypatch: pytest.MonkeyPatch,
) -> None:
    (unclean_id,) = review.plan("discovery", [("caller.py",)])
    payload = {"targets": _reviewed("caller.py"), "claims": [], "need_more_context": None}
    unclean_backend = create_one_shot_backend(
        _config(httpx.MockTransport(lambda _req: _chat_response(payload))), review)
    orig_exec = unclean_backend.execute

    async def _unclean_execute(cwd: Path, request: AgentRequest) -> AgentEventStream:
        async for ev in orig_exec(cwd, request):
            yield ev
        assert isinstance(request.output, HostToolOutput)
        request.output.binding.cleanup_complete = False

    monkeypatch.setattr(unclean_backend, "execute", _unclean_execute)
    try:
        unclean_out = await run_one_shot_attempt(
            cfg, review, review.attempts[unclean_id], instructions="Discover.", prompt="Check.",
            budget=_budget(), reserves={}, backend=unclean_backend)
    finally:
        await unclean_backend.cancel()
    assert (unclean_out.settled, unclean_out.stop is not None and unclean_out.stop.code) == (
        False, ReasonCode.BACKEND_FAILURE)


async def _assert_one_shot_exception_phase_fails(
    review: Review, monkeypatch: pytest.MonkeyPatch,
) -> None:
    from daydream import agent  # noqa: PLC0415

    (exc_id,) = review.plan("discovery", [("api.py",)])
    orig_run = agent.run_agent

    async def _raise_run(*_a: object, **_kw: object) -> object:
        raise RuntimeError("transient transport error")

    monkeypatch.setattr(agent, "run_agent", _raise_run)
    try:
        exc_out = await run_one_shot_attempt(
            _config(httpx.MockTransport(lambda _req: _chat_response({"targets": [], "claims": []}))),
            review, review.attempts[exc_id], instructions="Discover.", prompt="Check.",
            budget=_budget(), reserves={})
    finally:
        monkeypatch.setattr(agent, "run_agent", orig_run)
    assert (exc_out.settled, exc_out.escalate, exc_out.stop) == (False, True, None)


async def _assert_pre_agent_one_shot_cancel(
    review: Review, cfg: OneShotConfig, monkeypatch: pytest.MonkeyPatch,
) -> None:
    from daydream.observability import spans as obs_spans  # noqa: PLC0415

    pre_traces: list[tuple[str, Mapping[str, object]]] = []
    pre_budget = _budget()
    with monkeypatch.context() as mp:
        mp.setattr(obs_spans, "record_active_event", lambda name, attrs: pre_traces.append((name, dict(attrs))))
        mp.setattr(review, "check", lambda: (_ for _ in ()).throw(RuntimeError("transient fs hiccup")))
        (pre_exc_id,) = review.plan("discovery", [("caller.py",)])
        pre_out = await run_one_shot_attempt(
            cfg, review, review.attempts[pre_exc_id], instructions="Discover.", prompt="Check.",
            budget=pre_budget, reserves={},
        )
        assert (pre_out.settled, pre_out.escalate, pre_out.reason, pre_out.stop) == (False, True, "other", None)
        assert (pre_budget.stopped, pre_traces) == (None, [])
        assert isinstance(review.log[-1], AttemptRecord)
        assert (review.log[-1].route, review.log[-1].stop) == ("one_shot_escalated", None)

    with monkeypatch.context() as mp:
        mp.setattr(obs_spans, "record_active_event", lambda name, attrs: pre_traces.append((name, dict(attrs))))
        mp.setattr(review, "check", lambda: (_ for _ in ()).throw(asyncio.CancelledError()))
        (pre_cancel_id,) = review.plan("discovery", [("caller.py",)])
        with pytest.raises(asyncio.CancelledError):
            await run_one_shot_attempt(
                cfg, review, review.attempts[pre_cancel_id], instructions="Discover.", prompt="Check.",
                budget=_budget(), reserves={},
            )
    assert [(n, a.get("daydream.stop.code")) for n, a in pre_traces] == [("daydream.stop", "interruption")]
    rec = review.log[-1]
    assert isinstance(rec, AttemptRecord)
    assert rec.stop is not None
    assert (rec.route, rec.stop.code) == ("one_shot", ReasonCode.INTERRUPTION)


async def test_hard_stops_cancellation_and_backend_guards_fail_closed(
    tmp_path: Path, fake_clock: FakeClock, monkeypatch: pytest.MonkeyPatch,
) -> None:
    review, diff_path = _make_review(tmp_path)
    cfg = _config(httpx.MockTransport(lambda _req: _chat_response({"targets": [], "claims": []})))
    rec = make_recorder(tmp_path / "rec_oneshot_guards")
    async with rec:
        (expired_id,) = review.plan("discovery", [("api.py",)])
        expired_out = await run_one_shot_attempt(
            cfg, review, review.attempts[expired_id],
            instructions="Discover.", prompt="Check.", budget=_budget(wall_s=0.0), reserves={},
        )
        assert (expired_out.settled, expired_out.escalate) == (False, False)
        assert expired_out.stop is not None
        assert expired_out.stop.code == ReasonCode.HOST_WALL_BUDGET_EXHAUSTION

        (tool_id,) = review.plan("discovery", [("api.py",)])
        tool_out = await run_one_shot_attempt(
            cfg, review, review.attempts[tool_id],
            instructions="Discover.", prompt="Check.", budget=_budget(limit=0), reserves={},
        )
        assert (tool_out.settled, tool_out.escalate) == (False, False)
        assert tool_out.stop is not None
        assert tool_out.stop.code == ReasonCode.HOST_TOOL_BUDGET_EXHAUSTION

        (timeout_id,) = review.plan("discovery", [("api.py",)])

        def deadline_timeout(req: httpx.Request) -> httpx.Response:
            fake_clock.advance(10.0)
            raise httpx.ReadTimeout("deadline hit", request=req)

        timeout_out = await run_one_shot_attempt(
            _config(httpx.MockTransport(deadline_timeout)),
            review, review.attempts[timeout_id], instructions="Discover.", prompt="Check.",
            budget=_budget(wall_s=5.0), reserves={},
        )
        assert (timeout_out.settled, timeout_out.escalate) == (False, False)
        assert timeout_out.stop is not None
        assert timeout_out.stop.code == ReasonCode.HOST_WALL_BUDGET_EXHAUSTION

        (cancel_id,) = review.plan("discovery", [("caller.py",)])
        with pytest.raises(asyncio.CancelledError):
            await run_one_shot_attempt(
                _config(httpx.MockTransport(lambda _req: (_ for _ in ()).throw(asyncio.CancelledError()))),
                review, review.attempts[cancel_id], instructions="Discover.", prompt="Check.",
                budget=_budget(), reserves={},
            )
        assert isinstance(review.log[-1], AttemptRecord)
        assert review.log[-1].stop is not None
        assert (review.log[-1].stop.code) == ReasonCode.INTERRUPTION
        await _assert_pre_agent_one_shot_cancel(review, cfg, monkeypatch)
        await _assert_unclean_one_shot_fails_closed(review, cfg, monkeypatch)
        await _assert_one_shot_exception_phase_fails(review, monkeypatch)
        await _assert_tampered_one_shot_fails_closed(review, diff_path, cfg, monkeypatch)
    ends = [(ev["status"], ev["reason_code"])
            for ev in read_trajectory(rec.path)["extra"]["phase_events"] if ev["event"] == "phase_end"]
    assert ends == [
        ("timed_out", "timed_out"),
        ("failed", "domain_failure"),
        ("timed_out", "timed_out"),
        ("cancelled", "cancelled"),
        ("failed", "domain_failure"),
        ("failed", "domain_failure"),
        ("failed", "domain_failure"),
    ]
    await _assert_post_accept_fatal_fails_closed(tmp_path)


async def _assert_post_accept_fatal_fails_closed(tmp_path: Path) -> None:
    review_post, _ = _make_review(tmp_path / "post_accept")
    (post_id,) = review_post.plan("discovery", [("api.py",)])
    orig_open = review_post.open

    def _failing_open(*args: object, **kwargs: object) -> tuple[HostToolBinding, JsonObject]:
        b, s = orig_open(*args, **kwargs)  # type: ignore[arg-type]
        replacement = HostToolBinding(
            accept=lambda _args: (_ for _ in ()).throw(RuntimeError("post-accept crash")),
            budget=b.budget, host_tools=b.host_tools, allowed_tools=b.allowed_tools,
            protected_submission=b.protected_submission, validate=b.validate, reserves=b.reserves,
        )
        review_post.attempts[post_id].binding = replacement
        return replacement, s

    review_post.open = _failing_open  # type: ignore[method-assign]
    post_out = await run_one_shot_attempt(
        _config(httpx.MockTransport(
            lambda _req: _chat_response({"targets": _reviewed("api.py"), "claims": [], "need_more_context": None})
        )),
        review_post, review_post.attempts[post_id],
        instructions="Discover.", prompt="Check.", budget=_budget(), reserves={},
    )
    assert (post_out.settled, post_out.escalate) == (False, False)
    assert post_out.stop is not None
    post_binding = review_post.attempts[post_id].binding
    assert post_binding is not None
    post_fatal = post_binding.fatal_error
    assert post_fatal is not None
    assert post_fatal.preacceptance is False


async def test_backend_guards_unknown_model_pricing_and_active_cancel(tmp_path: Path) -> None:
    started, release = asyncio.Event(), asyncio.Event()

    async def slow_handler(_req: httpx.Request) -> httpx.Response:
        started.set()
        await release.wait()
        return _chat_response({"targets": [], "claims": [], "need_more_context": None},
                              model="unpriced-custom-model",
                              usage={"prompt_tokens": 10, "completion_tokens": 5})

    cfg = OneShotConfig(
        endpoint_url="https://api.example.com/v1", model="unpriced-custom-model",
        provider="custom", api_key=None, transport=httpx.MockTransport(slow_handler),
    )
    backend = OneShotHttpBackend(cfg)
    assert backend.bind_review_context(tmp_path) == {
        "backend": "one_shot_http", "endpoint_url": "https://api.example.com/v1",
        "model": "unpriced-custom-model", "provider": "custom",
    }
    with pytest.raises(ValueError, match="host_tools"):
        backend.execute(tmp_path, AgentRequest("hello"))
    with pytest.raises(ValueError, match="host_tools"):
        backend.execute(tmp_path, AgentRequest("hello", output=JsonOutput(ONE_SHOT_SCHEMAS["discovery"])))
    binding = HostToolBinding(accept=lambda _v: {"ok": True}, deadline=clock.monotonic() + 30.0)
    with pytest.raises(ValueError, match="host_tools"):
        backend.execute(tmp_path, AgentRequest("hello", output=HostToolOutput({}, binding)))

    stream = backend.execute(
        tmp_path, AgentRequest("go", output=HostToolOutput(ONE_SHOT_SCHEMAS["discovery"], binding), instructions="sys")
    )

    async def consume() -> list[object]:
        return [ev async for ev in stream]

    task = asyncio.create_task(consume())
    await started.wait()
    await backend.cancel()
    release.set()
    events = await task
    usage_events = [ev for ev in events if isinstance(ev, UsageEvent)]
    assert len(usage_events) == 1
    assert (usage_events[0].cost_usd, usage_events[0].cost_source) == (None, None)
    assert binding.accepted is True


def _make_twoshot_review(tmp_path: Path) -> Review:
    repo = tmp_path / "twoshot"
    base: dict[str, str | bytes] = {
        "api.py": "from helper import compute_fee\n\ndef charge(amount: int) -> int:\n    return compute_fee(amount)\n",
        "helper.py": "def compute_fee(amount: int) -> int:\n    return amount // 20\n",
        "extra.py": "def lookup_rate(tier: str) -> int:\n    return 5 if tier == 'pro' else 10\n",
        "notes.txt": "plain text note about lookup_rate\n",
        "deleted_mod.py": "def legacy_rule() -> int:\n    return 42\n",
        "auth/secrets.py": "API_SECRET = 'never-expose-me'\n",
    }
    feature: dict[str, str | bytes] = {
        "api.py": ("from helper import compute_fee\n\n"
                   "def charge(amount: int) -> int:\n    return compute_fee(amount) + 1\n"),
        "helper.py": base["helper.py"],
        "extra.py": base["extra.py"],
        "notes.txt": base["notes.txt"],
        "auth/secrets.py": base["auth/secrets.py"],
    }
    seed_feature_branch(repo, base=base, feature=feature)
    (repo / "deleted_mod.py").unlink()
    git(repo, "add", "-A")
    git(repo, "commit", "-qm", "drop deleted_mod")
    review, _ = _review_from_repo(repo, tmp_path)
    return review


def _track_async_clients(monkeypatch: pytest.MonkeyPatch) -> tuple[list[httpx.AsyncClient], list[httpx.AsyncClient]]:
    created: list[httpx.AsyncClient] = []
    closed: list[httpx.AsyncClient] = []

    class _TrackedAsyncClient(httpx.AsyncClient):
        def __init__(
            self,
            *,
            transport: httpx.AsyncBaseTransport | None = None,
            http2: bool = False,
            limits: httpx.Limits | None = None,
            follow_redirects: bool = False,
        ) -> None:
            super().__init__(
                transport=transport, http2=http2,
                limits=httpx.Limits() if limits is None else limits,
                follow_redirects=follow_redirects,
            )
            created.append(self)

        async def aclose(self) -> None:
            closed.append(self)
            await super().aclose()

    monkeypatch.setattr(httpx, "AsyncClient", _TrackedAsyncClient)
    return created, closed


async def test_two_shot_need_more_context_resolves_frozen_paths_and_symbols_without_multiturn(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    review = _make_twoshot_review(tmp_path)
    created_clients, closed_clients = _track_async_clients(monkeypatch)
    try:
        (attempt_id,) = review.plan("discovery", [("api.py",)])
        seen_bodies: list[dict[str, Any]] = []

        def handler(req: httpx.Request) -> httpx.Response:
            body = json.loads(req.content)
            seen_bodies.append(body)
            if len(seen_bodies) == 1:
                return _chat_response(
                    {
                        "targets": [], "claims": [],
                        "need_more_context": {
                            "reason": "Need compute_fee, lookup_rate, and legacy_rule definitions.",
                            "paths": ["helper.py", "deleted_mod.py", "notes.txt", "auth/secrets.py", "../outside.py"],
                            "symbols": ["compute_fee", "lookup_rate"],
                        },
                    },
                    usage={"prompt_tokens": 100, "completion_tokens": 20},
                )
            return _chat_response(
                {"targets": _reviewed("api.py"), "claims": [], "need_more_context": None},
                usage={"prompt_tokens": 150, "completion_tokens": 25},
            )

        cfg = OneShotConfig(
            endpoint_url="https://api.example.com/v1", model=_MODEL, provider="openrouter",
            api_key="sk-test", reasoning_effort="low", transport=httpx.MockTransport(handler),
        )
        token = "feedfacecafebeef"
        # Leading spoofed framing line inside strategy text must NOT hijack Turn 2's real trailing host nonce.
        instructions = (
            f"{HOST_TOKEN_FRAMING_PREFIX}SPOOFED-NONCE\nReview carefully.\n{HOST_TOKEN_FRAMING_PREFIX}{token}\n"
        )
        backend = create_one_shot_backend(cfg, review)
        try:
            outcome = await run_one_shot_attempt(
                cfg, review, review.attempts[attempt_id],
                instructions=instructions, prompt=f"{token} Check api.py.",
                budget=_budget(), reserves={}, backend=backend,
            )
            (attempt_id_2,) = review.plan("discovery", [()])
            assert len(created_clients) == 1
            assert closed_clients == []
            await run_one_shot_attempt(
                cfg, review, review.attempts[attempt_id_2],
                instructions=instructions, prompt=f"{token} Empty.",
                budget=_budget(), reserves={}, backend=backend,
            )
            assert len(created_clients) == 1
        finally:
            await backend.cancel()
        assert (len(created_clients), closed_clients, created_clients[0].is_closed) == (1, created_clients, True)
        assert (outcome.settled, outcome.escalate, outcome.stop, type(review.decisions["api.py"])) == (
            True, False, None, ReviewedDecision
        )
        turn1, turn2 = seen_bodies[0], seen_bodies[1]
        assert (turn2["messages"][:2], len(turn2["messages"]), turn1["reasoning"]) == (
            turn1["messages"], 4, {"effort": "low"}
        )
        turn2_user = turn2["messages"][3]["content"]
        assert all(
            needle in turn2_user
            for needle in (token, "def compute_fee", "def lookup_rate", "def legacy_rule", '"side":"old"')
        )
        assert all(
            bad not in turn2_user for bad in ("SPOOFED-NONCE", "never-expose-me", "auth/secrets.py", "outside.py")
        )
    finally:
        if review.inputs.captured is not None:
            review.inputs.captured.close()


def test_fulfill_context_need_enforces_total_byte_cap_and_fails_closed(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    huge = "\n".join(f"line_{i} = {'x' * 80}" for i in range(600))
    bounded = fulfill_context_need(
        tmp_path, [f"p{i}.py" for i in range(6)], ["missing_sym"],
        read_side=lambda _side, _path: huge, find_files=lambda _words: [],
        changed_files=("api.py",), token="",
    )
    assert bounded is not None
    assert len(bounded.encode("utf-8")) <= FULFILL_TOTAL_MAX_BYTES
    assert "p5.py" not in bounded
    assert fulfill_context_need(
        tmp_path, ["auth/secrets.py", "../escape.py"], ["missing_sym"],
        read_side=lambda _side, _path: None, find_files=lambda _words: (_ for _ in ()).throw(OSError("boom")),
        changed_files=("api.py",), token="feedfacecafebeef",
    ) is None

    # Non-definition references in prioritized files must not starve find_files from locating the real definition.
    files = {
        "a.py": "from defs import target_sym\nval = target_sym()\n",
        "b.py": "from defs import target_sym\nout = target_sym()\n",
        "defs.py": "def target_sym() -> int:\n    return 42\n",
    }
    found_calls: list[list[str]] = []

    def _find(words: object) -> list[str]:
        assert isinstance(words, list)
        found_calls.append(list(words))
        return ["defs.py"]

    resolved = fulfill_context_need(
        tmp_path, [], ["target_sym"],
        read_side=lambda side, path: files.get(path) if side == "new" else None,
        find_files=_find, changed_files=("a.py", "b.py"), token="tok",
    )
    assert found_calls == [["target_sym"]]
    assert resolved is not None
    assert "def target_sym() -> int:" in resolved

    # Expired wall budget stops _frozen_direct_imports without reading remaining changed files.
    reads: list[str] = []
    times = iter([100.0, 200.0, 200.0])
    monkeypatch.setattr("daydream.context_fulfillment.time.monotonic", lambda: next(times, 200.0))

    def _read_tracked(_s: str, path: str) -> str | None:
        reads.append(path)
        return files.get(path)

    assert fulfill_context_need(
        tmp_path, [], ["target_sym"], read_side=_read_tracked,
        find_files=lambda _w: ["defs.py"], changed_files=("a.py", "b.py"), token="tok",
    ) is None
    assert reads == []


async def test_reasoning_effort_wire_mapping_and_empty_context_need(tmp_path: Path) -> None:
    seen: list[dict[str, Any]] = []

    def handler(req: httpx.Request) -> httpx.Response:
        seen.append(json.loads(req.content))
        if len(seen) == 1:
            return _chat_response({
                "targets": [], "claims": [],
                "need_more_context": {"reason": "Need runtime trace.", "paths": [], "symbols": []},
            })
        return _chat_response({"targets": [], "claims": [], "need_more_context": None})

    cases = (
        ("openrouter", "https://api.example.com/v1", "off", "reasoning", "reasoning_effort", {"effort": "none"}),
        ("openai-compatible", "https://openrouter.ai/api/v1", "medium", "reasoning", "reasoning_effort",
         {"effort": "medium"}),
        ("openai-compatible", "https://api.openai.com/v1", "max", "reasoning_effort", "reasoning", "xhigh"),
    )
    for provider, url, effort, expected_key, absent_key, expected_val in cases:
        cfg = OneShotConfig(
            endpoint_url=url, model=_MODEL, provider=provider,
            reasoning_effort=effort, transport=httpx.MockTransport(handler),
        )
        backend = OneShotHttpBackend(cfg)
        binding = HostToolBinding(accept=lambda v: v, deadline=clock.monotonic() + 30.0)
        try:
            _ = [ev async for ev in backend.execute(
                tmp_path, AgentRequest("go", output=HostToolOutput(ONE_SHOT_SCHEMAS["discovery"], binding))
            )]
        finally:
            await backend.cancel()
        assert seen[-1][expected_key] == expected_val
        assert absent_key not in seen[-1]


async def test_one_shot_emits_usage_on_fatal_admit_and_records_replaced_system_prompt(tmp_path: Path) -> None:
    from daydream.backends import RequestEvent, UsageEvent  # noqa: PLC0415
    from daydream.backends.openai_compat import ONE_SHOT_SEARCH_GUIDANCE  # noqa: PLC0415
    from daydream.host_tools import HostToolFatal  # noqa: PLC0415

    # 1. HostToolFatal raised during binding.submit must still emit the completed turn's UsageEvent.
    def fatal_accept(_payload: dict[str, Any]) -> dict[str, Any]:
        raise HostToolFatal("authority closed", code="authority_closed")

    cfg = OneShotConfig(
        endpoint_url="https://api.example.com/v1", model=_MODEL,
        transport=httpx.MockTransport(lambda _r: _chat_response(
            {"targets": [], "claims": [], "need_more_context": None},
            usage={"prompt_tokens": 111, "completion_tokens": 22},
        )),
    )
    backend = OneShotHttpBackend(cfg)
    binding = HostToolBinding(accept=fatal_accept, deadline=clock.monotonic() + 30.0)
    usages: list[UsageEvent] = []

    async def _drain() -> None:
        async for ev in backend.execute(
            tmp_path, AgentRequest("go", output=HostToolOutput(ONE_SHOT_SCHEMAS["discovery"], binding)),
        ):
            if isinstance(ev, UsageEvent):
                usages.extend([ev])

    try:
        with pytest.raises(HostToolFatal, match="authority closed"):
            await _drain()
    finally:
        await backend.cancel()
    assert len(usages) == 1
    assert (usages[0].usage.input_tokens, usages[0].usage.output_tokens) == (111, 22)

    # 2. Non-need_more_context schema records the transformed system_prompt in RequestEvent and prompt_bytes.
    plain_schema: dict[str, Any] = {
        "type": "object", "properties": {"answer": {"type": "string"}}, "required": ["answer"],
        "additionalProperties": False,
    }
    sent_bodies: list[dict[str, Any]] = []

    def plain_handler(req: httpx.Request) -> httpx.Response:
        sent_bodies.append(json.loads(req.content))
        return _chat_response({"answer": "ok"})

    plain_backend = OneShotHttpBackend(OneShotConfig(
        endpoint_url="https://api.example.com/v1", model=_MODEL, transport=httpx.MockTransport(plain_handler),
    ))
    plain_binding = HostToolBinding(accept=lambda v: v, deadline=clock.monotonic() + 30.0)
    raw_instructions = f"Review packet.\n{ONE_SHOT_SEARCH_GUIDANCE}"
    try:
        events = [ev async for ev in plain_backend.execute(
            tmp_path, AgentRequest(
                "go", instructions=raw_instructions, output=HostToolOutput(plain_schema, plain_binding),
            ),
        )]
    finally:
        await plain_backend.cancel()
    req_ev = next(ev for ev in events if isinstance(ev, RequestEvent))
    sent_sys = sent_bodies[0]["messages"][0]["content"]
    assert req_ev.system_prompt == sent_sys
    assert "need_more_context" not in (req_ev.system_prompt or "")
    assert plain_binding.prompt_bytes == len(f"{sent_sys}go".encode())


async def test_cancel_during_context_resolution_skips_turn2(tmp_path: Path) -> None:
    import threading  # noqa: PLC0415

    import anyio  # noqa: PLC0415

    # cancel() racing turn-1 context_resolver must NOT proceed to turn 2 or reopen an HTTP client.
    resolver_entered = threading.Event()
    resolver_release = threading.Event()
    http_calls = 0

    def handler(_req: httpx.Request) -> httpx.Response:
        nonlocal http_calls
        http_calls += 1
        return _chat_response(
            {
                "targets": [], "claims": [],
                "need_more_context": {"reason": "need helper", "paths": ["pkg/h.py"], "symbols": []},
            },
            usage={"prompt_tokens": 55, "completion_tokens": 11},
        )

    def slow_resolver(_need: object, _tok: str, _budget_s: float | None = None) -> str:
        resolver_entered.set()
        resolver_release.wait(timeout=5.0)
        return "fulfilled context"

    cfg = OneShotConfig(
        endpoint_url="https://api.example.com/v1", model=_MODEL, transport=httpx.MockTransport(handler),
    )
    backend = OneShotHttpBackend(cfg, context_resolver=slow_resolver)
    binding = HostToolBinding(accept=lambda v: v, deadline=clock.monotonic() + 30.0)
    seen_events: list[Any] = []

    async def _run() -> list[Any]:
        async for ev in backend.execute(
            tmp_path, AgentRequest("go", output=HostToolOutput(ONE_SHOT_SCHEMAS["discovery"], binding)),
        ):
            seen_events.extend([ev])
        return seen_events

    task = asyncio.create_task(_run())
    try:
        assert await anyio.to_thread.run_sync(resolver_entered.wait, 5.0)
        # UsageEvent for completed Turn 1 must already have been emitted BEFORE context resolution finishes.
        assert any(isinstance(ev, UsageEvent) and ev.usage.input_tokens == 55 for ev in seen_events)
    finally:
        await backend.cancel()
        resolver_release.set()
        events = await task
    assert http_calls == 1
    assert [ev.code for ev in events if isinstance(ev, DiagnosticEvent)] == ["one_shot_escalated"]
    assert len([ev for ev in events if isinstance(ev, TurnEndEvent)]) == 1


def test_source_resolver_files_with_all_returns_empty_on_git_timeout(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """``SourceResolver.files_with_all`` returns ``[]`` on timeout and ``Review.files_with_all`` does not cache it."""
    from daydream.git.models import GitTimeoutError  # noqa: PLC0415
    from daydream.review_stage_inputs import SourceResolver  # noqa: PLC0415

    repo = tmp_path / "timeout_repo"
    seed_feature_branch(repo, base={"a.py": "alpha = 1\n"}, feature={"a.py": "alpha = 2\n"})
    review, _ = _review_from_repo(repo, tmp_path / "timeout_state")
    try:
        assert review.inputs.captured is not None
        git_cls = type(review.inputs.captured.git)
        real_run = git_cls.run
        resolver = SourceResolver(review.subject, repo, {}, captured=review.inputs.captured)
        calls = 0

        def _timeout_once(self: object, *args: object, **kwargs: object) -> object:
            nonlocal calls
            calls += 1
            if calls in {1, 2}:
                raise GitTimeoutError("grep timed out")
            return real_run(self, *args, **kwargs)  # type: ignore[arg-type]

        monkeypatch.setattr(git_cls, "run", _timeout_once)
        assert resolver.files_with_all("new", ["alpha"], timeout=0.05) == []
        # Timed-out Review.files_with_all returns [] without caching so the next call retries and succeeds.
        assert review.files_with_all("new", ["alpha"], timeout=0.05) == []
        assert review.files_with_all("new", ["alpha"], timeout=5.0) == ["a.py"]
        assert calls == 3
        # Subsequent lookup hits the cached completed result without invoking git grep again.
        assert review.files_with_all("new", ["alpha"], timeout=5.0) == ["a.py"]
        assert calls == 3
    finally:
        if review.inputs.captured is not None:
            review.inputs.captured.close()


async def test_reasoning_effort_identity_and_resolver_deadline_cap(tmp_path: Path) -> None:
    """reasoning_effort flows into identity/settings, and context resolution respects binding.deadline."""
    from types import SimpleNamespace  # noqa: PLC0415

    from daydream.backends.openai_compat import ContextNeed  # noqa: PLC0415
    from daydream.review_oneshot import OneShotOutcome, record_one_shot_settings  # noqa: PLC0415

    cfg = OneShotConfig(
        endpoint_url="https://api.example.com/v1", model=_MODEL, reasoning_effort="high",
        transport=httpx.MockTransport(lambda _r: _chat_response({
            "targets": [], "claims": [],
            "need_more_context": {"reason": "need", "paths": ["pkg/h.py"], "symbols": []},
        })),
    )
    assert cfg.bind_identity()["reasoning_effort"] == "high"
    settings: dict[str, Any] = {}
    record_one_shot_settings(
        settings, cfg, OneShotOutcome(settled=True, escalate=False, reason=None, stop=None), "discovery")
    assert settings["one_shot"]["reasoning_effort"] == "high"

    seen_budgets: list[float | None] = []

    def _cap_resolver(_need: ContextNeed, _tok: str, budget_s: float | None = None) -> str | None:
        seen_budgets.append(budget_s)
        return None

    backend = OneShotHttpBackend(cfg, context_resolver=_cap_resolver)
    binding = HostToolBinding(accept=lambda v: v, deadline=clock.monotonic() + 0.5)
    try:
        _ = [ev async for ev in backend.execute(
            tmp_path, AgentRequest("go", output=HostToolOutput(ONE_SHOT_SCHEMAS["discovery"], binding)),
        )]
        assert len(seen_budgets) == 1
        assert seen_budgets[0] is not None
        assert 0.0 < seen_budgets[0] <= 0.5

        expired = HostToolBinding(accept=lambda v: v, deadline=clock.monotonic() - 1.0)
        with pytest.raises(HostToolFatal) as expired_failure:
            await backend._resolve_followup(  # noqa: SLF001
                1, ContextNeed(reason="x", paths=["a.py"]), "{}",
                SimpleNamespace(binding=expired, request=AgentRequest("go")),  # type: ignore[arg-type]
            )
        assert expired_failure.value.code == "deadline_expired"
        assert expired.fatal_error is expired_failure.value
        assert len(seen_budgets) == 1
    finally:
        await backend.cancel()


async def test_followup_deadline_expiry_between_turns_fails_closed(
    tmp_path: Path, fake_clock: FakeClock,
) -> None:
    """Expiring the binding deadline before follow-up resolution hard-stops without need_more_context."""
    review, _ = _make_review(tmp_path)
    (attempt_id,) = review.plan("discovery", [("api.py", "caller.py")])
    resolver_calls: list[tuple[ContextNeed, str, float | None]] = []

    def resolver(need: ContextNeed, token: str, budget_s: float | None) -> str:
        resolver_calls.append((need, token, budget_s))
        return "resolved context"

    def handler(_req: httpx.Request) -> httpx.Response:
        fake_clock.advance(61.0)
        return _chat_response({
            "targets": [], "claims": [],
            "need_more_context": {"reason": "Need caller context.", "paths": ["caller.py"], "symbols": []},
        })

    cfg = _config(httpx.MockTransport(handler))
    backend = OneShotHttpBackend(cfg, context_resolver=resolver)
    rec = make_recorder(tmp_path / "rec_deadline_expired")
    try:
        async with rec:
            outcome = await run_one_shot_attempt(
                cfg, review, review.attempts[attempt_id], instructions="Discover.", prompt="Check.",
                budget=_budget(wall_s=60.0), reserves={}, backend=backend,
            )
    finally:
        await backend.cancel()
    ends = [ev for ev in read_trajectory(rec.path)["extra"]["phase_events"] if ev["event"] == "phase_end"]
    assert [(ev["status"], ev["reason_code"]) for ev in ends] == [("timed_out", "timed_out")]
    assert resolver_calls == []
    assert (outcome.settled, outcome.escalate, outcome.reason) == (
        False, False, "host_wall_budget_exhaustion")
    assert outcome.stop is not None
    assert outcome.stop.code == ReasonCode.HOST_WALL_BUDGET_EXHAUSTION
    assert isinstance(review.log[-1], AttemptRecord)
    assert review.log[-1].stop is not None
    assert review.log[-1].stop.code == ReasonCode.HOST_WALL_BUDGET_EXHAUSTION
    binding = review.attempts[attempt_id].binding
    assert binding is not None
    assert binding.fatal_error is not None
    assert binding.fatal_error.code == "deadline_expired"
    settings: Settings = {}
    record_one_shot_settings(settings, cfg, outcome, "discovery")
    one_shot = cast("dict[str, Any]", settings["one_shot"])
    assert (one_shot["attempts"], one_shot["settled"], one_shot["escalations"]) == (1, 0, 0)
    assert "by_reason" not in one_shot


async def test_plain_schema_without_instructions_rewrites_prompt_guidance(tmp_path: Path) -> None:
    """When instructions=None and schema omits need_more_context, user-prompt search guidance is rewritten."""
    from daydream.agent import run_agent  # noqa: PLC0415
    from daydream.backends import RequestEvent  # noqa: PLC0415
    from daydream.evidence.models import DaydreamPhase  # noqa: PLC0415

    seen_bodies: list[dict[str, Any]] = []

    def handler(req: httpx.Request) -> httpx.Response:
        seen_bodies.append(json.loads(req.content))
        return _chat_response({"answer": "ok"})

    cfg = OneShotConfig(
        endpoint_url="https://api.example.com/v1", model=_MODEL, transport=httpx.MockTransport(handler),
    )
    backend = OneShotHttpBackend(cfg)
    plain_schema: dict[str, Any] = {
        "type": "object", "properties": {"answer": {"type": "string"}},
        "required": ["answer"], "additionalProperties": False,
    }
    binding = HostToolBinding(accept=lambda v: v, deadline=clock.monotonic() + 30.0)
    try:
        await run_agent(
            backend, tmp_path, "Summarize packet.", phase=DaydreamPhase.REVIEW,
            output_schema=plain_schema, read_only=True, persist_session=False, host_tools=binding,
        )
        assert binding.accepted_result == {"answer": "ok"}
        user_msg = seen_bodies[0]["messages"][1]["content"]
        assert "need_more_context" not in user_msg
        assert "Answer directly from the supplied packet." in user_msg
        binding2 = HostToolBinding(accept=lambda v: v, deadline=clock.monotonic() + 30.0)
        req2 = AgentRequest(f"Summarize.\n\n{ONE_SHOT_SEARCH_GUIDANCE}", output=HostToolOutput(plain_schema, binding2))
        events = [ev async for ev in backend.execute(tmp_path, req2)]
        req_events = [ev for ev in events if isinstance(ev, RequestEvent)]
        assert len(req_events) == 1
        assert "need_more_context" not in req_events[0].prompt
        assert req_events[0].system_prompt is None
    finally:
        await backend.cancel()

async def test_slow_stream_hits_total_wall_deadline(tmp_path: Path) -> None:
    """Slow-streaming HTTP body exceeding binding.deadline aborts at total wall deadline with deadline_expired."""
    from daydream.host_tools import HostToolFatal  # noqa: PLC0415

    class _SlowStream(httpx.AsyncByteStream):
        async def __aiter__(self) -> AsyncIterator[bytes]:
            for _ in range(20):
                yield b" "
                await asyncio.sleep(0.05)

    def handler(_req: httpx.Request) -> httpx.Response:
        return httpx.Response(200, stream=_SlowStream(), headers={"content-type": "application/json"})

    cfg = OneShotConfig(
        endpoint_url="https://api.example.com/v1", model=_MODEL, timeout_s=5.0,
        transport=httpx.MockTransport(handler),
    )
    backend = OneShotHttpBackend(cfg)
    binding = HostToolBinding(accept=lambda v: v, deadline=clock.monotonic() + 0.12)
    try:
        with pytest.raises(HostToolFatal) as exc_info:
            _ = [ev async for ev in backend.execute(
                tmp_path, AgentRequest("go", output=HostToolOutput(ONE_SHOT_SCHEMAS["discovery"], binding)),
            )]
    finally:
        await backend.cancel()
    assert exc_info.value.code == "deadline_expired"



async def test_custom_schema_with_need_more_context_returns_raw_dict(tmp_path: Path) -> None:
    """Non-review one-shot schema declaring need_more_context bypasses committed-review Pydantic coercion."""
    seen_bodies: list[dict[str, Any]] = []
    custom_payload: dict[str, object] = {
        "diagram": "sequenceDiagram\n  A->>B: hi", "need_more_context": {"note": "optional"},
    }

    def handler(req: httpx.Request) -> httpx.Response:
        seen_bodies.append(json.loads(req.content))
        return _chat_response(custom_payload)

    custom_schema: dict[str, Any] = {
        "type": "object",
        "properties": {
            "diagram": {"type": "string"},
            "need_more_context": {"type": ["object", "null"], "properties": {"note": {"type": "string"}}},
        },
        "required": ["diagram", "need_more_context"],
        "additionalProperties": False,
    }
    cfg = OneShotConfig(
        endpoint_url="https://api.example.com/v1", model=_MODEL, transport=httpx.MockTransport(handler),
    )
    backend = OneShotHttpBackend(cfg)
    binding = HostToolBinding(accept=lambda v: v, deadline=clock.monotonic() + 30.0)
    try:
        _ = [ev async for ev in backend.execute(
            tmp_path,
            AgentRequest(
                "go", instructions=f"Build diagram.\n{ONE_SHOT_SEARCH_GUIDANCE}",
                output=HostToolOutput(custom_schema, binding),
            ),
        )]
    finally:
        await backend.cancel()
    assert binding.accepted_result == custom_payload
    assert "need_more_context" not in seen_bodies[0]["messages"][0]["content"]


def test_fulfill_old_side_word_window_and_frozen_source_cache(tmp_path: Path) -> None:
    """Fulfillment resolves removed old-side AST defs, word-window constants, and FrozenSourceCache bounds."""
    from daydream.review_stage_inputs import FrozenSourceCache  # noqa: PLC0415

    # 1. Removed symbol resolves from side="old" AST; module constant skips import_ranges via word window.
    old_blobs = {"gone.py": "def retired_rule(v: int) -> int:\n    return v * 2\n"}
    new_blobs = {
        "api.py": "from cfg import MAX_RETRIES\n",
        "cfg.py": "MAX_RETRIES = 5\n",
        "huge.py": ("# " + ("x" * 98) + "\n") * 2800 + "def giant() -> int:\n    return 1\n",
    }
    resolved = fulfill_context_need(
        tmp_path, [], ["retired_rule", "MAX_RETRIES", "giant"],
        read_side=lambda side, p: (old_blobs if side == "old" else new_blobs).get(p),
        find_files=lambda words: [p for p, body in new_blobs.items() if words[0] in body],
        changed_files=("api.py",), old_files=("gone.py",), token="tok",
    )
    assert resolved is not None
    assert "def retired_rule" in resolved
    assert '"side":"old"' in resolved
    assert "MAX_RETRIES = 5" in resolved
    assert "from cfg import MAX_RETRIES" not in resolved
    assert "huge.py" not in resolved

    # Exact full-cap single-line body fills FULFILL_BLOCK_MAX_BYTES including trailing newline without being dropped.
    from daydream.committed_review_prompts import instruction_json  # noqa: PLC0415
    from daydream.context_fulfillment import FULFILL_BLOCK_MAX_BYTES  # noqa: PLC0415

    exact_meta = {"context": "requested_path", "path": "exact.py", "side": "new",
                  "source_range": {"start": 1, "end": 1}}
    overhead = len(f"\ntok Fulfilled context block:\ntok {instruction_json(exact_meta)}\n\n".encode())
    exact_line = "x" * (FULFILL_BLOCK_MAX_BYTES - overhead)
    exact_res = fulfill_context_need(
        tmp_path, ["exact.py"], [], read_side=lambda side, p: exact_line if side == "new" and p == "exact.py" else None,
        find_files=lambda _w: [], changed_files=(), token="tok",
    )
    assert exact_res is not None
    assert exact_line in exact_res

    # 2. FrozenSourceCache handles max_entries=0, eviction, ASCII-only keys, and invalid grep words safely.
    repo = tmp_path / "cache_repo"
    seed_feature_branch(
        repo,
        base={"a.py": "ss = 1\n", "b.py": "bb = 1\n"},
        feature={"a.py": "ss = 2\n", "b.py": "bb = 2\n"},
    )
    review, _ = _review_from_repo(repo, tmp_path / "cache_state")
    try:
        assert review.files_with_all("new", ["ss"]) == ["a.py"]
        assert review.files_with_all("new", ["SS"]) == ["a.py"]
        assert review.files_with_all("new", ["ß"]) == []
        assert review.files_with_all("new", ["bad\x00word"]) == []
        zero = FrozenSourceCache(review.subject, repo, captured=None, max_entries=0)
        assert zero.source_text("new", "a.py", None) == "ss = 2\n"
        tiny = FrozenSourceCache(review.subject, repo, captured=None, max_entries=1)
        assert tiny.source_text("new", "a.py", None) == "ss = 2\n"
        assert tiny.source_text("new", "b.py", None) == "bb = 2\n"
    finally:
        if review.inputs.captured is not None:
            review.inputs.captured.close()


async def test_one_shot_pool_shares_lazily_and_closes_cleanly(tmp_path: Path) -> None:
    from daydream.review_oneshot import OneShotPool  # noqa: PLC0415

    review, _ = _make_review(tmp_path)
    empty = OneShotPool(None, review)
    assert empty.get() is None
    await empty.aclose()

    cfg = _config(httpx.MockTransport(lambda _req: _chat_response({"targets": [], "claims": []})))
    pool = OneShotPool(cfg, review)
    first = pool.get()
    assert first is not None
    assert pool.get() is first
    await pool.aclose()
    assert pool.get() is None
    await pool.aclose()


async def _run_backend(
    tmp_path: Path,
    config: OneShotConfig,
    *,
    binding: HostToolBinding | None = None,
    backend: OneShotHttpBackend | None = None,
) -> tuple[list[Any], HostToolBinding, OneShotHttpBackend]:
    """Run one discovery invocation through *backend* (or a fresh one), returning events and the binding."""
    owned = backend is None
    active = OneShotHttpBackend(config) if backend is None else backend
    binding = binding if binding is not None else HostToolBinding(
        accept=lambda value: value, deadline=clock.monotonic() + 30.0)
    try:
        events = [ev async for ev in active.execute(
            tmp_path, AgentRequest("go", output=HostToolOutput(ONE_SHOT_SCHEMAS["discovery"], binding)))]
    finally:
        if owned:
            await active.cancel()
    return events, binding, active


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
        tmp_path, _config(httpx.MockTransport(lambda _req: _chat_response(payload, usage=usage))))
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
        tmp_path,
        _config(httpx.MockTransport(lambda _req: _chat_response(payload, model=response_model, usage=usage))),
    )
    usage_event = next(ev for ev in events if isinstance(ev, UsageEvent))
    # 10 input * $0.30/1M + 5 output * $1.20/1M at the response model rate, not the requested 1214 rate.
    assert usage_event.cost_usd == pytest.approx(9e-6)
    assert usage_event.cost_source == "estimated"

    unpriced_response = "unpriced-custom-model"
    events, _, _ = await _run_backend(
        tmp_path,
        _config(httpx.MockTransport(lambda _req: _chat_response(payload, model=unpriced_response, usage=usage))),
    )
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


@pytest.mark.parametrize("cost", ["bad"])
async def test_one_shot_unpriced_invalid_cost_has_no_cost(tmp_path: Path, cost: object) -> None:
    payload: dict[str, object] = {"targets": [], "claims": [], "need_more_context": None}
    config = OneShotConfig(
        endpoint_url="https://api.example.com/v1", model="unpriced-custom",
        transport=httpx.MockTransport(lambda _req: _chat_response(payload, model="unpriced-custom", usage={
            "prompt_tokens": 10, "completion_tokens": 5, "cost": cost})))
    events, _, _ = await _run_backend(tmp_path, config)
    usage_event = next(ev for ev in events if isinstance(ev, UsageEvent))
    assert (usage_event.cost_usd, usage_event.cost_source) == (None, None)


@pytest.mark.parametrize(("cost", "expected"), [
    (None, None),
    (0.0042, (0.0042, "reported")),
], ids=["priced-no-cost", "priced-reported"])
async def test_one_shot_huge_token_counts_are_bounded_without_aborting_submission(
    tmp_path: Path, cost: float | None, expected: tuple[float, str] | None,
) -> None:
    """Out-of-range token counts become unavailable instead of overflowing priced cost estimation."""
    huge = 10**400
    usage: dict[str, object] = {
        "prompt_tokens": huge, "completion_tokens": huge,
        "prompt_tokens_details": {"cached_tokens": huge},
        "completion_tokens_details": {"reasoning_tokens": huge},
    }
    if cost is not None:
        usage["cost"] = cost
    payload: dict[str, object] = {"targets": [], "claims": [], "need_more_context": None}
    config = OneShotConfig(
        endpoint_url="https://api.example.com/v1", model=_MODEL,
        transport=httpx.MockTransport(lambda _req: _chat_response(payload, model=_MODEL, usage=usage)))
    events, binding, _ = await _run_backend(tmp_path, config)
    assert binding.accepted is True
    usage_events = [event for event in events if isinstance(event, UsageEvent)]
    if expected is None:
        assert usage_events == []
    else:
        assert len(usage_events) == 1
        event = usage_events[0]
        assert (event.cost_usd, event.cost_source) == expected
        assert (event.usage.input_tokens, event.usage.output_tokens, event.usage.cached_tokens,
                event.usage.reasoning_tokens) == (None, None, None, None)


async def test_one_shot_generation_metadata_on_success(tmp_path: Path) -> None:
    secret = "sk-generation-secret-123456"
    response = _chat_response(
        {"targets": [], "claims": [], "need_more_context": None},
        headers={
            "X-Request-Id": f"OPENAI_API_KEY={secret} {'r' * 600}",
            "X-OpenRouter-Provider": "HeaderProvider",
            "X-Upstream-Provider": "LowerPriorityProvider",
            "Set-Cookie": "session=secret",
            "Authorization": "Bearer header-secret",
            "X-Not-Allowed": "ignored",
        },
        usage={"prompt_tokens": 10, "completion_tokens": 5, "cost": 0.0042},
        extra={"upstream_provider": "ReportedProvider"},
    )
    events, binding, backend = await _run_backend(tmp_path, _config(httpx.MockTransport(lambda _req: response)))
    assert (binding.accepted, binding.native_settled) == (True, True)
    assert backend.take_escalation_reason(binding) is None
    assert not [ev for ev in events if isinstance(ev, DiagnosticEvent)]
    usage = next(ev for ev in events if isinstance(ev, UsageEvent))
    assert (usage.cost_usd, usage.cost_source) == (0.0042, "reported")
    turn_end = next(ev for ev in events if isinstance(ev, TurnEndEvent))
    generation = turn_end.generation
    assert generation is not None
    assert generation["response_status"] == 200
    assert generation["upstream_provider"] == "ReportedProvider"
    assert generation["sampling"] == {"temperature": 0}
    assert generation["headers_truncated"] is True
    assert "ttft_ns" not in generation
    headers = cast("dict[str, str]", generation["response_headers"])
    assert set(headers) == {"x-request-id", "x-openrouter-provider", "x-upstream-provider"}
    assert len(headers["x-request-id"]) == 512
    serialized = json.dumps(generation)
    assert all(leak not in serialized for leak in (secret, "header-secret", "session=secret"))
    step = step_generation(turn_end)
    assert step is not None
    assert (step["sampling"], "ttft_ns" in step) == ({"temperature": 0}, False)


async def test_one_shot_generation_metadata_uses_routing_headers_without_reported_provider(tmp_path: Path) -> None:
    payload: dict[str, object] = {"targets": [], "claims": [], "need_more_context": None}
    events, _, _ = await _run_backend(tmp_path, _config(httpx.MockTransport(lambda _req: _chat_response(
        payload, headers={"X-Provider": "Lowest", "X-Upstream-Provider": "Routed"}))))
    turn_end = next(ev for ev in events if isinstance(ev, TurnEndEvent))
    assert turn_end.generation is not None
    assert turn_end.generation["upstream_provider"] == "Routed"
    assert turn_end.generation["response_headers"] == {"x-upstream-provider": "Routed", "x-provider": "Lowest"}
    assert "headers_truncated" not in turn_end.generation


async def test_one_shot_generation_metadata_redacts_configured_secrets_from_payload_and_headers(
    tmp_path: Path,
) -> None:
    opaque_key, opaque_hdr = "OPAQUE-KEY-98765", "OPAQUE-HDR-43210"
    payload: dict[str, object] = {"targets": [], "claims": [], "need_more_context": None}

    async def _run_case(response: httpx.Response) -> TurnEndEvent:
        events, _, _ = await _run_backend(tmp_path, _config(
            httpx.MockTransport(lambda _req: response), api_key=opaque_key,
            headers={"Authorization": f"Bearer {opaque_hdr}"}))
        return next(ev for ev in events if isinstance(ev, TurnEndEvent))

    headers = {"X-Request-Id": f"req-{opaque_hdr}", "X-Upstream-Provider": f"Routed-{opaque_key}"}
    cases = [
        (await _run_case(_chat_response(payload, headers=headers, extra={key: f"Reported-{opaque_key}-{opaque_hdr}"})),
         "Reported-[REDACTED_CREDENTIAL]-[REDACTED_CREDENTIAL]")
        for key in ("upstream_provider", "upstreamProvider")
    ]
    cases.append((await _run_case(_chat_response(payload, headers=headers)), "Routed-[REDACTED_CREDENTIAL]"))
    for turn_end, expected_provider in cases:
        generation = turn_end.generation
        assert generation is not None
        assert generation["upstream_provider"] == expected_provider
        assert generation["response_headers"] == {
            "x-request-id": "req-[REDACTED_CREDENTIAL]",
            "x-upstream-provider": "Routed-[REDACTED_CREDENTIAL]",
        }
        step = step_generation(turn_end)
        assert step is not None
        serialized = json.dumps({"generation": generation, "step": step})
        assert opaque_key not in serialized
        assert opaque_hdr not in serialized


async def test_one_shot_generation_metadata_on_non_200_response(tmp_path: Path) -> None:
    response = httpx.Response(
        503,
        json={"error": "unavailable"},
        headers={"X-Request-Id": "req-503", "X-Upstream-Provider": "Routed503", "Set-Cookie": "secret=1"},
    )
    events, binding, backend = await _run_backend(
        tmp_path, _config(httpx.MockTransport(lambda _req: response)))
    turn_end = next(ev for ev in events if isinstance(ev, TurnEndEvent))
    assert turn_end.generation == {
        "sampling": {"temperature": 0},
        "response_status": 503,
        "response_headers": {"x-request-id": "req-503", "x-upstream-provider": "Routed503"},
        "upstream_provider": "Routed503",
    }
    assert "ttft_ns" not in turn_end.generation
    assert backend.take_escalation_reason(binding) == "http_5xx"
    assert backend.take_escalation_reason(binding) is None


async def test_one_shot_escalation_reason_classification(tmp_path: Path) -> None:
    need_payload: dict[str, object] = {
        "targets": [], "claims": [],
        "need_more_context": {"reason": "Need more context.", "paths": ["api.py"], "symbols": []},
    }
    valid_payload: dict[str, object] = {"targets": [], "claims": [], "need_more_context": None}
    cases: tuple[tuple[str, Callable[[httpx.Request], httpx.Response], str], ...] = (
        ("need_more_context", lambda _req: _chat_response(need_payload), "need_more_context"),
        ("http_429", lambda _req: httpx.Response(429, json={"error": "rate"}), "http_429"),
        ("http_5xx", lambda _req: httpx.Response(503, json={"error": "down"}), "http_5xx"),
        ("http_400", lambda _req: httpx.Response(400, json={"error": "bad"}), "other"),
        ("invalid_json", lambda _req: _chat_response("{not valid json"), "invalid_json"),
        ("schema_error", lambda _req: _chat_response(
            {"targets": [], "claims": [], "unexpected": True}), "invalid_json"),
        ("missing_choices", lambda _req: httpx.Response(200, json={"id": "x", "choices": []}), "other"),
        ("non_json_body", lambda _req: httpx.Response(200, content=b"<html>502</html>"), "invalid_json"),
    )
    for case, handler, expected in cases:
        _events, binding, backend = await _run_backend(tmp_path, _config(httpx.MockTransport(handler)))
        assert backend.take_escalation_reason(binding) == expected, case
        assert backend.take_escalation_reason(binding) is None, case

    def reject(_payload: dict[str, Any]) -> object:
        raise HostToolRejected("payload rejected")

    rejecting = HostToolBinding(accept=reject, deadline=clock.monotonic() + 30.0)
    _events, binding, backend = await _run_backend(
        tmp_path, _config(httpx.MockTransport(lambda _req: _chat_response(valid_payload))), binding=rejecting)
    assert backend.take_escalation_reason(binding) == "host_tool_rejected"
    assert backend.take_escalation_reason(binding) is None


async def test_one_shot_attempt_reports_backend_escalation_reason(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    from dataclasses import replace  # noqa: PLC0415

    from daydream import agent, review_oneshot  # noqa: PLC0415
    from daydream.agent_stream import Completed  # noqa: PLC0415
    from daydream.review_admission import Attempt  # noqa: PLC0415

    assert "supports_one_shot_kind" in review_oneshot.__all__
    review, _ = _make_review(tmp_path)
    (attempt_id,) = review.plan("discovery", [("api.py", "caller.py")])
    no_disc = OneShotConfig(endpoint_url="https://api.example.com/v1", model="m", discovery=False)
    yes_cfg = _config(httpx.MockTransport(lambda _r: httpx.Response(200)))
    assert review_oneshot.supports_one_shot_kind(no_disc, review.attempts[attempt_id]) is False
    assert review_oneshot.supports_one_shot_kind(yes_cfg, review.attempts[attempt_id]) is True
    chal = Attempt(attempt_id="chal-test", kind="challenge", targets=(), claims={"c1": 1})
    no_chal = OneShotConfig(endpoint_url="https://api.example.com/v1", model="m", challenge=False)
    assert review_oneshot.supports_one_shot_kind(yes_cfg, chal) is True
    assert review_oneshot.supports_one_shot_kind(no_chal, chal) is False
    assert review_oneshot.supports_one_shot_kind(yes_cfg, replace(chal, claims={})) is False
    assert review_oneshot.supports_one_shot_kind(yes_cfg, replace(chal, kind="follow_up")) is False
    cfg = _config(httpx.MockTransport(lambda _req: httpx.Response(429, json={"error": "rate limit"})))
    rec = make_recorder(tmp_path / "rec_429_unaccepted")
    async with rec:
        outcome = await run_one_shot_attempt(
            cfg, review, review.attempts[attempt_id], instructions="Discover.", prompt="Check.",
            budget=_budget(), reserves={},
        )
        assert (outcome.settled, outcome.escalate, outcome.reason, outcome.stop) == (
            False, True, "http_429", None)

        (comp_id,) = review.plan("discovery", [("caller.py",)])

        async def _unaccepted_completed(*_a: object, **_kw: object) -> Completed:
            return Completed(None, None)

        monkeypatch.setattr(agent, "run_agent", _unaccepted_completed)
        comp_out = await run_one_shot_attempt(
            cfg, review, review.attempts[comp_id], instructions="Discover.", prompt="Check.",
            budget=_budget(), reserves={},
        )
        assert (comp_out.settled, comp_out.escalate, comp_out.reason, comp_out.stop) == (
            False, True, "other", None)
    assert [(ev["status"], ev["reason_code"])
            for ev in read_trajectory(rec.path)["extra"]["phase_events"] if ev["event"] == "phase_end"] == [
        ("failed", "domain_failure"), ("failed", "domain_failure")]


async def test_one_shot_escalation_reason_timeout_and_generation_without_response(
    tmp_path: Path, fake_clock: FakeClock,
) -> None:
    def read_timeout(req: httpx.Request) -> httpx.Response:
        raise httpx.ReadTimeout("slow", request=req)

    events, binding, backend = await _run_backend(tmp_path, _config(httpx.MockTransport(read_timeout)))
    assert backend.take_escalation_reason(binding) == "timeout"
    turn_end = next(ev for ev in events if isinstance(ev, TurnEndEvent))
    assert turn_end.generation is not None
    assert "response_status" not in turn_end.generation
    assert "response_headers" not in turn_end.generation
    assert turn_end.generation["sampling"] == {"temperature": 0}
    assert "ttft_ns" not in turn_end.generation

    payload: dict[str, object] = {"targets": [], "claims": [], "need_more_context": None}
    expired = HostToolBinding(accept=lambda value: value, deadline=clock.monotonic() - 1.0)
    expired_backend = OneShotHttpBackend(_config(httpx.MockTransport(lambda _req: _chat_response(payload))))
    try:
        with pytest.raises(HostToolFatal) as exc_info:
            _ = [ev async for ev in expired_backend.execute(
                tmp_path, AgentRequest("go", output=HostToolOutput(ONE_SHOT_SCHEMAS["discovery"], expired)))]
    finally:
        await expired_backend.cancel()
    assert exc_info.value.code == "deadline_expired"
    assert expired_backend.take_escalation_reason(expired) == "timeout"

    def wall_timeout(req: httpx.Request) -> httpx.Response:
        fake_clock.advance(10.0)
        raise httpx.ReadTimeout("deadline hit", request=req)

    wall_binding = HostToolBinding(accept=lambda value: value, deadline=clock.monotonic() + 5.0)
    wall_backend = OneShotHttpBackend(_config(httpx.MockTransport(wall_timeout)))
    try:
        with pytest.raises(HostToolFatal) as wall_exc:
            _ = [ev async for ev in wall_backend.execute(
                tmp_path, AgentRequest("go", output=HostToolOutput(ONE_SHOT_SCHEMAS["discovery"], wall_binding)))]
    finally:
        await wall_backend.cancel()
    assert wall_exc.value.code == "deadline_expired"
    assert wall_backend.take_escalation_reason(wall_binding) == "timeout"


async def test_one_shot_need_more_context_resolution_then_turn2_need_keeps_need_reason(tmp_path: Path) -> None:
    payload: dict[str, object] = {
        "targets": [], "claims": [],
        "need_more_context": {"reason": "Need helper.", "paths": ["api.py"], "symbols": []},
    }
    calls = 0

    def handler(_req: httpx.Request) -> httpx.Response:
        nonlocal calls
        calls += 1
        return _chat_response(payload)

    def resolve(_need: object, _token: str, _budget_s: float | None = None) -> str:
        del _need, _token, _budget_s
        return "resolved context"

    backend = OneShotHttpBackend(_config(httpx.MockTransport(handler)), context_resolver=resolve)
    binding = HostToolBinding(accept=lambda value: value, deadline=clock.monotonic() + 30.0)
    try:
        events = [ev async for ev in backend.execute(
            tmp_path, AgentRequest("go", output=HostToolOutput(ONE_SHOT_SCHEMAS["discovery"], binding)))]
    finally:
        await backend.cancel()
    assert calls == 2
    assert backend.take_escalation_reason(binding) == "need_more_context"
    turn_ends = [ev for ev in events if isinstance(ev, TurnEndEvent)]
    assert len(turn_ends) == 2
    assert all(ev.generation is not None and ev.generation["sampling"] == {"temperature": 0} for ev in turn_ends)


async def test_one_shot_escalation_reason_is_per_binding(tmp_path: Path) -> None:
    payload: dict[str, object] = {"targets": [], "claims": [], "need_more_context": None}
    fail = [True]

    def handler(_req: httpx.Request) -> httpx.Response:
        return httpx.Response(500, text="err") if fail[0] else _chat_response(payload)

    cfg = _config(httpx.MockTransport(handler))
    backend = OneShotHttpBackend(cfg)
    first = HostToolBinding(accept=lambda value: value, deadline=clock.monotonic() + 30.0)
    second = HostToolBinding(accept=lambda value: value, deadline=clock.monotonic() + 30.0)
    try:
        await _run_backend(tmp_path, cfg, binding=first, backend=backend)
        fail[0] = False
        events, _, _ = await _run_backend(tmp_path, cfg, binding=second, backend=backend)
    finally:
        await backend.cancel()
    assert backend.take_escalation_reason(second) is None
    assert backend.take_escalation_reason(first) == "http_5xx"
    assert events


async def test_one_shot_escalation_reason_is_released_when_untaken_binding_is_collected(tmp_path: Path) -> None:
    cfg = _config(httpx.MockTransport(lambda _req: httpx.Response(500, text="err")))
    backend = OneShotHttpBackend(cfg)
    binding = HostToolBinding(accept=lambda value: value, deadline=clock.monotonic() + 30.0)
    try:
        await _run_backend(tmp_path, cfg, binding=binding, backend=backend)
        ref = weakref.ref(binding)
        del binding
        gc.collect()
        assert ref() is None
        assert not backend._escalation_reasons  # noqa: SLF001 -- weak entries must vanish with the binding
        new_binding = HostToolBinding(accept=lambda value: value, deadline=clock.monotonic() + 30.0)
        assert backend.take_escalation_reason(new_binding) is None
    finally:
        await backend.cancel()


async def test_one_shot_evidence_incomplete_fatal_fails_closed_without_escalating(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    review, _ = _make_review(tmp_path)
    (attempt_id,) = review.plan("discovery", [("api.py", "caller.py")])

    async def fail_run_agent(*_args: Any, host_tools: HostToolBinding, **_kwargs: Any) -> object:  # noqa: ANN401
        raise host_tools.fail(HostToolFatal(
            "4 consecutive rejected submissions", code="evidence_incomplete", preacceptance=True))

    monkeypatch.setattr("daydream.agent.run_agent", fail_run_agent)
    cfg = _config(httpx.MockTransport(lambda _req: httpx.Response(500)))
    outcome = await run_one_shot_attempt(
        cfg, review, review.attempts[attempt_id], instructions="Discover.", prompt="Check.",
        budget=_budget(), reserves={},
    )
    assert (outcome.settled, outcome.escalate, outcome.reason) == (False, False, "evidence_incomplete")
    assert outcome.stop is not None
    assert outcome.stop.code == ReasonCode.EVIDENCE_INCOMPLETE

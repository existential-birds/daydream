"""Pure wire-metadata admission and per-turn state tracking for Pi's JSONL event decoder."""

from __future__ import annotations

import math
import time
from typing import TYPE_CHECKING, Any, Literal, TypeGuard

from daydream.diagnostics import has_unicode_controls
from daydream.redaction import redact_structured_text

if TYPE_CHECKING:
    from collections.abc import Mapping

_INT64_MAX = 2**63 - 1
_MAX_DURATION_MS = _INT64_MAX / 1_000_000
_MAX_PROMPT_TOKEN_IDS = 131_072
_MAX_TOKEN_IDS = 32_768
_MAX_LOGPROBS = 4096
_MAX_TOP_LOGPROBS = 10
_MAX_LOGPROB_TOKEN_CHARS = 256
_STREAM_DELTA_KINDS = frozenset({"text_delta", "thinking_delta", "toolcall_delta"})

_PI_RESPONSE_HEADERS: frozenset[str] = frozenset({
    "x-request-id", "request-id", "x-amzn-requestid", "x-amz-request-id", "cf-ray",
    "retry-after", "retry-after-ms", "x-openrouter-provider", "x-provider", "x-upstream-provider",
    "x-served-by", "x-model", "x-ratelimit-remaining-requests", "x-ratelimit-remaining-tokens",
    "openai-processing-ms", "x-envoy-upstream-service-time",
})
_ROUTING_PROVIDER_HEADERS: tuple[str, ...] = (
    "x-openrouter-provider", "x-upstream-provider", "x-provider", "x-served-by",
)


def _is_finite_number(value: object) -> TypeGuard[int | float]:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return False
    try:
        return math.isfinite(float(value))
    except OverflowError:
        return False


def _admit_label(value: object, *, max_chars: int = 128) -> str | None:
    if not isinstance(value, str):
        return None
    cleaned = value.strip()
    if not cleaned or len(cleaned) > max_chars or has_unicode_controls(cleaned):
        return None
    return cleaned


def _admit_response_metadata(event: Mapping[str, object]) -> dict[str, Any] | None:
    """Independently admit safe HTTP status and case-insensitive allowlisted response headers."""
    status = event.get("status")
    if type(status) is not int or not 100 <= status <= 599:
        return None
    headers = event.get("headers")
    selected: dict[str, str] = {}
    truncated = False
    if isinstance(headers, dict):
        for raw_name, value in headers.items():
            if not isinstance(raw_name, str) or not isinstance(value, str):
                continue
            name = raw_name.lower()
            if name in _PI_RESPONSE_HEADERS:
                redacted = redact_structured_text(value)
                selected[name] = redacted[:512]
                truncated |= len(redacted) > 512
    return {"status": status, "headers": selected, **({"headers_truncated": True} if truncated else {})}


def _admit_request_sampling(event: Mapping[str, object]) -> dict[str, Any] | None:
    """Admit scalar sampling parameters emitted by ``before_provider_request``; never prompts or tools."""
    raw = event.get("sampling")
    if not isinstance(raw, dict):
        return None
    admitted: dict[str, Any] = {}
    for key in ("temperature", "top_p"):
        val = raw.get(key)
        if _is_finite_number(val):
            admitted[key] = float(val)
    for key in ("max_tokens", "top_logprobs"):
        val = raw.get(key)
        if type(val) is int and 0 <= val <= _INT64_MAX:
            admitted[key] = val
    seed = raw.get("seed")
    if type(seed) is int and -_INT64_MAX <= seed <= _INT64_MAX:
        admitted["seed"] = seed
    logprobs = raw.get("logprobs")
    if type(logprobs) is bool or (type(logprobs) is int and 0 <= logprobs <= 100):
        admitted["logprobs"] = logprobs
    return admitted or None


def _admit_token_id_list(value: object, *, max_items: int) -> list[int] | None:
    if not isinstance(value, list) or not value or len(value) > max_items:
        return None
    if any(type(item) is not int or not 0 <= item <= _INT64_MAX for item in value):
        return None
    return list(value)


def _admit_logprob_item(item: object) -> dict[str, Any] | None:
    if not isinstance(item, dict):
        return None
    token, logprob = item.get("token"), item.get("logprob")
    if not isinstance(token, str) or not _is_finite_number(logprob):
        return None
    entry: dict[str, Any] = {"token": token[:_MAX_LOGPROB_TOKEN_CHARS], "logprob": float(logprob)}
    raw_top = item.get("top_logprobs")
    if isinstance(raw_top, list):
        top = [
            {"token": cand["token"][:_MAX_LOGPROB_TOKEN_CHARS], "logprob": float(cand["logprob"])}
            for cand in raw_top[:_MAX_TOP_LOGPROBS]
            if isinstance(cand, dict) and isinstance(cand.get("token"), str) and _is_finite_number(cand.get("logprob"))
        ]
        if top:
            entry["top_logprobs"] = top
    return entry


def _admit_logprobs(value: object) -> list[dict[str, Any]] | None:
    if isinstance(value, dict) and isinstance(value.get("content"), list):
        value = value["content"]
    if not isinstance(value, list) or not value:
        return None
    entries = [admitted for raw in value[:_MAX_LOGPROBS] if (admitted := _admit_logprob_item(raw)) is not None]
    return entries or None


def _enforce_rollout_alignment(meta: dict[str, Any]) -> None:
    token_ids = meta.get("token_ids")
    logprobs = meta.get("logprobs")
    if isinstance(token_ids, list) and isinstance(logprobs, list) and len(token_ids) != len(logprobs):
        meta.pop("token_ids", None)
        meta["truncated"] = True


def _admit_stream_meta(source: Mapping[str, object]) -> dict[str, Any] | None:
    """Admit bounded upstream provider and optional RL rollout token_ids/logprobs metadata."""
    admitted: dict[str, Any] = {}
    label = _admit_label(source.get("upstream_provider") or source.get("upstreamProvider"))
    if label is not None:
        admitted["upstream_provider"] = label
    prompt_ids = _admit_token_id_list(source.get("prompt_token_ids"), max_items=_MAX_PROMPT_TOKEN_IDS)
    if prompt_ids is not None:
        admitted["prompt_token_ids"] = prompt_ids
    token_ids = _admit_token_id_list(source.get("token_ids"), max_items=_MAX_TOKEN_IDS)
    if token_ids is not None:
        admitted["token_ids"] = token_ids
    logprobs = _admit_logprobs(source.get("logprobs"))
    if logprobs is not None:
        admitted["logprobs"] = logprobs
    _enforce_rollout_alignment(admitted)
    if source.get("truncated") is True:
        admitted["truncated"] = True
    return admitted or None


def _resolve_upstream_provider(
    stream_meta: Mapping[str, Any] | None,
    response_meta: Mapping[str, Any] | None,
) -> str | None:
    if stream_meta and isinstance(stream_meta.get("upstream_provider"), str):
        return str(stream_meta["upstream_provider"])
    headers = response_meta.get("headers") if isinstance(response_meta, dict) else None
    if not isinstance(headers, dict):
        return None
    for header in _ROUTING_PROVIDER_HEADERS:
        label = _admit_label(headers.get(header))
        if label is not None:
            return label
    return None


def _is_stream_token_delta(update: object) -> bool:
    if not isinstance(update, dict):
        return False
    update_type, delta = update.get("type"), update.get("delta")
    return isinstance(update_type, str) and update_type in _STREAM_DELTA_KINDS and isinstance(delta, str) and bool(
        delta
    )


def extract_reasoning_tokens(usage: Mapping[str, object]) -> int | None:
    """Extract Pi 1.6.0 ``usage.reasoning`` with fallback to common provider spellings."""
    candidates: list[object] = [
        usage.get("reasoning"),
        usage.get("reasoningTokens"),
        usage.get("reasoning_tokens"),
    ]
    details = usage.get("completion_tokens_details")
    if isinstance(details, dict):
        candidates.append(details.get("reasoning_tokens"))
    for raw in candidates:
        if type(raw) is int and 0 <= raw <= _INT64_MAX:
            return raw
    return None


def validated_duration_ms(event: Mapping[str, object], result: object) -> float | None:
    """Extract a validated finite non-negative native ``durationMs`` from a Pi tool completion."""
    candidates: list[object] = [event.get("durationMs")]
    if isinstance(result, dict):
        candidates.append(result.get("durationMs"))
        details = result.get("details")
        if isinstance(details, dict):
            candidates.append(details.get("durationMs"))
    for raw in candidates:
        if _is_finite_number(raw) and 0 <= float(raw) <= _MAX_DURATION_MS:
            return float(raw)
    return None


def compaction_metadata(event: Mapping[str, object], *, phase: Literal["start", "end"]) -> dict[str, Any]:
    """Extract compact, summary-free metadata for Pi native compaction diagnostics and phase events."""
    metadata: dict[str, Any] = {"phase": phase}
    native = event.get("result")
    result: dict[str, Any] = native if isinstance(native, dict) else {}
    for key in ("tokensBefore", "estimatedTokensAfter"):
        if type(result.get(key)) is int:
            metadata[key] = result[key]
    for key in ("reason", "aborted", "willRetry"):
        if type(event.get(key)) in {str, bool}:
            metadata[key] = event[key]
    return metadata


def _nonempty_str(value: object) -> str | None:
    return value if isinstance(value, str) and value else None


def _duration_ns(duration_ms: float | None) -> int | None:
    return (
        round(float(duration_ms) * 1_000_000)
        if _is_finite_number(duration_ms) and 0 <= float(duration_ms) <= _MAX_DURATION_MS
        else None
    )


def _response_status_and_headers(response: Mapping[str, Any] | None) -> tuple[int | None, dict[str, str] | None]:
    if not isinstance(response, dict):
        return None, None
    raw_status = response.get("status")
    status = raw_status if type(raw_status) is int and 100 <= raw_status <= 599 else None
    raw_headers = response.get("headers")
    headers = dict(raw_headers) if isinstance(raw_headers, dict) and raw_headers else None
    return status, headers


class PiWireTracker:
    """Track per-attempt Pi wire sampling, headers, TTFT, and stream rollout state safely across retries."""

    def __init__(self) -> None:
        self._start_mono_ns: int | None = None
        self._first_token_mono_ns: int | None = None
        self._pending_sampling: dict[str, Any] | None = None
        self._active_sampling: dict[str, Any] | None = None
        self._pending_response: dict[str, Any] | None = None
        self._active_response: dict[str, Any] | None = None
        self._pending_stream_meta: dict[str, Any] | None = None
        self.turn_generation: dict[str, Any] | None = None

    def on_request(self, event: Mapping[str, object]) -> None:
        """Reset pending response/stream state on each provider attempt and admit sampling."""
        self._pending_sampling = _admit_request_sampling(event)
        self._pending_response = self._pending_stream_meta = None

    def on_response(self, event: Mapping[str, object]) -> dict[str, Any] | None:
        """Admit and store safe provider HTTP status and headers."""
        response = _admit_response_metadata(event)
        if response is not None:
            self._pending_response = response
        return response

    def on_stream_meta(self, event: Mapping[str, object]) -> None:
        """Admit stream metadata emitted before assistant ``message_end``."""
        self._pending_stream_meta = _admit_stream_meta(event)

    def on_assistant_start(self) -> None:
        """Promote pending request/response state onto the active generation and clear stale stream meta."""
        self._start_mono_ns, self._first_token_mono_ns = time.monotonic_ns(), None
        self._active_sampling, self._pending_sampling = self._pending_sampling, None
        self._active_response, self._pending_response = self._pending_response, None
        self._pending_stream_meta = None
        self.turn_generation = None

    def on_message_update(self, event: Mapping[str, object]) -> None:
        """Record first non-empty streaming delta timestamp for TTFT."""
        if (
            self._start_mono_ns is not None
            and self._first_token_mono_ns is None
            and _is_stream_token_delta(event.get("assistantMessageEvent"))
        ):
            self._first_token_mono_ns = time.monotonic_ns()

    def _pop_state(self) -> tuple[int | None, dict[str, Any] | None, dict[str, Any] | None, dict[str, Any] | None]:
        ttft_ns = (
            max(0, self._first_token_mono_ns - self._start_mono_ns)
            if self._start_mono_ns is not None and self._first_token_mono_ns is not None
            else None
        )
        sampling = self._active_sampling if self._active_sampling is not None else self._pending_sampling
        response = self._active_response if self._active_response is not None else self._pending_response
        stream_meta = self._pending_stream_meta
        self._start_mono_ns = self._first_token_mono_ns = None
        self._active_sampling = self._pending_sampling = None
        self._active_response = self._pending_response = self._pending_stream_meta = None
        return ttft_ns, sampling, response, stream_meta

    def finish_assistant(
        self, message: Mapping[str, object], *, duration_ms: float | None, provider_name: str | None,
    ) -> dict[str, Any] | None:
        """Assemble per-turn generation metadata and unconditionally clear active/pending wire state."""
        ttft_ns, sampling, response, stream_meta = self._pop_state()
        merged_stream = {**(_admit_stream_meta(message) or {}), **(stream_meta or {})}
        _enforce_rollout_alignment(merged_stream)
        status, headers = _response_status_and_headers(response)
        items: list[tuple[str, Any]] = [
            ("duration_ns", _duration_ns(duration_ms)),
            ("ttft_ns", ttft_ns),
            ("finish_reason", _nonempty_str(message.get("stopReason"))),
            ("response_id", _nonempty_str(message.get("responseId"))),
            ("provider_name", _nonempty_str(provider_name)),
            ("upstream_provider", _resolve_upstream_provider(merged_stream, response)),
            ("response_status", status),
            ("response_headers", headers),
            ("sampling", dict(sampling) if sampling else None),
            ("prompt_token_ids", merged_stream.get("prompt_token_ids")),
            ("token_ids", merged_stream.get("token_ids")),
            ("logprobs", merged_stream.get("logprobs")),
            ("truncated", True if merged_stream.get("truncated") is True else None),
        ]
        self.turn_generation = {key: value for key, value in items if value is not None} or None
        return self.turn_generation

    def take_turn_generation(self) -> dict[str, Any] | None:
        """Consume and clear the pending turn generation dict at ``turn_end``."""
        generation = self.turn_generation
        self.turn_generation = None
        return generation

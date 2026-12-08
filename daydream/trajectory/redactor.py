"""Fail-closed redaction of the transcript text, tool-result, and request-context surfaces."""

from __future__ import annotations

import copy
import json
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from collections.abc import Callable

from daydream import ui
from daydream.json_utils import canonical_json
from daydream.redaction import (
    _is_native_credential_field as _is_native_credential_field,
    _is_sensitive_key as _is_sensitive_key,
    _redact_sensitive_text as _redact_sensitive_text,
    redact_structured_text as redact_structured_text,
    redact_value as redact_value,
)

_console = ui.create_console()

_FAILED = "[REDACTION_FAILED]"
_STEP_SURFACE_ORDER: tuple[str, ...] = ("message", "reasoning_content", "tool_calls", "observation")
_REQUEST_CONTEXT_SURFACE_ORDER: tuple[str, ...] = ("system_prompt", "tools")


def _contains_failed(value: Any) -> bool:
    if isinstance(value, str):
        return _FAILED in value
    if isinstance(value, dict):
        return any(_contains_failed(key) or _contains_failed(item) for key, item in value.items())
    if isinstance(value, (list, tuple)):
        return any(_contains_failed(item) for item in value)
    return False


def _introduced_failed(original: Any, redacted: Any) -> bool:
    """Return True when *redacted* introduces a ``_FAILED`` leaf absent from *original*."""
    if isinstance(redacted, str):
        if not isinstance(original, str):
            return _FAILED in redacted
        return (redacted == _FAILED and original != _FAILED) or redacted.count(_FAILED) > original.count(_FAILED)
    if isinstance(redacted, dict):
        if not isinstance(original, dict):
            return _contains_failed(redacted)
        for key, val in redacted.items():
            if key in original:
                if _introduced_failed(original[key], val):
                    return True
            elif (isinstance(key, str) and _FAILED in key) or _contains_failed(val):
                return True
        return False
    if isinstance(redacted, (list, tuple)):
        if not isinstance(original, (list, tuple)) or len(original) != len(redacted):
            return _contains_failed(redacted)
        return any(_introduced_failed(orig_item, red_item) for orig_item, red_item in zip(original, redacted))
    return False


def merge_step_redaction_extra(
    existing_extra: Any,
    *,
    surfaces: set[str],
    failed: bool,
) -> dict[str, Any]:
    """Return a copy of *existing_extra* with canonical step redaction metadata merged."""
    extra: dict[str, Any] = copy.deepcopy(existing_extra) if isinstance(existing_extra, dict) else {}
    prior_surfaces = extra.get("redacted_surfaces")
    combined = set(surfaces)
    if isinstance(prior_surfaces, (list, tuple)):
        combined.update(item for item in prior_surfaces if isinstance(item, str))
    extra["redacted"] = True
    extra["redacted_surfaces"] = [surface for surface in _STEP_SURFACE_ORDER if surface in combined]
    if failed:
        extra["redaction_failed"] = True
    return extra


def _redact_text_parts(parts: list[Any]) -> list[Any]:
    """Redact text parts in a message or observation, preserving non-text parts."""
    return [
        {**part, "text": redact_structured_text(part["text"])}
        if isinstance(part, dict) and part.get("type") == "text" and part.get("text") is not None
        else part
        for part in parts
    ]


def _redact_arguments_tracked(arguments: dict[str, Any]) -> tuple[dict[str, Any], bool, bool]:
    """Redact every tool-call argument with key-aware container redaction.

    Nested credentials under lower/mixed/camel-case keys are replaced without a JSON
    round-trip; a failure on one key degrades only that key (REDA-05)."""
    out: dict[str, Any] = {}
    changed = False
    failed = False
    for key, val in arguments.items():
        try:
            redacted_val = (
                _redact_sensitive_text(val) if _is_native_credential_field(key, arguments)
                else redact_value(val, _is_sensitive_key(key))
            )
        except Exception:  # noqa: BLE001 - REDA-05 redact-or-omit
            out[key] = _FAILED
            changed = True
            failed = True
            continue
        out[key] = redacted_val
        if _introduced_failed(val, redacted_val):
            changed = True
            failed = True
        elif redacted_val != val:
            changed = True
    return out, changed, failed


def _redact_tracked(value: Any, fn: Callable[[Any], Any]) -> tuple[Any, bool, bool]:
    try:
        redacted = fn(value)
    except Exception:  # noqa: BLE001 - REDA-05 redact-or-omit
        return _FAILED, True, True
    failed = _introduced_failed(value, redacted)
    changed = failed or redacted != value
    return (redacted if changed else value), changed, failed


def _wipe_observation_result(result: dict[str, Any]) -> dict[str, Any]:
    wiped = {**result, "content": _FAILED}
    extra = result.get("extra")
    if isinstance(extra, dict) and "details" in extra:
        wiped["extra"] = {**extra, "details": _FAILED}
    return wiped


def redact_result_content_tracked(result: dict[str, Any]) -> tuple[dict[str, Any], bool, bool]:
    """Return ``(redacted_result, changed, failed)`` with fail-closed observation redaction."""
    content = result.get("content")
    if isinstance(content, str):
        redacted_content, content_changed, content_failed = _redact_tracked(content, redact_structured_text)
    elif isinstance(content, list):
        redacted_content, content_changed, content_failed = _redact_tracked(content, _redact_text_parts)
    else:
        redacted_content, content_changed, content_failed = content, False, False
    extra = result.get("extra")
    if isinstance(extra, dict) and "details" in extra:
        redacted_details, details_changed, details_failed = _redact_tracked(extra["details"], redact_value)
    else:
        redacted_details, details_changed, details_failed = None, False, False
    changed = content_changed or details_changed
    failed = content_failed or details_failed
    if not changed:
        return dict(result), False, False
    updated = dict(result)
    if content_changed:
        updated["content"] = redacted_content
    if details_changed and isinstance(extra, dict):
        updated["extra"] = {**extra, "details": redacted_details}
    return updated, True, failed


def redact_result_content(result: dict[str, Any]) -> dict[str, Any]:
    """Return *result* with its text content redacted; failures replace the content."""
    return redact_result_content_tracked(result)[0]


def redact_step(step: dict[str, Any]) -> dict[str, Any]:
    """Return a redacted copy of one transcript step (REDA-04, REDA-05).

    Redacts ``message``, ``reasoning_content``, every tool-call argument and every
    observation result's text. Internal failures replace every text-bearing surface
    with ``[REDACTION_FAILED]``, never raw pass-through."""
    try:
        updated = dict(step)
        surfaces: set[str] = set()
        failed = False
        message = step.get("message")
        if isinstance(message, str):
            redacted_message = redact_structured_text(message)
            updated["message"] = redacted_message
            if _introduced_failed(message, redacted_message):
                failed = True
                surfaces.add("message")
            elif redacted_message != message:
                surfaces.add("message")
        elif isinstance(message, list):
            redacted_parts = _redact_text_parts(message)
            updated["message"] = redacted_parts
            if _introduced_failed(message, redacted_parts):
                failed = True
                surfaces.add("message")
            elif redacted_parts != message:
                surfaces.add("message")
        reasoning = step.get("reasoning_content")
        if reasoning is not None:
            redacted_reasoning = redact_structured_text(reasoning)
            updated["reasoning_content"] = redacted_reasoning
            if _introduced_failed(reasoning, redacted_reasoning):
                failed = True
                surfaces.add("reasoning_content")
            elif redacted_reasoning != reasoning:
                surfaces.add("reasoning_content")
        tool_calls = step.get("tool_calls")
        if tool_calls is not None:
            redacted_calls: list[Any] = []
            for call in tool_calls:
                if "arguments" in call:
                    redacted_args, args_changed, args_failed = _redact_arguments_tracked(call["arguments"])
                    if args_changed:
                        surfaces.add("tool_calls")
                    if args_failed:
                        failed = True
                    redacted_calls.append({**call, "arguments": redacted_args})
                else:
                    redacted_calls.append(dict(call))
            updated["tool_calls"] = redacted_calls
        observation = step.get("observation")
        if isinstance(observation, dict) and isinstance(observation.get("results"), list):
            redacted_results: list[dict[str, Any]] = []
            for result in observation["results"]:
                redacted_result, res_changed, res_failed = redact_result_content_tracked(result)
                if res_changed:
                    surfaces.add("observation")
                if res_failed:
                    failed = True
                redacted_results.append(redacted_result)
            updated["observation"] = {**observation, "results": redacted_results}
        if surfaces or failed:
            updated["extra"] = merge_step_redaction_extra(step.get("extra"), surfaces=surfaces, failed=failed)
        elif "extra" in step and isinstance(step["extra"], dict):
            updated["extra"] = copy.deepcopy(step["extra"])
        return updated
    except Exception as exc:  # noqa: BLE001 - REDA-05 redact-or-omit (top-level fallback)
        ui.print_warning(_console, f"Redactor failure: {type(exc).__name__}")
        # Wipe every text-bearing surface: a partial wipe could leak a secret.
        safe = dict(step, message=_FAILED)
        wiped: set[str] = {"message"}
        if step.get("reasoning_content") is not None:
            safe["reasoning_content"] = _FAILED
            wiped.add("reasoning_content")
        if step.get("tool_calls") is not None:
            safe["tool_calls"] = [{**call, "arguments": {"_redaction": _FAILED}} for call in step["tool_calls"]]
            wiped.add("tool_calls")
        if isinstance(step.get("observation"), dict) and isinstance(step["observation"].get("results"), list):
            safe["observation"] = {
                "results": [_wipe_observation_result(result) for result in step["observation"]["results"]]
            }
            wiped.add("observation")
        safe["extra"] = merge_step_redaction_extra(step.get("extra"), surfaces=wiped, failed=True)
        return safe


@dataclass(frozen=True)
class RedactedRequestContext:
    """Fail-closed redacted request context and canonical surface metadata."""

    system_prompt: str | None
    tools: list[dict[str, Any]] | None
    redacted: bool
    redacted_surfaces: tuple[str, ...]
    redaction_failed: bool


def redact_request_context(
    system_prompt: str | None,
    tools: list[dict[str, Any]] | None,
) -> RedactedRequestContext:
    """Redact request ``system_prompt`` and ``tools`` without raising (REDA-05)."""
    try:
        surfaces: set[str] = set()
        redaction_failed = False

        redacted_prompt: str | None = None
        if system_prompt is not None:
            try:
                candidate_prompt: object = redact_structured_text(system_prompt)
                if not isinstance(candidate_prompt, str) or _introduced_failed(system_prompt, candidate_prompt):
                    redacted_prompt = _FAILED
                    redaction_failed = True
                    surfaces.add("system_prompt")
                else:
                    redacted_prompt = candidate_prompt
                    if redacted_prompt != system_prompt:
                        surfaces.add("system_prompt")
            except Exception:  # noqa: BLE001 - REDA-05 redact-or-omit
                redacted_prompt = _FAILED
                redaction_failed = True
                surfaces.add("system_prompt")

        redacted_tools: list[dict[str, Any]] | None = None
        if tools is not None:
            try:
                normalized_tools = json.loads(canonical_json(list(tools)))
                if not isinstance(normalized_tools, list):
                    raise TypeError("normalized tools must be a list")
                json.dumps(normalized_tools, allow_nan=False)
                candidate_tools = redact_value(normalized_tools)
                if not isinstance(candidate_tools, list):
                    raise TypeError("redacted tools must be a list")
                json.dumps(candidate_tools, allow_nan=False)
                if _introduced_failed(normalized_tools, candidate_tools):
                    redacted_tools = [{"_redaction": _FAILED}]
                    redaction_failed = True
                    surfaces.add("tools")
                else:
                    redacted_tools = candidate_tools
                    if redacted_tools != normalized_tools:
                        surfaces.add("tools")
            except Exception:  # noqa: BLE001 - REDA-05 redact-or-omit
                redacted_tools = [{"_redaction": _FAILED}]
                redaction_failed = True
                surfaces.add("tools")

        ordered_surfaces = tuple(s for s in _REQUEST_CONTEXT_SURFACE_ORDER if s in surfaces)
        return RedactedRequestContext(
            system_prompt=redacted_prompt,
            tools=redacted_tools,
            redacted=bool(ordered_surfaces) or redaction_failed,
            redacted_surfaces=ordered_surfaces,
            redaction_failed=redaction_failed,
        )
    except Exception:  # noqa: BLE001 - REDA-05 outer fail-closed boundary
        safe_prompt = _FAILED if system_prompt is not None else None
        safe_tools = [{"_redaction": _FAILED}] if tools is not None else None
        fallback_surfaces = tuple(
            surface
            for surface, value in (("system_prompt", safe_prompt), ("tools", safe_tools))
            if value is not None
        )
        return RedactedRequestContext(
            system_prompt=safe_prompt,
            tools=safe_tools,
            redacted=bool(fallback_surfaces),
            redacted_surfaces=fallback_surfaces,
            redaction_failed=True,
        )

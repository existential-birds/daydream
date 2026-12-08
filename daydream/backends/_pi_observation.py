"""Wire-faithful projection of Pi tool observations and native system prompts."""

from __future__ import annotations

import json
from typing import TYPE_CHECKING

from daydream.backends import _admit_json_value

if TYPE_CHECKING:
    from daydream.backends.lifecycle import BackendLifecycleCollector, ProgressKind

_ENVELOPE_ONLY_KEYS = frozenset({"details", "structuredContent", "terminate", "isError"})
_STREAM_PROGRESS_KINDS: dict[str, ProgressKind] = {
    "text_delta": "text",
    "thinking_delta": "thinking",
    "toolcall_delta": "toolcall",
}


def _render_content_field(content: object) -> str:
    if isinstance(content, list):
        texts = [
            block["text"]
            for block in content
            if isinstance(block, dict) and block.get("type") == "text" and isinstance(block.get("text"), str)
        ]
        if len(texts) == len(content):
            return "\n".join(texts)
        return json.dumps(content, ensure_ascii=False)
    if isinstance(content, str):
        return content
    if content is None:
        return ""
    return json.dumps(content, ensure_ascii=False)


def render_pi_tool_result(result: object) -> str:
    """Extract the model-visible payload from a Pi ``AgentToolResult``.

    Text-only ``content`` lists join with newlines, matching Pi's wire
    ``contentText(content, "\\n")`` projection; mixed/non-text block lists
    serialize only ``content`` (never internal ``details``, ``structuredContent``,
    or ``terminate`` fields).
    """
    if not isinstance(result, dict):
        if isinstance(result, str):
            return result
        return "" if result is None else json.dumps(result, ensure_ascii=False)
    if "content" in result:
        return _render_content_field(result["content"])
    if not result or set(result).issubset(_ENVELOPE_ONLY_KEYS):
        return ""
    return json.dumps(result, ensure_ascii=False)


def extract_pi_tool_details(
    result: object,
    *,
    output_control: bool,
    is_error: bool,
) -> dict[str, object]:
    """Extract compact, non-redundant ``details`` metadata for observation ``extra``.

    Drops duplicated ``truncation.content`` bodies, empty details, and accepted
    ``structured_output`` payloads (already retained in tool calls and results).
    """
    raw_details = result.get("details") if isinstance(result, dict) and not (output_control and not is_error) else None
    if raw_details in (None, ""):
        return {}
    admitted, diagnostic = _admit_json_value(raw_details)
    if diagnostic is not None or admitted is None:
        return {}
    if isinstance(admitted, dict):
        truncation = admitted.get("truncation")
        if isinstance(truncation, dict):
            truncation.pop("content", None)
            if not truncation:
                admitted.pop("truncation", None)
        return admitted
    return {} if isinstance(admitted, list) and not admitted else {"value": admitted}


def _render_pi_system_message(message: dict[object, object]) -> str | None:
    """Render a native Pi ``role: "system"`` message identically to ``getSystemMessageText``."""
    parts: list[str] = []
    content = message.get("content")
    if isinstance(content, str) and content:
        parts.append(content)
    elif isinstance(content, list):
        text = "\n".join(
            block["text"]
            for block in content
            if isinstance(block, dict) and block.get("type") == "text" and isinstance(block.get("text"), str)
        )
        if text:
            parts.append(text)
    sections = message.get("sections")
    if isinstance(sections, dict):
        parts.extend(value for value in sections.values() if isinstance(value, str) and value)
    return "\n\n".join(parts) if parts else None


def extract_wire_system_prompt(event: dict[str, object], *, allow_system_message: bool) -> str | None:
    """Extract the assembled wire system prompt from Pi's diagnostic or initial system frame."""
    event_type = event.get("type")
    if event_type == "daydream_system_prompt":
        prompt = event.get("system_prompt")
        return prompt if isinstance(prompt, str) and prompt else None
    if allow_system_message and event_type == "message_end":
        msg = event.get("message")
        if isinstance(msg, dict) and msg.get("role") == "system":
            return _render_pi_system_message(msg)
    return None


def record_pi_stream_progress(lifecycle: BackendLifecycleCollector | None, update: object) -> None:
    """Forward content-free streaming delta progress from assistantMessageEvent frames."""
    if lifecycle is None or not isinstance(update, dict):
        return
    content_index, delta, update_type = update.get("contentIndex"), update.get("delta"), update.get("type")
    if (
        type(content_index) is int
        and content_index >= 0
        and isinstance(delta, str)
        and delta
        and isinstance(update_type, str)
    ):
        progress = _STREAM_PROGRESS_KINDS.get(update_type)
        if progress is not None:
            lifecycle.progress(progress)

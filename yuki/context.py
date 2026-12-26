"""Shared history budget for context compaction and CLI status."""

import json

from yuki.models import StoredMessage


CONTEXT_MESSAGE_LIMIT = 400


def estimate_tokens(text: str) -> int:
    return max(1, len(text) // 4) if text else 0


def active_turn_boundary(messages: list[StoredMessage]) -> int:
    for idx in range(len(messages) - 1, -1, -1):
        msg = messages[idx]
        if msg.role in ("user", "system") or (msg.role == "assistant" and not msg.tool_calls):
            return idx

    return -1


def collapse_tool_content(msg: StoredMessage, max_chars: int = 240) -> str:
    if len(msg.content) <= max_chars:
        return msg.content

    preview = " ".join(msg.content[:max_chars].split())
    ref_hint = f"message:{msg.id}" if msg.id else "history"
    return f"{preview} ... [truncated {len(msg.content)} chars; read full via history ref={ref_hint}]"


def context_tokens(messages: list[StoredMessage]) -> int:
    """Estimate active history size after collapsing tool results from older turns."""
    boundary = active_turn_boundary(messages)
    total = 0
    for idx, item in enumerate(messages):
        content = collapse_tool_content(item) if idx < boundary and item.role == "tool" else item.content
        total += estimate_tokens(content)
        for call in item.tool_calls:
            total += estimate_tokens(call.name + json.dumps(call.arguments, ensure_ascii=False))
    return total

# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""A reminder after the user's words: a brief often outweighs what the system prompt says about research."""

from __future__ import annotations

import re

from core.inference.chat_template_helpers import forced_tool_name
from core.inference.context_window import is_loop_notice
from core.inference.mcp_image import strip_attached_image_note, without_attached_image_note
from core.inference.mcp_images import _is_image_turn_note, is_synthetic_image_turn
from utils.current_date_prompt_settings import strip_current_date_update_note

# Don't list what is not research: small models then researched exactly those things.
DEEP_RESEARCH_NOTE = (
    "[Deep Research is on. If this message asks for research, a report or facts that need sources, "
    "call deep_research now instead of writing the answer yourself, whatever it says about how to "
    "begin. Otherwise reply normally.]"
)
_FOLLOW_UP_CHARS = 300
_DATE_TURN_RE = re.compile(r"^Today's date is [0-9]{4}-[0-9]{2}-[0-9]{2}\.$")
_PRELOAD_TOOLS = frozenset(
    {"read_skill", "search_knowledge_base", "search_conversation", "search_mcp_tools"}
)


def strip_deep_research_note(text: str) -> str:
    if text == DEEP_RESEARCH_NOTE:
        return ""
    if text.endswith(DEEP_RESEARCH_NOTE):
        head = text[: -len(DEEP_RESEARCH_NOTE)]
        if head.endswith("\n\n"):
            return head[:-2]
        if head.endswith("\n"):
            return head[:-1]
    return text


def strip_turn_notes(text: str) -> str:
    while True:
        updated = strip_attached_image_note(strip_deep_research_note(text))
        if updated == text:
            return text
        text = updated


def without_deep_research_note(message: dict) -> dict:
    if not isinstance(message, dict) or message.get("role") not in (None, "user"):
        return message
    content = message.get("content")
    if isinstance(content, str):
        stripped = strip_deep_research_note(content)
        return message if stripped == content else {**message, "content": stripped}
    if not isinstance(content, list):
        return message
    changed = False
    out = []
    for part in content:
        if isinstance(part, dict) and isinstance(part.get("text"), str):
            text = part["text"]
            stripped = strip_deep_research_note(text)
            if stripped != text:
                changed = True
                if stripped:
                    out.append({**part, "text": stripped})
                continue
        out.append(part)
    return {**message, "content": out} if changed else message


def without_turn_notes(message: dict) -> dict:
    if not isinstance(message, dict) or message.get("role") not in (None, "user"):
        return message
    while True:
        updated = without_attached_image_note(without_deep_research_note(message))
        if updated is message:
            return message
        message = updated


def _has_deep_research_note(content) -> bool:
    if isinstance(content, str):
        return strip_deep_research_note(content) != content
    if isinstance(content, list):
        return any(
            isinstance(part, dict)
            and isinstance(part.get("text"), str)
            and strip_deep_research_note(part["text"]) != part["text"]
            for part in content
        )
    return False


def _single_text(content) -> str | None:
    if isinstance(content, str):
        return content
    if isinstance(content, list) and len(content) == 1 and isinstance(content[0], dict):
        text = content[0].get("text")
        return text if isinstance(text, str) else None
    return None


def _skip_leading_date_exchange(earlier: list) -> list:
    if len(earlier) < 2:
        return earlier
    first, second = earlier[0], earlier[1]
    if not (isinstance(first, dict) and isinstance(second, dict)):
        return earlier
    if first.get("role") != "user" or second.get("role") != "assistant":
        return earlier
    asked, answered = _single_text(first.get("content")), _single_text(second.get("content"))
    if isinstance(asked, str) and _DATE_TURN_RE.fullmatch(asked) and answered == "Understood.":
        return earlier[2:]
    return earlier


def _user_own_text(content) -> str:
    if isinstance(content, str):
        return strip_current_date_update_note(strip_turn_notes(content))
    if isinstance(content, list):
        parts = []
        for part in content:
            if not isinstance(part, dict):
                continue
            text = part.get("text")
            if not isinstance(text, str) or _is_image_turn_note(text):
                continue
            cleaned = strip_turn_notes(text)
            if cleaned:
                parts.append(cleaned)
        return strip_current_date_update_note(strip_turn_notes("\n".join(parts)))
    return ""


def _is_short_follow_up(content, earlier: list) -> bool:
    if len(_user_own_text(content)) >= _FOLLOW_UP_CHARS:
        return False
    return any(
        isinstance(message, dict)
        and message.get("role") == "assistant"
        and (message.get("content") or message.get("reasoning_content"))
        for message in _skip_leading_date_exchange(earlier)
    )


def note_deep_research(
    messages: list,
    tools,
    tool_choice = None,
) -> list:
    forced = forced_tool_name(tool_choice)
    if (
        tool_choice == "none"
        or (forced is not None and forced != "deep_research")
        or not any(
            isinstance(tool, dict) and (tool.get("function") or {}).get("name") == "deep_research"
            for tool in tools or ()
        )
    ):
        return messages
    for index in range(len(messages) - 1, -1, -1):
        message = messages[index]
        if not isinstance(message, dict):
            continue
        role = message.get("role")
        if role == "assistant":
            calls = message.get("tool_calls")
            if not calls or message.get("content") or message.get("reasoning_content"):
                return messages
            names = {
                (call.get("function") or {}).get("name") for call in calls if isinstance(call, dict)
            }
            if not names or not names <= _PRELOAD_TOOLS:
                return messages
            continue
        if role != "user" or is_synthetic_image_turn(message):
            continue
        if is_loop_notice(message):
            return messages
        content = message.get("content")
        if _has_deep_research_note(content) or _is_short_follow_up(content, messages[:index]):
            return messages
        if isinstance(content, list):
            content = [*content, {"type": "text", "text": DEEP_RESEARCH_NOTE}]
        else:
            content = f"{content}\n\n{DEEP_RESEARCH_NOTE}" if content else DEEP_RESEARCH_NOTE
        return [*messages[:index], {**message, "content": content}, *messages[index + 1 :]]
    return messages

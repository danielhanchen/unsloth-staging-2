# SPDX-License-Identifier: AGPL-3.0-only
"""Studio stores display metadata separately from Mimir's native chat history."""

from __future__ import annotations

import threading
from collections.abc import Mapping
from typing import TypedDict

from storage.studio_db import get_app_setting, upsert_app_settings


class PlanHandoff(TypedDict):
    """This chat's plan revision, saved here and implemented in the chat `conversation_id`."""

    plan_id: str
    revision: str
    conversation_id: str


class ChatMeta(TypedDict):
    title: str | None
    pinned: bool
    archived: bool
    unread: bool
    seen_at: int | None
    plan_handoff: PlanHandoff | None


DEFAULT_META: ChatMeta = {
    "title": None,
    "pinned": False,
    "archived": False,
    "unread": False,
    "seen_at": None,
    "plan_handoff": None,
}
_update_lock = threading.Lock()


def _key(account_id: str) -> str:
    return f"coding.chats:{account_id}"


def read(account_id: str) -> dict[str, ChatMeta]:
    """Saved metadata by conversation ID. An ID that is absent has DEFAULT_META."""
    stored = get_app_setting(_key(account_id), {})
    return {
        conversation_id: {**DEFAULT_META, **fields} for conversation_id, fields in stored.items()
    }


def update(account_id: str, conversation_id: str, changes: Mapping[str, object]) -> ChatMeta:
    with _update_lock:
        stored = get_app_setting(_key(account_id), {})
        meta = {**DEFAULT_META, **stored.get(conversation_id, {}), **changes}
        entry = {field: value for field, value in meta.items() if value != DEFAULT_META[field]}
        if entry:
            stored[conversation_id] = entry
        else:
            stored.pop(conversation_id, None)
        upsert_app_settings({_key(account_id): stored}, read_back = False)
    return meta


def delete(account_id: str, conversation_id: str) -> None:
    """Drops this account's metadata for a chat the harness deleted."""
    with _update_lock:
        stored = get_app_setting(_key(account_id), {})
        if stored.pop(conversation_id, None) is not None:
            upsert_app_settings({_key(account_id): stored}, read_back = False)

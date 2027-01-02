# SPDX-License-Identifier: AGPL-3.0-only
"""The latest status of each open conversation in one Mimir process, for every chat list watching."""

from __future__ import annotations

import asyncio
from typing import Annotated, Any, Literal, Optional, Union

from pydantic import BaseModel, ConfigDict, Field, ValidationError, model_validator

# A watcher this far behind gets the whole board instead of every change it missed.
BACKLOG = 256

_WAIT_KINDS = ("approval", "question", "plan_review", "goal_blocked", "goal_paused")


class _Wire(BaseModel):
    model_config = ConfigDict(strict = True)


class _Main(_Wire):
    kind: Literal["main"]


class _Child(_Wire):
    kind: Literal["child"]
    handle: str = Field(min_length = 1)
    attempt: int = Field(ge = 1)


class _Wait(_Wire):
    kind: Literal[_WAIT_KINDS]
    source: Annotated[Union[_Main, _Child], Field(discriminator = "kind")]
    request_id: Optional[str] = None

    @model_validator(mode = "after")
    def _answerable(self):
        if self.kind in ("approval", "question") and not self.request_id:
            raise ValueError("an approval or question names its request")
        return self


class _Todos(_Wire):
    in_progress: Optional[str] = None


class _Attempt(_Wire):
    handle: str = Field(min_length = 1)
    attempt: int = Field(ge = 1)
    label: Optional[str] = None
    profile: Optional[str] = None
    activity: Optional[str] = None


class _Summary(_Wire):
    """The fields the chat list reads; the wire's others are left out."""

    conversation_id: str = Field(min_length = 1)
    updated_at: Optional[str] = None
    running: bool
    waiting: list[_Wait]
    todos: Optional[_Todos] = None
    children: list[_Attempt]


def _summary(value: Any) -> dict[str, Any] | None:
    """A known summary, its waits of unknown kinds left out; None when it is unreadable."""
    if not isinstance(value, dict) or not isinstance(value.get("waiting"), list):
        return None
    known = [
        wait
        for wait in value["waiting"]
        if not isinstance(wait, dict) or wait.get("kind") in _WAIT_KINDS
    ]
    try:
        return _Summary.model_validate({**value, "waiting": known}).model_dump()
    except ValidationError:
        return None


class SummaryBoard:
    def __init__(self) -> None:
        self._summaries: dict[str, dict[str, Any]] = {}
        self._watchers: set[asyncio.Queue] = set()

    def _snapshot(self) -> dict[str, Any]:
        return {"type": "reset", "summaries": list(self._summaries.values())}

    def _send(self, item) -> None:
        for queue in self._watchers:
            if queue.qsize() >= BACKLOG and not isinstance(item, Exception):
                while not queue.empty():
                    queue.get_nowait()
                queue.put_nowait(self._snapshot())
            else:
                queue.put_nowait(item)

    def apply(self, event: Any) -> None:
        """One `summaries` subscription frame's event from the plugin."""
        if not isinstance(event, dict):
            return
        if event.get("type") == "summary":
            value = event.get("summary")
            summary = _summary(value)
            if summary is not None:
                self._summaries[summary["conversation_id"]] = summary
                event = {"type": "summary", "summary": summary}
            else:
                # The chat's earlier status is no longer true; showing none is.
                stale = value.get("conversation_id") if isinstance(value, dict) else None
                if not isinstance(stale, str) or self._summaries.pop(stale, None) is None:
                    return
                event = {"type": "summary_closed", "conversation_id": stale}
        elif event.get("type") == "summary_closed" and isinstance(
            event.get("conversation_id"), str
        ):
            self._summaries.pop(event["conversation_id"], None)
        else:
            return
        self._send(event)

    def watch(self) -> asyncio.Queue:
        queue: asyncio.Queue = asyncio.Queue()
        queue.put_nowait(self._snapshot())
        self._watchers.add(queue)
        return queue

    def unwatch(self, queue: asyncio.Queue) -> None:
        self._watchers.discard(queue)

    def end(self, error: Exception) -> None:
        """The process this board describes is gone; each watcher hears why, then leaves."""
        self._summaries.clear()
        self._send(error)
        self._watchers.clear()

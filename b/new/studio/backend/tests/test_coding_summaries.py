# SPDX-License-Identifier: AGPL-3.0-only
"""Open conversations' summaries: one plugin subscription per process, fanned out to every chat list."""

from __future__ import annotations

import asyncio
import json
import struct
from types import SimpleNamespace
from unittest.mock import AsyncMock

import httpx
import pytest

from core.coding_runtime import CodingRuntime, CodingRuntimeError
from core.coding_summaries import BACKLOG, SummaryBoard
from .test_coding import RuntimeDouble, coding_app  # noqa: F401


def summary(conversation_id, **fields):
    return {
        "conversation_id": conversation_id,
        "updated_at": "2026-12-09T10:00:00+00:00",
        "running": False,
        "waiting": [],
        "todos": None,
        "children": [],
        **fields,
    }


def test_a_summary_keeps_only_what_the_chat_list_reads_and_skips_wait_kinds_it_does_not_know():
    board = SummaryBoard()
    queue = board.watch()
    child = {"kind": "child", "handle": "agent-7f23", "attempt": 1}
    board.apply(
        {
            "type": "summary",
            "summary": {
                **summary("a"),
                "cwd": "/project",
                "goal_phase": "paused",
                "running": True,
                "waiting": [
                    {"kind": "approval", "source": child, "request_id": "u1"},
                    {
                        "kind": "goal_paused",
                        "source": {"kind": "main"},
                        "cause": "round_limit",
                        "reason": None,
                    },
                    {"kind": "something_new", "source": {"kind": "main"}},
                ],
                "todos": {"completed": 1, "total": 3, "in_progress": "Writing tests"},
                "children": [
                    {
                        "handle": "agent-7f23",
                        "attempt": 1,
                        "status": "running",
                        "label": "Check the export",
                        "profile": "general-purpose",
                        "activity": "starting",
                    }
                ],
            },
        }
    )
    for unreadable in (
        {"kind": "approval", "source": child},
        {"kind": "plan_review", "from": "main"},
        {
            "kind": "question",
            "source": {"kind": "child", "handle": "agent-7f23"},
            "request_id": "u2",
        },
        "approval",
    ):
        board.apply({"type": "summary", "summary": summary("b", waiting = [unreadable])})
    assert drain(queue)[1:] == [
        {
            "type": "summary",
            "summary": summary(
                "a",
                running = True,
                waiting = [
                    {"kind": "approval", "source": child, "request_id": "u1"},
                    {"kind": "goal_paused", "source": {"kind": "main"}, "request_id": None},
                ],
                todos = {"in_progress": "Writing tests"},
                children = [
                    {
                        "handle": "agent-7f23",
                        "attempt": 1,
                        "label": "Check the export",
                        "profile": "general-purpose",
                        "activity": "starting",
                    }
                ],
            ),
        }
    ]


def test_a_summary_without_keys_that_may_be_null_reads_them_as_null():
    board = SummaryBoard()
    queue = board.watch()
    child = {"handle": "agent-1", "attempt": 1, "status": "running"}
    sparse = summary("a", todos = {"completed": 0, "total": 2}, children = [child])
    del sparse["updated_at"]
    board.apply({"type": "summary", "summary": sparse})
    del sparse["todos"]
    board.apply({"type": "summary", "summary": sparse})
    nulls = {"label": None, "profile": None, "activity": None}
    assert drain(queue)[1:] == [
        {
            "type": "summary",
            "summary": summary(
                "a",
                updated_at = None,
                todos = {"in_progress": None},
                children = [{"handle": "agent-1", "attempt": 1, **nulls}],
            ),
        },
        {
            "type": "summary",
            "summary": summary(
                "a",
                updated_at = None,
                todos = None,
                children = [{"handle": "agent-1", "attempt": 1, **nulls}],
            ),
        },
    ]


def test_an_unreadable_summary_takes_its_chat_off_the_board_instead_of_leaving_the_old_status():
    board = SummaryBoard()
    waiting = [{"kind": "approval", "source": {"kind": "main"}, "request_id": "u1"}]
    board.apply({"type": "summary", "summary": summary("a", waiting = waiting)})
    board.apply({"type": "summary", "summary": summary("b")})
    queue = board.watch()
    board.apply({"type": "summary", "summary": summary("a", running = "yes")})
    board.apply({"type": "summary", "summary": summary("c", running = "yes")})
    assert drain(queue)[1:] == [
        {"type": "summary_closed", "conversation_id": "a"}
    ], "a chat never shown stays unshown"
    assert drain(board.watch()) == [{"type": "reset", "summaries": [summary("b")]}]


def drain(queue):
    items = []
    while not queue.empty():
        items.append(queue.get_nowait())
    return items


def test_a_watcher_starts_from_every_known_summary_then_follows_changes():
    board = SummaryBoard()
    board.apply({"type": "summary", "summary": summary("a")})
    board.apply({"type": "summary", "summary": summary("b", running = True)})
    queue = board.watch()
    board.apply({"type": "summary", "summary": summary("a", running = True)})
    board.apply({"type": "summary_closed", "conversation_id": "b"})
    for ignored in (None, {"type": "other"}, {"type": "summary", "summary": {"cwd": "/x"}}):
        board.apply(ignored)
    assert drain(queue) == [
        {"type": "reset", "summaries": [summary("a"), summary("b", running = True)]},
        {"type": "summary", "summary": summary("a", running = True)},
        {"type": "summary_closed", "conversation_id": "b"},
    ]
    assert drain(board.watch()) == [{"type": "reset", "summaries": [summary("a", running = True)]}]


def test_a_watcher_that_falls_behind_gets_the_whole_board_once():
    board = SummaryBoard()
    queue = board.watch()
    for index in range(BACKLOG + 5):
        board.apply({"type": "summary", "summary": summary("a", updated_at = str(index))})
    items = drain(queue)
    assert len(items) < BACKLOG
    assert items[0] == {"type": "reset", "summaries": [summary("a", updated_at = str(BACKLOG - 1))]}
    assert items[-1]["summary"]["updated_at"] == str(BACKLOG + 4)


@pytest.mark.asyncio
async def test_the_process_subscribes_once_and_its_frames_reach_the_board():
    stream = asyncio.StreamReader()
    sent = []

    def feed(payload):
        body = json.dumps(payload).encode()
        stream.feed_data(struct.pack(">I", len(body)) + body)

    class Writer:
        def write(self, data):
            command = json.loads(data[4:])
            sent.append(command["method"])
            feed({"id": command["id"], "result": {"subscription": "summaries"}})
            feed(
                {
                    "subscription": "summaries",
                    "event": {"type": "summary", "summary": summary("a", running = True)},
                }
            )

        async def drain(self):
            pass

        def close(self):
            pass

    runtime = CodingRuntime()
    runtime.process = SimpleNamespace(
        stdout = stream, stdin = Writer(), returncode = 0, wait = AsyncMock(return_value = 0)
    )
    reader = asyncio.create_task(runtime._read_responses())
    await runtime.watch_summaries()
    await runtime.watch_summaries()
    assert sent == ["summaries"]
    queue = runtime.summaries.watch()
    feed({"subscription": "summaries", "event": {"type": "summary_closed", "conversation_id": "a"}})
    stream.feed_eof()
    await reader
    await runtime._shutdown_task
    items = drain(queue)
    assert items[:2] == [
        {"type": "reset", "summaries": [summary("a", running = True)]},
        {"type": "summary_closed", "conversation_id": "a"},
    ]
    assert isinstance(items[2], CodingRuntimeError) and items[2].code == "disconnected"
    assert drain(runtime.summaries.watch()) == [{"type": "reset", "summaries": []}]


@pytest.mark.asyncio
async def test_the_chat_list_stream_relays_the_board_as_view_events(coding_app):
    app, headers = coding_app
    subscribed = []

    class Runtime(RuntimeDouble):
        summaries = SummaryBoard()

        async def watch_summaries(self):
            subscribed.append(True)

    runtime = app.state.coding_runtime = Runtime()
    runtime.summaries.apply({"type": "summary", "summary": summary("a", running = True)})

    async def close_once_watched():
        while not runtime.summaries._watchers:
            await asyncio.sleep(0.01)
        runtime.summaries.apply({"type": "summary_closed", "conversation_id": "a"})
        runtime.summaries.end(CodingRuntimeError("disconnected", "Coding stopped unexpectedly."))

    closing = asyncio.create_task(close_once_watched())
    async with httpx.AsyncClient(
        transport = httpx.ASGITransport(app = app), base_url = "http://test", headers = headers
    ) as client:
        response = await client.get("/api/coding/summaries")
    await closing
    assert response.status_code == 200
    assert response.headers["content-type"].startswith("text/event-stream")
    frames = [line for line in response.text.splitlines() if line.startswith(("event:", "data:"))]
    assert subscribed == [True]
    assert frames == [
        "event: view",
        "data: "
        + json.dumps(
            {"event": {"type": "reset", "summaries": [summary("a", running = True)]}},
            separators = (",", ":"),
        ),
        "event: view",
        'data: {"event":{"type":"summary_closed","conversation_id":"a"}}',
        "event: disconnected",
        'data: {"message": "Coding stopped unexpectedly.", "code": "disconnected"}',
    ]


@pytest.mark.asyncio
async def test_a_stopped_coding_runtime_refuses_the_stream_plainly(coding_app):
    app, headers = coding_app

    class Runtime(RuntimeDouble):
        async def watch_summaries(self):
            raise CodingRuntimeError("disconnected", "Coding stopped unexpectedly.")

    app.state.coding_runtime = Runtime()
    async with httpx.AsyncClient(
        transport = httpx.ASGITransport(app = app), base_url = "http://test", headers = headers
    ) as client:
        response = await client.get("/api/coding/summaries")
    assert (
        response.status_code == 503 and response.json()["detail"] == "Coding stopped unexpectedly."
    )

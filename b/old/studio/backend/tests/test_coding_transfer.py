# SPDX-License-Identifier: AGPL-3.0-only
"""Lossless Studio transfer boundaries. No native execution or hosted model calls."""

from __future__ import annotations

import asyncio
import json
import struct
import tempfile
import time
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock

import httpx
import pytest

from fastapi import FastAPI
from auth import storage
from auth.authentication import create_access_token
from core.coding_runtime import CodingRuntime, ViewQueue
from routes.coding import router


@pytest.fixture
def coding_app(monkeypatch, tmp_path):
    monkeypatch.setattr(storage, "DB_PATH", tmp_path / "auth" / "auth.db")
    storage.create_initial_user(
        "unsloth", "isolated-test-password", "isolated-signing-secret-long-enough"
    )
    app = FastAPI()
    app.include_router(router, prefix = "/api/coding")
    return app, {
        "Authorization": "Bearer " + create_access_token("unsloth"),
        "X-Mimir-Runtime-Generation": "1",
    }


@pytest.mark.asyncio
async def test_unsubscribe_drains_payloads_held_by_the_response_before_forgetting_accounting():
    runtime = CodingRuntime()
    queue = ViewQueue()
    queue.offer({"event": {"type": "fragment", "data": "漢🙂" * 10000}}, 70000)
    runtime._subscriptions["retained"] = queue
    runtime.command = AsyncMock(return_value = {})
    await runtime.unsubscribe("retained")
    assert queue.bytes == 0
    assert queue.empty()
    assert not runtime._subscriptions
    runtime.command.assert_awaited_once_with("close_view", {"subscription": "retained"})


@pytest.mark.asyncio
async def test_public_entry_forwards_exact_cut_and_generation(coding_app):
    app, headers = coding_app
    cut = {"journal": {"child": "agent-exact"}, "leaf": "entry-9"}
    result = [{"id": "entry-4:text", "entry_id": "entry-4", "kind": "assistant", "text": "漢🙂"}]
    content = tempfile.TemporaryFile(mode = "w+b")
    content.write(json.dumps(result, ensure_ascii = False).encode())
    content.seek(0)
    runtime = CodingRuntime()
    runtime.public_entry = AsyncMock(return_value = content)
    app.state.coding_runtime = runtime
    async with httpx.AsyncClient(
        transport = httpx.ASGITransport(app = app), base_url = "http://test", headers = headers
    ) as client:
        response = await client.post(
            "/api/coding/conversations/saved/public-entry",
            json = {
                "cut": cut,
                "entry_id": "entry-4",
            },
        )
    assert response.status_code == 200
    assert response.json() == result
    runtime.public_entry.assert_awaited_once_with(
        "saved", cut = cut, entry_id = "entry-4", expected_generation = 1
    )
    assert content.closed


@pytest.mark.asyncio
async def test_public_entry_auth_and_strict_validation_precede_runtime_start(coding_app):
    app, headers = coding_app
    body = {"cut": {"journal": "root", "leaf": "saved"}, "entry_id": "saved"}
    async with httpx.AsyncClient(
        transport = httpx.ASGITransport(app = app), base_url = "http://test"
    ) as client:
        response = await client.post("/api/coding/conversations/saved/public-entry", json = body)
        assert response.status_code in (401, 403)
        for patch in [
            {"offset": -1},
            {"offset": True},
            {"offset": 1.5},
            {"offset": 9007199254740992},
            {"entry_id": ""},
            {"max_bytes": 1023},
            {"max_bytes": 262145},
            {"max_bytes": True},
            {"path": "/not-an-entry"},
            {"cut": {"journal": "root", "leaf": "saved", "extra": 1}},
        ]:
            response = await client.post(
                "/api/coding/conversations/saved/public-entry",
                headers = headers,
                json = {**body, **patch},
            )
            assert response.status_code == 422
        response = await client.post(
            "/api/coding/conversations/saved/public-entry",
            headers = {"Authorization": headers["Authorization"]},
            json = body,
        )
        assert response.status_code == 422
    assert not hasattr(app.state, "coding_runtime")


@pytest.mark.asyncio
async def test_public_entry_generation_refusal_preserves_reopen_header(coding_app):
    from core.coding_runtime import CodingRuntimeError

    app, headers = coding_app
    runtime = CodingRuntime()
    runtime.public_entry = AsyncMock(
        side_effect = CodingRuntimeError(
            "runtime_changed", "Deliberately reopen", requires_reopen = True
        )
    )
    app.state.coding_runtime = runtime
    async with httpx.AsyncClient(
        transport = httpx.ASGITransport(app = app), base_url = "http://test", headers = headers
    ) as client:
        response = await client.post(
            "/api/coding/conversations/saved/public-entry",
            json = {
                "cut": {"journal": "root", "leaf": "saved"},
                "entry_id": "saved",
            },
        )
    assert response.status_code == 409
    assert response.headers["X-Mimir-Requires-Reopen"] == "true"


@pytest.mark.asyncio
async def test_four_thousand_deltas_and_cancel_reply_share_reader_without_loss(
    coding_app, monkeypatch
):
    app, headers = coding_app
    source = asyncio.StreamReader()
    writes = []
    frames = [
        {
            "subscription": "burst",
            "position": n + 2,
            "event": {
                "type": "text_delta",
                "row": {"id": "text", "entry_id": None, "request_id": "r", "kind": "assistant"},
                "offset": n * 7,
                "delta": "漢🙂",
            },
        }
        for n in range(4000)
    ]
    fragments = [
        {
            "subscription": "burst",
            "position": 4002,
            "event": {
                "type": "fragment",
                "part": part,
                "last": part == 1,
                "data": data,
            },
        }
        for part, data in enumerate(['{"type":"activity",', '"rows":[]}'])
    ]
    terminal = {"subscription": "burst", "event": {"type": "closed"}}

    def feed(value):
        data = json.dumps(value, ensure_ascii = False).encode()
        source.feed_data(struct.pack(">I", len(data)) + data)

    class Writer:
        def write(self, data):
            value = json.loads(data[4:])
            writes.append(value)
            if value["method"] == "view":
                feed(
                    {
                        "id": value["id"],
                        "result": {
                            "subscription": "burst",
                            "position": 1,
                            "event": {"type": "start"},
                        },
                    }
                )
                for frame in frames + fragments:
                    feed(frame)
            else:
                feed({"id": value["id"], "result": {"cancel_requested": True}})

        async def drain(self):
            pass

    runtime = CodingRuntime()
    runtime._generation = 1
    runtime.process = SimpleNamespace(stdin = Writer(), stdout = source, returncode = 0)
    runtime._reader = asyncio.create_task(runtime._read_responses())
    app.state.coding_runtime = runtime
    try:
        subscription, queue = await asyncio.wait_for(
            runtime.subscribe("saved", expected_generation = 1), 5
        )
        cancel = await asyncio.wait_for(
            runtime.command(
                "cancel", {"conversation_id": "saved", "request_id": "r"}, expected_generation = 1
            ),
            5,
        )
        assert cancel == {"cancel_requested": True}
        assert queue.qsize() == 4003
        assert [queue.get_nowait() for _ in range(queue.qsize())] == [
            {"subscription": "burst", "position": 1, "event": {"type": "start"}},
            *frames,
            *fragments,
        ]
        assert queue.bytes == 0
        for frame in fragments + [terminal]:
            queue.offer(frame, len(json.dumps(frame).encode()))
        monkeypatch.setattr(runtime, "subscribe", AsyncMock(return_value = (subscription, queue)))
        async with httpx.AsyncClient(
            transport = httpx.ASGITransport(app = app), base_url = "http://test", headers = headers
        ) as client:
            response = await client.get("/api/coding/conversations/saved/events")
        values = [
            json.loads(line[6:]) for line in response.text.splitlines() if line.startswith("data: ")
        ]
        assert values == [
            {**frame, "observation_epoch": runtime.observation_epoch}
            for frame in [
                {
                    "subscription": "burst",
                    "position": 4002,
                    "event": {"type": "activity", "rows": []},
                },
                terminal,
            ]
        ]
        assert queue.bytes == 0 and queue.empty()
        assert [value["method"] for value in writes] == ["view", "cancel", "close_view"]
    finally:
        runtime._reader.cancel()
        await asyncio.gather(runtime._reader, return_exceptions = True)


class _Views:
    """A runtime whose every new view delivers the next list of items."""

    observation_epoch = "epoch"

    def __init__(self, *views):
        self.views = list(views)

    async def configure_local_serving(self, request):
        pass

    async def subscribe(
        self,
        conversation_id,
        *,
        expected_generation = None,
    ):
        queue = asyncio.Queue()
        for item in self.views.pop(0):
            queue.put_nowait(item)
        return "view", queue

    async def unsubscribe(self, subscription):
        pass


def _split_as_harness(
    position,
    event,
    size = 60000,
):
    data = json.dumps(event, separators = (",", ":"))
    return [
        {
            "subscription": "view",
            "position": position,
            "event": {
                "type": "fragment",
                "part": part,
                "last": start + size >= len(data),
                "data": data[start : start + size],
            },
        }
        for part, start in enumerate(range(0, len(data), size))
    ]


async def _browser(app, headers):
    """The whole events a browser rebuilds from one events stream, and why it ended if it was cut."""
    async with httpx.AsyncClient(
        transport = httpx.ASGITransport(app = app), base_url = "http://test", headers = headers
    ) as client:
        response = await client.get("/api/coding/conversations/saved/events")
    events, parts, cut = [], [], None
    for frame in response.text.split("\n\n"):
        kind, _, data = frame.partition("\ndata: ")
        if kind == "event: disconnected":
            cut = json.loads(data)
        elif kind == "event: view":
            assert len(frame) <= 2 * 1024 * 1024, "the browser refuses a larger frame"
            event = json.loads(data)["event"]
            if event["type"] != "fragment":
                events.append(event)
                continue
            parts.append(event["data"])
            if event["last"]:
                events.append(json.loads("".join(parts)))
                parts = []
    assert not parts
    return events, cut


CLOSED = {"subscription": "view", "event": {"type": "closed"}}


def _approval_state(padding):
    started = time.time_ns() // 1_000_000 - 5000
    return {
        "type": "state",
        "state": {
            "user_requests": [
                {
                    "id": "ask",
                    "questions": [],
                    "source": {"kind": "main"},
                    "approval": {
                        "tool": "shell",
                        "cwd": str(Path.home()) + "/project",
                        "reason": "Run it.",
                        "input": {"command": "rm -rf build"},
                    },
                }
            ],
            "usage": {"execution": {"started_at_ms": started, "duration_ms": None}},
            "plan": None,
            "padding": "x" * padding,
        },
    }


@pytest.mark.asyncio
async def test_an_event_the_harness_split_still_carries_studios_additions(coding_app):
    app, headers = coding_app
    app.state.coding_runtime = _Views(
        _split_as_harness(3, _approval_state(3 * 1024 * 1024)) + [CLOSED]
    )
    events, cut = await _browser(app, headers)
    assert cut is None and [event["type"] for event in events] == ["state", "closed"]
    approval = events[0]["state"]["user_requests"][0]["approval"]
    assert approval["policy"] == {
        "effect": "deletes",
        "outside_project": False,
        "always_allow": None,
    }
    assert approval["where"] == "~/project"
    assert events[0]["state"]["usage"]["execution"]["elapsed_ms"] >= 5000


@pytest.mark.asyncio
async def test_a_split_event_cut_by_a_disconnect_is_dropped_and_the_next_view_rebuilds_its_own(
    coding_app,
):
    from core.coding_runtime import CodingRuntimeError

    app, headers = coding_app
    parts = _split_as_harness(3, _approval_state(100_000))
    lost = CodingRuntimeError("disconnected", "Coding stopped unexpectedly.")
    app.state.coding_runtime = _Views([parts[0], lost], [*parts, CLOSED])
    assert await _browser(app, headers) == (
        [],
        {"message": lost.message, "code": "disconnected", "requires_reopen": False},
    )
    events, cut = await _browser(app, headers)
    assert (
        cut is None and events[0]["state"]["user_requests"][0]["approval"]["where"] == "~/project"
    )


@pytest.mark.asyncio
async def test_parts_the_harness_never_sends_end_the_view_instead_of_showing_part_of_an_event(
    coding_app, monkeypatch
):
    from routes import coding

    app, headers = coding_app
    parts = _split_as_harness(3, _approval_state(200_000))
    state = {"subscription": "view", "position": 4, "event": {"type": "state", "state": None}}
    unreadable = {
        "message": "Studio received an update it couldn't read. Reconnect to load the chat again.",
        "code": "protocol",
        "requires_reopen": False,
    }
    for items in (
        [parts[0], parts[2]],
        [parts[0], state],
        [{**parts[0], "position": 9}, *parts[1:]],
        [{**part, "event": {**part["event"], "data": "not json"}} for part in parts],
    ):
        app.state.coding_runtime = _Views([*items, CLOSED])
        assert await _browser(app, headers) == ([], unreadable)
    monkeypatch.setattr(coding, "VIEW_BUFFER_BYTES", 100_000)
    app.state.coding_runtime = _Views([*parts, CLOSED])
    assert await _browser(app, headers) == (
        [],
        unreadable,
    ), "a split event is held only up to a view's backlog"
    app.state.coding_runtime = _Views([parts[0], CLOSED])
    assert await _browser(app, headers) == (
        [{"type": "closed"}],
        None,
    ), "closing discards an unfinished event"

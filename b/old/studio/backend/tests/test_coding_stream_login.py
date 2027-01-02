# SPDX-License-Identifier: AGPL-3.0-only
"""Mounted Code streams share a login check, never the lifetime of a different device."""

import asyncio
import sqlite3
from datetime import datetime, timedelta
from io import BytesIO
from threading import Event

import httpx
import pytest

from auth import storage
from auth.authentication import create_access_token, create_refresh_token, jwt
from core.coding_summaries import SummaryBoard
from routes import auth, coding

from .test_coding import RuntimeDouble, coding_app  # noqa: F401


class Runtime(RuntimeDouble):
    observation_epoch = "epoch"

    def __init__(self):
        self.summaries = SummaryBoard()
        self.views = {}
        self.reading = asyncio.Event()
        self.released = asyncio.Event()

    async def watch_summaries(self):
        pass

    async def subscribe(self, conversation_id, *, expected_generation):
        queue = asyncio.Queue()
        self.views[conversation_id] = queue
        return conversation_id, queue

    async def unsubscribe(self, subscription):
        del self.views[subscription]

    async def public_entry(self, *args, **kwargs):
        self.reading.set()
        try:
            await asyncio.Future()
        finally:
            self.released.set()


def device():
    sid = storage.new_session_id()
    create_refresh_token("unsloth", session_id = sid)
    return {
        "Authorization": "Bearer " + create_access_token("unsloth", session_id = sid),
        "X-Mimir-Runtime-Generation": "1",
    }


async def until(condition):
    async def wait():
        while not condition():
            await asyncio.sleep(0.005)

    await asyncio.wait_for(wait(), 3)


@pytest.mark.asyncio
@pytest.mark.parametrize("revoke", ["logout", "others"])
async def test_device_signout_closes_only_its_idle_streams_and_content(
    coding_app, monkeypatch, revoke
):
    app, _ = coding_app
    app.include_router(auth.router, prefix = "/api/auth")
    runtime = app.state.coding_runtime = Runtime()
    first, second = device(), device()
    monkeypatch.setattr(coding, "_STREAM_LOGIN_INTERVAL", 0.03)
    async with httpx.AsyncClient(
        transport = httpx.ASGITransport(app = app), base_url = "http://test"
    ) as client:
        one = asyncio.create_task(client.get("/api/coding/conversations/a/events", headers = first))
        two = asyncio.create_task(client.get("/api/coding/conversations/b/events", headers = second))
        overview = asyncio.create_task(client.get("/api/coding/summaries", headers = first))
        content = asyncio.create_task(
            client.post(
                "/api/coding/conversations/a/public-entry",
                headers = first,
                json = {"cut": {"journal": "root", "leaf": None}, "entry_id": "entry"},
            )
        )
        try:
            await until(
                lambda: runtime.reading.is_set()
                and len(runtime.views) == 2
                and runtime.summaries._watchers
            )
            logins = list(coding._stream_logins.values())
            assert sorted(len(login.streams) for login in logins) == [1, 3]
            if revoke == "logout":
                result = await client.post("/api/auth/logout", headers = first)
                assert result.status_code == 204
            else:
                result = await client.post("/api/auth/sessions/sign-out-others", headers = second)
                assert result.json() == {"signed_out": 1}
            events, board, entry = await asyncio.wait_for(asyncio.gather(one, overview, content), 3)
            assert events.status_code == board.status_code == 200
            assert entry.status_code == 401 and not entry.content
            assert runtime.released.is_set()
            assert not runtime.summaries._watchers
            assert set(runtime.views) == {"b"} and not two.done()
            assert len(coding._stream_logins) == 1
            runtime.views["b"].put_nowait({"event": {"type": "closed"}})
            assert "closed" in (await asyncio.wait_for(two, 3)).text
            assert not runtime.views and not coding._stream_logins
            assert all(login.task.done() for login in logins)
        finally:
            for task in (one, two, overview, content):
                task.cancel()
            await asyncio.gather(one, two, overview, content, return_exceptions = True)


@pytest.mark.asyncio
async def test_last_stream_retires_its_watcher_during_a_slow_login_read(coding_app, monkeypatch):
    app, _ = coding_app
    runtime = app.state.coding_runtime = Runtime()
    reading, release = Event(), Event()

    def blocked_read(*_):
        reading.set()
        release.wait(5)
        return True

    monkeypatch.setattr(coding, "_STREAM_LOGIN_INTERVAL", 0.01)
    monkeypatch.setattr(coding, "_still_signed_in", blocked_read)
    async with httpx.AsyncClient(
        transport = httpx.ASGITransport(app = app), base_url = "http://test"
    ) as client:
        stream = asyncio.create_task(
            client.get("/api/coding/conversations/a/events", headers = device())
        )
        try:
            await until(reading.is_set)
            (login,) = coding._stream_logins.values()
            runtime.views["a"].put_nowait({"event": {"type": "closed"}})
            assert "closed" in (await asyncio.wait_for(stream, 1)).text
            assert login.task.done() and not coding._stream_logins
        finally:
            release.set()
            stream.cancel()
            await asyncio.gather(stream, return_exceptions = True)


@pytest.mark.asyncio
@pytest.mark.parametrize("end", ["rotation", "unreadable"])
async def test_token_expiry_and_transient_read_failure_preserve_stream_until_revoked(
    coding_app, monkeypatch, end
):
    app, _ = coding_app
    runtime = app.state.coding_runtime = Runtime()
    headers = device()
    monkeypatch.setattr(coding, "_STREAM_LOGIN_INTERVAL", 0.02)
    read = storage.get_user_record
    calls = []
    unreadable = False

    def interrupted(*args):
        calls.append(True)
        if unreadable or len(calls) == 1:
            raise sqlite3.OperationalError("locked")
        return read(*args)

    async with httpx.AsyncClient(
        transport = httpx.ASGITransport(app = app), base_url = "http://test"
    ) as client:
        stream = asyncio.create_task(
            client.get("/api/coding/conversations/a/events", headers = headers)
        )
        try:
            await until(lambda: runtime.views)

            class Later(datetime):
                @classmethod
                def now(cls, tz = None):
                    return super().now(tz) + timedelta(hours = 2)

            # A new request with this token expires, but the existing device
            # stays signed in until its credential generation changes.
            monkeypatch.setattr(jwt.api_jwt, "datetime", Later)
            assert (await client.get("/api/coding/summaries", headers = headers)).status_code == 401
            monkeypatch.setattr(storage, "get_user_record", interrupted)
            await until(lambda: len(calls) >= 3)
            assert not stream.done()
            if end == "rotation":
                storage.update_password(
                    "unsloth", "rotated-test-password", revoke_refresh_tokens = True
                )
            else:
                unreadable = True
            await asyncio.wait_for(stream, 3)
            assert not runtime.views and not coding._stream_logins
        finally:
            stream.cancel()
            await asyncio.gather(stream, return_exceptions = True)


@pytest.mark.asyncio
async def test_revocation_releases_a_file_even_when_the_reader_is_blocked(coding_app, monkeypatch):
    app, _ = coding_app
    headers = device()
    monkeypatch.setattr(coding, "_STREAM_LOGIN_INTERVAL", 0.02)
    blocked = asyncio.Event()
    content = BytesIO(b"private" * 20000)

    class FileRuntime(RuntimeDouble):
        async def public_entry(self, *args, **kwargs):
            return content

        def release_content(self, file):
            file.close()

    app.state.coding_runtime = FileRuntime()

    async def stalled(scope, receive, send):
        async def write(message):
            if message.get("body"):
                blocked.set()
                await asyncio.Future()
            await send(message)

        await app(scope, receive, write)

    async with httpx.AsyncClient(
        transport = httpx.ASGITransport(app = stalled), base_url = "http://test"
    ) as client:
        stream = asyncio.create_task(
            client.post(
                "/api/coding/conversations/a/public-entry",
                headers = headers,
                json = {"cut": {"journal": "root", "leaf": None}, "entry_id": "entry"},
            )
        )
        try:
            await asyncio.wait_for(blocked.wait(), 3)
            sid = storage.list_sessions("unsloth")[0]["session_id"]
            assert storage.revoke_sessions("unsloth", [sid]) == 1
            response = await asyncio.wait_for(stream, 3)
            assert not response.content
            assert content.closed and not coding._stream_logins
        finally:
            stream.cancel()
            await asyncio.gather(stream, return_exceptions = True)

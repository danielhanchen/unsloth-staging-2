# SPDX-License-Identifier: AGPL-3.0-only
"""Background commands: the served address, the list and Stop."""

from __future__ import annotations

import httpx
import pytest

from core.coding_runtime import CodingRuntimeError
from core.coding_terminals import served_url
from .test_coding import RuntimeDouble, coding_app  # noqa: F401


@pytest.mark.parametrize(
    "output,url",
    [
        ("  VITE v6.0.0  ready\n  ➜  Local:   http://localhost:5173/\n", "http://localhost:5173/"),
        ("Local: http://localhost:\x1b[1m5173\x1b[22m/", "http://localhost:5173/"),
        ("Serving HTTP on 0.0.0.0 port 8000 (http://0.0.0.0:8000/) ...", "http://localhost:8000/"),
        ("Listening on 127.0.0.1:8080", "http://127.0.0.1:8080"),
        ("ready at 0.0.0.0:3000.", "http://localhost:3000"),
        ("Docs at https://localhost:8443/docs, ok", "https://localhost:8443/docs"),
        (
            "old http://localhost:3000/\nnew http://localhost:3001/app\n",
            "http://localhost:3001/app",
        ),
        (
            "Network: http://192.168.1.20:5173/\nLocal: http://localhost:5173/\nNetwork: http://10.0.0.2:5173/",
            "http://localhost:5173/",
        ),
    ],
)
def test_the_most_recent_local_address_is_the_served_url(output, url):
    assert served_url(output) == url


@pytest.mark.parametrize(
    "output",
    [
        None,
        "",
        "listening on 5173",
        "Network: http://192.168.1.20:5173/",
        "see https://example.com:443/x",
        "http://localhost.example.com:80/",
        "http://127.0.0.1.nip.io:80",
        "ssh user@localhost:22",
        "http://localhost:99999/",
        "http://localhost:51730000",
    ],
)
def test_no_url_without_a_local_address(output):
    assert served_url(output) is None


def _terminal(
    launch_id,
    status = "running",
    command = "pnpm dev",
):
    return {
        "launch_id": launch_id,
        "session_id": 61775,
        "command": command,
        "cwd": "/project",
        "status": status,
        "exit_code": None if status == "running" else 0,
        "duration_ms": 359,
        "termination_reason": None,
        "unread_output": False,
        "clipped": False,
    }


@pytest.mark.asyncio
async def test_list_adds_each_running_commands_served_url(coding_app):
    app, headers = coding_app
    calls = []
    outputs = {"vite": "Local: http://localhost:5173/\n", "tests": "collected 12 items\n"}

    class Runtime(RuntimeDouble):
        async def command(
            self,
            method,
            params,
            *,
            expected_generation = None,
        ):
            assert expected_generation == 1
            calls.append((method, params))
            if method == "terminals":
                return {
                    "conversation_id": "c",
                    "terminals": [
                        _terminal("vite"),
                        _terminal("tests", command = "pytest -x"),
                        _terminal("gone"),
                        _terminal("old", status = "completed", command = "python -m http.server"),
                    ],
                }
            if params["launch_id"] == "gone":
                raise CodingRuntimeError("not_found", "Unknown launch.")
            return {
                "conversation_id": "c",
                "launch_id": params["launch_id"],
                "output": outputs[params["launch_id"]],
            }

    app.state.coding_runtime = Runtime()
    async with httpx.AsyncClient(
        transport = httpx.ASGITransport(app = app), base_url = "http://test", headers = headers
    ) as client:
        response = await client.get("/api/coding/conversations/c/terminals")
    assert response.status_code == 200 and response.headers["cache-control"] == "no-store"
    body = response.json()
    assert body["conversation_id"] == "c"
    assert [(row["launch_id"], row["url"]) for row in body["terminals"]] == [
        ("vite", "http://localhost:5173/"),
        ("tests", None),
        ("gone", None),
        ("old", None),
    ]
    assert body["terminals"][0] == {**_terminal("vite"), "url": "http://localhost:5173/"}
    assert calls[0] == ("terminals", {"conversation_id": "c"})
    assert sorted(params["launch_id"] for method, params in calls[1:]) == ["gone", "tests", "vite"]
    assert {method for method, _ in calls[1:]} == {"terminal_tail"}


@pytest.mark.asyncio
async def test_an_unreadable_list_is_a_plain_gateway_error(coding_app):
    app, headers = coding_app

    class Runtime(RuntimeDouble):
        async def command(
            self,
            method,
            params,
            *,
            expected_generation = None,
        ):
            return {"conversation_id": "c", "terminals": [{"status": "running"}]}

    app.state.coding_runtime = Runtime()
    async with httpx.AsyncClient(
        transport = httpx.ASGITransport(app = app), base_url = "http://test", headers = headers
    ) as client:
        response = await client.get("/api/coding/conversations/c/terminals")
    assert response.status_code == 502
    assert (
        response.json()["detail"] == "Coding sent a background command list Studio could not read."
    )


@pytest.mark.asyncio
async def test_stop_reaches_exactly_one_launch(coding_app):
    app, headers = coding_app
    calls = []

    class Runtime(RuntimeDouble):
        async def command(
            self,
            method,
            params,
            *,
            expected_generation = None,
        ):
            if expected_generation != 1:
                raise CodingRuntimeError("runtime_changed", "Coding was restarted.")
            calls.append((method, params))
            if params["launch_id"] == "unknown":
                raise CodingRuntimeError("not_found", "Terminal launch was not found.")
            return {"conversation_id": "c", "launch_id": params["launch_id"], "stopped": True}

    app.state.coding_runtime = Runtime()
    base = "/api/coding/conversations/c/terminals"
    async with httpx.AsyncClient(
        transport = httpx.ASGITransport(app = app), base_url = "http://test", headers = headers
    ) as client:
        stop = await client.post(f"{base}/8dc8f5f5/stop")
        assert stop.json() == {"conversation_id": "c", "launch_id": "8dc8f5f5", "stopped": True}
        gone = await client.post(f"{base}/unknown/stop")
        assert (
            gone.status_code == 404 and gone.json()["detail"] == "This command has already ended."
        )
        stale = await client.post(
            f"{base}/8dc8f5f5/stop", headers = {"X-Mimir-Runtime-Generation": "2"}
        )
        assert stale.status_code == 409
        assert (await client.post(f"{base}/{'x' * 129}/stop")).status_code == 422
    assert calls == [
        ("stop_terminal", {"conversation_id": "c", "launch_id": "8dc8f5f5"}),
        ("stop_terminal", {"conversation_id": "c", "launch_id": "unknown"}),
    ]

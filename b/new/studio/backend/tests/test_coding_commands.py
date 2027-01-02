# SPDX-License-Identifier: AGPL-3.0-only
"""Command route validation/access; real native outcomes are covered by browser scenarios."""

from __future__ import annotations

import json

import httpx
import pytest

from core.coding_runtime import CodingRuntimeError
from .test_coding import RuntimeDouble, coding_app  # Reuse the isolated authenticated app fixture.


@pytest.mark.asyncio
async def test_commands_preserve_native_shapes(coding_app):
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
            assert expected_generation == (1 if method == "command" else None)
            calls.append((method, params))
            if method == "commands":
                return {
                    "conversation_id": params["conversation_id"],
                    "commands": [
                        {
                            "name": "project:inspect",
                            "aliases": ["inspect"],
                            "description": "Contributed command",
                            "argument": "path",
                            "availability": "any",
                        }
                    ],
                }
            if params["name"] == "compress":
                raise CodingRuntimeError("busy", "Native session is busy")
            return {
                "conversation_id": params["conversation_id"],
                "outcome": "display",
                "text": "Native transient output",
            }

    app.state.coding_runtime = Runtime()
    async with httpx.AsyncClient(
        transport = httpx.ASGITransport(app = app), base_url = "http://test", headers = headers
    ) as client:
        catalog = await client.get("/api/coding/conversations/exact-id/commands")
        assert catalog.status_code == 200
        assert catalog.json()["commands"][0]["aliases"] == ["inspect"]
        result = await client.post(
            "/api/coding/conversations/exact-id/commands",
            json = {"operation_id": "inspect-op", "name": "inspect", "tail": "a path"},
        )
        assert result.json() == {
            "conversation_id": "exact-id",
            "outcome": "display",
            "text": "Native transient output",
        }
        busy = await client.post(
            "/api/coding/conversations/exact-id/commands",
            json = {"operation_id": "busy-op", "name": "compress"},
        )
        assert busy.status_code == 409 and busy.json()["detail"] == "Native session is busy"
    assert calls == [
        ("commands", {"conversation_id": "exact-id"}),
        (
            "command",
            {
                "conversation_id": "exact-id",
                "operation_id": "inspect-op",
                "name": "inspect",
                "tail": "a path",
            },
        ),
        (
            "command",
            {
                "conversation_id": "exact-id",
                "operation_id": "busy-op",
                "name": "compress",
                "tail": "",
            },
        ),
    ]


@pytest.mark.asyncio
async def test_unsupported_native_command_is_a_client_refusal_not_a_gateway_failure(coding_app):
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
            assert method == "command" and expected_generation == 1
            calls.append(params)
            raise CodingRuntimeError("unsupported_command", "Choose an effective native command.")

    app.state.coding_runtime = Runtime()
    async with httpx.AsyncClient(
        transport = httpx.ASGITransport(app = app), base_url = "http://test", headers = headers
    ) as client:
        response = await client.post(
            "/api/coding/conversations/exact-id/commands",
            json = {"operation_id": "unsupported-op", "name": "unknown"},
        )
    assert response.status_code == 400
    assert response.json()["detail"] == "Choose an effective native command."
    assert response.headers["cache-control"] == "no-store"
    assert calls == [
        {
            "conversation_id": "exact-id",
            "operation_id": "unsupported-op",
            "name": "unknown",
            "tail": "",
        }
    ]


@pytest.mark.asyncio
async def test_an_ambiguous_command_runs_nothing_and_says_which_names_to_use(coding_app):
    app, headers = coding_app
    message = "Command /echo is ambiguous. Use /fixture.commands:echo or /fixture.second:echo."

    class Runtime(RuntimeDouble):
        async def command(
            self,
            method,
            params,
            *,
            expected_generation = None,
        ):
            raise CodingRuntimeError("ambiguous_command", message)

    app.state.coding_runtime = Runtime()
    async with httpx.AsyncClient(
        transport = httpx.ASGITransport(app = app), base_url = "http://test", headers = headers
    ) as client:
        response = await client.post(
            "/api/coding/conversations/exact-id/commands",
            json = {"operation_id": "op", "name": "echo"},
        )
    assert response.status_code == 400, "a refusal before anything ran, not a gateway failure"
    assert response.json()["detail"] == message


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "receipt,status,body",
    [
        (
            {
                "status": "completed",
                "result": {
                    "conversation_id": "c",
                    "operation_id": "op",
                    "outcome": "display",
                    "text": "done",
                    "clipped": False,
                },
            },
            200,
            {
                "conversation_id": "c",
                "operation_id": "op",
                "outcome": "display",
                "text": "done",
                "clipped": False,
            },
        ),
        (
            {
                "status": "failed",
                "error": {"code": "ambiguous_command", "message": "Command /echo is ambiguous."},
            },
            400,
            {"detail": "Command /echo is ambiguous."},
        ),
        (
            {"status": "pending"},
            504,
            {"detail": "This command is still running. Check its result before you run another."},
        ),
    ],
)
async def test_a_repeated_operation_id_reads_its_receipt_and_runs_nothing_again(
    coding_app, receipt, status, body
):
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
            calls.append(method)
            if method == "command":
                raise CodingRuntimeError(
                    "conflict",
                    "Command operation ID was already used. Inspect its receipt; do not replay the command.",
                )
            assert params == {"conversation_id": "c", "operation_id": "op"}
            return {"conversation_id": "c", "operation_id": "op", **receipt}

    app.state.coding_runtime = Runtime()
    async with httpx.AsyncClient(
        transport = httpx.ASGITransport(app = app), base_url = "http://test", headers = headers
    ) as client:
        response = await client.post(
            "/api/coding/conversations/c/commands", json = {"operation_id": "op", "name": "echo"}
        )
    assert (response.status_code, response.json()) == (status, body)
    assert calls == ["command", "command_receipt"]


@pytest.mark.asyncio
async def test_slash_prompt_bypass_and_invalid_commands_never_reach_native_execution(coding_app):
    app, headers = coding_app

    class Runtime(RuntimeDouble):
        async def command(self, *_):
            raise AssertionError("Invalid browser data must not reach the native owner")

    app.state.coding_runtime = Runtime()
    async with httpx.AsyncClient(
        transport = httpx.ASGITransport(app = app), base_url = "http://test", headers = headers
    ) as client:
        for text in ("/unknown", "  /terminal-only", "/compress"):
            response = await client.post(
                "/api/coding/conversations/exact-id/prompts",
                json = {"submission_key": "key", "text": text},
            )
            assert response.status_code == 400 and "command menu" in response.json()["detail"]
        for body in (
            {"name": ""},
            {"name": "/compress"},
            {"name": "two names"},
            {"name": "inspect", "tail": "x" * 16385},
            {"name": "inspect", "api_key": "must-not-pass"},
        ):
            assert (
                await client.post(
                    "/api/coding/conversations/exact-id/commands",
                    json = {"operation_id": "validation-op", **body},
                )
            ).status_code == 422


@pytest.mark.asyncio
async def test_permissions_go_through_the_terminal_plugins_permissions_command(
    coding_app, monkeypatch
):
    app, headers = coding_app
    path = "/api/coding/conversations/exact-id/permissions"
    tails = []
    current = {"terminal": "auto", "edits": "allow", "allow_edits_until_goal_ends": False}

    class Runtime(RuntimeDouble):
        async def command(
            self,
            method,
            params,
            *,
            expected_generation = None,
        ):
            assert method == "command" and params["conversation_id"] == "exact-id"
            assert (
                params["name"] == "studio.sandbox-terminal:permissions"
            ), "by its qualified name only"
            if expected_generation != 1:
                raise CodingRuntimeError("runtime_changed", "Reopen this conversation.")
            tails.append(params["tail"])
            if params["tail"]:
                current.update(json.loads(params["tail"]))
            return {
                "conversation_id": "exact-id",
                "operation_id": params["operation_id"],
                "outcome": "display",
                "text": json.dumps(current),
                "clipped": False,
            }

    changes = [
        {"terminal": "ask"},
        {"edits": "ask"},
        {"allow_edits_until_goal_ends": True},
        {"terminal": "full", "edits": "allow", "allow_edits_until_goal_ends": False},
    ]
    app.state.coding_runtime = Runtime()
    async with httpx.AsyncClient(
        transport = httpx.ASGITransport(app = app), base_url = "http://test", headers = headers
    ) as client:
        read = await client.get(path)
        assert read.json() == {
            "conversation_id": "exact-id",
            "terminal": "auto",
            "edits": "allow",
            "allow_edits_until_goal_ends": False,
        }
        assert read.headers["cache-control"] == "no-store"
        assert (
            await client.get(path, headers = {"X-Mimir-Runtime-Generation": "2"})
        ).status_code == 409
        assert (
            await client.put(
                path, json = {"edits": "ask"}, headers = {"X-Mimir-Runtime-Generation": "2"}
            )
        ).status_code == 409
        for change in changes:
            changed = await client.put(path, json = change)
            assert changed.json() == {"conversation_id": "exact-id", **current}
        assert current == {
            "terminal": "full",
            "edits": "allow",
            "allow_edits_until_goal_ends": False,
        }
        notice = "These permissions could not be saved, so they last only until this conversation is reopened."
        current["notice"] = notice
        told = await client.put(path, json = {"edits": "ask"})
        assert told.json() == {
            "conversation_id": "exact-id",
            **current,
        }, "the plugin's notice reaches the person"
        del current["notice"]
        for invalid in (
            {},
            {"terminal": None},
            {"edits": "ask", "terminal": None},
            {"terminal": "unknown"},
            {"edits": "deny"},
            {"allow_edits_until_goal_ends": "true"},
            {"mode": "ask"},
            {"terminal": "full", "force": True},
        ):
            assert (await client.put(path, json = invalid)).status_code == 422
        from auth import policy, storage

        monkeypatch.delenv("UNSLOTH_STUDIO_ALLOW_API_FULL_ACCESS", raising = False)
        key, _ = storage.create_api_key("unsloth", name = "coding-test")
        denied = await client.put(
            path, json = {"terminal": "full"}, headers = {"Authorization": "Bearer " + key}
        )
        assert denied.status_code == 403 and denied.headers["X-Mimir-Access-Revoked"] == "true"
        monkeypatch.setattr(policy, "full_access_permitted", lambda: False)
        denied = await client.put(path, json = {"terminal": "full", "edits": "ask"})
        assert denied.status_code == 400 and "owner" in denied.json()["detail"]
    assert [json.loads(tail) if tail else None for tail in tails] == [
        None,
        *changes,
        {"edits": "ask"},
    ]


@pytest.mark.asyncio
async def test_without_the_terminal_plugin_permissions_read_as_unknown_and_cannot_change(
    coding_app,
):
    app, headers = coding_app

    class Runtime(RuntimeDouble):
        async def command(
            self,
            method,
            params,
            *,
            expected_generation = None,
        ):
            raise CodingRuntimeError("unsupported_command", "Choose an effective native command.")

    app.state.coding_runtime = Runtime()
    path = "/api/coding/conversations/exact-id/permissions"
    async with httpx.AsyncClient(
        transport = httpx.ASGITransport(app = app), base_url = "http://test", headers = headers
    ) as client:
        read = await client.get(path)
        assert read.json() == {
            "conversation_id": "exact-id",
            "terminal": None,
            "edits": None,
            "allow_edits_until_goal_ends": None,
        }
        change = await client.put(path, json = {"terminal": "ask"})
        assert change.status_code == 409
        assert (
            change.json()["detail"] == "Terminal permissions are unavailable for this conversation."
        )


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "reply",
    [
        {"outcome": "handled"},
        {"outcome": "display", "text": '{"terminal":"auto"}'},
        {
            "outcome": "display",
            "text": '{"terminal":"sometimes","edits":"allow","allow_edits_until_goal_ends":false}',
        },
        {"outcome": "display", "text": "auto"},
        {
            "outcome": "display",
            "text": '{"terminal":"auto","edits":"allow","allow_edits_until_goal_ends":false}',
            "clipped": True,
        },
    ],
)
async def test_an_unreadable_permissions_reply_is_a_plain_gateway_error(coding_app, reply):
    app, headers = coding_app

    class Runtime(RuntimeDouble):
        async def command(
            self,
            method,
            params,
            *,
            expected_generation = None,
        ):
            return {"conversation_id": "exact-id", "operation_id": params["operation_id"], **reply}

    app.state.coding_runtime = Runtime()
    async with httpx.AsyncClient(
        transport = httpx.ASGITransport(app = app), base_url = "http://test", headers = headers
    ) as client:
        response = await client.get("/api/coding/conversations/exact-id/permissions")
    assert response.status_code == 502
    assert (
        response.json()["detail"]
        == "The terminal plugin reported permissions Studio could not read."
    )


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "code,status,detail",
    [
        ("closed", 409, "This chat closed before Studio could finish. Try again."),
        ("not_ready", 409, "This chat is not ready yet. Try again in a moment."),
        ("cancelled", 503, "Coding stopped before it could finish. Try again."),
    ],
)
async def test_a_closing_or_unready_chat_and_a_stopped_operation_say_to_try_again(
    coding_app, code, status, detail
):
    app, headers = coding_app

    class Runtime(RuntimeDouble):
        async def command(
            self,
            method,
            params,
            *,
            expected_generation = None,
        ):
            raise CodingRuntimeError(
                code, "Native diagnostic text.", requires_reopen = code == "closed"
            )

    app.state.coding_runtime = Runtime()
    async with httpx.AsyncClient(
        transport = httpx.ASGITransport(app = app), base_url = "http://test", headers = headers
    ) as client:
        response = await client.get("/api/coding/conversations/saved/commands")
    assert (response.status_code, response.json()["detail"]) == (status, detail)
    assert (response.headers.get("X-Mimir-Requires-Reopen") == "true") == (code == "closed")

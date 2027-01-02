# SPDX-License-Identifier: AGPL-3.0-only
"""The hosted Coding transport keeps native Responses items and owns no OAuth credentials."""

import asyncio
import json

import httpx
import pytest

from core.inference import openai_codex_client as codex


def test_native_stream_keeps_tool_and_reasoning_items_through_oauth_retry(monkeypatch):
    inputs = [
        {"role": "developer", "content": [{"type": "input_text", "text": "Use local tools."}]},
        {"type": "reasoning", "id": "rs_1", "encrypted_content": "opaque", "summary": []},
        {"type": "function_call", "call_id": "call_1", "name": "read", "arguments": "{}"},
        {"type": "function_call_output", "call_id": "call_1", "output": "Contents"},
    ]
    schema = {"type": "object", "properties": {"if": {"type": "array", "uniqueItems": True}}}
    payload = {
        "model": "test-model",
        "input": inputs,
        "reasoning": {"effort": "high", "summary": "auto"},
        "tools": [{"type": "function", "name": "read", "parameters": schema, "strict": False}],
        "tool_choice": "auto",
        "max_output_tokens": 1024,
        "temperature": 0.8,
        "prompt_cache_key": "run",
    }
    events = (
        b'data: {"type":"response.reasoning_summary_text.delta","delta":"Thinking"}\n\n'
        b'data: {"type":"response.output_item.added","item":{"type":"function_call","name":"read"}}\n\n'
        b'data: {"type":"response.completed"}\n\n'
    )
    sent = []

    async def resolve(
        provider,
        *,
        force_refresh = False,
        expected_access_token = None,
    ):
        assert provider == "sub" and expected_access_token == (
            "first-token" if force_refresh else None
        )
        return ("replacement-token" if force_refresh else "first-token", "acct")

    def upstream(request):
        assert str(request.url) == codex.OPENAI_CODEX_RESPONSES_URL
        assert request.headers["chatgpt-account-id"] == "acct"
        body = json.loads(request.content)
        assert body["input"] == inputs and body["reasoning"] == payload["reasoning"]
        assert body["tools"][0]["parameters"]["properties"] == {"if": {"type": "array"}}
        assert body["tool_choice"] == "auto" and body["instructions"]
        assert body["include"] == ["reasoning.encrypted_content"]
        assert body["stream"] and not body["store"]
        assert "temperature" not in body and "max_output_tokens" not in body
        assert body["prompt_cache_key"] == request.headers["session-id"] != "run"
        sent.append((request.headers["authorization"], body["prompt_cache_key"]))
        if len(sent) == 1:
            return httpx.Response(401, json = {"detail": "unauthorized"})
        return httpx.Response(200, content = events, headers = {"content-type": "text/event-stream"})

    monkeypatch.setattr(codex.codex_auth, "resolve_access", resolve)
    monkeypatch.setattr(
        codex,
        "_create_http_client",
        lambda: httpx.AsyncClient(transport = httpx.MockTransport(upstream)),
    )

    async def run():
        async with codex.open_coding_responses("sub", payload, account_id = "acct") as response:
            assert await response.aread() == events

    asyncio.run(run())
    assert [auth for auth, _ in sent] == ["Bearer first-token", "Bearer replacement-token"]
    assert sent[0][1] == sent[1][1]


@pytest.mark.parametrize("rebind_on_refresh", [False, True])
def test_subscription_rebind_never_sends_to_new_account(monkeypatch, rebind_on_refresh):
    upstream_calls = []

    async def resolve(
        provider,
        *,
        force_refresh = False,
        **_,
    ):
        account = "old" if rebind_on_refresh and not force_refresh else "new"
        return f"{account}-token", account

    def upstream(request):
        upstream_calls.append(request.headers["chatgpt-account-id"])
        return httpx.Response(401, json = {"detail": "unauthorized"})

    monkeypatch.setattr(codex.codex_auth, "resolve_access", resolve)
    monkeypatch.setattr(
        codex,
        "_create_http_client",
        lambda: httpx.AsyncClient(transport = httpx.MockTransport(upstream)),
    )

    async def run():
        with pytest.raises((codex.codex_auth.CodexAuthError, codex.CodexTransportError)):
            async with codex.open_coding_responses(
                "sub", {"model": "m", "input": []}, account_id = "old"
            ):
                pytest.fail("account rebound")

    asyncio.run(run())
    assert upstream_calls == (["old"] if rebind_on_refresh else [])


def test_coding_disconnect_closes_live_response_before_return(monkeypatch):
    from routes.coding_connections import ConnectionResponse
    from utils.account_context import current_account

    async def run():
        reading, released = asyncio.Event(), asyncio.Event()

        class HeldStream(httpx.AsyncByteStream):
            async def __aiter__(self):
                yield b"data: started\n\n"
                reading.set()
                await asyncio.Event().wait()

            async def aclose(self):
                await asyncio.sleep(0)
                released.set()

        async def resolve(_):
            return "token", "acct"

        async def receive():
            await reading.wait()
            return {"type": "http.disconnect"}

        sent = []

        async def send(message):
            sent.append(message)

        upstream = lambda request: httpx.Response(200, stream = HeldStream())
        monkeypatch.setattr(codex.codex_auth, "resolve_access", resolve)
        monkeypatch.setattr(
            codex,
            "_create_http_client",
            lambda: httpx.AsyncClient(transport = httpx.MockTransport(upstream)),
        )
        response = ConnectionResponse(
            codex.open_coding_responses("sub", {}, account_id = "acct"), current_account()
        )
        await asyncio.wait_for(response({"type": "http"}, receive, send), timeout = 2)
        assert any(frame.get("body") == b"data: started\n\n" for frame in sent)
        assert released.is_set()

    asyncio.run(run())


def test_coding_response_failure_does_not_expose_upstream_credentials(monkeypatch):
    from routes.coding_connections import ConnectionResponse
    from utils.account_context import current_account

    async def run():
        async def resolve(_):
            return "private-token", "acct"

        async def receive():
            await asyncio.Event().wait()

        sent = []

        async def send(message):
            sent.append(message)

        upstream = lambda request: httpx.Response(
            400, json = {"error": {"message": "sensitive-upstream-data"}}
        )
        monkeypatch.setattr(codex.codex_auth, "resolve_access", resolve)
        monkeypatch.setattr(
            codex,
            "_create_http_client",
            lambda: httpx.AsyncClient(transport = httpx.MockTransport(upstream)),
        )
        response = ConnectionResponse(
            codex.open_coding_responses("sub", {}, account_id = "acct"), current_account()
        )
        await asyncio.wait_for(response({"type": "http"}, receive, send), timeout = 2)
        assert sent[0]["status"] == 400
        assert "sensitive-upstream-data" not in repr(sent)
        assert "private-token" not in repr(sent)

    asyncio.run(run())

# SPDX-License-Identifier: AGPL-3.0-only
"""Saved Coding transports share the caller's Studio ledger, including across retries."""

import asyncio
import json
from contextlib import asynccontextmanager

import httpx
import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from core import coding_runtime
from core.inference import external_provider, openai_codex_client as codex, usage_cap
from routes import coding_connections
from storage import providers_db
from utils.account_context import run_as

from .test_coding_connections import _create, _login


def _limit(account, cap = 50):
    run_as(
        account,
        usage_cap.change_plan,
        {
            "active": True,
            "separate": True,
            "cloud_cap": cap,
            "local_cap": cap,
        },
    )


def _used(account):
    # Wait for previously queued settlements before reading this account's totals.
    standing = usage_cap._ledger.submit(run_as, account, usage_cap.standing).result()
    return {meter.scope: meter.used for meter in standing.meters}


@pytest.fixture
def caller(accounts, monkeypatch):
    alice = _login(accounts["alice"])
    monkeypatch.setattr(coding_runtime, "connection_account_for", lambda app, token: alice)
    _limit(alice)
    app = FastAPI()
    app.include_router(coding_connections.router)
    with TestClient(app, headers = {"Authorization": "Bearer runtime"}) as client:
        yield client


@pytest.mark.parametrize(
    ("kind", "opt_in", "supported"),
    [
        ("custom", False, False),
        ("custom", True, True),
        ("mistral", False, False),
        ("ollama", False, True),
    ],
)
def test_native_usage_option_respects_provider_support(
    accounts, caller, monkeypatch, kind, opt_in, supported
):
    alice = accounts["alice"]
    _create(alice, "saved", provider_type = kind, request_usage = opt_in)

    def upstream(request):
        body = json.loads(request.content)
        assert ("stream_options" in body) == supported
        if supported:
            assert body["stream_options"] == {"include_usage": True}
            return httpx.Response(
                200, content = b'data: {"usage":{"prompt_tokens":42,"completion_tokens":8}}\n\n'
            )
        return httpx.Response(
            200, content = b'data: {"choices":[{"delta":{"content":"abcdefgh"}}]}\n\n'
        )

    http = httpx.AsyncClient(transport = httpx.MockTransport(upstream))
    monkeypatch.setattr(external_provider, "_client", lambda: http)
    payload = {
        "model": "my-model",
        "stream": True,
        "messages": [],
        "stream_options": {"include_usage": True},
    }
    reply = caller.post("/saved/v1/chat/completions", json = payload)
    assert reply.status_code == 200, reply.text
    assert _used(alice)["cloud"] == (50 if supported else 3)


def test_shared_connection_charges_caller_once_and_refuses_before_next_dispatch(
    accounts, caller, monkeypatch
):
    owner, alice = accounts["unsloth"], accounts["alice"]
    _limit(owner)
    _create(owner, "team", shared = True)
    calls = []
    wire = (
        b'data: {"choices":[{"delta":{"content":"hi"}}]}\n\n'
        b'data: {"usage":{"prompt_tokens":42,"completion_tokens":8}}\n\ndata: [DONE]\n\n'
    )

    def upstream(request):
        calls.append(request)
        if len(calls) == 1:
            return httpx.Response(400, text = "use max_completion_tokens instead of max_tokens")
        return httpx.Response(200, content = wire)

    http = httpx.AsyncClient(transport = httpx.MockTransport(upstream))
    monkeypatch.setattr(external_provider, "_client", lambda: http)
    payload = {"model": "my-model", "stream": True, "messages": [], "max_tokens": 128}
    assert caller.post("/team/v1/chat/completions", json = payload).content == wire
    assert _used(alice) == {"cloud": 50, "local": 0}
    assert _used(owner) == {"cloud": 0, "local": 0}
    blocked = caller.post("/team/v1/chat/completions", json = payload)
    assert blocked.status_code == 429
    assert blocked.json()["error"]["code"] == usage_cap.REACHED
    assert blocked.headers["x-should-retry"] == "false"
    assert len(calls) == 2


def test_local_connection_releases_failed_estimate_and_counts_missing_usage(
    accounts, caller, monkeypatch
):
    owner = _login(accounts["unsloth"])
    monkeypatch.setattr(coding_runtime, "connection_account_for", lambda app, token: owner)
    _limit(owner)
    run_as(
        owner,
        providers_db.create_provider,
        "local",
        "custom",
        "Local",
        "http://127.0.0.1:9999/v1",
        models = ["m"],
    )
    wire = b'data: {"choices":[{"delta":{"content":"abcdefgh"}}]}\n\n'
    responses = iter([httpx.Response(500), httpx.Response(200, content = wire)])
    http = httpx.AsyncClient(transport = httpx.MockTransport(lambda request: next(responses)))
    monkeypatch.setattr(external_provider, "_client", lambda: http)
    payload = {"model": "m", "stream": True, "messages": []}
    refused = caller.post("/local/v1/chat/completions", json = payload)
    assert refused.status_code == 500, refused.text
    assert _used(owner) == {"cloud": 0, "local": 0}
    assert caller.post("/local/v1/chat/completions", json = payload).content == wire
    assert _used(owner) == {"cloud": 0, "local": 3}


@pytest.mark.parametrize(
    ("wire", "charged"),
    [
        (
            b'data: {"type":"response.output_text.delta","delta":"hi"}\n\n'
            b'data: {"type":"response.completed","response":{"usage":{"input_tokens":45,"output_tokens":5}}}\n\n',
            50,
        ),
        (
            b'data: {"type":"response.function_call_arguments.delta","delta":"abcdefgh"}\n\n'
            b'data: {"type":"response.incomplete","response":{}}\n\n',
            8,
        ),
        (b'data: {"type":"response.failed","response":{"error":{"code":"refused"}}}\n\n', 0),
    ],
)
def test_responses_charges_native_usage_or_estimates_deltas(
    accounts, caller, monkeypatch, wire, charged
):
    alice = accounts["alice"]
    _create(alice, "subscription", "openai_codex")
    monkeypatch.setattr(
        "core.coding_connections._codex_selection", lambda row: ("acct", [{"id": "m"}])
    )
    opened = []

    @asynccontextmanager
    async def exchange(*args, **kwargs):
        opened.append(True)
        yield httpx.Response(200, content = wire)

    monkeypatch.setattr(codex, "open_coding_responses", exchange)
    payload = {"model": "m", "input": [{"role": "user", "content": "abcd"}]}
    assert caller.post("/subscription/v1/responses", json = payload).content == wire
    assert _used(alice) == {"cloud": charged, "local": 0}
    if charged == 50:
        assert caller.post("/subscription/v1/responses", json = payload).status_code == 429
    assert len(opened) == 1


@pytest.mark.parametrize("partial", [False, True])
def test_disconnect_settles_only_work_started(accounts, partial):
    alice = accounts["alice"]
    _limit(alice)

    async def run():
        waiting = asyncio.Event()

        class Stream(httpx.AsyncByteStream):
            async def __aiter__(self):
                yield b'data: {"choices":[{"delta":'
                yield b'{"content":"abcdefgh"}}]}\n\n'
                waiting.set()
                await asyncio.Event().wait()

        @asynccontextmanager
        async def exchange():
            if not partial:
                waiting.set()
                await asyncio.Event().wait()
            yield httpx.Response(200, stream = Stream())

        async def disconnect():
            await waiting.wait()
            return {"type": "http.disconnect"}

        async def send(message):
            assert partial

        meter = usage_cap.ModelCall(usage_cap.CLOUD, {"messages": []})
        response = coding_connections.ConnectionResponse(exchange(), alice, meter)
        await asyncio.wait_for(response({}, disconnect, send), timeout = 2)

    asyncio.run(run())
    assert _used(alice) == {"cloud": 3 if partial else 0, "local": 0}


@pytest.mark.parametrize(
    ("hints", "expected"),
    [
        (
            {"Retry-After": "123", "x-should-retry": "False"},
            {"retry-after": "123", "x-should-retry": "false"},
        ),
        (
            {"Retry-After-Ms": "12.5", "x-should-retry": "true"},
            {"retry-after-ms": "12.5", "x-should-retry": "true"},
        ),
        (
            {"Retry-After": "Wed, 21 Oct 2037 07:28:00 GMT"},
            {"retry-after": "Wed, 21 Oct 2037 07:28:00 GMT"},
        ),
        ({"Retry-After": "9" * 100, "retry-after-ms": "NaN", "x-should-retry": "PRIVATE"}, {}),
    ],
)
def test_proxy_only_forwards_validated_retry_hints(accounts, caller, monkeypatch, hints, expected):
    alice = accounts["alice"]
    _create(alice, "saved")
    response = httpx.Response(
        429, text = "PRIVATE", headers = {**hints, "Set-Cookie": "PRIVATE", "X-Id": "PRIVATE"}
    )
    http = httpx.AsyncClient(transport = httpx.MockTransport(lambda request: response))
    monkeypatch.setattr(external_provider, "_client", lambda: http)
    reply = caller.post("/saved/v1/chat/completions", json = {"model": "my-model", "stream": True})
    assert reply.status_code == 429
    assert {k: v for k, v in reply.headers.items() if "retry" in k} == expected
    assert "PRIVATE" not in repr(reply.headers) + reply.text
    assert _used(alice)["cloud"] == 0


@pytest.mark.parametrize("terminal", [True, False])
def test_subscription_quota_retry_hints_exclude_private_metadata(
    accounts, caller, monkeypatch, terminal
):
    alice = accounts["alice"]
    _create(alice, "subscription", "openai_codex")
    monkeypatch.setattr(
        "core.coding_connections._codex_selection", lambda row: ("acct", [{"id": "m"}])
    )

    @asynccontextmanager
    async def exchange(*args, **kwargs):
        raise codex.CodexQuotaError(
            "PRIVATE",
            status = 429,
            metadata = {
                "terminal": terminal,
                "retry_after": "1.5",
                "access_token": "PRIVATE",
            },
        )
        yield

    monkeypatch.setattr(codex, "open_coding_responses", exchange)
    reply = caller.post("/subscription/v1/responses", json = {"model": "m", "input": []})
    assert reply.status_code == 429
    assert reply.headers.get("x-should-retry") == ("false" if terminal else None)
    assert reply.headers["retry-after"] == "1.5"
    assert "PRIVATE" not in repr(reply.headers) + reply.text
    assert _used(alice)["cloud"] == 0

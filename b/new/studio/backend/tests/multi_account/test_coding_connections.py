# SPDX-License-Identifier: AGPL-3.0-only
from dataclasses import replace

import httpx
from fastapi import FastAPI
from fastapi.testclient import TestClient

from auth import storage
from core import coding_runtime
from core.coding_connections import provider_snapshot
from core.inference import external_provider
from routes import coding_connections
from storage import credential_secrets, providers_db
from utils.account_context import as_api_caller, current_account, run_as


def _create(
    account,
    provider_id,
    provider_type = "custom",
    **options,
):
    run_as(
        account,
        providers_db.create_provider,
        provider_id,
        provider_type,
        provider_id,
        "https://8.8.8.8/v1",
        models = ["my-model"],
        **options,
    )


def _login(account):
    record = storage.get_user_record(account.username)
    return replace(account, credential_gen = storage.credential_generation(record["jwt_secret"]))


def test_snapshot_uses_saved_connection_visibility_and_hides_credentials(accounts):
    owner, alice, bob = (accounts[name] for name in ("unsloth", "alice", "bob"))
    _create(owner, "owner-private")
    _create(owner, "team", shared = True)
    _create(alice, "my-gateway")
    _create(alice, "another-gateway")
    _create(alice, "codex", "openai_codex")
    _create(alice, "anthropic", "anthropic")
    _create(alice, "responses-only", api_type = "responses")
    _create(alice, "disabled")
    run_as(alice, providers_db.update_provider, "disabled", is_enabled = False)
    run_as(alice, credential_secrets.save_provider_api_key, "my-gateway", "provider-secret")

    def snapshot(account):
        return run_as(account, provider_snapshot, "http://127.0.0.1:8902", "session-bearer")

    rows = snapshot(alice)
    assert {row["name"] for row in rows} == {"team", "my-gateway", "another-gateway"}
    assert len({row["id"] for row in rows}) == 3
    assert all(row["models"][0]["id"] == "my-model" for row in rows)
    assert all(
        row["base_url"].startswith("http://127.0.0.1:8902/api/coding/connections/") for row in rows
    )
    assert "provider-secret" not in repr(rows) and "8.8.8.8" not in repr(rows)
    assert {row["name"] for row in snapshot(bob)} == {"team"}
    assert snapshot(as_api_caller(alice)) == []


def test_the_agent_can_list_the_models_of_its_own_connections(accounts, monkeypatch):
    alice = _login(accounts["alice"])
    _create(alice, "gateway", context_windows = {"my-model": 32768})
    _create(accounts["bob"], "private")
    monkeypatch.setattr(
        coding_runtime,
        "connection_account_for",
        lambda app, token: alice if token == "session" else None,
    )
    app = FastAPI()
    app.include_router(coding_connections.router)
    with TestClient(app) as client:

        def listed(connection, token = "session"):
            return client.get(
                f"/{connection}/v1/models", headers = {"Authorization": f"Bearer {token}"}
            )

        assert listed("gateway").json()["data"] == [
            {"id": "my-model", "context_length": 32768, "max_output_tokens": None}
        ]
        assert listed("private").status_code == 404
        assert listed("gateway", "stale").status_code == 403


def test_peer_only_tools_hide_the_connection_and_block_a_previous_coding_selection(
    accounts, monkeypatch
):
    alice = _login(accounts["alice"])
    _create(alice, "peer", "unsloth_studio")
    _create(alice, "custom", remote_tools_only = True)

    def available():
        return {
            row["name"]
            for row in run_as(alice, provider_snapshot, "http://127.0.0.1:8902", "session")
        }

    assert available() == {"peer", "custom"}
    run_as(alice, providers_db.update_provider, "peer", remote_tools_only = True)
    assert available() == {"custom"}

    # An open conversation can still hold the old model catalog.
    monkeypatch.setattr(coding_runtime, "connection_account_for", lambda app, token: alice)
    app = FastAPI()
    app.include_router(coding_connections.router)
    with TestClient(app) as client:
        response = client.post(
            "/peer/v1/chat/completions",
            headers = {"Authorization": "Bearer session"},
            json = {
                "model": "my-model",
                "stream": True,
                "messages": [{"role": "user", "content": "hello"}],
            },
        )
    assert response.status_code == 404


def test_coding_reports_catalog_limits_only_for_the_matching_endpoint(accounts, monkeypatch):
    from core.inference.providers import get_provider_info
    from routes import providers

    catalog = {
        "context": 65536,
        "input_tokens": 64000,
        "output_tokens": 4096,
        "input": ["text", "image"],
        "reasoning": True,
        "efforts": ["high"],
        "tool_call": True,
    }
    monkeypatch.setattr(
        providers, "_model_catalog_cache", {"providers": {"openrouter": {"model": catalog}}}
    )
    account = accounts["alice"]
    for name, url, cap in [
        ("hosted", get_provider_info("openrouter")["base_url"], 8192),
        ("proxy", "https://elsewhere.example/v1", 2048),
    ]:
        run_as(
            account,
            providers_db.create_provider,
            name,
            "openrouter",
            name,
            url,
            models = ["model"],
            max_output_tokens = cap,
        )
    models = {
        row["name"]: row["models"][0]
        for row in run_as(account, provider_snapshot, "http://127.0.0.1:8902", "token")
    }
    assert models["hosted"] == {
        "id": "model",
        "name": "model",
        "context_length": 65536,
        "max_output_tokens": 4096,
        "supports_vision": True,
        "supports_tools": True,
    }
    assert models["proxy"] == {
        "id": "model",
        "name": "model",
        "context_length": None,
        "max_output_tokens": 2048,
        "supports_vision": False,
    }


def test_proxy_streams_with_current_saved_credential_and_rechecks_access(accounts, monkeypatch):
    owner, alice = (_login(accounts[name]) for name in ("unsloth", "alice"))
    _create(owner, "private")
    _create(
        owner,
        "team",
        shared = True,
        extra_headers = {"X-Project": "studio"},
        first_token_timeout_minutes = 86,
    )
    run_as(owner, credential_secrets.save_provider_api_key, "team", "old-key")
    identities = {
        "interactive": alice,
        "stale": replace(alice, credential_gen = "revoked"),
        "api-key": as_api_caller(alice),
    }
    monkeypatch.setattr(
        coding_runtime,
        "connection_account_for",
        lambda app, token: identities.get(token),
        raising = False,
    )
    received = []
    body = {
        "model": "my-model",
        "messages": [{"role": "user", "content": "hello"}],
        "stream": True,
        "tools": [{"type": "function", "function": {"name": "read"}}],
    }
    wire = b'data: {"choices":[{"delta":{"tool_calls":[{"index":0}]}}]}\n\ndata: [DONE]\n\n'

    def upstream(request):
        import json

        received.append((current_account().account_id, request.headers["authorization"]))
        assert request.url == "https://8.8.8.8/v1/chat/completions"
        assert request.headers["x-project"] == "studio"
        assert request.extensions["timeout"]["read"] == 86 * 60
        assert json.loads(request.content) == body
        return httpx.Response(200, content = wire, headers = {"Content-Type": "text/event-stream"})

    http = httpx.AsyncClient(transport = httpx.MockTransport(upstream))
    monkeypatch.setattr(external_provider, "_client", lambda: http)
    app = FastAPI()
    app.include_router(coding_connections.router)
    with TestClient(app) as client:

        def send(
            connection = "team",
            token = "interactive",
            payload = body,
        ):
            return client.post(
                f"/{connection}/v1/chat/completions",
                json = payload,
                headers = {"Authorization": f"Bearer {token}"},
            )

        assert send("private").status_code == 404
        assert send(token = "unknown").status_code == 403
        assert send(token = "stale").status_code == 403
        assert send(token = "api-key").status_code == 403
        assert send(payload = {**body, "model": "disabled-model"}).status_code == 404
        assert send().content == wire
        run_as(owner, credential_secrets.save_provider_api_key, "team", "new-key")
        assert send().content == wire
        run_as(owner, providers_db.update_provider, "team", is_enabled = False)
        assert send().status_code == 404
        run_as(owner, providers_db.delete_provider, "team")
        assert send().status_code == 404
        assert received == [
            (alice.account_id, "Bearer old-key"),
            (alice.account_id, "Bearer new-key"),
        ]


def test_new_chat_saved_gateway_is_immediately_selectable_and_respects_output_limit(
    accounts, monkeypatch
):
    from routes import providers
    from .factories_providers import _encrypt_api_key
    from .support import bearer

    owner = _login(accounts["unsloth"])
    app = FastAPI()
    app.include_router(providers.router, prefix = "/api/providers")
    app.include_router(coding_connections.router, prefix = "/api/coding/connections")
    monkeypatch.setattr(
        coding_runtime,
        "connection_account_for",
        lambda app, token: owner if token == "runtime-only" else None,
        raising = False,
    )

    def upstream(request):
        import json

        assert request.headers["Authorization"] == "Bearer from-new-chat"
        assert json.loads(request.content)["max_tokens"] == 128
        return httpx.Response(200, text = "data: [DONE]\n\n")

    http = httpx.AsyncClient(transport = httpx.MockTransport(upstream))
    monkeypatch.setattr(external_provider, "_client", lambda: http)
    with TestClient(app) as client:
        for kind in ("custom", "openai"):
            response = client.post(
                "/api/providers/",
                headers = bearer("unsloth"),
                json = {
                    "provider_type": kind,
                    "display_name": "Gateway " + kind,
                    "api_type": "chat_completions",
                    "base_url": "http://127.0.0.1:9999/v1",
                    "models": ["my-model"],
                    "max_output_tokens": 128,
                    "encrypted_api_key": _encrypt_api_key("from-new-chat"),
                },
            )
            assert response.status_code == 201, response.text
            saved_id = response.json()["id"]
            rows = run_as(owner, provider_snapshot, "http://127.0.0.1:8902", "runtime-only")
            selected = next(row for row in rows if row["id"] == f"studio-connection-{saved_id}")
            assert selected["models"][0]["max_output_tokens"] == 128
            assert selected["name"] == "Gateway " + kind
            reply = client.post(
                f"/api/coding/connections/{saved_id}/v1/chat/completions",
                headers = {"Authorization": "Bearer runtime-only"},
                json = {"model": "my-model", "messages": [], "stream": True, "max_tokens": 256},
            )
            assert reply.status_code == 200, reply.text
            assert reply.text == "data: [DONE]\n\n"


def test_disconnect_stops_a_waiting_upstream_before_any_headers(accounts):
    import asyncio
    from contextlib import asynccontextmanager

    async def check():
        connected = asyncio.Event()
        closed = asyncio.Event()

        @asynccontextmanager
        async def exchange():
            try:
                connected.set()
                await asyncio.Event().wait()
                yield
            finally:
                closed.set()

        async def disconnect():
            await connected.wait()
            return {"type": "http.disconnect"}

        async def unused(_):
            raise AssertionError("Upstream never sent headers")

        response = coding_connections.ConnectionResponse(exchange(), accounts["alice"])
        await asyncio.wait_for(response({}, disconnect, unused), timeout = 2)
        assert closed.is_set()

    asyncio.run(check())


def test_managed_account_changes_leave_owner_work_alone(accounts):
    from routes import accounts as account_routes
    from state import active_generations
    from .support import bearer

    app = FastAPI()
    app.include_router(account_routes.router, prefix = "/accounts")
    owner = run_as(_login(accounts["unsloth"]), coding_runtime.runtime_for, app)
    epoch = owner.observation_epoch
    with TestClient(app) as client:
        headers = bearer("unsloth")
        alice = accounts["alice"]
        url = f"/accounts/{alice.account_id}"
        for enabled in (False, True):
            response = client.patch(url, headers = headers, json = {"is_active": enabled})
            assert response.status_code == 200, response.text
            assert active_generations.fenced(alice.account_id) is not enabled
            assert app.state.coding_runtime is owner and not owner._closing
        assert client.delete(url, headers = headers).status_code == 204
        assert app.state.coding_runtime is owner and not owner._closing
        assert owner.observation_epoch == epoch


def test_chatgpt_settings_selection_tracks_plan_and_login_without_sharing_oauth(accounts):
    from core.inference import openai_codex_auth as auth

    alice, bob = accounts["alice"], accounts["bob"]
    connection = "subscription"
    run_as(
        alice,
        providers_db.create_provider,
        connection,
        "openai_codex",
        "ChatGPT",
        auth.OPENAI_CODEX_API_BASE,
        models = ["hidden-selected", "retired"],
    )
    selection = {
        "id": "hidden-selected",
        "listed": False,
        "display_name": "Selected",
        "context_length": 96000,
        "vision": True,
        "reasoning_efforts": ["low", "high"],
    }
    bundle = {
        "account_id": "first",
        "refresh_token": "refresh-secret",
        "access_token": "access-secret",
        "expires_at": 9999999999,
        "plan_catalog": {
            "account_id": "first",
            "models": [
                selection,
                {**selection, "id": "unticked", "listed": True},
            ],
        },
    }

    def snapshot(account):
        return run_as(account, provider_snapshot, "http://127.0.0.1:8902", "bridge-bearer")

    run_as(alice, auth.save_oauth_bundle, connection, bundle)
    [provider] = snapshot(alice)
    assert provider["api_format"] == "responses"
    assert provider["models"] == [
        {
            "id": "hidden-selected",
            "name": "Selected",
            "supports_vision": True,
            "context_length": 96000,
            "max_output_tokens": None,
            "reasoning_efforts": ["low", "high"],
            "supports_tools": True,
        }
    ]
    assert "refresh-secret" not in repr(provider) and "access-secret" not in repr(provider)
    assert snapshot(bob) == [] and snapshot(as_api_caller(alice)) == []

    for invalid in ({"account_id": "second"}, {"reauthorization_required": True}):
        run_as(alice, auth.save_oauth_bundle, connection, {**bundle, **invalid})
        assert snapshot(alice) == []
    run_as(alice, auth.save_oauth_bundle, connection, bundle)
    run_as(alice, providers_db.update_provider, connection, is_enabled = False)
    assert snapshot(alice) == []
    run_as(alice, providers_db.update_provider, connection, is_enabled = True)
    run_as(alice, auth.delete_oauth_bundle, connection)
    assert snapshot(alice) == []


def test_saved_codex_login_recovers_missing_catalog_and_refuses_unselected_models(
    accounts, monkeypatch
):
    import asyncio
    from unittest.mock import AsyncMock

    import pytest
    from fastapi import HTTPException

    from core.coding_connections import codex_connection_request, refresh_codex_catalogs
    from core.inference import openai_codex_auth as auth, openai_codex_client as codex
    from utils.account_context import arun_as

    account = accounts["alice"]
    connection = "first-login"
    run_as(
        account,
        providers_db.create_provider,
        connection,
        "openai_codex",
        "ChatGPT",
        auth.OPENAI_CODEX_API_BASE,
        models = ["mine", "not-on-plan"],
    )
    run_as(
        account,
        auth.save_oauth_bundle,
        connection,
        {
            "account_id": "active-account",
            "access_token": "access",
            "refresh_token": "refresh",
            "expires_at": 9999999999,
        },
    )
    monkeypatch.setattr(
        auth, "resolve_access", AsyncMock(return_value = ("access", "active-account"))
    )

    async def catalog(provider, token, account_id, force):
        assert token == "access" and not force
        await auth.remember_plan_catalog(
            provider,
            account_id,
            [
                {"id": "mine", "vision": True},
                {"id": "not-selected", "vision": True},
            ],
        )

    listing = AsyncMock(side_effect = catalog)
    monkeypatch.setattr(codex, "list_subscription_models", listing)
    for _ in range(2):
        asyncio.run(arun_as(account, refresh_codex_catalogs(force = False)))
    listing.assert_awaited_once()
    for model in ("not-on-plan", "not-selected"):
        with pytest.raises(HTTPException) as denied:
            asyncio.run(arun_as(account, codex_connection_request(connection, {"model": model})))
        assert denied.value.status_code == 404

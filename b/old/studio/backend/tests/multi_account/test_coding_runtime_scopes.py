# SPDX-License-Identifier: AGPL-3.0-only
from dataclasses import replace
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest
from fastapi import FastAPI

from core import coding_connections
from core.coding_runtime import CodingRuntimeError, connection_account_for, runtime_for
from utils.account_context import arun_as, as_api_caller, current_account_id, run_as


@pytest.mark.asyncio
async def test_live_connections_follow_the_account_and_auth_method(accounts, monkeypatch):
    app = FastAPI()
    owner = replace(accounts["unsloth"], credential_gen = "first")
    runtime = run_as(owner, runtime_for, app)
    for other in (accounts["alice"], accounts["bob"], as_api_caller(owner)):
        with pytest.raises(CodingRuntimeError) as denied:
            run_as(other, runtime_for, app)
        assert denied.value.code == "denied"
    assert runtime is run_as(owner, runtime_for, app)
    runtime.process = SimpleNamespace(returncode = None)
    runtime._request = AsyncMock(return_value = {})
    runtime._connection_origin = "http://127.0.0.1:8902"
    monkeypatch.setattr(
        coding_connections,
        "provider_snapshot",
        lambda origin, token: [
            {"name": current_account_id(), "token": token},
        ],
    )
    await arun_as(owner, runtime._sync_connections(0))
    first = runtime._request.call_args.args[1]["providers"][0]
    assert first["name"] == owner.account_id
    assert connection_account_for(app, first["token"]) is owner
    await arun_as(owner, runtime._sync_connections(0))
    assert runtime._request.await_count == 1

    renewed = replace(owner, credential_gen = "reset")
    await arun_as(renewed, runtime._sync_connections(0))
    second = runtime._request.call_args.args[1]["providers"][0]
    assert connection_account_for(app, first["token"]) is None
    assert connection_account_for(app, second["token"]) is renewed
    runtime.process.returncode = 0
    assert connection_account_for(app, second["token"]) is None


@pytest.mark.asyncio
async def test_unconfirmed_sync_is_retried_even_if_connection_was_removed(accounts, monkeypatch):
    account = replace(accounts["unsloth"], credential_gen = "generation")
    runtime = run_as(account, runtime_for, FastAPI())
    snapshots = iter(([{"name": "ephemeral"}], []))
    monkeypatch.setattr(coding_connections, "provider_snapshot", lambda *_: next(snapshots))
    runtime._request = AsyncMock(side_effect = [CodingRuntimeError("uncertain", "Lost ACK"), {}])
    with pytest.raises(CodingRuntimeError, match = "Lost ACK"):
        await arun_as(account, runtime._sync_connections(0))
    await arun_as(account, runtime._sync_connections(0))
    assert runtime._request.call_args.args == ("sync_providers", {"providers": []})


@pytest.mark.asyncio
@pytest.mark.parametrize("supports_responses", [True, False])
async def test_subscription_registration_respects_installed_plugin_format_support(
    accounts, monkeypatch, supports_responses
):
    account = replace(accounts["unsloth"], credential_gen = "first")
    runtime = run_as(account, runtime_for, FastAPI())
    rows = [{"id": "ordinary"}, {"id": "subscription", "api_format": "responses"}]
    monkeypatch.setattr(coding_connections, "provider_snapshot", lambda *_: rows)

    async def handle(method, params, **_kwargs):
        if method == "connection_formats":
            return ["chat_completions", "responses"] if supports_responses else ["chat_completions"]
        assert method == "sync_providers"
        assert params["providers"] == (rows if supports_responses else rows[:1])

    runtime._request = AsyncMock(side_effect = handle)
    await arun_as(account, runtime._sync_connections(0))
    await arun_as(account, runtime._sync_connections(0))
    assert runtime._request.await_count == 2


@pytest.mark.asyncio
@pytest.mark.parametrize("rotation", ["rename", "password"])
async def test_managed_login_changes_cannot_grant_host_runtime_access(accounts, rotation):
    import httpx

    from auth import storage
    from routes.coding import router
    from .support import bearer

    app = FastAPI()
    app.include_router(router, prefix = "/api/coding")
    alice = accounts["alice"]
    path = "/api/coding/runtime/restart"
    body = {"scope": "all_hosted_conversations"}
    previous = bearer("alice")
    async with httpx.AsyncClient(
        transport = httpx.ASGITransport(app = app), base_url = "http://test"
    ) as client:
        assert (await client.post(path, headers = previous, json = body)).status_code == 403
        name = "alice"
        if rotation == "rename":
            name = "renamed"
            storage.rename_account(alice.account_id, name)
        else:
            _, hashed, secret, _ = storage.get_user_and_secret(name)
            assert storage.update_account_password(
                name,
                "new-account-password",
                expect_password_hash = hashed,
                expect_secret = secret,
            )
        assert (await client.post(path, headers = previous, json = body)).status_code == 401
        current = bearer(name)
        assert (await client.post(path, headers = current, json = body)).status_code == 403
        assert (
            await client.get("/api/coding/conversations/saved/overlap", headers = current)
        ).status_code == 403
    assert not hasattr(app.state, "coding_runtime")


@pytest.mark.asyncio
@pytest.mark.parametrize("username", ["unsloth", "alice"])
async def test_device_removal_needs_no_code_lookup_without_an_own_runtime(
    accounts, monkeypatch, username
):
    import httpx

    from auth import storage
    from auth.authentication import create_access_token, create_refresh_token
    from routes import auth

    app = FastAPI()
    app.include_router(auth.router, prefix = "/api/auth")
    if username == "alice":
        app.state.coding_runtime = run_as(accounts["unsloth"], runtime_for, app)
    sid = storage.new_session_id()
    create_refresh_token(username, session_id = sid)
    token = create_access_token(username, session_id = sid)
    queries = []
    monkeypatch.setattr(storage, "list_sessions", lambda subject: queries.append(subject))
    async with httpx.AsyncClient(
        transport = httpx.ASGITransport(app = app), base_url = "http://test"
    ) as client:
        response = await client.delete(
            f"/api/auth/sessions/{sid}", headers = {"Authorization": f"Bearer {token}"}
        )
    assert response.status_code == 204
    assert not queries


@pytest.mark.asyncio
@pytest.mark.parametrize("event", ["logout", "device", "device_busy", "password", "external_reset"])
async def test_owner_login_drains_and_rebinds_only_after_the_last_device_or_rotation(
    accounts, monkeypatch, tmp_path, event
):
    import httpx

    from auth import storage
    from routes import auth, coding
    from ..test_coding_recovery import replacement_frontend
    from ..test_coding_stream_login import device

    app = FastAPI()
    app.include_router(auth.router, prefix = "/api/auth")
    app.include_router(coding.router, prefix = "/api/coding")
    record = storage.get_user_record("unsloth")
    owner = replace(
        accounts["unsloth"], credential_gen = storage.credential_generation(record["jwt_secret"])
    )
    runtime = run_as(owner, runtime_for, app)
    replacement_frontend(tmp_path, runtime)
    monkeypatch.setenv("UNSLOTH_MIMIR_EXECUTABLE", runtime.executable)
    monkeypatch.delenv("UNSLOTH_MIMIR_PLUGINS", raising = False)
    monkeypatch.setenv("UNSLOTH_MIMIR_STUDIO_URL", "http://127.0.0.1:8800")
    path = "/api/coding/runtime/restart"
    body = {"scope": "all_hosted_conversations"}
    first, second = device(), device()
    try:
        async with httpx.AsyncClient(
            transport = httpx.ASGITransport(app = app), base_url = "http://test"
        ) as client:
            response = await client.post(path, headers = first, json = body)
            assert response.status_code == 200, response.text
            original, process = runtime.local_serving, runtime.process
            for other in (accounts["bob"], as_api_caller(owner)):
                with pytest.raises(CodingRuntimeError) as denied:
                    await arun_as(other, runtime.restart())
                assert denied.value.code == "denied"

            assert (await client.post("/api/auth/logout", headers = first)).status_code == 204
            assert (await client.get("/api/coding/runtime", headers = first)).status_code == 401
            assert (await client.get("/api/coding/runtime", headers = second)).status_code == 200
            assert runtime.local_serving is original and process.returncode is None
            assert storage.validate_api_key(original.key) == "unsloth"

            if event == "logout":
                assert (await client.post("/api/auth/logout", headers = second)).status_code == 204
            elif event in ("device", "device_busy"):
                sid = storage.list_sessions("unsloth")[0]["session_id"]
                with monkeypatch.context() as patch:
                    if event == "device_busy":
                        import sqlite3
                        from unittest.mock import Mock
                        patch.setattr(
                            storage, "list_sessions", Mock(side_effect = sqlite3.OperationalError)
                        )
                    assert (
                        await client.delete(f"/api/auth/sessions/{sid}", headers = second)
                    ).status_code == 204
            elif event == "password":
                response = await client.post(
                    "/api/auth/change-password",
                    headers = second,
                    json = {
                        "current_password": "account-password",
                        "new_password": "replaced-owner-password",
                    },
                )
                assert response.status_code == 200, response.text
            else:
                assert storage.update_password(
                    "unsloth", "another-owner-password", revoke_refresh_tokens = True
                )
            assert (await client.get("/api/coding/runtime", headers = second)).status_code == 401
            current = device()
            status = await client.get("/api/coding/runtime", headers = current)
            assert status.status_code == 200, status.text
            assert process.returncode is not None and original.closing
            assert storage.validate_api_key(original.key) is None
            successor = app.state.coding_runtime
            assert successor is not runtime and successor.process is None
            result = await client.post(path, headers = current, json = body)
            assert result.status_code == 200, result.text
            assert successor.local_serving.key != original.key
            assert (
                storage.validate_api_key_account(successor.local_serving.key)[0]["account_id"]
                == owner.account_id
            )
    finally:
        await runtime.close()
        if app.state.coding_runtime:
            await app.state.coding_runtime.close()


@pytest.mark.asyncio
async def test_logout_responds_without_waiting_and_does_not_replace_an_unconfirmed_host(
    accounts, monkeypatch
):
    import asyncio
    import httpx

    from routes import auth, coding
    from ..test_coding_stream_login import device

    app = FastAPI()
    app.include_router(auth.router, prefix = "/api/auth")
    app.include_router(coding.router, prefix = "/api/coding")
    runtime = run_as(accounts["unsloth"], runtime_for, app)
    closing = asyncio.Event()
    release = asyncio.Event()

    async def blocked():
        closing.set()
        await release.wait()
        runtime._cleanup_failed = True

    monkeypatch.setattr(runtime, "_close", blocked)
    async with httpx.AsyncClient(
        transport = httpx.ASGITransport(app = app), base_url = "http://test"
    ) as client:
        try:
            result = await asyncio.wait_for(client.post("/api/auth/logout", headers = device()), 3)
            assert result.status_code == 204
            await asyncio.wait_for(closing.wait(), 3)
            assert runtime._closing
            with pytest.raises(CodingRuntimeError):
                await runtime.start()
            checking = asyncio.create_task(client.get("/api/coding/runtime", headers = device()))
            await asyncio.sleep(0)
            assert not checking.done()
        finally:
            release.set()
        response = await checking
        assert response.status_code == 502
        assert app.state.coding_runtime is runtime

# SPDX-License-Identifier: AGPL-3.0-only
"""What the `unsloth` terminal borrows from Studio, and that it ends with the terminal."""

import asyncio
import json
from pathlib import Path
import stat
import sys

import httpx
import pytest

from auth import storage
from core import coding_attach
from core.coding_runtime import connection_account_for
from .test_coding import coding_app  # Reuse the isolated authenticated app fixture.

SNAPSHOT = [
    {
        "id": "studio-connection-one",
        "name": "Lab",
        "base_url": "http://127.0.0.1:8800/api/coding/connections/one/v1",
        "models": [
            {
                "id": "big",
                "name": "Big",
                "supports_vision": True,
                "context_length": 128000,
                "max_output_tokens": None,
            }
        ],
    },
    {
        "id": "studio-connection-two",
        "name": "Codex",
        "base_url": "http://127.0.0.1:8800/api/coding/connections/two/v1",
        "api_format": "responses",
        "models": [
            {
                "id": "thinker",
                "name": "Thinker",
                "supports_vision": False,
                "context_length": None,
                "max_output_tokens": 4096,
                "reasoning_efforts": ["low", "high"],
            }
        ],
    },
]


@pytest.fixture
def studio(coding_app, monkeypatch):
    app, headers = coding_app

    async def nothing(*, force):
        return None

    monkeypatch.setattr(coding_attach, "refresh_codex_catalogs", nothing)
    monkeypatch.setattr(
        coding_attach,
        "provider_snapshot",
        lambda origin, token: [{**provider, "token": token} for provider in SNAPSHOT],
    )
    monkeypatch.setenv("UNSLOTH_MIMIR_STUDIO_URL", "http://127.0.0.1:8800")
    return app, headers


async def _as_owner(headers, work):
    """Run ``work`` with the account a signed-in request has."""
    from auth.authentication import get_current_credential
    from fastapi import Depends, FastAPI

    app = FastAPI()

    @app.get("/")
    async def run(_ = Depends(get_current_credential)):
        await work()

    async with httpx.AsyncClient(
        transport = httpx.ASGITransport(app = app), base_url = "http://test"
    ) as client:
        assert (await client.get("/", headers = headers)).status_code == 200


@pytest.mark.asyncio
async def test_a_terminal_borrows_studios_models_only_while_it_runs(studio):
    app, headers = studio

    async def work():
        async with coding_attach.attach(app, "http://127.0.0.1:8800") as grant:
            local, config = grant["local_models"], Path(grant["host_config"])
            native = {"Authorization": "Bearer " + local["key"]}
            assert storage.validate_api_key(local["key"]) == "unsloth"
            if sys.platform != "win32":
                assert stat.S_IMODE(config.stat().st_mode) == 0o600
            providers = json.loads(config.read_text())["providers"]
            token = providers["studio-connection-one"]["headers"]["Authorization"].split()[1]
            assert connection_account_for(app, token).username == "unsloth"
            assert connection_account_for(app, "wrong") is None
            assert providers["studio-connection-one"] == {
                "name": "Lab",
                "baseUrl": SNAPSHOT[0]["base_url"],
                "api": "openai-chat-completions",
                "auth": "none",
                "headers": {"Authorization": f"Bearer {token}"},
                "models": {
                    "big": {
                        "name": "Big",
                        "input": ["text", "image"],
                        "limit": {"context": 128000},
                    }
                },
            }
            codex = providers["studio-connection-two"]
            assert codex["api"] == "openai-responses"
            assert codex["models"]["thinker"]["reasoningOptions"] == [
                {"type": "effort", "values": ["low", "high"]}
            ]

            async with httpx.AsyncClient(
                transport = httpx.ASGITransport(app = app), base_url = "http://test"
            ) as client:

                async def inspect(incarnation):
                    body = {"incarnation": incarnation, "operation_id": "op"}
                    url = "/api/coding/local-models/inspect"
                    return (await client.post(url, headers = native, json = body)).status_code

                assert await inspect(local["incarnation"]) == 200
                assert await inspect("another terminal") == 403
                # It lends models, never the browser's projects and conversations.
                refused = await client.get("/api/coding/conversations", headers = native)
                assert refused.status_code == 403
        assert not coding_attach.attachments(app)
        assert not config.exists()
        assert storage.validate_api_key(local["key"]) is None
        assert connection_account_for(app, token) is None

    await _as_owner(headers, work)


@pytest.mark.asyncio
async def test_closing_the_terminal_releases_the_model_it_holds(studio, monkeypatch):
    app, headers = studio
    released = []
    monkeypatch.setattr(
        "core.inference.llama_keepwarm.release_coding_model",
        lambda operation: released.append(operation),
    )

    async def work():
        from core.coding_local_models import LocalOperation

        async def terminal():
            async for _ in coding_attach.attached(app, "http://127.0.0.1:8800"):
                pass

        running = asyncio.create_task(terminal())
        while not coding_attach.attachments(app):
            await asyncio.sleep(0.01)
        (attachment,) = coding_attach.attachments(app)
        attachment.serving.operations["held"] = LocalOperation((), state = "protected")
        running.cancel()
        with pytest.raises(asyncio.CancelledError):
            await running
        assert released == ["held"]
        assert not coding_attach.attachments(app)

    await _as_owner(headers, work)


@pytest.mark.asyncio
async def test_only_the_signed_in_owner_can_attach(studio):
    app, _ = studio
    key, _ = storage.create_api_key("unsloth", name = "mine", access = "full")
    async with httpx.AsyncClient(
        transport = httpx.ASGITransport(app = app), base_url = "http://test"
    ) as client:
        for headers in ({}, {"Authorization": f"Bearer {key}"}):
            answer = await client.post("/api/coding/attach", headers = headers)
            assert answer.status_code in (401, 403)
    assert not coding_attach.attachments(app)

# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0
"""Lend the coding agent of the `unsloth` command what Code uses here, for as long as it runs:
Studio's local models, model connections, MCP servers and skills."""

from __future__ import annotations

import asyncio
from contextlib import asynccontextmanager
from dataclasses import dataclass, field
import json
from pathlib import Path
import secrets
import tempfile
from typing import AsyncIterator
import uuid

import anyio

from core.coding_capabilities import write_catalog
from core.coding_connections import provider_snapshot, refresh_codex_catalogs
from core.coding_local_models import CodingLocalServing
from state import active_generations
from utils.account_context import AccountContext, current_account


@dataclass(eq = False)
class Attachment:
    account: AccountContext
    serving: CodingLocalServing
    connection_token: str = field(default_factory = lambda: secrets.token_urlsafe(32))


def attachments(app) -> list[Attachment]:
    return getattr(app.state, "coding_attachments", [])


def connection_account(app, bearer: str) -> AccountContext | None:
    for attachment in attachments(app):
        if secrets.compare_digest(bearer, attachment.connection_token):
            fenced = active_generations.fenced(attachment.account.account_id)
            return None if fenced else attachment.account
    return None


def _native_providers(snapshot: list[dict]) -> dict:
    """Studio's connections in the format of Mimir's models.json."""

    def model(entry: dict) -> dict:
        limit = {"context": entry["context_length"], "output": entry["max_output_tokens"]}
        efforts = entry.get("reasoning_efforts")
        return {
            "name": entry["name"],
            "input": ["text", "image"] if entry["supports_vision"] else ["text"],
            "limit": {name: value for name, value in limit.items() if value},
            **(
                {"reasoning": True, "reasoningOptions": [{"type": "effort", "values": efforts}]}
                if efforts
                else {}
            ),
        }

    return {
        provider["id"]: {
            "name": provider["name"],
            "baseUrl": provider["base_url"],
            "api": "openai-responses"
            if provider.get("api_format") == "responses"
            else "openai-chat-completions",
            "auth": "none",
            "headers": {"Authorization": f"Bearer {provider['token']}"},
            "models": {entry["id"]: model(entry) for entry in provider["models"]},
        }
        for provider in snapshot
    }


@asynccontextmanager
async def attach(app, origin: str) -> AsyncIterator[dict]:
    from auth.storage import create_api_key, delete_internal_api_key

    account = current_account()
    incarnation = str(uuid.uuid4())
    minting = asyncio.create_task(
        asyncio.to_thread(
            create_api_key,
            account.username,
            "unsloth terminal " + incarnation,
            internal = True,
            expect_gen = account.credential_gen,
        )
    )
    attachment = None
    try:
        key, _ = await asyncio.shield(minting)
        attachment = Attachment(account, CodingLocalServing(incarnation, key, account.username))
        if not hasattr(app.state, "coding_attachments"):
            app.state.coding_attachments = []
        app.state.coding_attachments.append(attachment)
        with tempfile.TemporaryDirectory(prefix = "studio-coding-") as directory:
            config = Path(directory) / "host.json"
            await refresh_codex_catalogs(force = False)
            snapshot = await asyncio.to_thread(
                provider_snapshot, origin, attachment.connection_token
            )
            await asyncio.to_thread(write_catalog, config, _native_providers(snapshot))
            yield {
                "host_config": str(config),
                "local_models": {"origin": origin, "key": key, "incarnation": incarnation},
            }
    finally:
        # A cancelled request still has to give back its key and the models it holds.
        with anyio.CancelScope(shield = True):
            if attachment is not None:
                app.state.coding_attachments.remove(attachment)
                await attachment.serving.close(clean = True)
            _, record = await minting
            await asyncio.to_thread(delete_internal_api_key, record["id"])


async def attached(app, origin: str) -> AsyncIterator[bytes]:
    """What the terminal needs, on one line, then a pulse that ends with the terminal."""
    async with attach(app, origin) as grant:
        yield json.dumps(grant).encode() + b"\n"
        while True:
            await asyncio.sleep(15)
            yield b"\n"

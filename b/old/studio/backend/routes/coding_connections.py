# SPDX-License-Identifier: AGPL-3.0-only
"""Private provider transports between a hosted Mimir process and Studio."""

from __future__ import annotations

import asyncio
import re
from contextlib import asynccontextmanager, nullcontext
from email.utils import format_datetime, parsedate_to_datetime

import anyio
import httpx
from fastapi import APIRouter, HTTPException, Request
from fastapi.responses import JSONResponse, Response, StreamingResponse

from auth import storage
from core.coding_connections import (
    codex_connection_request,
    connection_request,
    provider_snapshot,
)
from core.inference import usage_cap
from core.inference.openai_codex_auth import CodexAuthError
from core.inference.openai_codex_client import CodexQuotaError, CodexTransportError
from utils.account_context import AccountContext, bind_account, reset_account

router = APIRouter(include_in_schema = False)


def _current_login(account: AccountContext) -> bool:
    row = storage.get_user_record(account.username)
    return bool(
        row
        and row["is_active"]
        and not account.via_api_key
        and row["account_id"] == account.account_id
        and row["role"] == account.role
        and storage.credential_generation(row["jwt_secret"]) == account.credential_gen
    )


def _retry_headers(
    delay: str | None,
    millis: str | None = None,
    directive: str | None = None,
) -> dict[str, str]:
    """Only forward bounded delays, HTTP dates and explicit retry decisions."""
    headers = {}
    decision = (directive or "").strip().lower()
    if decision in ("false", "true"):
        headers["x-should-retry"] = decision
    for name, value in (("retry-after", delay), ("retry-after-ms", millis)):
        value = (value or "").strip()
        if re.fullmatch(r"[0-9]{1,10}(?:\.[0-9]{1,9})?", value):
            headers[name] = value
        elif name == "retry-after" and len(value) == 29 and value.endswith(" GMT"):
            try:
                headers[name] = format_datetime(parsedate_to_datetime(value), usegmt = True)
            except (TypeError, ValueError, OverflowError):
                pass
    return headers


class ConnectionResponse(Response):
    def __init__(
        self,
        exchange,
        account: AccountContext,
        meter: usage_cap.ModelCall | None = None,
    ):
        super().__init__()
        self.exchange = exchange
        self.account = account
        self.meter = meter

    @asynccontextmanager
    async def _open(self):
        # One reservation covers the transport's compatibility or OAuth retries.
        async with self.meter or nullcontext():
            accepted = False
            try:
                async with self.exchange as upstream:
                    accepted = upstream.is_success
                    yield upstream
            finally:
                # A refusal or disconnect before headers produced no reply.
                if not accepted and self.meter is not None:
                    self.meter.settle(failed = True)

    async def _stream(self, upstream):
        async for chunk in upstream.aiter_bytes():
            if self.meter is not None:
                self.meter.read_bytes(chunk)
            yield chunk

    async def __call__(self, scope, receive, send):
        async def respond():
            started = False
            try:
                async with self._open() as upstream:
                    if not upstream.is_success:
                        response = JSONResponse(
                            {
                                "error": {
                                    "message": f"Provider returned HTTP {upstream.status_code}."
                                }
                            },
                            status_code = upstream.status_code if upstream.is_error else 502,
                            headers = _retry_headers(
                                upstream.headers.get("retry-after"),
                                upstream.headers.get("retry-after-ms"),
                                upstream.headers.get("x-should-retry"),
                            ),
                        )
                        await response(scope, receive, send)
                        return
                    response = StreamingResponse(
                        self._stream(upstream),
                        media_type = upstream.headers.get("content-type", "text/event-stream"),
                        headers = {"Cache-Control": "no-store", "X-Accel-Buffering": "no"},
                    )
                    started = True
                    await response.stream_response(send)
            except usage_cap.TokenLimitReached as exc:
                await JSONResponse({"error": exc.detail}, status_code = 429, headers = exc.headers)(
                    scope, receive, send
                )
            except (httpx.HTTPError, CodexTransportError, CodexAuthError) as exc:
                if started:
                    raise
                status = (
                    exc.status
                    if isinstance(exc, CodexTransportError)
                    else (401 if isinstance(exc, CodexAuthError) else 502)
                )
                # Upstream errors can carry request details and credential metadata.
                message = {
                    401: "Reconnect the ChatGPT subscription in Studio Settings.",
                    429: "ChatGPT subscription quota is temporarily unavailable.",
                }.get(status, f"Provider request failed (HTTP {status}).")
                headers = None
                if isinstance(exc, CodexQuotaError):
                    headers = _retry_headers(
                        exc.metadata.get("retry_after"),
                        directive = "false" if exc.metadata.get("terminal") else None,
                    )
                await JSONResponse(
                    {"error": {"message": message}}, status_code = status, headers = headers
                )(scope, receive, send)
            finally:
                tasks.cancel_scope.cancel()

        binding = bind_account(self.account)
        try:
            # Also cancel a pending upstream connection if the caller leaves before headers.
            async with anyio.create_task_group() as tasks:
                tasks.start_soon(respond)
                while (await receive())["type"] != "http.disconnect":
                    pass
                tasks.cancel_scope.cancel()
        finally:
            reset_account(binding)


@router.post("/{connection_id}/v1/chat/completions")
async def chat_completions(connection_id: str, request: Request):
    return await _provider_response(connection_id, request, connection_request)


@router.post("/{connection_id}/v1/responses")
async def responses(connection_id: str, request: Request):
    return await _provider_response(connection_id, request, codex_connection_request)


@router.get("/{connection_id}/v1/models")
async def models(connection_id: str, request: Request):
    binding = bind_account(await _session_account(request))
    try:
        snapshot = await asyncio.to_thread(provider_snapshot, "", "")
    finally:
        reset_account(binding)
    for provider in snapshot:
        if provider["id"] == f"studio-connection-{connection_id}":
            fields = ("id", "context_length", "max_output_tokens")
            return {
                "object": "list",
                "data": [{name: model[name] for name in fields} for model in provider["models"]],
            }
    raise HTTPException(404, "This connection is no longer available.")


async def _session_account(request: Request) -> AccountContext:
    from core.coding_runtime import connection_account_for

    scheme, _, bearer = request.headers.get("Authorization", "").partition(" ")
    account = (
        connection_account_for(request.app, bearer)
        if scheme.lower() == "bearer" and bearer
        else None
    )
    if account is None or not await asyncio.to_thread(_current_login, account):
        raise HTTPException(403, "A current Coding session is required.")
    return account


async def _provider_response(connection_id: str, request: Request, resolve):
    account = await _session_account(request)
    try:
        payload = await request.json()
    except ValueError:
        raise HTTPException(400, "Invalid provider request.") from None
    if not isinstance(payload, dict) or not isinstance(payload.get("model"), str):
        raise HTTPException(400, "Supply a model for this connection.")
    binding = bind_account(account)
    try:
        exchange, meter = await resolve(connection_id, payload)
    finally:
        reset_account(binding)
    return ConnectionResponse(exchange, account, meter)

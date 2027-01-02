# SPDX-License-Identifier: AGPL-3.0-only
"""Studio connections exposed to a signed-in account's Coding runtime."""

from __future__ import annotations

import asyncio
from urllib.parse import quote

from fastapi import HTTPException

from core.inference import usage_cap
from core.inference.external_provider import _is_openai_family_cloud
from core.inference.providers import (
    answers_decisions_only,
    external_model_accepts_images,
    get_connectable_provider_info,
    provider_default_models,
    speaks_native_gemini,
)
from hub.services.models import account_access
from routes.provider_credentials import provider_config_guard, resolve_provider_api_key_or_400
from storage import providers_db


def _chat_completion_models(row: dict | None) -> list[str]:
    # Mimir runs tools on the Studio host, including on a resumed conversation.
    if not row or not row["is_enabled"] or providers_db.runs_tools_only_on_peer(row):
        return []
    kind = row["provider_type"]
    info = get_connectable_provider_info(kind)
    api_type = row.get("api_type") or "chat_completions"
    if (
        not info
        or kind == "openai_codex"
        or (kind == "openai" and _is_openai_family_cloud(row["base_url"] or info["base_url"]))
        or api_type != "chat_completions"
        or answers_decisions_only(kind, api_type)
        or not info.get("supports_streaming")
        or not (
            info.get("openai_compatible", True)
            or (kind == "gemini" and not speaks_native_gemini(row["base_url"]))
        )
    ):
        return []
    if row["models"]:
        return row["models"]
    from routes.providers import cached_catalog_models

    return provider_default_models(kind, cached_catalog_models())


async def refresh_codex_catalogs(*, force: bool) -> None:
    """A first sign-in needs plan evidence before a saved selection can cross accounts."""
    from core.inference import openai_codex_auth as auth, openai_codex_client as client

    rows = await asyncio.to_thread(providers_db.list_providers)
    for row in rows:
        if (
            row["provider_type"] != "openai_codex"
            or not row["is_enabled"]
            or not row.get("models")
            or row.get("shared_by_owner")
        ):
            continue
        provider_id = row["id"]
        bundle = await asyncio.to_thread(auth.load_oauth_bundle, provider_id)
        if not bundle or bundle.get("reauthorization_required"):
            continue
        if not force and bundle["account_id"] in (
            (bundle.get("plan_catalog") or {}).get("account_id"),
            bundle.get("catalog_account_id"),
        ):
            continue
        try:
            token, account_id = await auth.resolve_access(provider_id)
            await client.list_subscription_models(provider_id, token, account_id, force = force)
        except (auth.CodexAuthError, client.CodexTransportError):
            # The snapshot still serves other connections and this account's proven selection.
            continue


def _codex_selection(row: dict | None) -> tuple[str | None, list[dict]]:
    from core.inference import openai_codex_auth as auth
    from routes.providers import cached_catalog_model_context, cached_catalog_model_inputs

    if (
        not row
        or row["provider_type"] != "openai_codex"
        or not row["is_enabled"]
        or row.get("shared_by_owner")
        or row["base_url"] != auth.OPENAI_CODEX_API_BASE
    ):
        return None, []
    bundle = auth.load_oauth_bundle(row["id"])
    if not bundle or bundle.get("reauthorization_required"):
        return None, []
    account_id = bundle["account_id"]
    plan = bundle.get("plan_catalog")
    known = None
    if plan and plan["account_id"] == account_id:
        known = {entry["id"]: entry for entry in plan["models"]}
    elif bundle.get("catalog_account_id") != account_id:
        # A new sign-in can retain the previous subscription's selected slugs.
        return None, []

    models = []
    for model in dict.fromkeys(row["models"] or []):
        if known is not None and model not in known:
            continue
        entry = known.get(model, {}) if known is not None else {}
        vision = entry.get("vision")
        context = entry.get("context_length")
        models.append(
            {
                "id": model,
                "name": entry.get("display_name") or model,
                "supports_vision": vision
                if vision is not None
                else "image" in (cached_catalog_model_inputs("openai", model) or ()),
                "context_length": context
                if context and context > 0
                else cached_catalog_model_context("openai", model),
                "reasoning_efforts": entry.get("reasoning_efforts") or [],
                "supports_tools": True,
                "max_output_tokens": None,
            }
        )
    return account_id, models


def _chat_model(row: dict, info: dict, model: str) -> dict:
    from routes.providers import cached_catalog_model_entry

    kind = row["provider_type"]
    # Local servers and gateways can reuse hosted slugs for a different deployment.
    default_url = info["base_url"].rstrip("/")
    hosted = (
        bool(default_url)
        and kind not in {"ollama", "lmstudio", "llama_cpp", "vllm", "custom"}
        and (row["base_url"] or default_url).rstrip("/") == default_url
    )
    namespace = "qwen" if kind == "qwencloud" else kind
    entry = cached_catalog_model_entry(namespace, model) if hosted else {}
    output = min(
        filter(None, (row.get("max_output_tokens"), entry.get("output_tokens"))), default = None
    )
    if isinstance(entry.get("input"), list) and model not in (info.get("model_capabilities") or {}):
        info = {**info, "model_capabilities": {model: {"vision": "image" in entry["input"]}}}
    vision = hosted and external_model_accepts_images(
        kind, info.get("supports_vision", False), model, info
    )
    return {
        "id": model,
        "name": model,
        "supports_vision": vision,
        **(
            {"supports_tools": True}
            if info.get("supports_tool_calling") and entry.get("tool_call") is True
            else {}
        ),
        "context_length": (row.get("context_windows") or {}).get(model) or entry.get("context"),
        "max_output_tokens": min(output, 2**32 - 1) if output else None,
    }


def provider_snapshot(origin: str, token: str) -> list[dict]:
    from utils.account_context import via_api_key_context

    if via_api_key_context():
        return []
    providers = []
    for row in providers_db.list_providers():
        kind = row["provider_type"]
        if kind == "openai_codex":
            _, models = _codex_selection(row)
        else:
            selected = _chat_completion_models(row)
            info = get_connectable_provider_info(kind)
            if not selected or info is None:
                continue
            models = [_chat_model(row, info, model) for model in dict.fromkeys(selected)]
        if not models:
            continue
        providers.append(
            {
                "id": "studio-connection-" + row["id"],
                "name": row["display_name"],
                "base_url": f"{origin}/api/coding/connections/{quote(row['id'], safe = '')}/v1",
                "token": token,
                "models": models,
                **({"api_format": "responses"} if kind == "openai_codex" else {}),
            }
        )
    return providers


async def connection_request(connection_id: str, payload: dict):
    from core.inference.external_provider import ExternalProviderClient

    model = payload["model"]
    initial = await asyncio.to_thread(providers_db.get_provider, connection_id)
    shared = bool(initial and initial.get("shared_by_owner"))

    def resolve():
        row = providers_db.get_provider(connection_id)
        if (
            not row
            or shared != bool(row.get("shared_by_owner"))
            or model not in _chat_completion_models(row)
        ):
            raise HTTPException(404, "This model is no longer available from this connection.")
        account_access.require_connection_model_allowed(row, model)
        api_key = resolve_provider_api_key_or_400(connection_id, None)
        info = get_connectable_provider_info(row["provider_type"])
        if info is None:
            raise HTTPException(404, "Connection provider not found.")
        try:
            client = ExternalProviderClient(
                provider_type = row["provider_type"],
                base_url = row["base_url"] or info["base_url"],
                request_usage = row.get("request_usage", False),
                first_token_timeout_minutes = row.get("first_token_timeout_minutes"),
                api_key = api_key,
                extra_headers = row.get("extra_headers"),
            )
        except ValueError:
            raise HTTPException(
                400, "This connection has an invalid provider configuration."
            ) from None
        client.set_header_context(None, model)
        cap = _chat_model(row, info, model)["max_output_tokens"]
        body = payload
        if cap and (
            row.get("max_output_tokens")
            or "max_tokens" in payload
            or "max_completion_tokens" in payload
        ):
            field = "max_completion_tokens" if "max_completion_tokens" in payload else "max_tokens"
            requested = payload.get(field)
            if requested is not None and (type(requested) is not int or requested <= 0):
                raise HTTPException(400, "The output token limit must be a positive integer.")
            body = {**payload, field: min(requested or cap, cap)}
        return client, body

    async with provider_config_guard(connection_id, shared_by_owner = shared):
        client, body = await asyncio.to_thread(resolve)
    meter = usage_cap.ModelCall(client.token_source(), body) if usage_cap.enabled() else None
    return client.open_chat_completions(body), meter


class _ResponsesCall(usage_cap.ModelCall):
    """Feed native Responses events into the same ledger as Chat Completions."""

    def read(self, event):
        if not isinstance(event, dict):
            return
        kind = event.get("type")
        if kind in ("response.completed", "response.incomplete"):
            super().read(event.get("response"))
        elif kind in ("response.failed", "error"):
            super().read({"error": True})
        elif kind in (
            "response.output_text.delta",
            "response.refusal.delta",
            "response.reasoning_summary_text.delta",
            "response.reasoning_text.delta",
            "response.function_call_arguments.delta",
        ):
            self.hear(event.get("delta"))


async def codex_connection_request(connection_id: str, payload: dict):
    from core.inference.openai_codex_client import open_coding_responses

    def authorize():
        account, models = _codex_selection(providers_db.get_own_provider(connection_id))
        if not account or not any(model["id"] == payload["model"] for model in models):
            raise HTTPException(404, "This model is no longer available from this connection.")
        return account

    async with provider_config_guard(connection_id, shared_by_owner = False):
        account = await asyncio.to_thread(authorize)
    meter = None
    if usage_cap.enabled():
        meter = _ResponsesCall(
            usage_cap.CLOUD, {"messages": payload.get("input"), "tools": payload.get("tools")}
        )
    return open_coding_responses(connection_id, payload, account_id = account), meter

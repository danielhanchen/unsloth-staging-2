# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""Code requires the signed-in installation owner, even on a shared host."""

import sqlite3
from contextlib import closing

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from auth import policy
from routes import coding, coding_connections

from .factories import format_path, initialize_workspaces, snapshot_resource
from .factories_coding import CONVERSATION_ID, FACTORIES, seed_conversation
from .inventory import ROUTES, walk_router
from .seed import SENTINEL
from .support import bearer


@pytest.fixture
def code_client(no_coding_runtime):
    app = FastAPI()
    app.include_router(coding.router, prefix = "/api/coding")
    app.include_router(coding_connections.router, prefix = "/api/coding/connections")
    with TestClient(app) as client:
        yield client


def test_all_code_routes_are_mounted():
    assert {(r.method, r.path) for r in ROUTES if r.module == "routes.coding"} == {
        (method, path) for path, route in walk_router(coding.router) for method in route.methods
    }


def _check_denied(
    client,
    headers,
    root,
    expected = (403,),
    *,
    callbacks_only = False,
):
    # Exercise the actual mount, including routes without an object parameter.
    lease = {"incarnation": "process", "operation_id": "matrix-operation"}
    bodies = {
        "/summary-model": {"target": None},
        "/command-allowlist": {"project": str(root), "command": "git status"},
        "/conversations": {"cwd": str(root)},
        "/projects/reveal": {"path": str(root)},
        "/runtime/restart": {"scope": "all_hosted_conversations"},
        "/models/{model_id}/load": {"load_request_id": "matrix-load"},
        "/local-models/acquire": {
            **lease,
            "conversation_id": CONVERSATION_ID,
            "request_id": "request",
            "model_id": "local-model",
            "api_model": "wire",
        },
        "/local-models/inspect": lease,
        "/local-models/release": lease,
        "/terminal/check": {"mode": "auto", "command": "ls", "cwd": str(root)},
    }
    queries = {
        "/command-allowlist": {"project": str(root), "prefix": "git status"},
        "/projects/browse": {"path": str(root)},
        "/projects/checkouts": {"path": str(root)},
        "/projects/branches": {"path": str(root)},
        "/project/directory": {"project_path": str(root)},
        "/project/search": {"project_path": str(root), "query": "notes"},
        "/project/file": {"project_path": str(root), "path": "notes.txt"},
    }
    for case in ROUTES:
        if case.module not in ("routes.coding", "routes.coding_connections"):
            continue
        provider = case.module == "routes.coding_connections"
        agent_key = provider or case.path == "/terminal/check"
        callback = agent_key or case.path.startswith("/local-models/")
        if callbacks_only and not callback:
            continue
        prefix = "/api/coding/connections" if provider else "/api/coding"
        params = {"conversation_id": CONVERSATION_ID, "model_id": "local-test"}
        body = bodies.get(case.path) if case.method in ("PUT", "POST") else None
        if factory := FACTORIES.get(case.key):
            params.update(factory.extra_params)
            body = factory.body
        response = client.request(
            case.method,
            prefix + format_path(case.path, params),
            headers = {**headers, "X-Mimir-Runtime-Generation": "1"},
            params = queries.get(case.path),
            json = body,
        )
        # These recognize only a live runtime's own capability.
        assert response.status_code in ((403,) if agent_key else expected), (
            case.key,
            response.text,
        )
        assert SENTINEL not in response.text
        if expected == (403,) and not callback:
            assert response.headers["X-Mimir-Access-Revoked"] == "true"
            assert response.headers["Cache-Control"] == "no-store"


def test_missing_credentials_never_reach_code(single_owner_accounts, code_client, tmp_path):
    _check_denied(code_client, {}, tmp_path, expected = (401, 403))


def test_owner_login_is_not_a_private_callback_key(single_owner_accounts, code_client, tmp_path):
    _check_denied(code_client, bearer("unsloth"), tmp_path, callbacks_only = True)


def test_managed_accounts_cannot_use_code(accounts, code_client, tmp_path):
    initialize_workspaces(accounts)
    for account in accounts.values():
        seed_conversation(account)
    before = {name: snapshot_resource(account) for name, account in accounts.items()}
    for username in ("alice", "bob"):
        _check_denied(code_client, bearer(username), tmp_path)
    assert {name: snapshot_resource(account) for name, account in accounts.items()} == before


def _deactivate_alice(isolated_auth):
    with closing(sqlite3.connect(isolated_auth.DB_PATH)) as conn:
        conn.execute("UPDATE auth_user SET is_active=0 WHERE username='alice'")
        conn.commit()
    policy.invalidate_account_cache()
    assert policy.active_account_count() == 1
    assert policy.managed_account_count() == 1


def test_deactivated_account_loses_access_to_all_code_routes(
    single_owner_accounts, isolated_auth, code_client, tmp_path
):
    isolated_auth.create_initial_user("alice", "alice-password", "alice-secret" * 4)
    previous = bearer("alice")
    _deactivate_alice(isolated_auth)
    _check_denied(code_client, previous, tmp_path, expected = (401,))


def test_owner_keeps_project_access_when_accounts_change(
    single_owner_accounts, isolated_auth, monkeypatch, tmp_path
):
    calls = []

    async def command(request, method, params):
        calls.append((coding.current_account().username, method, params["project_path"]))
        return {"entries": []}

    monkeypatch.setattr(coding, "_command", command)
    app = FastAPI()
    app.include_router(coding.router, prefix = "/api/coding")
    with TestClient(app, headers = bearer("unsloth")) as client:

        def browse():
            response = client.get(
                "/api/coding/project/directory", params = {"project_path": str(tmp_path)}
            )
            assert response.status_code == 200 and response.json() == {"entries": []}

        browse()
        isolated_auth.create_initial_user("alice", "alice-password", "alice-secret" * 4)
        browse()
        _deactivate_alice(isolated_auth)
        browse()
    assert calls == [("unsloth", "project_directory", str(tmp_path))] * 3


@pytest.mark.parametrize(
    "username,shared", [("unsloth", False), ("unsloth", True), ("alice", True)]
)
def test_studio_api_keys_never_authorize_code(
    username, shared, isolated_auth, request, code_client, tmp_path
):
    request.getfixturevalue("accounts" if shared else "single_owner_accounts")
    key, _ = isolated_auth.create_api_key(username, name = "full-access", access = "full")
    _check_denied(code_client, {"Authorization": f"Bearer {key}"}, tmp_path)


def test_owner_summary_model_is_private_and_applies_only_to_new_conversations(
    accounts, monkeypatch
):
    seen = []
    model = {"id": "small", "reasoning": {"levels": ["low", "high"]}}

    async def command(request, method, params, **kwargs):
        if method == "catalog":
            return [
                {"id": "remote", "models": [model, {"id": "plain", "reasoning": "unsupported"}]}
            ]
        seen.append((method, params.get("summary_model")))
        return {"info": {"id": params.get("conversation_id", str(len(seen))), "cwd": "/project"}}

    monkeypatch.setattr(coding, "_command", command)
    app = FastAPI()
    app.include_router(coding.router, prefix = "/api/coding")
    url = "/api/coding/summary-model"
    chats = "/api/coding/conversations"
    target = {"provider": "remote", "model": "small", "thinking_effort": "low"}
    owner = bearer("unsloth")
    with TestClient(app) as client:

        def save(value):
            return client.put(url, headers = owner, json = {"target": value})

        for bad in (
            {**target, "provider": "studio-local"},
            {**target, "model": "missing"},
            {**target, "thinking_effort": "medium"},
            {**target, "model": "plain"},
        ):
            assert save(bad).status_code == 422
        assert client.get(url, headers = owner).json() == {"target": None}
        assert save(target).json() == {"target": target}
        assert client.get(url, headers = owner).json() == {"target": target}
        refused = client.get(url, headers = bearer("bob"))
        assert refused.status_code == 403 and "small" not in refused.text
        created = client.post(chats, headers = owner, json = {"cwd": "/project"})
        assert created.status_code == 201
        reopen = f"{chats}/{created.json()['id']}/open"
        assert save(None).json() == {"target": None}
        assert client.post(reopen, headers = owner).status_code == 200
        assert client.post(reopen, headers = bearer("bob")).status_code == 403
        active = client.post(chats, headers = owner, json = {"cwd": "/project"})
        assert active.status_code == 201
        assert save(target).status_code == 200
        assert client.post(f"{chats}/{active.json()['id']}/open", headers = owner).status_code == 200
        assert seen == [("create", target), ("open", target), ("create", None), ("open", None)]

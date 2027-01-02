# SPDX-License-Identifier: AGPL-3.0-only
"""Opening-slice access and transport tests. Native/browser tests cover real owners."""

from __future__ import annotations

import asyncio
import json
import os
import struct
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock

import httpx
import pytest
from fastapi import FastAPI

from auth import storage
from auth.authentication import create_access_token
from core.coding_runtime import CodingRuntime, CodingRuntimeError, MAX_FRAME, runtime_for
from routes.coding import router


class RuntimeDouble:
    """Route-level native double; only the real runtime configures local serving."""

    async def configure_local_serving(self, request):
        pass


@pytest.fixture
def coding_app(monkeypatch, tmp_path):
    monkeypatch.setattr(storage, "DB_PATH", tmp_path / "auth" / "auth.db")
    storage.create_initial_user(
        "unsloth", "isolated-test-password", "isolated-signing-secret-long-enough"
    )
    app = FastAPI()
    app.include_router(router, prefix = "/api/coding")
    return app, {
        "Authorization": "Bearer " + create_access_token("unsloth"),
        "X-Mimir-Runtime-Generation": "1",
    }


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "method,path,body",
    [
        ("GET", "/summary-model", None),
        ("PUT", "/summary-model", {"target": None}),
        ("GET", "/command-allowlist?project=/tmp", None),
        ("POST", "/command-allowlist", {"project": "/tmp", "command": "git status"}),
        ("DELETE", "/command-allowlist?project=/tmp&prefix=git%20status", None),
        ("GET", "/projects/browse", None),
        ("GET", "/catalog?cwd=/", None),
        ("GET", "/catalog", None),
        ("GET", "/model-inventory", None),
        ("GET", "/models/local-test/state", None),
        ("POST", "/models/local-test/load", {"load_request_id": "load-test"}),
        ("POST", "/models/local-test/unload", None),
        ("GET", "/local-models/catalog", None),
        (
            "POST",
            "/local-models/acquire",
            {
                "incarnation": "process",
                "operation_id": "operation",
                "conversation_id": "session",
                "request_id": "request",
                "model_id": "local-model",
                "api_model": "wire",
            },
        ),
        ("POST", "/local-models/inspect", {"incarnation": "process", "operation_id": "operation"}),
        ("POST", "/local-models/release", {"incarnation": "process", "operation_id": "operation"}),
        ("POST", "/terminal/check", {"mode": "auto", "command": "ls", "cwd": "/"}),
        ("GET", "/conversations/known-id/models", None),
        ("POST", "/conversations/known-id/models/refresh", None),
        ("GET", "/conversations", None),
        ("POST", "/conversations", {"cwd": "/"}),
        ("POST", "/conversations/known-id/open", None),
        ("GET", "/conversations/known-id/events", None),
        ("GET", "/conversations/known-id/overlap", None),
        (
            "POST",
            "/conversations/known-id/prompts",
            {"submission_key": "exact-key", "text": "work"},
        ),
        (
            "POST",
            "/conversations/known-id/configuration",
            {"provider": "native-provider", "model": "native-model"},
        ),
        ("POST", "/conversations/known-id/requests/exact-request/withdraw", None),
        ("POST", "/conversations/known-id/requests/exact-request/cancel", None),
        (
            "POST",
            "/conversations/known-id/user-requests/exact-question/answers",
            {
                "subscription": "live-view",
                "answers": [
                    {"question_id": "choice", "selected_options": ["One"], "freeform_text": None}
                ],
            },
        ),
        ("POST", "/conversations/known-id/entries", {"cut": {"journal": "root", "leaf": None}}),
        ("POST", "/conversations/known-id/mode", {"mode": "plan"}),
        ("GET", "/conversations/known-id/permissions", None),
        ("PUT", "/conversations/known-id/permissions", {"terminal": "ask"}),
        (
            "POST",
            "/conversations/known-id/plan-actions",
            {"plan_id": "exact-plan", "revision": "native-revision", "decision": "implement"},
        ),
        (
            "POST",
            "/conversations/known-id/goal",
            {"revision": "native-revision", "action": "pause"},
        ),
        ("GET", "/conversations/known-id/commands", None),
        (
            "POST",
            "/conversations/known-id/commands",
            {"operation_id": "command-op", "name": "compress", "tail": ""},
        ),
        ("GET", "/conversations/known-id/commands/command-op", None),
        ("POST", "/conversations/known-id/commit-message", {"comparison": "task"}),
        ("GET", "/conversations/known-id/children/agent-exact/attempts/1", None),
        (
            "POST",
            "/conversations/known-id/children/agent-exact/attempts/1/messages",
            {"text": "Check the fixture."},
        ),
        ("POST", "/conversations/known-id/children/agent-exact/attempts/1/stop", None),
        ("GET", "/summaries", None),
        ("GET", "/conversations/known-id/terminals", None),
        ("POST", "/conversations/known-id/terminals/launch-exact/stop", None),
    ],
)
async def test_every_surface_requires_existing_studio_auth(coding_app, method, path, body):
    app, _ = coding_app
    async with httpx.AsyncClient(
        transport = httpx.ASGITransport(app = app), base_url = "http://test"
    ) as client:
        for headers in ({}, {"Authorization": "Bearer invalid"}):
            response = await client.request(
                method, "/api/coding" + path, json = body, headers = headers
            )
            assert response.status_code in (401, 403)
    assert not hasattr(
        app.state, "coding_runtime"
    ), "authentication must precede native process startup"


@pytest.mark.asyncio
async def test_browse_is_canonical_bounded_os_discovery(coding_app, tmp_path, monkeypatch):
    app, headers = coding_app
    project = tmp_path / "project"
    project.mkdir()
    (project / "src").mkdir()
    (project / "file.txt").write_text("not a folder")
    alias = tmp_path / "alias"
    alias.symlink_to(project, target_is_directory = True)
    denied = tmp_path / "denied"
    denied.mkdir(mode = 0)
    # Root in a container can still read a mode-000 directory.
    if os.access(denied, os.R_OK | os.X_OK):
        access = os.access

        def guarded_access(path, *args, **kwargs):
            return path != denied and access(path, *args, **kwargs)

        monkeypatch.setattr(os, "access", guarded_access)
    async with httpx.AsyncClient(
        transport = httpx.ASGITransport(app = app), base_url = "http://test", headers = headers
    ) as client:
        good = await client.get("/api/coding/projects/browse", params = {"path": str(alias)})
        assert good.status_code == 200
        assert good.json()["path"] == str(project.resolve())
        assert [row["name"] for row in good.json()["entries"]] == ["src"]
        siblings = await client.get("/api/coding/projects/browse", params = {"path": str(tmp_path)})
        assert siblings.status_code == 200, "an unreadable sibling must not break Git detection"
        for path, status in ((project / "absent", 404), (project / "file.txt", 400), (denied, 403)):
            response = await client.get("/api/coding/projects/browse", params = {"path": str(path)})
            assert response.status_code == status
            assert response.json()["detail"]
    denied.chmod(0o700)
    assert not hasattr(app.state, "coding_runtime"), "browsing does not grant native trust"


def test_a_drives_root_leads_to_the_other_drives(monkeypatch, tmp_path):
    from routes.coding import _browse
    from utils.paths import external_media

    here, other = Path(tmp_path.anchor), Path("X:/")
    monkeypatch.setattr(external_media, "windows_drive_roots", lambda: [here, other])
    root = _browse(str(here))
    assert root["entries"][0] == {"name": str(other), "path": str(other), "is_git": False}
    assert str(here) not in [entry["path"] for entry in root["entries"]]
    assert str(other) not in [entry["path"] for entry in _browse(str(tmp_path))["entries"]]


@pytest.mark.asyncio
async def test_browse_symlink_loop_is_an_actionable_invalid_directory(coding_app, tmp_path):
    app, headers = coding_app
    loop = tmp_path / "loop"
    loop.symlink_to(loop, target_is_directory = True)
    async with httpx.AsyncClient(
        transport = httpx.ASGITransport(app = app), base_url = "http://test", headers = headers
    ) as client:
        response = await client.get("/api/coding/projects/browse", params = {"path": str(loop)})
    assert response.status_code == 400
    assert "path" in response.json()["detail"]
    assert not hasattr(app.state, "coding_runtime")


@pytest.mark.asyncio
async def test_idle_cleanup_failure_is_not_reported_as_successful_reopen(coding_app):
    app, headers = coding_app
    message = "Idle cleanup failed. Resources may still be owned; inspect native diagnostics before retrying."

    class FailedCleanupRuntime(RuntimeDouble):
        async def command(self, method, params):
            assert method == "open"
            assert params == {"conversation_id": "saved-id"}
            raise CodingRuntimeError("failed", message)

    app.state.coding_runtime = FailedCleanupRuntime()
    async with httpx.AsyncClient(
        transport = httpx.ASGITransport(app = app), base_url = "http://test", headers = headers
    ) as client:
        response = await client.post("/api/coding/conversations/saved-id/open")
    assert response.status_code == 502
    assert response.json() == {"detail": message}


@pytest.mark.asyncio
async def test_open_never_accepts_a_replacement_working_directory(coding_app):
    app, headers = coding_app

    class RecordingRuntime(RuntimeDouble):
        async def command(
            self,
            method,
            params,
            *,
            expected_generation = None,
        ):
            assert method == "open"
            assert params == {"conversation_id": "saved-id"}
            raise CodingRuntimeError(
                "busy", "Conversation is in use by another process; close that owner first."
            )

    app.state.coding_runtime = RecordingRuntime()
    async with httpx.AsyncClient(
        transport = httpx.ASGITransport(app = app), base_url = "http://test", headers = headers
    ) as client:
        response = await client.post(
            "/api/coding/conversations/saved-id/open", json = {"cwd": "/replacement"}
        )
        assert response.status_code == 409
        assert "another process" in response.json()["detail"]
        bad = await client.post("/api/coding/conversations", json = {"cwd": "/", "trust": False})
        assert bad.status_code == 422


@pytest.mark.asyncio
async def test_create_carries_the_first_selection_and_catalog_needs_no_folder(coding_app):
    app, headers = coding_app
    calls = []

    class RecordingRuntime(RuntimeDouble):
        async def command(
            self,
            method,
            params,
            *,
            expected_generation = None,
        ):
            calls.append((method, params))
            if method == "create":
                return {"info": {"id": "created", "cwd": params["cwd"], "runtime_generation": 1}}
            return [{"id": "provider", "name": "Provider", "models": []}]

    app.state.coding_runtime = RecordingRuntime()
    async with httpx.AsyncClient(
        transport = httpx.ASGITransport(app = app), base_url = "http://test", headers = headers
    ) as client:
        chosen = await client.post(
            "/api/coding/conversations",
            json = {
                "cwd": "/project",
                "configuration": {
                    "provider": "provider",
                    "model": "model",
                    "reasoning": "high",
                    "mode": "plan",
                },
            },
        )
        assert chosen.status_code == 201
        assert (
            await client.post(
                "/api/coding/conversations",
                json = {"cwd": "/project", "configuration": {"model": "model"}},
            )
        ).status_code == 201
        assert (
            await client.post("/api/coding/conversations", json = {"cwd": "/project"})
        ).status_code == 201
        assert (
            await client.post(
                "/api/coding/conversations",
                json = {"cwd": "/project", "configuration": {"api_key": "secret"}},
            )
        ).status_code == 422
        assert (await client.get("/api/coding/catalog")).status_code == 200
        assert (
            await client.get("/api/coding/catalog", params = {"cwd": "/project"})
        ).status_code == 200
    assert calls == [
        (
            "create",
            {
                "cwd": "/project",
                "configuration": {
                    "provider": "provider",
                    "model": "model",
                    "reasoning": "high",
                    "mode": "plan",
                },
            },
        ),
        ("create", {"cwd": "/project", "configuration": {"model": "model"}}),
        ("create", {"cwd": "/project"}),
        ("catalog", {"cwd": str(Path.home())}),
        ("catalog", {"cwd": "/project"}),
    ]


@pytest.mark.asyncio
async def test_observation_epoch_is_opaque_stable_and_specific_to_runtime_instance():
    app = SimpleNamespace(state = SimpleNamespace())
    runtime = runtime_for(app)
    epoch = runtime.observation_epoch
    assert isinstance(epoch, str) and len(epoch) == 32
    assert all(character in "0123456789abcdef" for character in epoch)
    assert runtime_for(app) is runtime
    assert runtime_for(app).observation_epoch == epoch
    assert runtime.process is None, "Observation metadata must not start Mimir"
    runtime._fail(CodingRuntimeError("disconnected", "Native observation ended"))
    with pytest.raises(CodingRuntimeError, match = "Native observation ended"):
        await runtime.start()
    assert runtime.observation_epoch == epoch, "Failure must not rotate the observation epoch"
    await runtime.close()
    assert runtime.observation_epoch == epoch
    replacement = CodingRuntime()
    assert replacement.observation_epoch != epoch
    assert replacement.process is None


@pytest.mark.asyncio
async def test_sse_observation_epoch_preserves_native_envelopes_across_views_and_runtime_replacement(
    coding_app, monkeypatch
):
    app, headers = coding_app
    originals = []
    released = []

    def observed_runtime(position):
        runtime = CodingRuntime()
        views = []

        async def subscribe(conversation_id, *, expected_generation = None):
            assert expected_generation == 1
            assert conversation_id == "native-conversation"
            subscription = f"native-view-{position}-{len(views)}"
            views.append(subscription)
            items = [
                {
                    "subscription": subscription,
                    "position": position,
                    "event": {
                        "type": "activity",
                        "rows": [
                            {
                                "id": "native-row",
                                "kind": "assistant",
                                "text": "Supplied native content",
                            }
                        ],
                    },
                },
                {
                    "subscription": subscription,
                    "position": position + 1,
                    "event": {"type": "closed"},
                },
            ]
            originals.append((runtime.observation_epoch, items))
            queue = asyncio.Queue()
            for item in items:
                queue.put_nowait(item)
            return subscription, queue

        async def unsubscribe(subscription):
            released.append(subscription)

        monkeypatch.setattr(runtime, "subscribe", subscribe)
        monkeypatch.setattr(runtime, "unsubscribe", unsubscribe)
        return runtime

    runtime = observed_runtime(100)
    app.state.coding_runtime = runtime
    observed = []
    async with httpx.AsyncClient(
        transport = httpx.ASGITransport(app = app), base_url = "http://test", headers = headers
    ) as client:
        for _ in range(2):
            response = await client.get("/api/coding/conversations/native-conversation/events")
            assert response.status_code == 200
            observed.append(
                [
                    json.loads(line[6:])
                    for line in response.text.splitlines()
                    if line.startswith("data: ")
                ]
            )
        # Only an explicit new runtime instance introduces a new observation domain.
        app.state.coding_runtime = observed_runtime(1)
        response = await client.get("/api/coding/conversations/native-conversation/events")
        assert response.status_code == 200
        observed.append(
            [
                json.loads(line[6:])
                for line in response.text.splitlines()
                if line.startswith("data: ")
            ]
        )
    assert len(observed) == len(originals)
    for envelopes, (epoch, items) in zip(observed, originals):
        assert envelopes == [{**item, "observation_epoch": epoch} for item in items]
        assert all(
            "observation_epoch" not in item for item in items
        ), "Native queue items must not be mutated"
    assert (
        observed[0][0]["observation_epoch"]
        == observed[1][0]["observation_epoch"]
        == runtime.observation_epoch
    )
    assert observed[2][0]["observation_epoch"] != runtime.observation_epoch
    assert [frames[0]["position"] for frames in observed] == [100, 100, 1]
    assert released == ["native-view-100-0", "native-view-100-1", "native-view-1-0"]
    assert runtime.process is None and app.state.coding_runtime.process is None


@pytest.mark.asyncio
async def test_invalidated_view_ends_sse_and_releases_only_that_subscription(
    coding_app, monkeypatch
):
    app, headers = coding_app
    runtime = CodingRuntime()
    invalidated = {
        "subscription": "old-view",
        "event": {"type": "invalidated", "reason": "reopened"},
    }
    queue = asyncio.Queue()
    queue.put_nowait(invalidated)
    # A terminal invalidation must end the response itself, not wait for EOF or
    # a later closed item that would incorrectly claim execution owner loss.
    queue.put_nowait({"subscription": "old-view", "event": {"type": "closed"}})
    subscribe = AsyncMock(return_value = ("old-view", queue))
    unsubscribe = AsyncMock()
    monkeypatch.setattr(runtime, "subscribe", subscribe)
    monkeypatch.setattr(runtime, "unsubscribe", unsubscribe)
    app.state.coding_runtime = runtime
    async with httpx.AsyncClient(
        transport = httpx.ASGITransport(app = app), base_url = "http://test", headers = headers
    ) as client:
        response = await client.get("/api/coding/conversations/same-owner/events")
    envelopes = [
        json.loads(line[6:]) for line in response.text.splitlines() if line.startswith("data: ")
    ]
    assert envelopes == [{**invalidated, "observation_epoch": runtime.observation_epoch}]
    subscribe.assert_awaited_once_with("same-owner", expected_generation = 1)
    unsubscribe.assert_awaited_once_with("old-view")
    assert runtime.process is None and not runtime._failure


@pytest.mark.asyncio
async def test_stream_id_does_not_implicitly_open_or_grant_trust(coding_app):
    app, headers = coding_app

    class RecordingRuntime(RuntimeDouble):
        async def subscribe(
            self,
            conversation_id,
            *,
            expected_generation = None,
        ):
            assert conversation_id == "not-open"
            raise CodingRuntimeError("not_found", "Deliberately reopen this conversation first.")

    app.state.coding_runtime = RecordingRuntime()
    async with httpx.AsyncClient(
        transport = httpx.ASGITransport(app = app), base_url = "http://test", headers = headers
    ) as client:
        response = await client.get("/api/coding/conversations/not-open/events")
        assert response.status_code == 404


@pytest.mark.asyncio
async def test_run_stop_and_history_preserve_exact_native_identities(coding_app):
    app, headers = coding_app
    calls = []

    class RecordingRuntime(RuntimeDouble):
        async def command(
            self,
            method,
            params,
            *,
            expected_generation = None,
        ):
            calls.append((method, params))
            if method == "prompt":
                return {"request_id": "native-request", "submission_key": params["submission_key"]}
            if method == "withdraw":
                assert expected_generation == 1
                return {"withdrawn": False}
            if method == "cancel":
                return {
                    "conversation_id": params["conversation_id"],
                    "request_id": params["request_id"],
                    "cancel_requested": True,
                }
            return {"cut": params["cut"], "entries": [], "older": False, "newer": False}

    app.state.coding_runtime = RecordingRuntime()
    async with httpx.AsyncClient(
        transport = httpx.ASGITransport(app = app), base_url = "http://test", headers = headers
    ) as client:
        response = await client.post(
            "/api/coding/conversations/exact-conversation/prompts",
            json = {"submission_key": "same-key", "text": "Please work"},
        )
        assert response.status_code == 202
        assert response.json()["request_id"] == "native-request"
        response = await client.post(
            "/api/coding/conversations/exact-conversation/requests/native-request/cancel"
        )
        assert response.status_code == 200
        assert response.json() == {
            "conversation_id": "exact-conversation",
            "request_id": "native-request",
            "cancel_requested": True,
        }, "cancel acceptance must not fabricate terminal settlement"
        response = await client.post(
            "/api/coding/conversations/exact-conversation/requests/queued-request/withdraw"
        )
        assert response.status_code == 200
        assert response.json() == {"withdrawn": False}
        cut = {"journal": "root", "leaf": "captured-leaf"}
        response = await client.post(
            "/api/coding/conversations/exact-conversation/entries", json = {"cut": cut}
        )
        assert response.status_code == 200
        assert response.json()["cut"] == cut
        invalid = await client.post(
            "/api/coding/conversations/exact-conversation/prompts",
            json = {"submission_key": "same-key", "text": "work", "api_key": "must-not-pass"},
        )
        assert invalid.status_code == 422
    assert calls == [
        (
            "prompt",
            {
                "conversation_id": "exact-conversation",
                "submission_key": "same-key",
                "text": "Please work",
                "overlap_confirmed": False,
            },
        ),
        ("cancel", {"conversation_id": "exact-conversation", "request_id": "native-request"}),
        ("withdraw", {"conversation_id": "exact-conversation", "request_id": "queued-request"}),
        (
            "read_entries",
            {
                "conversation_id": "exact-conversation",
                "cut": cut,
                "anchor": "latest",
                "max_entries": 100,
                "max_bytes": 262144,
            },
        ),
    ]


@pytest.mark.asyncio
async def test_mode_and_plan_actions_keep_native_revision_and_admission(coding_app):
    app, headers = coding_app
    calls = []

    class RecordingRuntime(RuntimeDouble):
        async def command(
            self,
            method,
            params,
            *,
            expected_generation = None,
        ):
            assert expected_generation == 1
            calls.append((method, params))
            if method == "configure":
                return {
                    "provider": "p",
                    "model": "m",
                    "reasoning": None,
                    "preserve_thinking": None,
                    **params["configuration"],
                }
            raise CodingRuntimeError(
                "stale_plan", "The native plan revision changed; inspect the current plan."
            )

    app.state.coding_runtime = RecordingRuntime()
    async with httpx.AsyncClient(
        transport = httpx.ASGITransport(app = app), base_url = "http://test", headers = headers
    ) as client:
        mode = await client.post(
            "/api/coding/conversations/exact-conversation/mode", json = {"mode": "plan"}
        )
        assert mode.status_code == 200
        assert mode.json() == {"conversation_id": "exact-conversation", "mode": "plan"}
        plan = {
            "plan_id": "exact-plan",
            "revision": "captured-revision",
            "decision": "implement_fresh",
            "expected_route": {"provider": "local", "model": "builder"},
        }
        refused = await client.post(
            "/api/coding/conversations/exact-conversation/plan-actions", json = plan
        )
        assert refused.status_code == 409
        assert "revision changed" in refused.json()["detail"]
        for invalid in (
            {"plan_id": "exact-plan", "decision": "implement"},
            {**plan, "decision": "unknown"},
            {**plan, "expected_route": {"provider": "local"}},
            {**plan, "mode": "build"},
        ):
            assert (
                await client.post(
                    "/api/coding/conversations/exact-conversation/plan-actions", json = invalid
                )
            ).status_code == 422
        assert (
            await client.post(
                "/api/coding/conversations/exact-conversation/mode", json = {"mode": "fast"}
            )
        ).status_code == 422
    assert calls == [
        ("configure", {"conversation_id": "exact-conversation", "configuration": {"mode": "plan"}}),
        ("decide_plan", {"conversation_id": "exact-conversation", **plan}),
    ]


@pytest.mark.asyncio
async def test_goal_commands_preserve_native_admission_identity_and_refusals(coding_app):
    app, headers = coding_app
    calls = []

    class RecordingRuntime(RuntimeDouble):
        async def command(
            self,
            method,
            params,
            *,
            expected_generation = None,
        ):
            assert expected_generation == 1
            calls.append((method, params))
            if params["revision"] == "stale-owner":
                raise CodingRuntimeError(
                    "stale_goal", "Goal controls are stale; inspect a fresh native view."
                )
            if params["revision"] == "busy-owner":
                raise CodingRuntimeError("busy", "Wait for unrelated native work to settle.")
            return {
                "conversation_id": params["conversation_id"],
                "request_id": "goal-request" if params["action"] in ("start", "resume") else None,
            }

    app.state.coding_runtime = RecordingRuntime()
    async with httpx.AsyncClient(
        transport = httpx.ASGITransport(app = app), base_url = "http://test", headers = headers
    ) as client:
        revision = {"revision": "exact-native-owner-goal-revision"}
        for body in (
            {
                "action": "start",
                "objective": "Native goal objective",
                "done_when": ["Tests pass", "Docs updated"],
                "max_rounds": 30,
            },
            {"action": "edit", "objective": "Native goal objective"},
            {"action": "pause"},
            {"action": "resume"},
            {"action": "resume", "guidance": {"kind": "accept_alternative"}},
            {"action": "resume", "guidance": {"kind": "text", "text": "Use the read-only token"}},
            {"action": "clear"},
        ):
            body = {**revision, **body}
            if body["action"] in ("start", "resume"):
                body["expected_route"] = {"provider": "local", "model": "builder"}
            result = await client.post(
                "/api/coding/conversations/exact-conversation/goal", json = body
            )
            assert result.status_code == 200
            assert result.json() == {
                "conversation_id": "exact-conversation",
                "request_id": "goal-request" if body["action"] in ("start", "resume") else None,
            }
            assert calls[-1] == ("change_goal", {"conversation_id": "exact-conversation", **body})
        for revision, message in (("stale-owner", "stale"), ("busy-owner", "unrelated")):
            result = await client.post(
                "/api/coding/conversations/exact-conversation/goal",
                json = {"revision": revision, "action": "pause"},
            )
            assert result.status_code == 409
            assert message in result.json()["detail"]
        before = len(calls)
        for invalid in (
            {"action": "pause"},
            {"revision": "r", "action": "complete"},
            {"revision": "r", "action": "start", "objective": " "},
            {"revision": "r", "action": "edit"},
            {"revision": "r", "action": "pause", "objective": "not allowed"},
            {"revision": "r", "action": "start", "objective": "work", "duration_seconds": 1800},
            {"revision": "r", "action": "start", "objective": "work", "max_rounds": 0},
            {"revision": "r", "action": "start", "objective": "work", "max_rounds": True},
            {"revision": "r", "action": "start", "objective": "work", "done_when": [" "]},
            {"revision": "r", "action": "start", "objective": "work", "done_when": ["x"] * 65},
            {"revision": "r", "action": "resume", "max_rounds": 30},
            {"revision": "r", "action": "pause", "guidance": {"kind": "accept_alternative"}},
            {"revision": "r", "action": "resume", "guidance": {"kind": "text", "text": "  "}},
            {"revision": "r", "action": "resume", "guidance": {"kind": "answer"}},
            {"revision": "r", "action": "clear", "force": True},
        ):
            result = await client.post(
                "/api/coding/conversations/exact-conversation/goal", json = invalid
            )
            assert result.status_code == 422, invalid
        assert len(calls) == before, "Invalid input must not launch or force native work"


@pytest.mark.asyncio
async def test_child_inspection_forwards_exact_attempt_and_native_cut(coding_app):
    app, headers = coding_app
    calls = []
    outcome = {
        "handle": "agent-exact",
        "attempt": 1,
        "status": "completed",
        "result": "earlier result",
        "error": None,
    }

    class RecordingRuntime(RuntimeDouble):
        async def command(
            self,
            method,
            params,
            *,
            expected_generation = None,
        ):
            assert expected_generation == (1 if method == "read_entries" else None)
            calls.append((method, params))
            if method == "child_detail":
                if params["attempt"] == 3:
                    raise CodingRuntimeError("not_found", "Attempt was not found.")
                # Native children is on attempt 2; don't invent an old child/cut.
                return {"child": None, "outcome": outcome}
            return {"cut": params["cut"], "rows": [], "older": False, "newer": False}

    app.state.coding_runtime = RecordingRuntime()
    prefix = "/api/coding/conversations/exact-conversation"
    cut = {"journal": {"child": "agent-exact"}, "leaf": "captured-child-leaf"}
    async with httpx.AsyncClient(
        transport = httpx.ASGITransport(app = app), base_url = "http://test", headers = headers
    ) as client:
        response = await client.get(prefix + "/children/agent-exact/attempts/1")
        assert response.status_code == 200
        assert response.json() == {"child": None, "outcome": outcome}
        response = await client.post(prefix + "/entries", json = {"cut": cut})
        assert response.status_code == 200
        assert response.json()["cut"] == cut
        response = await client.get(prefix + "/children/agent-exact/attempts/3")
        assert response.status_code == 404
        for attempt in ["0", "-1", "4294967296", "not-an-attempt"]:
            response = await client.get(prefix + "/children/agent-exact/attempts/" + attempt)
            assert response.status_code == 422
        for journal in [
            "child",
            {"child": ""},
            {"child": "agent-exact", "private": True},
            {"child": "x" * 129},
        ]:
            response = await client.post(
                prefix + "/entries", json = {"cut": {"journal": journal, "leaf": None}}
            )
            assert response.status_code == 422
        for action in ["launch", "continue", "steer"]:
            response = await client.post(prefix + "/children/agent-exact/attempts/1/" + action)
            assert response.status_code == 404
    assert calls == [
        (
            "child_detail",
            {"conversation_id": "exact-conversation", "handle": "agent-exact", "attempt": 1},
        ),
        (
            "read_entries",
            {
                "conversation_id": "exact-conversation",
                "cut": cut,
                "anchor": "latest",
                "max_entries": 100,
                "max_bytes": 262144,
            },
        ),
        (
            "child_detail",
            {"conversation_id": "exact-conversation", "handle": "agent-exact", "attempt": 3},
        ),
    ]


@pytest.mark.asyncio
async def test_a_person_messages_or_stops_exactly_one_running_subagent(coding_app):
    app, headers = coding_app
    calls = []
    control = {
        "agent-live": "accepted",
        "agent-done": "terminal",
        "agent-closing": "finalizing",
        "agent-old": "attempt_changed",
    }

    class RecordingRuntime(RuntimeDouble):
        async def command(
            self,
            method,
            params,
            *,
            expected_generation = None,
        ):
            assert expected_generation == 1
            calls.append((method, params))
            if params["handle"] == "agent-unknown":
                raise CodingRuntimeError("not_found", "Subagent was not found.")
            state = control[params["handle"]]
            return {
                "conversation_id": params["conversation_id"],
                "handle": params["handle"],
                "attempt": params["attempt"],
                "control": state,
                "current_attempt": 3 if state == "attempt_changed" else None,
            }

    app.state.coding_runtime = RecordingRuntime()
    prefix = "/api/coding/conversations/exact-conversation/children"
    async with httpx.AsyncClient(
        transport = httpx.ASGITransport(app = app), base_url = "http://test", headers = headers
    ) as client:
        sent = await client.post(
            prefix + "/agent-live/attempts/2/messages", json = {"text": "Check the fixture first."}
        )
        assert sent.status_code == 202
        assert sent.json()["control"] == "accepted"
        stopped = await client.post(prefix + "/agent-live/attempts/2/stop")
        assert stopped.status_code == 202
        assert stopped.json()["control"] == "accepted"
        for handle, words in (
            ("agent-done", "already finished"),
            ("agent-closing", "finishing"),
            ("agent-old", "started again"),
        ):
            for action, body in (("messages", {"text": "Too late."}), ("stop", None)):
                refused = await client.post(f"{prefix}/{handle}/attempts/1/{action}", json = body)
                assert refused.status_code == 409, (handle, action)
                assert words in refused.json()["detail"]
        missing = await client.post(prefix + "/agent-unknown/attempts/1/stop")
        assert missing.status_code == 404
        before = len(calls)
        for body in (
            {"text": ""},
            {"text": "  \n"},
            {"text": "x" * 65537},
            {"text": "ok", "attempt": 1},
            {},
        ):
            assert (
                await client.post(prefix + "/agent-live/attempts/2/messages", json = body)
            ).status_code == 422, body
        for attempt in ("0", "4294967296", "latest"):
            assert (
                await client.post(prefix + f"/agent-live/attempts/{attempt}/stop")
            ).status_code == 422
        unpinned = await client.post(
            prefix + "/agent-live/attempts/2/stop", headers = {"X-Mimir-Runtime-Generation": ""}
        )
        assert unpinned.status_code == 422
        assert len(calls) == before, "invalid input never reaches the agent"
    assert calls[:2] == [
        (
            "message_child",
            {
                "conversation_id": "exact-conversation",
                "handle": "agent-live",
                "attempt": 2,
                "text": "Check the fixture first.",
            },
        ),
        (
            "stop_child",
            {"conversation_id": "exact-conversation", "handle": "agent-live", "attempt": 2},
        ),
    ]


@pytest.mark.asyncio
async def test_private_framing_rejects_oversized_output_and_settles_pending():
    stream = asyncio.StreamReader()
    stream.feed_data(struct.pack(">I", MAX_FRAME + 1))
    runtime = CodingRuntime()
    runtime.process = SimpleNamespace(
        stdout = stream, stdin = None, returncode = 0, wait = AsyncMock(return_value = 0)
    )
    future = asyncio.get_running_loop().create_future()
    runtime._pending[1] = future
    await runtime._read_responses()
    with pytest.raises(CodingRuntimeError) as pending:
        await future
    with pytest.raises(CodingRuntimeError) as restarted:
        await runtime.start()
    assert pending.value.code == restarted.value.code == "disconnected"
    assert runtime._shutdown_task is not None
    await runtime._shutdown_task


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "error",
    [
        None,
        {},
        {"code": "invalid"},
        {"code": [], "message": "bad"},
        {"code": "invalid", "message": []},
    ],
)
async def test_malformed_error_frame_settles_matching_pending_command(error):
    stream = asyncio.StreamReader()
    runtime = CodingRuntime()
    runtime.process = SimpleNamespace(
        stdout = stream, stdin = None, returncode = 0, wait = AsyncMock(return_value = 0)
    )
    future = asyncio.get_running_loop().create_future()
    runtime._pending[1] = future
    data = json.dumps({"id": 1, "error": error}).encode()
    stream.feed_data(struct.pack(">I", len(data)) + data)
    stream.feed_eof()
    await runtime._read_responses()
    assert runtime._shutdown_task is not None
    await runtime._shutdown_task
    with pytest.raises(CodingRuntimeError) as failure:
        await asyncio.wait_for(future, timeout = 0.1)
    assert failure.value.code == "disconnected"
    assert not runtime._pending


@pytest.mark.asyncio
async def test_private_framing_matches_ids_not_arrival_order():
    stream = asyncio.StreamReader()
    runtime = CodingRuntime()
    runtime.process = SimpleNamespace(
        stdout = stream, stdin = None, returncode = 0, wait = AsyncMock(return_value = 0)
    )
    futures = [asyncio.get_running_loop().create_future() for _ in range(2)]
    runtime._pending = {1: futures[0], 2: futures[1]}
    for identifier in (2, 1):
        data = json.dumps(
            {"id": identifier, "result": {"conversation_id": str(identifier)}}
        ).encode()
        stream.feed_data(struct.pack(">I", len(data)) + data)
    stream.feed_eof()
    await runtime._read_responses()
    assert runtime._shutdown_task is not None
    await runtime._shutdown_task
    assert [await future for future in futures] == [
        {"conversation_id": "1"},
        {"conversation_id": "2"},
    ]


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "code,requires_reopen", [("not_found", True), ("closed", True), ("busy", False)]
)
async def test_retired_same_generation_view_requires_deliberate_reopen_only_at_view_boundary(
    coding_app, code, requires_reopen
):
    app, headers = coding_app
    stream = asyncio.StreamReader()
    runtime = CodingRuntime()
    runtime._generation = 1  # Idle retirement does not replace the process epoch.
    frames = []

    class Writer:
        def write(self, data):
            command = json.loads(data[4:])
            frames.append(command)
            response = json.dumps(
                {
                    "id": command["id"],
                    "error": {"code": code, "message": "Native attachment unavailable."},
                }
            ).encode()
            stream.feed_data(struct.pack(">I", len(response)) + response)

        async def drain(self):
            pass

    runtime.process = SimpleNamespace(stdout = stream, stdin = Writer())
    app.state.coding_runtime = runtime
    reader = asyncio.create_task(runtime._read_responses())
    try:
        async with httpx.AsyncClient(
            transport = httpx.ASGITransport(app = app), base_url = "http://test", headers = headers
        ) as client:
            response = await client.get("/api/coding/conversations/retired/events")
        assert response.status_code == {"not_found": 404, "closed": 409, "busy": 409}[code]
        assert (response.headers.get("X-Mimir-Requires-Reopen") == "true") is requires_reopen
        # Other missing resources are not evidence that the execution owner died.
        with pytest.raises(CodingRuntimeError) as lookup:
            await runtime.command(
                "read_entries", {"conversation_id": "retired"}, expected_generation = 1
            )
        assert lookup.value.code == code and not lookup.value.requires_reopen
        assert [frame["method"] for frame in frames] == ["view", "read_entries"]
        assert not runtime._subscriptions and not runtime._failure
        assert runtime._generation == 1
    finally:
        reader.cancel()
        await asyncio.gather(reader, return_exceptions = True)


@pytest.mark.asyncio
async def test_view_start_in_same_pipe_read_is_not_lost():
    stream = asyncio.StreamReader()
    runtime = CodingRuntime()
    runtime.process = SimpleNamespace(
        stdout = stream, stdin = None, returncode = 0, wait = AsyncMock(return_value = 0)
    )
    future = asyncio.get_running_loop().create_future()
    runtime._pending[1] = future
    runtime._opening_views.add(1)
    start = {
        "subscription": "view-1",
        "position": 7,
        "event": {"type": "start", "recovering": False},
    }
    for payload in ({"id": 1, "result": {"subscription": "view-1"}}, start):
        data = json.dumps(payload).encode()
        stream.feed_data(struct.pack(">I", len(data)) + data)
    reader = asyncio.create_task(runtime._read_responses())
    assert await future == {"subscription": "view-1"}
    assert await runtime._subscriptions["view-1"].get() == start
    stream.feed_eof()
    await reader
    assert runtime._shutdown_task is not None
    await runtime._shutdown_task


def _native_frame(payload) -> bytes:
    data = json.dumps(payload, separators = (",", ":")).encode()
    return struct.pack(">I", len(data)) + data


@pytest.mark.asyncio
async def test_mid_turn_replay_burst_reaches_actively_draining_sse_view_in_exact_order(coding_app):
    # Returning to a running conversation replays every native item since the
    # last checkpoint in the same pipe read as the view reply, before the SSE
    # body can drain anything. That is ordinary delivery, not a slow consumer.
    app, headers = coding_app
    stream = asyncio.StreamReader()
    runtime = CodingRuntime()
    runtime._generation = 1
    view = "replay-view"
    start = {"subscription": view, "position": 1, "event": {"type": "start", "recovering": False}}
    replay, text = [], ""
    for position in range(2, 332):
        text += "delta "
        replay.append(
            {
                "subscription": view,
                "position": position,
                "event": {
                    "type": "activity",
                    "rows": [{"id": "assistant:run:1:1:0", "kind": "assistant", "text": text}],
                },
            }
        )
    live = [
        {
            "subscription": view,
            "position": position,
            "event": {"type": "state", "state": {"marker": position}},
        }
        for position in range(332, 432)
    ]
    closed = {"subscription": view, "event": {"type": "closed"}}
    commands = []

    class Writer:
        def write(self, data):
            command = json.loads(data[4:])
            commands.append(command["method"])
            if command["method"] == "view":
                stream.feed_data(
                    b"".join(
                        [
                            _native_frame({"id": command["id"], "result": start}),
                            *map(_native_frame, replay),
                        ]
                    )
                )
            elif command["method"] == "close_view":
                stream.feed_data(_native_frame({"id": command["id"], "result": {"closed": True}}))

        async def drain(self):
            pass

    runtime.process = SimpleNamespace(stdout = stream, stdin = Writer(), returncode = None)
    app.state.coding_runtime = runtime
    reader = asyncio.create_task(runtime._read_responses())

    async def live_suffix():
        # Live items keep arriving while the subscriber is still draining the replay.
        while view not in runtime._subscriptions:
            await asyncio.sleep(0)
        for index in range(0, len(live), 10):
            stream.feed_data(b"".join(map(_native_frame, live[index : index + 10])))
            await asyncio.sleep(0)
        stream.feed_data(_native_frame(closed))

    feeder = asyncio.create_task(live_suffix())
    try:
        async with httpx.AsyncClient(
            transport = httpx.ASGITransport(app = app), base_url = "http://test", headers = headers
        ) as client:
            response = await asyncio.wait_for(
                client.get("/api/coding/conversations/running/events"), timeout = 30
            )
        await asyncio.wait_for(feeder, timeout = 5)
    finally:
        feeder.cancel()
        reader.cancel()
        await asyncio.gather(feeder, reader, return_exceptions = True)
    assert response.status_code == 200
    assert "event: disconnected" not in response.text, "A replay burst became a reconnect loop"
    envelopes = [
        json.loads(line[6:]) for line in response.text.splitlines() if line.startswith("data: ")
    ]
    assert envelopes == [
        {**item, "observation_epoch": runtime.observation_epoch}
        for item in (start, *replay, *live, closed)
    ]
    assert commands == ["view", "close_view"]
    assert not runtime._subscriptions and not runtime._overflowed


async def _admitted_views(runtime, stream, names):
    replies = []
    for identifier, name in enumerate(names, start = 1):
        replies.append(asyncio.get_running_loop().create_future())
        runtime._pending[identifier] = replies[-1]
        runtime._opening_views.add(identifier)
        stream.feed_data(_native_frame({"id": identifier, "result": {"subscription": name}}))
    await asyncio.wait_for(asyncio.gather(*replies), timeout = 2)
    runtime._opening_views.clear()
    return [runtime._subscriptions[name] for name in names]


@pytest.mark.asyncio
async def test_stalled_view_is_bounded_by_retained_bytes_without_blocking_replies_or_other_views(
    monkeypatch,
):
    import core.coding_runtime as module

    monkeypatch.setattr(module, "VIEW_BUFFER_BYTES", 64 * 1024)
    stream = asyncio.StreamReader()
    runtime = CodingRuntime()
    runtime.process = SimpleNamespace(
        stdout = stream, stdin = None, returncode = 0, wait = AsyncMock(return_value = 0)
    )
    reader = asyncio.create_task(runtime._read_responses())
    stalled, healthy = await _admitted_views(runtime, stream, ["stalled", "healthy"])
    reply = asyncio.get_running_loop().create_future()
    runtime._pending[9] = reply
    item = lambda view, position: {
        "subscription": view,
        "position": position,
        "event": {
            "type": "activity",
            "rows": [{"id": "live:1", "kind": "assistant", "text": "x" * 4096}],
        },
    }
    # One pipe read: a stalled view's backlog, an unrelated view and a Stop reply.
    stream.feed_data(
        b"".join(
            [
                *(_native_frame(item("stalled", n)) for n in range(1, 40)),
                _native_frame(item("healthy", 1)),
                _native_frame({"id": 9, "result": {"cancel_requested": True}}),
                _native_frame(item("stalled", 40)),
            ]
        )
    )
    assert await asyncio.wait_for(reply, timeout = 2) == {"cancel_requested": True}
    failure = stalled.get_nowait()
    assert isinstance(failure, CodingRuntimeError) and "Reconnect" in failure.message
    assert stalled.empty() and stalled.bytes == 0, "The stalled backlog was released, not retained"
    assert "stalled" in runtime._overflowed, "No partial suffix after the explicit failure"
    assert healthy.get_nowait() == item("healthy", 1)
    assert healthy.empty() and healthy.bytes == 0
    stream.feed_eof()
    await reader
    await runtime._shutdown_task


@pytest.mark.asyncio
async def test_aggregate_view_pressure_fails_the_largest_backlog_not_the_active_view(monkeypatch):
    import core.coding_runtime as module

    monkeypatch.setattr(module, "VIEW_BUFFER_BYTES", 64 * 1024)
    monkeypatch.setattr(module, "TOTAL_VIEW_BUFFER_BYTES", 80 * 1024)
    stream = asyncio.StreamReader()
    runtime = CodingRuntime()
    runtime.process = SimpleNamespace(
        stdout = stream, stdin = None, returncode = 0, wait = AsyncMock(return_value = 0)
    )
    reader = asyncio.create_task(runtime._read_responses())
    backlog, active = await _admitted_views(runtime, stream, ["backlog", "active"])
    item = lambda view, position, size: {
        "subscription": view,
        "position": position,
        "event": {
            "type": "activity",
            "rows": [{"id": "live:1", "kind": "assistant", "text": "x" * size}],
        },
    }
    cost = len(_native_frame(item("backlog", 1, 5000))) - 4 + module.VIEW_ITEM_OVERHEAD
    # Each view stays within its own bound; only their sum exceeds the aggregate.
    assert (
        9 * cost <= module.VIEW_BUFFER_BYTES
        and 12 * cost <= module.TOTAL_VIEW_BUFFER_BYTES < 13 * cost
    )
    barrier = asyncio.get_running_loop().create_future()
    runtime._pending[9] = barrier
    stream.feed_data(
        b"".join(
            [
                *(_native_frame(item("backlog", n, 5000)) for n in range(1, 10)),
                *(_native_frame(item("active", n, 5000)) for n in range(1, 5)),
                _native_frame({"id": 9, "result": {}}),
            ]
        )
    )
    await asyncio.wait_for(barrier, timeout = 2)
    assert isinstance(backlog.get_nowait(), CodingRuntimeError) and backlog.empty()
    assert [active.get_nowait()["position"] for _ in range(4)] == [1, 2, 3, 4]
    assert "active" not in runtime._overflowed
    stream.feed_eof()
    await reader
    await runtime._shutdown_task


@pytest.mark.asyncio
async def test_disconnect_during_view_admission_releases_view_not_owner():
    admitted = asyncio.Event()
    reply = asyncio.Event()
    calls = []

    class AdmittedRuntime(CodingRuntime):
        async def command(
            self,
            method,
            params = None,
            *,
            expected_generation = None,
        ):
            calls.append((method, params))
            if method == "view":
                admitted.set()
                await reply.wait()
                self._subscriptions["view-race"] = asyncio.Queue(maxsize = 128)
                return {"subscription": "view-race"}
            assert method == "close_view", "browser cancellation must never close the owner"
            return {"closed": True}

    runtime = AdmittedRuntime()
    task = asyncio.create_task(runtime.subscribe("native-id"))
    await admitted.wait()
    task.cancel()
    reply.set()
    with pytest.raises(asyncio.CancelledError):
        await task
    assert calls == [
        ("view", {"conversation_id": "native-id"}),
        ("close_view", {"subscription": "view-race"}),
    ]
    assert not runtime._subscriptions


@pytest.mark.asyncio
async def test_disconnect_before_response_body_starts_closes_native_view():
    from routes.coding import NativeViewResponse

    closed = []
    started = False

    class ViewRuntime(RuntimeDouble):
        async def unsubscribe(self, subscription):
            closed.append(subscription)

    async def body():
        nonlocal started
        started = True
        yield "unexpected"

    async def receive():
        return {"type": "http.disconnect"}

    async def send(message):
        # Headers are sent before iteration; an immediate disconnect must still
        # release the already-admitted view while this send is suspended.
        if message["type"] == "http.response.start":
            await asyncio.Event().wait()

    response = NativeViewResponse(body(), ViewRuntime(), "view-before-body")
    await response({"type": "http", "asgi": {"spec_version": "2.3"}}, receive, send)
    assert not started
    assert closed == ["view-before-body"]


@pytest.mark.asyncio
async def test_late_view_reply_reconciles_expired_admission(monkeypatch):
    import core.coding_runtime as module

    monkeypatch.setattr(module, "COMMAND_TIMEOUT", 0.01)
    stream = asyncio.StreamReader()
    closed = asyncio.Event()
    commands = []

    class Writer:
        def write(self, data):
            commands.append(json.loads(data[4:]))

        async def drain(self):
            pass

        def close(self):
            commands.append({"method": "stdin-close"})

    class LateRuntime(CodingRuntime):
        async def unsubscribe(self, subscription):
            commands.append({"method": "close_view", "params": {"subscription": subscription}})
            closed.set()

    runtime = LateRuntime()
    runtime.process = SimpleNamespace(
        stdout = stream, stdin = Writer(), returncode = 0, wait = AsyncMock(return_value = 0)
    )
    with pytest.raises(CodingRuntimeError) as failure:
        await runtime.command("view", {"conversation_id": "saved"})
    assert failure.value.code == "uncertain"
    assert runtime._abandoned_views == {1}
    payload = {
        "id": 1,
        "result": {"subscription": "late-view", "event": {"type": "start"}, "position": 1},
    }
    data = json.dumps(payload).encode()
    stream.feed_data(struct.pack(">I", len(data)) + data)
    reader = asyncio.create_task(runtime._read_responses())
    await asyncio.wait_for(closed.wait(), timeout = 2)
    assert commands == [
        {"id": 1, "method": "view", "params": {"conversation_id": "saved"}},
        {"method": "close_view", "params": {"subscription": "late-view"}},
    ]
    assert not runtime._abandoned_views
    stream.feed_eof()
    await reader
    assert runtime._shutdown_task is not None
    await runtime._shutdown_task
    assert commands[-1] == {"method": "stdin-close"}
    runtime.process.wait.assert_awaited_once()
    if runtime._cleanup_tasks:
        await asyncio.gather(*tuple(runtime._cleanup_tasks))


@pytest.mark.asyncio
async def test_fatal_framing_closes_stdin_and_reaps_actual_child(tmp_path):
    import sys

    reaped = tmp_path / "eof-observed"
    code = f"import sys,struct,pathlib; sys.stdout.buffer.write(struct.pack('>I',{MAX_FRAME + 1})); sys.stdout.buffer.flush(); sys.stdin.buffer.read(); pathlib.Path(sys.argv[1]).write_text('EOF')"
    process = await asyncio.create_subprocess_exec(
        sys.executable,
        "-c",
        code,
        str(reaped),
        stdin = asyncio.subprocess.PIPE,
        stdout = asyncio.subprocess.PIPE,
        stderr = asyncio.subprocess.PIPE,
    )
    runtime = CodingRuntime()
    runtime.process = process
    runtime._reader = asyncio.create_task(runtime._read_responses())
    runtime._stderr = asyncio.create_task(runtime._drain_stderr())
    await asyncio.wait_for(runtime._reader, timeout = 5)
    assert runtime._shutdown_task is not None
    await asyncio.wait_for(runtime._shutdown_task, timeout = 5)
    assert process.returncode == 0
    assert reaped.read_text() == "EOF"


@pytest.mark.asyncio
async def test_model_configuration_is_native_and_never_part_of_queued_prompt(coding_app):
    app, headers = coding_app
    calls = []

    class RecordingRuntime(RuntimeDouble):
        async def command(
            self,
            method,
            params,
            *,
            expected_generation = None,
        ):
            assert expected_generation == 1
            calls.append((method, params))
            if method == "configure":
                if params["configuration"].get("model") == "unavailable":
                    raise CodingRuntimeError(
                        "invalid", "Native model is unavailable; selection was not changed."
                    )
                return {
                    "provider": "native-id",
                    "model": "local-id",
                    "reasoning": "medium",
                    "mode": "build",
                }
            return {
                "conversation_id": params["conversation_id"],
                "request_id": "queued",
                "submission_key": params["submission_key"],
            }

    app.state.coding_runtime = RecordingRuntime()
    async with httpx.AsyncClient(
        transport = httpx.ASGITransport(app = app), base_url = "http://test", headers = headers
    ) as client:
        selected = await client.post(
            "/api/coding/conversations/exact-id/configuration",
            json = {"provider": "native-id", "model": "local-id"},
        )
        assert selected.status_code == 200
        assert (
            selected.json()["reasoning"] == "medium"
        ), "the host returns Mimir's model-switch default"
        effort = await client.post(
            "/api/coding/conversations/exact-id/configuration", json = {"reasoning": "high"}
        )
        assert effort.status_code == 200
        bad = await client.post(
            "/api/coding/conversations/exact-id/configuration",
            json = {"provider": "native-id", "model": "unavailable"},
        )
        assert bad.status_code == 400
        assert "not changed" in bad.json()["detail"]
        for extra in (
            {"api_key": "forbidden"},
            {"api_model": "not-an-identity"},
            {"mode": "plan"},
            {"fast": True},
        ):
            response = await client.post(
                "/api/coding/conversations/exact-id/configuration", json = extra
            )
            assert response.status_code == 422
        queued = await client.post(
            "/api/coding/conversations/exact-id/prompts",
            json = {"submission_key": "same", "text": "Queued work"},
        )
        assert queued.status_code == 202
        response = await client.post(
            "/api/coding/conversations/exact-id/prompts",
            json = {"submission_key": "different", "text": "Work", "model": "local-id"},
        )
        assert response.status_code == 422
    assert calls == [
        (
            "configure",
            {
                "conversation_id": "exact-id",
                "configuration": {"provider": "native-id", "model": "local-id"},
            },
        ),
        ("configure", {"conversation_id": "exact-id", "configuration": {"reasoning": "high"}}),
        (
            "configure",
            {
                "conversation_id": "exact-id",
                "configuration": {"provider": "native-id", "model": "unavailable"},
            },
        ),
        (
            "prompt",
            {
                "conversation_id": "exact-id",
                "submission_key": "same",
                "text": "Queued work",
                "overlap_confirmed": False,
            },
        ),
    ]


@pytest.mark.asyncio
async def test_overlap_preflight_and_refusal_carry_canonical_identity_without_opening(coding_app):
    app, headers = coding_app
    overlap = {"cwd": "/canonical/project", "conversations": [{"id": "other-native"}]}
    calls = []

    class RecordingRuntime(RuntimeDouble):
        async def command(
            self,
            method,
            params,
            *,
            expected_generation = None,
        ):
            assert expected_generation == (1 if method == "prompt" else None)
            calls.append((method, params))
            if method == "overlap":
                return overlap
            if not params["overlap_confirmed"]:
                raise CodingRuntimeError(
                    "overlap_required", "Review overlapping work before submitting.", overlap
                )
            return {
                "conversation_id": params["conversation_id"],
                "submission_key": params["submission_key"],
                "request_id": "native-request",
            }

    app.state.coding_runtime = RecordingRuntime()
    async with httpx.AsyncClient(
        transport = httpx.ASGITransport(app = app), base_url = "http://test", headers = headers
    ) as client:
        check = await client.get("/api/coding/conversations/exact-id/overlap")
        assert check.status_code == 200 and check.json() == overlap
        body = {"submission_key": "original-key", "text": "draft"}
        refused = await client.post("/api/coding/conversations/exact-id/prompts", json = body)
        assert refused.status_code == 409
        assert refused.json()["detail"]["code"] == "overlap_required"
        assert refused.json()["detail"]["overlap"] == overlap
        assert "request_id" not in refused.json()
        for invalid in ("true", 1, None):
            bad = await client.post(
                "/api/coding/conversations/exact-id/prompts",
                json = {**body, "overlap_confirmed": invalid},
            )
            assert bad.status_code == 422
        accepted = await client.post(
            "/api/coding/conversations/exact-id/prompts", json = {**body, "overlap_confirmed": True}
        )
        assert accepted.status_code == 202
        assert accepted.json()["request_id"] == "native-request"
    assert calls == [
        ("overlap", {"conversation_id": "exact-id"}),
        ("prompt", {"conversation_id": "exact-id", **body, "overlap_confirmed": False}),
        ("prompt", {"conversation_id": "exact-id", **body, "overlap_confirmed": True}),
    ]


@pytest.mark.asyncio
async def test_private_overlap_error_retains_structured_warning_and_settles_exact_command():
    stream = asyncio.StreamReader()
    runtime = CodingRuntime()
    runtime.process = SimpleNamespace(
        stdout = stream, stdin = None, returncode = 0, wait = AsyncMock(return_value = 0)
    )
    future = asyncio.get_running_loop().create_future()
    runtime._pending[7] = future
    overlap = {"cwd": "/canonical/project", "conversations": [{"id": "native-owner"}]}
    data = json.dumps(
        {
            "id": 7,
            "error": {"code": "overlap_required", "message": "Review overlap", "overlap": overlap},
        }
    ).encode()
    stream.feed_data(struct.pack(">I", len(data)) + data)
    stream.feed_eof()
    await runtime._read_responses()
    assert runtime._shutdown_task is not None
    await runtime._shutdown_task
    with pytest.raises(CodingRuntimeError) as error:
        await future
    assert error.value.code == "overlap_required"
    assert error.value.overlap == overlap
    assert not runtime._pending


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "overlap",
    [
        None,
        {},
        {"cwd": "/project", "conversations": []},
        {"cwd": "/project", "conversations": [{"id": None}]},
    ],
)
async def test_malformed_overlap_refusal_fails_transport_without_orphaning_command(overlap):
    stream = asyncio.StreamReader()
    runtime = CodingRuntime()
    runtime.process = SimpleNamespace(
        stdout = stream, stdin = None, returncode = 0, wait = AsyncMock(return_value = 0)
    )
    future = asyncio.get_running_loop().create_future()
    runtime._pending[1] = future
    data = json.dumps(
        {"id": 1, "error": {"code": "overlap_required", "message": "Review", "overlap": overlap}}
    ).encode()
    stream.feed_data(struct.pack(">I", len(data)) + data)
    stream.feed_eof()
    await runtime._read_responses()
    assert runtime._shutdown_task is not None
    await runtime._shutdown_task
    with pytest.raises(CodingRuntimeError) as failure:
        await future
    assert failure.value.code == "disconnected"
    assert not runtime._pending


@pytest.mark.asyncio
async def test_folder_completion_git_worktrees_and_hidden_folders(coding_app, tmp_path):
    app, headers = coding_app
    for name in ("mimir", "mimir-plugins", "other", ".hidden"):
        (tmp_path / name).mkdir()
    (tmp_path / "mimir" / ".git").mkdir()
    (tmp_path / "mimir-plugins" / ".git").write_text("gitdir: /some/repo/.git/worktrees/plugins")
    async with httpx.AsyncClient(
        transport = httpx.ASGITransport(app = app), base_url = "http://test", headers = headers
    ) as client:
        response = await client.get(
            "/api/coding/projects/browse", params = {"path": str(tmp_path / "mi"), "complete": True}
        )
        assert response.status_code == 200
        result = response.json()
        assert result["path"] == str(tmp_path)
        assert result["filter"] == "mi"
        assert [(row["name"], row["is_git"]) for row in result["entries"]] == [
            ("mimir", True),
            ("mimir-plugins", True),
        ]
        exact = (
            await client.get(
                "/api/coding/projects/browse",
                params = {"path": str(tmp_path / "mimir"), "complete": True},
            )
        ).json()
        assert exact["filter"] == ""
        assert exact["is_git"] is True
        assert exact["entries"] == []
        hidden = (
            await client.get(
                "/api/coding/projects/browse", params = {"path": str(tmp_path), "hidden": True}
            )
        ).json()
        assert ".hidden" in [row["name"] for row in hidden["entries"]]
        dot = (
            await client.get(
                "/api/coding/projects/browse",
                params = {"path": str(tmp_path / ".hi"), "complete": True},
            )
        ).json()
        assert [row["name"] for row in dot["entries"]] == [".hidden"]
    assert not hasattr(app.state, "coding_runtime")


@pytest.mark.asyncio
async def test_completion_filters_before_limiting_and_preserves_invalid_ancestors(
    coding_app, tmp_path
):
    app, headers = coding_app
    for index in range(2100):
        (tmp_path / f"file-{index}").touch()
    for index in range(205):
        (tmp_path / f"folder-{index:04}").mkdir()
    (tmp_path / "zz-project").mkdir()
    async with httpx.AsyncClient(
        transport = httpx.ASGITransport(app = app), base_url = "http://test", headers = headers
    ) as client:
        listing = (
            await client.get("/api/coding/projects/browse", params = {"path": str(tmp_path)})
        ).json()
        assert listing["truncated"] is True
        assert len(listing["entries"]) == 200
        found = (
            await client.get(
                "/api/coding/projects/browse",
                params = {"path": str(tmp_path / "zz-"), "complete": True},
            )
        ).json()
        assert [row["name"] for row in found["entries"]] == ["zz-project"]
        assert found["truncated"] is False
        invalid = await client.get(
            "/api/coding/projects/browse",
            params = {"path": str(tmp_path / "missing" / "nested"), "complete": True},
        )
        assert invalid.status_code == 404
        quoted = (
            await client.get(
                "/api/coding/projects/browse",
                params = {"path": f'"{tmp_path / "zz-project"}"', "complete": True},
            )
        ).json()
        assert quoted["path"] == str(tmp_path / "zz-project")
        assert quoted["filter"] == ""


@pytest.mark.asyncio
async def test_plan_handoff_creates_from_the_reviewed_native_revision(coding_app):
    app, headers = coding_app
    calls = []
    route = {"provider": "local", "model": "planner"}
    state = {
        "configuration": route,
        "info": {"id": "source", "cwd": "/project"},
        "plan": {"id": "plan", "revision": "rev", "status": "review_pending"},
    }

    class PlanRuntime(RuntimeDouble):
        async def command(
            self,
            method,
            params,
            *,
            expected_generation = None,
        ):
            calls.append((method, params, expected_generation))
            if method == "state":
                return state
            if method == "decide_plan":
                # As natively: the revision names the status, so saving changes it.
                state["plan"] = {"id": "plan", "revision": "saved", "status": "saved_stopped"}
                return {
                    "conversation_id": "source",
                    "plan_id": "plan",
                    "decision": "save_and_stop",
                    "request_id": None,
                }
            assert method == "create"
            return {"info": {"id": "destination", "cwd": "/project", "runtime_generation": 7}}

    app.state.coding_runtime = PlanRuntime()
    source = {
        "expected_route": route,
        "conversation_id": "source",
        "runtime_generation": 7,
        "plan_id": "plan",
        "revision": "rev",
    }
    target = {"provider": "local", "model": "builder", "mode": "build"}
    body = {"cwd": "/project", "plan_source": source, "configuration": target}
    async with httpx.AsyncClient(
        transport = httpx.ASGITransport(app = app), base_url = "http://test", headers = headers
    ) as client:
        state["configuration"] = {"provider": "cloud", "model": "planner"}
        assert (await client.post("/api/coding/conversations", json = body)).status_code == 409
        assert calls == [("state", {"conversation_id": "source"}, 7)]
        calls.clear()
        state["configuration"] = route
        response = await client.post("/api/coding/conversations", json = body)
        assert response.status_code == 201
        # The source's plan stops waiting: saved there, implemented in the fresh chat.
        assert calls == [
            ("state", {"conversation_id": "source"}, 7),
            ("create", {"cwd": "/project", "configuration": target}, 7),
            (
                "decide_plan",
                {
                    "conversation_id": "source",
                    "plan_id": "plan",
                    "revision": "rev",
                    "decision": "save_and_stop",
                },
                7,
            ),
            ("state", {"conversation_id": "source"}, 7),
        ]
        calls.clear()
        # A plan already saved is not saved again.
        state["plan"] = {"id": "plan", "revision": "rev", "status": "saved_stopped"}
        assert (await client.post("/api/coding/conversations", json = body)).status_code == 201
        assert [method for method, _, _ in calls] == ["state", "create"]
        calls.clear()
        for patch in ({"revision": "updated"}, {"clipped": True}, {"status": "implementing"}):
            state["plan"] = {"id": "plan", "revision": "rev", "status": "review_pending", **patch}
            assert (await client.post("/api/coding/conversations", json = body)).status_code == 409
        assert all(method == "state" for method, _, _ in calls)

        # Reopened, the source's saved plan names the chat implementing it; another revision does not.
        plans = [
            {"id": "plan", "revision": "rev", "status": "saved_stopped"},
            {"id": "plan", "revision": "later", "status": "saved_stopped"},
            {"id": "plan", "revision": "rev", "status": "implementing"},
        ]
        events = [{"type": "state", "state": {"plan": dict(plan)}} for plan in plans] + [
            {"type": "closed"}
        ]

        class Viewer:
            observation_epoch = "epoch"

            async def configure_local_serving(self, request):
                pass

            async def subscribe(
                self,
                conversation,
                *,
                expected_generation = None,
            ):
                queue = asyncio.Queue()
                for n, event in enumerate(events):
                    queue.put_nowait({"subscription": "view", "position": n, "event": event})
                return "view", queue

            async def unsubscribe(self, subscription):
                pass

        app.state.coding_runtime = Viewer()
        response = await client.get("/api/coding/conversations/source/events")
        seen = [
            json.loads(line[6:])["event"]
            for line in response.text.splitlines()
            if line.startswith("data: ")
        ]
        assert [event["state"]["plan"].get("implemented_in") for event in seen[:3]] == [
            "destination",
            None,
            None,
        ]


@pytest.mark.asyncio
async def test_a_plan_saved_by_its_handoff_names_the_chat_implementing_it(coding_app):
    app, headers = coding_app
    state = {
        "info": {"id": "source", "cwd": "/project"},
        "plan": {"id": "plan", "revision": "review_pending:f", "status": "review_pending"},
    }

    class PlanRuntime(RuntimeDouble):
        observation_epoch = "epoch"

        async def command(
            self,
            method,
            params,
            *,
            expected_generation = None,
        ):
            if method == "decide_plan":
                state["plan"] = {
                    "id": "plan",
                    "revision": "saved_stopped:f",
                    "status": "saved_stopped",
                }
                return {}
            if method == "state":
                return state
            return {"info": {"id": "destination", "cwd": "/project", "runtime_generation": 7}}

        async def subscribe(
            self,
            conversation,
            *,
            expected_generation = None,
        ):
            queue = asyncio.Queue()
            queue.put_nowait(
                {
                    "subscription": "view",
                    "position": 0,
                    "event": {"type": "state", "state": {"plan": dict(state["plan"])}},
                }
            )
            queue.put_nowait({"subscription": "view", "position": 1, "event": {"type": "closed"}})
            return "view", queue

        async def unsubscribe(self, subscription):
            pass

    app.state.coding_runtime = PlanRuntime()
    source = {
        "conversation_id": "source",
        "runtime_generation": 7,
        "plan_id": "plan",
        "revision": "review_pending:f",
    }
    body = {
        "cwd": "/project",
        "plan_source": source,
        "configuration": {"provider": "local", "model": "m", "mode": "build"},
    }
    async with httpx.AsyncClient(
        transport = httpx.ASGITransport(app = app), base_url = "http://test", headers = headers
    ) as client:
        assert (await client.post("/api/coding/conversations", json = body)).status_code == 201
        response = await client.get("/api/coding/conversations/source/events")
    seen = [
        json.loads(line[6:])["event"]
        for line in response.text.splitlines()
        if line.startswith("data: ")
    ]
    assert (
        seen[0]["state"]["plan"]["implemented_in"] == "destination"
    ), "the source shows where its plan is implemented"


@pytest.mark.asyncio
async def test_a_source_view_open_during_a_plan_handoff_reloads_to_name_the_chat_implementing_it(
    coding_app,
):
    app, headers = coding_app
    plan = {"id": "plan", "revision": "saved_stopped:f", "status": "saved_stopped"}
    views = []

    class PlanRuntime(RuntimeDouble):
        observation_epoch = "epoch"

        async def command(
            self,
            method,
            params,
            *,
            expected_generation = None,
        ):
            if method == "state":
                return {"info": {"id": "source", "cwd": "/project"}, "plan": plan}
            return {"info": {"id": "destination", "cwd": "/project", "runtime_generation": 7}}

        async def subscribe(
            self,
            conversation,
            *,
            expected_generation = None,
        ):
            queue = asyncio.Queue()
            queue.put_nowait(
                {
                    "subscription": "view",
                    "position": 0,
                    "event": {"type": "state", "state": {"plan": dict(plan)}},
                }
            )
            if views:
                queue.put_nowait(
                    {"subscription": "view", "position": 1, "event": {"type": "closed"}}
                )
            views.append(queue)
            return "view", queue

        async def unsubscribe(self, subscription):
            pass

    app.state.coding_runtime = PlanRuntime()
    source = {
        "conversation_id": "source",
        "runtime_generation": 7,
        "plan_id": "plan",
        "revision": "saved_stopped:f",
    }
    body = {
        "cwd": "/project",
        "plan_source": source,
        "configuration": {"provider": "local", "model": "m", "mode": "build"},
    }
    seen = lambda response: [
        json.loads(line[6:])["event"]
        for line in response.text.splitlines()
        if line.startswith("data: ")
    ]
    async with httpx.AsyncClient(
        transport = httpx.ASGITransport(app = app), base_url = "http://test", headers = headers
    ) as client:
        watching = asyncio.create_task(client.get("/api/coding/conversations/source/events"))
        while not (views and views[0].empty()):
            await asyncio.sleep(0.01)
        assert (await client.post("/api/coding/conversations", json = body)).status_code == 201
        before = seen(await asyncio.wait_for(watching, 5))
        assert [event["type"] for event in before] == ["state", "invalidated"]
        assert "implemented_in" not in before[0]["state"]["plan"]
        after = seen(await client.get("/api/coding/conversations/source/events"))
    assert (
        after[0]["state"]["plan"]["implemented_in"] == "destination"
    ), "the reloaded view names the implementing chat"


@pytest.mark.asyncio
async def test_a_running_requests_start_reaches_the_browser_as_time_elapsed(coding_app):
    import time

    app, headers = coding_app
    started = time.time_ns() // 1_000_000 - 5_000
    running = {
        "execution": {"started_at_ms": started, "duration_ms": None},
        "last_response": {"output_tokens": 812, "duration_ms": 9400},
    }
    finished = {
        "execution": {"started_at_ms": started, "duration_ms": 552_000},
        "last_response": None,
    }
    events = [
        {"type": "start", "state": {"usage": running}},
        {"type": "usage", "usage": running, "compression": None},
        {"type": "state", "state": {"usage": finished}},
        {"type": "usage", "usage": {"execution": {"started_at_ms": None, "duration_ms": None}}},
        {"type": "usage", "usage": {"execution": None, "last_response": None}},
    ]
    items = [
        {"subscription": "view", "position": n, "event": event} for n, event in enumerate(events)
    ]
    items.append({"subscription": "view", "position": len(items), "event": {"type": "closed"}})

    class Runtime:
        observation_epoch = "epoch"

        async def configure_local_serving(self, request):
            pass

        async def subscribe(
            self,
            conversation,
            *,
            expected_generation = None,
        ):
            queue = asyncio.Queue()
            for item in items:
                queue.put_nowait(json.loads(json.dumps(item)))
            return "view", queue

        async def unsubscribe(self, subscription):
            pass

    app.state.coding_runtime = Runtime()
    async with httpx.AsyncClient(
        transport = httpx.ASGITransport(app = app), base_url = "http://test", headers = headers
    ) as client:
        response = await client.get("/api/coding/conversations/saved/events")
    observed = [
        json.loads(line[6:])["event"]
        for line in response.text.splitlines()
        if line.startswith("data: ")
    ]
    elapsed = [
        observed[0]["state"]["usage"]["execution"].pop("elapsed_ms"),
        observed[1]["usage"]["execution"].pop("elapsed_ms"),
    ]
    assert all(5_000 <= value < 65_000 for value in elapsed), elapsed
    assert (
        observed[:-1] == events
    ), "Only a running request gains elapsed time; nothing else changes"

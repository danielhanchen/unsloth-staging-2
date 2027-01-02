# SPDX-License-Identifier: AGPL-3.0-only
from __future__ import annotations

import asyncio
import json
from types import SimpleNamespace

import httpx
import pytest

from core import coding_commit_message as commit
from .test_coding import RuntimeDouble, coding_app  # noqa: F401  Reuse the isolated authenticated app fixture.

PATH = "/api/coding/conversations/exact-id/commit-message"


def plugin(files, patch_text):
    """A git-workspace double that records every operation it receives."""
    operations = []

    async def git(operation):
        operations.append(operation)
        if operation["op"] == "changes":
            return {
                "files": files,
                "total": len(files),
                "base": "base",
                "additions": 0,
                "deletions": 0,
                "next_offset": None,
            }
        text = patch_text(operation["path"])
        if text is None:
            return {"kind": "binary", "path": operation["path"], "base": "base"}
        return {
            "kind": "text",
            "text": text,
            "revision": "r",
            "path": operation["path"],
            "base": "base",
        }

    return git, operations


def model(reply):
    prompts = []

    async def complete(messages):
        prompts.append(messages)
        return reply

    return complete, prompts


def modified(
    path,
    additions = 1,
    deletions = 0,
):
    return {"path": path, "status": "modified", "additions": additions, "deletions": deletions}


@pytest.mark.asyncio
async def test_oversized_diff_is_cut_names_every_file_and_says_so():
    files = [modified(f"src/module_{index}.py", 300) for index in range(30)]
    git, operations = plugin(
        files, lambda path: f"diff --git a/{path} b/{path}\n" + "+line\n" * 1800
    )
    complete, prompts = model("Refactor modules")

    result = await commit.write(git, complete, "task")

    assert result == {"status": "ok", "title": "Refactor modules", "body": ""}
    patches = [operation for operation in operations if operation["op"] == "patch"]
    assert 0 < len(patches) <= commit.MAX_PATCH_FILES
    user = prompts[0][-1]["content"]
    listed, diff = user.split("\n\nDiff:\n", 1)
    assert all(file["path"] in listed for file in files)
    diff, note = diff.split("\n\nNote: ", 1)
    assert len(diff.encode("utf-8")) <= commit.MAX_DIFF_BYTES + len(patches)
    assert "incomplete" in note


@pytest.mark.asyncio
async def test_small_diff_is_sent_whole_without_a_truncation_note():
    files = [
        modified("app.py", 1, 1),
        {"path": "notes.md", "status": "untracked", "additions": 2, "deletions": 0},
    ]
    git, operations = plugin(files, lambda path: f"patch of {path}\n")
    complete, prompts = model("Add notes\n\nExplain the app.")

    result = await commit.write(git, complete, "uncommitted")

    assert result == {"status": "ok", "title": "Add notes", "body": "Explain the app."}
    assert [(op["op"], op.get("path"), op.get("untracked")) for op in operations] == [
        ("changes", None, None),
        ("patch", "app.py", False),
        ("patch", "notes.md", True),
    ]
    assert all(op["comparison"] == "uncommitted" for op in operations)
    user = prompts[0][-1]["content"]
    assert "patch of app.py" in user and "patch of notes.md" in user
    assert "incomplete" not in user


@pytest.mark.asyncio
async def test_binary_file_is_named_and_marks_the_diff_incomplete():
    git, _ = plugin(
        [modified("logo.png", None, None), modified("app.py")],
        lambda path: None if path == "logo.png" else "patch\n",
    )
    complete, prompts = model("Update logo")

    await commit.write(git, complete, "task")

    user = prompts[0][-1]["content"]
    assert "logo.png: binary file, not shown" in user and "incomplete" in user


@pytest.mark.asyncio
async def test_no_changes_is_empty_and_never_calls_the_model():
    git, operations = plugin([], lambda path: "unused")
    complete, prompts = model("unused")

    assert await commit.write(git, complete, "task") == {"status": "empty"}
    assert prompts == [] and len(operations) == 1


@pytest.mark.asyncio
async def test_unusable_model_reply_is_a_typed_failure():
    git, _ = plugin([modified("app.py")], lambda path: "patch\n")
    complete, _ = model("")

    result = await commit.write(git, complete, "task")

    assert result["status"] == "failed" and result["message"]


@pytest.mark.parametrize(
    "reply,expected",
    [
        (
            "Add resume support\n\nResume downloads after a dropped connection.\n",
            ("Add resume support", "Resume downloads after a dropped connection."),
        ),
        ("```\nFix crash on empty input\n```", ("Fix crash on empty input", "")),
        ("\n\n  # Update the docs.  \n", ("Update the docs", "")),
        (
            '"Rename the loader"\n\nFirst line.\n\nSecond paragraph.',
            ("Rename the loader", "First line.\n\nSecond paragraph."),
        ),
        ("", None),
        ("```\n\n```", None),
    ],
)
def test_reply_is_parsed_into_one_line_title_and_optional_body(reply, expected):
    assert commit.parse_reply(reply) == expected


def test_long_title_is_cut_at_a_word_within_the_limit():
    title, body = commit.parse_reply(
        "Make the download worker resume partial files after the connection drops mid transfer\nbody"
    )

    assert len(title) <= commit.TITLE_LIMIT
    assert title == "Make the download worker resume partial files after the connection drops"
    assert body == "body"


def native(state, operations):
    class Runtime(RuntimeDouble):
        local_serving = SimpleNamespace(key = "serving-key", subject = "unsloth")

        async def command(
            self,
            method,
            params,
            *,
            expected_generation = None,
        ):
            if method == "state":
                return {
                    "configuration": {
                        "provider": "studio-local",
                        "model": "local-abc",
                        "reasoning": None,
                        "mode": "build",
                    },
                    "active_request": None,
                    **state,
                }
            assert method == "command" and params["name"] == "dev.mimir.git-workspace:git-workspace"
            operations.append(params)
            operation = json.loads(params["tail"])
            if operation["op"] == "changes":
                text = {"files": [modified("app.py")], "total": 1, "base": "b", "next_offset": None}
            else:
                text = {
                    "kind": "text",
                    "text": "patch\n",
                    "revision": "r",
                    "path": "app.py",
                    "base": "b",
                }
            return {
                "conversation_id": params["conversation_id"],
                "operation_id": params["operation_id"],
                "outcome": "display",
                "text": json.dumps(text),
                "clipped": False,
            }

    return Runtime()


def forbid_model(monkeypatch):
    async def complete(*_):
        raise AssertionError("the model must not be called")

    monkeypatch.setattr(commit, "complete", complete)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "state,loaded",
    [
        (
            {
                "configuration": {
                    "provider": "openai",
                    "model": "gpt",
                    "reasoning": None,
                    "mode": "build",
                }
            },
            "api-model",
        ),
        ({}, None),
    ],
)
async def test_no_loaded_local_model_is_unavailable_without_reading_git_or_the_model(
    coding_app, monkeypatch, state, loaded
):
    app, headers = coding_app
    operations = []
    app.state.coding_runtime = native(state, operations)

    async def loaded_model(model_id, subject):
        return loaded

    monkeypatch.setattr(commit, "loaded_model", loaded_model)
    forbid_model(monkeypatch)
    async with httpx.AsyncClient(
        transport = httpx.ASGITransport(app = app), base_url = "http://test", headers = headers
    ) as client:
        response = await client.post(PATH, json = {"comparison": "task"})

    assert response.status_code == 200
    assert response.json()["status"] == "unavailable" and response.json()["message"]
    assert operations == []


@pytest.mark.asyncio
async def test_without_local_serving_is_unavailable(coding_app, monkeypatch):
    app, headers = coding_app
    runtime = native({}, [])
    runtime.local_serving = None
    app.state.coding_runtime = runtime
    forbid_model(monkeypatch)
    async with httpx.AsyncClient(
        transport = httpx.ASGITransport(app = app), base_url = "http://test", headers = headers
    ) as client:
        response = await client.post(PATH, json = {"comparison": "task"})

    assert response.json()["status"] == "unavailable"


@pytest.mark.asyncio
async def test_agent_mid_turn_is_busy_without_reading_git_or_the_model(coding_app, monkeypatch):
    app, headers = coding_app
    operations = []
    app.state.coding_runtime = native({"active_request": "request-1"}, operations)
    forbid_model(monkeypatch)
    async with httpx.AsyncClient(
        transport = httpx.ASGITransport(app = app), base_url = "http://test", headers = headers
    ) as client:
        response = await client.post(PATH, json = {"comparison": "uncommitted"})

    assert response.json()["status"] == "busy" and response.json()["message"]
    assert operations == []


@pytest.mark.asyncio
async def test_draft_uses_the_conversation_model_and_unique_git_operations(coding_app, monkeypatch):
    app, headers = coding_app
    operations, calls = [], []
    app.state.coding_runtime = native({}, operations)

    async def loaded_model(model_id, subject):
        assert model_id == "local-abc"
        return "repo/model:Q4_K_M"

    async def complete(origin, key, model, messages):
        calls.append((key, model))
        return "Fix the app\n\nHandle empty input."

    monkeypatch.setattr(commit, "loaded_model", loaded_model)
    monkeypatch.setattr(commit, "complete", complete)
    async with httpx.AsyncClient(
        transport = httpx.ASGITransport(app = app), base_url = "http://test", headers = headers
    ) as client:
        response = await client.post(PATH, json = {"comparison": "task"})
        invalid = await client.post(PATH, json = {"comparison": "staged"})

    assert response.json() == {
        "status": "ok",
        "title": "Fix the app",
        "body": "Handle empty input.",
    }
    assert calls == [("serving-key", "repo/model:Q4_K_M")]
    assert len({params["operation_id"] for params in operations}) == len(operations) == 2
    assert invalid.status_code == 422


@pytest.mark.asyncio
@pytest.mark.parametrize("disconnect", [True, False], ids = ["client", "server"])
async def test_cancelling_a_commit_draft_stops_the_model(coding_app, monkeypatch, disconnect):
    app, headers = coding_app
    app.state.coding_runtime = native({}, [])
    started, cancelled = asyncio.Event(), asyncio.Event()

    async def loaded_model(model_id, subject):
        return "repo/model"

    async def complete(*_):
        started.set()
        try:
            await asyncio.Event().wait()
        except asyncio.CancelledError:
            cancelled.set()
            raise

    monkeypatch.setattr(commit, "loaded_model", loaded_model)
    monkeypatch.setattr(commit, "complete", complete)
    body = json.dumps({"comparison": "task"}).encode()
    delivered = False

    async def receive():
        nonlocal delivered
        if not delivered:
            delivered = True
            return {"type": "http.request", "body": body, "more_body": False}
        if not disconnect:
            await asyncio.Event().wait()
        await started.wait()
        return {"type": "http.disconnect"}

    sent = []

    async def send(message):
        sent.append(message)

    scope = {
        "type": "http",
        "asgi": {"version": "3.0"},
        "http_version": "1.1",
        "method": "POST",
        "scheme": "http",
        "path": PATH,
        "raw_path": PATH.encode(),
        "root_path": "",
        "query_string": b"",
        "server": ("127.0.0.1", 8888),
        "client": ("127.0.0.1", 50000),
        "headers": [(name.lower().encode(), value.encode()) for name, value in headers.items()]
        + [(b"content-type", b"application/json")],
    }
    handler = asyncio.create_task(app(scope, receive, send))
    if disconnect:
        await asyncio.wait_for(handler, timeout = 5)
        assert sent[0]["status"] == 499
    else:
        try:
            await asyncio.wait_for(started.wait(), timeout = 5)
        finally:
            handler.cancel()
            with pytest.raises(asyncio.CancelledError):
                await asyncio.wait_for(handler, timeout = 5)
        assert not sent
    assert cancelled.is_set()

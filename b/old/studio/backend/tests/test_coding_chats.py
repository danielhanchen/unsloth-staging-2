# SPDX-License-Identifier: AGPL-3.0-only
"""Studio's per-account Coding chat list: saved chat metadata."""

from __future__ import annotations

import asyncio
import json
import time

import httpx
import pytest

from auth import storage
from auth.authentication import create_access_token
from .test_coding import RuntimeDouble, coding_app  # Reuse the isolated authenticated app fixture.

DEFAULT = {
    "title": None,
    "pinned": False,
    "archived": False,
    "unread": False,
    "seen_at": None,
    "plan_handoff": None,
}
LIST = "/api/coding/conversations"


def meta(conversation_id: str) -> str:
    return f"{LIST}/{conversation_id}/meta"


def client(app, headers) -> httpx.AsyncClient:
    return httpx.AsyncClient(
        transport = httpx.ASGITransport(app = app), base_url = "http://test", headers = headers
    )


class ListedChats(RuntimeDouble):
    async def command(
        self,
        method,
        params,
        *,
        expected_generation = None,
    ):
        assert method == "list"
        return {
            "sessions": [
                {"id": conversation_id, "cwd": "/project", "title": "Native title", "live": False}
                for conversation_id in ("first", "second")
            ],
            "next_cursor": None,
        }


async def listed_meta(chats: httpx.AsyncClient) -> dict:
    response = await chats.get(LIST)
    assert response.status_code == 200
    return {row["id"]: row["meta"] for row in response.json()["conversations"]}


@pytest.fixture
def chats_app(coding_app, monkeypatch):
    from routes import coding

    app, owner = coding_app
    monkeypatch.setattr(coding, "runtime_for", lambda app: app.state.coding_runtime)
    app.state.coding_runtime = ListedChats()
    key, _ = storage.create_api_key("unsloth", "owner key")
    return app, owner, {"Authorization": "Bearer " + key}


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "method,path,body",
    [
        ("PATCH", "/conversations/first/meta", {"pinned": True}),
    ],
)
async def test_chat_routes_require_studio_auth(chats_app, method, path, body):
    app, _, _ = chats_app
    async with client(app, {}) as anonymous:
        for headers in ({}, {"Authorization": "Bearer invalid"}):
            response = await anonymous.request(
                method, "/api/coding" + path, json = body, headers = headers
            )
            assert response.status_code in (401, 403)


@pytest.mark.asyncio
async def test_listed_chats_carry_default_meta_until_the_account_saves_some(chats_app):
    app, owner, _ = chats_app
    async with client(app, owner) as chats:
        listed = (await chats.get(LIST)).json()["conversations"]
        assert [(row["id"], row["cwd"], row["title"], row["meta"]) for row in listed] == [
            ("first", "/project", "Native title", DEFAULT),
            ("second", "/project", "Native title", DEFAULT),
        ]
        saved = await chats.patch(meta("first"), json = {"title": "Release notes", "pinned": True})
        assert saved.status_code == 200
        assert saved.json() == {**DEFAULT, "title": "Release notes", "pinned": True}
        assert await listed_meta(chats) == {"first": saved.json(), "second": DEFAULT}
        assert [row["title"] for row in (await chats.get(LIST)).json()["conversations"]] == [
            "Native title"
        ] * 2


@pytest.mark.asyncio
async def test_a_chat_in_a_linked_worktree_belongs_to_the_project_of_its_repository(
    chats_app, tmp_path
):
    import subprocess

    app, owner, _ = chats_app
    repo, task, bare = (
        tmp_path / "textkit",
        tmp_path / ".textkit.mimir-worktrees" / "v2-goal",
        tmp_path / "bare.git",
    )
    git = [
        "git",
        "-c",
        "user.name=Fixture",
        "-c",
        "user.email=fixture@invalid",
        "-c",
        "commit.gpgsign=false",
    ]
    subprocess.run([*git, "init", "-q", "-b", "main", str(repo)], check = True)
    subprocess.run(
        [*git, "-C", str(repo), "commit", "-q", "--allow-empty", "-m", "base"], check = True
    )
    subprocess.run(
        [*git, "-C", str(repo), "worktree", "add", "-q", "-b", "task", str(task)], check = True
    )
    subprocess.run([*git, "clone", "-q", "--bare", str(repo), str(bare)], check = True)
    subprocess.run(
        [*git, "-C", str(bare), "worktree", "add", "-q", str(tmp_path / "from-bare"), "main"],
        check = True,
    )
    cwds = {
        "main": str(repo),
        "task": str(task),
        "from-bare": str(tmp_path / "from-bare"),
        "plain": str(tmp_path),
    }

    class Checkouts(RuntimeDouble):
        async def command(
            self,
            method,
            params,
            *,
            expected_generation = None,
        ):
            return {
                "sessions": [
                    {"id": key, "cwd": cwd, "title": None, "live": False}
                    for key, cwd in cwds.items()
                ],
                "next_cursor": None,
            }

    app.state.coding_runtime = Checkouts()
    async with client(app, owner) as chats:
        listed = (await chats.get(LIST)).json()["conversations"]
    assert {row["id"]: row["project"] for row in listed} == {
        "main": str(repo),
        "task": str(repo),
        "from-bare": cwds["from-bare"],
        "plain": str(tmp_path),
    }
    assert {
        row["id"]: row["cwd"] for row in listed
    } == cwds, "the chat still works in its own checkout"


@pytest.mark.asyncio
async def test_meta_changes_are_validated_before_anything_is_saved(chats_app):
    app, owner, _ = chats_app
    async with client(app, owner) as chats:
        for body in (
            {},
            {"color": "red"},
            {"title": "   "},
            {"title": "two\nlines"},
            {"title": "one two"},
            {"title": "x" * 161},
            {"title": 5},
            {"seen": False},
            {"seen": None},
            {"pinned": None},
            {"pinned": "true"},
            {"unread": 1},
            {"pinned": True, "color": "red"},
        ):
            assert (await chats.patch(meta("first"), json = body)).status_code == 422, body
        for body in ({}, {"title": "   "}, {"title": "two\nlines"}, {"title": "x" * 161}):
            detail = (await chats.patch(meta("first"), json = body)).json()["detail"]
            assert isinstance(detail, str) and detail, body
        for conversation_id in ("x" * 129, "tab%09id", "nul%00id"):
            response = await chats.patch(meta(conversation_id), json = {"pinned": True})
            assert response.status_code == 422 and isinstance(
                response.json()["detail"], str
            ), conversation_id
        assert await listed_meta(chats) == {"first": DEFAULT, "second": DEFAULT}
        longest = await chats.patch(meta("x" * 128), json = {"title": "  " + "x" * 160 + "  "})
        assert longest.status_code == 200 and longest.json()["title"] == "x" * 160


@pytest.mark.asyncio
async def test_clearing_fields_restores_defaults(chats_app):
    app, owner, _ = chats_app
    async with client(app, owner) as chats:
        await chats.patch(
            meta("first"),
            json = {"title": "Renamed", "pinned": True, "archived": True, "unread": True},
        )
        cleared = await chats.patch(meta("first"), json = {"title": None})
        assert cleared.json() == {**DEFAULT, "pinned": True, "archived": True, "unread": True}
        reset = await chats.patch(
            meta("first"), json = {"pinned": False, "archived": False, "unread": False}
        )
        assert reset.json() == DEFAULT
        assert await listed_meta(chats) == {"first": DEFAULT, "second": DEFAULT}


@pytest.mark.asyncio
async def test_seen_stamps_server_time_and_unread_round_trips(chats_app):
    app, owner, _ = chats_app
    async with client(app, owner) as chats:
        before = time.time_ns() // 1_000_000
        seen = (await chats.patch(meta("first"), json = {"seen": True})).json()
        after = time.time_ns() // 1_000_000
        assert before <= seen["seen_at"] <= after
        assert seen == {**DEFAULT, "seen_at": seen["seen_at"]}
        unread = await chats.patch(meta("first"), json = {"unread": True})
        assert unread.json() == {**seen, "unread": True}
        assert (await listed_meta(chats))["first"] == unread.json()
        read = await chats.patch(meta("first"), json = {"unread": False})
        assert read.json() == seen


@pytest.mark.asyncio
async def test_adding_an_account_keeps_owner_history_private_and_available(chats_app):
    app, owner, key = chats_app
    async with client(app, owner) as chats:
        mine = {**DEFAULT, "title": "Owner name", "pinned": True, "unread": True}
        response = await chats.patch(
            meta("first"), json = {"title": "Owner name", "pinned": True, "unread": True}
        )
        assert response.json() == mine
    storage.create_initial_user(
        "alice", "isolated-test-password", "isolated-managed-secret-long-enough"
    )
    alice = {"Authorization": "Bearer " + create_access_token("alice")}
    for headers in key, alice:
        async with client(app, headers) as refused:
            assert (await refused.get(LIST)).status_code == 403
            response = await refused.patch(meta("first"), json = {"archived": True})
            assert response.status_code == 403
            assert response.headers["X-Mimir-Access-Revoked"] == "true"
    async with client(app, owner) as chats:
        assert (await listed_meta(chats))["first"] == mine


@pytest.mark.asyncio
async def test_concurrent_changes_on_one_account_all_land(chats_app, monkeypatch):
    from core import coding_chats

    app, owner, _ = chats_app
    read_setting = coding_chats.get_app_setting

    def read_then_pause(*args):
        value = read_setting(*args)
        time.sleep(0.05)
        return value

    monkeypatch.setattr(coding_chats, "get_app_setting", read_then_pause)
    async with client(app, owner) as chats:
        responses = await asyncio.gather(
            chats.patch(meta("first"), json = {"title": "Concurrent"}),
            chats.patch(meta("first"), json = {"pinned": True}),
            chats.patch(meta("second"), json = {"archived": True}),
        )
        assert [response.status_code for response in responses] == [200] * 3
        assert await listed_meta(chats) == {
            "first": {**DEFAULT, "title": "Concurrent", "pinned": True},
            "second": {**DEFAULT, "archived": True},
        }


@pytest.mark.asyncio
async def test_only_the_owner_reveals_an_existing_project_folder(chats_app, monkeypatch, tmp_path):
    from utils.paths import file_manager, path_utils

    app, owner, key = chats_app
    revealed = []
    monkeypatch.setattr(file_manager, "file_manager_kind", lambda: "files")
    monkeypatch.setattr(
        path_utils,
        "reveal_in_file_manager",
        lambda path, expect_dir = False: revealed.append((path, expect_dir)),
    )
    async with client(app, owner) as owner_chats, client(app, key) as api_caller:
        refused = await api_caller.post("/api/coding/projects/reveal", json = {"path": str(tmp_path)})
        assert refused.status_code == 403 and revealed == []
        opened = await owner_chats.post("/api/coding/projects/reveal", json = {"path": str(tmp_path)})
        assert opened.status_code == 200 and revealed == [(tmp_path, True)]

        def missing(path, expect_dir = False):
            raise FileNotFoundError(str(path))

        monkeypatch.setattr(path_utils, "reveal_in_file_manager", missing)
        gone = await owner_chats.post(
            "/api/coding/projects/reveal", json = {"path": str(tmp_path / "gone")}
        )
        assert gone.status_code == 404
        monkeypatch.setattr(file_manager, "file_manager_kind", lambda: None)
        headless = await owner_chats.post(
            "/api/coding/projects/reveal", json = {"path": str(tmp_path)}
        )
        assert headless.status_code == 503


class GitChats(RuntimeDouble):
    def __init__(self, replies):
        self.replies = replies
        self.tails = []

    async def command(
        self,
        method,
        params,
        *,
        expected_generation = None,
    ):
        assert method == "command" and params["name"] == "dev.mimir.git-workspace:git-workspace"
        self.tails.append(json.loads(params["tail"]))
        reply = self.replies.pop(0)
        if isinstance(reply, Exception):
            raise reply
        return {
            "conversation_id": params["conversation_id"],
            "operation_id": params["operation_id"],
            "outcome": "display",
            "text": json.dumps(reply),
            **(reply.pop("_reply", {}) if isinstance(reply, dict) else {}),
        }


async def git_summary(app, owner, replies):
    app.state.coding_runtime = runtime = GitChats(replies)
    async with client(app, owner) as chats:
        response = await chats.get(f"{LIST}/first/git-summary")
    assert response.status_code == 200
    return response.json(), runtime.tails


INSPECT = {"checkout": "/w", "branch": "fix/cache", "head": "a", "base": "b", "id": "cache"}


@pytest.mark.asyncio
async def test_git_summary_reads_branch_and_line_counts(chats_app):
    app, owner, _ = chats_app
    summary, tails = await git_summary(
        app, owner, [INSPECT, {"files": [], "total": 2, "additions": 42, "deletions": 8}]
    )
    assert summary == {"branch": "fix/cache", "additions": 42, "deletions": 8, "worktree": True}
    assert tails[1] == {"op": "changes", "comparison": "task", "offset": 0}
    summary, tails = await git_summary(
        app, owner, [{**INSPECT, "base": None}, {"files": [], "total": 0}]
    )
    assert summary == {
        "branch": "fix/cache",
        "additions": None,
        "deletions": None,
        "worktree": False,
    }
    assert tails[1]["comparison"] == "uncommitted"


@pytest.mark.asyncio
async def test_git_summary_is_null_when_git_cannot_be_read(chats_app):
    from core.coding_runtime import CodingRuntimeError
    app, owner, _ = chats_app
    for replies in (
        [CodingRuntimeError("not_found", "Not open.")],
        [{**INSPECT, "_reply": {"clipped": True}}],
        [{**INSPECT, "_reply": {"outcome": "handled"}}],
        [{**INSPECT, "_reply": {"text": "not json"}}],
        [{**INSPECT, "branch": 7}],
        [INSPECT, CodingRuntimeError("failed", "Git failed.")],
    ):
        summary, _ = await git_summary(app, owner, list(replies))
        assert summary is None, replies


class DeletableChats(RuntimeDouble):
    """A chat that is hosted (or not), with a task worktree whose removal answers `removal`.

    `elsewhere` keeps it open in another process; `gone` means it was already deleted;
    `failing` names a call ("close" or "delete") that answers `failed`."""

    def __init__(
        self,
        *,
        hosted = True,
        busy = False,
        worktree = True,
        removal = None,
        elsewhere = False,
        gone = False,
        failing = None,
    ):
        self.hosted, self.busy, self.worktree = hosted, busy, worktree
        self.elsewhere, self.gone, self.failing = elsewhere, gone, failing
        self.removal = removal or {"ok": True, "checkout": "/w"}
        self.calls = []

    async def command(
        self,
        method,
        params,
        *,
        expected_generation = None,
    ):
        from core.coding_runtime import CodingRuntimeError

        if method == "list":
            return {
                "sessions": [
                    {"id": conversation_id, "cwd": "/project", "title": "Native", "live": False}
                    for conversation_id in ("first", "second")
                    if not (self.gone and conversation_id == "first")
                ],
                "next_cursor": None,
            }
        if method == "command" and params["name"] != "dev.mimir.git-workspace:git-workspace":
            self.calls.append((params["name"], json.loads(params["tail"])))
            return {
                "conversation_id": params["conversation_id"],
                "operation_id": params["operation_id"],
                "outcome": "display",
                "text": params["tail"],
            }
        if method == "command":
            tail = json.loads(params["tail"])
            self.calls.append(
                tail["op"] if tail["op"] != "remove" else ("remove", tail["id"], tail["discard"])
            )
            result = (
                {**INSPECT, "base": "b" if self.worktree else None}
                if tail["op"] == "inspect"
                else self.removal
            )
            return {
                "conversation_id": params["conversation_id"],
                "operation_id": params["operation_id"],
                "outcome": "display",
                "text": result if isinstance(result, str) else json.dumps(result),
            }
        self.calls.append(method)
        if method == self.failing:
            raise CodingRuntimeError("failed", "Mimir could not complete the operation.")
        if method == "delete":
            if self.elsewhere:
                raise CodingRuntimeError(
                    "busy", "Conversation is open. Close it everywhere before deleting it."
                )
            if self.gone:
                raise CodingRuntimeError("not_found", "Project or conversation was not found.")
            self.gone = True
            return {"deleted": True}
        if (method == "state" and not self.hosted) or (method == "open" and self.gone):
            raise CodingRuntimeError("not_found", "Not open.")
        if method in ("state", "open"):
            self.hosted = True
            return {"active_request": "r1" if self.busy else None, "requests": []}
        return {"closed": True}


async def delete_chat(app, headers, runtime, body):
    app.state.coding_runtime = runtime
    async with client(app, headers) as chats:
        response = await chats.request("DELETE", f"{LIST}/first", json = body)
        listed = [row["id"] for row in (await chats.get(LIST)).json()["conversations"]]
    return response, listed


@pytest.mark.asyncio
async def test_deleting_a_chat_closes_it_and_deletes_its_history(chats_app):
    app, owner, key = chats_app
    async with client(app, owner) as chats:
        await chats.patch(meta("first"), json = {"pinned": True})
    runtime = DeletableChats()
    response, listed = await delete_chat(app, owner, runtime, {})
    assert response.status_code == 200 and response.json() == {"ok": True}
    assert listed == ["second"]
    assert runtime.calls == [
        "state",
        "close",
        "delete",
    ], "nothing but the delete changes the chat unless asked"
    async with client(app, key) as api_caller:
        assert (await api_caller.get(LIST)).status_code == 403
    runtime.gone = False
    async with client(app, owner) as chats:
        assert (await listed_meta(chats))[
            "first"
        ] == DEFAULT, "the deleted chat's saved metadata went with it"

    unopened = DeletableChats(hosted = False)
    response, _ = await delete_chat(app, owner, unopened, {})
    assert response.status_code == 200 and unopened.calls == [
        "state",
        "delete",
    ], "an unopened chat has nothing to close"


@pytest.mark.asyncio
async def test_api_keys_cannot_delete_a_chat_or_its_worktree(chats_app):
    app, owner, key = chats_app
    for body in ({}, {"remove_worktree": True}, {"remove_worktree": True, "discard": True}):
        runtime = app.state.coding_runtime = DeletableChats(hosted = False)
        async with client(app, key) as refused:
            response = await refused.request("DELETE", f"{LIST}/first", json = body)
            assert response.status_code == 403
        assert runtime.calls == [], "nothing reaches Mimir or Git"
        async with client(app, owner) as chats:
            assert list(await listed_meta(chats)) == ["first", "second"]


@pytest.mark.asyncio
async def test_a_chat_already_deleted_counts_as_deleted(chats_app):
    app, owner, _ = chats_app
    for body in ({}, {"remove_worktree": True}):
        runtime = DeletableChats(hosted = False, gone = True)
        response, listed = await delete_chat(app, owner, runtime, body)
        assert response.status_code == 200 and response.json() == {"ok": True}
        assert listed == ["second"] and "close" not in runtime.calls


@pytest.mark.asyncio
async def test_a_chat_open_in_another_process_is_not_deleted_and_says_so(chats_app):
    app, owner, _ = chats_app
    runtime = DeletableChats(elsewhere = True)
    response, listed = await delete_chat(app, owner, runtime, {})
    assert response.status_code == 200
    assert response.json()["ok"] is False and response.json()["code"] == "busy"
    assert "Close it there" in response.json()["message"]
    assert listed == ["first", "second"]
    assert runtime.calls == ["state", "close", "delete"], "the refused chat keeps its settings"


@pytest.mark.asyncio
async def test_deleting_with_its_worktree_removes_it_through_git_before_the_history(chats_app):
    app, owner, _ = chats_app
    runtime = DeletableChats(hosted = False)
    response, listed = await delete_chat(app, owner, runtime, {"remove_worktree": True})
    assert response.status_code == 200 and listed == ["second"]
    assert runtime.calls == [
        "state",
        "open",
        "inspect",
        ("remove", "cache", False),
        "close",
        "delete",
    ]


@pytest.mark.asyncio
async def test_uncommitted_work_is_kept_until_the_user_discards_it(chats_app):
    app, owner, _ = chats_app
    refusal = {
        "ok": False,
        "code": "uncommitted_changes",
        "message": "The worktree has uncommitted changes.",
    }
    runtime = DeletableChats(removal = refusal)
    response, listed = await delete_chat(app, owner, runtime, {"remove_worktree": True})
    assert response.status_code == 200 and response.json() == {
        "ok": False,
        **{k: refusal[k] for k in ("code", "message")},
    }
    assert (
        listed == ["first", "second"]
        and "close" not in runtime.calls
        and "delete" not in runtime.calls
    )

    discarding = DeletableChats()
    response, listed = await delete_chat(
        app, owner, discarding, {"remove_worktree": True, "discard": True}
    )
    assert response.status_code == 200 and listed == ["second"]
    assert ("remove", "cache", True) in discarding.calls
    assert response.json() == {"ok": True}


@pytest.mark.asyncio
async def test_removing_a_detached_worktree_names_the_commit_no_branch_holds(chats_app):
    app, owner, _ = chats_app
    runtime = DeletableChats(
        removal = {"ok": True, "checkout": "/w/cache", "unreferenced_head": "1a2b3c"}
    )
    response, _ = await delete_chat(app, owner, runtime, {"remove_worktree": True})
    assert response.json() == {"ok": True, "unreferenced_head": "1a2b3c"}


@pytest.mark.asyncio
async def test_a_chat_opened_only_to_remove_its_worktree_is_closed_whatever_stops_the_delete(
    chats_app,
):
    app, owner, _ = chats_app
    refusal = {
        "ok": False,
        "code": "uncommitted_changes",
        "message": "The worktree has uncommitted changes.",
    }
    for runtime, status in (
        (DeletableChats(hosted = False, removal = refusal), 200),
        (DeletableChats(hosted = False, worktree = False), 409),
        (DeletableChats(hosted = False, busy = True), 409),
        (DeletableChats(hosted = False, removal = "not json"), 502),
    ):
        response, listed = await delete_chat(app, owner, runtime, {"remove_worktree": True})
        assert response.status_code == status and listed == ["first", "second"]
        assert (
            runtime.calls[:2] == ["state", "open"] and runtime.calls[-1] == "close"
        ), runtime.calls
        assert "delete" not in runtime.calls


@pytest.mark.asyncio
async def test_a_chat_kept_after_its_worktree_was_removed_says_so_plainly(chats_app):
    app, owner, _ = chats_app
    for runtime, then in (
        (DeletableChats(failing = "close"), "The chat could not be deleted. Delete it again."),
        (DeletableChats(failing = "delete"), "The chat could not be deleted. Delete it again."),
        (
            DeletableChats(elsewhere = True),
            "The chat is open in another window or app, so it "
            "was not deleted. Close it there, then delete the chat again.",
        ),
    ):
        response, listed = await delete_chat(app, owner, runtime, {"remove_worktree": True})
        assert response.status_code == 200, response.text
        assert response.json() == {
            "ok": False,
            "code": "worktree_removed",
            "message": "The worktree was removed. " + then,
        }
        assert listed == ["first", "second"] and ("remove", "cache", False) in runtime.calls
    detached = DeletableChats(
        failing = "delete", removal = {"ok": True, "checkout": "/w", "unreferenced_head": "1a2b3c"}
    )
    response, _ = await delete_chat(app, owner, detached, {"remove_worktree": True})
    assert "1a2b3c, is on no branch" in response.json()["message"]


@pytest.mark.asyncio
async def test_a_working_chat_or_one_without_a_worktree_is_not_deleted(chats_app):
    app, owner, _ = chats_app
    for runtime, body in (
        (DeletableChats(busy = True), {}),
        (DeletableChats(worktree = False), {"remove_worktree": True}),
    ):
        response, listed = await delete_chat(app, owner, runtime, body)
        assert response.status_code == 409 and isinstance(response.json()["detail"], str)
        assert (
            listed == ["first", "second"]
            and "close" not in runtime.calls
            and "delete" not in runtime.calls
        )
    for body in ({"remove_worktree": "yes"}, {"purge": True}):
        response, _ = await delete_chat(app, owner, DeletableChats(), body)
        assert response.status_code == 422

# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""Only the signed-in installation owner may reach native Code."""

import asyncio
import io
import json
import uuid

from utils.account_context import current_account

from .factory_base import Factory, seeder
from .seed import SENTINEL

CONVERSATION_ID = "matrix-conversation"


def _conversation(
    body = None,
    *,
    success = 200,
    **kwargs,
):
    # The owner exercises the same operation with and without managed accounts.
    return Factory(
        "coding-conversation",
        body,
        success = success,
        owner = (success,),
        right = (403,),
        wrong = (403,),
        reason = "Code requires the signed-in installation owner.",
        **kwargs,
    )


@seeder("coding-conversation")
def seed_conversation(account) -> dict[str, str]:
    from storage import studio_db
    from utils.account_context import run_as

    # Finish the existing account's ordinary schema setup before taking the matrix
    # snapshot; authentication may initialize it on first access.
    assert run_as(account, studio_db.list_chat_threads) == []
    return {"conversation_id": CONVERSATION_ID}


class NativeCodingBoundary:
    def __init__(self):
        self.observation_epoch = uuid.uuid4().hex
        self.subjects = []
        self.operations = []
        self.released = []

    def assert_owner_response(self, key, response):
        fragment = FACTORIES[key].fragment
        if fragment:
            assert fragment in response.text
        operations = native_operations(key)
        assert self.subjects == ["unsloth"] * len(operations)
        assert self.operations == operations
        assert self.released == (["matrix-view-1"] if operations == ["view"] else [])

    async def configure_local_serving(self, request):
        pass

    local_serving = None

    async def command(
        self,
        method,
        params,
        *,
        expected_generation = None,
    ):
        assert params["conversation_id"] == CONVERSATION_ID
        # Git reads are best effort and go without a generation.
        fenced = (
            method in GENERATION_METHODS
            and params.get("name") != "dev.mimir.git-workspace:git-workspace"
        )
        assert expected_generation == (1 if fenced else None)
        self.subjects.append(current_account().username)
        self.operations.append(method)
        if method == "open":
            assert params == {"conversation_id": CONVERSATION_ID}
            return {"info": {"id": CONVERSATION_ID, "title": SENTINEL, "cwd": "/project"}}
        assert any(method in native_operations(key) for key in NATIVE_OPERATIONS)
        if method == "state":
            return {"configuration": {"provider": SENTINEL}, "active_request": None, "requests": []}
        if method == "terminals":
            return {
                "conversation_id": CONVERSATION_ID,
                "terminals": [
                    {"launch_id": "matrix-launch", "command": SENTINEL, "status": "completed"}
                ],
            }
        if params.get("name") == "studio.sandbox-terminal:permissions":
            return {
                "conversation_id": CONVERSATION_ID,
                "operation_id": params["operation_id"],
                "outcome": "display",
                "text": json.dumps(
                    {"terminal": "ask", "edits": "allow", "allow_edits_until_goal_ends": False}
                ),
            }
        # Authorization-only response, not a claim about native execution.
        # Full native result shapes are asserted in the focused coding tests.
        return {"title": SENTINEL, "mode": SENTINEL}

    async def public_entry(self, conversation_id, *, cut, entry_id, expected_generation):
        assert conversation_id == CONVERSATION_ID
        assert expected_generation == 1
        assert (cut, entry_id) == ({"journal": "root", "leaf": None}, "matrix-entry")
        self.subjects.append(current_account().username)
        self.operations.append("public_entry")
        return io.BytesIO(json.dumps({"title": SENTINEL}, ensure_ascii = False).encode("utf-8"))

    def release_content(self, content):
        content.close()

    async def subscribe(self, conversation_id, *, expected_generation):
        assert expected_generation == 1
        assert conversation_id == CONVERSATION_ID
        self.subjects.append(current_account().username)
        self.operations.append("view")
        subscription = f"matrix-view-{len(self.subjects)}"
        queue = asyncio.Queue()
        queue.put_nowait({"position": 1, "event": {"type": "closed", "title": SENTINEL}})
        return subscription, queue

    async def unsubscribe(self, subscription):
        self.released.append(subscription)


FACTORIES = {
    "routes.coding_connections:GET:/{connection_id}/v1/models": Factory(
        "coding-conversation",
        extra_params = {"connection_id": "hosted"},
        success = 403,
        owner = (403,),
        wrong = (403,),
        deactivated = (403,),
        reason = "Only a live Coding runtime capability lists a connection's models.",
    ),
    "routes.coding_connections:POST:/{connection_id}/v1/chat/completions": Factory(
        "coding-conversation",
        {"model": "my-model", "messages": [], "stream": True},
        extra_params = {"connection_id": "hosted"},
        success = 403,
        owner = (403,),
        wrong = (403,),
        deactivated = (403,),
        reason = "Only a live Coding runtime capability admits a connection request.",
    ),
    "routes.coding_connections:POST:/{connection_id}/v1/responses": Factory(
        "coding-conversation",
        {"model": "my-model", "input": "matrix", "stream": True},
        extra_params = {"connection_id": "hosted"},
        success = 403,
        owner = (403,),
        wrong = (403,),
        deactivated = (403,),
        reason = "Only a live Coding runtime capability admits a connection request.",
    ),
    "routes.coding:POST:/conversations/{conversation_id}/open": _conversation(fragment = SENTINEL),
    "routes.coding:GET:/conversations/{conversation_id}/events": _conversation(
        # SSE carries raw JSON text, unlike FastAPI's decoded Unicode JSON body.
        fragment = json.dumps(SENTINEL)[1:-1],
    ),
    "routes.coding:POST:/conversations/{conversation_id}/public-entry": _conversation(
        {"cut": {"journal": "root", "leaf": None}, "entry_id": "matrix-entry"},
        fragment = SENTINEL,
    ),
    "routes.coding:DELETE:/conversations/{conversation_id}": _conversation(
        {"remove_worktree": False, "discard": False},
    ),
    "routes.coding:PATCH:/conversations/{conversation_id}/meta": _conversation(
        {"title": "My chat"},
        fragment = "My chat",
    ),
}

# The route table stays explicit: adding a new coding endpoint must still fail
# the matrix completeness assertion until its authenticated actor cases exist.
NATIVE_OPERATIONS = {
    "routes.coding:PATCH:/conversations/{conversation_id}/meta": (),
    "routes.coding:POST:/conversations/{conversation_id}/open": "open",
    "routes.coding:GET:/conversations/{conversation_id}/events": "view",
    "routes.coding:POST:/conversations/{conversation_id}/public-entry": "public_entry",
    # An open chat is closed before Mimir deletes it.
    "routes.coding:DELETE:/conversations/{conversation_id}": ("state", "close", "delete"),
}


def native_operations(key: str) -> list[str]:
    """The Mimir calls one admitted request to this route makes, in order."""
    operations = NATIVE_OPERATIONS[key]
    return [operations] if isinstance(operations, str) else list(operations)


GENERATION_METHODS = {
    "configure",
    "prompt",
    "cancel",
    "withdraw",
    "answer",
    "decide_plan",
    "change_goal",
    "command",
    "read_entries",
    "message_child",
    "stop_child",
    "terminals",
    "stop_terminal",
}
# These routes reshape Mimir's reply, so its text does not come back to the browser.
_RESHAPED = {"commit-message", "git-summary", "permissions"}

for method, suffix, operation, body, params, success in (
    (
        "GET",
        "children/{handle}/attempts/{attempt}",
        "child_detail",
        None,
        {"handle": "matrix-child", "attempt": "1"},
        200,
    ),
    ("GET", "commands", "commands", None, {}, 200),
    ("GET", "git-summary", "command", None, {}, 200),
    ("GET", "permissions", "command", None, {}, 200),
    ("GET", "terminals", "terminals", None, {}, 200),
    (
        "GET",
        "commands/{operation_id}",
        "command_receipt",
        None,
        {"operation_id": "matrix-operation"},
        200,
    ),
    ("GET", "files", "files", None, {}, 200),
    ("GET", "models", "models", None, {}, 200),
    ("GET", "overlap", "overlap", None, {}, 200),
    ("GET", "skills", "skills", None, {}, 200),
    ("GET", "subagents", "subagents", None, {}, 200),
    (
        "POST",
        "children/{handle}/attempts/{attempt}/messages",
        "message_child",
        {"text": "matrix message"},
        {"handle": "matrix-child", "attempt": "1"},
        202,
    ),
    (
        "POST",
        "children/{handle}/attempts/{attempt}/stop",
        "stop_child",
        None,
        {"handle": "matrix-child", "attempt": "1"},
        202,
    ),
    (
        "POST",
        "commands",
        "command",
        {"operation_id": "matrix-operation", "name": "compress", "tail": ""},
        {},
        200,
    ),
    ("POST", "commit-message", "state", {"comparison": "task"}, {}, 200),
    (
        "POST",
        "configuration",
        "configure",
        {"provider": "matrix-provider", "model": "matrix-model"},
        {},
        200,
    ),
    ("POST", "entries", "read_entries", {"cut": {"journal": "root", "leaf": None}}, {}, 200),
    (
        "POST",
        "goal",
        "change_goal",
        {"revision": "matrix-goal-revision", "action": "pause"},
        {},
        200,
    ),
    ("POST", "mode", "configure", {"mode": "plan"}, {}, 200),
    ("POST", "models/refresh", "models.refresh", None, {}, 200),
    (
        "POST",
        "plan-actions",
        "decide_plan",
        {"plan_id": "matrix-plan", "revision": "matrix-plan-revision", "decision": "implement"},
        {},
        200,
    ),
    (
        "POST",
        "prompts",
        "prompt",
        {"submission_key": "matrix-submission", "text": "matrix prompt"},
        {},
        202,
    ),
    (
        "POST",
        "requests/{request_id}/withdraw",
        "withdraw",
        None,
        {"request_id": "matrix-request"},
        200,
    ),
    ("POST", "requests/{request_id}/cancel", "cancel", None, {"request_id": "matrix-request"}, 200),
    (
        "POST",
        "user-requests/{user_request_id}/answers",
        "answer",
        {
            "subscription": "matrix-view",
            "answers": [{"question_id": "matrix-question", "selected_options": ["One"]}],
        },
        {"user_request_id": "matrix-user-request"},
        200,
    ),
    (
        "POST",
        "terminals/{launch_id}/stop",
        "stop_terminal",
        None,
        {"launch_id": "matrix-launch"},
        200,
    ),
    ("PUT", "permissions", "command", {"terminal": "ask"}, {}, 200),
):
    key = f"routes.coding:{method}:/conversations/{{conversation_id}}/{suffix}"
    assert key not in FACTORIES and key not in NATIVE_OPERATIONS
    FACTORIES[key] = _conversation(
        body,
        success = success,
        fragment = None if suffix in _RESHAPED else SENTINEL,
        extra_params = params,
    )
    NATIVE_OPERATIONS[key] = operation

SKIPPED = {
    f"routes.coding:{method}:/models/{{model_id}}/{action}": (
        "Uses the Studio model loader. Access is tested by "
        "test_coding_access.py and model operations by test_coding_local_models.py."
    )
    for method, action in (("GET", "state"), ("POST", "load"), ("POST", "unload"))
}

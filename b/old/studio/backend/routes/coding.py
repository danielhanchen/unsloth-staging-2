# SPDX-License-Identifier: AGPL-3.0-only
"""Authenticated coding entry boundary, independent of ordinary chat execution."""

from __future__ import annotations

import asyncio
import anyio
import base64
import binascii
import json
import os
import subprocess
import tempfile
import time
import unicodedata
import uuid
from pathlib import Path
from typing import Annotated, Literal, Optional, Union

from fastapi import APIRouter, Depends, Header, HTTPException, Path as ApiPath, Query, Request
from fastapi.responses import JSONResponse, Response, StreamingResponse
from pydantic import BaseModel, ConfigDict, Field, model_validator

from auth import storage as auth_storage
from auth.authentication import current_session_id, get_current_credential
from core import coding_attach, coding_chats, coding_terminal
from core.coding_command_policy import allowlists, classify, set_allowed
from core.coding_runtime import (
    VIEW_BUFFER_BYTES,
    CodingRuntimeError,
    prepare_owner_login,
    runtime_for,
)
from core.coding_terminals import served_url
from core.coding_worktree import worktree_project
from loggers import get_logger
from models.model_load_config import ModelLoadConfig
from utils.account_context import current_account, current_account_id, run_as
from utils.paths import studio_root

logger = get_logger(__name__)


async def _coding_credential(request: Request, _ = Depends(get_current_credential)):
    if not current_account().is_signed_in_owner:
        raise HTTPException(
            403,
            "Code requires the installation owner to sign in.",
            headers = {"Cache-Control": "no-store", "X-Mimir-Access-Revoked": "true"},
        )
    try:
        await prepare_owner_login(request.app)
    except CodingRuntimeError as exc:
        raise _http_error(exc) from exc


# Only these four callbacks accept the private local-model lease. A lease
# cannot be used to browse a project, join a session or change permissions.
_local_models = APIRouter(dependencies = [Depends(get_current_credential)])
# Its key is the running agent's own, so it needs no Studio credential and works in the sandbox check only.
_terminal = APIRouter()
_interactive = APIRouter(dependencies = [Depends(_coding_credential)])
Generation = Annotated[int, Header(alias = "X-Mimir-Runtime-Generation", ge = 1, le = 9007199254740991)]


_STREAM_LOGIN_INTERVAL = 3.0
# WebKit can hold the last updates until more bytes arrive, so the first keepalive follows soon.
_FIRST_KEEPALIVE = 0.1
_stream_logins: dict[tuple, _StreamLogin] = {}


def _still_signed_in(account, session_id):
    # The opening credential was verified. Check revocation, not the access
    # token's expiry: refresh preserves a browser's session and generation.
    row = auth_storage.get_user_record(account.username, session_id)
    return bool(
        row
        and row["is_active"]
        and not row.get("session_revoked")
        and row["account_id"] == account.account_id
        and row["role"] == account.role
        and auth_storage.credential_generation(row["jwt_secret"]) == account.credential_gen
    )


class _StreamLogin:
    """One bounded off-loop read per signed-in device, independent of event rate."""

    def __init__(self, account, session_id):
        self.streams: set[anyio.CancelScope] = set()
        self.task = asyncio.create_task(self.watch(account, session_id))

    async def watch(self, account, session_id):
        while True:
            await asyncio.sleep(_STREAM_LOGIN_INTERVAL)
            for attempt in range(2):
                try:
                    with anyio.fail_after(1):
                        valid = await asyncio.to_thread(_still_signed_in, account, session_id)
                    break
                except Exception:
                    if attempt:
                        logger.warning("Code could not verify an open stream's sign-in.")
                        valid = False
                    else:
                        await asyncio.sleep(0.25)
            if not valid:
                for stream in self.streams:
                    stream.cancel()
                return


class _SignedInStream(Response):
    """Cancel the response even while idle, producing content or waiting on a slow client."""

    def __init__(self, response):
        self.response = response
        self.account = current_account()
        self.status_code = response.status_code
        self.raw_headers = response.raw_headers
        self.background = None

    async def __call__(self, scope, receive, send):
        session_id = await current_session_id(Request(scope))
        key = (asyncio.get_running_loop(), self.account, self.account.credential_gen, session_id)
        login = _stream_logins.get(key)
        if login is None:
            login = _stream_logins[key] = _StreamLogin(self.account, session_id)
        started = finished = False

        async def deliver(message):
            nonlocal started, finished
            await anyio.lowlevel.checkpoint_if_cancelled()
            started = True
            finished = not message.get("more_body", True)
            await send(message)

        with anyio.CancelScope() as stream:
            login.streams.add(stream)
            try:
                if login.task.done():
                    stream.cancel()
                await self.response(scope, receive, deliver)
            finally:
                login.streams.remove(stream)
                with anyio.CancelScope(shield = True):
                    if not login.streams:
                        del _stream_logins[key]
                        login.task.cancel()
                        await asyncio.gather(login.task, return_exceptions = True)
                    if isinstance(self.response, StreamingResponse):
                        # A blocked send can leave the event generator suspended at yield.
                        await self.response.body_iterator.aclose()

        if stream.cancel_called and not finished:
            with anyio.move_on_after(1):
                if not started:
                    await Response(status_code = 401)(scope, receive, send)
                else:
                    await send({"type": "http.response.body", "body": b"", "more_body": False})


class NativeViewResponse(StreamingResponse):
    """Own the admitted view even if disconnect precedes body iteration."""

    def __init__(self, content, runtime, subscription):
        super().__init__(
            content,
            media_type = "text/event-stream",
            headers = {"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
        )
        self.runtime = runtime
        self.subscription = subscription

    async def __call__(self, scope, receive, send):
        try:
            await super().__call__(scope, receive, send)
        finally:
            with anyio.CancelScope(shield = True):
                await self.runtime.unsubscribe(self.subscription)


class NativeContentResponse(Response):
    """Own production and its temporary file, including disconnect before headers."""

    media_type = "application/json"

    def __init__(self, runtime, conversation_id, selection, generation):
        super().__init__(media_type = self.media_type)
        self.runtime = runtime
        self.conversation_id = conversation_id
        self.selection = selection
        self.generation = generation

    async def __call__(self, scope, receive, send):
        content = None

        async def respond():
            nonlocal content
            try:
                content = await self.runtime.public_entry(
                    self.conversation_id, **self.selection, expected_generation = self.generation
                )
            except CodingRuntimeError as exc:
                error = _http_error(exc)
                await JSONResponse(
                    {"detail": error.detail}, status_code = error.status_code, headers = error.headers
                )(scope, receive, send)
                return
            await send(
                {
                    "type": "http.response.start",
                    "status": 200,
                    "headers": [
                        (b"content-type", b"application/json"),
                        (b"cache-control", b"no-store"),
                    ],
                }
            )
            while data := await anyio.to_thread.run_sync(content.read, 65536):
                await send({"type": "http.response.body", "body": data, "more_body": True})
            await send({"type": "http.response.body", "body": b"", "more_body": False})

        try:
            async with anyio.create_task_group() as tasks:

                async def serve():
                    try:
                        await respond()
                    finally:
                        tasks.cancel_scope.cancel()

                tasks.start_soon(serve)
                while True:
                    message = await receive()
                    if message["type"] == "http.disconnect":
                        tasks.cancel_scope.cancel()
                        break
        finally:
            if content is not None:
                self.runtime.release_content(content)


class ModelConfiguration(BaseModel):
    model_config = ConfigDict(extra = "forbid")
    provider: Optional[str] = Field(default = None, min_length = 1, max_length = 1024)
    model: Optional[str] = Field(default = None, min_length = 1, max_length = 1024)
    reasoning: Optional[str] = Field(default = None, min_length = 1, max_length = 1024)
    preserve_thinking: Optional[bool] = Field(default = None, strict = True)


class InitialConfiguration(ModelConfiguration):
    mode: Optional[Literal["build", "plan"]] = None


class ExpectedRoute(BaseModel):
    """Admission precondition only. The controller owns model selection."""

    model_config = ConfigDict(extra = "forbid")
    provider: str = Field(min_length = 1, max_length = 1024)
    model: str = Field(min_length = 1, max_length = 1024)


class ReviewedPlanSource(BaseModel):
    expected_route: Optional[ExpectedRoute] = None
    model_config = ConfigDict(extra = "forbid")
    conversation_id: str = Field(min_length = 1, max_length = 128)
    plan_id: str = Field(min_length = 1, max_length = 128)
    revision: str = Field(min_length = 1, max_length = 256)
    runtime_generation: int = Field(ge = 1, le = 9007199254740991, strict = True)


class ProjectSelection(BaseModel):
    model_config = ConfigDict(extra = "forbid")
    cwd: Optional[str] = Field(default = None, min_length = 1, max_length = 32768)
    # The first request's selection, chosen before the conversation existed.
    configuration: Optional[InitialConfiguration] = None
    plan_source: Optional[ReviewedPlanSource] = None


class RuntimeRestart(BaseModel):
    model_config = ConfigDict(extra = "forbid")
    scope: Literal["all_hosted_conversations"]


MAX_IMAGE_BYTES = 10 * 1024 * 1024
MAX_TOTAL_IMAGE_BYTES = 20 * 1024 * 1024


class SkillMention(BaseModel):
    model_config = ConfigDict(extra = "forbid")
    name: str = Field(min_length = 1, max_length = 512)
    path: Optional[str] = Field(default = None, min_length = 1, max_length = 32768)
    start: int = Field(ge = 0, strict = True)
    end: int = Field(gt = 0, strict = True)


class SubagentMention(BaseModel):
    model_config = ConfigDict(extra = "forbid")
    name: str = Field(min_length = 1, max_length = 512)
    start: int = Field(ge = 0, strict = True)
    end: int = Field(gt = 0, strict = True)


class FileMention(BaseModel):
    model_config = ConfigDict(extra = "forbid")
    path: str = Field(min_length = 1, max_length = 32768)
    kind: Literal["file", "directory"]
    start: int = Field(ge = 0, strict = True)
    end: int = Field(gt = 0, strict = True)


class PromptImage(BaseModel):
    model_config = ConfigDict(extra = "forbid")
    mime_type: Literal["image/png", "image/jpeg", "image/webp", "image/gif"]
    data: str = Field(min_length = 1, max_length = ((MAX_IMAGE_BYTES + 2) // 3) * 4)


class PromptSubmission(BaseModel):
    expected_route: Optional[ExpectedRoute] = None
    model_config = ConfigDict(extra = "forbid")
    submission_key: str = Field(min_length = 1, max_length = 128)
    delivery: Literal["start", "queue", "steer"] = "start"
    text: str = Field(min_length = 1, max_length = 65536)
    overlap_confirmed: bool = Field(default = False, strict = True)
    skill_mentions: list[SkillMention] = Field(default_factory = list, max_length = 64)
    subagent_mentions: list[SubagentMention] = Field(default_factory = list, max_length = 64)
    file_mentions: list[FileMention] = Field(default_factory = list, max_length = 64)
    images: list[PromptImage] = Field(default_factory = list, max_length = 4)

    @model_validator(mode = "after")
    def validate_input(self):
        if not self.text.strip():
            raise ValueError("Include a nonempty coding text prompt.")
        encoded = self.text.encode("utf-8")
        if len(encoded) > 65536:
            raise ValueError("Coding prompt text must be at most 65536 UTF-8 bytes.")
        for mentions in (self.skill_mentions, self.subagent_mentions, self.file_mentions):
            previous_end = 0
            for mention in mentions:
                if isinstance(mention, FileMention):
                    if (
                        any(ord(char) < 32 or ord(char) == 127 for char in mention.path)
                        or len(mention.path.encode("utf-8")) > 32768
                    ):
                        raise ValueError(
                            "File references require a bounded path without control characters."
                        )
                    path = (
                        mention.path if mention.kind == "file" else mention.path.rstrip("/") + "/"
                    )
                    expected = (("@" + path).encode("utf-8"), ('@"' + path + '"').encode("utf-8"))
                else:
                    expected = (("@" + mention.name).encode("utf-8"),)
                if (
                    mention.start < previous_end
                    or mention.end <= mention.start
                    or mention.end > len(encoded)
                ):
                    raise ValueError(
                        "Mention ranges must be ordered, non-overlapping UTF-8 byte ranges in the exact text."
                    )
                if encoded[mention.start : mention.end] not in expected:
                    raise ValueError("A mention range must match its exact @name or @path.")
                previous_end = mention.end
        mentions = sorted(
            [*self.skill_mentions, *self.subagent_mentions, *self.file_mentions],
            key = lambda mention: mention.start,
        )
        if len(mentions) > 64:
            raise ValueError("A coding prompt accepts at most 64 selected mentions.")
        if any(left.end > right.start for left, right in zip(mentions, mentions[1:])):
            raise ValueError("Selected mention ranges must not overlap.")
        total = 0
        for image in self.images:
            try:
                raw = base64.b64decode(image.data, validate = True)
            except (ValueError, binascii.Error) as exc:
                raise ValueError(
                    "Image data must be valid base64, not a URL or host file path."
                ) from exc
            total += len(raw)
            if not raw or len(raw) > MAX_IMAGE_BYTES or total > MAX_TOTAL_IMAGE_BYTES:
                raise ValueError(
                    "Coding images must be nonempty, at most 10 MiB each and 20 MiB total."
                )
            signatures = {
                "image/png": raw.startswith(b"\x89PNG\r\n\x1a\n"),
                "image/jpeg": raw.startswith(b"\xff\xd8\xff"),
                "image/gif": raw.startswith((b"GIF87a", b"GIF89a")),
                "image/webp": raw.startswith(b"RIFF") and raw[8:12] == b"WEBP",
            }
            if not signatures[image.mime_type]:
                raise ValueError("Image bytes do not match the declared supported MIME type.")
        return self


class ModeSelection(BaseModel):
    model_config = ConfigDict(extra = "forbid")
    mode: Literal["build", "plan"]


class PermissionsChange(BaseModel):
    model_config = ConfigDict(extra = "forbid")
    terminal: Optional[Literal["ask", "auto", "off", "full"]] = None
    edits: Optional[Literal["ask", "allow"]] = None
    allow_edits_until_goal_ends: Optional[bool] = Field(default = None, strict = True)

    @model_validator(mode = "after")
    def changes_something(self):
        if not self.model_fields_set or None in {
            getattr(self, name) for name in self.model_fields_set
        }:
            raise ValueError("Set at least one permission to a value.")
        return self


class PlanSelection(BaseModel):
    expected_route: Optional[ExpectedRoute] = None
    model_config = ConfigDict(extra = "forbid")
    plan_id: str = Field(min_length = 1, max_length = 128)
    revision: str = Field(min_length = 1, max_length = 256)
    decision: Literal["implement", "implement_fresh", "save_and_stop"]


class AcceptAlternative(BaseModel):
    model_config = ConfigDict(extra = "forbid")
    kind: Literal["accept_alternative"]


class GoalGuidanceText(BaseModel):
    model_config = ConfigDict(extra = "forbid")
    kind: Literal["text"]
    text: str = Field(min_length = 1, max_length = 65536)

    @model_validator(mode = "after")
    def nonblank(self):
        if not self.text.strip():
            raise ValueError("Guidance text cannot be blank.")
        return self


class GoalChange(BaseModel):
    expected_route: Optional[ExpectedRoute] = None
    model_config = ConfigDict(extra = "forbid")
    revision: str = Field(min_length = 1, max_length = 1024)
    action: Literal["start", "edit", "pause", "resume", "clear"]
    objective: Optional[str] = Field(default = None, min_length = 1, max_length = 65536)
    done_when: Optional[list[Annotated[str, Field(min_length = 1, max_length = 4096)]]] = Field(
        default = None, max_length = 64
    )
    max_rounds: Optional[int] = Field(default = None, ge = 1, le = 9007199254740991, strict = True)
    guidance: Optional[
        Annotated[Union[AcceptAlternative, GoalGuidanceText], Field(discriminator = "kind")]
    ] = None

    @model_validator(mode = "after")
    def valid_action_fields(self):
        terms = {"objective", "done_when", "max_rounds"} & self.model_fields_set
        if self.action in ("start", "edit"):
            if not self.objective or not self.objective.strip():
                raise ValueError("Start and edit require a non-empty goal objective.")
        elif terms:
            raise ValueError(
                "Only start and edit accept an objective, done-when checks or a turn limit."
            )
        if any(not item.strip() for item in self.done_when or []):
            raise ValueError("Done-when checks cannot be blank.")
        if self.action != "resume" and "guidance" in self.model_fields_set:
            raise ValueError("Only resume accepts guidance.")
        return self


class QuestionAnswer(BaseModel):
    model_config = ConfigDict(extra = "forbid")
    # Unbounded here: the whole command frame bounds it, and Mimir validates the question.
    question_id: str = Field(min_length = 1)
    selected_options: list[str] = Field(max_length = 4)
    freeform_text: Optional[str] = None


class AnswerSubmission(BaseModel):
    model_config = ConfigDict(extra = "forbid")
    subscription: str = Field(min_length = 1, max_length = 128)
    answers: list[QuestionAnswer] = Field(min_length = 1, max_length = 3)


class CommandInvocation(BaseModel):
    model_config = ConfigDict(extra = "forbid")
    operation_id: str = Field(min_length = 1, max_length = 128)
    name: str = Field(min_length = 1, max_length = 256, pattern = r"^[^\s/]+$")
    tail: str = Field(default = "", max_length = 16384)


class ChildJournal(BaseModel):
    model_config = ConfigDict(extra = "forbid")
    child: str = Field(min_length = 1, max_length = 128, pattern = r"^[^\x00]+$")


class JournalCut(BaseModel):
    model_config = ConfigDict(extra = "forbid")
    journal: Union[Literal["root"], ChildJournal]
    leaf: Optional[str] = Field(max_length = 128)


class BeforeEntry(BaseModel):
    model_config = ConfigDict(extra = "forbid")
    before: str = Field(min_length = 1, max_length = 128)


class AfterEntry(BaseModel):
    model_config = ConfigDict(extra = "forbid")
    after: str = Field(min_length = 1, max_length = 128)


class HistorySelection(BaseModel):
    model_config = ConfigDict(extra = "forbid")
    cut: JournalCut
    anchor: Union[Literal["latest"], BeforeEntry, AfterEntry] = "latest"
    max_entries: int = Field(default = 100, ge = 1, le = 128)
    max_bytes: int = Field(default = 262144, ge = 1024, le = 262144)


class PublicEntrySelection(BaseModel):
    model_config = ConfigDict(extra = "forbid")
    cut: JournalCut
    entry_id: str = Field(min_length = 1, max_length = 128)


# Mimir's words for these are diagnostics; to the person each means only "try again".
_TRY_AGAIN = {
    "closed": (409, "This chat closed before Studio could finish. Try again."),
    "not_ready": (409, "This chat is not ready yet. Try again in a moment."),
    # Mimir stopped the operation, as when it shuts down or the operation runs out of time.
    "cancelled": (503, "Coding stopped before it could finish. Try again."),
}


def _http_error(exc: CodingRuntimeError) -> HTTPException:
    if exc.code == "overlap_required":
        return HTTPException(
            status_code = 409,
            detail = {
                "code": exc.code,
                "message": exc.message,
                "overlap": exc.overlap,
            },
        )
    status = {
        "invalid": 400,
        "invalid_answer": 400,
        "unsupported_command": 400,
        "ambiguous_command": 400,
        "not_found": 404,
        "denied": 403,
        "busy": 409,
        "conflict": 409,
        "stale_answer": 409,
        "trust_conflict": 409,
        "runtime_changed": 409,
        "stale_plan": 409,
        "stale_goal": 409,
        "unavailable": 503,
        "disconnected": 503,
        "uncertain": 504,
        "limit": 429,
        "failed": 502,
        "cleanup_failed": 502,
        "protocol": 502,
    }.get(exc.code, 502)
    status, detail = _TRY_AGAIN.get(exc.code, (status, exc.message))
    headers = {"Cache-Control": "no-store"}
    if exc.requires_reopen:
        headers["X-Mimir-Requires-Reopen"] = "true"
    return HTTPException(status_code = status, detail = detail, headers = headers)


async def _runtime(request: Request):
    runtime = runtime_for(request.app)
    await runtime.configure_local_serving(request)
    return runtime


async def _command(
    request: Request,
    method: str,
    params: dict | None = None,
    *,
    generation: int | None = None,
):
    try:
        runtime = await _runtime(request)
        if generation is None:
            return await runtime.command(method, params)
        return await runtime.command(method, params, expected_generation = generation)
    except CodingRuntimeError as exc:
        raise _http_error(exc) from exc


class LocalOperationIdentity(BaseModel):
    model_config = ConfigDict(extra = "forbid")
    incarnation: str = Field(min_length = 1, max_length = 128)
    operation_id: str = Field(min_length = 1, max_length = 128)


class LocalPreparation(LocalOperationIdentity):
    conversation_id: str = Field(min_length = 1, max_length = 128)
    request_id: str = Field(min_length = 1, max_length = 128)
    model_id: str = Field(min_length = 1, max_length = 1024)
    api_model: str = Field(min_length = 1, max_length = 32768)


def _local_serving(
    request: Request,
    incarnation: str | None = None,
    *,
    cleanup: bool = False,
):
    import secrets

    header = request.headers.get("authorization", "")
    token = header[7:] if header.lower().startswith("bearer ") else ""
    runtime = getattr(request.app.state, "coding_runtime", None)
    servings = [attachment.serving for attachment in coding_attach.attachments(request.app)]
    if runtime is not None and (cleanup or not getattr(runtime, "_closing", False)):
        servings.append(runtime.local_serving)
    for serving in servings:
        if (
            serving is not None
            and not serving.closing
            and secrets.compare_digest(token.encode(), serving.key.encode())
            and (incarnation is None or incarnation == serving.incarnation)
        ):
            return serving
    raise HTTPException(403, "The local model session for this request has ended.")


async def _terminal_plugin(request: Request):
    import secrets

    runtime = getattr(request.app.state, "coding_runtime", None)
    scheme, _, token = request.headers.get("authorization", "").partition(" ")
    if (
        runtime is None
        or runtime._closing
        or scheme.lower() != "bearer"
        or not secrets.compare_digest(token.encode(), runtime.terminal_key.encode())
    ):
        raise HTTPException(403, "This Code session has ended.")
    return runtime


class TerminalCommand(BaseModel):
    model_config = ConfigDict(extra = "forbid")
    mode: Literal["ask", "auto", "off", "full"]
    command: str = Field(pattern = r"^[^\x00]*[^\s\x00][^\x00]*$")
    cwd: str = Field(min_length = 1, max_length = 32768)


@_terminal.post("/terminal/check")
async def check_terminal_command(body: TerminalCommand, runtime = Depends(_terminal_plugin)):
    """Judge one command for the terminal plugin, before any approval prompt."""
    return await asyncio.to_thread(
        run_as, runtime._account, coding_terminal.decide, body.mode, body.command, body.cwd
    )


@_interactive.post("/attach")
async def attach_terminal(request: Request):
    """Hold open while `unsloth` runs in a terminal. Closing the request ends what it was lent."""
    from core.coding_runtime import _studio_origin

    origin = _studio_origin(request)
    if not origin:
        raise HTTPException(
            503, "Studio's address is unknown, so it can't be used from a terminal."
        )
    return StreamingResponse(
        coding_attach.attached(request.app, origin),
        media_type = "application/x-ndjson",
        headers = {"Cache-Control": "no-store"},
    )


class LocalModelLoad(BaseModel):
    model_config = ConfigDict(extra = "forbid")
    config: Optional[ModelLoadConfig] = None
    force_reload: bool = False
    load_request_id: str = Field(
        min_length = 1, max_length = 128, pattern = r"^[A-Za-z0-9][A-Za-z0-9._:-]*$"
    )


@_interactive.get("/model-inventory")
async def browser_model_inventory():
    from core.coding_local_models import model_inventory
    return JSONResponse(await model_inventory(), headers = {"Cache-Control": "no-store"})


@_interactive.get("/models/{model_id}/state")
async def browser_model_state(model_id: str):
    from core.coding_local_models import local_model_state
    try:
        return await local_model_state(model_id, current_account().username)
    except CodingRuntimeError as exc:
        raise _http_error(exc) from exc


@_interactive.post("/models/{model_id}/load")
async def browser_load_model(model_id: str, body: LocalModelLoad, request: Request):
    from core.coding_local_models import local_load_request
    from routes.inference import load_model
    try:
        load = await local_load_request(
            model_id,
            body.load_request_id,
            config = body.config,
            force_reload = body.force_reload,
        )
        # The shared loader consults Keep models loaded and owns slot placement.
        return await load_model(
            load.model_copy(update = {"alongside": True}), request, current_account().username
        )
    except CodingRuntimeError as exc:
        raise _http_error(exc) from exc


@_interactive.post("/models/{model_id}/unload")
async def browser_unload_model(model_id: str, load_request_id: Optional[str] = None):
    from core.coding_local_models import local_load_request
    from models.inference import UnloadRequest
    from routes.inference import _model_key, unload_model

    try:
        load = await local_load_request(model_id)
        target = load.model_path if load_request_id else _model_key(load)
        return await unload_model(
            UnloadRequest(model_path = target, cancel_load_request_id = load_request_id),
            current_account().username,
        )
    except CodingRuntimeError as exc:
        raise _http_error(exc) from exc


@_local_models.get("/local-models/catalog")
async def local_models_catalog(request: Request):
    serving = _local_serving(request)
    from core.coding_local_models import local_catalog
    try:
        return JSONResponse(
            await local_catalog(serving.subject), headers = {"Cache-Control": "no-store"}
        )
    except Exception:
        raise HTTPException(
            503, "Studio downloaded model inventory is unavailable. Retry explicitly."
        ) from None


@_local_models.post("/local-models/acquire")
async def acquire_local_model(body: LocalPreparation, request: Request):
    serving = _local_serving(request, body.incarnation)
    try:
        return await serving.acquire(body.model_dump(), request)
    except CodingRuntimeError as exc:
        raise _http_error(exc) from exc


@_local_models.post("/local-models/inspect")
async def inspect_local_model(body: LocalOperationIdentity, request: Request):
    return _local_serving(request, body.incarnation, cleanup = True).inspect(body.operation_id)


@_local_models.post("/local-models/release")
async def release_local_model(body: LocalOperationIdentity, request: Request):
    serving = _local_serving(request, body.incarnation, cleanup = True)
    try:
        return await serving.release(body.operation_id)
    except CodingRuntimeError as exc:
        raise _http_error(exc) from exc


def _is_git_folder(path: Path) -> bool:
    try:
        marker = path / ".git"
        return marker.is_dir() or marker.is_file()
    except OSError:
        return False


def _browse(
    path: str | None,
    complete: bool = False,
    hidden: bool = False,
) -> dict:
    """Read host folders only. Completion never grants project execution authority."""
    from utils.paths.external_media import windows_drive_roots
    try:
        query = (path or "").strip()
        if len(query) >= 2 and query[0] == query[-1] and query[0] in ("'", '"'):
            query = query[1:-1]
        if os.name == "nt" and query.endswith(":"):
            query += os.sep  # `D:` alone means Studio's current folder on that drive.
        target = Path(query).expanduser() if query else Path.home()
        leaf = ""
        try:
            target = target.resolve(strict = True)
        except FileNotFoundError:
            # Only the final component is a completion. A missing ancestor is an error.
            if not complete:
                raise
            leaf = target.name
            target = target.parent.resolve(strict = True)
        if not target.is_dir():
            raise HTTPException(400, "Choose a host directory, not a file.")
        if not os.access(target, os.R_OK | os.X_OK):
            raise PermissionError()
        entries = []
        truncated = False
        with os.scandir(target) as children:
            for child in children:
                if child.name.startswith(".") and not (hidden or leaf.startswith(".")):
                    continue
                if not child.name.casefold().startswith(leaf.casefold()):
                    continue
                try:
                    if not child.is_dir():
                        continue
                except OSError:
                    continue
                if len(entries) == 200:
                    truncated = True
                    break
                entries.append(
                    {
                        "name": child.name,
                        "path": child.path,
                        "is_git": _is_git_folder(Path(child.path)),
                    }
                )
        entries.sort(key = lambda entry: entry["name"].casefold())
        if target.parent == target and not leaf:
            # Nothing is above a drive on Windows, so its root leads to the others.
            drives = [str(drive) for drive in windows_drive_roots() if drive != target]
            entries[:0] = [{"name": drive, "path": drive, "is_git": False} for drive in drives]
        return {
            "path": str(target),
            "parent": str(target.parent) if target.parent != target else None,
            "entries": entries,
            "truncated": truncated,
            "filter": leaf,
            "is_git": _is_git_folder(target),
        }
    except FileNotFoundError as exc:
        raise HTTPException(
            404, "That host folder does not exist. Check the path or choose its parent."
        ) from exc
    except PermissionError as exc:
        raise HTTPException(
            403,
            "The host OS denies access to that folder. Choose another folder or ask its owner for access.",
        ) from exc
    except (OSError, ValueError, RuntimeError) as exc:
        raise HTTPException(
            400, "That host folder cannot be read. Check the path and host permissions."
        ) from exc


@_interactive.get("/runtime")
async def runtime_status(request: Request):
    try:
        return await runtime_for(request.app).inspect_status()
    except CodingRuntimeError as exc:
        raise _http_error(exc) from exc


@_interactive.post("/runtime/restart")
async def restart_whole_runtime(body: RuntimeRestart, request: Request):
    try:
        return await (await _runtime(request)).restart()
    except CodingRuntimeError as exc:
        raise _http_error(exc) from exc


@_interactive.get("/projects/browse")
async def browse_projects(
    path: Optional[str] = Query(default = None, max_length = 32768),
    complete: bool = False,
    hidden: bool = False,
):
    return await asyncio.to_thread(_browse, path, complete, hidden)


def _local_checkouts(path: str):
    project = Path(path).expanduser().resolve()
    try:
        listing = subprocess.run(
            ["git", "-C", str(project), "worktree", "list", "--porcelain", "-z"],
            capture_output = True,
            timeout = 3,
            check = False,
        )
    except FileNotFoundError:
        return []
    except subprocess.TimeoutExpired as exc:
        raise HTTPException(503, "Git took too long to list the local checkouts.") from exc
    if listing.returncode:
        return []
    checkouts = []
    for record in listing.stdout.split(b"\0\0"):
        fields = {}
        for field in record.split(b"\0"):
            name, _, value = field.partition(b" ")
            fields[name] = value
        if b"worktree" not in fields or b"bare" in fields or b"prunable" in fields:
            continue
        cwd = Path(os.fsdecode(fields[b"worktree"]))
        if not cwd.is_dir():
            continue
        branch = fields.get(b"branch", b"").removeprefix(b"refs/heads/")
        checkouts.append(
            {
                "cwd": str(cwd),
                "branch": os.fsdecode(branch) or None,
                "head": fields.get(b"HEAD", b"")[:8].decode("ascii"),
                "current": False,
            }
        )
    # A selected subdirectory belongs to its innermost checkout.
    current = max(
        (item for item in checkouts if project.is_relative_to(item["cwd"])),
        key = lambda item: len(item["cwd"]),
        default = None,
    )
    if current:
        current["current"] = True
    return sorted(checkouts, key = lambda item: (not item["current"], item["branch"] or item["cwd"]))


@_interactive.get("/projects/checkouts")
async def local_checkouts(path: str = Query(min_length = 1, max_length = 32768)):
    _project_text(path, 32768)
    return await asyncio.to_thread(_local_checkouts, path)


@_interactive.get("/projects/sandbox")
async def folder_sandbox(path: str = Query(min_length = 1, max_length = 32768)):
    """Whether this folder's commands run in the sandbox. A home or system folder's cannot."""
    _project_text(path, 32768)
    return {"sandboxed": await asyncio.to_thread(coding_terminal.contains, path)}


@_interactive.get("/projects/branches")
async def local_branches(path: str = Query(min_length = 1, max_length = 32768)):
    _project_text(path, 32768)
    try:
        result = await asyncio.to_thread(
            subprocess.run,
            ["git", "-C", path, "for-each-ref", "--format=%(refname:lstrip=2)", "refs/heads/"],
            capture_output = True,
            timeout = 5,
            check = True,
        )
    except (OSError, subprocess.SubprocessError) as exc:
        raise HTTPException(503, "Could not read local branches.") from exc
    return os.fsdecode(result.stdout).splitlines()


class RevealProject(BaseModel):
    model_config = ConfigDict(extra = "forbid")
    path: str = Field(min_length = 1, max_length = 32768)


@_interactive.post("/projects/reveal")
async def reveal_project(body: RevealProject):
    from hub.services.models.account_access import require_installation_owner
    from utils.paths.file_manager import file_manager_kind
    from utils.paths.path_utils import reveal_in_file_manager

    # The file manager opens on the Studio host, so only its owner may open one.
    require_installation_owner()
    _project_text(body.path, 32768)
    if file_manager_kind() is None:
        raise HTTPException(503, "No file manager is available on this machine")
    try:
        await asyncio.to_thread(reveal_in_file_manager, Path(body.path), expect_dir = True)
    except FileNotFoundError as exc:
        # A missing desktop opener raises this too, for a folder that exists.
        if await asyncio.to_thread(os.path.isdir, body.path):
            raise HTTPException(503, "No file manager is available on this machine") from exc
        raise HTTPException(404, "That project folder no longer exists.") from exc
    return {"ok": True}


@_interactive.get("/catalog")
async def catalog(
    request: Request, cwd: Optional[str] = Query(default = None, min_length = 1, max_length = 32768)
):
    # Model choices before any folder is chosen are the host home's effective settings.
    return await _command(request, "catalog", {"cwd": cwd or str(Path.home())})


@_interactive.get("/conversations/{conversation_id}/models")
async def conversation_models(conversation_id: str, request: Request):
    result = await _command(request, "models", {"conversation_id": conversation_id})
    return JSONResponse(result, headers = {"Cache-Control": "no-store"})


@_interactive.post("/conversations/{conversation_id}/models/refresh")
async def refresh_models(conversation_id: str, request: Request):
    result = await _command(request, "models.refresh", {"conversation_id": conversation_id})
    return JSONResponse(result, headers = {"Cache-Control": "no-store"})


def _project_text(
    value: str,
    limit: int,
    *,
    relative: bool = False,
    empty: bool = False,
):
    if (
        (not empty and not value.strip())
        or len(value.encode("utf-8")) > limit
        or any(ord(char) < 32 or 127 <= ord(char) <= 159 for char in value)
        or (
            relative
            and (
                "\\" in value
                or ":" in value
                or (value and any(part in ("", ".", "..") for part in value.split("/")))
            )
        )
    ):
        raise HTTPException(422, "Choose a valid path or search within the selected project.")


@_interactive.get("/project/directory")
async def project_directory(
    request: Request,
    project_path: str = Query(min_length = 1, max_length = 16384),
    path: str = Query(default = "", max_length = 16384),
    show_hidden: bool = False,
):
    _project_text(project_path, 16384)
    _project_text(path, 16384, relative = True, empty = True)
    return await _command(
        request,
        "project_directory",
        {
            "project_path": project_path,
            "path": path,
            "show_hidden": show_hidden,
        },
    )


@_interactive.get("/project/search")
async def project_search(
    request: Request,
    project_path: str = Query(min_length = 1, max_length = 16384),
    query: str = Query(min_length = 1, max_length = 1024),
    show_hidden: bool = False,
):
    _project_text(project_path, 16384)
    _project_text(query, 1024)
    return await _command(
        request,
        "project_search",
        {
            "project_path": project_path,
            "query": query,
            "show_hidden": show_hidden,
        },
    )


@_interactive.get("/project/file")
async def project_file(
    request: Request,
    project_path: str = Query(min_length = 1, max_length = 16384),
    path: str = Query(min_length = 1, max_length = 16384),
    offset: int = Query(default = 0, ge = 0, le = 9007199254740991),
    limit: int = Query(default = 131072, ge = 4, le = 262144),
    revision: Optional[str] = Query(default = None, min_length = 1, max_length = 128),
):
    _project_text(project_path, 16384)
    _project_text(path, 16384, relative = True)
    if offset and revision is None:
        raise HTTPException(422, "The next file section requires its previous revision.")
    if revision is not None:
        _project_text(revision, 128)
    return await _command(
        request,
        "project_file",
        {
            "project_path": project_path,
            "path": path,
            "offset": offset,
            "limit": limit,
            "revision": revision,
        },
    )


@_interactive.get("/conversations")
async def conversations(
    request: Request, cursor: Optional[str] = Query(default = None, max_length = 16384)
):
    page = await _command(request, "list", {"cursor": cursor})
    metas = await asyncio.to_thread(coding_chats.read, current_account_id())
    return {
        "conversations": [
            {**_conversation_info(info), "meta": metas.get(info["id"], coding_chats.DEFAULT_META)}
            for info in page["sessions"]
        ],
        "next_cursor": page.get("next_cursor"),
    }


class ChatMetaChange(BaseModel):
    """Only the fields a request sends change anything."""

    model_config = ConfigDict(extra = "forbid", strict = True)
    title: Optional[str] = None
    pinned: bool = False
    archived: bool = False
    unread: bool = False
    seen: Literal[True] = True


@_interactive.patch("/conversations/{conversation_id}/meta")
async def change_chat_meta(conversation_id: str, body: ChatMetaChange):
    if len(conversation_id) > 128 or any(
        unicodedata.category(char) == "Cc" for char in conversation_id
    ):
        raise HTTPException(422, "That chat ID is not valid.")
    changes = body.model_dump(exclude_unset = True)
    if not changes:
        raise HTTPException(422, "Send at least one change for this chat.")
    if changes.get("title") is not None:
        title = changes["title"].strip()
        if not 1 <= len(title) <= 160 or any(
            unicodedata.category(char) in ("Cc", "Zl", "Zp") for char in title
        ):
            raise HTTPException(422, "Chat names must be one line of 1 to 160 characters.")
        changes["title"] = title
    if changes.pop("seen", False):
        changes["seen_at"] = time.time_ns() // 1_000_000
    return await asyncio.to_thread(
        coding_chats.update, current_account_id(), conversation_id, changes
    )


# Qualified, so another plugin's `git-workspace` command can neither take it over nor make it ambiguous.
_GIT_WORKSPACE_COMMAND = "dev.mimir.git-workspace:git-workspace"


async def _git_workspace(runtime, conversation_id: str, request: dict) -> dict:
    operation_id = str(uuid.uuid4())
    reply = await runtime.command(
        "command",
        {
            "conversation_id": conversation_id,
            "operation_id": operation_id,
            "name": _GIT_WORKSPACE_COMMAND,
            "tail": json.dumps(request),
        },
    )
    if (reply.get("conversation_id"), reply.get("operation_id"), reply.get("outcome")) != (
        conversation_id,
        operation_id,
        "display",
    ) or reply.get("clipped"):
        raise ValueError("incomplete Git workspace result")
    result = json.loads(reply["text"])
    if not isinstance(result, dict):
        raise ValueError("unreadable Git workspace result")
    return result


def _count(value) -> int | None:
    return value if type(value) is int and value >= 0 else None


@_interactive.get("/conversations/{conversation_id}/git-summary")
async def git_summary(
    request: Request,
    conversation_id: str = ApiPath(min_length = 1, max_length = 128, pattern = r"^[^\x00-\x1f\x7f]+$"),
):
    """Best effort for the chat list: null whenever the chat is not hosted or Git cannot be read."""
    try:
        runtime = await _runtime(request)
        workspace = await _git_workspace(runtime, conversation_id, {"op": "inspect"})
        branch = workspace.get("branch")
        if branch is not None and not isinstance(branch, str):
            return None
        comparison = "task" if workspace.get("base") else "uncommitted"
        changes = await _git_workspace(
            runtime, conversation_id, {"op": "changes", "comparison": comparison, "offset": 0}
        )
    except (CodingRuntimeError, ValueError, KeyError, TypeError, AttributeError):
        return None
    return {
        "branch": branch,
        "additions": _count(changes.get("additions")),
        "deletions": _count(changes.get("deletions")),
        "worktree": bool(workspace.get("base") and workspace.get("id")),
    }


class ChatDeletion(BaseModel):
    model_config = ConfigDict(extra = "forbid", strict = True)
    remove_worktree: bool = False
    discard: bool = False


def _busy(state: dict) -> bool:
    return bool(state.get("active_request")) or any(
        request.get("status") in ("queued", "running") for request in state.get("requests") or []
    )


async def _unless_missing(call):
    """The command's result, or None when the chat is not open here or no longer exists."""
    try:
        return await call
    except CodingRuntimeError as exc:
        if exc.code != "not_found":
            raise
        return None


def _kept_chat(code: str, unreferenced_head) -> str:
    """What the person reads when the worktree went but the chat stays."""
    then = (
        "The chat is open in another window or app, so it was not deleted. Close it there, then delete the chat again."
        if code == "busy"
        else "The chat could not be deleted. Delete it again."
    )
    if isinstance(unreferenced_head, str):
        then += f" The worktree's last commit, {unreferenced_head[:12]}, is on no branch. Keep it with git branch <name> {unreferenced_head[:12]}."
    return "The worktree was removed. " + then


@_interactive.delete("/conversations/{conversation_id}")
async def delete_conversation(
    request: Request,
    body: ChatDeletion,
    conversation_id: str = ApiPath(min_length = 1, max_length = 128, pattern = r"^[^\x00-\x1f\x7f]+$"),
):
    """Removes the chat's task worktree when asked, then deletes the chat's saved history.

    Git is reached only through the chat's open session, Mimir deletes only a chat no
    process has open, and nothing tells whether another process has it open short of
    the delete itself. So the worktree removal, when asked, is the one step that cannot
    wait for the delete's answer; every refusal that can come first does."""
    from auth.policy import full_access_permitted

    # Removing a worktree can discard uncommitted work.
    if not full_access_permitted():
        raise HTTPException(403, "Only the installation owner can delete chats.")
    unreferenced_head = None
    removed_worktree = False
    # A chat this route opened only to reach Git is closed again on every exit.
    opened = False
    try:
        runtime = await _runtime(request)
        state = await _unless_missing(
            runtime.command("state", {"conversation_id": conversation_id})
        )
        if body.remove_worktree and state is None:
            # Git is reached through the chat's own session.
            state = await _unless_missing(
                runtime.command("open", {"conversation_id": conversation_id})
            )
            opened = state is not None
        if state is not None and _busy(state):
            raise HTTPException(409, "This chat is still working. Stop it before deleting it.")
        if body.remove_worktree and state is not None:
            try:
                workspace = await _git_workspace(runtime, conversation_id, {"op": "inspect"})
                if not (workspace.get("base") and workspace.get("id")):
                    raise HTTPException(409, "This chat has no worktree to remove.")
                removed = await _git_workspace(
                    runtime,
                    conversation_id,
                    {"op": "remove", "id": workspace["id"], "discard": body.discard},
                )
            except (ValueError, KeyError, TypeError) as exc:
                raise HTTPException(502, "Studio could not read this chat's worktree.") from exc
            if removed.get("ok") is not True:
                # The Git plugin's own refusal, for example uncommitted work; the chat stays.
                return {
                    "ok": False,
                    "code": str(removed.get("code") or "failed"),
                    "message": str(removed.get("message") or "The worktree could not be removed."),
                }
            removed_worktree = True
            # A detached worktree's last commit that no branch or tag holds any more.
            unreferenced_head = removed.get("unreferenced_head")
        if state is not None:
            opened = False
            await runtime.command("close", {"conversation_id": conversation_id})
        try:
            # An already deleted chat answers not_found, which is the outcome asked for.
            await _unless_missing(runtime.command("delete", {"conversation_id": conversation_id}))
        except CodingRuntimeError as exc:
            if exc.code != "busy" or removed_worktree:
                raise
            return {
                "ok": False,
                "code": "busy",
                "message": "This chat is open in another window or app. Close it there, then delete it.",
            }
    except CodingRuntimeError as exc:
        if not removed_worktree:
            raise _http_error(exc) from exc
        return {
            "ok": False,
            "code": "worktree_removed",
            "message": _kept_chat(exc.code, unreferenced_head),
        }
    finally:
        if opened:
            with anyio.CancelScope(shield = True):
                try:
                    await runtime.command("close", {"conversation_id": conversation_id})
                except CodingRuntimeError:
                    logger.warning(
                        "A Coding chat opened to remove its worktree was not confirmed closed"
                    )
    await asyncio.to_thread(coding_chats.delete, current_account_id(), conversation_id)
    reply = {"ok": True}
    if isinstance(unreferenced_head, str):
        reply["unreferenced_head"] = unreferenced_head
    return reply


def _chat_workspaces() -> Path:
    return studio_root() / "coding" / "chats"


# Mimir names a session with no saved prompt this; the chat has no title yet.
_UNTITLED = "Untitled session"


def _conversation_info(info: dict) -> dict:
    if info.get("title") == _UNTITLED:
        info = {**info, "title": None}
    # Managed chat directories are durable native working directories, not user projects.
    if Path(info["cwd"]).parent.resolve() == _chat_workspaces().resolve():
        return {**info, "cwd": None, "project": None}
    return {**info, "project": worktree_project(info["cwd"])}


class SummaryModelTarget(BaseModel):
    model_config = ConfigDict(extra = "forbid")
    provider: str = Field(min_length = 1, max_length = 1024)
    model: str = Field(min_length = 1, max_length = 1024)
    thinking_effort: Optional[
        Literal["off", "minimal", "low", "medium", "high", "xhigh", "max"]
    ] = None

    @model_validator(mode = "after")
    def valid_target(self):
        for value in (self.provider, self.model):
            if value != value.strip() or "\0" in value or len(value.encode("utf-8")) > 1024:
                raise ValueError("Choose a valid summary model.")
        if self.provider == "studio-local":
            raise ValueError("Use the active model for on-device summaries.")
        return self


class SummaryDefault(BaseModel):
    model_config = ConfigDict(extra = "forbid")
    target: Optional[SummaryModelTarget]


_SUMMARY_DEFAULT = "coding.summary-model"


@_interactive.get(
    "/summary-model", response_model = SummaryDefault, response_model_exclude_unset = True
)
def get_summary_default(response: Response):
    from storage.studio_db import get_app_setting
    response.headers["Cache-Control"] = "no-store"
    return SummaryDefault(target = get_app_setting(_SUMMARY_DEFAULT))


@_interactive.put(
    "/summary-model", response_model = SummaryDefault, response_model_exclude_unset = True
)
async def set_summary_default(body: SummaryDefault, request: Request):
    from storage.studio_db import upsert_app_settings

    target = body.target
    if target is not None:
        providers = await catalog(request, cwd = None)
        model = next(
            (
                model
                for provider in providers
                if provider["id"] == target.provider
                for model in provider["models"]
                if model["id"] == target.model
            ),
            None,
        )
        if model is None:
            raise HTTPException(422, "Choose an available summary model.")
        reasoning = model["reasoning"]
        if target.thinking_effort is not None and (
            not isinstance(reasoning, dict) or target.thinking_effort not in reasoning["levels"]
        ):
            raise HTTPException(422, "This model does not support that summary thinking effort.")
    value = target.model_dump(exclude_none = True) if target else None
    await asyncio.to_thread(upsert_app_settings, {_SUMMARY_DEFAULT: value}, read_back = False)
    return SummaryDefault.model_validate({"target": value})


class CommandAllowance(BaseModel):
    model_config = ConfigDict(extra = "forbid")
    project: str = Field(min_length = 1, max_length = 32768)
    command: str = Field(min_length = 1, max_length = 65536)


ProjectFolder = Annotated[str, Query(min_length = 1, max_length = 32768)]


def _command_policy(command: str, project: str) -> dict:
    policy = classify(command, project)
    if coding_terminal.uncontained(project):
        policy["always_allow"] = None
    return policy


def _project_folder(project: str) -> str:
    # The terminal helper keys its lookup by its working directory, which is always the real path.
    if not os.path.isabs(project) or not os.path.isdir(project):
        raise HTTPException(422, "Choose an existing project folder by its absolute path.")
    return os.path.realpath(project)


@_interactive.get("/command-allowlist")
def command_allowlist(project: ProjectFolder, response: Response):
    project = _project_folder(project)
    response.headers["Cache-Control"] = "no-store"
    return {"project": project, "prefixes": allowlists().get(project, [])}


@_interactive.post("/command-allowlist")
def always_allow_command(body: CommandAllowance):
    project = _project_folder(body.project)
    prefix = _command_policy(body.command, project)["always_allow"]
    if prefix is None:
        raise HTTPException(409, "This command can't be always allowed.")
    return {"project": project, "prefixes": set_allowed(project, prefix, True)}


@_interactive.delete("/command-allowlist")
def stop_always_allowing(
    project: ProjectFolder, prefix: str = Query(min_length = 1, max_length = 1024)
):
    project = _project_folder(project)
    return {"project": project, "prefixes": set_allowed(project, prefix, False)}


@_interactive.post("/conversations", status_code = 201)
async def create_conversation(body: ProjectSelection, request: Request):
    cwd = body.cwd
    generation = None
    if source := body.plan_source:
        generation = source.runtime_generation
        state = await _command(
            request, "state", {"conversation_id": source.conversation_id}, generation = generation
        )
        # A fresh chat may deliberately use a different model. Check the
        # reviewed source independently of the destination configuration.
        if expected := source.expected_route:
            current = state.get("configuration") or {}
            if (
                state.get("selection_unavailable")
                or current.get("provider") != expected.provider
                or current.get("model") != expected.model
            ):
                raise HTTPException(
                    409, "The model changed. Review the plan before implementing it."
                )
        plan = state.get("plan") or {}
        if (
            plan.get("id") != source.plan_id
            or plan.get("revision") != source.revision
            or plan.get("status") not in {"review_pending", "saved_stopped"}
            or plan.get("clipped")
            or plan.get("action_disabled_reason")
            or state.get("action_disabled_reason")
        ):
            raise HTTPException(
                409,
                "The plan changed or is busy. Review its latest version before implementing it.",
            )
        if (
            cwd != _conversation_info(state["info"])["cwd"]
            or not body.configuration
            or not body.configuration.provider
            or not body.configuration.model
            or body.configuration.mode != "build"
        ):
            raise HTTPException(
                422, "Plan implementation requires a model and Build mode in the source project."
            )
    if cwd is None:
        root = _chat_workspaces()
        root.mkdir(parents = True, exist_ok = True)
        cwd = tempfile.mkdtemp(prefix = "chat-", dir = root)
    params = {"cwd": cwd}
    if body.configuration is not None:
        params["configuration"] = body.configuration.model_dump(exclude_none = True)
    from storage.studio_db import get_app_setting, upsert_app_settings

    target = await asyncio.to_thread(get_app_setting, _SUMMARY_DEFAULT)
    if target is not None:
        params["summary_model"] = target
    state = await _command(request, "create", params, generation = generation)
    if target is not None:
        # Use the saved routing choice only for new chats.
        key = f"{_SUMMARY_DEFAULT}:{state['info']['id']}"
        await asyncio.to_thread(upsert_app_settings, {key: target}, read_back = False)
    if source:
        await _hand_off_plan(request, source, plan["status"], state["info"]["id"])
    return _conversation_info(state["info"])


# Each open event stream's conversation and queue, so a later plan handoff can reach it.
_open_views: set[tuple[str, asyncio.Queue]] = set()


async def _hand_off_plan(
    request: Request, source: ReviewedPlanSource, status: str, implementer: str
) -> None:
    """The source chat's plan stops waiting for a decision: it is saved there and implemented in `implementer`."""
    revision = source.revision
    if status == "review_pending":
        try:
            await _command(
                request,
                "decide_plan",
                {
                    "conversation_id": source.conversation_id,
                    "plan_id": source.plan_id,
                    "revision": source.revision,
                    "decision": "save_and_stop",
                },
                generation = source.runtime_generation,
            )
            # Saving gives the plan a new revision; the handoff names the saved one.
            saved = (
                await _command(
                    request,
                    "state",
                    {"conversation_id": source.conversation_id},
                    generation = source.runtime_generation,
                )
            ).get("plan") or {}
            if saved.get("id") == source.plan_id and saved.get("status") == "saved_stopped":
                revision = saved["revision"]
        except HTTPException:
            # The fresh chat exists and is the answer to this request; the source plan just keeps waiting.
            logger.warning(
                "Saving the handed-off plan in %s failed", source.conversation_id, exc_info = True
            )
    handoff = {"plan_id": source.plan_id, "revision": revision, "conversation_id": implementer}
    await asyncio.to_thread(
        coding_chats.update, current_account_id(), source.conversation_id, {"plan_handoff": handoff}
    )
    # A view of the source that is already open recaptures, and its new state names the implementing chat.
    for conversation_id, queue in _open_views:
        if conversation_id == source.conversation_id:
            queue.put_nowait({"event": {"type": "invalidated"}})


def _attach_plan_handoff(event, handoff: coding_chats.PlanHandoff | None) -> None:
    """A saved plan this account implements in another chat names that chat."""
    try:
        plan = event["state"]["plan"]
        handed_off = (
            handoff is not None
            and plan["status"] == "saved_stopped"
            and plan["id"] == handoff["plan_id"]
            and plan["revision"] == handoff["revision"]
        )
    except (KeyError, TypeError):
        return
    if handed_off:
        plan["implemented_in"] = handoff["conversation_id"]


@_interactive.post("/conversations/{conversation_id}/open")
async def open_conversation(conversation_id: str, request: Request):
    from storage.studio_db import get_app_setting

    target = await asyncio.to_thread(get_app_setting, f"{_SUMMARY_DEFAULT}:{conversation_id}")
    params = {"conversation_id": conversation_id}
    if target is not None:
        params["summary_model"] = target
    state = await _command(request, "open", params)
    return _conversation_info(state["info"])


@_interactive.post("/conversations/{conversation_id}/configuration")
async def configure_model(
    conversation_id: str, body: ModelConfiguration, request: Request, generation: Generation
):
    return await _command(
        request,
        "configure",
        {
            "conversation_id": conversation_id,
            "configuration": body.model_dump(exclude_unset = True),
        },
        generation = generation,
    )


@_interactive.get("/conversations/{conversation_id}/overlap")
async def project_overlap(conversation_id: str, request: Request):
    return await _command(request, "overlap", {"conversation_id": conversation_id})


@_interactive.get("/conversations/{conversation_id}/skills")
async def conversation_skills(conversation_id: str, request: Request):
    return await _command(request, "skills", {"conversation_id": conversation_id})


@_interactive.get("/conversations/{conversation_id}/subagents")
async def conversation_subagents(conversation_id: str, request: Request):
    return await _command(request, "subagents", {"conversation_id": conversation_id})


@_interactive.get("/conversations/{conversation_id}/files")
async def conversation_files(
    conversation_id: str,
    request: Request,
    query: str = Query(default = "", max_length = 1024),
    max_results: int = Query(default = 40, ge = 1, le = 40),
):
    if len(query.encode("utf-8")) > 1024 or any(
        ord(char) < 32 or ord(char) == 127 for char in query
    ):
        raise HTTPException(422, "File search text is too long or contains invalid characters.")
    return await _command(
        request,
        "files",
        {"conversation_id": conversation_id, "query": query, "max_results": max_results},
    )


@_interactive.post("/conversations/{conversation_id}/prompts", status_code = 202)
async def submit_prompt(
    conversation_id: str, body: PromptSubmission, request: Request, generation: Generation
):
    if body.text.lstrip().startswith("/"):
        raise HTTPException(400, "Run slash commands from the command menu.")
    return await _command(
        request,
        "prompt",
        {
            "conversation_id": conversation_id,
            **body.model_dump(exclude_unset = True),
            "overlap_confirmed": body.overlap_confirmed,
        },
        generation = generation,
    )


@_interactive.post("/conversations/{conversation_id}/requests/{request_id}/withdraw")
async def withdraw_follow_up(
    conversation_id: str, request_id: str, request: Request, generation: Generation
):
    return await _command(
        request,
        "withdraw",
        {"conversation_id": conversation_id, "request_id": request_id},
        generation = generation,
    )


@_interactive.post("/conversations/{conversation_id}/requests/{request_id}/cancel")
async def cancel_request(
    conversation_id: str, request_id: str, request: Request, generation: Generation
):
    return await _command(
        request,
        "cancel",
        {"conversation_id": conversation_id, "request_id": request_id},
        generation = generation,
    )


@_interactive.post("/conversations/{conversation_id}/mode")
async def select_mode(
    conversation_id: str, body: ModeSelection, request: Request, generation: Generation
):
    configuration = await _command(
        request,
        "configure",
        {
            "conversation_id": conversation_id,
            "configuration": body.model_dump(),
        },
        generation = generation,
    )
    return {"conversation_id": conversation_id, "mode": configuration["mode"]}


class PermissionsReading(BaseModel):
    model_config = ConfigDict(extra = "forbid", strict = True)
    terminal: Literal["ask", "auto", "off", "full"]
    edits: Literal["ask", "allow"]
    allow_edits_until_goal_ends: bool
    # Present once, when the plugin could not read or save this conversation's permissions.
    notice: Optional[str] = None


_UNREAD_PERMISSIONS = {"terminal": None, "edits": None, "allow_edits_until_goal_ends": None}
# Qualified, so another plugin's `permissions` command can neither take it over nor make it ambiguous.
_PERMISSIONS_COMMAND = "studio.sandbox-terminal:permissions"


async def _terminal_permissions(
    request: Request, conversation_id: str, generation: int, change: dict
) -> dict:
    """The terminal plugin's `permissions` command: an empty tail reads, a JSON tail changes and reads.

    Every value is null when the plugin is not loaded for this conversation."""
    operation_id = str(uuid.uuid4())
    try:
        runtime = await _runtime(request)
        reply = await runtime.command(
            "command",
            {
                "conversation_id": conversation_id,
                "operation_id": operation_id,
                "name": _PERMISSIONS_COMMAND,
                "tail": json.dumps(change) if change else "",
            },
            expected_generation = generation,
        )
    except CodingRuntimeError as exc:
        if exc.code != "unsupported_command":
            raise _http_error(exc) from exc
        if change:
            raise HTTPException(
                409, "Terminal permissions are unavailable for this conversation."
            ) from exc
        return {"conversation_id": conversation_id, **_UNREAD_PERMISSIONS}
    try:
        if (reply["conversation_id"], reply["operation_id"], reply["outcome"]) != (
            conversation_id,
            operation_id,
            "display",
        ) or reply.get("clipped"):
            raise ValueError
        permissions = PermissionsReading.model_validate_json(reply["text"])
    except (KeyError, TypeError, ValueError) as exc:
        raise HTTPException(
            502, "The terminal plugin reported permissions Studio could not read."
        ) from exc
    return {"conversation_id": conversation_id, **permissions.model_dump(exclude_none = True)}


@_interactive.get("/conversations/{conversation_id}/permissions")
async def permissions(
    conversation_id: str, request: Request, response: Response, generation: Generation
):
    response.headers["Cache-Control"] = "no-store"
    return await _terminal_permissions(request, conversation_id, generation, {})


@_interactive.put("/conversations/{conversation_id}/permissions")
async def set_permissions(
    conversation_id: str, body: PermissionsChange, request: Request, generation: Generation
):
    from state.tool_policy import require_tool_access
    if body.terminal is not None:
        require_tool_access(body.terminal)
    return await _terminal_permissions(
        request, conversation_id, generation, body.model_dump(exclude_unset = True)
    )


@_interactive.post("/conversations/{conversation_id}/plan-actions")
async def decide_plan(
    conversation_id: str, body: PlanSelection, request: Request, generation: Generation
):
    return await _command(
        request,
        "decide_plan",
        {"conversation_id": conversation_id, **body.model_dump(exclude_none = True)},
        generation = generation,
    )


@_interactive.post("/conversations/{conversation_id}/goal")
async def change_goal(
    conversation_id: str, body: GoalChange, request: Request, generation: Generation
):
    return await _command(
        request,
        "change_goal",
        {"conversation_id": conversation_id, **body.model_dump(exclude_unset = True)},
        generation = generation,
    )


@_interactive.post("/conversations/{conversation_id}/user-requests/{user_request_id}/answers")
async def answer_user_request(
    conversation_id: str,
    user_request_id: str,
    body: AnswerSubmission,
    request: Request,
    generation: Generation,
):
    return await _command(
        request,
        "answer",
        {
            "conversation_id": conversation_id,
            "user_request_id": user_request_id,
            **body.model_dump(),
        },
        generation = generation,
    )


@_interactive.get("/conversations/{conversation_id}/commands")
async def discover_commands(conversation_id: str, request: Request):
    return await _command(request, "commands", {"conversation_id": conversation_id})


@_interactive.post("/conversations/{conversation_id}/commands")
async def invoke_command(
    conversation_id: str, body: CommandInvocation, request: Request, generation: Generation
):
    params = {"conversation_id": conversation_id, **body.model_dump()}
    try:
        runtime = await _runtime(request)
        try:
            return await runtime.command("command", params, expected_generation = generation)
        except CodingRuntimeError as exc:
            if exc.code != "conflict":
                raise
        # This operation ID already ran; its receipt says how, and nothing runs again.
        receipt = await runtime.command(
            "command_receipt",
            {"conversation_id": conversation_id, "operation_id": body.operation_id},
        )
    except CodingRuntimeError as exc:
        raise _http_error(exc) from exc
    if receipt.get("status") == "completed" and isinstance(receipt.get("result"), dict):
        return receipt["result"]
    error = receipt.get("error")
    if receipt.get("status") == "failed" and isinstance(error, dict):
        raise _http_error(CodingRuntimeError(str(error.get("code")), str(error.get("message"))))
    raise _http_error(
        CodingRuntimeError(
            "uncertain", "This command is still running. Check its result before you run another."
        )
    )


class CommitMessageRequest(BaseModel):
    model_config = ConfigDict(extra = "forbid")
    comparison: Literal["task", "uncommitted"]


@_interactive.post("/conversations/{conversation_id}/commit-message")
async def write_commit_message(conversation_id: str, body: CommitMessageRequest, request: Request):
    import functools
    import uuid

    from core import coding_commit_message as commit
    from core.coding_runtime import _studio_origin
    from routes.inference import (
        _await_disconnect_then_cancel_task,
        _stop_local_disconnect_cancel_watcher,
    )

    state = await _command(request, "state", {"conversation_id": conversation_id})
    serving = runtime_for(request.app).local_serving
    if state["configuration"].get("provider") != "studio-local" or serving is None:
        return commit.UNAVAILABLE
    if state["active_request"] is not None:
        # One loaded model serves both; a draft mid-turn would stall the agent or wait behind it.
        return commit.BUSY
    model = await commit.loaded_model(state["configuration"]["model"], current_account().username)
    if model is None:
        return commit.UNAVAILABLE

    async def git(operation: dict) -> dict:
        reply = await _command(
            request,
            "command",
            {
                "conversation_id": conversation_id,
                "operation_id": uuid.uuid4().hex,
                "name": _GIT_WORKSPACE_COMMAND,
                "tail": json.dumps(operation),
            },
        )
        try:
            if reply["outcome"] != "display" or reply.get("clipped"):
                raise ValueError
            return json.loads(reply["text"])
        except (KeyError, ValueError):
            raise HTTPException(502, "Git returned an unreadable result. Try again.") from None

    complete = functools.partial(commit.complete, _studio_origin(request), serving.key, model)
    draft = asyncio.create_task(commit.write(git, complete, body.comparison))
    # Closing the model request on disconnect makes Studio cancel its generation.
    watcher = asyncio.create_task(_await_disconnect_then_cancel_task(request, draft))
    try:
        # A disconnect cancels only the draft. Cancelling this handler must
        # still propagate through gather to the draft and back to the server.
        await asyncio.gather(draft, return_exceptions = True)
        return Response(status_code = 499) if draft.cancelled() else draft.result()
    finally:
        await _stop_local_disconnect_cancel_watcher(watcher)


@_interactive.get("/conversations/{conversation_id}/commands/{operation_id}")
async def inspect_command_receipt(conversation_id: str, operation_id: str, request: Request):
    return await _command(
        request,
        "command_receipt",
        {"conversation_id": conversation_id, "operation_id": operation_id},
    )


@_interactive.post("/conversations/{conversation_id}/entries")
async def read_entries(
    conversation_id: str, body: HistorySelection, request: Request, generation: Generation
):
    return await _command(
        request,
        "read_entries",
        {"conversation_id": conversation_id, **body.model_dump()},
        generation = generation,
    )


@_interactive.post("/conversations/{conversation_id}/public-entry")
async def read_public_entry(
    conversation_id: str, body: PublicEntrySelection, request: Request, generation: Generation
):
    try:
        runtime = await _runtime(request)
    except CodingRuntimeError as exc:
        raise _http_error(exc) from exc
    return _SignedInStream(
        NativeContentResponse(runtime, conversation_id, body.model_dump(), generation)
    )


ChildHandle = Annotated[str, ApiPath(min_length = 1, max_length = 128, pattern = r"^[^\x00]+$")]
AttemptNumber = Annotated[int, ApiPath(ge = 1, le = 4294967295)]


@_interactive.get("/conversations/{conversation_id}/children/{handle}/attempts/{attempt}")
async def child_detail(
    conversation_id: str, request: Request, handle: ChildHandle, attempt: AttemptNumber
):
    return await _command(
        request,
        "child_detail",
        {
            "conversation_id": conversation_id,
            "handle": handle,
            "attempt": attempt,
        },
    )


class ChildMessage(BaseModel):
    model_config = ConfigDict(extra = "forbid")
    text: str = Field(min_length = 1)

    @model_validator(mode = "after")
    def bounded_text(self):
        if not self.text.strip() or len(self.text.encode("utf-8")) > 65536:
            raise ValueError("A message to an agent must have text and be at most 64 KiB.")
        return self


_CHILD_REFUSALS = {
    "terminal": "This agent has already finished.",
    "finalizing": "This agent is finishing its report and takes no more input.",
    "attempt_changed": "This agent has started again. Open its latest run.",
}


async def _control_child(request: Request, method: str, params: dict, generation: int):
    """The person acts on exactly one attempt; anything but acceptance changed nothing."""
    result = await _command(request, method, params, generation = generation)
    refusal = _CHILD_REFUSALS.get(result.get("control"))
    if refusal:
        raise _http_error(CodingRuntimeError("conflict", refusal))
    return result


@_interactive.post(
    "/conversations/{conversation_id}/children/{handle}/attempts/{attempt}/messages",
    status_code = 202,
)
async def message_child(
    conversation_id: str,
    body: ChildMessage,
    request: Request,
    handle: ChildHandle,
    attempt: AttemptNumber,
    generation: Generation,
):
    return await _control_child(
        request,
        "message_child",
        {
            "conversation_id": conversation_id,
            "handle": handle,
            "attempt": attempt,
            "text": body.text,
        },
        generation,
    )


@_interactive.post(
    "/conversations/{conversation_id}/children/{handle}/attempts/{attempt}/stop", status_code = 202
)
async def stop_child(
    conversation_id: str,
    request: Request,
    handle: ChildHandle,
    attempt: AttemptNumber,
    generation: Generation,
):
    return await _control_child(
        request,
        "stop_child",
        {
            "conversation_id": conversation_id,
            "handle": handle,
            "attempt": attempt,
        },
        generation,
    )


NativeId = Annotated[str, ApiPath(min_length = 1, max_length = 128, pattern = r"^[^\x00-\x1f\x7f]+$")]


@_interactive.get("/conversations/{conversation_id}/terminals")
async def background_terminals(
    conversation_id: NativeId, request: Request, response: Response, generation: Generation
):
    """The model's background commands; a running one carries the local URL its output names, else null."""
    response.headers["Cache-Control"] = "no-store"
    listing = await _command(
        request, "terminals", {"conversation_id": conversation_id}, generation = generation
    )
    terminals = listing.get("terminals") if isinstance(listing, dict) else None
    if not isinstance(terminals, list) or not all(
        isinstance(row, dict) and isinstance(row.get("launch_id"), str) for row in terminals
    ):
        raise HTTPException(502, "Coding sent a background command list Studio could not read.")

    async def url(row: dict) -> str | None:
        if row.get("status") != "running":
            return None
        try:
            tail = await _command(
                request,
                "terminal_tail",
                {"conversation_id": conversation_id, "launch_id": row["launch_id"]},
                generation = generation,
            )
        except HTTPException:
            return None  # It ended between the two reads.
        return served_url(tail.get("output") if isinstance(tail, dict) else None)

    urls = await asyncio.gather(*(url(row) for row in terminals))
    return {
        "conversation_id": conversation_id,
        "terminals": [{**row, "url": served} for row, served in zip(terminals, urls)],
    }


@_interactive.post("/conversations/{conversation_id}/terminals/{launch_id}/stop")
async def stop_background_terminal(
    conversation_id: NativeId, launch_id: NativeId, request: Request, generation: Generation
):
    """Replies once the command's processes are gone; `stopped` is false when it had already ended."""
    try:
        return await _command(
            request,
            "stop_terminal",
            {"conversation_id": conversation_id, "launch_id": launch_id},
            generation = generation,
        )
    except HTTPException as exc:
        if exc.status_code == 404:
            raise HTTPException(
                404, "This command has already ended.", headers = exc.headers
            ) from exc
        raise


def _attach_command_policy(event) -> None:
    """Start, reset and state events carry the native state, whose shell approvals the composer card describes."""
    try:
        requests = event["state"]["user_requests"]
    except (KeyError, TypeError):
        return
    for user_request in requests if isinstance(requests, list) else ():
        try:
            approval = user_request["approval"]
            tool, call, cwd = approval["tool"], approval["input"], approval["cwd"]
            # Only a run launches its command; inspect and terminate act on a retained session.
            launch = tool == "shell" and call.get("action", "run") == "run"
            command = call["command"]
        except (AttributeError, KeyError, TypeError):
            continue
        if launch and isinstance(command, str) and isinstance(cwd, str):
            approval["policy"] = _command_policy(command, cwd)
            approval["where"] = _home_relative(cwd)
            approval["sandbox"] = coding_terminal.contains(cwd)


def _home_relative(path: str) -> str:
    """A folder as the person reads it, with `~` for this host's home."""
    home = str(Path.home()).rstrip("/")
    return "~" + path[len(home) :] if path == home or path.startswith(home + "/") else path


def _attach_turn_elapsed(event) -> None:
    """A running request's start is plugin clock time, and the browser may be on
    another machine; send how long it has run on this clock instead."""
    if not isinstance(event, dict):
        return
    state = event.get("state")
    for usage in (state.get("usage") if isinstance(state, dict) else None, event.get("usage")):
        execution = usage.get("execution") if isinstance(usage, dict) else None
        started = execution.get("started_at_ms") if isinstance(execution, dict) else None
        if type(started) is int and execution.get("duration_ms") is None:
            execution["elapsed_ms"] = max(0, time.time_ns() // 1_000_000 - started)


# The harness's part size (PROTOCOL.md, view transport), so no browser frame outgrows its own.
_EVENT_PART = 64 * 1024


def _add_fragment(parts: list[dict], item: dict) -> dict | None:
    """Collects one part of an event the harness split and returns the whole item at
    its last part. Raises ValueError for a sequence the harness never sends."""
    event, first = item["event"], parts[0] if parts else item
    data = event.get("data")
    if (
        type(event.get("part")) is not int
        or event["part"] != len(parts)
        or not isinstance(data, str)
        or (item.get("subscription"), item.get("position"))
        != (first.get("subscription"), first.get("position"))
        or sum(len(part["event"]["data"]) for part in parts) + len(data) > VIEW_BUFFER_BYTES
    ):
        raise ValueError("broken event parts")
    parts.append(item)
    if event.get("last") is not True:
        return None
    whole = json.loads("".join(part["event"]["data"] for part in parts))
    parts.clear()
    if (
        not isinstance(whole, dict)
        or not isinstance(whole.get("type"), str)
        or whole["type"] in ("fragment", "closed", "invalidated")
    ):
        raise ValueError("unreadable rebuilt event")
    return {**first, "event": whole}


def _split(envelope: dict) -> list[dict]:
    """A rebuilt event in parts again, as the harness sends one."""
    data = json.dumps(envelope["event"], separators = (",", ":"))
    if len(data) <= _EVENT_PART:
        return [envelope]
    return [
        {
            **envelope,
            "event": {
                "type": "fragment",
                "part": part,
                "last": start + _EVENT_PART >= len(data),
                "data": data[start : start + _EVENT_PART],
            },
        }
        for part, start in enumerate(range(0, len(data), _EVENT_PART))
    ]


def _disconnected(error: CodingRuntimeError) -> str:
    return (
        "event: disconnected\ndata: "
        + json.dumps(
            {"message": error.message, "code": error.code, "requires_reopen": error.requires_reopen}
        )
        + "\n\n"
    )


@_interactive.get("/conversations/{conversation_id}/events")
async def conversation_events(conversation_id: str, request: Request, generation: Generation):
    try:
        runtime = await _runtime(request)
        subscription, queue = await runtime.subscribe(
            conversation_id, expected_generation = generation
        )
        observation_epoch = runtime.observation_epoch
    except CodingRuntimeError as exc:
        raise _http_error(exc) from exc
    account = current_account_id()

    async def events():
        view = (conversation_id, queue)
        _open_views.add(view)
        try:
            # Read once this view can hear of a later handoff, so none is missed.
            metas = await asyncio.to_thread(coding_chats.read, account)
            handoff = metas.get(conversation_id, coding_chats.DEFAULT_META)["plan_handoff"]
            # An event the harness split, until its last part; a new view starts without one.
            parts: list[dict] = []
            quiet = _FIRST_KEEPALIVE
            while not await request.is_disconnected():
                try:
                    item = await asyncio.wait_for(queue.get(), timeout = quiet)
                except asyncio.TimeoutError:
                    yield ": keepalive\n\n"
                    quiet = min(quiet * 2, 10)
                    continue
                quiet = _FIRST_KEEPALIVE
                if isinstance(item, CodingRuntimeError):
                    yield _disconnected(item)
                    return
                event = item.get("event")
                split = isinstance(event, dict) and event.get("type") == "fragment"
                try:
                    if split:
                        item = _add_fragment(parts, item)
                    elif parts and event.get("type") not in ("closed", "invalidated"):
                        raise ValueError("an event came between the parts of another")
                except ValueError:
                    yield _disconnected(
                        CodingRuntimeError(
                            "protocol",
                            "Studio received an update it couldn't read. Reconnect to load the chat again.",
                        )
                    )
                    return
                if item is None:
                    continue
                _attach_command_policy(item.get("event"))
                _attach_turn_elapsed(item.get("event"))
                _attach_plan_handoff(item.get("event"), handoff)
                # Positions are only comparable within the epoch this view was opened in.
                envelope = {**item, "observation_epoch": observation_epoch}
                for frame in _split(envelope) if split else (envelope,):
                    yield "event: view\ndata: " + json.dumps(frame, separators = (",", ":")) + "\n\n"
                if item.get("event", {}).get("type") in ("closed", "invalidated"):
                    return
        finally:
            _open_views.discard(view)

    # Disconnect releases only this view; the conversation keeps running.
    return _SignedInStream(NativeViewResponse(events(), runtime, subscription))


@_interactive.get("/summaries")
async def conversation_summaries(request: Request):
    """Every open conversation's status for the chat list, as `view` events: a `reset`
    with all of them, then each `summary` and `summary_closed` from the plugin."""
    try:
        runtime = await _runtime(request)
        await runtime.watch_summaries()
    except CodingRuntimeError as exc:
        raise _http_error(exc) from exc

    async def events():
        queue = runtime.summaries.watch()
        try:
            quiet = _FIRST_KEEPALIVE
            while not await request.is_disconnected():
                try:
                    item = await asyncio.wait_for(queue.get(), timeout = quiet)
                except asyncio.TimeoutError:
                    yield ": keepalive\n\n"
                    quiet = min(quiet * 2, 10)
                    continue
                quiet = _FIRST_KEEPALIVE
                if isinstance(item, CodingRuntimeError):
                    yield (
                        "event: disconnected\ndata: "
                        + json.dumps({"message": item.message, "code": item.code})
                        + "\n\n"
                    )
                    return
                yield (
                    "event: view\ndata: "
                    + json.dumps({"event": item}, separators = (",", ":"))
                    + "\n\n"
                )
        finally:
            runtime.summaries.unwatch(queue)

    return _SignedInStream(
        StreamingResponse(
            events(),
            media_type = "text/event-stream",
            headers = {"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
        )
    )


router = APIRouter()
router.include_router(_interactive)
router.include_router(_local_models)
router.include_router(_terminal)

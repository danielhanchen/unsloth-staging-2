# SPDX-License-Identifier: AGPL-3.0-only
"""Supervises an account’s live `mimir plugin run studio.frontend` process.

Browser connections never own the process. Bundled development builds keep
their packages and conversations separate from a standalone CLI profile.
"""

from __future__ import annotations

import asyncio
import anyio
import contextlib
import json
import logging
import os
import secrets
import struct
import sys
from pathlib import Path
import tempfile
import uuid
from typing import Any

from core import coding_components, coding_install, coding_terminal
from core.coding_summaries import SummaryBoard
from state import active_generations
from utils.account_context import AccountContext, OWNER_ACCOUNT_ID, current_account

log = logging.getLogger(__name__)
MAX_FRAME = 32 * 1024 * 1024
COMMAND_TIMEOUT = 60
DRAIN_TIMEOUT = 30
TERMINATE_TIMEOUT = 10
PLUGIN_ID = coding_components.FRONTEND
SUMMARIES = "summaries"
# Undelivered view items are bounded by the memory they retain, never by count:
# a view opened mid-turn legitimately replays every native item since the last
# checkpoint before its SSE body drains anything. A parsed item retains about
# 1.5 KiB of Python objects beyond its wire bytes.
VIEW_ITEM_OVERHEAD = 1536
VIEW_BUFFER_BYTES = 2 * MAX_FRAME
TOTAL_VIEW_BUFFER_BYTES = 8 * MAX_FRAME


class ViewQueue(asyncio.Queue):
    """One view's ordered, undelivered items with their retained bytes.

    Unbounded in count, so the response reader never awaits a view consumer.
    """

    def _init(self, maxsize):
        super()._init(maxsize)
        self.bytes = 0
        self._cost = 0

    def _put(self, item):
        self._queue.append((item, self._cost))
        self.bytes += self._cost
        self._cost = 0

    def _get(self):
        item, cost = self._queue.popleft()
        self.bytes -= cost
        return item

    def offer(self, item, size: int) -> None:
        self._cost = size + VIEW_ITEM_OVERHEAD
        self.put_nowait(item)


class CodingRuntimeError(Exception):
    def __init__(
        self,
        code: str,
        message: str,
        overlap: dict | None = None,
        *,
        requires_reopen: bool = False,
    ):
        super().__init__(message)
        self.code = code
        self.message = message
        self.overlap = overlap
        self.requires_reopen = requires_reopen


def _studio_origin(request) -> str | None:
    import ipaddress
    from urllib.parse import urlsplit

    origin = os.environ.get("UNSLOTH_MIMIR_STUDIO_URL")
    if not origin:
        server = request.scope.get("server")
        if not server:
            return
        port = server[1]
        if not isinstance(port, int) or not 1 <= port <= 65535:
            return
        origin = f"http://127.0.0.1:{port}"

    try:
        parsed = urlsplit(origin)
        loopback = ipaddress.ip_address(parsed.hostname or "").is_loopback
        port = parsed.port  # Validate malformed/out-of-range ports before minting.
        valid = (
            loopback
            and parsed.scheme == "http"
            and (port is None or 1 <= port <= 65535)
            and not parsed.username
            and not parsed.password
            and parsed.path in ("", "/")
            and not parsed.query
            and not parsed.fragment
        )
    except ValueError:
        valid = False
    if not valid:
        # Match native's numeric-loopback HTTP contract, not browser Host/DNS.
        raise CodingRuntimeError(
            "invalid",
            "UNSLOTH_MIMIR_STUDIO_URL must be a plain loopback address such as http://127.0.0.1:8888.",
        )
    return origin.rstrip("/")


class CodingRuntime:
    def __init__(self, executable: str | None = None):
        # Native positions are comparable only within one process incarnation.
        # An opaque random epoch scopes browser observation, not execution authority.
        self.observation_epoch = uuid.uuid4().hex
        agent = coding_install.locate()
        self._fixed_executable = bool(executable)
        self.executable = executable or (agent.executable if agent else "mimir")
        self.bundle = agent.plugins if agent else None
        # Lets the terminal plugin ask Studio about a command, and nothing else.
        self.terminal_key = secrets.token_urlsafe(32)
        self.process: asyncio.subprocess.Process | None = None
        self._start_lock = asyncio.Lock()
        self._write_lock = asyncio.Lock()
        self._pending: dict[int, asyncio.Future] = {}
        self._opening_views: set[int] = set()
        self._subscriptions: dict[str, ViewQueue] = {}
        self.summaries = SummaryBoard()
        self._summaries_generation: int | None = None
        self._summaries_lock = asyncio.Lock()
        self._overflowed: set[str] = set()
        self._abandoned_views: set[int] = set()
        self._cleanup_tasks: set[asyncio.Task] = set()
        self._content_files: set = set()
        self._shutdown_task: asyncio.Task | None = None
        self._sequence = 0
        self._reader: asyncio.Task | None = None
        self._stderr: asyncio.Task | None = None
        self._failure: CodingRuntimeError | None = None
        self._closing = False
        self.local_serving = None
        self._local_key_id: int | None = None
        self._local_origin: str | None = None
        self._maintaining = False
        self._expected_exit = False
        self._maintenance_lock = asyncio.Lock()
        self._close_task: asyncio.Task | None = None
        self._restart_task: asyncio.Task | None = None
        self._generation = 0
        # A backend restart must not reset the browser's ownership fence to the
        # same small counter. Keep JS-safe unique epochs, monotonic per supervisor.
        self._next_generation = secrets.randbelow(1 << 50) + 1
        self._cleanup: dict[str, Any] | None = None
        self._cleanup_failed = False
        self._local_cleanup_pending = False
        self._restart_uncertain = False
        self._restart_prepared = False
        self._component_task: asyncio.Task[coding_components.Setup] | None = None
        self._git_enabled = False
        account = current_account()
        self._account = account
        self._login_retired = False
        self._owner_session = account.account_id == OWNER_ACCOUNT_ID and not account.via_api_key
        self._connection_origin: str | None = None
        self._connection_account: AccountContext | None = None
        self._connection_token: str | None = None
        self._connection_snapshot: list | None = []
        self._connection_formats: list[str] | None = None
        self._connection_lock = asyncio.Lock()
        self._capability_directory: tempfile.TemporaryDirectory | None = None
        self._capability_lock = asyncio.Lock()

    async def _check_components(self, *, wait: bool) -> coding_components.Setup:
        # Share cold compilation across simultaneous tabs and first commands.
        # A browser disconnect must not interrupt another tab's setup.
        if self._component_task is None:
            # The desktop app can install or update the agent while Studio runs.
            if (
                self.process is None
                and not self._fixed_executable
                and (agent := await asyncio.to_thread(coding_install.locate))
            ):
                self.executable, self.bundle = agent
        if self._component_task is None:
            self._component_task = asyncio.create_task(
                coding_components.prepare(self.executable, self._environment(), self.bundle)
            )
        task = self._component_task
        if not wait:
            done, _ = await asyncio.wait({task}, timeout = 0.25)
            if not done:
                return coding_components.Setup("checking")
        setup = await asyncio.shield(task)
        if setup.state != "ready" and self._component_task is task:
            self._component_task = None
        return setup

    def _terminal_runner_allowed(self) -> bool:
        if not self._owner_session:
            return False
        from auth.policy import installation_has_managed_accounts
        return not installation_has_managed_accounts()

    def _environment(self) -> dict[str, str]:
        environment = dict(os.environ)
        environment.pop("MIMIR_HOST_CONFIG", None)
        environment.pop("MIMIR_WATCH_PASSWORD", None)
        environment.pop("UNSLOTH_MIMIR_PLUGINS", None)
        # A trusted project's settings can change plugin selection after the
        # global catalog check. The host enforces this for children and reloads too.
        requirements = environment.get("MIMIR_REQUIRED_SESSION_PLUGINS")
        environment["MIMIR_REQUIRED_SESSION_PLUGINS"] = (
            f"{coding_components.TERMINAL},{requirements}"
            if requirements
            else coding_components.TERMINAL
        )
        if self.bundle:
            environment["MIMIR_CODING_AGENT_DIR"] = str(coding_install.profile_dir())
        # Neither installer nor native guests inherit an old incarnation's descriptor.
        environment.pop("MIMIR_STUDIO_LOCAL_FD", None)
        for key in list(environment):
            # A command outside the sandbox inherits these, and they open Studio itself.
            if key.startswith(("UNSLOTH_CODING_", "UNSLOTH_STUDIO_DESKTOP_OWNER_")) or (
                key.startswith("UNSLOTH_") and key.endswith(("_SECRET", "_PASSWORD", "_TOKEN"))
            ):
                environment.pop(key)
        if self._owner_session:
            environment["UNSLOTH_CODING_MCP_PYTHON"] = sys.executable
            environment["UNSLOTH_CODING_MCP_CHECK"] = str(
                Path(__file__).resolve().parents[1] / "coding_mcp_check.py"
            )
        # Membership can change during a conversation. Studio checks it before
        # any approval and again at launch, without restarting Mimir.
        if self._owner_session and self._connection_origin:
            environment["UNSLOTH_CODING_TERMINAL_HOST"] = self._connection_origin.partition("://")[
                2
            ]
            environment["UNSLOTH_CODING_TERMINAL_KEY"] = self.terminal_key
            if coding_terminal.SANDBOXED:
                environment["UNSLOTH_CODING_SANDBOX_PYTHON"] = sys.executable
                environment["UNSLOTH_CODING_SANDBOX_RUNNER"] = str(
                    Path(__file__).resolve().parents[1] / "coding_sandbox_terminal.py"
                )
        return environment

    def status(self) -> dict[str, Any]:
        state = "not_started"
        if self._cleanup_failed:
            state = "cleanup_failed"
        elif self._maintaining and not self._closing:
            state = "restarting"
        elif self._failure and not self._closing:
            state = "disconnected"
        elif self._closing:
            state = "stopped" if self._close_task and self._close_task.done() else "stopping"
        elif self._restart_uncertain:
            state = "maintenance_unconfirmed"
        elif self._restart_prepared:
            state = "restart_prepared"
        elif self.process is not None:
            state = "running"
        return {"state": state, "generation": self._generation, "cleanup": self._cleanup}

    async def inspect_status(self) -> dict[str, Any]:
        # A lost restart ACK is reconciled by asking, never by stopping the process.
        if (
            self._restart_uncertain
            and not self._maintaining
            and not self._failure
            and not self._closing
        ):
            generation, process = self._generation, self.process
            try:
                result = await self._request("maintenance_status", maintenance = True)
                if self._generation != generation or self.process is not process or self._closing:
                    return self.status()
                if (
                    not isinstance(result, dict)
                    or type(result.get("admitted")) is not bool
                    or type(result.get("cleanup_failed")) is not bool
                ):
                    raise CodingRuntimeError(
                        "uncertain",
                        "Studio couldn't confirm whether Coding can restart. Try again.",
                    )
                self._restart_uncertain = False
                self._restart_prepared = result["admitted"]
                if result["cleanup_failed"]:
                    self._cleanup_failed = True
                    self._record_cleanup(False, False, None)
            except CodingRuntimeError:
                # A failed inspection leaves the process and the unknown state as they are.
                pass
        status = self.status()
        if self._closing or self._maintaining:
            return status
        setup = await self._check_components(wait = False)
        status["setup"] = {"state": setup.state}
        if setup.message:
            status["setup"]["message"] = setup.message
        if setup.state == "ready":
            status["terminal_permissions"] = (
                "available" if self._terminal_runner_allowed() else "unavailable"
            )
            status["terminal_sandbox"] = coding_terminal.SANDBOXED
            status["git_workspace"] = setup.git_enabled
        return status

    async def configure_local_serving(self, request) -> None:
        """Point Mimir's Studio-local provider at this server's listening socket.

        The origin comes from the socket (or UNSLOTH_MIMIR_STUDIO_URL), never the
        Host header.
        """
        origin = _studio_origin(request)
        if not origin:
            return
        if not current_account().is_signed_in_owner:
            raise CodingRuntimeError("denied", "Sign in to Studio to use Code.")
        self._connection_origin = origin
        if os.environ.get("UNSLOTH_MIMIR_LOCAL_SERVING") == "0":
            return
        # Setup, process publication and shutdown share one linearization lock.
        async with self._start_lock:
            if self._maintaining:
                raise CodingRuntimeError("busy", "Coding is restarting. Try again in a moment.")
            if self._closing:
                raise CodingRuntimeError("unavailable", "Studio is shutting down.")
            if self.local_serving is not None:
                if self._local_origin != origin:
                    raise CodingRuntimeError(
                        "conflict", "Studio's address changed. Restart Coding to use it."
                    )
                return
            if self.process is not None:
                raise CodingRuntimeError(
                    "busy",
                    "Coding started without access to Studio's local models. Restart Coding to use them.",
                )
            await self._mint_local_serving(origin)

    async def _mint_local_serving(self, origin: str) -> None:
        # Both first launch and restart use the current authenticated device.
        # The generation fence also catches a password reset during the mint.
        from auth.storage import CredentialRotated, create_api_key, revoke_internal_api_key
        from core.coding_local_models import CodingLocalServing

        account = current_account()
        if not account.is_signed_in_owner:
            raise CodingRuntimeError("denied", "Sign in to Studio to use Code.")
        if self._local_key_id is not None:
            # A failed cancellation retirement remains owned. Never overwrite
            # that receipt with a new mint while its credential may be live.
            try:
                await asyncio.to_thread(revoke_internal_api_key, self._local_key_id)
            except Exception:
                raise CodingRuntimeError(
                    "unavailable",
                    "Coding couldn't revoke its previous Studio access key. Check Studio's credential storage, then try again.",
                ) from None
            self._local_key_id = None
        incarnation = str(uuid.uuid4())
        mint = asyncio.create_task(
            asyncio.to_thread(
                create_api_key,
                account.username,
                "mimir coding " + incarnation,
                internal = True,
                expect_gen = account.credential_gen,
            )
        )
        try:
            key, record = await asyncio.shield(mint)
        except asyncio.CancelledError:
            # Retain an independent cleanup task: repeated Task.cancel() must
            # not propagate into mint/revocation while SQLite keeps running.
            async def retire_mint():
                try:
                    _key, minted = await mint
                except CredentialRotated:
                    return
                self._local_key_id = minted["id"]
                await asyncio.to_thread(revoke_internal_api_key, minted["id"])
                self._local_key_id = None

            retirement = asyncio.create_task(retire_mint())
            self._cleanup_tasks.add(retirement)
            retirement.add_done_callback(self._cleanup_tasks.discard)
            with anyio.CancelScope(shield = True):
                while not retirement.done():
                    try:
                        await asyncio.shield(retirement)
                    except asyncio.CancelledError:
                        continue
                retirement.result()
            raise
        except CredentialRotated:
            raise CodingRuntimeError(
                "denied", "Your Studio sign-in changed. Sign in again, then try again."
            ) from None
        self._local_key_id = record["id"]
        if self._closing:
            with anyio.CancelScope(shield = True):
                await self._close_local_serving(clean = True)
            raise CodingRuntimeError("unavailable", "Studio is shutting down.")
        self._local_origin = origin
        self.local_serving = CodingLocalServing(incarnation, key, account.username)

    async def start(self, *, maintenance: bool = False) -> None:
        async with self._start_lock:
            if active_generations.fenced(self._account.account_id):
                raise CodingRuntimeError("denied", "This Studio account is disabled.")
            if self._maintaining and not maintenance:
                raise CodingRuntimeError("busy", "Coding is restarting. Try again in a moment.")
            if self._closing:
                raise CodingRuntimeError("unavailable", "Studio is shutting down.")
            if self._failure:
                # Never restart implicitly: a lost response may have opened a saved conversation.
                raise self._failure
            if self.process is not None:
                return
            setup = await self._check_components(wait = True)
            if setup.state != "ready":
                raise CodingRuntimeError(
                    "unavailable", setup.message or "Check the Code installation."
                )
            self._git_enabled = setup.git_enabled
            try:
                environment = self._environment()
                if self._owner_session:
                    self._capability_directory = tempfile.TemporaryDirectory(
                        prefix = "studio-coding-"
                    )
                    catalog = Path(self._capability_directory.name) / "capabilities.json"
                    catalog.write_text(
                        '{"mcpServers":{},"agentSkillDirectories":[]}', encoding = "utf-8"
                    )
                    environment["MIMIR_HOST_CONFIG"] = str(catalog)
                serving = self.local_serving
                with (
                    coding_install.lend_local_models(
                        self._local_origin, serving.key, serving.incarnation
                    )
                    if serving is not None
                    else contextlib.nullcontext(({}, {}))
                ) as (variables, inherited):
                    self.process = await asyncio.create_subprocess_exec(
                        self.executable,
                        "plugin",
                        "run",
                        PLUGIN_ID,
                        stdin = asyncio.subprocess.PIPE,
                        stdout = asyncio.subprocess.PIPE,
                        stderr = asyncio.subprocess.PIPE,
                        limit = MAX_FRAME + 4,
                        env = {**environment, **variables},
                        **inherited,
                    )
            except OSError as exc:
                if self._capability_directory is not None:
                    self._capability_directory.cleanup()
                    self._capability_directory = None
                raise CodingRuntimeError(
                    "unavailable",
                    "Coding couldn't start its coding agent. Update or reinstall the Unsloth app, then try again.",
                ) from exc
            self._connection_account = None
            self._connection_token = None
            self._connection_snapshot = []
            self._connection_formats = None
            if self._generation:
                self.observation_epoch = uuid.uuid4().hex
            self._generation = self._next_generation
            self._next_generation += 1
            self._reader = asyncio.create_task(self._read_responses())
            self._stderr = asyncio.create_task(self._drain_stderr())

    async def _drain_stderr(self) -> None:
        assert self.process and self.process.stderr
        # Discarded: stderr may carry configuration or credentials.
        while await self.process.stderr.read(8192):
            pass

    def _fail(self, error: CodingRuntimeError) -> None:
        self._failure = error
        for content in tuple(self._content_files):
            self.release_content(content)
        for future in self._pending.values():
            if not future.done():
                future.set_exception(error)
        self._pending.clear()
        for queue in self._subscriptions.values():
            while not queue.empty():
                queue.get_nowait()
            queue.put_nowait(error)
        self.summaries.end(error)

    def _release_late_view(self, result: Any) -> None:
        if isinstance(result, dict) and isinstance(result.get("subscription"), str):
            task = asyncio.create_task(self.unsubscribe(result["subscription"]))
            self._cleanup_tasks.add(task)
            task.add_done_callback(self._cleanup_tasks.discard)

    def _bound_views(self, subscription: str) -> None:
        # Never await a view here: this reader also delivers Stop and every other
        # reply. A consumer that stopped draining loses only its own view; under
        # aggregate pressure the largest backlog goes, never a draining neighbour.
        if self._subscriptions[subscription].bytes > VIEW_BUFFER_BYTES:
            self._overflow(subscription)
        while sum(queue.bytes for queue in self._subscriptions.values()) > TOTAL_VIEW_BUFFER_BYTES:
            self._overflow(max(self._subscriptions, key = lambda key: self._subscriptions[key].bytes))

    def _overflow(self, subscription: str) -> None:
        queue = self._subscriptions[subscription]
        while not queue.empty():
            queue.get_nowait()
        queue.put_nowait(
            CodingRuntimeError(
                "disconnected",
                "Live updates for this conversation fell behind. Reconnect to catch up.",
            )
        )
        # Retain the failure, not a partial suffix masquerading as complete.
        self._overflowed.add(subscription)

    async def _read_responses(self) -> None:
        assert self.process and self.process.stdout
        try:
            while True:
                header = await self.process.stdout.readexactly(4)
                size = struct.unpack(">I", header)[0]
                if size == 0 or size > MAX_FRAME:
                    raise ValueError("invalid frame size")
                payload = json.loads(await self.process.stdout.readexactly(size))
                if not isinstance(payload, dict):
                    raise ValueError("invalid response envelope")
                if payload.get("subscription") == SUMMARIES:
                    self.summaries.apply(payload.get("event"))
                    continue
                if isinstance(payload.get("subscription"), str):
                    subscription = payload["subscription"]
                    queue = self._subscriptions.get(subscription)
                    if queue is not None and subscription not in self._overflowed:
                        queue.offer(payload, size)
                        self._bound_views(subscription)
                    continue
                if type(payload.get("id")) is not int:
                    raise ValueError("invalid response identity")
                # Validate before removing the matching future. Otherwise a malformed
                # error would orphan that command when the reader fails the transport.
                if "error" in payload:
                    error = payload["error"]
                    if not isinstance(error, dict) or not all(
                        isinstance(error.get(key), str) for key in ("code", "message")
                    ):
                        raise ValueError("invalid error envelope")
                    if error["code"] == "overlap_required":
                        overlap = error.get("overlap")
                        if (
                            not isinstance(overlap, dict)
                            or not isinstance(overlap.get("cwd"), str)
                            or not overlap["cwd"]
                            or not isinstance(overlap.get("conversations"), list)
                            or not 1 <= len(overlap["conversations"]) <= 32
                            or any(
                                not isinstance(row, dict)
                                or not isinstance(row.get("id"), str)
                                or not row["id"]
                                for row in overlap["conversations"]
                            )
                        ):
                            raise ValueError("invalid overlap refusal")
                identifier = payload["id"]
                future = self._pending.pop(identifier, None)
                if identifier in self._abandoned_views:
                    self._abandoned_views.discard(identifier)
                    # The caller timed out, not the native admission. Reconcile
                    # the late resource without blocking this response reader.
                    self._release_late_view(payload.get("result"))
                    continue
                if future is None or future.done():
                    continue
                if "error" in payload:
                    error = payload["error"]
                    future.set_exception(
                        CodingRuntimeError(
                            error["code"],
                            error["message"],
                            error.get("overlap"),
                            # A retired/closed attachment cannot be repaired by view
                            # retries. Other missing resources do not imply owner loss.
                            requires_reopen = identifier in self._opening_views
                            and error["code"] in ("not_found", "closed"),
                        )
                    )
                elif "result" in payload:
                    result = payload["result"]
                    if (
                        identifier in self._opening_views
                        and isinstance(result, dict)
                        and isinstance(result.get("subscription"), str)
                    ):
                        # Only view admission acquires a queue. Answer ACKs echo the
                        # existing subscription; replacing it strands the SSE reader.
                        # Register before waking the command caller: a native start may
                        # immediately follow the response in the very same pipe read.
                        queue = ViewQueue()
                        self._subscriptions[result["subscription"]] = queue
                        if "event" in result:
                            queue.offer(result, size)
                            self._bound_views(result["subscription"])
                    future.set_result(result)
                else:
                    future.set_exception(
                        CodingRuntimeError("protocol", "Coding sent an invalid response.")
                    )
        except (asyncio.IncompleteReadError, OSError, ValueError, KeyError, TypeError):
            error = CodingRuntimeError(
                "disconnected",
                "Coding stopped unexpectedly. Restart Coding, then reopen your conversation.",
                requires_reopen = True,
            )
            self._fail(error)
            if not self._expected_exit:
                # Reap the process; the failure stays until an explicit restart.
                self._shutdown_task = asyncio.create_task(self._finish_process(False))

    async def command(
        self,
        method: str,
        params: dict[str, Any] | None = None,
        *,
        expected_generation: int | None = None,
    ) -> Any:
        if expected_generation is not None and expected_generation != self._generation:
            raise CodingRuntimeError(
                "runtime_changed",
                "Coding was restarted. Reopen this conversation to continue.",
                requires_reopen = True,
            )
        await self.start()
        if method == "command" and params:
            name = params.get("name")
            if (
                name in {"git-workspace", f"{coding_components.GIT}:git-workspace"}
                and not self._git_enabled
            ):
                raise CodingRuntimeError(
                    "unsupported_command",
                    "Install a compatible Git workspace plugin to use Git in Code.",
                )
            # The permissions endpoint and direct commands share this path.
            # Membership can change during a session. Reads and edit settings
            # stay available, but a hidden terminal policy must not be changed.
            if name in {"permissions", f"{coding_components.TERMINAL}:permissions"} and params.get(
                "tail"
            ):
                try:
                    change = json.loads(params["tail"])
                except (ValueError, RecursionError):
                    change = None  # The plugin reports malformed commands.
                if (
                    isinstance(change, dict)
                    and "terminal" in change
                    and not self._terminal_runner_allowed()
                ):
                    raise CodingRuntimeError(
                        "unsupported_command",
                        "Terminal permissions are unavailable on this installation.",
                    )
        if self._connection_origin and method in {
            "catalog",
            "models",
            "models.refresh",
            "create",
            "open",
            "configure",
        }:
            if expected_generation is None:
                expected_generation = self._generation
            await self._sync_connections(expected_generation, catalog_method = method)
        if method in {"create", "open"} and self._capability_directory is not None:
            from core.coding_capabilities import write_catalog
            if expected_generation is None:
                expected_generation = self._generation
            async with self._capability_lock:
                directory = self._capability_directory
                if directory is not None and expected_generation == self._generation:
                    try:
                        await anyio.to_thread.run_sync(
                            write_catalog, Path(directory.name) / "capabilities.json"
                        )
                    except OSError as exc:
                        raise CodingRuntimeError(
                            "unavailable", "Studio could not prepare the Coding capabilities."
                        ) from exc
        return await self._request(method, params, expected_generation = expected_generation)

    async def _sync_connections(
        self,
        generation: int,
        *,
        catalog_method: str | None = None,
    ) -> None:
        from core.coding_connections import provider_snapshot, refresh_codex_catalogs

        account = current_account()
        if account.via_api_key or not account.credential_gen:
            return
        async with self._connection_lock:
            if generation != self._generation:
                raise CodingRuntimeError(
                    "runtime_changed",
                    "Coding restarted. Reopen the conversation.",
                    requires_reopen = True,
                )
            if (
                self._connection_account != account
                or self._connection_account.credential_gen != account.credential_gen
            ):
                self._connection_account = account
                self._connection_token = secrets.token_urlsafe(32)
            if catalog_method in {"catalog", "models", "models.refresh"}:
                await refresh_codex_catalogs(force = catalog_method == "models.refresh")
            snapshot = await asyncio.to_thread(
                provider_snapshot, self._connection_origin, self._connection_token
            )
            if any("api_format" in provider for provider in snapshot):
                if self._connection_formats is None:
                    formats = await self._request(
                        "connection_formats", {}, expected_generation = generation
                    )
                    if not isinstance(formats, list) or not all(
                        isinstance(fmt, str) for fmt in formats
                    ):
                        raise CodingRuntimeError(
                            "protocol", "Coding returned invalid connection formats."
                        )
                    self._connection_formats = formats
                snapshot = [
                    p
                    for p in snapshot
                    if p.get("api_format", "chat_completions") in self._connection_formats
                ]
            if snapshot == self._connection_snapshot:
                return
            # If the ACK is lost, even a change back to the previous snapshot must be replayed.
            self._connection_snapshot = None
            await self._request(
                "sync_providers", {"providers": snapshot}, expected_generation = generation
            )
            self._connection_snapshot = snapshot

    async def _request(
        self,
        method: str,
        params: dict[str, Any] | None = None,
        *,
        maintenance: bool = False,
        expected_generation: int | None = None,
    ) -> Any:
        assert self.process and self.process.stdin
        generation = self._generation
        process = self.process
        if (
            method != "close_public_entry"
            and len(self._pending) + len(self._abandoned_views) >= 128
        ):
            raise CodingRuntimeError("limit", "Coding is busy. Try again in a moment.")
        self._sequence += 1
        identifier = self._sequence
        data = json.dumps(
            {"id": identifier, "method": method, "params": params or {}},
            separators = (",", ":"),
            allow_nan = False,
        ).encode()
        if len(data) > MAX_FRAME:
            raise CodingRuntimeError("invalid", "This request is too large for Coding.")
        future = asyncio.get_running_loop().create_future()
        self._pending[identifier] = future
        if method == "view":
            self._opening_views.add(identifier)
        delivered = False
        written = False
        drained = False
        try:
            with anyio.fail_after(COMMAND_TIMEOUT):
                async with self._write_lock:
                    if (self._maintaining or self._closing) and not maintenance:
                        raise CodingRuntimeError(
                            "busy", "Coding is restarting. Try again in a moment."
                        )
                    if self._failure:
                        raise self._failure
                    if not maintenance and (
                        self._restart_prepared
                        or (self._restart_uncertain and method in ("create", "open", "prompt"))
                    ):
                        raise CodingRuntimeError(
                            "busy", "Coding is finishing a restart. Try again in a moment."
                        )
                    if expected_generation is not None and expected_generation != self._generation:
                        raise CodingRuntimeError(
                            "runtime_changed",
                            "Coding was restarted. Reopen this conversation to continue.",
                            requires_reopen = True,
                        )
                    if self.process is not process or self._generation != generation:
                        raise CodingRuntimeError(
                            "disconnected",
                            "Coding was restarted before this was sent. Reopen this conversation, then try again.",
                        )
                    process.stdin.write(struct.pack(">I", len(data)) + data)
                    written = True
                    await process.stdin.drain()
                drained = True
                result = await asyncio.shield(future)
            delivered = True
            if (
                method in ("create", "open")
                and isinstance(result, dict)
                and isinstance(result.get("info"), dict)
            ):
                # Pin the HTTP owner to the incarnation that accepted it, not a
                # later status poll (which may race deliberate reopen).
                result = {**result, "info": {**result["info"], "runtime_generation": generation}}
            return result
        except TimeoutError as exc:
            if self._failure:
                raise self._failure from exc
            if not written:
                raise CodingRuntimeError(
                    "busy", "Coding is busy sending another request. Nothing was sent; try again."
                ) from exc
            error = CodingRuntimeError(
                "uncertain",
                "Coding didn't respond in time. Check the conversation before trying again.",
                requires_reopen = not drained,
            )
            if not drained:
                self._fail(error)
                self._expected_exit = True
                if self._shutdown_task is None:
                    self._shutdown_task = asyncio.create_task(self._finish_process(False))
            raise error from exc
        except (BrokenPipeError, ConnectionResetError) as exc:
            raise CodingRuntimeError(
                "disconnected",
                "Coding stopped unexpectedly. Restart Coding, then reopen your conversation.",
            ) from exc
        finally:
            self._pending.pop(identifier, None)
            self._opening_views.discard(identifier)
            if method == "view" and written and not delivered and not self._failure:
                if future.done() and not future.cancelled():
                    if future.exception() is None:
                        self._release_late_view(future.result())
                else:
                    self._abandoned_views.add(identifier)
            if not future.done():
                future.cancel()
            elif not future.cancelled():
                future.exception()  # Observe a failure delivered before a write refusal.

    def release_content(self, content) -> None:
        self._content_files.discard(content)
        content.close()

    async def public_entry(
        self, conversation_id: str, cut: dict, entry_id: str, *, expected_generation: int
    ):
        identity = {
            "conversation_id": conversation_id,
            "cut": cut,
            "entry_id": entry_id,
            "transfer_id": uuid.uuid4().hex,
        }
        selection = {"conversation_id": conversation_id, "transfer_id": identity["transfer_id"]}
        content = tempfile.TemporaryFile(mode = "w+b")
        self._content_files.add(content)
        complete = False
        try:
            opened = await self.command(
                "open_public_entry", identity, expected_generation = expected_generation
            )
            if opened != identity:
                raise CodingRuntimeError(
                    "protocol", "Coding couldn't read this message. Try again."
                )
            offset = 0
            while True:
                chunk = await self.command(
                    "read_public_entry",
                    {**selection, "max_bytes": 65536},
                    expected_generation = expected_generation,
                )
                if (
                    not isinstance(chunk, dict)
                    or any(chunk.get(key) != value for key, value in identity.items())
                    or type(chunk.get("offset")) is not int
                    or chunk["offset"] != offset
                    or not isinstance(chunk.get("data"), str)
                    or type(chunk.get("done")) is not bool
                    or (not chunk["data"] and not chunk["done"])
                ):
                    raise CodingRuntimeError(
                        "protocol", "Coding couldn't read this message completely. Try again."
                    )
                data = chunk["data"].encode("utf-8")
                await anyio.to_thread.run_sync(content.write, data)
                offset += len(data)
                if chunk["done"]:
                    break
            content.seek(0)
            complete = True
        finally:

            async def release():
                if (
                    self._generation == expected_generation
                    and self.process is not None
                    and not self._failure
                ):
                    await self._request(
                        "close_public_entry",
                        selection,
                        maintenance = True,
                        expected_generation = expected_generation,
                    )

            cleanup = asyncio.create_task(release())
            self._cleanup_tasks.add(cleanup)
            cleanup.add_done_callback(self._cleanup_tasks.discard)
            cancelled = False
            try:
                with anyio.CancelScope(shield = True):
                    while not cleanup.done():
                        try:
                            await asyncio.shield(cleanup)
                        except asyncio.CancelledError:
                            cancelled = True
                    cleanup.result()
            except BaseException:
                self.release_content(content)
                raise
            if not complete or cancelled:
                self.release_content(content)
            if cancelled:
                raise asyncio.CancelledError
        return content

    async def subscribe(
        self,
        conversation_id: str,
        *,
        expected_generation: int | None = None,
    ) -> tuple[str, asyncio.Queue]:
        opening = asyncio.create_task(
            self.command(
                "view",
                {"conversation_id": conversation_id},
                expected_generation = expected_generation,
            )
        )
        try:
            result = await asyncio.shield(opening)
        except asyncio.CancelledError:
            # A browser can leave after native admission but before the response.
            # Reconcile this view acquisition; never close the conversation owner.
            with anyio.CancelScope(shield = True):
                try:
                    result = await opening
                    await self.unsubscribe(result["subscription"])
                except CodingRuntimeError:
                    pass
            raise
        key = result["subscription"]
        return key, self._subscriptions[key]

    async def watch_summaries(self) -> None:
        """Subscribes this process to every open conversation's summary, once per process."""
        async with self._summaries_lock:
            await self.start()
            generation = self._generation
            if self._summaries_generation == generation:
                return
            reply = await self.command(SUMMARIES, {}, expected_generation = generation)
            if reply != {"subscription": SUMMARIES}:
                raise CodingRuntimeError("protocol", "Coding sent an invalid response.")
            self._summaries_generation = generation

    async def unsubscribe(self, subscription: str) -> None:
        queue = self._subscriptions.get(subscription)
        if queue is not None:
            while not queue.empty():
                queue.get_nowait()
        self._subscriptions.pop(subscription, None)
        self._overflowed.discard(subscription)
        if self._failure or self._closing:
            return
        try:
            await self.command("close_view", {"subscription": subscription})
        except CodingRuntimeError:
            log.warning("Native coding view cleanup was not confirmed")

    async def _finish_process(self, native_confirmed: bool) -> dict[str, Any]:
        process = self.process
        forced = bool(self._cleanup and self._cleanup["forced"])
        if process is not None:
            stdin = getattr(process, "stdin", None)
            if stdin:
                stdin.close()  # EOF still invokes native activation recovery.
            if process.returncode is None:
                try:
                    await asyncio.wait_for(process.wait(), timeout = DRAIN_TIMEOUT)
                except asyncio.TimeoutError:
                    forced = True
                    with contextlib.suppress(ProcessLookupError):
                        process.terminate()
                    try:
                        await asyncio.wait_for(process.wait(), timeout = TERMINATE_TIMEOUT)
                    except asyncio.TimeoutError:
                        with contextlib.suppress(ProcessLookupError):
                            process.kill()
                        await process.wait()
            else:
                await process.wait()
            for task in (self._reader, self._stderr):
                if task and task is not asyncio.current_task():
                    if not task.done():
                        task.cancel()
                    with contextlib.suppress(asyncio.CancelledError):
                        await task
        async with self._capability_lock:
            if self._capability_directory is not None:
                self._capability_directory.cleanup()
                self._capability_directory = None
        exit_code = process.returncode if process else None
        local_confirmed = await self._finish_local_cleanup(
            clean = native_confirmed and not forced and exit_code == 0
        )
        if not local_confirmed:
            self._cleanup_failed = True
        if self._cleanup_tasks:
            await asyncio.gather(*tuple(self._cleanup_tasks), return_exceptions = True)
        self._abandoned_views.clear()
        for content in tuple(self._content_files):
            self.release_content(content)
        return self._record_cleanup(
            native_confirmed, forced, exit_code, local_confirmed = local_confirmed
        )

    def _record_cleanup(
        self,
        native_confirmed: bool,
        forced: bool,
        exit_code: int | None,
        *,
        local_confirmed: bool = True,
    ) -> dict[str, Any]:
        confirmed = native_confirmed and not forced and exit_code == 0 and local_confirmed
        self._cleanup = {
            "confirmed": confirmed,
            "native_drain_confirmed": native_confirmed,
            "exit_code": exit_code,
            "forced": forced,
            "message": "Coding stopped cleanly."
            if confirmed
            else "Coding didn't confirm that it stopped cleanly. Tools, subagents or local models it started may "
            "still be running; check the Studio host before continuing.",
        }
        if not confirmed:
            log.error("Mimir cleanup was not confirmed (exit=%s, forced=%s)", exit_code, forced)
        return self._cleanup

    async def _drain(self, method: str) -> dict[str, Any]:
        confirmed = False
        result = None
        try:
            if self.process is not None and self.process.returncode is None and not self._failure:
                result = await self._request(method, maintenance = True)
                confirmed = isinstance(result, dict) and result.get("cleanup_confirmed") is True
        except CodingRuntimeError as exc:
            if method == "prepare_restart":
                # No native permission means no EOF/termination. Even a lost ACK
                # is not permission to cancel busy hosted work.
                if exc.code in ("uncertain", "disconnected"):
                    self._restart_uncertain = True
                elif exc.code == "cleanup_failed":
                    self._cleanup_failed = True
                    self._record_cleanup(False, False, None)
                raise
            log.error("Mimir native drain was not confirmed (%s)", exc.code)
        if method == "prepare_restart" and not confirmed:
            self._restart_uncertain = True
            raise CodingRuntimeError(
                "uncertain",
                "Coding didn't confirm the restart and is still running. Check its status before trying again.",
            )
        self._expected_exit = True
        if self._shutdown_task:
            await asyncio.shield(self._shutdown_task)
        cleanup = await self._finish_process(confirmed)
        # Report which conversations the drain closed.
        ids = result.get("conversation_ids") if isinstance(result, dict) else None
        if (
            isinstance(ids, list)
            and len(ids) <= 32
            and all(isinstance(item, str) and len(item) <= 128 for item in ids)
        ):
            cleanup["conversation_ids"] = ids
        return cleanup

    async def restart(self) -> dict[str, Any]:
        # Retain the whole operation if the browser disconnects. HTTP lifetime
        # neither cancels accepted maintenance nor causes a second process launch.
        if self._restart_task and not self._restart_task.done():
            raise CodingRuntimeError("busy", "Coding is already restarting.")
        self._restart_task = asyncio.create_task(self._restart())
        # Retain and observe errors even when its HTTP caller disappears.
        self._restart_task.add_done_callback(
            lambda task: task.exception() if not task.cancelled() else None
        )
        with anyio.CancelScope(shield = True):
            return await asyncio.shield(self._restart_task)

    async def _restart(self) -> dict[str, Any]:
        account = current_account()
        if (
            account.account_id != self._account.account_id
            or account.via_api_key != self._account.via_api_key
        ):
            raise CodingRuntimeError("denied", "This restart belongs to another Coding session.")
        async with self._maintenance_lock:
            if self._closing:
                raise CodingRuntimeError("unavailable", "Studio is shutting down.")
            if self._cleanup_failed and not await self._release_after_exit():
                raise CodingRuntimeError(
                    "cleanup_failed",
                    "Coding didn't finish cleaning up after it last stopped. Check the Studio host before restarting it.",
                )
            if self._restart_uncertain and not self._failure:
                raise CodingRuntimeError(
                    "uncertain",
                    "Coding hasn't confirmed an earlier restart yet. Refresh its status first.",
                )
            async with self._write_lock:
                self._maintaining = True
            try:
                # Wait for a concurrent start before preparing the native guard.
                async with self._start_lock:
                    pass
                if self._failure:
                    if self._shutdown_task:
                        await asyncio.shield(self._shutdown_task)
                    else:
                        await self._finish_process(False)
                    # After a crash, only an unconfirmed cleanup blocks the replacement.
                    if self._cleanup_failed and not await self._release_after_exit():
                        raise CodingRuntimeError("cleanup_failed", self._cleanup["message"])
                    if self._cleanup and self._cleanup["forced"]:
                        self._cleanup_failed = True
                        raise CodingRuntimeError("cleanup_failed", self._cleanup["message"])
                elif self.process is not None:
                    if self._restart_prepared:
                        self._expected_exit = True
                        cleanup = await self._finish_process(True)
                    else:
                        cleanup = await self._drain("prepare_restart")
                    if not cleanup["confirmed"]:
                        self._cleanup_failed = True
                        raise CodingRuntimeError("cleanup_failed", cleanup["message"])
                self._subscriptions.clear()
                self._overflowed.clear()
                self.process = None
                self._reader = self._stderr = self._shutdown_task = None
                self._failure = None
                self._expected_exit = False
                self._restart_uncertain = self._restart_prepared = False
                async with self._start_lock:
                    if self.local_serving is not None and self.local_serving.closing:
                        # Terminal receipts and the retired key belong to the old
                        # process. Never bootstrap a replacement with that authority.
                        self.local_serving = None
                    if self.local_serving is None and self._local_origin:
                        await self._mint_local_serving(self._local_origin)
                # A development rebuild may have changed the host and all three plugins.
                if self._component_task is not None and self._component_task.done():
                    self._component_task = None
                await self.start(maintenance = True)
                # Launched is not ready: the plugin must answer a ping.
                try:
                    pong = await self._request("ping", maintenance = True)
                    if pong != {"protocol": 1, "plugin": PLUGIN_ID}:
                        raise CodingRuntimeError(
                            "disconnected",
                            "Coding didn't come back after restarting. Restart Coding again.",
                        )
                except CodingRuntimeError:
                    self._fail(
                        CodingRuntimeError(
                            "disconnected",
                            "Coding didn't come back after restarting. Restart Coding again.",
                        )
                    )
                    self._expected_exit = True
                    if self._shutdown_task:
                        await asyncio.shield(self._shutdown_task)
                    else:
                        await self._finish_process(False)
                    raise self._failure
                return {**self.status(), "state": "running"}
            finally:
                self._maintaining = False

    def _begin_close(self) -> asyncio.Task:
        if self._close_task is None:
            # Close admission before returning to the sign-out handler.
            self._closing = True
            self._close_task = asyncio.create_task(self._close())
        elif self._close_task.done() and self._local_cleanup_pending:
            self._close_task = asyncio.create_task(self._retry_local_cleanup())
        return self._close_task

    async def close(self) -> None:
        with anyio.CancelScope(shield = True):
            await asyncio.shield(self._begin_close())

    async def _close(self) -> None:
        if self._component_task is not None:
            self._component_task.cancel()
            await asyncio.gather(self._component_task, return_exceptions = True)
        async with self._maintenance_lock:
            async with self._start_lock:
                pass
            async with self._write_lock:
                self._maintaining = True
            try:
                if self.process is not None:
                    cleanup = await self._drain("shutdown")
                    self._cleanup_failed = not cleanup["confirmed"]
                else:
                    # Setup may have minted a credential before any native process
                    # was published, including a failed or cancelled startup.
                    if not await self._finish_local_cleanup(clean = True):
                        self._cleanup_failed = True
                        self._record_cleanup(False, False, None, local_confirmed = False)
            finally:
                self._maintaining = False

    async def _retry_local_cleanup(self) -> None:
        cleanup = self._cleanup
        clean = self.process is None or (
            cleanup["native_drain_confirmed"]
            and not cleanup["forced"]
            and cleanup["exit_code"] == 0
        )
        if await self._finish_local_cleanup(clean = clean) and clean:
            self._cleanup_failed = False
            if self.process is None:
                self._cleanup = None
            else:
                cleanup.update(confirmed = True, message = "Coding stopped cleanly.")

    async def _release_after_exit(self) -> bool:
        """Let an asked-for restart free the models a crashed process still held.

        Its key is gone and its subagents ran inside it, so nothing can use those models through it."""
        if (
            not self._failure
            or self.process is None
            or self.process.returncode is None
            or (self._cleanup and self._cleanup["forced"])
        ):
            return False
        if self._shutdown_task:
            await asyncio.shield(self._shutdown_task)
        if not await self._finish_local_cleanup(clean = True):
            return False
        self._cleanup_failed = False
        return True

    async def _finish_local_cleanup(self, *, clean: bool) -> bool:
        try:
            await self._close_local_serving(clean = clean)
        except Exception:
            self._local_cleanup_pending = True
            log.error("Mimir local serving cleanup was not confirmed")
            return False
        self._local_cleanup_pending = False
        return self.local_serving is None or all(
            operation.state in ("failed", "released")
            for operation in self.local_serving.operations.values()
        )

    async def _close_local_serving(self, *, clean: bool) -> None:
        try:
            if self.local_serving is not None:
                await self.local_serving.close(clean = clean)
        finally:
            if self._local_key_id is not None:
                from auth.storage import revoke_internal_api_key
                await asyncio.to_thread(revoke_internal_api_key, self._local_key_id)
                self._local_key_id = None


def runtime_for(app) -> CodingRuntime:
    account = current_account()
    if active_generations.fenced(account.account_id):
        raise CodingRuntimeError("denied", "This Studio account is disabled.")
    if account.account_id != OWNER_ACCOUNT_ID or account.via_api_key:
        raise CodingRuntimeError("denied", "Code requires the installation owner's session.")
    runtime = getattr(app.state, "coding_runtime", None)
    if runtime is None:
        runtime = app.state.coding_runtime = CodingRuntime()
    return runtime


def end_owner_login(app) -> None:
    """Stop admitting work now. The signed-out browser need not wait for native cleanup."""
    runtime = getattr(app.state, "coding_runtime", None)
    if runtime is None or runtime._login_retired:
        return
    runtime._login_retired = True

    def finished(task):
        if task.cancelled() or task.exception() is not None or runtime._cleanup_failed:
            log.error("Code could not confirm cleanup after sign-out")
        elif app.state.coding_runtime is runtime:
            app.state.coding_runtime = None

    runtime._begin_close().add_done_callback(finished)


async def prepare_owner_login(app) -> None:
    """Keep refreshes and other devices on the same host. Never inherit a retired process."""
    runtime = getattr(app.state, "coding_runtime", None)
    if runtime is None:
        return
    account = getattr(runtime, "_account", None)
    if (
        account
        and account.credential_gen
        and account.credential_gen != current_account().credential_gen
    ):
        # A password reset from the CLI can happen outside the HTTP routes.
        end_owner_login(app)
    if not getattr(runtime, "_login_retired", False):
        return
    try:
        await runtime.close()
    except Exception as exc:
        raise CodingRuntimeError(
            "cleanup_failed", "The previous Code session could not be closed."
        ) from exc
    if runtime._cleanup_failed:
        raise CodingRuntimeError(
            "cleanup_failed",
            "Code could not confirm the previous session stopped. Check the Studio host.",
        )
    if app.state.coding_runtime is runtime:
        app.state.coding_runtime = None


def connection_account_for(app, bearer: str) -> AccountContext | None:
    from core import coding_attach

    runtime = getattr(app.state, "coding_runtime", None)
    if not bearer or not bearer.isascii():
        return None
    if (
        runtime
        and runtime._connection_token
        and secrets.compare_digest(bearer, runtime._connection_token)
        and runtime._connection_account is not None
        and runtime._connection_account.is_signed_in_owner
        and runtime.process is not None
        and runtime.process.returncode is None
        and not runtime._failure
        and not runtime._closing
        and not active_generations.fenced(runtime._account.account_id)
    ):
        return runtime._connection_account
    return coding_attach.connection_account(app, bearer)


async def close_coding_runtime(app) -> None:
    runtime = getattr(app.state, "coding_runtime", None)
    if runtime is not None:
        await runtime.close()

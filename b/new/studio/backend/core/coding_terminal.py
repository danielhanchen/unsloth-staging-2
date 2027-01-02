# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0
"""Decide whether a Code terminal command runs, and whether Studio's sandbox has to start it."""

from __future__ import annotations

import os
import re
import sqlite3
import sys

from auth.policy import installation_has_managed_accounts
from core import coding_command_policy as command_policy
from state import tool_policy

MODES = ("ask", "auto", "off", "full")
# Elsewhere an admitted command runs like one typed into the user's own terminal.
SANDBOXED = sys.platform == "linux"


def _authorize(mode: str, path: str) -> None:
    from core.inference import os_sandbox
    from utils.paths import studio_root

    if installation_has_managed_accounts():
        raise ValueError("The Studio coding terminal requires a single-owner Studio installation.")
    tool_policy.require_tool_access(mode)
    # A chat without a project has a folder of its own there.
    root, chats = os.path.realpath(path), os.path.realpath(studio_root() / "coding" / "chats")
    within = os_sandbox._is_within
    if (root == chats or not within(root, chats)) and any(
        within(root, state) for state in os_sandbox.studio_state_roots()
    ):
        raise ValueError("Commands can't run in Studio's own folder. Open a project folder.")


def _containable(path: str) -> str:
    """The folder a sandboxed command may change. A home or system folder holds too much for that."""
    from core.inference import os_sandbox
    from core.rag.folder_sync import validate_folder_path

    root = validate_folder_path(path)
    if any(os_sandbox._is_within(state, root) for state in os_sandbox.studio_state_roots()):
        raise ValueError("The sandbox can't open a folder that holds Studio's own.")
    return root


def contains(path: str) -> bool:
    """Whether Studio's sandbox holds the commands of this folder."""
    if not SANDBOXED:
        return False
    try:
        _containable(path)
    except (OSError, ValueError):
        return False
    return True


def uncontained(path: str) -> bool:
    """Whether this computer has a sandbox that can't hold this folder."""
    return SANDBOXED and not contains(path)


def checkout(mode: str, path: str) -> str:
    """The project folder of a command that Studio's sandbox starts."""
    _authorize(mode, path)
    return _containable(path)


def asks(
    mode: str,
    command: str,
    root: str,
    *,
    sandboxed: bool = SANDBOXED,
    powershell: bool = sys.platform == "win32",
) -> bool:
    """Whether the user confirms this command first."""
    # Without a sandbox to contain it, Run automatically decides like Approve for me.
    if mode == "full" or (mode == "off" and sandboxed):
        return False
    if mode == "ask":
        try:
            prefixes = command_policy.allowlists().get(root, [])
        except sqlite3.Error:
            prefixes = []
        # An always-allowed command still asks whenever Auto would ask.
        if not command_policy.allows(command, root, prefixes):
            return True
        mode = "auto"
    if not powershell and command_policy.reads_only_inside(command, root):
        return False
    if command_policy.writes_git_folder(command, root, powershell):
        return True
    if not sandboxed:
        # Nothing would contain a mistake here, so a command Studio doesn't know asks.
        known = command_policy.known_inside(command, root, powershell)
        if known is None:
            return True
        command = known
    # The classifier knows Chat's working folder, not this checkout, so hand it relative paths.
    relative = re.sub(re.escape(root) + r"(?=$|[/\\\s'\";|&)])", ".", command)
    return tool_policy.needs_tool_confirmation(
        confirm_tool_calls = True,
        bypass_permissions = False,
        permission_mode = mode,
        name = "terminal",
        arguments = {"command": relative},
        sandbox_level = "high" if sandboxed else "low",
    )


def _asks_about_folder(command: str, root: str) -> bool:
    """Whether the user confirms because of the project: the sandbox may not hold the command in."""
    from core.inference import os_sandbox

    # A hard-linked file is the project's to read: only someone outside the sandbox can have put it there.
    if command_policy.reads_only_inside(command, root):
        return False
    try:
        unfinished = os_sandbox.scan_workdir_for_host_channels(root)
    except os_sandbox.WorkdirUnsafeError:
        return True
    # A project too large to check gets Chat's rule: risky commands ask, in Run automatically too. Asking about
    # every write would stop the agent at each step, over a link that nothing in the sandbox can have made.
    return bool(unfinished) and asks("auto", command, root)


def decide(mode: str, command: str, cwd: str) -> dict:
    from fastapi import HTTPException

    root, sandboxed = os.path.realpath(cwd), SANDBOXED
    try:
        _authorize(mode, cwd)
        if uncontained(cwd):
            sandboxed = False
            # A home folder also holds unrelated files. Don't reuse project grants there.
            ask = mode != "full" and (mode == "ask" or command.strip() not in ("pwd", "ls"))
        else:
            ask = asks(mode, command, root, sandboxed = sandboxed) or (
                sandboxed and mode != "full" and _asks_about_folder(command, root)
            )
        decision, reason = ("ask" if ask else "run"), None
    except HTTPException as exc:
        decision, reason = "refuse", str(exc.detail)
    except (OSError, ValueError) as exc:
        decision, reason = "refuse", str(exc)
    return {"decision": decision, "reason": reason, "sandbox": sandboxed}

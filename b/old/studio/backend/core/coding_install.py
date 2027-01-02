# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0
"""Find the coding agent. The desktop app puts its build in Studio's folder, see mimir_bundle.rs."""

from __future__ import annotations

from contextlib import contextmanager
import json
import os
import re
import subprocess
import sys
from pathlib import Path
from typing import Any, Iterator, NamedTuple, Optional


AGENT = "mimir.exe" if sys.platform == "win32" else "mimir"


class Agent(NamedTuple):
    executable: str
    # The Studio plugins built with it. None leaves the profile's installed plugins as they are.
    plugins: Optional[str]


def locate() -> Optional[Agent]:
    executable = os.environ.get("UNSLOTH_MIMIR_EXECUTABLE")
    if executable:
        return Agent(executable, os.environ.get("UNSLOTH_MIMIR_PLUGINS"))
    from utils.paths import studio_root

    root = studio_root() / "mimir"
    try:
        build = (root / "current").read_text(encoding = "utf-8").strip()
    except (OSError, UnicodeDecodeError):
        return None
    if not re.fullmatch(r"[0-9A-Za-z][0-9A-Za-z._-]*", build):
        return None
    executable = root / build / AGENT
    return Agent(str(executable), str(root / build / "plugins")) if executable.is_file() else None


def profile_dir() -> Path:
    """Studio's own Mimir profile, which Code and the terminal share."""
    configured = os.environ.get("MIMIR_CODING_AGENT_DIR")
    if configured:
        return Path(configured)
    from utils.paths import studio_root

    return studio_root() / "coding" / "agent"


@contextmanager
def lend_local_models(
    origin: str, key: str, incarnation: str
) -> Iterator[tuple[dict[str, str], dict[str, Any]]]:
    """The environment and spawn options that give the agent Studio's local models.

    The key goes through a pipe only the agent inherits, never through its environment."""
    message = json.dumps(
        {"origin": origin, "key": key, "incarnation": incarnation}, separators = (",", ":")
    ).encode()
    read_fd, write_fd = os.pipe()
    try:
        # Nothing reads yet, so it has to fit the pipe. 512 is POSIX's least PIPE_BUF.
        if len(message) > 512 or os.write(write_fd, message) != len(message):
            raise OSError("The coding agent's local model settings don't fit its pipe")
        os.close(write_fd)
        write_fd = None
        if sys.platform == "win32":
            import msvcrt

            name = msvcrt.get_osfhandle(read_fd)
            os.set_handle_inheritable(name, True)
            startup = subprocess.STARTUPINFO(lpAttributeList = {"handle_list": [name]})
            options: dict[str, Any] = {"startupinfo": startup}
        else:
            name, options = read_fd, {"pass_fds": (read_fd,)}
        yield {"MIMIR_STUDIO_LOCAL_FD": str(name)}, options
    finally:
        for descriptor in (write_fd, read_fd):
            if descriptor is not None:
                os.close(descriptor)

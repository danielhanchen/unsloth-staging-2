# SPDX-License-Identifier: AGPL-3.0-only
"""Check the installed Mimir host and its headless plugins as a set."""

from __future__ import annotations

import asyncio
import contextlib
import json
from dataclasses import dataclass
from pathlib import Path

import anyio
from packaging.version import InvalidVersion, Version

FRONTEND = "studio.frontend"
TERMINAL = "studio.sandbox-terminal"
GIT = "dev.mimir.git-workspace"
# Pre-1.0 contracts can change on each minor release. Accept maintenance releases.
HOST = "0.2.55"
PLUGINS = {
    FRONTEND: ("studio-frontend", "0.2.2", "runtime"),
    TERMINAL: ("studio-sandbox-terminal", "0.6.1", "session"),
    GIT: ("git-workspace", "0.4.0", "session"),
}


@dataclass(frozen = True)
class Setup:
    state: str
    message: str | None = None
    git_enabled: bool = False


def _supports(value: str, minimum: str) -> bool:
    try:
        version = Version(value)
        floor = Version(minimum)
        return (
            (version.major, version.minor) == (floor.major, floor.minor)
            and version >= floor
            and not version.is_prerelease
        )
    except (InvalidVersion, TypeError):
        return False


def check_catalog(catalog: dict, *, allow_git: bool = True) -> Setup:
    if not _supports(catalog.get("runtime_version"), HOST):
        return Setup(
            "incompatible",
            f"Update Mimir and its Studio plugins together. Code needs Mimir {HOST} or a compatible patch release.",
        )
    packages = {p["id"]: p for p in catalog["packages"]}
    git_enabled = False
    for plugin_id, (_, version, lifetime) in PLUGINS.items():
        plugin = packages.get(plugin_id)
        available = bool(
            plugin
            and plugin.get("compatible") is True
            and _supports(plugin.get("version"), version)
            and plugin.get("lifetime") == lifetime
            and isinstance(plugin.get("enabled_frontends"), list)
            and "headless" in plugin["enabled_frontends"]
        )
        if plugin_id == GIT:
            # Git is optional. Other Code commands must still work without it.
            git_enabled = available and allow_git
            continue
        if not available:
            # The terminal plugin also enforces approvals for ordinary file edits.
            if not plugin:
                return Setup("missing", f"Install the {plugin_id} plugin to use Code.")
            return Setup(
                "incompatible",
                f"Code needs {plugin_id} {version} enabled for headless use. Update the Studio plugins together.",
            )
    return Setup("ready", git_enabled = git_enabled)


async def _run(executable: str, env: dict[str, str], *args: str) -> bytes:
    # First-time Wasm compilation may take several minutes. Only explicit
    # development packages are installed. Never surface process logs or paths.
    install = args[0] == "install"
    proc = await asyncio.create_subprocess_exec(
        executable,
        "plugin",
        *args,
        stdin = asyncio.subprocess.DEVNULL,
        stdout = asyncio.subprocess.DEVNULL if install else asyncio.subprocess.PIPE,
        stderr = asyncio.subprocess.DEVNULL,
        env = env,
    )
    try:
        stdout, _ = await asyncio.wait_for(proc.communicate(), timeout = 600 if install else 120)
    finally:
        if proc.returncode is None:
            with anyio.CancelScope(shield = True):
                with contextlib.suppress(ProcessLookupError):
                    proc.kill()
                await proc.communicate()
    if proc.returncode:
        raise ValueError("Mimir rejected the package or catalog")
    return stdout or b""


def _development_package(root: Path, plugin_id: str) -> Path:
    try:
        import tomllib  # novermin
    except ImportError:
        import tomli as tomllib

    folder, version, _ = PLUGINS[plugin_id]
    package = root / folder
    manifest = tomllib.loads((package / "mimir-plugin.toml").read_text(encoding = "utf-8"))
    if (
        manifest.get("id") != plugin_id
        or not _supports(manifest.get("version"), version)
        or manifest.get("artifact") != "plugin.wasm"
        or not (package / "plugin.wasm").is_file()
    ):
        raise ValueError("Invalid Studio plugin package")
    return package


async def prepare(executable: str, env: dict[str, str], bundle: str | None) -> Setup:
    allow_git = True
    if bundle:
        root = Path(bundle)
        try:
            packages = [
                await asyncio.to_thread(_development_package, root, plugin_id)
                for plugin_id in (FRONTEND, TERMINAL)
            ]
            for package in packages:
                await _run(executable, env, "install", str(package))
        except (ImportError, OSError, ValueError, asyncio.TimeoutError):
            return Setup(
                "incompatible",
                "Code couldn't install its development plugins. Rebuild them with scripts/mimir_dev.py.",
            )
        try:
            git = await asyncio.to_thread(_development_package, root, GIT)
            await _run(executable, env, "install", str(git))
        except (OSError, ValueError, asyncio.TimeoutError):
            # A prior checkout's copy may still appear in the profile's catalog.
            allow_git = False
    try:
        data = await _run(executable, env, "list", "--json")
        return check_catalog(json.loads(data), allow_git = allow_git)
    except FileNotFoundError:
        return Setup("missing", "Studio couldn't find Mimir. Check the coding agent installation.")
    except (OSError, ValueError, TypeError, KeyError, AttributeError, asyncio.TimeoutError):
        return Setup(
            "incompatible",
            "Studio couldn't read Mimir's plugin list. Check the coding agent installation.",
        )

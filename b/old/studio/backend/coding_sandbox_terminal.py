# SPDX-License-Identifier: AGPL-3.0-only
"""Start a command Studio admitted, inside the sandbox of the selected Linux checkout."""

import atexit
import json
import os
from pathlib import Path
import re
import shutil
import signal
import subprocess
import sys

# Invoked as python -I with a user checkout as cwd. Import from the installed backend.
if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    # Keep backend logs off the command output stream.
    sys.stdout = open(os.devnull, "w", encoding = "utf-8")

from fastapi import HTTPException

from core.coding_terminal import MODES, checkout
from core.coding_worktree import worktree_repository
from core.inference import os_sandbox


def launch_request(text: str) -> tuple[dict[str, str], tuple[str, ...]]:
    """The variables and writable paths Mimir sends a shell launcher on stdin."""
    request = json.loads(text)
    if not isinstance(request, dict) or set(request) != {"env", "writable"}:
        raise ValueError('Expected a launch request with "env" and "writable".')
    env, writable = request["env"], request["writable"]
    if not isinstance(env, dict) or not all(
        isinstance(name, str)
        and isinstance(value, str)
        and name
        and "=" not in name
        and "\x00" not in name + value
        for name, value in env.items()
    ):
        raise ValueError("Expected the launch's environment variables.")
    if not isinstance(writable, list) or not all(
        isinstance(path, str) and os.path.isabs(path) and "\x00" not in path for path in writable
    ):
        raise ValueError("Expected absolute writable paths.")
    return env, tuple(writable)


def _home() -> str:
    import pwd
    return pwd.getpwuid(os.getuid()).pw_dir


def _nvm_node(home: str, root: str) -> str | None:
    """The nvm Node that the project's version file names, else the newest one installed."""
    installed = {}
    for node in Path(home, ".nvm", "versions", "node").glob("v[0-9]*/bin/node"):
        installed[tuple(int(n) for n in re.findall(r"\d+", node.parts[-3]))] = str(node.parents[1])
    for name in (".nvmrc", ".node-version"):
        wanted = Path(root, name)
        # A pipe here would block the read.
        if wanted.is_symlink() or not wanted.is_file():
            continue
        try:
            with open(wanted, encoding = "utf-8", errors = "replace") as file:
                version = re.match(r"\s*v?(\d+(?:\.\d+){0,2})\s*$", file.read(64))
        except OSError:
            continue
        if version:
            parts = tuple(int(n) for n in version[1].split("."))
            matching = [found for found in installed if found[: len(parts)] == parts]
            if matching:
                return installed[max(matching)]
    return installed[max(installed)] if installed else None


def _shown(folder: str, home: str) -> bool:
    """Whether a toolchain folder can be mounted: where it belongs, or linked to a place outside the home folder."""
    real, top = os.path.realpath(folder), os.path.realpath(home)
    if not os.path.isdir(real):
        return False
    return real == os.path.join(top, os.path.relpath(folder, home)) or not (
        os_sandbox._is_within(real, top) or os_sandbox._is_within(top, real)
    )


def toolchains(home: str, root: str) -> tuple[tuple[str, ...], tuple[str, ...], dict[str, str]]:
    """The user's own Rust, Node and Pythons: folders to mount, PATH entries and variables.

    Only fixed places under the account's home. The launcher's environment holds the agent's
    exports, so a variable like RUSTUP_HOME must not choose what is mounted.
    """
    mounts, path, env = [], [], {}
    rustup = os.path.join(home, ".rustup")
    if _shown(rustup, home):
        mounts.append(rustup)
        env["RUSTUP_HOME"] = rustup
    # Not ~/.cargo itself, which holds registry credentials.
    cargo = os.path.join(home, ".cargo", "bin")
    if _shown(cargo, home):
        mounts.append(cargo)
        path.append(cargo)
    for node in (_nvm_node(home, root), os.path.join(home, ".unsloth", "node")):
        if node and _shown(node, home):
            mounts.append(node)
            path.append(os.path.join(node, "bin"))
    # A uv virtual environment links to its interpreter here.
    pythons = os.path.join(home, ".local", "share", "uv", "python")
    if _shown(pythons, home):
        mounts.append(pythons)
    # Its shims pick the version that the project's .python-version names.
    pyenv = os.path.join(home, ".pyenv")
    if os.path.isdir(os.path.join(pyenv, "shims")) and _shown(pyenv, home):
        mounts.append(pyenv)
        path.append(os.path.join(pyenv, "shims"))
        env["PYENV_ROOT"] = pyenv
    return tuple(mounts), tuple(path), env


def launch(
    mode: str,
    session: str,
    root: str,
    env: dict[str, str],
    writable: tuple[str, ...],
    command: list[str],
) -> int:
    """Run the shell argv Mimir appended, confined to the checkout."""
    from core.inference import tools

    root = checkout(mode, root)
    cwd = os.getcwd()
    safe_env = tools._build_safe_env(root, private_temp_dir = "/tmp")
    mounts, path, variables = toolchains(_home(), root)
    # After the system's folders, so nothing there shadows a system command.
    safe_env.update(variables, PATH = os.pathsep.join((safe_env["PATH"], *path)))
    # HOME is the checkout here, so Git would not find who is committing.
    git_identity = tools._git_identity_env(command[-1], root)
    safe_env |= git_identity
    for path in git_identity.values():
        atexit.register(shutil.rmtree, os.path.dirname(path), ignore_errors = True)
    start = cwd if os.path.commonpath((cwd, root)) == root else root
    if start != cwd:
        print(
            f"Studio terminal: {cwd} is outside the sandbox, so this command starts in {root}.",
            file = sys.stderr,
            flush = True,
        )
    # A linked worktree's Git lives in its repository, which follows the checkout:
    # writable in Build, read-only in Plan.
    repository = worktree_repository(root)
    git_dirs = (repository,) if repository else ()
    # Mimir's timeout_seconds owns the launch's lifetime: a non-number leaves RLIMIT_CPU unset.
    os.environ["UNSLOTH_STUDIO_SANDBOX_CPU_S"] = "unlimited"
    tools._refresh_sandbox_memory_limit()
    prepared = tools._prepare_tool_launch(
        os_sandbox.ToolLaunchPlan(
            # env applies the listed variables after the sandbox sets HOME, PATH and TMPDIR.
            argv = (
                "env",
                "-C",
                start,
                *(f"{name}={value}" for name, value in env.items()),
                *command,
            ),
            workdir = root,
            env = safe_env,
            preexec_fn = tools._sandbox_preexec,
            requested_mode = "required",
            admitted_terminal_root = root,
            execution_kind = "terminal",
            share_model_storage = False,
            toolchain_paths = mounts,
            approved_write_paths = writable + (git_dirs if session == "build" else ()),
            approved_read_paths = git_dirs if session == "plan" else (),
        )
    )
    proc = None
    try:
        if session == "plan":
            # Plan reads the project: remount its checkout bind read-only before the command starts.
            separator = prepared.argv.index("--")
            prepared.argv = (
                *prepared.argv[:separator],
                "--remount-ro",
                root,
                *prepared.argv[separator:],
            )
        options = tools._apply_prepared_launch(prepared, {"stdin": subprocess.DEVNULL})
        proc = os_sandbox.spawn_prepared_launch(prepared, **options)
        signal.signal(signal.SIGTERM, lambda *_: tools._killpg_captured(proc.pid))
        status = proc.wait()
        return status if status >= 0 else 128 - status
    finally:
        if proc is not None:
            # Each launch owns its process group, which can outlive its shell.
            tools._killpg_captured(proc.pid)
            proc.wait()
        prepared.cleanup()


def main() -> int:
    try:
        if sys.platform != "linux":
            raise ValueError("The Studio coding sandbox requires Linux.")
        mode, session, root, *command = sys.argv[1:] if len(sys.argv) >= 5 else ("", "", "")
        if mode not in MODES or session not in {"build", "plan"}:
            raise ValueError(
                "Expected a permission mode, a session mode, a checkout and a command."
            )
        env, writable = launch_request(sys.stdin.read())
        return launch(mode, session, root, env, writable, command)
    except HTTPException as exc:
        print(f"Studio terminal: {exc.detail}", file = sys.stderr)
        return 125
    except (OSError, ValueError, os_sandbox.SandboxUnavailableError) as exc:
        print(f"Studio terminal: {exc}", file = sys.stderr)
        return 125


if __name__ == "__main__":
    raise SystemExit(main())

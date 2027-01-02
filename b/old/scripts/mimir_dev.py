#!/usr/bin/env python3
"""Run Studio with its bundled Mimir source or a separate Mimir checkout.

Build the native CLI and Studio's frontend, Git and terminal plugins from the
working tree, including uncommitted changes. Studio installs the plugins in
its own Mimir profile unless MIMIR_CODING_AGENT_DIR is set.

    python3 scripts/mimir_dev.py                  # build mimir/ and serve on port 8899
    python3 scripts/mimir_dev.py --watch          # rebuild and restart on edits
    python3 scripts/mimir_dev.py --mimir ../mimir # use another checkout

Dev builds optimize the two compiler dependencies used to start Wasm plugins.
CARGO_TARGET_DIR applies only to the CLI and is relative to the selected Mimir
source unless absolute. Plugins are packaged under target/studio-plugins/.

``--watch`` restarts only the Mimir runtime, so loaded models stay loaded. Set
MIMIR_WATCH_PASSWORD for an existing owner, or restart the runtime from Code.
Studio reserves UNSLOTH_STUDIO_PASSWORD for initial setup.
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time
import urllib.error
import urllib.request

STUDIO = Path(__file__).resolve().parents[1]
FRONTEND = STUDIO / "studio/frontend"
STUDIO_PYTHON = (
    Path.home()
    / ".unsloth/studio/unsloth_studio"
    / ("Scripts/python.exe" if sys.platform == "win32" else "bin/python")
)
PLUGINS = ("studio-frontend", "git-workspace", "studio-sandbox-terminal")
WATCHED = ("Cargo.toml", "Cargo.lock", "crates", "plugins")
WATCHED_SUFFIXES = {".rs", ".toml", ".wit", ".json", ".lock", ".py"}


class DevError(RuntimeError):
    pass


def run(
    argv,
    cwd,
    env = None,
):
    print("+ " + " ".join(str(arg) for arg in argv), flush = True)
    env = (os.environ if env is None else env).copy()
    env.pop("MIMIR_WATCH_PASSWORD", None)
    env.pop("UNSLOTH_STUDIO_PASSWORD", None)
    # On Windows npm is `npm.cmd`, which is only found by looking it up.
    program = shutil.which(argv[0]) or argv[0]
    try:
        result = subprocess.run([program, *argv[1:]], cwd = cwd, env = env)
    except OSError as error:
        raise DevError(f"Could not run {argv[0]} in {cwd}: {error}") from error
    if result.returncode:
        raise DevError(f"{' '.join(argv)} failed in {cwd}")


def host_target(mimir):
    # Cargo runs in the Mimir checkout, but Studio starts in the repository root.
    return (mimir / (os.environ.get("CARGO_TARGET_DIR") or "target")).resolve()


def build(mimir, release):
    """Return the native executable and the root of its matching plugin packages."""
    profile = ["--release"] if release else []
    run(["cargo", "build", "--locked", *profile, "-p", "mimir-cli", "--bin", "mimir"], mimir)
    plugins = mimir / "target/studio-plugins"
    # The plugin compiler wrapper needs a separate Cargo cache from the host.
    plugin_env = os.environ.copy()
    plugin_env.pop("CARGO_TARGET_DIR", None)
    for slug in PLUGINS:
        run(
            [sys.executable, "plugins/build.py", slug, "--output", str(plugins / slug)],
            mimir,
            env = plugin_env,
        )
    executable = "mimir.exe" if sys.platform == "win32" else "mimir"
    return host_target(mimir) / ("release" if release else "debug") / executable, plugins


def build_frontend(force):
    dist = FRONTEND / "dist/index.html"
    if not force and dist.exists():
        return
    if not (FRONTEND / "node_modules").exists():
        run(["npm", "ci", "--no-audit", "--no-fund"], FRONTEND)
    run(["npm", "run", "build"], FRONTEND)


def snapshot(mimir):
    # Track individual paths so a deletion or a restored older file also triggers a rebuild.
    files = {}
    target = host_target(mimir)

    def record(path):
        try:
            files[path] = path.stat().st_mtime_ns
        except FileNotFoundError:
            pass  # An editor may replace a file while we scan.

    for name in WATCHED:
        root = mimir / name
        if not root.is_dir():
            record(root)
        elif root != target:
            for directory, children, names in os.walk(root):
                folder = Path(directory)
                children[:] = [d for d in children if d != "target" and folder / d != target]
                for filename in names:
                    path = folder / filename
                    if path.suffix in WATCHED_SUFFIXES:
                        record(path)
    return files


def restart_runtime(base):
    password = os.environ.get("MIMIR_WATCH_PASSWORD") or os.environ.get("UNSLOTH_STUDIO_PASSWORD")
    if not password:
        print(
            "Rebuilt. Restart the Mimir runtime from Code (or set MIMIR_WATCH_PASSWORD).",
            flush = True,
        )
        return

    # This local login must not go through a configured HTTP proxy.
    client = urllib.request.build_opener(urllib.request.ProxyHandler({}))

    def post(
        path,
        body,
        token = None,
    ):
        headers = {"Content-Type": "application/json"}
        if token:
            headers["Authorization"] = "Bearer " + token
        request = urllib.request.Request(base + path, json.dumps(body).encode(), headers)
        with client.open(request, timeout = 120) as response:
            if token is None:
                return json.load(response)["access_token"]

    username = os.environ.get("UNSLOTH_STUDIO_USERNAME", "unsloth")
    try:
        token = post("/api/auth/login", {"username": username, "password": password})
        try:
            post("/api/coding/runtime/restart", {"scope": "all_hosted_conversations"}, token)
            print("Rebuilt and restarted the Mimir runtime.", flush = True)
        finally:
            # A leftover device keeps an owner runtime alive after browser logout.
            try:
                post("/api/auth/logout", {}, token)
            except OSError:
                print(
                    "Couldn't sign the rebuild session out. Check Studio's signed-in devices.",
                    flush = True,
                )
    except urllib.error.HTTPError as error:
        detail = error.read().decode(errors = "replace")[:300]
        print(f"Rebuilt, but the runtime restart was refused ({error.code}): {detail}", flush = True)
    except OSError as error:
        print(
            f"Rebuilt, but Studio could not be reached to restart the runtime: {error}", flush = True
        )


def watch(mimir, release, backend, base):
    seen = snapshot(mimir)
    while backend.poll() is None:
        time.sleep(1)
        current = snapshot(mimir)
        if current == seen:
            continue
        time.sleep(1)  # let multi-file saves settle
        seen = snapshot(mimir)
        try:
            build(mimir, release)
        except DevError as error:
            print(f"{error}. Mimir will keep running without a restart.", flush = True)
            continue
        restart_runtime(base)


def main():
    parser = argparse.ArgumentParser(
        description = __doc__, formatter_class = argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument(
        "--mimir",
        type = Path,
        default = Path(os.environ.get("MIMIR_SOURCE") or STUDIO / "mimir"),
        help = "Mimir source (default: $MIMIR_SOURCE or mimir/ in this repository)",
    )
    parser.add_argument("--port", type = int, default = 8899)
    parser.add_argument(
        "--release", action = "store_true", help = "Build an optimized Mimir binary (slower to build)"
    )
    parser.add_argument(
        "--watch", action = "store_true", help = "Rebuild Mimir and restart its runtime on source edits"
    )
    parser.add_argument(
        "--frontend-build", action = "store_true", help = "Rebuild studio/frontend/dist even if present"
    )
    parser.add_argument(
        "--python",
        type = Path,
        default = STUDIO_PYTHON if STUDIO_PYTHON.exists() else Path(sys.executable),
        help = "Python with Studio's backend dependencies (default: the installed Studio venv)",
    )
    args = parser.parse_args()
    mimir = args.mimir.resolve()
    try:
        if not (mimir / "plugins/build.py").is_file():
            raise DevError(f"{mimir} is not a Mimir checkout with plugins/build.py")
        binary, plugins = build(mimir, args.release)
        build_frontend(args.frontend_build)
    except DevError as error:
        sys.exit(f"mimir_dev: {error}")
    env = dict(os.environ, UNSLOTH_MIMIR_EXECUTABLE = str(binary), UNSLOTH_MIMIR_PLUGINS = str(plugins))
    env.pop("MIMIR_WATCH_PASSWORD", None)
    argv = [
        str(args.python),
        str(STUDIO / "studio/backend/run.py"),
        "--host",
        "127.0.0.1",
        "--port",
        str(args.port),
        "--no-cloudflare",
    ]
    print("+ " + " ".join(argv), flush = True)
    try:
        backend = subprocess.Popen(argv, cwd = STUDIO, env = env)
    except OSError as error:
        sys.exit(f"mimir_dev: Could not start Studio: {error}")
    try:
        if args.watch:
            watch(mimir, args.release, backend, f"http://127.0.0.1:{args.port}")
        backend.wait()
    except KeyboardInterrupt:
        backend.terminate()
        backend.wait()
    return backend.returncode


if __name__ == "__main__":
    sys.exit(main())

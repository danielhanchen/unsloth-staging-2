#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0
"""Build the coding agent and its Studio plugins, and stage them for the desktop app.

    python3 scripts/package_mimir.py plugins DIR           # the Wasm plugins, once for all platforms
    python3 scripts/package_mimir.py host DIR              # the agent for this machine
    python3 scripts/package_mimir.py stage --agent DIR --plugins DIR

``stage`` fills studio/src-tauri/mimir, which tauri.mimir.conf.json adds to the bundle. Sign the
agent before running ``stage``: its build name then changes with the signed bytes.
"""

from __future__ import annotations

import argparse
import hashlib
from pathlib import Path
import re
import shutil
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
MIMIR = ROOT / "mimir"
STAGED = ROOT / "studio/src-tauri/mimir"
PLUGINS = ("studio-frontend", "git-workspace", "studio-sandbox-terminal")
AGENT = "mimir.exe" if sys.platform == "win32" else "mimir"


def build_plugins(output: Path) -> None:
    for slug in PLUGINS:
        subprocess.run(
            [sys.executable, "plugins/build.py", slug, "--output", str(output / slug)],
            cwd = MIMIR,
            check = True,
        )


def build_host(output: Path) -> None:
    subprocess.run(
        ["cargo", "build", "--locked", "--release", "-p", "mimir-cli", "--bin", "mimir"],
        cwd = MIMIR,
        check = True,
    )
    output.mkdir(parents = True, exist_ok = True)
    shutil.copy2(MIMIR / "target/release" / AGENT, output / AGENT)
    if sys.platform == "darwin":
        # The rules a notarized app runs under, so a missing entitlement shows up before a release.
        entitlements = str(MIMIR / "macos-entitlements.plist")
        subprocess.run(
            ["codesign", "--force", "--options", "runtime", "--entitlements", entitlements]
            + ["--sign", "-", str(output / AGENT)],
            check = True,
        )


def stage(
    agent: Path,
    plugins: Path,
    staged: Path = STAGED,
) -> str:
    shutil.rmtree(staged, ignore_errors = True)
    staged.mkdir(parents = True)
    # Named by what was built, not by this machine: Windows ARM64 is packaged on x64.
    executable = next(path for path in agent.iterdir() if path.stem == "mimir")
    shutil.copyfile(executable, staged / executable.name)
    # Uploading an artifact drops the executable bit.
    (staged / executable.name).chmod(0o755)
    for slug in PLUGINS:
        for name in ("mimir-plugin.toml", "plugin.wasm"):
            target = staged / "plugins" / slug / name
            target.parent.mkdir(parents = True, exist_ok = True)
            shutil.copyfile(plugins / slug / name, target)
    digest = hashlib.sha256()
    for path in sorted(path for path in staged.rglob("*") if path.is_file()):
        digest.update(path.relative_to(staged).as_posix().encode() + b"\0")
        digest.update(hashlib.sha256(path.read_bytes()).digest())
    # Not tomllib: the Linux release runner has Python 3.10.
    manifest = (MIMIR / "Cargo.toml").read_text(encoding = "utf-8")
    version = re.search(r'^\[workspace\.package\]\s+version = "([^"]+)"', manifest, re.MULTILINE)
    build = f"{version.group(1)}-{digest.hexdigest()[:12]}"
    (staged / "build").write_text(build + "\n", encoding = "utf-8")
    return build


def main() -> None:
    parser = argparse.ArgumentParser(
        description = __doc__, formatter_class = argparse.RawDescriptionHelpFormatter
    )
    steps = parser.add_subparsers(dest = "step", required = True)
    for name in ("plugins", "host"):
        steps.add_parser(name).add_argument("output", type = Path)
    staging = steps.add_parser("stage")
    staging.add_argument("--agent", type = Path, required = True)
    staging.add_argument("--plugins", type = Path, required = True)
    args = parser.parse_args()
    if args.step == "plugins":
        build_plugins(args.output.resolve())
    elif args.step == "host":
        build_host(args.output.resolve())
    else:
        print(f"Staged coding agent {stage(args.agent, args.plugins)}")


if __name__ == "__main__":
    main()

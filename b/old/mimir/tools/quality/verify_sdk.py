#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0
# Modified for Studio on 2026-12-23. The copyright above covers Unsloth's contributions only.

from pathlib import Path
import json
import os
import shutil

import queue
import threading
import subprocess
import sys
import tarfile
import tomllib

ROOT = Path(__file__).resolve().parents[2]
TARGET = Path(os.environ.get("CARGO_TARGET_DIR", ROOT / "target"))
if not TARGET.is_absolute():
    TARGET = ROOT / TARGET
WORK = Path(os.environ.get("MIMIR_SDK_VERIFY_DIR", TARGET / "sdk-verification"))
SDK_VERSION = tomllib.loads((ROOT / "crates/mimir-plugin-sdk/Cargo.toml").read_text())["package"][
    "version"
]


def missing_tools() -> str | None:
    if shutil.which("wasm-tools"):
        return None
    return (
        "wasm-tools is not on PATH; install it with `cargo install wasm-tools --locked`. "
        "tools/quality/verify_sdk.py and the mimir-cli external_frontend_cli tests need it."
    )


def run(
    command,
    *,
    cwd = ROOT,
    env = None,
    capture = False,
):
    print("+", " ".join(map(str, command)), flush = True)
    return subprocess.run(
        command,
        cwd = cwd,
        env = env,
        check = True,
        text = True,
        capture_output = capture,
    )


def build_host_cli() -> Path:
    env = dict(os.environ, CARGO_BUILD_JOBS = "4")
    built = run(
        [
            "cargo",
            "build",
            "--locked",
            "-p",
            "mimir-cli",
            "--message-format=json",
        ],
        env = env,
        capture = True,
    )
    # Cargo knows the executable suffix and any configured target directory.
    for line in built.stdout.splitlines():
        message = json.loads(line)
        if (
            message.get("reason") == "compiler-artifact"
            and message["target"]["name"] == "mimir"
            and "bin" in message["target"]["kind"]
            and message.get("executable")
        ):
            # Keep this exact build stable if another worktree shares Cargo's target.
            executable = Path(message["executable"])
            retained = WORK / executable.name
            shutil.copy2(executable, retained)
            return retained
    raise RuntimeError("Cargo did not report the mimir host executable")


def frontend_counter_smoke(cli: Path, cwd: Path, env: dict[str, str]) -> None:
    child = subprocess.Popen(
        [cli, "plugin", "run", "example.external-frontend"],
        cwd = cwd,
        env = env,
        stdin = subprocess.PIPE,
        stdout = subprocess.PIPE,
        stderr = subprocess.PIPE,
        text = True,
        bufsize = 1,
    )
    messages: queue.Queue = queue.Queue()
    stderr: list[str] = []

    def read_stdout() -> None:
        try:
            for line in child.stdout:
                messages.put(json.loads(line))
        except Exception as error:
            messages.put(error)
        finally:
            messages.put(None)

    def read_stderr() -> None:
        stderr.extend(child.stderr)

    readers = [threading.Thread(target = read_stdout), threading.Thread(target = read_stderr)]
    for reader in readers:
        reader.start()
    request_id = 0

    def call(
        op: str,
        *,
        allow_error = False,
        **params,
    ):
        nonlocal request_id
        request_id += 1
        child.stdin.write(json.dumps({"id": request_id, "op": op, **params}) + "\n")
        child.stdin.flush()
        try:
            frame = messages.get(timeout = 90 if request_id == 1 else 30)
        except queue.Empty as error:
            raise RuntimeError(f"frontend {op} deadline: {''.join(stderr)}") from error
        if not isinstance(frame, dict) or frame.get("id") != request_id:
            raise RuntimeError(f"unexpected frontend output: {frame!r}; {''.join(stderr)}")
        if allow_error:
            if "error" not in frame:
                raise RuntimeError(f"frontend accepted invalid operation: {frame}")
            return frame["error"]
        if "error" in frame:
            raise RuntimeError(f"frontend {op} failed: {frame['error']}")
        print(f"frontend {op}: {json.dumps(frame['result'], sort_keys=True)}", flush = True)
        return frame["result"]

    try:
        profiles = call("profile_contract")
        saved = profiles["saved"]
        if saved["output_profile"] != profiles["live"]:
            raise RuntimeError(f"live and historical SDK profiles differ: {profiles}")
        file = profiles["live"]["file_change"]["files"][0]
        if (
            file["path"] != "exact/asset.bin"
            or file["additions"] is not None
            or file["deletions"] is not None
            or not all(file[flag] for flag in ["binary", "partial", "truncated", "unavailable"])
            or saved["invocation_id"] != "exact-invocation"
            or saved["tool_call_id"] != "exact-call"
        ):
            raise RuntimeError(f"packaged profile contract changed: {profiles}")
        session = call("create", handle = "one", cwd = str(cwd), configuration = {})
        models = call("models", handle = "one")
        if call("refresh_models", handle = "one") != models:
            raise RuntimeError("unchanged model discovery changed the live inventory")
        refreshed = call("state", handle = "one")
        if (
            refreshed["configuration"] != session["configuration"]
            or refreshed["selection_unavailable"] != session["selection_unavailable"]
        ):
            raise RuntimeError("model refresh changed the session's explicit selection")
        catalog = call("commands", handle = "one")
        if "counter" not in {command["name"] for command in catalog}:
            raise RuntimeError(f"command catalog omitted counter: {catalog}")
        for expected in ["Count: 1", "Count: 2"]:
            result = call("command", handle = "one", name = "counter", tail = "")
            if result != {"display": expected}:
                raise RuntimeError(f"counter returned {result!r}, expected {expected!r}")
        call("command", handle = "one", name = "not-a-command", tail = "", allow_error = True)
        history = call("history", handle = "one")
        state = call("state", handle = "one")
        if history["entries"] or state["requests"]:
            raise RuntimeError(f"transient commands created model history/work: {history} {state}")
        call("open", handle = "two", session = session["info"]["id"])
        if call("close", handle = "one") != "closed":
            raise RuntimeError("closing one owner did not report release")
        if call("command", handle = "two", name = "counter", tail = "") != {"display": "Count: 3"}:
            raise RuntimeError("closing one owner retired a shared session")
        call("create", handle = "fresh", cwd = str(cwd), configuration = {})
        if call("command", handle = "fresh", name = "counter", tail = "") != {"display": "Count: 1"}:
            raise RuntimeError("counter state leaked between sessions")
        # EOF, not a wire-level close acknowledgement, initiates awaited shutdown.
        child.stdin.close()
        status = child.wait(timeout = 30)
        if status:
            raise RuntimeError(f"frontend exited with {status}: {''.join(stderr)}")
    finally:
        if child.stdin is not None and not child.stdin.closed:
            child.stdin.close()
        if child.poll() is None:
            child.terminate()
            try:
                child.wait(timeout = 5)
            except subprocess.TimeoutExpired:
                child.kill()
                child.wait(timeout = 5)
        for reader in readers:
            reader.join(timeout = 5)
            if reader.is_alive():
                raise RuntimeError("frontend output reader did not settle")


def main() -> int:
    if (missing := missing_tools()) is not None:
        print(missing, file = sys.stderr)
        return 1
    # Stale package payloads could mask missing distribution files.
    WORK.mkdir(parents = True, exist_ok = True)
    for directory in ["extracted", "external-counter", "external-frontend", "home", "agent"]:
        shutil.rmtree(WORK / directory, ignore_errors = True)
    package_target = WORK / "package-target"
    package_env = dict(os.environ, CARGO_BUILD_JOBS = "4", CARGO_TARGET_DIR = str(package_target))
    run(
        [
            "cargo",
            "package",
            "--locked",
            "--allow-dirty",
            "-p",
            "mimir-plugin-sdk",
        ],
        env = package_env,
    )
    archive = package_target / "package" / f"mimir-plugin-sdk-{SDK_VERSION}.crate"
    with tarfile.open(archive) as bundle:
        names = bundle.getnames()
        wit_files = [name for name in names if "/wit/" in name and name.endswith(".wit")]
        wit_prefix = f"mimir-plugin-sdk-{SDK_VERSION}/wit/"
        packaged_wit = sorted(
            name[len(wit_prefix) :] for name in wit_files if name.startswith(wit_prefix)
        )
        checkout_wit = sorted(
            path.relative_to(ROOT / "crates/mimir-plugin-sdk/wit").as_posix()
            for path in (ROOT / "crates/mimir-plugin-sdk/wit").rglob("*.wit")
        )
        if packaged_wit != checkout_wit:
            raise RuntimeError(
                f"SDK package WIT set {packaged_wit} does not match the checkout {checkout_wit}"
            )
        bundle.extractall(WORK / "extracted")
    sdk = WORK / "extracted" / f"mimir-plugin-sdk-{SDK_VERSION}"
    cli = build_host_cli()
    tool_home = Path.home()
    cli_env = dict(
        os.environ,
        HOME = str(WORK / "home"),
        CARGO_HOME = os.environ.get("CARGO_HOME", str(tool_home / ".cargo")),
        RUSTUP_HOME = os.environ.get("RUSTUP_HOME", str(tool_home / ".rustup")),
        MIMIR_CODING_AGENT_DIR = str(WORK / "agent"),
        MIMIR_DISABLE_MODELS_FETCH = "1",
    )
    if os.name == "nt":
        cli_env.update(
            USERPROFILE = cli_env["HOME"],
            APPDATA = str(WORK / "home/AppData/Roaming"),
            LOCALAPPDATA = str(WORK / "home/AppData/Local"),
        )
    Path(cli_env["HOME"]).mkdir()
    Path(cli_env["MIMIR_CODING_AGENT_DIR"]).mkdir()
    fixture = WORK / "external-counter"
    run([cli, "plugin", "new", fixture, "--sdk", sdk], env = cli_env)
    dependency = tomllib.loads((fixture / "Cargo.toml").read_text())["dependencies"][
        "mimir-plugin-sdk"
    ]
    if (
        set(dependency) != {"version", "path"}
        or dependency["version"] != f"={SDK_VERSION}"
        or not Path(dependency["path"]).samefile(sdk)
    ):
        raise RuntimeError(f"scaffold selected unexpected SDK: {dependency}")
    if "Cargo.lock" in (fixture / ".gitignore").read_text():
        raise RuntimeError("scaffold ignores its reproducible lockfile")

    external_target = WORK / "build"
    env = dict(os.environ, CARGO_BUILD_JOBS = "4", CARGO_TARGET_DIR = str(external_target))
    run(["cargo", "generate-lockfile"], cwd = fixture, env = env)
    metadata = json.loads(
        run(
            ["cargo", "metadata", "--locked", "--format-version", "1"],
            cwd = fixture,
            env = env,
            capture = True,
        ).stdout
    )
    sdk_package = next(
        package for package in metadata["packages"] if package["name"] == "mimir-plugin-sdk"
    )
    if not Path(sdk_package["manifest_path"]).parent.samefile(sdk):
        raise RuntimeError(
            f"SDK resolved outside extracted package: {sdk_package['manifest_path']}"
        )
    lock = (fixture / "Cargo.lock").read_bytes()
    run(
        [
            "cargo",
            "build",
            "--locked",
            "--target",
            "wasm32-wasip2",
            "--release",
        ],
        cwd = fixture,
        env = env,
    )
    if (fixture / "Cargo.lock").read_bytes() != lock:
        raise RuntimeError("locked scaffold build changed Cargo.lock")
    artifact = external_target / "wasm32-wasip2/release/external_counter.wasm"
    run(["wasm-tools", "validate", artifact])
    shutil.copy2(artifact, fixture / "plugin.wasm")

    checkout = (ROOT / "crates/mimir-plugin-sdk").as_posix()
    for path in fixture.rglob("*"):
        if path.is_file() and path.suffix in {".toml", ".lock", ".rs"}:
            if checkout in path.read_text(errors = "ignore"):
                raise RuntimeError(f"source-checkout reference remains in {path}")

    frontend = WORK / "external-frontend"
    shutil.copytree(ROOT / "tools/quality/fixtures/external-frontend", frontend)
    frontend_manifest = frontend / "Cargo.toml"
    frontend_manifest.write_text(
        frontend_manifest.read_text().replace(
            f'mimir-plugin-sdk = "={SDK_VERSION}"',
            f'mimir-plugin-sdk = {{ version = "={SDK_VERSION}", path = {json.dumps(sdk.as_posix())} }}',
        )
    )
    run(["cargo", "generate-lockfile"], cwd = frontend, env = env)
    frontend_metadata = json.loads(
        run(
            ["cargo", "metadata", "--locked", "--format-version", "1"],
            cwd = frontend,
            env = env,
            capture = True,
        ).stdout
    )
    resolved_sdk = next(p for p in frontend_metadata["packages"] if p["name"] == "mimir-plugin-sdk")
    if not Path(resolved_sdk["manifest_path"]).parent.samefile(sdk):
        raise RuntimeError("frontend resolved SDK outside extracted package")
    run(
        ["cargo", "build", "--locked", "--target", "wasm32-wasip2", "--release"],
        cwd = frontend,
        env = env,
    )
    frontend_artifact = external_target / "wasm32-wasip2/release/external_frontend.wasm"
    run(["wasm-tools", "validate", frontend_artifact])
    shutil.copy2(frontend_artifact, frontend / "plugin.wasm")

    checked = run([cli, "plugin", "check", fixture], env = cli_env, capture = True)
    if "Compatible: local.external-counter 0.1.0" not in checked.stdout:
        raise RuntimeError(checked.stdout + checked.stderr)
    run([cli, "plugin", "install", fixture], env = cli_env)
    run([cli, "plugin", "check", frontend], env = cli_env)
    run([cli, "plugin", "install", frontend], env = cli_env)
    listed = run([cli, "plugin", "list"], env = cli_env, capture = True)
    if "local.external-counter (external-counter) 0.1.0 [compatible]" not in listed.stdout:
        raise RuntimeError(listed.stdout + listed.stderr)
    frontend_env = {
        "HOME": cli_env["HOME"],
        "MIMIR_CODING_AGENT_DIR": cli_env["MIMIR_CODING_AGENT_DIR"],
        "MIMIR_MODELS_PATH": str(WORK / "absent-model-catalog.json"),
        "MIMIR_DISABLE_MODELS_FETCH": "1",
        "MIMIR_HYPERLINKS": "0",
        "NO_COLOR": "1",
    }
    if os.name == "nt":
        for name in ["USERPROFILE", "APPDATA", "LOCALAPPDATA", "SystemRoot", "TEMP", "TMP"]:
            if name in cli_env:
                frontend_env[name] = cli_env[name]
    try:
        frontend_counter_smoke(cli, fixture, frontend_env)
    finally:
        run([cli, "plugin", "remove", "local.external-counter"], env = cli_env)
        run([cli, "plugin", "remove", "example.external-frontend"], env = cli_env)
        final_list = run([cli, "plugin", "list"], env = cli_env, capture = True)
        if "No plugins installed." not in final_list.stdout:
            raise RuntimeError(final_list.stdout + final_list.stderr)
    print("Packaged SDK external build and isolated CLI workflow verified")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

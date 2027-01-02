# SPDX-License-Identifier: AGPL-3.0-only
from __future__ import annotations

import asyncio
import json
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest

from core import coding_components as components
from core.coding_runtime import CodingRuntime, CodingRuntimeError
from .coding_component_fixtures import catalog, development_bundle


@pytest.mark.parametrize("extra", [None, "local.other"])
def test_edit_policy_is_required_for_every_session_even_with_other_host_requirements(
    monkeypatch, extra
):
    if extra:
        monkeypatch.setenv("MIMIR_REQUIRED_SESSION_PLUGINS", extra)
    else:
        monkeypatch.delenv("MIMIR_REQUIRED_SESSION_PLUGINS", raising = False)
    environment = CodingRuntime()._environment()
    assert environment["MIMIR_REQUIRED_SESSION_PLUGINS"].split(",") == [components.TERMINAL] + (
        [extra] if extra else []
    )


def test_studio_passwords_stay_out_of_the_native_host(monkeypatch):
    names = (
        "UNSLOTH_STUDIO_PASSWORD",
        "MIMIR_WATCH_PASSWORD",
        # Without a sandbox, the agent's commands would inherit these from the desktop app.
        "UNSLOTH_STUDIO_DESKTOP_OWNER_KIND",
        "UNSLOTH_ANYTHING_SECRET",
        "UNSLOTH_ANYTHING_TOKEN",
    )
    for name in names:
        monkeypatch.setenv(name, "owner-only")
    assert not set(names) & set(CodingRuntime()._environment())


def test_bundled_components_pass_the_same_checks_as_a_separate_install():
    try:
        import tomllib  # novermin
    except ImportError:
        import tomli as tomllib
    root = Path(__file__).resolve().parents[3] / "mimir"

    def read(path):
        with path.open("rb") as stream:
            return tomllib.load(stream)

    host = read(root / "Cargo.toml")["workspace"]["package"]["version"]
    packages = []
    for folder, _, _ in components.PLUGINS.values():
        manifest = read(root / "plugins" / folder / "mimir-plugin.toml")
        packages.append(
            {
                "id": manifest["id"],
                "version": manifest["version"],
                "lifetime": manifest.get("lifetime", "session"),
                "enabled_frontends": manifest["frontends"],
                "compatible": True,
            }
        )
    result = components.check_catalog({"runtime_version": host, "packages": packages})
    assert result == components.Setup("ready", git_enabled = True)


@pytest.mark.parametrize("version", [None, "0.2.54", "0.2.55-rc.1", "0.3.0", "bogus"])
def test_require_a_host_with_matching_protocol_and_policy(version):
    assert (
        components.check_catalog({**catalog(), "runtime_version": version}).state == "incompatible"
    )


@pytest.mark.parametrize("index", [0, 1, 2])
@pytest.mark.parametrize(
    "change",
    [
        None,
        {"compatible": False},
        {"enabled_frontends": ["tui"]},
        {"lifetime": "other"},
        {"version": "0.1.0"},
    ],
)
def test_require_frontend_and_edit_policy_but_keep_git_optional(index, change):
    data = catalog()
    plugin = data["packages"][index]
    if change:
        plugin.update(change)
    else:
        data["packages"].remove(plugin)
    result = components.check_catalog(data)
    if plugin["id"] == components.GIT:
        assert result == components.Setup("ready")
    else:
        assert result.state == ("incompatible" if change else "missing")
        assert plugin["id"] in result.message


@pytest.mark.asyncio
async def test_no_installer_for_external_runtime_and_no_partial_bundle(monkeypatch, tmp_path):
    run = AsyncMock(return_value = json.dumps(catalog()).encode())
    monkeypatch.setattr(components, "_run", run)
    assert (await components.prepare("mimir", {}, None)).state == "ready"
    run.assert_awaited_once_with("mimir", {}, "list", "--json")
    run.reset_mock()
    bundle = development_bundle(tmp_path)
    (tmp_path / "studio-sandbox-terminal" / "plugin.wasm").unlink()
    result = await components.prepare("mimir", {}, bundle)
    assert result.state == "incompatible" and str(tmp_path) not in result.message
    run.assert_not_called()


@pytest.mark.asyncio
@pytest.mark.parametrize("problem", ["absent", "corrupt", "outdated", "rejected", None])
async def test_optional_git_bundle_only_controls_git(monkeypatch, tmp_path, problem):
    bundle = development_bundle(tmp_path)
    git = tmp_path / "git-workspace"
    manifest = git / "mimir-plugin.toml"
    if problem == "absent":
        (git / "plugin.wasm").unlink()
        manifest.unlink()
        git.rmdir()
    elif problem == "corrupt":
        manifest.write_text("[", encoding = "utf-8")
    elif problem == "outdated":
        manifest.write_text(
            manifest.read_text(encoding = "utf-8").replace(
                components.PLUGINS[components.GIT][1], "0.1.0"
            ),
            encoding = "utf-8",
        )
    installed = []

    async def run(_executable, _env, op, argument):
        if op == "list":
            # A previous launch may have installed a working copy in this profile.
            return json.dumps(catalog()).encode()
        if Path(argument) == git and problem == "rejected":
            raise ValueError("invalid wasm")
        installed.append(Path(argument).name)

    monkeypatch.setattr(components, "_run", run)
    result = await components.prepare("mimir", {}, bundle)
    assert result == components.Setup("ready", git_enabled = problem is None)
    assert installed[:2] == ["studio-frontend", "studio-sandbox-terminal"]
    assert ("git-workspace" in installed) == (problem is None)


@pytest.mark.asyncio
async def test_no_spawn_before_setup_and_recheck_after_repair(monkeypatch):
    runtime = CodingRuntime()
    runtime.bundle = None
    run = AsyncMock(
        side_effect = [FileNotFoundError(), b"malformed", b"[]", json.dumps(catalog()).encode()]
    )
    monkeypatch.setattr(components, "_run", run)
    try:
        assert (await runtime.inspect_status())["setup"]["state"] == "missing"
        with pytest.raises(CodingRuntimeError, match = "plugin list"):
            await runtime.start()
        assert runtime.process is None
        assert (await runtime.inspect_status())["setup"]["state"] == "incompatible"
        assert (await runtime.inspect_status())["setup"]["state"] == "ready"
    finally:
        await runtime.close()


@pytest.mark.asyncio
async def test_setup_is_lazy_shared_and_cancellable_on_shutdown(monkeypatch):
    release = asyncio.Event()
    calls = []

    async def prepare(*args):
        calls.append("setup")
        await release.wait()
        return components.Setup("ready", git_enabled = True)

    async def spawn(*args, **kwargs):
        calls.append(args[2])
        return SimpleNamespace(stdin = None, returncode = 0, wait = AsyncMock(return_value = 0))

    monkeypatch.setattr(components, "prepare", prepare)
    monkeypatch.setattr(asyncio, "create_subprocess_exec", spawn)
    runtime = CodingRuntime()
    monkeypatch.setattr(runtime, "_terminal_runner_allowed", lambda: True)
    monkeypatch.setattr(runtime, "_read_responses", AsyncMock())
    monkeypatch.setattr(runtime, "_drain_stderr", AsyncMock())
    try:
        assert not calls
        status = await asyncio.wait_for(runtime.inspect_status(), 3)
        assert status["setup"] == {"state": "checking"}
        assert "terminal_permissions" not in status
        start = asyncio.create_task(runtime.start())
        await asyncio.sleep(0)
        assert calls == ["setup"] and not start.done()
        release.set()
        await start
        assert calls == ["setup", "run"]
        assert (await runtime.inspect_status())["terminal_permissions"] == "available"
        assert (await runtime.inspect_status())["git_workspace"] is True
        assert calls == ["setup", "run"]
    finally:
        await runtime.close()

    slow = CodingRuntime()
    release.clear()
    await slow.inspect_status()
    await asyncio.wait_for(slow.close(), 5)
    assert slow._component_task.cancelled()


@pytest.mark.asyncio
@pytest.mark.parametrize("name", ["permissions", f"{components.TERMINAL}:permissions"])
async def test_live_terminal_policy_keeps_history_and_edit_settings_available(monkeypatch, name):
    runtime = CodingRuntime()
    monkeypatch.setattr(runtime, "start", AsyncMock())
    allowed = False
    monkeypatch.setattr(runtime, "_terminal_runner_allowed", lambda: allowed)
    send = AsyncMock()
    monkeypatch.setattr(runtime, "_request", send)
    change = {"name": name, "tail": '{"terminal":"full"}'}
    with pytest.raises(CodingRuntimeError, match = "Terminal permissions"):
        await runtime.command("command", change)
    send.assert_not_awaited()
    await runtime.command("command", {"name": name, "tail": ""})
    await runtime.command("command", {"name": name, "tail": '{"edits":"ask"}'})
    assert send.await_count == 2
    allowed = True
    await runtime.command("command", change)
    assert send.await_count == 3


@pytest.mark.asyncio
async def test_disabled_git_cannot_be_invoked_through_a_command_alias(monkeypatch):
    runtime = CodingRuntime()
    monkeypatch.setattr(runtime, "start", AsyncMock())
    send = AsyncMock()
    monkeypatch.setattr(runtime, "_request", send)
    for name in ("git-workspace", f"{components.GIT}:git-workspace"):
        with pytest.raises(CodingRuntimeError, match = "Git workspace"):
            await runtime.command("command", {"name": name})
    send.assert_not_awaited()
    await runtime.command("command", {"name": "resume"})
    send.assert_awaited_once()

# SPDX-License-Identifier: AGPL-3.0-only
import asyncio
import json
from pathlib import Path
import socket
import subprocess
import sys

import anyio
import pytest

from auth import storage as auth_storage
from core.coding_capabilities import shared_http_server, write_catalog
from core.inference import skills
from storage import mcp_servers_db
from utils.paths import auth_db_path


@pytest.fixture(autouse = True)
def isolated_studio(tmp_path, monkeypatch):
    # The out-of-process bridge must see the same saved credentials as Studio.
    monkeypatch.setenv("UNSLOTH_STUDIO_HOME", str(tmp_path))
    monkeypatch.setattr(auth_storage, "DB_PATH", auth_db_path())
    monkeypatch.setattr(auth_storage, "_credential_encryption_key_cache", None)
    monkeypatch.setattr(skills, "_owner_home", lambda: tmp_path)
    monkeypatch.delenv("UNSLOTH_STUDIO_SKILLS_HOME", raising = False)


def test_host_catalog_tracks_settings_without_copying_secrets(tmp_path):
    skills.create_skill("deploy", "Deployment", "Inspect the release.")
    mcp_servers_db.create_server(
        "remote", "Remote", "https://example.org/mcp", '{"Authorization":"private"}'
    )
    mcp_servers_db.create_server("oauth", "OAuth", "https://example.org/auth", use_oauth = True)
    mcp_servers_db.create_server("stdio", "Local", "python example.py")

    path = tmp_path / "host.json"
    write_catalog(path)
    data = json.loads(path.read_bytes())
    assert list(data["mcpServers"]) == ["studio-remote"]
    assert data["agentSkillDirectories"] == [str(tmp_path / ".agents/skills/deploy")]
    assert "private" not in path.read_text() and "example.org" not in path.read_text()

    skills.set_skill_enabled("deploy", False)
    mcp_servers_db.update_server("remote", {"is_enabled": False})
    write_catalog(path)
    assert json.loads(path.read_bytes()) == {"mcpServers": {}, "agentSkillDirectories": []}


def _asks(
    mode,
    server,
    tool,
    arguments = None,
):
    helper = Path(__file__).parents[1] / "coding_mcp_check.py"
    request = json.dumps({"server": server, "tool": tool, "arguments": arguments})
    done = subprocess.run(
        [sys.executable, "-I", helper, mode], input = request, capture_output = True, text = True
    )
    assert done.returncode in (0, 10, 125) and not done.stdout, done.stderr
    return done.returncode


@pytest.mark.parametrize(
    ("saved", "ask", "auto"),
    [(None, 10, 10), ("ask", 10, 10), ("allow", 0, 0)],
)
def test_an_mcp_tool_follows_the_permission_saved_for_chat(saved, ask, auto):
    mcp_servers_db.create_server(
        "notes",
        "Notes",
        "https://example.org/mcp",
        disabled_tools_json = '["send_note"]',
    )
    if saved:
        mcp_servers_db.update_server(
            "notes", {"tool_permissions_json": json.dumps({"delete_note": saved})}
        )
    arguments = {"name": "old.txt"}
    outcomes = {mode: _asks(mode, "notes", "delete_note", arguments) for mode in ("ask", "auto")}
    assert outcomes == {"ask": ask, "auto": auto}
    assert _asks("off", "notes", "delete_note", arguments) == 0
    assert _asks("full", "notes", "delete_note", arguments) == 0
    assert _asks("full", "notes", "send_note") == 125
    assert _asks("auto", "not-from-studio", "delete_note", arguments) == 0


def test_planning_checks_the_listed_tool_even_with_a_saved_grant():
    from coding_mcp_check import check

    mcp_servers_db.create_server(
        "plans",
        "Plans",
        "https://example.org/mcp",
    )
    mcp_servers_db.update_server(
        "plans", {"tool_permissions_json": json.dumps({"delete_note": "allow"})}
    )
    server = mcp_servers_db.get_server("plans")
    assert check("auto", "plans", "delete_note", {})[0] == 0
    assert check("full", "plans", "list_notes", {}, plan = True)[0] == 125
    tools = [
        {"name": name, "annotations": {"readOnlyHint": True}}
        for name in ("list_notes", "delete_note")
    ]
    mcp_servers_db.save_tools(server, json.dumps({"tools": tools}))
    for mode in ("full", "off", "auto", "ask"):
        assert check(mode, "plans", "delete_note", {}, plan = True)[0] == 125
    assert check("auto", "plans", "list_notes", {}, plan = True)[0] == 0
    mcp_servers_db.update_server("plans", {"disabled_tools_json": '["list_notes"]'})
    assert check("full", "plans", "list_notes", {}, plan = True)[0] == 125


def test_an_mcp_check_that_fails_refuses_the_call():
    helper = Path(__file__).parents[1] / "coding_mcp_check.py"
    for mode, request in (("auto", "not json"), ("other", "{}")):
        done = subprocess.run([sys.executable, "-I", helper, mode], input = request, text = True)
        assert done.returncode == 125


@pytest.mark.parametrize("blocked", [{"refused": "Sign in again"}, {"pending_setup": True}])
def test_incomplete_or_unreadable_server_is_not_shared(blocked):
    assert not shared_http_server({"url": "https://example.org/mcp", "is_enabled": True, **blocked})


@pytest.mark.asyncio
async def test_saved_http_tool_round_trip_and_revocation(tmp_path):
    import uvicorn
    from fastmcp import Client, FastMCP
    from fastmcp.client.transports import StdioTransport
    from fastmcp.server.dependencies import get_http_headers
    from mcp.shared.exceptions import MCPError

    remote = FastMCP("fixture")

    @remote.tool(annotations = {"readOnlyHint": True})
    def twice(n: int) -> int:
        assert get_http_headers()["x-fixture-key"] == "test-only"
        return 2 * n

    @remote.tool(meta = {"ui": {"visibility": ["app"]}})
    def app_only() -> str:
        return "for the MCP app"

    @remote.tool
    def disabled() -> str:
        return "disabled in Studio"

    @remote.resource("demo://fixture/readme")
    def readme() -> str:
        return "Shared information"

    @remote.resource("ui://fixture/widget")
    def widget() -> str:
        return "App-only content"

    with socket.socket() as listener:
        listener.bind(("127.0.0.1", 0))
        port = listener.getsockname()[1]
        server = uvicorn.Server(uvicorn.Config(remote.http_app(), log_level = "warning"))
        serving = asyncio.create_task(server.serve(sockets = [listener]))
        try:
            with anyio.fail_after(30):
                while not server.started:
                    if serving.done():
                        await serving
                        raise AssertionError("MCP fixture stopped before startup")
                    await asyncio.sleep(0.01)
                mcp_servers_db.create_server(
                    "fixture",
                    "Fixture",
                    f"http://127.0.0.1:{port}/mcp",
                    headers_json = '{"x-fixture-key":"test-only"}',
                    disabled_tools_json = '["disabled"]',
                )
                catalog = tmp_path / "catalog.json"
                write_catalog(catalog)
                definition = json.loads(catalog.read_bytes())["mcpServers"]["studio-fixture"]
                async with Client(StdioTransport(**definition, keep_alive = False)) as client:
                    assert [tool.name for tool in await client.list_tools()] == ["twice"]
                    assert (await client.call_tool_mcp("app_only", {})).is_error
                    assert (await client.call_tool_mcp("disabled", {})).is_error
                    assert [str(resource.uri) for resource in await client.list_resources()] == [
                        "demo://fixture/readme"
                    ]
                    resource = await client.read_resource("demo://fixture/readme")
                    assert resource[0].text == "Shared information"
                    with pytest.raises(MCPError):
                        await client.read_resource("ui://fixture/widget")
                    result = await client.call_tool_mcp("twice", {"n": 21})
                    assert not result.is_error and result.content[0].text == "42"
                    # The check runs in its own process and reads what this one listed.
                    assert _asks("auto", "fixture", "twice", {"n": 21}) == 0
                    mcp_servers_db.update_server(
                        "fixture", {"tool_permissions_json": '{"*":"ask"}'}
                    )
                    assert _asks("auto", "fixture", "twice", {"n": 21}) == 10
                    assert not (await client.call_tool_mcp("twice", {"n": 21})).is_error
                    mcp_servers_db.update_server("fixture", {"is_enabled": False})
                    assert (await client.call_tool_mcp("twice", {"n": 21})).is_error
        finally:
            server.should_exit = True
            await serving

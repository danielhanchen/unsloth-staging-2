# SPDX-License-Identifier: AGPL-3.0-only
"""An embedding-host catalog for new Mimir conversations."""

from __future__ import annotations

import json
import os
import sys
import tempfile
from pathlib import Path
from typing import Literal

from core.inference import mcp_client, skills
from storage import mcp_servers_db
from utils.paths import studio_root


CodingLimit = Literal["local-command", "oauth", "studio-internal", "unavailable"]


def mcp_coding_limit(row: dict) -> CodingLimit | None:
    if row.get("refused") or row.get("pending_setup"):
        return "unavailable"
    url = row["url"]
    if row.get("builtin_id"):
        return "studio-internal"
    if mcp_client.is_stdio(url):
        return "local-command"
    if row.get("use_oauth"):
        return "oauth"
    if mcp_client.is_studio_tools(url) or mcp_client.is_studio_decisions(url):
        return "studio-internal"
    return None


def shared_http_server(row: dict | None) -> bool:
    return bool(row and row["is_enabled"] and mcp_coding_limit(row) is None)


def write_catalog(path: Path, providers: dict | None = None) -> None:
    bridge = Path(__file__).resolve().parents[1] / "coding_mcp_bridge.py"
    servers = {
        "studio-" + row["id"]: {
            "command": sys.executable,
            "args": ["-I", str(bridge), str(studio_root()), row["id"], config],
        }
        for row in mcp_servers_db.list_servers()
        if shared_http_server(row) and (config := mcp_servers_db.config_digest(row))
    }
    content = json.dumps(
        {
            "mcpServers": servers,
            "agentSkillDirectories": [str(p) for p in skills.enabled_skill_directories()],
            **({"providers": providers} if providers is not None else {}),
        }
    ).encode()
    if path.is_file() and path.read_bytes() == content:
        return
    staged = tempfile.NamedTemporaryFile(dir = path.parent, delete = False)
    try:
        with staged:
            staged.write(content)
        os.replace(staged.name, path)
    finally:
        Path(staged.name).unlink(missing_ok = True)

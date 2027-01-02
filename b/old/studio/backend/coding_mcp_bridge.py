# SPDX-License-Identifier: AGPL-3.0-only
"""Serve one saved Studio connection to Mimir over its owned stdio transport."""

import asyncio
import json
import os
import sys
from contextlib import asynccontextmanager
from pathlib import Path


async def serve(server_id, config):
    import mcp_types as types
    from mcp.server import Server
    from mcp.server.stdio import stdio_server
    from mcp.shared.exceptions import MCPError

    from core.coding_capabilities import shared_http_server
    from core.inference import mcp_client
    from storage import mcp_servers_db

    def connection():
        row = mcp_servers_db.get_server(server_id)
        if not shared_http_server(row) or mcp_servers_db.config_digest(row) != config:
            raise ValueError("This connection changed. Open a new Coding conversation.")
        return row

    @asynccontextmanager
    async def lifespan(_server):
        row = connection()
        async with mcp_client._client(row["url"], mcp_client.connection_headers(row)) as client:
            yield client

    visible = set()

    async def list_tools(ctx, _params):
        row = connection()
        try:
            remote_tools = await ctx.lifespan_context.list_tools()
        except MCPError as exc:
            if exc.error.code != types.METHOD_NOT_FOUND:
                raise
            remote_tools = []
        # coding_mcp_check.py reads the hints. Chat restores the rest from the same record.
        saved = json.loads(mcp_servers_db.saved_tools(row) or "{}")
        listed = [tool.model_dump(mode = "json", exclude_none = True) for tool in remote_tools]
        saved = {"resources": None, "instructions": None, **saved, "tools": listed}
        mcp_servers_db.save_tools(row, json.dumps(saved))
        tools = [
            tool
            for tool in remote_tools
            if mcp_client.tool_enabled(row, tool.name)
            and mcp_client.tool_visible_to(tool.model_dump(by_alias = True), "model")
        ]
        visible.clear()
        visible.update(tool.name for tool in tools)
        return types.ListToolsResult(tools = tools)

    async def call_tool(ctx, params):
        try:
            row = connection()
            if params.name not in visible or not mcp_client.tool_enabled(row, params.name):
                raise ValueError("This tool is unavailable.")
            return await ctx.lifespan_context.call_tool_mcp(params.name, params.arguments or {})
        except Exception:
            return types.CallToolResult(
                is_error = True,
                content = [
                    types.TextContent(type = "text", text = "Studio could not call this MCP tool.")
                ],
            )

    async def list_resources(ctx, _params):
        row = connection()
        records = await mcp_client.list_model_resources(ctx.lifespan_context, row["url"])
        return types.ListResourcesResult(
            resources = [types.Resource.model_validate(record) for record in records or []]
        )

    async def read_resource(ctx, params):
        listed = await list_resources(ctx, None)
        if not any(record.uri == params.uri for record in listed.resources):
            raise ValueError("This resource is unavailable.")
        connection()
        return await ctx.lifespan_context.read_resource_mcp(params.uri)

    server = Server(
        "studio-" + server_id,
        lifespan = lifespan,
        on_list_tools = list_tools,
        on_call_tool = call_tool,
        on_list_resources = list_resources,
        on_read_resource = read_resource,
    )
    async with stdio_server() as (reader, writer):
        await server.run(reader, writer, server.create_initialization_options())


if __name__ == "__main__":
    # -I excludes the project and user site from this host-owned interpreter.
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    home, server_id, config = sys.argv[1:]
    os.environ["UNSLOTH_STUDIO_HOME"] = home
    asyncio.run(serve(server_id, config))

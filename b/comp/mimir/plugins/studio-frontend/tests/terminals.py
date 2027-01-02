#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0
# Modified for Studio on 2026-12-23. The copyright above covers Unsloth's contributions only.

"""The person lists, tails and stops the conversation's background terminals.

A gated loopback provider has the model, then a subagent, start a real
background shell. The person reads each through the plugin, stops it, and the
owning agent's next request reports it terminated by the user. No live provider
credentials or GPU are used.
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import subprocess
import uuid

from children import request, text, tool
from reconnect import Consumer, Provider, digest


def main():
    parser = argparse.ArgumentParser(description = __doc__)
    parser.add_argument("--mimir", type = Path, required = True)
    parser.add_argument("--package", type = Path, required = True)
    parser.add_argument("--out", type = Path, required = True)
    args = parser.parse_args()
    binary, package = args.mimir.resolve(), args.package.resolve()
    out = args.out.resolve() / ("studio-terminals-" + uuid.uuid4().hex[:12])
    home, agent, project = [out / "sandbox" / name for name in ["home", "agent", "project"]]
    for path in [home, agent, project]:
        path.mkdir(parents = True)
    provider = Provider()
    trace, processes = [], []
    report = {
        "status": "running",
        "binary": str(binary),
        "binary_sha256": digest(binary),
        "plugin_sha256": digest(package / "plugin.wasm"),
        "checks": [],
    }
    env = {
        "HOME": str(home),
        "PATH": os.environ.get("PATH", ""),
        "MIMIR_CODING_AGENT_DIR": str(agent),
        "MIMIR_DISABLE_MODELS_FETCH": "1",
        "MIMIR_MODELS_PATH": str(agent / "cache/models.dev.catalog.json"),
        "TERM": "xterm-256color",
        "NO_COLOR": "1",
    }
    (agent / "settings.json").write_text(
        json.dumps(
            {
                "defaultProvider": "terminal-test",
                "defaultModel": "offline",
                "subagents": {"enabled": True},
            }
        ),
        encoding = "utf-8",
    )
    (agent / "models.json").write_text(
        json.dumps(
            {
                "providers": {
                    "terminal-test": {
                        "name": "Terminal fixture",
                        "baseUrl": provider.url,
                        "api": "openai-chat-completions",
                        "auth": "none",
                        "models": {
                            "offline": {
                                "name": "Offline",
                                "limit": {"context": 128000},
                                "input": ["text"],
                            }
                        },
                    }
                }
            }
        ),
        encoding = "utf-8",
    )
    try:
        installed = subprocess.run(
            [str(binary), "plugin", "install", str(package)],
            env = env,
            cwd = home,
            capture_output = True,
            text = True,
            timeout = 180,
        )
        assert installed.returncode == 0, installed.stderr
        frontend = Consumer(binary, env, home, out, "owner", trace)
        processes.append(frontend)
        conversation = frontend.call("create", {"cwd": str(project)})["info"]["id"]
        frontend.call("view", {"conversation_id": conversation})
        assert frontend.call("terminals", {"conversation_id": conversation}) == {
            "conversation_id": conversation,
            "terminals": [],
        }
        admitted = frontend.call(
            "prompt",
            {
                "conversation_id": conversation,
                "submission_key": "serve",
                "text": "Start the server in the background.",
            },
        )
        command = "printf 'listening on 5173\\n'; sleep 120"
        tool(
            provider,
            provider.request(),
            "serve",
            "shell",
            {"command": command, "yield_time_ms": 250, "timeout_seconds": 300},
        )
        stream = provider.request()
        listed = frontend.call("terminals", {"conversation_id": conversation})["terminals"]
        assert len(listed) == 1, listed
        terminal = listed[0]
        assert terminal["status"] == "running" and terminal["command"] == command, terminal
        assert terminal["cwd"] == str(project) and terminal["termination_reason"] is None, terminal
        assert terminal["agent"] == {"kind": "main"}, terminal
        launch = {"conversation_id": conversation, "launch_id": terminal["launch_id"]}
        tail = frontend.call("terminal_tail", {**launch, "max_bytes": 64})
        assert tail == {**launch, "output": "listening on 5173\n"}, tail
        report["running"] = terminal
        report["checks"].append("the model's background shell is listed and tailed")

        assert frontend.call("stop_terminal", launch) == {**launch, "stopped": True}
        stopped = frontend.call("terminals", {"conversation_id": conversation})["terminals"][0]
        assert stopped["status"] == "terminated", stopped
        assert stopped["termination_reason"] == "stopped_by_user", stopped
        assert frontend.call("stop_terminal", launch) == {**launch, "stopped": False}
        frontend.call(
            "stop_terminal", {**launch, "launch_id": str(uuid.uuid4())}, error = "not_found"
        )
        frontend.call("terminal_tail", {**launch, "max_bytes": 0}, error = "invalid")
        report["stopped"] = stopped
        report["checks"].append("the person stops it once; a repeat reports it already ended")

        tool(provider, stream, "look", "read_file", {"paths": ["missing.txt"]})
        body, stream = provider.pending.get(timeout = 60)
        execution = [
            line
            for line in text(body).splitlines()
            if line.startswith("- session ") and command.splitlines()[0][:20] in line
        ]
        assert execution and "terminated by the user" in execution[-1], execution
        report["model_sees"] = execution[-1]
        report["checks"].append(
            "the model's next request reports the terminal terminated by the user"
        )
        provider.complete(stream, "Stopped.")
        frontend.completed(admitted["request_id"])

        delegated = frontend.call(
            "prompt",
            {
                "conversation_id": conversation,
                "submission_key": "watch",
                "text": "Delegate a watcher.",
            },
        )
        _, root_stream = request(provider)
        tool(
            provider,
            root_stream,
            "delegate",
            "agent",
            {
                "operation": {"kind": "launch", "agent": "general-purpose"},
                "brief": {"objective": "Start the watcher."},
                "description": "Watcher",
                "run_in_background": False,
            },
        )
        _, child_stream = request(provider, child = True)
        watcher = "printf 'watching\\n'; sleep 120"
        tool(
            provider,
            child_stream,
            "watch",
            "shell",
            {"command": watcher, "yield_time_ms": 250, "timeout_seconds": 300},
        )
        _, child_stream = request(provider, child = True)
        listed = frontend.call("terminals", {"conversation_id": conversation})["terminals"]
        owned = [item for item in listed if item["command"] == watcher]
        assert len(owned) == 1 and owned[0]["status"] == "running", listed
        child = frontend.event(lambda f: f.get("event", {}).get("type") == "child")["event"][
            "child"
        ]
        assert owned[0]["agent"] == {
            "kind": "child",
            "handle": child["handle"],
            "attempt": 1,
        }, owned
        assert listed[0] == owned[0], "the running child terminal is listed first"
        child_launch = {"conversation_id": conversation, "launch_id": owned[0]["launch_id"]}
        tail = frontend.call("terminal_tail", {**child_launch, "max_bytes": 64})
        assert tail == {**child_launch, "output": "watching\n"}, tail
        report["child_running"] = owned[0]
        report["checks"].append("a subagent's background shell is listed with its owner and tailed")

        assert frontend.call("stop_terminal", child_launch) == {**child_launch, "stopped": True}
        stopped = [
            item
            for item in frontend.call("terminals", {"conversation_id": conversation})["terminals"]
            if item["launch_id"] == owned[0]["launch_id"]
        ][0]
        assert stopped["termination_reason"] == "stopped_by_user", stopped
        tool(provider, child_stream, "look", "read_file", {"paths": ["missing.txt"]})
        body, child_stream = request(provider, child = True)
        execution = [
            line
            for line in text(body).splitlines()
            if line.startswith("- session ") and "watching" in line
        ]
        assert execution and "terminated by the user" in execution[-1], execution
        report["child_sees"] = execution[-1]
        report["checks"].append(
            "the person stops the subagent's shell and the subagent's next request says so"
        )
        provider.complete(child_stream, "Watcher stopped.")
        _, root_stream = request(provider)
        provider.complete(root_stream, "Done.")
        frontend.completed(delegated["request_id"])

        served = frontend.call(
            "prompt",
            {
                "conversation_id": conversation,
                "submission_key": "serve-child",
                "text": "Delegate a server and leave it running.",
            },
        )
        _, root_stream = request(provider)
        tool(
            provider,
            root_stream,
            "delegate-server",
            "agent",
            {
                "operation": {"kind": "launch", "agent": "general-purpose"},
                "brief": {"objective": "Start the server."},
                "description": "Server",
                "run_in_background": False,
            },
        )
        _, child_stream = request(provider, child = True)
        server = "printf 'serving\\n'; sleep 121"
        tool(
            provider,
            child_stream,
            "serve-child",
            "shell",
            {"command": server, "yield_time_ms": 250, "timeout_seconds": 300},
        )
        body, child_stream = request(provider, child = True)
        told = "This command runs until you finish your task and is stopped then."
        assert told in text(body), "the subagent is told its command ends with its task"
        assert subprocess.run(["pgrep", "-f", "sleep 121"], capture_output = True).returncode == 0
        report["child_told"] = told
        provider.complete(child_stream, "Server started.")
        body, child_stream = request(provider, child = True)
        assert "a command you started is still running" in text(body), "the subagent is asked once"
        provider.complete(child_stream, "Server started.")
        body, root_stream = request(provider)
        listed = [
            item
            for item in frontend.call("terminals", {"conversation_id": conversation})["terminals"]
            if item["command"] == server
        ]
        assert all(item["status"] != "running" for item in listed), listed
        assert (
            subprocess.run(["pgrep", "-f", "sleep 121"], capture_output = True).returncode == 1
        ), "the subagent's command ended with it"
        assert not [
            line for line in text(body).splitlines() if "sleep 121" in line
        ], "the parent's next request names no leftover command"
        report["child_ended"] = {"listed": listed, "process": "gone"}
        report["checks"].append("a subagent's command ends with the subagent, as it was told")
        provider.complete(root_stream, "Done.")
        frontend.completed(served["request_id"])
        frontend.call("close", {"conversation_id": conversation})
        frontend.finish()
        report["status"] = "passed"
    except BaseException as exc:
        report["status"] = "failed"
        report["error"] = f"{type(exc).__name__}: {exc}"
        raise
    finally:
        for frontend in processes:
            frontend.cleanup()
        provider.close()
        (out / "stdio.json").write_text(json.dumps(trace, indent = 2), encoding = "utf-8")
        (out / "report.json").write_text(json.dumps(report, indent = 2), encoding = "utf-8")
        print(
            json.dumps(
                {"status": report["status"], "report": str(out / "report.json")}, sort_keys = True
            )
        )


if __name__ == "__main__":
    main()

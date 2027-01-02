#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0
# Modified for Studio on 2026-12-23. The copyright above covers Unsloth's contributions only.

"""Real production-component maintenance faults; deterministic HTTP provider, no credentials.

Retains exact native/process/tool/MCP ownership, terminal replies and failed-cleanup evidence.
"""

from __future__ import annotations
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
import time
import uuid
from reconnect import Consumer, Provider, digest
from smoke import TIMEOUT

MCP_PROGRAM = r"""
import json, os, pathlib, sys, time
root = pathlib.Path(sys.argv[1])
(root / "mcp.pid").write_text(str(os.getpid()))
for line in sys.stdin:
    request = json.loads(line)
    method = request.get("method")
    if "id" not in request:
        continue
    if method == "initialize":
        result = {"protocolVersion":"2024-11-05","capabilities":{"tools":{}},"serverInfo":{"name":"maintenance","version":"1"}}
    elif method == "tools/list":
        result = {"tools":[{"name":"hold","description":"Wait for explicit test release","inputSchema":{"type":"object","properties":{}}}]}
    elif method == "tools/call":
        (root / "mcp.active").write_text("active")
        while not (root / "mcp.release").exists():
            time.sleep(0.01)
        result = {"content":[{"type":"text","text":"released"}]}
    elif method in ("resources/list", "prompts/list"):
        result = {"resources":[]} if method == "resources/list" else {"prompts":[]}
    else:
        result = {}
    print(json.dumps({"jsonrpc":"2.0","id":request["id"],"result":result}), flush=True)
"""


def wait_file(path):
    deadline = time.monotonic() + TIMEOUT
    while not path.exists():
        assert time.monotonic() < deadline, f"file deadline: {path}"
        time.sleep(0.02)


def tool_response(provider, stream, name, arguments, call_id):
    packet = {
        "choices": [
            {
                "delta": {
                    "tool_calls": [
                        {
                            "index": 0,
                            "id": call_id,
                            "type": "function",
                            "function": {"name": name, "arguments": json.dumps(arguments)},
                        }
                    ]
                },
                "finish_reason": None,
            }
        ]
    }
    end = {"choices": [{"delta": {}, "finish_reason": "tool_calls"}]}
    provider.send(
        stream,
        (
            "data: " + json.dumps(packet) + "\n\ndata: " + json.dumps(end) + "\n\ndata: [DONE]\n\n"
        ).encode(),
    )
    stream.put(None)


def main():
    parser = argparse.ArgumentParser(description = __doc__)
    parser.add_argument("--mimir", type = Path, required = True)
    parser.add_argument("--package", type = Path, required = True)
    parser.add_argument("--out", type = Path, required = True)
    args = parser.parse_args()
    binary, package = args.mimir.resolve(), args.package.resolve()
    out = args.out.resolve() / ("studio-lifecycle-" + uuid.uuid4().hex[:12])
    home, agent, project = [out / "sandbox" / name for name in ["home", "agent", "project"]]
    for path in [home, agent, project]:
        path.mkdir(parents = True)
    provider = Provider()
    env = {
        "HOME": str(home),
        "PATH": os.environ.get("PATH", ""),
        "MIMIR_CODING_AGENT_DIR": str(agent),
        "MIMIR_DISABLE_MODELS_FETCH": "1",
        "MIMIR_MODELS_PATH": str(agent / "cache/models.dev.catalog.json"),
        "TERM": "xterm-256color",
        "NO_COLOR": "1",
    }
    settings = {
        "defaultProvider": "lifecycle-test",
        "defaultModel": "offline",
        "subagents": {"enabled": True},
    }
    models = {
        "providers": {
            "lifecycle-test": {
                "name": "Lifecycle fixture",
                "baseUrl": provider.url,
                "api": "openai-chat-completions",
                "auth": "none",
                "models": {
                    "offline": {"name": "Offline", "limit": {"context": 128000}, "input": ["text"]}
                },
            }
        }
    }
    (agent / "settings.json").write_text(json.dumps(settings), encoding = "utf-8")
    (agent / "models.json").write_text(json.dumps(models), encoding = "utf-8")
    # The MCP lifecycle case below opts this disposable project in explicitly.
    (agent / "trust.json").write_text(
        json.dumps({str(project.parent): False, str(project): True}), encoding = "utf-8"
    )
    policy = {name: (agent / name).read_bytes() for name in ["settings.json", "trust.json"]}
    trace, processes = [], []
    report = {
        "status": "running",
        "evidence": "real native processes and production component; deterministic loopback provider",
        "binary": str(binary),
        "binary_sha256": digest(binary),
        "package": str(package),
        "artifacts": {
            name: digest(package / name) for name in ["mimir-plugin.toml", "plugin.wasm"]
        },
        "timeout_seconds": TIMEOUT,
        "install_timeout_seconds": 180,
        "shutdown_timeout_seconds": 30,
        "checks": [],
        "conversations": [],
        "ownership": [],
    }

    def launch(label):
        owner = Consumer(binary, env, home, out, label, trace)
        processes.append(owner)
        report["ownership"].append({"label": label, "pid": owner.process.pid})
        return owner

    def create(owner):
        state = owner.call("create", {"cwd": str(project)})
        report["conversations"].append(state["info"]["id"])
        return state["info"]["id"]

    def start(owner, conversation, label):
        owner.call("view", {"conversation_id": conversation})
        receipt = owner.call(
            "prompt", {"conversation_id": conversation, "submission_key": label, "text": label}
        )
        return receipt["request_id"], provider.request()

    def refused(owner, conversation, request, label):
        owner.call("prepare_restart", error = "busy")
        assert owner.call("maintenance_status") == {"admitted": False, "cleanup_failed": False}
        state = owner.call("state", {"conversation_id": conversation})
        assert state["active_request"] == request, state
        report["checks"].append(label + ": restart refusal retains exact native request and owner")

    def stop(owner, conversation, request):
        owner.call("cancel", {"conversation_id": conversation, "request_id": request})
        terminal = owner.completed(request)
        assert terminal["event"]["stop_reason"] == "cancelled", terminal
        report["ownership"].append(
            {"conversation_id": conversation, "request_id": request, "terminal": terminal}
        )

    def drain(owner, conversations, method):
        acknowledgment = owner.call(method)
        assert acknowledgment["cleanup_confirmed"] is True, acknowledgment
        assert acknowledgment["scope"] == "all_hosted_conversations", acknowledgment
        assert sorted(acknowledgment["conversation_ids"]) == sorted(conversations), acknowledgment
        assert acknowledgment["runtime_cleanup"] == "pending_process_exit", acknowledgment
        assert owner.call("maintenance_status") == {"admitted": True, "cleanup_failed": False}
        owner.call("create", {"cwd": str(project)}, error = "closed")
        owner.finish()
        report["ownership"].append(
            {"label": owner.label, "maintenance": method, "ack": acknowledgment, "exit": 0}
        )

    try:
        install = subprocess.run(
            [str(binary), "plugin", "install", str(package)],
            cwd = home,
            env = env,
            capture_output = True,
            timeout = 180,
        )
        (out / "install.stdout.log").write_bytes(install.stdout)
        (out / "install.stderr.log").write_bytes(install.stderr)
        assert install.returncode == 0, install.stderr.decode(errors = "replace")
        owner = launch("two-conversation-question")
        idle, question = create(owner), create(owner)
        request, stream = start(owner, question, "question")
        tool_response(
            provider,
            stream,
            "ask_user",
            {"questions": [{"id": "confirm", "prompt": "Proceed?"}]},
            "question-call",
        )
        question_event = owner.event(
            lambda frame: frame.get("event", {}).get("type") == "state"
            and frame["event"]["state"].get("user_requests")
        )
        report["ownership"].append({"question": question_event})
        assert owner.call("state", {"conversation_id": question})["user_requests"]
        refused(
            owner, question, request, "native pending question with concurrent idle conversation"
        )
        stop(owner, question, request)
        drain(owner, [idle, question], "prepare_restart")
        report["checks"].append(
            "idle all-conversation restart seals admission, awaits cleanup and successful exact process exit"
        )

        owner = launch("shell-tool")
        conversation = create(owner)
        request, stream = start(owner, conversation, "held-shell")
        command = "echo $$ > shell.pid; touch shell.active; while [ ! -f shell.release ]; do sleep 0.05; done"
        tool_response(
            provider,
            stream,
            "shell",
            {"command": command, "timeout_seconds": 120, "yield_time_ms": 30000},
            "shell-call",
        )
        wait_file(project / "shell.active")
        shell_pid = int((project / "shell.pid").read_text(encoding = "utf-8"))
        report["ownership"].append({"shell_pid": shell_pid, "conversation_id": conversation})
        refused(owner, conversation, request, "active actual native shell process")
        stop(owner, conversation, request)
        try:
            os.kill(shell_pid, 0)
        except ProcessLookupError:
            pass
        else:
            raise AssertionError("native Stop terminal left the owned shell leader alive")
        drain(owner, [conversation], "prepare_restart")
        report["checks"].append(
            "native Stop and process cleanup settle shell before restart acknowledgment"
        )

        owner = launch("child-agent")
        conversation = create(owner)
        request, stream = start(owner, conversation, "held-child")
        tool_response(
            provider,
            stream,
            "agent",
            {
                "operation": {"kind": "launch", "agent": "general-purpose"},
                "brief": {"objective": "Return only CHILD when released."},
                "description": "Held native child",
                "run_in_background": False,
            },
            "child-call",
        )
        child_stream = provider.request()
        child_body = provider.calls[-1]["body"]
        assert "<delegated_task>" in child_body["messages"][0]["content"], child_body
        child_journals = [str(path.relative_to(agent)) for path in agent.rglob("*agent-*")]
        report["ownership"].append(
            {"native_child_provider_body": child_body, "child_journals": child_journals}
        )
        refused(owner, conversation, request, "held actual native child provider")
        stop(owner, conversation, request)
        child_stream.put(None)
        drain(owner, [conversation], "prepare_restart")
        report["checks"].append("native child terminal cleanup precedes restart lease release")

        mcp_dir = project / ".mimir"
        mcp_dir.mkdir()
        mcp_script = project / "mcp-fixture.py"
        mcp_script.write_text(MCP_PROGRAM, encoding = "utf-8")
        (mcp_dir / "mcp.json").write_text(
            json.dumps(
                {
                    "mcpServers": {
                        "maintenance": {
                            "command": sys.executable,
                            "args": [str(mcp_script), str(project)],
                        }
                    }
                }
            ),
            encoding = "utf-8",
        )
        owner = launch("mcp-tool")
        conversation = create(owner)
        request, stream = start(owner, conversation, "held-mcp")
        tools = provider.calls[-1]["body"]["tools"]
        assert any(tool["function"]["name"] == "mcp" for tool in tools), tools
        mcp_tool = "mcp"
        tool_response(
            provider,
            stream,
            mcp_tool,
            {"action": "call_tool", "server": "maintenance", "tool": "hold", "arguments": {}},
            "mcp-call",
        )
        wait_file(project / "mcp.active")
        mcp_pid = int((project / "mcp.pid").read_text(encoding = "utf-8"))
        report["ownership"].append(
            {"mcp_pid": mcp_pid, "conversation_id": conversation, "tool": mcp_tool}
        )
        refused(owner, conversation, request, "active actual MCP stdio server call")
        drain(owner, [conversation], "shutdown")
        try:
            os.kill(mcp_pid, 0)
        except ProcessLookupError:
            pass
        else:
            raise AssertionError("shutdown acknowledgment/exit left the native MCP server alive")
        report["checks"].append(
            "shutdown cancels active MCP request and reaps server before acknowledgment plus exit"
        )
        (mcp_dir / "mcp.json").unlink()

        saved = next((agent / "sessions").rglob(question + ".jsonl"))
        history = saved.read_bytes()
        replacement = {"providers": {"replacement": dict(models["providers"]["lifecycle-test"])}}
        required = json.loads(json.dumps(models))
        required["providers"]["lifecycle-test"]["auth"] = "required"
        for label, unavailable_models in [
            ("unavailable-model", replacement),
            ("unavailable-model-credentials", required),
        ]:
            (agent / "models.json").write_text(json.dumps(unavailable_models), encoding = "utf-8")
            owner = launch(label)
            before = len(provider.calls)
            state = owner.call("open", {"conversation_id": question})
            assert state["configuration"]["provider"] == "lifecycle-test", state
            assert state["configuration"]["model"] == "offline", state
            assert state["running_configuration"] is None, state
            assert state["selection_unavailable"], state
            view = owner.call("view", {"conversation_id": question})
            assert view["event"]["state"]["selection_unavailable"], view
            provider.unchanged(before)
            assert (
                saved.read_bytes() == history
            ), "unavailable selection cannot rewrite saved history"
            owner.finish()
            report["checks"].append(
                label
                + ": readable exact saved identity, actionable unavailable state, no fallback/inference or journal mutation"
            )
        (agent / "models.json").write_text(json.dumps(models), encoding = "utf-8")
        owner = launch("restored-model")
        state = owner.call("open", {"conversation_id": question})
        assert state["configuration"]["provider"] == "lifecycle-test", state
        assert state["configuration"]["model"] == "offline", state
        assert state["selection_unavailable"] is None, state
        before = len(provider.calls)
        request, stream = start(owner, question, "restored-exact-model")
        assert len(provider.calls) == before + 1, provider.calls
        assert provider.calls[-1]["body"]["model"] == "offline", provider.calls[-1]
        provider.complete(stream, "Restored exact model completed.")
        owner.completed(request)
        drain(owner, [question], "prepare_restart")
        report["checks"].append(
            "restoring the exact saved configuration executes that identity without fallback"
        )

        owner = launch("delete")
        conversation = create(owner)
        request, stream = start(owner, conversation, "saved-before-delete")
        provider.complete(stream, "Saved before delete.")
        owner.completed(request)
        listed = lambda: [
            session["id"] for session in owner.call("list", {"cwd": str(project)})["sessions"]
        ]
        assert conversation in listed(), "saved conversation is listed before delete"
        owner.call("delete", {"conversation_id": conversation}, error = "busy")
        owner.call("close", {"conversation_id": conversation})
        other = launch("delete-other-process")
        other.call("open", {"conversation_id": conversation})
        owner.call("delete", {"conversation_id": conversation}, error = "busy")
        other.call("close", {"conversation_id": conversation})
        other.finish()
        journals = list((agent / "sessions").rglob(conversation + ".jsonl"))
        assert len(journals) == 1, journals
        assert owner.call("delete", {"conversation_id": conversation}) == {"deleted": True}
        assert not journals[0].exists(), journals
        assert conversation not in listed(), "deleted conversation is no longer listed"
        owner.call("open", {"conversation_id": conversation}, error = "not_found")
        owner.call("delete", {"conversation_id": conversation}, error = "not_found")
        owner.finish()
        report["checks"].append(
            "delete refuses an open conversation in either process, then removes a closed one from disk, list and open"
        )

        owner = launch("shutdown-persistence-fault")
        conversation = create(owner)
        request, stream = start(owner, conversation, "cleanup-failure")
        # Block native terminal persistence to make cleanup fail.
        sessions = agent / "sessions"
        journals = list(sessions.rglob(conversation + ".jsonl"))
        assert len(journals) == 1, journals
        journal = journals[0]
        retained = journal.with_suffix(".retained.jsonl")
        journal.rename(retained)
        journal.mkdir()
        report["ownership"].append(
            {"obstructed_journal": str(journal), "retained_journal": str(retained)}
        )
        failure = owner.call("shutdown", error = "cleanup_failed")
        assert owner.call("maintenance_status") == {"admitted": True, "cleanup_failed": True}
        owner.call("create", {"cwd": str(project)}, error = "closed")
        report["ownership"].append(
            {"conversation_id": conversation, "request_id": request, "shutdown_failure": failure}
        )
        journal.rmdir()
        retained.rename(journal)
        stream.put(None)
        owner.finish(success = False)
        report["checks"].append(
            "shutdown terminal persistence fault produces cleanup_failed, sealed admission, and nonzero exit even after repair"
        )
        assert all((agent / name).read_bytes() == data for name, data in policy.items())
        report["checks"].append(
            "effective project trust reapplied per new incarnation; shared saved defaults/trust remain byte-identical"
        )
        report["provider_requests"] = len(provider.calls)
        report["status"] = "passed"
    except BaseException as error:
        report["status"] = "failed"
        report["failure"] = f"{type(error).__name__}: {error}"
        raise
    finally:
        for owner in processes:
            owner.cleanup()
        provider.close()
        report["processes"] = [
            {"label": owner.label, "pid": owner.process.pid, "exit": owner.process.poll()}
            for owner in processes
        ]
        (out / "stdio.json").write_text(json.dumps(trace, indent = 2) + "\n", encoding = "utf-8")
        (out / "provider-requests.json").write_text(
            json.dumps(provider.calls, indent = 2) + "\n", encoding = "utf-8"
        )
        (out / "report.json").write_text(json.dumps(report, indent = 2) + "\n", encoding = "utf-8")
        print(json.dumps(report, indent = 2))


if __name__ == "__main__":
    main()

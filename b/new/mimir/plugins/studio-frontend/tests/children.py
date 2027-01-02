#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0
# Modified for Studio on 2026-12-23. The copyright above covers Unsloth's contributions only.

"""Exact-attempt child inspection and user controls through real production Wasm/native processes.

A gated loopback provider drives native agent tools. The user messages and stops
exact attempts; the child reads the message as the user's and the parent is told.
No live provider credentials or GPU are used.
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import shutil
import subprocess
import uuid

from reconnect import Consumer, Provider, digest
from smoke import TIMEOUT


def tool(provider, stream, call_id, name, arguments):
    data = {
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
    provider.send(stream, ("data: " + json.dumps(data) + "\n\n").encode())
    provider.send(
        stream, b'data: {"choices":[{"delta":{},"finish_reason":"tool_calls"}]}\n\ndata: [DONE]\n\n'
    )
    stream.put(None)


def text(body):
    found = []

    def walk(value):
        if isinstance(value, str):
            found.append(value)
        elif isinstance(value, dict):
            for item in value.values():
                walk(item)
        elif isinstance(value, list):
            for item in value:
                walk(item)

    walk(body["messages"])
    return "\n".join(found)


def request(provider, child = False):
    body, stream = provider.pending.get(timeout = TIMEOUT)
    is_child = "<delegated_task>" in json.dumps(body["messages"])
    assert is_child == child, ("unexpected request identity", child, body)
    return body, stream


def main():
    parser = argparse.ArgumentParser(description = __doc__)
    parser.add_argument("--mimir", type = Path, required = True)
    parser.add_argument("--package", type = Path, required = True)
    parser.add_argument("--out", type = Path, required = True)
    parser.add_argument(
        "--interceptor-guest",
        type = Path,
        default = Path(__file__).resolve().parents[3]
        / "target/wasm32-wasip2/guest/guest_agent_interceptor.wasm",
        help = "Interceptor guest from `cargo guests`; installed to ask before the child's write_file.",
    )
    parser.add_argument(
        "--component-cache",
        type = Path,
        help = "Copy an existing behaviorless Wasmtime cache into the isolated sandbox; installation and all workload assertions still run.",
    )
    args = parser.parse_args()
    binary, package = args.mimir.resolve(), args.package.resolve()
    out = args.out.resolve() / ("studio-children-" + uuid.uuid4().hex[:12])
    home, agent, project = [out / "sandbox" / name for name in ["home", "agent", "project"]]
    for path in [home, agent, project]:
        path.mkdir(parents = True)
    if args.component_cache:
        shutil.copytree(args.component_cache.resolve(), agent / "cache/wasmtime")
    provider = Provider()
    trace, processes = [], []
    report = {
        "status": "running",
        "evidence": "real native processes and production Wasm, deterministic loopback provider",
        "binary": str(binary),
        "binary_sha256": digest(binary),
        "package": str(package),
        "plugin_sha256": digest(package / "plugin.wasm"),
        "timeout_seconds": TIMEOUT,
        "component_cache_source": str(args.component_cache.resolve())
        if args.component_cache
        else None,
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
                "defaultProvider": "child-test",
                "defaultModel": "offline",
                "model": {"thinkingEffort": "high"},
                "subagents": {"enabled": True},
            }
        ),
        encoding = "utf-8",
    )
    (agent / "models.json").write_text(
        json.dumps(
            {
                "providers": {
                    "child-test": {
                        "name": "Deterministic child fixture",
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
    approvals = out / "approval-package"
    approvals.mkdir()
    shutil.copyfile(args.interceptor_guest, approvals / "plugin.wasm")
    (approvals / "mimir-plugin.toml").write_text(
        'manifest_version = 1\nid = "dev.mimir.ask-before-writes"\n'
        'version = "1.0.0"\nartifact = "plugin.wasm"\nconfiguration = { askBeforeWrites = true }\n',
        encoding = "utf-8",
    )
    (project / "oversized.txt").write_text(
        "PUBLIC_TOOL_DETAIL\n" + ("x" * 100 + "\n") * 400, encoding = "utf-8"
    )

    def launch(label):
        frontend = Consumer(binary, env, home, out, label, trace)
        processes.append(frontend)
        return frontend

    def child_event(
        frontend,
        handle = None,
        attempt = 1,
        terminal = False,
        subscription = None,
    ):
        return frontend.event(
            lambda f: (subscription is None or f.get("subscription") == subscription)
            and f.get("event", {}).get("type") == "child"
            and f["event"]["child"]["attempt"] == attempt
            and (handle is None or f["event"]["child"]["handle"] == handle)
            and (not terminal or f["event"]["child"]["status"] not in ["queued", "running"])
        )["event"]["child"]

    try:
        for index, plugin in enumerate([package, approvals]):
            installed = subprocess.run(
                [str(binary), "plugin", "install", str(plugin)],
                env = env,
                cwd = home,
                capture_output = True,
                text = True,
                timeout = 180,
            )
            (out / f"install-{index}.stdout.log").write_text(installed.stdout, encoding = "utf-8")
            (out / f"install-{index}.stderr.log").write_text(installed.stderr, encoding = "utf-8")
            assert installed.returncode == 0, installed.stderr
        frontend = launch("owner")
        conversation = frontend.call("create", {"cwd": str(project)})["info"]["id"]
        opened = frontend.call("view", {"conversation_id": conversation})
        assert opened["event"]["children"] == []
        assert frontend.call("summaries") == {"subscription": "summaries"}

        def summary(predicate):
            return frontend.event(
                lambda f: f.get("subscription") == "summaries"
                and f["event"]["type"] == "summary"
                and f["event"]["summary"]["conversation_id"] == conversation
                and predicate(f["event"]["summary"])
            )["event"]["summary"]

        idle = summary(lambda s: True)
        assert (
            idle["cwd"] == str(project) and idle["waiting"] == [] and idle["children"] == []
        ), idle
        admitted = frontend.call(
            "prompt",
            {
                "conversation_id": conversation,
                "submission_key": "launch-key",
                "text": "Delegate a bounded inspection.",
            },
        )
        _, stream = request(provider)
        tool(
            provider,
            stream,
            "launch-child",
            "agent",
            {
                "operation": {"kind": "launch", "agent": "general-purpose"},
                "brief": {"objective": "Inspect oversized.txt and report the result."},
                "description": "Native child inspection",
                "run_in_background": True,
            },
        )
        child = child_event(frontend)
        handle = child["handle"]
        report["handle"] = handle
        working = summary(lambda s: any(c["handle"] == handle for c in s["children"]))
        assert working["running"] is True and isinstance(working["updated_at"], str), working
        assert working["children"][0]["label"] == "Native child inspection", working
        assert working["children"][0]["profile"] == "general-purpose", working
        report["summary_while_working"] = working
        streams = {}
        for _ in range(2):
            body, stream = provider.pending.get(timeout = TIMEOUT)
            key = "child" if "<delegated_task>" in json.dumps(body["messages"]) else "root"
            assert key not in streams
            streams[key] = stream
        tool(
            provider,
            streams["child"],
            "ask-write",
            "write_file",
            {"path": "approval.txt", "content": "denied\n"},
        )
        asked = summary(lambda s: s["waiting"])
        pending = asked["waiting"][0]["request_id"]
        assert asked["waiting"] == [
            {
                "kind": "approval",
                "source": {"kind": "child", "handle": handle, "attempt": 1},
                "request_id": pending,
            }
        ], asked
        frontend.events = [f for f in frontend.events if f.get("subscription") != "summaries"]
        frontend.event(
            lambda f: f.get("subscription") == opened["subscription"]
            and f["event"].get("type") == "state"
            and [r["id"] for r in f["event"]["state"]["user_requests"]] == [pending]
        )
        frontend.call(
            "answer",
            {
                "conversation_id": conversation,
                "subscription": opened["subscription"],
                "user_request_id": pending,
                "answers": [
                    {
                        "question_id": "approve_tool_execution",
                        "selected_options": ["Deny"],
                        "freeform_text": None,
                    }
                ],
            },
        )
        summary(lambda s: s["waiting"] == [])
        assert not (project / "approval.txt").exists()
        report["summary_waiting_on_child"] = asked["waiting"]
        report["checks"].append(
            "a child's pending approval reaches the summary's waiting reasons with its child source, and leaves once answered"
        )
        _, child_stream = request(provider, child = True)
        tool(provider, child_stream, "read-large", "read_file", {"paths": ["oversized.txt"]})
        _, child_stream = request(provider, child = True)
        retained = "FIRST_EXACT_OUTCOME\n" + "r" * 40000
        provider.complete(child_stream, retained)
        first = child_event(frontend, handle, terminal = True)
        assert first["status"] == "completed", first
        assert first["ended_by"] is None, first
        assert (
            summary(lambda s: s["children"] == [])["running"] is True
        ), "finished children leave the summary"
        report["checks"].append(
            "summaries follow the running conversation and list only working children"
        )
        assert first["completion_pending"] is True
        assert first["cut"]["journal"] == {"child": handle}
        params = {"conversation_id": conversation, "handle": handle, "attempt": 1}
        detail = frontend.call("child_detail", params)
        assert detail["child"]["completion_pending"] is True
        assert detail["outcome"]["handle"] == handle and detail["outcome"]["attempt"] == 1
        assert detail["outcome"]["result"].startswith("FIRST_EXACT_OUTCOME")
        assert detail["outcome"]["result_clipped"] is True
        assert len(detail["outcome"]["result"].encode()) <= 16384
        again = frontend.call("child_detail", params)
        assert again == detail, "inspection cannot consume a parent completion"
        rows, pages = frontend.history(conversation, first["cut"])
        assert all(page["bytes"] <= 1024 for page in pages)
        full = frontend.expanded(conversation, rows)
        assert any(
            "PUBLIC_TOOL_DETAIL" in row.get("tool", {}).get("output", "") for row in full
        ), full
        assert json.dumps(retained)[1:-1] in json.dumps(
            full
        ), "oversized entries hydrate whole, never clipped"
        report["first_cut"] = first["cut"]
        report["checks"].append(
            "captured exact child cut, whole oversized entry hydration and clipped result; repeat inspection preserves completion_pending"
        )
        frontend.call("close_view", {"subscription": opened["subscription"]})
        reopened = frontend.call("view", {"conversation_id": conversation})
        captured = next(
            (
                c
                for c in reopened["event"]["children"]
                if c["handle"] == handle and c["attempt"] == 1 and c["status"] == "completed"
            ),
            None,
        )
        if captured is None:
            captured = child_event(
                frontend, handle, terminal = True, subscription = reopened["subscription"]
            )
        assert captured["attempt"] == 1 and captured["status"] == "completed"
        assert captured["completion_pending"] is True
        tool(
            provider, streams["root"], "parent-boundary", "wait_for_updates", {"timeout_seconds": 1}
        )
        body, root_stream = request(provider)
        assert "FIRST_EXACT_OUTCOME" in json.dumps(
            body["messages"]
        ), "parent still receives retained completion after inspection"
        tool(
            provider,
            root_stream,
            "continue-child",
            "agent",
            {
                "operation": {"kind": "continue", "handle": handle},
                "brief": {"objective": "Continue the same child with another exact result."},
                "description": "Second native attempt",
                "run_in_background": True,
            },
        )
        second = child_event(frontend, handle, attempt = 2)
        streams = {}
        for _ in range(2):
            body, stream = provider.pending.get(timeout = TIMEOUT)
            key = "child" if "<delegated_task>" in json.dumps(body["messages"]) else "root"
            assert key not in streams
            streams[key] = stream
        old = frontend.call("child_detail", params)
        assert old["child"] is None
        assert old["outcome"] == detail["outcome"]
        guidance = "Check the fixture before reporting."
        sent = frontend.call("message_child", {**params, "attempt": 2, "text": guidance})
        assert sent["control"] == "accepted" and sent["current_attempt"] is None, sent
        stale = frontend.call("message_child", {**params, "text": "stale guidance"})
        assert stale["control"] == "attempt_changed" and stale["current_attempt"] == 2, stale
        provider.complete(streams["child"], "Interim note.")
        body, child_stream = request(provider, child = True)
        framed = (
            "<user_guidance>\nThe user, not your parent agent, sent you this message:\n"
            + guidance
            + "\n</user_guidance>"
        )
        assert framed in text(body), text(body)
        assert "stale guidance" not in text(body)
        report["child_received"] = framed
        report["checks"].append(
            "the child's next request carries the user's message framed as user guidance; a stale attempt is refused"
        )
        provider.complete(child_stream, "SECOND_EXACT_OUTCOME")
        second = child_event(frontend, handle, attempt = 2, terminal = True)
        current = frontend.call("child_detail", {**params, "attempt": 2})
        assert current["outcome"]["result"] == "SECOND_EXACT_OUTCOME"
        assert frontend.call("child_detail", params)["outcome"] == detail["outcome"]
        assert (
            frontend.history(conversation, first["cut"])[0] == rows
        ), "old immutable cut stays readable after continuation"
        report["second_cut"] = second["cut"]
        report["checks"].append(
            "continuation preserves earlier immutable cut and exact outcome, with null mismatched current child"
        )
        frontend.call("child_detail", {**params, "attempt": 3}, error = "not_found")
        frontend.call("child_detail", {**params, "attempt": 0}, error = "invalid")
        for method in ["launch_child", "continue_child", "steer_child"]:
            frontend.call(method, params, error = "invalid")
        stopped = frontend.call("stop_child", {**params, "attempt": 2})
        assert stopped["control"] == "terminal", stopped
        activities = [
            f["response"]["event"]["child"].get("activity")
            for f in trace
            if f.get("response", {}).get("event", {}).get("type") == "child"
        ]
        assert any(activities), activities
        report["child_activities"] = activities
        tool(
            provider,
            streams["root"],
            "parent-second-boundary",
            "wait_for_updates",
            {"timeout_seconds": 1},
        )
        body, root_stream = request(provider)
        note = "<message>" + guidance + "</message>"
        assert "<user_subagent_actions>" in text(body) and note in text(body), text(body)
        assert text(body).count("<user_subagent_actions>") == 1
        tool(
            provider,
            root_stream,
            "continue-third",
            "agent",
            {
                "operation": {"kind": "continue", "handle": handle},
                "brief": {"objective": "Continue once more."},
                "description": "Third native attempt",
                "run_in_background": True,
            },
        )
        child_event(frontend, handle, attempt = 3)
        streams = {}
        for _ in range(2):
            body, stream = provider.pending.get(timeout = TIMEOUT)
            key = "child" if "<delegated_task>" in json.dumps(body["messages"]) else "root"
            assert key not in streams
            streams[key] = stream
        stopped = frontend.call("stop_child", {**params, "attempt": 3})
        assert stopped["control"] == "accepted", stopped
        third = child_event(frontend, handle, attempt = 3, terminal = True)
        assert third["status"] == "stopped", third
        assert third["ended_by"] == {"kind": "user", "message": None}, third
        tool(
            provider,
            streams["root"],
            "parent-third-boundary",
            "wait_for_updates",
            {"timeout_seconds": 1},
        )
        body, stream = request(provider)
        stop_note = "<attempt>3</attempt>\n<stopped/>"
        assert stop_note in text(body), text(body)
        assert (
            text(body).count(note) == 1
        ), "each user action reaches the parent once; history keeps the first note"
        report["parent_notes"] = [note, stop_note]
        report["checks"].append(
            "the parent is told once that the user messaged attempt 2 and stopped attempt 3, and attempt 3 reads ended by the user"
        )
        provider.complete(stream, "Parent completed after inspecting the attempts.")
        frontend.completed(admitted["request_id"])
        final = frontend.call("view", {"conversation_id": conversation})
        root_rows = frontend.expanded(
            conversation, frontend.history(conversation, final["event"]["root"]["cut"])[0]
        )
        identities = {
            (r["child"]["handle"], r["child"]["attempt"]) for r in root_rows if r["kind"] == "child"
        }
        assert {(handle, 1), (handle, 2)} <= identities, root_rows
        assert all(
            r["child"]["historical"] and r["child"]["cut"] is None
            for r in root_rows
            if r["kind"] == "child"
        )
        frontend.call("close", {"conversation_id": conversation})
        closed = frontend.event(
            lambda f: f.get("subscription") == "summaries"
            and f["event"]["type"] == "summary_closed"
        )
        assert closed["event"]["conversation_id"] == conversation, closed
        frontend.finish()
        fresh = launch("reopened-owner")
        fresh.call("open", {"conversation_id": conversation})
        assert fresh.call("child_detail", params)["outcome"] == detail["outcome"]
        assert (
            fresh.call("child_detail", {**params, "attempt": 2})["outcome"]["result"]
            == "SECOND_EXACT_OUTCOME"
        )
        reopened_third = fresh.call("child_detail", {**params, "attempt": 3})["child"]
        assert reopened_third["ended_by"] == {"kind": "user", "message": None}, reopened_third
        fresh.call("close", {"conversation_id": conversation})
        fresh.finish()
        report["checks"].append(
            "compact historical root completion identities, exact outcomes and who stopped the current attempt survive actual native process reopen"
        )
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

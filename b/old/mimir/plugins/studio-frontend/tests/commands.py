#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0
# Modified for Studio on 2026-12-23. The copyright above covers Unsloth's contributions only.

"""Real production-component commands/usage/receipt/compression regression.

Uses the existing deterministic loopback provider, not an external live model.
No production configuration or credentials are used.
"""

from __future__ import annotations
import argparse
import json
import os
from pathlib import Path
import shutil
import subprocess
import uuid
import struct
import time
import smoke
from reconnect import Consumer, Provider, digest, delta


def main():
    parser = argparse.ArgumentParser(description = __doc__)
    parser.add_argument("--mimir", type = Path, required = True)
    parser.add_argument("--package", type = Path, required = True)
    parser.add_argument("--commands-package", type = Path, required = True)
    parser.add_argument("--out", type = Path, required = True)
    parser.add_argument("--read-timeout", type = int, default = 60)
    parser.add_argument("--install-timeout", type = int, default = 180)
    args = parser.parse_args()
    if not 1 <= args.install_timeout <= 600:
        parser.error("--install-timeout must be 1..600 seconds")
    if not 1 <= args.read_timeout <= 60:
        parser.error("--read-timeout must be 1..60 seconds")
    smoke.TIMEOUT = args.read_timeout
    binary = args.mimir.resolve()
    out = args.out.resolve() / ("studio-commands-" + uuid.uuid4().hex[:12])
    home, agent, project = [out / "sandbox" / name for name in ["home", "agent", "project"]]
    for path in [home, agent, project]:
        path.mkdir(parents = True)
    provider = Provider()
    trace, processes = [], []
    report = {
        "status": "running",
        "evidence": "deterministic loopback provider, real native process and production Wasm",
        "binary": str(binary),
        "binary_sha256": digest(binary),
        "plugin_sha256": digest(args.package / "plugin.wasm"),
        "checks": [],
        "read_timeout_seconds": args.read_timeout,
        "install_timeout_seconds": args.install_timeout,
        "shutdown_timeout_seconds": 30,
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
        json.dumps({"defaultProvider": "command-test", "defaultModel": "offline"}), encoding = "utf-8"
    )
    (agent / "models.json").write_text(
        json.dumps(
            {
                "providers": {
                    "command-test": {
                        "name": "Deterministic command fixture",
                        "baseUrl": provider.url,
                        "api": "openai-chat-completions",
                        "auth": "none",
                        "models": {
                            "offline": {
                                "name": "Offline",
                                "limit": {"context": 128000},
                                "input": ["text"],
                            },
                            "summary": {
                                "reasoning": True,
                                "thinkingLevelMap": {"low": "low", "high": "high"},
                                "limit": {"context": 128000},
                                "input": ["text"],
                            },
                        },
                    }
                }
            }
        ),
        encoding = "utf-8",
    )

    def checked(name):
        report["checks"].append(name)

    try:
        for index, package in enumerate([args.package, args.commands_package]):
            install = subprocess.run(
                [str(binary), "plugin", "install", str(package.resolve())],
                cwd = home,
                env = env,
                capture_output = True,
                timeout = args.install_timeout,
            )
            (out / f"install-{index}.stdout.log").write_bytes(install.stdout)
            (out / f"install-{index}.stderr.log").write_bytes(install.stderr)
            assert install.returncode == 0, install.stderr.decode(errors = "replace")
        owner = Consumer(binary, env, home, out, "owner", trace)
        processes.append(owner)
        summary = {"provider": "command-test", "model": "summary", "thinking_effort": "low"}
        state = owner.call("create", {"cwd": str(project), "summary_model": summary})
        conversation = state["info"]["id"]
        report["conversation_id"] = conversation

        def call(
            method,
            params = None,
            error = None,
        ):
            return owner.call(
                method, {"conversation_id": conversation, **(params or {})}, error = error
            )

        def command(
            name,
            tail = "",
            operation = None,
            error = None,
        ):
            return call(
                "command",
                {"operation_id": operation or uuid.uuid4().hex, "name": name, "tail": tail},
                error,
            )

        start = call("view")
        commands = call("commands")["commands"]
        echo = next(d for d in commands if d["name"] == "echo")
        assert (
            echo["aliases"] == ["say"]
            and echo["argument"] == "text"
            and echo["availability"] == "any"
        ), echo
        assert not any(d["name"] in ["quit", "sessions", "model"] for d in commands), commands
        checked("effective-contributed-discovery-aliases-arguments-availability")
        before = len(provider.calls)
        shown = command("say", "public alias", "display-operation")
        assert shown["outcome"] == "display" and shown["text"] == "guest:public alias", shown
        handled = command("plan", "", "handled-operation")
        assert (
            handled["outcome"] == "handled"
            and "request_id" not in handled
            and "text" not in handled
        ), handled
        qualified = command("fixture.commands:say", "qualified alias", "qualified-operation")
        assert (
            qualified["outcome"] == "display" and qualified["text"] == "guest:qualified alias"
        ), qualified
        command("other.plugin:echo", error = "unsupported_command")
        command("unknown", error = "unsupported_command")
        command("quit", error = "unsupported_command")
        call(
            "prompt",
            {"submission_key": "forbidden-slash", "text": "  /unknown"},
            "command_required",
        )
        owner.call("ping")
        provider.unchanged(before)
        checked("handled-display-unknown-terminal-and-slash-never-infer")
        second = call("view")
        subscriptions = [start["subscription"], second["subscription"]]
        primary = call(
            "prompt",
            {
                "submission_key": "held-primary",
                "text": "Wait for an exact Stop while an Any command remains held.",
            },
        )
        primary_stream = provider.request()
        assert provider.calls[-1]["body"]["model"] == "offline"

        def send_held(operation):
            owner.sequence += 1
            request = {
                "id": owner.sequence,
                "method": "command",
                "params": {
                    "conversation_id": conversation,
                    "operation_id": operation,
                    "name": "echo",
                    "tail": "held",
                },
            }
            body = json.dumps(request).encode()
            owner.process.stdin.write(struct.pack(">I", len(body)) + body)
            owner.process.stdin.flush()
            trace.append({"process": owner.label, "request": request})
            return owner.sequence

        def wait_held():
            deadline = time.monotonic() + 10
            while not (project / "held-command.started").exists():
                assert (
                    time.monotonic() < deadline
                ), "Any handler did not reach its native process gate"
                time.sleep(0.05)
            return int((project / "held-command.pid").read_text(encoding = "utf-8"))

        held_id = send_held("held-operation")
        assert call("command_receipt", {"operation_id": "held-operation"})["status"] == "pending"
        wait_held()
        checked("held-any-handler-pending-receipt-with-responsive-stdin")
        other = owner.call("create", {"cwd": str(project)})
        assert other["info"]["id"] != conversation
        owner.call("close", {"conversation_id": other["info"]["id"]})
        provider.send(primary_stream, delta("Live progress while command is held."))
        for subscription in subscriptions:
            owner.event(
                lambda frame: frame.get("subscription") == subscription
                and frame.get("event", {}).get("type") == "text_delta"
                and "Live progress while command is held." in frame["event"].get("delta", "")
            )
            owner.event(
                lambda frame: frame.get("subscription") == subscription
                and frame.get("event", {}).get("type") == "usage"
                and frame["event"].get("usage", {}).get("prompt_tokens") is not None
            )
        checked("held-handler-other-conversation-and-both-views-progress-and-usage")
        stopped = call("cancel", {"request_id": primary["request_id"]})
        assert stopped["cancel_requested"] is True
        primary_stream.put(None)
        completion = owner.completed(primary["request_id"])
        assert completion["event"]["stop_reason"] == "cancelled", completion
        assert (
            call("command_receipt", {"operation_id": "held-operation"})["status"] == "pending"
        ), "exact Stop must not cancel the independent Any handler"
        checked("exact-stop-settles-before-held-handler-release")
        (project / "held-command.release").write_text("release owned fixture\n", encoding = "utf-8")
        while True:
            frame = owner.frame()
            trace.append({"process": owner.label, "response": frame})
            if "subscription" in frame:
                owner.observe(frame)
                continue
            assert frame["id"] == held_id, frame
            assert (
                frame["result"]["outcome"] == "display" and frame["result"]["text"] == "guest:held"
            ), frame
            break
        assert call("command_receipt", {"operation_id": "held-operation"})["status"] == "completed"
        checked("held-handler-out-of-order-response-and-final-receipt")
        submitted = command("ask", "Complete the original public task.", "submitted-operation")
        assert submitted["outcome"] == "submitted", submitted
        stream = provider.request()
        command("compress", operation = "busy-operation", error = "busy")
        command("ask", "do not replay", "submitted-operation", error = "conflict")
        receipt = call("command_receipt", {"operation_id": "submitted-operation"})
        assert receipt["status"] == "completed" and receipt["result"] == submitted, receipt
        failed_receipt = call("command_receipt", {"operation_id": "busy-operation"})
        assert (
            failed_receipt["status"] == "failed" and failed_receipt["error"]["code"] == "busy"
        ), failed_receipt
        provider.complete(stream, "Original public answer preserved.")
        owner.completed(submitted["request_id"])
        view = call("view")
        original, _ = owner.history(conversation, view["event"]["root"]["cut"])
        assert any(
            row.get("text") == "Original public answer preserved." for row in original
        ), original
        assert not any(
            row.get("text") == "guest:public alias" for row in original
        ), "transient display must not be saved"
        checked("submitted-exact-id-native-busy-and-receipt-reconciliation-no-replay")
        state = call("state")
        assert state["usage"]["prompt_tokens"] is not None, state
        execution = state["usage"]["execution"]
        assert execution["duration_ms"] is not None and execution["started_at_ms"] > 0, state
        assert state["usage"]["last_response"] is None, state
        checked("observed-native-usage-and-request-timing")
        compression = command("compress", operation = "compression-operation")
        assert compression["outcome"] == "submitted", compression
        body, summary_stream = provider.pending.get(timeout = 60)
        assert (body["model"], body.get("reasoning_effort")) == ("summary", "low"), body
        provider.complete(
            summary_stream,
            "Completed original task. Public answer was delivered; no outstanding work.",
        )
        completion = owner.completed(compression["request_id"])
        assert completion["event"]["compression"]["status"] == "completed", completion
        for subscription in subscriptions:
            owner.event(
                lambda frame: frame.get("subscription") == subscription
                and (frame.get("event", {}).get("compression") or {}).get("phase") == "applied"
                and frame["event"]["compression"]["request_id"] == compression["request_id"]
            )
        checked("both-views-observe-real-compaction-usage")
        refreshed = call("view")
        current, _ = owner.history(conversation, refreshed["event"]["root"]["cut"])
        by_id = {row["id"]: row for row in current}

        def stable(row):
            # A content reference names its entry at the cut it was read from.
            return (
                {**row, "content_ref": {**row["content_ref"], "cut": None}}
                if row and row["kind"] == "content_ref"
                else row
            )

        for row in original:
            assert stable(by_id.get(row["id"])) == stable(row), (row, by_id.get(row["id"]))
        hydrated = owner.expanded(conversation, current)
        assert any(
            row.get("text") == "Conversation context compacted." for row in hydrated
        ), hydrated
        checked("real-native-compression-completion-and-public-history-preservation")
        receipt_view = call("view")
        receipt = call("command_receipt", {"operation_id": "display-operation"})
        assert receipt["result"] == shown
        checked("fresh-view-and-lost-command-response-read-only-recovery")
        for index in range(150):
            bulk = command("echo", str(index), f"bulk-{index}")
            assert bulk["outcome"] == "display" and bulk["text"] == f"guest:{index}", bulk
        retried = command("operation", operation = "retried-operation")
        command("operation", operation = "retried-operation", error = "conflict")
        assert call("command_receipt", {"operation_id": "retried-operation"}) == {
            "conversation_id": conversation,
            "operation_id": "retried-operation",
            "status": "completed",
            "result": retried,
        }
        call("command_receipt", {"operation_id": "bulk-0"}, error = "not_found")
        assert (
            call("command_receipt", {"operation_id": "bulk-149"})["result"]["text"] == "guest:149"
        )
        checked("150-sequential-commands-free-old-receipts-and-a-retry-runs-once")
        independent = owner.call("create", {"cwd": str(project)})["info"]["id"]
        independent_view = owner.call("view", {"conversation_id": independent})["subscription"]
        (project / "held-command.release").unlink()
        (project / "held-command.started").unlink()
        held_close = send_held("held-close")
        assert call("command_receipt", {"operation_id": "held-close"})["status"] == "pending"
        close_pid = wait_held()
        close_request = owner.sequence + 1
        call("close")
        closed = [frame for frame in owner.events if frame.get("event", {}).get("type") == "closed"]
        expected = [
            *subscriptions,
            view["subscription"],
            refreshed["subscription"],
            receipt_view["subscription"],
        ]
        assert sorted(closed, key = lambda frame: frame["subscription"]) == sorted(
            [
                {"subscription": subscription, "event": {"type": "closed"}}
                for subscription in expected
            ],
            key = lambda frame: frame["subscription"],
        ), closed
        response_order = [entry["response"] for entry in trace if "response" in entry]
        acknowledged = next(
            index for index, frame in enumerate(response_order) if frame.get("id") == close_request
        )
        assert all(
            response_order.index(frame) < acknowledged for frame in closed
        ), "view termination is separate from awaited close acknowledgement"
        report["close_notifications"] = closed
        if held_close not in owner.responses:
            frame = owner.frame()
            assert frame["id"] == held_close, frame
            owner.responses[held_close] = frame
        assert owner.responses[held_close]["error"]["code"] in ["failed", "cancelled"]
        owner.call("configure", {"conversation_id": independent, "configuration": {"mode": "plan"}})
        owner.event(
            lambda frame: frame.get("subscription") == independent_view
            and frame.get("event", {}).get("type") == "state"
            and frame["event"]["state"]["configuration"]["mode"] == "plan"
        )
        checked(
            "explicit-close-terminates-all-five-views-before-cleanup-ack-without-ending-independent-view"
        )
        owner.finish()
        assert not Path(f"/proc/{close_pid}").exists()
        checked("explicit-close-drains-held-native-command-and-owned-process")
        processes.remove(owner)
        reopened = Consumer(binary, env, home, out, "reopened", trace)
        processes.append(reopened)
        reopened.call("open", {"conversation_id": conversation, "summary_model": summary})
        reopened.call("view", {"conversation_id": conversation})
        reopened.call(
            "command_receipt",
            {"conversation_id": conversation, "operation_id": "display-operation"},
            error = "not_found",
        )
        checked("process-loss-receipt-unavailable-remains-unknown")
        owner = reopened
        (project / "held-command.started").unlink()
        send_held("held-eof")
        assert call("command_receipt", {"operation_id": "held-eof"})["status"] == "pending"
        eof_pid = wait_held()
        reopened.finish()
        assert not Path(f"/proc/{eof_pid}").exists()
        processes.remove(reopened)
        checked("eof-awaits-held-invocation-and-native-process-cleanup")
        manifest = (args.commands_package / "mimir-plugin.toml").read_text(encoding = "utf-8")
        assert 'id = "fixture.commands"' in manifest, manifest
        second = out / "second-commands-package"
        second.mkdir()
        shutil.copy(args.commands_package / "plugin.wasm", second / "plugin.wasm")
        (second / "mimir-plugin.toml").write_text(
            manifest.replace('id = "fixture.commands"', 'id = "fixture.second"'), encoding = "utf-8"
        )
        install = subprocess.run(
            [str(binary), "plugin", "install", str(second)],
            cwd = home,
            env = env,
            capture_output = True,
            timeout = args.install_timeout,
        )
        assert install.returncode == 0, install.stderr.decode(errors = "replace")
        shared = Consumer(binary, env, home, out, "shared", trace)
        processes.append(shared)
        owner = shared
        conversation = shared.call("create", {"cwd": str(project)})["info"]["id"]
        listed = {d["name"] for d in call("commands")["commands"]}
        assert {
            "fixture.commands:echo",
            "fixture.second:echo",
        } <= listed and "echo" not in listed, listed
        ambiguous = command("echo", "either", "ambiguous-operation", error = "ambiguous_command")
        assert (
            ambiguous["message"]
            == "Command /echo is ambiguous. Use /fixture.commands:echo or /fixture.second:echo."
        ), ambiguous
        assert (
            call("command_receipt", {"operation_id": "ambiguous-operation"})["error"]["code"]
            == "ambiguous_command"
        )
        for plugin in ["fixture.commands", "fixture.second"]:
            assert command(f"{plugin}:echo", plugin)["text"] == f"guest:{plugin}"
        shared.finish()
        processes.remove(shared)
        checked("qualified-names-run-each-plugin-and-a-shared-short-name-is-ambiguous")
        report["status"] = "passed"
    except BaseException as error:
        report["status"] = "failed"
        report["error"] = repr(error)
        raise
    finally:
        for process in processes:
            process.cleanup()
        provider.close()
        report["provider_requests"] = len(provider.calls)
        (out / "trace.json").write_text(json.dumps(trace, indent = 2), encoding = "utf-8")
        (out / "report.json").write_text(json.dumps(report, indent = 2), encoding = "utf-8")
        print(json.dumps({"out": str(out), **report}))


if __name__ == "__main__":
    main()

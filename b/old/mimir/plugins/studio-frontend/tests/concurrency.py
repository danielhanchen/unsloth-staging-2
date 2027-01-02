#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0
# Modified for Studio on 2026-12-23. The copyright above covers Unsloth's contributions only.

"""Concurrent native tools, overlap admission, capacity and lease/cancel isolation.

Uses the installed production component, real native owning handles/processes and
credential-free gated loopback inference. This is not external-provider evidence.
"""

from __future__ import annotations

import argparse
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import os
from pathlib import Path
import shlex
import subprocess
import threading
import time
import uuid

from reconnect import Consumer, Provider, digest
from smoke import TIMEOUT


class CapacityProvider:
    def __init__(self):
        self.calls = []
        fixture = self

        class Handler(BaseHTTPRequestHandler):
            def do_POST(self):
                body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
                fixture.calls.append(body)
                data = json.dumps(
                    {
                        "error": {
                            "message": "Fixture native provider capacity exhausted",
                            "type": "rate_limit_error",
                            "code": "rate_limit_exceeded",
                        }
                    }
                ).encode()
                self.send_response(429)
                self.send_header("Content-Type", "application/json")
                self.send_header("Retry-After", "0")
                self.send_header("Content-Length", str(len(data)))
                self.end_headers()
                self.wfile.write(data)

            def log_message(self, *unused):
                pass

        self.server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.thread = threading.Thread(target = self.server.serve_forever, daemon = True)
        self.thread.start()

    @property
    def url(self):
        return f"http://127.0.0.1:{self.server.server_port}/v1"

    def close(self):
        self.server.shutdown()
        self.server.server_close()
        self.thread.join(timeout = 5)


def wait(predicate, label):
    deadline = time.monotonic() + TIMEOUT
    while not predicate():
        assert time.monotonic() < deadline, label
        time.sleep(0.02)


def process_identity(pid):
    stat = Path(f"/proc/{pid}/stat")
    if not stat.exists():
        return None
    try:
        return (
            stat.read_text(encoding = "utf-8", errors = "surrogateescape")
            .rsplit(") ", 1)[1]
            .split()[19]
        )
    except FileNotFoundError:
        return None


def tool(provider, stream, project, call_id):
    arguments = {
        "command": "exec python3 " + shlex.quote(str(project / "held.py")),
        "timeout_seconds": 90,
        "yield_time_ms": 30000,
    }
    payload = {
        "choices": [
            {
                "delta": {
                    "tool_calls": [
                        {
                            "index": 0,
                            "id": call_id,
                            "type": "function",
                            "function": {"name": "shell", "arguments": json.dumps(arguments)},
                        }
                    ]
                },
                "finish_reason": "tool_calls",
            }
        ]
    }
    provider.send(stream, ("data: " + json.dumps(payload) + "\n\ndata: [DONE]\n\n").encode())
    stream.put(None)
    wait(lambda: (project / "tool.pid").exists(), "native shell did not start")
    pid = int((project / "tool.pid").read_text(encoding = "utf-8"))
    identity = process_identity(pid)
    assert identity is not None, "tool process vanished before concurrent evidence"
    return {"pid": pid, "start_ticks": identity, "project": str(project)}


def main():
    parser = argparse.ArgumentParser(description = __doc__)
    parser.add_argument("--mimir", type = Path, required = True)
    parser.add_argument("--package", type = Path, required = True)
    parser.add_argument("--out", type = Path, required = True)
    parser.add_argument("--install-timeout", type = int, default = 180)
    args = parser.parse_args()
    if not 1 <= args.install_timeout <= 600:
        parser.error("--install-timeout must be 1..600 seconds")
    binary, package = args.mimir.resolve(), args.package.resolve()
    out = args.out.resolve() / ("studio-concurrency-" + uuid.uuid4().hex[:12])
    home, agent, first, second, limited = [
        out / "sandbox" / name for name in ["home", "agent", "first", "second", "limited"]
    ]
    for path in [home, agent, first, second, limited]:
        path.mkdir(parents = True)
    alias = first.parent / "first-alias"
    alias.symlink_to(first, target_is_directory = True)
    held_script = """import os, time
from pathlib import Path
Path('tool.pid').write_text(str(os.getpid()))
while not Path('release').exists():
    time.sleep(0.02)
Path('finished').write_text('native tool completed\\n')
print('NATIVE_TOOL_COMPLETED')
"""
    for project in [first, second]:
        (project / "held.py").write_text(held_script, encoding = "utf-8")
    provider, capacity = Provider(), CapacityProvider()
    processes, trace = [], []
    report = {
        "status": "running",
        "evidence": "deterministic loopback providers; real native processes and production Wasm",
        "revision": subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd = Path(__file__).resolve().parents[3], text = True
        ).strip(),
        "binary": str(binary),
        "binary_sha256": digest(binary),
        "package": str(package),
        "artifacts": {
            name: digest(package / name) for name in ["mimir-plugin.toml", "plugin.wasm"]
        },
        "timeout_seconds": TIMEOUT,
        "shutdown_timeout_seconds": 30,
        "install_timeout_seconds": args.install_timeout,
        "checks": [],
        "conversations": {},
        "requests": {},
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
        json.dumps({"defaultProvider": "concurrency-test", "defaultModel": "offline"}),
        encoding = "utf-8",
    )
    (agent / "models.json").write_text(
        json.dumps(
            {
                "providers": {
                    name: {
                        "name": name,
                        "baseUrl": url,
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
                    for name, url in [
                        ("concurrency-test", provider.url),
                        ("capacity-test", capacity.url),
                    ]
                }
            }
        ),
        encoding = "utf-8",
    )
    (agent / "trust.json").write_text(json.dumps({str(first.parent): False}), encoding = "utf-8")
    policy = {name: (agent / name).read_bytes() for name in ["settings.json", "trust.json"]}

    def launch(label):
        frontend = Consumer(binary, env, home, out, label, trace)
        processes.append(frontend)
        return frontend

    def checked(label):
        report["checks"].append(label)

    def prompt(
        frontend,
        conversation,
        key,
        confirmed = False,
        error = None,
    ):
        return frontend.call(
            "prompt",
            {
                "conversation_id": conversation,
                "submission_key": key,
                "text": "Run the isolated workload " + key,
                "overlap_confirmed": confirmed,
            },
            error = error,
        )

    try:
        install = subprocess.run(
            [str(binary), "plugin", "install", str(package)],
            cwd = home,
            env = env,
            capture_output = True,
            timeout = args.install_timeout,
        )
        (out / "install.stdout.log").write_bytes(install.stdout)
        (out / "install.stderr.log").write_bytes(install.stderr)
        assert install.returncode == 0, install.stderr.decode(errors = "replace")
        owner, contender = launch("owner"), launch("contender")
        a_state = owner.call("create", {"cwd": str(first)})
        b_state = owner.call("create", {"cwd": str(second)})
        c_state = owner.call("create", {"cwd": str(alias)})
        a, b, c = [state["info"]["id"] for state in [a_state, b_state, c_state]]
        assert len({a, b, c}) == 3
        assert c_state["info"]["cwd"] == a_state["info"]["cwd"] == str(first.resolve())
        report["conversations"].update(first = a, second = b, alias = c)
        for conversation in [a, b, c]:
            owner.call("view", {"conversation_id": conversation})
        empty = {"cwd": str(first.resolve()), "conversations": []}
        assert owner.call("overlap", {"conversation_id": c}) == empty
        owner.call("overlap", {"conversation_id": "unopened"}, error = "not_found")
        checked(
            "distinct native identities; aliases canonicalize; idle owners do not warn; preflight never opens"
        )

        ra = prompt(owner, a, "first-tool")["request_id"]
        first_tool = tool(provider, provider.request(), first, "first-shell")
        rb = prompt(owner, b, "second-tool")["request_id"]
        second_tool = tool(provider, provider.request(), second, "second-shell")
        assert process_identity(first_tool["pid"]) == first_tool["start_ticks"]
        assert process_identity(second_tool["pid"]) == second_tool["start_ticks"]
        report["tool_processes"] = [first_tool, second_tool]
        report["owner_pid"] = owner.process.pid
        report["requests"].update(first = ra, second = rb)
        assert owner.call("state", {"conversation_id": a})["active_request"] == ra
        assert owner.call("state", {"conversation_id": b})["active_request"] == rb
        checked(
            "two independent native shell tools alive concurrently under one supervised owner process"
        )
        expected = {"cwd": str(first.resolve()), "conversations": [{"id": a}]}
        assert owner.call("overlap", {"conversation_id": c}) == expected
        before = len(provider.calls)
        refusal = prompt(owner, c, "alias-work", error = "overlap_required")
        assert refusal["overlap"] == expected
        assert owner.call("state", {"conversation_id": c})["requests"] == []
        provider.unchanged(before)
        checked(
            "fresh prompt guard closes empty-preflight race; warning refusal admits no native request/inference"
        )
        rc = prompt(owner, c, "alias-work", confirmed = True)["request_id"]
        held = provider.request()
        report["requests"]["alias"] = rc
        before = len(provider.calls)
        assert prompt(owner, c, "alias-work")["request_id"] == rc
        busy = prompt(owner, c, "native-capacity", confirmed = True, error = "busy")
        assert (
            "Wait" in busy["message"]
            and "another process" not in busy["message"]
            and "overlap" not in busy
        )
        assert all(
            request["submission_key"] != "native-capacity"
            for request in owner.call("state", {"conversation_id": c})["requests"]
        )
        provider.unchanged(before)
        checked(
            "confirmation permits overlap; accepted key deduplicates despite overlap; native Start capacity refusal stays actionable"
        )
        lease = contender.call("open", {"conversation_id": a}, error = "busy")
        assert "another process" in lease["message"] and "overlap" not in lease
        checked("cross-process native execution lease refuses without force-open/fork/steal")
        provider.complete(held, "Alias work completed.")
        owner.completed(rc)
        assert prompt(owner, c, "alias-work")["request_id"] == rc
        checked(
            "terminal saved key still deduplicates while another canonical-folder conversation is busy"
        )

        cancel = owner.call("cancel", {"conversation_id": a, "request_id": ra})
        assert cancel["cancel_requested"]
        completed = owner.completed(ra)
        report["cancel_completion"] = completed
        wait(
            lambda: process_identity(first_tool["pid"]) != first_tool["start_ticks"],
            "cancelled tool was not reaped",
        )
        assert not (first / "finished").exists()
        assert process_identity(second_tool["pid"]) == second_tool["start_ticks"]
        report["cancelled_tool_cleanup"] = {
            "pid": first_tool["pid"],
            "original_identity_absent": True,
            "independent_pid": second_tool["pid"],
            "independent_identity_alive": True,
        }
        assert owner.call("state", {"conversation_id": b})["active_request"] == rb
        assert owner.call("overlap", {"conversation_id": c}) == empty
        checked(
            "exact cancellation awaits native completion/reaped tool; independent tool remains alive; settled owner no longer warns"
        )

        def follow_up(delivery, text):
            params = {
                "conversation_id": b,
                "submission_key": text,
                "text": text,
                "delivery": delivery,
            }
            receipt = owner.call("prompt", params)
            assert owner.call("prompt", params) == receipt
            return receipt["request_id"]

        steer_text, queue_text = "Include the tool output", "Summarize the second workload"
        steer = follow_up("steer", steer_text)
        queued = follow_up("queue", queue_text)
        withdrawn = follow_up("queue", "Discard this pending input")
        assert owner.call("withdraw", {"conversation_id": b, "request_id": withdrawn}) == {
            "withdrawn": True
        }
        assert owner.call("withdraw", {"conversation_id": b, "request_id": rb}) == {
            "withdrawn": False
        }
        state = owner.call("state", {"conversation_id": b})
        previews = {
            r["id"]: r["pending_follow_up"] for r in state["requests"] if r.get("pending_follow_up")
        }
        assert previews == {
            steer: {"delivery": "steer", "preview": steer_text},
            queued: {"delivery": "queue", "preview": queue_text},
        }, previews
        (second / "release").write_text("finish independently\n", encoding = "utf-8")
        resumed = provider.request()
        messages = json.dumps(provider.calls[-1]["body"]["messages"])
        assert steer_text in messages and queue_text not in messages
        provider.complete(resumed, "Independent tool completed.")
        owner.completed(rb)
        successor = provider.request()
        assert queue_text in json.dumps(provider.calls[-1]["body"]["messages"])
        assert owner.call("withdraw", {"conversation_id": b, "request_id": queued}) == {
            "withdrawn": False
        }
        provider.complete(successor, "Summary complete.")
        owner.completed(queued)
        checked(
            "rich prompt delivery reuses durable keys; steering reaches the tool boundary, queue runs next, withdrawal never stops active work"
        )
        wait(
            lambda: process_identity(second_tool["pid"]) != second_tool["start_ticks"],
            "independent tool was not reaped",
        )
        assert (second / "finished").exists()
        report["independent_tool_cleanup"] = {
            "pid": second_tool["pid"],
            "original_identity_absent": True,
            "completed_file": str(second / "finished"),
        }
        checked("independent tool finishes successfully after other conversation cancellation")

        d_state = owner.call(
            "create",
            {
                "cwd": str(limited),
                "configuration": {"provider": "capacity-test", "model": "offline"},
            },
        )
        d = d_state["info"]["id"]
        report["conversations"]["provider_capacity"] = d
        owner.call("view", {"conversation_id": d})
        rd = prompt(owner, d, "provider-capacity")["request_id"]
        report["requests"]["provider_capacity"] = rd
        failure = owner.event(
            lambda frame: frame.get("event", {}).get("type") == "completed"
            and frame["event"]["request_id"] == rd
        )
        assert capacity.calls and failure["event"]["failed"] and failure["event"]["error"], failure
        assert "diagnostics" in failure["event"]["error"]
        assert owner.call("state", {"conversation_id": d})["requests"][-1]["status"] == "failed"
        report["provider_refusal_completion"] = failure
        checked(
            "actual HTTP 429 provider capacity failure preserved as failed native completion with diagnostics action"
        )

        for conversation in [a, b, c, d]:
            assert owner.call("close", {"conversation_id": conversation}) == {"closed": True}
            reopened = contender.call("open", {"conversation_id": conversation})
            assert reopened["info"]["id"] == conversation
            assert contender.call("close", {"conversation_id": conversation}) == {"closed": True}
        owner.finish()
        contender.finish()
        restarted = launch("restarted-owner")
        restarted.call("open", {"conversation_id": a})
        restarted.call("open", {"conversation_id": c})
        restarted.call("view", {"conversation_id": a})
        restart_request = prompt(restarted, a, "reopened-work")["request_id"]
        report["requests"]["reopened"] = restart_request
        held = provider.request()
        before = len(provider.calls)
        assert restarted.call("overlap", {"conversation_id": c}) == expected
        assert prompt(restarted, c, "alias-work")["request_id"] == rc
        restarted.call("ping")
        provider.unchanged(before)
        provider.complete(held, "Reopened work completed.")
        restarted.completed(restart_request)
        for conversation in [a, c]:
            restarted.call("close", {"conversation_id": conversation})
        hosted = [restarted.call("create", {"cwd": str(first)})["info"]["id"] for _ in range(32)]
        restarted.call("create", {"cwd": str(first)}, error = "limit")
        restarted.call("open", {"conversation_id": a}, error = "limit")
        assert restarted.call("open", {"conversation_id": hosted[0]})["info"]["id"] == hosted[0]
        restarted.call("close", {"conversation_id": hosted.pop()})
        assert restarted.call("open", {"conversation_id": a})["info"]["id"] == a
        restarted.finish()
        checked(
            "reopening a hosted conversation at capacity reuses its slot; closing one admits another"
        )
        checked(
            "awaited per-owner close transfers exact original leases; saved key deduplicates after fresh process restart despite overlap; all frontend processes exit cleanly"
        )
        assert all((agent / name).read_bytes() == data for name, data in policy.items())
        checked("isolated saved settings/trust policy unchanged")
        report["status"] = "passed"
    except BaseException as error:
        report["status"] = "failed"
        report["error"] = f"{type(error).__name__}: {error}"
        raise
    finally:
        for frontend in processes:
            frontend.cleanup()
        provider.close()
        capacity.close()
        report["process_exits"] = {
            frontend.label: frontend.process.poll() for frontend in processes
        }
        report["provider_requests"] = len(provider.calls)
        report["capacity_provider_requests"] = len(capacity.calls)
        (out / "stdio.json").write_text(json.dumps(trace, indent = 2) + "\n", encoding = "utf-8")
        (out / "report.json").write_text(json.dumps(report, indent = 2) + "\n", encoding = "utf-8")
        print(json.dumps({"report": str(out / "report.json"), "status": report["status"]}))


if __name__ == "__main__":
    main()

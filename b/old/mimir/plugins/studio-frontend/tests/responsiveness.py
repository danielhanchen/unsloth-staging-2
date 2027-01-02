#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0
# Modified for Studio on 2026-12-23. The copyright above covers Unsloth's contributions only.

"""Check exact-request Stop while an isolated native journal read is gated."""

from __future__ import annotations

import argparse
import fcntl
import hashlib
import json
import os
from pathlib import Path
import struct
import subprocess
import time
import uuid

import smoke
from reconnect import Consumer, Provider


class Client(Consumer):
    def send(
        self,
        method,
        params = None,
    ):
        self.sequence += 1
        request = {"id": self.sequence, "method": method, "params": params or {}}
        self.trace.append({"process": self.label, "request": request})
        body = json.dumps(request, separators = (",", ":")).encode()
        self.process.stdin.write(struct.pack(">I", len(body)) + body)
        self.process.stdin.flush()
        return self.sequence

    def receive(self, identifier):
        if identifier in self.responses:
            return self.responses.pop(identifier)
        while True:
            response = self.frame()
            self.trace.append({"process": self.label, "response": response})
            if "subscription" in response:
                self.observe(response)
            elif response["id"] == identifier:
                return response
            else:
                assert response["id"] not in self.responses, response
                self.responses[response["id"]] = response


def main():
    parser = argparse.ArgumentParser(description = __doc__)
    parser.add_argument("--mimir", type = Path, required = True)
    parser.add_argument("--package", type = Path, required = True)
    parser.add_argument("--out", type = Path, required = True)
    parser.add_argument("--control-deadline", type = float, default = 10)
    args = parser.parse_args()
    binary, package = args.mimir.resolve(), args.package.resolve()
    out = args.out.resolve() / ("responsiveness-" + uuid.uuid4().hex[:12])
    out.mkdir(parents = True)
    agent, home, project = [out / name for name in ["agent", "home", "project"]]
    for path in [agent, home, project]:
        path.mkdir()
    provider = Provider()
    (agent / "settings.json").write_text(
        json.dumps(
            {
                "defaultProjectTrust": "always",
                "defaultProvider": "responsive",
                "defaultModel": "offline",
            }
        ),
        encoding = "utf-8",
    )
    (agent / "models.json").write_text(
        json.dumps(
            {
                "providers": {
                    "responsive": {
                        "name": "Credential-free gated fixture",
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
    env = {
        "HOME": str(home),
        "PATH": os.environ.get("PATH", ""),
        "MIMIR_CODING_AGENT_DIR": str(agent),
        "MIMIR_DISABLE_MODELS_FETCH": "1",
        "MIMIR_MODELS_PATH": str(agent / "cache/models.dev.catalog.json"),
        "TERM": "xterm-256color",
        "NO_COLOR": "1",
        "RAYON_NUM_THREADS": "4",
    }
    trace, results = [], []
    report = {
        "workload_id": out.name,
        "binary": str(binary),
        "package": str(package),
        "hashes": {
            str(path): hashlib.sha256(path.read_bytes()).hexdigest()
            for path in [binary, package / "plugin.wasm"]
        },
        "checks": results,
        "status": "running",
    }
    client = None
    gate = None
    try:
        install = subprocess.run(
            [str(binary), "plugin", "install", str(package)],
            cwd = project,
            env = env,
            capture_output = True,
            timeout = 600,
        )
        (out / "install.stderr.log").write_bytes(install.stderr)
        assert install.returncode == 0, install.returncode
        client = Client(binary, env, project, out, "owner", trace)
        assert client.call("ping")["protocol"] == 1
        saved = client.call("create", {"cwd": str(project)})["info"]["id"]
        live = client.call("create", {"cwd": str(project)})["info"]["id"]
        client.call("close", {"conversation_id": saved})
        client.call("view", {"conversation_id": live})
        saved_path = next((agent / "sessions").glob(f"*/{saved}.jsonl"))
        request = client.call(
            "prompt",
            {"conversation_id": live, "submission_key": "held-open", "text": "Wait for Stop."},
        )["request_id"]
        held = provider.request()
        gate = saved_path.with_suffix(".jsonl.lock").open("r+b")
        fcntl.flock(gate, fcntl.LOCK_EX)
        blocked = client.send("open", {"conversation_id": saved})
        cancel = client.send("cancel", {"conversation_id": live, "request_id": request})
        ping = client.send("ping")
        previous = smoke.TIMEOUT
        smoke.TIMEOUT = args.control_deadline
        started = time.monotonic()
        try:
            response = client.receive(cancel)
            assert response["result"]["cancel_requested"] is True, response
            assert blocked not in client.responses, "gated open unexpectedly completed"
            assert client.receive(ping)["result"]["protocol"] == 1
            assert client.completed(request)["event"]["stop_reason"] == "cancelled"
            held.put(None)
            results.append(
                {
                    "check": "stop_and_ping_while_open_blocked",
                    "success": True,
                    "blocked_request": blocked,
                    "cancel_request": cancel,
                    "elapsed_ms": (time.monotonic() - started) * 1000,
                }
            )
        except Exception as error:
            results.append(
                {
                    "check": "stop_and_ping_while_open_blocked",
                    "success": False,
                    "blocked_request": blocked,
                    "cancel_request": cancel,
                    "error": str(error),
                }
            )
        finally:
            smoke.TIMEOUT = previous
            fcntl.flock(gate, fcntl.LOCK_UN)
            gate.close()
            gate = None
        assert client.receive(blocked)["result"]["info"]["id"] == saved
        if not results[-1]["success"]:
            client.receive(cancel)
            client.receive(ping)
            client.completed(request)
            held.put(None)
        client.call("view", {"conversation_id": saved})
        for method in ["state", "read_entries", "view", "overlap", "prompt"]:
            request = client.call(
                "prompt",
                {
                    "conversation_id": live,
                    "submission_key": "held-" + method,
                    "text": "Wait for Stop.",
                },
            )["request_id"]
            held = provider.request()
            gate = saved_path.with_suffix(".jsonl.lock").open("r+b")
            fcntl.flock(gate, fcntl.LOCK_EX)
            params = {"conversation_id": saved}
            if method == "read_entries":
                params["cut"] = {"journal": "root", "leaf": None}
            if method == "prompt":
                params.update(
                    submission_key = "blocked-admission",
                    text = "Wait for Stop.",
                    overlap_confirmed = True,
                )
            blocked = client.send(method, params)
            control = client.send("cancel", {"conversation_id": live, "request_id": request})
            previous = smoke.TIMEOUT
            smoke.TIMEOUT = args.control_deadline
            try:
                response = client.receive(control)
                assert response["result"]["cancel_requested"] is True, response
                assert blocked not in client.responses
                assert client.completed(request)["event"]["stop_reason"] == "cancelled"
                held.put(None)
                results.append(
                    {
                        "check": f"stop_while_{method}_blocked",
                        "success": True,
                        "blocked_request": blocked,
                        "cancel_request": control,
                    }
                )
            except Exception as error:
                results.append(
                    {
                        "check": f"stop_while_{method}_blocked",
                        "success": False,
                        "blocked_request": blocked,
                        "cancel_request": control,
                        "error": str(error),
                    }
                )
            finally:
                smoke.TIMEOUT = previous
                fcntl.flock(gate, fcntl.LOCK_UN)
                gate.close()
                gate = None
            response = client.receive(blocked)
            assert "error" not in response, response
            if method == "view":
                client.call("close_view", {"subscription": response["result"]["subscription"]})
            if method == "prompt":
                pending_request = response["result"]["request_id"]
                pending_provider = provider.request()
                provider.complete(pending_provider, "Done")
                client.completed(pending_request)
            if not results[-1]["success"]:
                client.receive(control)
                client.completed(request)
                held.put(None)
        peer = client.call("create", {"cwd": str(project)})["info"]["id"]
        gate = saved_path.with_suffix(".jsonl.lock").open("r+b")
        fcntl.flock(gate, fcntl.LOCK_EX)
        blocked = client.send(
            "prompt",
            {
                "conversation_id": saved,
                "submission_key": "peer-close",
                "text": "Continue after unrelated close.",
            },
        )
        try:
            client.call("close", {"conversation_id": peer})
            assert client.call("ping")["protocol"] == 1
        finally:
            fcntl.flock(gate, fcntl.LOCK_UN)
            gate.close()
            gate = None
        receipt = client.receive(blocked)
        assert "error" not in receipt, receipt
        pending_provider = provider.request()
        provider.complete(pending_provider, "Done")
        client.completed(receipt["result"]["request_id"])
        results.append({"check": "prompt_survives_confirmed_peer_close", "success": True})
        assert len(provider.calls) == 8, provider.calls
        client.finish()
        report["exit_code"] = client.process.returncode
        report["status"] = "passed" if all(item["success"] for item in results) else "failed"
    except Exception as error:
        report["status"] = "failed"
        report["error"] = str(error)
        raise
    finally:
        if gate:
            fcntl.flock(gate, fcntl.LOCK_UN)
            gate.close()
        if client:
            client.cleanup()
            report["pid"] = client.process.pid
            report["exit_code"] = client.process.returncode
            report["process_absent"] = not Path(f"/proc/{client.process.pid}").exists()
        provider.close()
        report["provider_request_count"] = len(provider.calls)
        report["evidence_kind"] = (
            "real native requests with a credential-free loopback provider and independently gated journal reads"
        )
        (out / "stdio.json").write_text(json.dumps(trace, indent = 2) + "\n", encoding = "utf-8")
        (out / "report.json").write_text(json.dumps(report, indent = 2) + "\n", encoding = "utf-8")
        print(json.dumps(report, indent = 2))
    assert report["status"] == "passed", str(out / "report.json")


if __name__ == "__main__":
    main()

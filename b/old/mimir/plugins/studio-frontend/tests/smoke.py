#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0
# Modified for Studio on 2026-12-23. The copyright above covers Unsloth's contributions only.

"""Real production-plugin stdio test. No accepted prompts, inference or shared config."""

from __future__ import annotations

import argparse
import base64
import hashlib
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import os
from pathlib import Path
import selectors
import struct
import subprocess
import threading
import time
import uuid
import zlib

MAX_FRAME = 32 * 1024 * 1024
TIMEOUT = 60


def safe_trace(value):
    """Editor bodies must never enter test transport or diagnostic logs."""
    if isinstance(value, dict):
        if value.get("method") == "sync_providers":
            return {"id": value["id"], "method": "sync_providers"}
        return {
            key: "<editor JSON redacted>" if key == "json" else safe_trace(item)
            for key, item in value.items()
        }
    if isinstance(value, list):
        return [safe_trace(item) for item in value]
    return value


class Frontend:
    def __init__(self, binary: Path, env: dict, cwd: Path, out: Path, label: str, trace: list):
        self.stderr = (out / f"{label}.stderr.log").open("wb")
        self.process = subprocess.Popen(
            [str(binary), "plugin", "run", "studio.frontend"],
            cwd = cwd,
            env = env,
            stdin = subprocess.PIPE,
            stdout = subprocess.PIPE,
            stderr = self.stderr,
        )
        self.sequence = 0
        self.trace = trace
        self.label = label
        self.events = []
        self.fragments = {}
        self.responses = {}
        trace.append({"process": label, "pid": self.process.pid, "operation": "launch"})

    def exact(self, size: int) -> bytes:
        result = bytearray()
        deadline = time.monotonic() + TIMEOUT
        selector = selectors.DefaultSelector()
        selector.register(self.process.stdout, selectors.EVENT_READ)
        try:
            while len(result) < size:
                if not selector.select(max(0, deadline - time.monotonic())):
                    raise TimeoutError(f"{self.label}: framed read timed out")
                chunk = os.read(self.process.stdout.fileno(), size - len(result))
                if not chunk:
                    raise RuntimeError(
                        f"{self.label}: unexpected stdout EOF (exit={self.process.poll()})"
                    )
                result.extend(chunk)
        finally:
            selector.close()
        return bytes(result)

    def frame(self) -> dict:
        size = struct.unpack(">I", self.exact(4))[0]
        assert 0 < size <= MAX_FRAME
        return json.loads(self.exact(size))

    def observe(self, frame: dict):
        event = frame.get("event", {})
        if event.get("type") == "fragment":
            key = (frame["subscription"], frame["position"])
            parts = self.fragments.setdefault(key, [])
            assert event["part"] == len(parts), frame
            parts.append(event["data"])
            if not event["last"]:
                return
            frame = {**frame, "event": json.loads("".join(self.fragments.pop(key)))}
        self.events.append(frame)

    def call(
        self,
        method: str,
        params: dict | None = None,
        error: str | None = None,
        split: bool = False,
    ):
        self.sequence += 1
        request = {"id": self.sequence, "method": method, "params": params or {}}
        body = json.dumps(request, separators = (",", ":")).encode()
        frame = struct.pack(">I", len(body)) + body
        if split:
            self.process.stdin.write(frame[:2])
            self.process.stdin.flush()
            time.sleep(0.02)
            self.process.stdin.write(frame[2:])
        else:
            self.process.stdin.write(frame)
        self.process.stdin.flush()
        while True:
            response = self.frame()
            self.trace.append({"process": self.label, "response": safe_trace(response)})
            if "subscription" in response:
                self.observe(response)
                continue
            if response["id"] != self.sequence:
                # A retained native invocation can finish after later replies, so correlate by ID.
                assert (
                    0 < response["id"] < self.sequence and response["id"] not in self.responses
                ), response
                self.responses[response["id"]] = response
                continue
            self.trace.append({"process": self.label, "request": safe_trace(request)})
            if error:
                assert response["error"]["code"] == error, response
                return response["error"]
            assert "error" not in response, response
            return response["result"]

    def burst(self, commands: list[tuple[str, dict]]) -> list:
        requests = []
        for method, params in commands:
            self.sequence += 1
            request = {"id": self.sequence, "method": method, "params": params}
            self.trace.append({"process": self.label, "request": safe_trace(request)})
            body = json.dumps(request, separators = (",", ":")).encode()
            requests.append((request["id"], struct.pack(">I", len(body)) + body))
        payload = b"".join(frame for _, frame in requests)
        # Split both length headers and JSON bodies.
        for start in range(0, len(payload), 7):
            self.process.stdin.write(payload[start : start + 7])
            self.process.stdin.flush()
        expected = {identifier for identifier, _ in requests}
        results = {}
        while len(results) < len(expected):
            response = self.frame()
            self.trace.append({"process": self.label, "response": safe_trace(response)})
            if "subscription" in response:
                self.observe(response)
                continue
            identifier = response.get("id")
            assert identifier in expected and identifier not in results, response
            assert "error" not in response, response
            results[identifier] = response["result"]
        return [results[identifier] for identifier, _ in requests]

    def finish(
        self,
        success: bool = True,
        close_input: bool = True,
    ):
        if close_input and self.process.stdin and not self.process.stdin.closed:
            self.process.stdin.close()
        code = self.process.wait(timeout = 30)
        self.stderr.close()
        self.trace.append({"process": self.label, "operation": "exit", "code": code})
        assert (code == 0) == success, (self.label, code)
        return code

    def cleanup(self):
        if self.process.poll() is None:
            if self.process.stdin and not self.process.stdin.closed:
                self.process.stdin.close()
            try:
                self.process.wait(timeout = 30)
            except subprocess.TimeoutExpired:
                self.process.terminate()
                try:
                    self.process.wait(timeout = 10)
                except subprocess.TimeoutExpired:
                    self.process.kill()
                    self.process.wait(timeout = 10)
        if not self.stderr.closed:
            self.stderr.close()


def check_studio_connections(owner, cwd, conversation, port):
    assert owner.call("connection_formats") == ["chat_completions", "responses"]
    model = {"id": "lab/shared", "name": "Shared model", "supports_vision": True}

    def connection(key, name):
        return {
            "id": "studio-connection-" + key,
            "name": name,
            "base_url": f"http://127.0.0.1:{port}/api/coding/connections/{key}/v1",
            "token": "fixture-proxy-only",
            "models": [model],
        }

    first, second = connection("first", "First lab"), connection("second", "Second lab")
    second.update(api_format = "responses", models = [{**model, "reasoning_efforts": ["none", "high"]}])
    snapshot = {"providers": [first, second]}
    assert owner.call("sync_providers", snapshot) == {}
    assert owner.call("sync_providers", snapshot) == {}
    choices = owner.call("catalog", {"cwd": str(cwd)})
    projected = {row["id"]: row for row in choices}
    for item in snapshot["providers"]:
        assert projected[item["id"]]["name"] == item["name"]
        assert projected[item["id"]]["models"][0]["id"] == model["id"]
    assert projected[second["id"]]["models"][0]["reasoning"] == {"levels": ["off", "high"]}
    assert "fixture-proxy-only" not in json.dumps(choices)
    first["name"] = "Renamed lab"
    second["models"] = [{**model, "id": "lab/new"}]
    owner.call("sync_providers", snapshot)
    live = {row["id"]: row for row in owner.call("models", {"conversation_id": conversation})}
    assert live[first["id"]]["name"] == "Renamed lab"
    assert live[second["id"]]["models"][0]["id"] == "lab/new"
    assert (
        owner.call(
            "configure",
            {
                "conversation_id": conversation,
                "configuration": {"provider": second["id"], "model": "lab/new"},
            },
        )["model"]
        == "lab/new"
    )
    owner.call("sync_providers", {"providers": []})
    assert second["id"] not in {
        row["id"] for row in owner.call("models", {"conversation_id": conversation})
    }
    owner.call(
        "configure",
        {
            "conversation_id": conversation,
            "configuration": {"provider": second["id"], "model": "lab/new"},
        },
        error = "invalid",
    )


def main() -> None:
    parser = argparse.ArgumentParser(description = __doc__)
    parser.add_argument("--mimir", type = Path, required = True)
    parser.add_argument("--package", type = Path, required = True)
    parser.add_argument("--out", type = Path, required = True)
    parser.add_argument(
        "--install-timeout",
        type = int,
        default = TIMEOUT,
        help = "Cold component compilation setup deadline; protocol deadlines remain unchanged.",
    )
    args = parser.parse_args()
    if not 1 <= args.install_timeout <= 600:
        parser.error("--install-timeout must be between 1 and 600 seconds")
    binary, package = args.mimir.resolve(), args.package.resolve()
    workload = "studio-plugin-" + uuid.uuid4().hex[:12]
    out = args.out.resolve() / workload
    out.mkdir(parents = True)
    sandbox = out / "sandbox"
    home, agent = sandbox / "home", sandbox / "agent"
    first, second = sandbox / "projects/first", sandbox / "projects/second"
    for path in [home, agent, first, second]:
        path.mkdir(parents = True)
    trace, processes, requests = [], [], []
    report = {
        "workload_id": workload,
        "binary": str(binary),
        "package": str(package),
        "artifacts": {
            name: hashlib.sha256((package / name).read_bytes()).hexdigest()
            for name in ["mimir-plugin.toml", "plugin.wasm"]
        },
        "timeout_seconds": TIMEOUT,
        "install_timeout_seconds": args.install_timeout,
        "shutdown_timeout_seconds": 30,
        "trace": str(out / "stdio.json"),
        "checks": [],
        "status": "running",
    }

    class NoInference(BaseHTTPRequestHandler):
        def do_POST(self):
            requests.append(self.path)
            self.send_response(500)
            self.end_headers()

        def do_GET(self):
            requests.append(self.path)
            self.send_response(500)
            self.end_headers()

        def log_message(self, *unused):
            pass

    server = ThreadingHTTPServer(("127.0.0.1", 0), NoInference)
    thread = threading.Thread(target = server.serve_forever, daemon = True)
    thread.start()
    env = {
        "HOME": str(home),
        "PATH": os.environ.get("PATH", ""),
        "MIMIR_CODING_AGENT_DIR": str(agent),
        "MIMIR_DISABLE_MODELS_FETCH": "1",
        "MIMIR_MODELS_PATH": str(agent / "cache/models.dev.catalog.json"),
        "TERM": "xterm-256color",
        "NO_COLOR": "1",
    }
    # No credentials are installed; any provider or catalog HTTP traffic fails the final check.
    (agent / "settings.json").write_text(
        json.dumps(
            {
                "defaultProvider": "studio-offline",
                "defaultModel": "global-model",
                "defaultProjectTrust": "always",
                "model": {"thinkingEffort": "high"},
            }
        ),
        encoding = "utf-8",
    )
    (agent / "models.json").write_text(
        json.dumps(
            {
                "providers": {
                    "studio-offline": {
                        "name": "Offline metadata only",
                        "baseUrl": f"http://127.0.0.1:{server.server_port}",
                        "api": "openai-chat-completions",
                        "auth": "none",
                        "models": {
                            name: {
                                "name": name,
                                "limit": {"context": 128000},
                                "input": ["text"],
                                "reasoning": True,
                                "thinkingLevelMap": {"high": "high", "low": "low"},
                            }
                            for name in ["global-model", "project-model"]
                        },
                    }
                }
            }
        ),
        encoding = "utf-8",
    )
    (first / ".mimir").mkdir()
    (first / ".mimir/settings.json").write_text(
        json.dumps(
            {
                "defaultModel": "project-model",
                "model": {"thinkingEffort": "low"},
                "hiddenModels": {"studio-offline": ["global-model"]},
                "skills": {"studio-disabled": {"enabled": False}},
            }
        ),
        encoding = "utf-8",
    )
    for project, name in [
        (first, "studio-enabled"),
        (first, "studio-disabled"),
        (second, "studio-second"),
    ]:
        skill = project / ".agents/skills" / name
        skill.mkdir(parents = True)
        (skill / "SKILL.md").write_text(
            f"---\nname: {name}\ndescription: native fixture\n---\nPRIVATE_SKILL_BODY",
            encoding = "utf-8",
        )
    trust_file = agent / "trust.json"
    # Both siblings have local settings and skills. Only the first has an
    # explicit grant. The other inherits denial even with global trust Always.
    (second / ".mimir").mkdir()
    (second / ".mimir/settings.json").write_bytes((first / ".mimir/settings.json").read_bytes())
    trust_bytes = json.dumps({str(first.parent): False, str(first): True}).encode()
    trust_file.write_bytes(trust_bytes)
    before_settings = (agent / "settings.json").read_bytes()

    def launch(label: str, environment = env) -> Frontend:
        frontend = Frontend(binary, environment, first, out, label, trace)
        processes.append(frontend)
        return frontend

    def checked(label: str):
        report["checks"].append(label)

    try:
        install = subprocess.run(
            [str(binary), "plugin", "install", str(package)],
            cwd = first,
            env = env,
            capture_output = True,
            timeout = args.install_timeout,
        )
        (out / "install.stdout.log").write_bytes(install.stdout)
        (out / "install.stderr.log").write_bytes(install.stderr)
        assert install.returncode == 0, install.stderr.decode(errors = "replace")
        checked("isolated product package installation")
        owner = launch("owner")
        assert owner.call("ping", split = True) == {"plugin": "studio.frontend", "protocol": 1}
        owner.call("prompt", {"input": "must not execute"}, error = "invalid")
        owner.call("catalog", {"cwd": str(first), "credential": "not-accepted"}, error = "invalid")
        owner.call("view", {"conversation_id": "not-open"}, error = "not_found")
        owner.call("skills", {"conversation_id": "not-open"}, error = "not_found")
        owner.call("skills", {"conversation_id": "not-open", "load_body": True}, error = "invalid")
        owner.call("catalog", {"cwd": str(first / "absent")}, error = "not_found")
        file = first / "file.txt"
        file.write_text("preserve me", encoding = "utf-8")
        owner.call("create", {"cwd": str(file)}, error = "invalid")
        denied = first / "os-denied"
        denied.mkdir(mode = 0o700)
        denied.chmod(0)
        try:
            owner.call("catalog", {"cwd": str(denied)}, error = "denied")
            owner.call("create", {"cwd": str(denied)}, error = "denied")
        finally:
            denied.chmod(0o700)
        checked(
            "split framing, execution/credential rejection, unopened view refusal and native missing/file/OS-denied directories"
        )
        catalog = owner.call("catalog", {"cwd": str(first)})
        provider = next(provider for provider in catalog if provider["id"] == "studio-offline")
        assert [model["id"] for model in provider["models"]] == ["project-model"], catalog
        assert provider["models"][0]["api_model"] == "project-model"
        assert provider["models"][0]["default_reasoning"] == "low"
        assert provider["models"][0]["reasoning"] == {"levels": ["low", "high"]}
        denied_catalog = owner.call("catalog", {"cwd": str(second)})
        global_provider = next(p for p in denied_catalog if p["id"] == "studio-offline")
        assert {model["id"] for model in global_provider["models"]} == {
            "global-model",
            "project-model",
        }
        state1 = owner.call("create", {"cwd": str(first / ".." / "first")})
        state2 = owner.call("create", {"cwd": str(second)})
        id1, id2 = state1["info"]["id"], state2["info"]["id"]
        assert id1 != id2
        assert state1["info"]["cwd"] == str(first.resolve())
        assert state1["configuration"] == {
            "provider": "studio-offline",
            "model": "project-model",
            "reasoning": "low",
            "preserve_thinking": None,
            "mode": "build",
        }
        assert state2["configuration"]["model"] == "global-model"
        assert state1["running_configuration"] is None and state2["running_configuration"] is None

        def configure(change, error = None):
            return owner.call(
                "configure", {"conversation_id": id2, "configuration": change}, error = error
            )

        check_studio_connections(owner, first, id2, server.server_port)
        configure({"provider": "studio-offline", "model": "global-model"})
        checked(
            "Studio connections share model IDs, rename, replace and withdraw from an open session"
        )
        selected = configure({"reasoning": "low"})
        assert selected == {
            "provider": "studio-offline",
            "model": "global-model",
            "reasoning": "low",
            "preserve_thinking": None,
            "mode": "build",
        }
        assert configure({"model": "global-model"})["reasoning"] == "low"
        assert configure({"model": "project-model"})["reasoning"] == "high"
        assert configure({"model": "global-model"})["reasoning"] == "high"
        configure({"reasoning": "max"}, error = "invalid")
        configure({"model": "missing"}, error = "invalid")
        owner.call(
            "configure", {"conversation_id": "not-open", "configuration": {}}, error = "not_found"
        )
        owner.call(
            "configure",
            {"conversation_id": id2, "configuration": {"api_key": "not-accepted"}},
            error = "invalid",
        )
        configured = owner.call("state", {"conversation_id": id2})
        assert configured["configuration"] == state2["configuration"]
        assert configured["running_configuration"] is None
        checked(
            "native configuration response, default reset, same identity retention and invalid/error isolation without inference"
        )
        checked(
            "catalog and create honor the saved folder grant and inherited denial independently"
        )
        skills1 = owner.call("skills", {"conversation_id": id1})["skills"]
        skills2 = owner.call("skills", {"conversation_id": id2})["skills"]
        enabled = next(skill for skill in skills1 if skill["qualified_name"] == "studio-enabled")
        assert enabled["name"] == "studio-enabled"
        assert enabled["path"] == str(first / ".agents/skills/studio-enabled/SKILL.md")
        assert all(skill["name"] not in ["studio-disabled", "studio-second"] for skill in skills1)
        assert all(skill["name"] not in ["studio-enabled", "studio-second"] for skill in skills2)
        assert "PRIVATE_SKILL_BODY" not in json.dumps(skills1 + skills2)
        checked(
            "effective native project skill discovery, settings-disabled omission, exact disk identity, independent conversation scope and no body disclosure"
        )

        def png_chunk(kind, data):
            return (
                struct.pack(">I", len(data))
                + kind
                + data
                + struct.pack(">I", zlib.crc32(kind + data))
            )

        png = (
            b"\x89PNG\r\n\x1a\n"
            + png_chunk(b"IHDR", struct.pack(">IIBBBBB", 1, 1, 8, 2, 0, 0, 0))
            + png_chunk(b"IDAT", zlib.compress(b"\0\0\0\0"))
            + png_chunk(b"IEND", b"")
        )
        rich = {
            "conversation_id": id1,
            "submission_key": "must-not-admit",
            "text": "é @studio-enabled",
            "skill_mentions": [
                {"name": enabled["name"], "path": enabled["path"], "start": 3, "end": 18}
            ],
            "images": [{"mime_type": "image/png", "data": base64.b64encode(png).decode()}],
        }
        owner.call("prompt", rich, error = "image_unsupported")
        invalid = dict(
            rich, images = [{"mime_type": "image/jpeg", "data": base64.b64encode(png).decode()}]
        )
        owner.call("prompt", invalid, error = "invalid_image")
        invalid = dict(rich, images = [{"mime_type": "image/png", "data": "not base64"}])
        owner.call("prompt", invalid, error = "invalid_image")
        invalid = dict(rich, images = rich["images"] * 5)
        owner.call("prompt", invalid, error = "image_limit")
        invalid = dict(
            rich,
            skill_mentions = [
                {"name": enabled["name"], "path": enabled["path"], "start": 2, "end": 17}
            ],
        )
        owner.call("prompt", invalid, error = "invalid_skill")
        assert owner.call("state", {"conversation_id": id1})["requests"] == []
        checked(
            "actual native text-only image refusal, plugin corrupt/MIME/count/range rejection, zero durable accepted requests after failures"
        )
        page = owner.call("list", {"cwd": str(first)})
        assert any(item["id"] == id1 for item in page["sessions"])
        assert not any(item["id"] == id2 for item in page["sessions"])
        for identifier in [id1, id2]:
            start = owner.call("view", {"conversation_id": identifier})
            assert start["event"]["type"] == "start"
            assert start["event"]["state"]["info"]["id"] == identifier
            assert isinstance(start["position"], int)
        duplicate = owner.call("view", {"conversation_id": id1})
        owner.call("close_view", {"subscription": duplicate["subscription"]})
        assert owner.call("state", {"conversation_id": id1})["info"]["id"] == id1
        assert owner.call("open", {"conversation_id": id1})["info"]["id"] == id1
        checked(
            "native scoped listing, multiple atomic lifecycle starts, view close without owner close, compatible reopen"
        )
        commands = [("state", {"conversation_id": identifier}) for identifier in [id1, id2] * 16]
        burst = owner.burst(commands)
        assert [state["info"]["id"] for state in burst] == [id1, id2] * 16
        checked(
            "all 32 pipelined commands sent in flushed seven-byte fragments answered with exact identities while multiple native views remain active"
        )
        contender = launch("busy-contender")
        contender.call("open", {"conversation_id": id1}, error = "busy")
        contender.finish()
        owner.call("close", {"conversation_id": id1})
        owner.call("view", {"conversation_id": id1}, error = "not_found")
        assert owner.call("open", {"conversation_id": id1})["info"]["id"] == id1
        owner.finish()
        successor = launch("after-eof")
        for identifier in [id1, id2]:
            assert (
                successor.call("open", {"conversation_id": identifier})["info"]["id"] == identifier
            )
        assert enabled in successor.call("skills", {"conversation_id": id1})["skills"]
        assert all(
            skill["name"] != "studio-second"
            for skill in successor.call("skills", {"conversation_id": id2})["skills"]
        )
        successor.finish()
        checked(
            "cross-process execution lease busy, explicit awaited close/reopen and EOF awaited handoff of both conversations"
        )
        malformed = launch("invalid-length")
        malformed.call("open", {"conversation_id": id1})
        malformed.process.stdin.write(struct.pack(">I", MAX_FRAME + 1))
        malformed.process.stdin.flush()
        malformed.finish(success = False, close_input = False)
        malformed.process.stdin.close()
        partial = launch("partial-eof")
        partial.call("open", {"conversation_id": id1})
        partial.process.stdin.write(b"\x00\x00")
        partial.process.stdin.flush()
        partial.finish(success = False)
        successor = launch("after-protocol-errors")
        assert successor.call("open", {"conversation_id": id1})["info"]["id"] == id1
        successor.finish()
        checked(
            "oversized-header return with stdin still open, partial EOF failure and native lease release after both errors"
        )
        bounded = launch("bounded")
        ids = [bounded.call("create", {"cwd": str(second)})["info"]["id"] for _ in range(32)]
        bounded.call("create", {"cwd": str(second)}, error = "limit")
        subscriptions = [
            bounded.call("view", {"conversation_id": ids[0]})["subscription"] for _ in range(64)
        ]
        bounded.call("view", {"conversation_id": ids[0]}, error = "limit")
        for subscription in subscriptions:
            bounded.call("close_view", {"subscription": subscription})
        replacement = bounded.call("view", {"conversation_id": ids[0]})
        assert replacement["event"]["type"] == "start"
        bounded.finish()
        checked(
            "32 owning attachment and 64 view limits; closed views physically released and capacity reusable"
        )
        empty_home, empty_agent = sandbox / "empty-home", sandbox / "empty-agent"
        empty_home.mkdir()
        empty_agent.mkdir()
        empty_env = dict(
            env,
            HOME = str(empty_home),
            MIMIR_CODING_AGENT_DIR = str(empty_agent),
            MIMIR_MODELS_PATH = str(empty_agent / "no-models.json"),
        )
        install = subprocess.run(
            [str(binary), "plugin", "install", str(package)],
            cwd = second,
            env = empty_env,
            capture_output = True,
            timeout = args.install_timeout,
        )
        assert install.returncode == 0, install.stderr.decode(errors = "replace")
        disconnected = launch("no-configured-model", empty_env)
        assert disconnected.call("catalog", {"cwd": str(second)}) == []
        disconnected_state = disconnected.call("create", {"cwd": str(second)})
        assert disconnected_state["configuration"] == {
            "provider": None,
            "model": None,
            "reasoning": None,
            "preserve_thinking": None,
            "mode": "build",
        }
        disconnected.finish()
        report["no_model_conversation_id"] = disconnected_state["info"]["id"]
        checked(
            "native creation without configured models or credentials; disconnected configuration remains null"
        )
        assert trust_file.read_bytes() == trust_bytes
        assert (agent / "settings.json").read_bytes() == before_settings
        assert file.read_text(encoding = "utf-8") == "preserve me"
        assert requests == [], requests
        checked(
            "no global/trust mutation, preserved project file, zero provider HTTP requests and no prompt workload"
        )
        report["status"] = "passed"
        report["conversation_ids"] = [id1, id2]
        report["bounded_conversation_ids"] = ids
    except BaseException as exc:
        report["status"] = "failed"
        report["error"] = repr(exc)
        raise
    finally:
        for process in processes:
            process.cleanup()
        server.shutdown()
        server.server_close()
        thread.join(timeout = 5)
        report["provider_requests"] = requests
        (out / "stdio.json").write_text(json.dumps(trace, indent = 2), encoding = "utf-8")
        (out / "report.json").write_text(json.dumps(report, indent = 2), encoding = "utf-8")
        print(
            json.dumps(
                {
                    "workload_id": workload,
                    "status": report["status"],
                    "report": str(out / "report.json"),
                }
            )
        )


if __name__ == "__main__":
    main()

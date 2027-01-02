#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0
# Modified for Studio on 2026-12-23. The copyright above covers Unsloth's contributions only.

"""Actual product-plugin combined-input workload against a deterministic loopback provider.

No credentials, external provider, GPU, or live-provider spending. Checks actual
native skill loading, provider image construction, public saved rows and keyed
recovery; it does not claim real model understanding or browser-route evidence.
"""

from __future__ import annotations

import argparse
import base64
import hashlib
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import os
from pathlib import Path
import struct
import subprocess
import threading
import uuid
import zlib

from smoke import Frontend, TIMEOUT

SKILL_MARKER = "TICKET242_NATIVE_SKILL_CONTEXT"
FILE_MARKER = "NATIVE_SELECTED_FILE_BODY"
THINKING = "Readable provider-emitted thinking."


def png(
    rgb: bytes,
    width: int = 1,
    height: int = 1,
) -> bytes:
    def chunk(kind: bytes, data: bytes) -> bytes:
        return (
            struct.pack(">I", len(data)) + kind + data + struct.pack(">I", zlib.crc32(kind + data))
        )

    rows = b"".join(b"\0" + rgb[row * width * 3 : (row + 1) * width * 3] for row in range(height))
    return (
        b"\x89PNG\r\n\x1a\n"
        + chunk(b"IHDR", struct.pack(">IIBBBBB", width, height, 8, 2, 0, 0, 0))
        + chunk(b"IDAT", zlib.compress(rows))
        + chunk(b"IEND", b"")
    )


def main() -> None:
    parser = argparse.ArgumentParser(description = __doc__)
    parser.add_argument("--mimir", type = Path, required = True)
    parser.add_argument("--package", type = Path, required = True)
    parser.add_argument("--out", type = Path, required = True)
    parser.add_argument("--install-timeout", type = int, default = 180)
    args = parser.parse_args()
    if not 1 <= args.install_timeout <= 600:
        parser.error("--install-timeout must be 1..600 seconds")
    binary, package = args.mimir.resolve(), args.package.resolve()
    out = args.out.resolve() / ("studio-rich-inputs-" + uuid.uuid4().hex[:12])
    out.mkdir(parents = True)
    project, home, agent = out / "project", out / "home", out / "agent"
    for directory in [project, home, agent]:
        directory.mkdir()
    trace, processes, provider_requests, provider_errors = [], [], [], []
    report = {
        "status": "running",
        "evidence_kind": "deterministic actual-native/plugin loopback workload, not live model/provider understanding",
        "binary": str(binary),
        "package": str(package),
        "artifacts": {
            name: hashlib.sha256((package / name).read_bytes()).hexdigest()
            for name in ["mimir-plugin.toml", "plugin.wasm"]
        },
        "timeout_seconds": TIMEOUT,
        "install_timeout_seconds": args.install_timeout,
        "checks": [],
    }

    class Provider(BaseHTTPRequestHandler):
        def do_POST(self):
            try:
                assert self.path.endswith("/chat/completions"), self.path
                body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
                provider_requests.append(body)
                images = [
                    block
                    for message in body["messages"]
                    if isinstance(message.get("content"), list)
                    for block in message["content"]
                    if block.get("type") == "image_url"
                ]
                assert len(images) == 1, images
                assert images[0]["image_url"]["url"].startswith("data:image/"), images
                assert SKILL_MARKER in json.dumps(
                    body
                ), "native selected skill body was not consumed"
                assert FILE_MARKER in json.dumps(body), "native selected file body was not consumed"
                assert "<subagent_mentions>" in json.dumps(
                    body
                ), "native selected subagent context was not consumed"
                self.send_response(200)
                self.send_header("Content-Type", "text/event-stream")
                self.end_headers()
                for delta, reason in [
                    ({"role": "assistant", "reasoning_content": THINKING}, None),
                    (
                        {
                            "content": "Combined native file, skill and image input consumed by offline fixture."
                        },
                        None,
                    ),
                    ({}, "stop"),
                ]:
                    event = {
                        "id": "offline-rich-input",
                        "object": "chat.completion.chunk",
                        "created": 1,
                        "model": "vision-fixture",
                        "choices": [{"index": 0, "delta": delta, "finish_reason": reason}],
                    }
                    self.wfile.write(("data: " + json.dumps(event) + "\n\n").encode())
                self.wfile.write(b"data: [DONE]\n\n")
                self.wfile.flush()
            except BaseException as error:
                provider_errors.append(repr(error))
                self.send_response(400)
                self.end_headers()

        def log_message(self, *unused):
            pass

    server = ThreadingHTTPServer(("127.0.0.1", 0), Provider)
    thread = threading.Thread(target = server.serve_forever, daemon = True)
    thread.start()
    env = {
        "HOME": str(home),
        "PATH": os.environ.get("PATH", ""),
        "MIMIR_CODING_AGENT_DIR": str(agent),
        "MIMIR_DISABLE_MODELS_FETCH": "1",
        "MIMIR_MODELS_PATH": str(agent / "no-live-models.json"),
        "TERM": "xterm-256color",
        "NO_COLOR": "1",
        "RAYON_NUM_THREADS": "4",
    }
    (agent / "settings.json").write_text(
        json.dumps(
            {
                "defaultProvider": "offline-inputs",
                "defaultModel": "vision-fixture",
                "defaultProjectTrust": "always",
                "subagents": {"enabled": True},
                "model": {"thinkingEffort": "high"},
            }
        ),
        encoding = "utf-8",
    )
    (agent / "models.json").write_text(
        json.dumps(
            {
                "providers": {
                    "offline-inputs": {
                        "name": "Deterministic loopback input fixture",
                        "baseUrl": f"http://127.0.0.1:{server.server_port}",
                        "api": "openai-chat-completions",
                        "auth": "none",
                        "models": {
                            "vision-fixture": {
                                "name": "Vision fixture",
                                "input": ["text", "image"],
                                "limit": {"context": 128000},
                                "reasoning": True,
                                "thinkingLevelMap": {"high": "high"},
                            }
                        },
                    }
                }
            }
        ),
        encoding = "utf-8",
    )
    skill = project / ".agents/skills/project-visual"
    disabled = project / ".agents/skills/project-disabled"
    for directory, name in [(skill, "project-visual"), (disabled, "project-disabled")]:
        directory.mkdir(parents = True)
        (directory / "SKILL.md").write_text(
            f"---\nname: {name}\ndescription: rich input fixture\n---\n{SKILL_MARKER}: Follow native fixture instructions.",
            encoding = "utf-8",
        )
    (project / ".mimir").mkdir()
    (project / ".mimir/settings.json").write_text(
        json.dumps(
            {
                "skills": {
                    "project-visual": {"enabled": True},
                    "project-disabled": {"enabled": False},
                }
            }
        ),
        encoding = "utf-8",
    )

    def launch(label: str) -> Frontend:
        frontend = Frontend(binary, env, project, out, label, trace)
        processes.append(frontend)
        return frontend

    try:
        install = subprocess.run(
            [str(binary), "plugin", "install", str(package)],
            cwd = project,
            env = env,
            capture_output = True,
            timeout = args.install_timeout,
        )
        (out / "install.stdout.log").write_bytes(install.stdout)
        (out / "install.stderr.log").write_bytes(install.stderr)
        assert install.returncode == 0, install.stderr.decode(errors = "replace")
        frontend = launch("combined-owner")
        state = frontend.call("create", {"cwd": str(project)})
        conversation = state["info"]["id"]
        descriptions = frontend.call("skills", {"conversation_id": conversation})["skills"]
        selected = next(
            skill for skill in descriptions if skill["qualified_name"] == "project-visual"
        )
        (project / "file with spaces.txt").write_text(FILE_MARKER, encoding = "utf-8")
        (project / ".env").write_text("NEVER_DISCLOSE_THIS", encoding = "utf-8")
        (project / ".git/info").mkdir(parents = True)
        (project / ".git/info/exclude").write_text("ignored.txt\n", encoding = "utf-8")
        (project / "ignored.txt").write_text("NEVER_DISCLOSE_IGNORED_FILE", encoding = "utf-8")
        files = frontend.call(
            "files",
            {"conversation_id": conversation, "query": "file with spaces", "max_results": 40},
        )
        assert files == {
            "files": [
                {
                    "path": "file with spaces.txt",
                    "kind": "file",
                    "mention": '@"file with spaces.txt"',
                }
            ],
            "truncated": False,
        }, files
        assert FILE_MARKER not in json.dumps(files)
        frontend.call(
            "files",
            {"conversation_id": conversation, "query": "", "max_results": 41},
            error = "invalid",
        )
        frontend.call(
            "prompt",
            {
                "conversation_id": conversation,
                "submission_key": "private-file",
                "text": "@.env",
                "file_mentions": [{"path": ".env", "kind": "file", "start": 0, "end": 5}],
            },
            error = "invalid",
        )
        frontend.call(
            "prompt",
            {
                "conversation_id": conversation,
                "submission_key": "ignored-file",
                "text": "@ignored.txt",
                "file_mentions": [{"path": "ignored.txt", "kind": "file", "start": 0, "end": 12}],
            },
            error = "invalid",
        )
        report["checks"].append(
            "bounded real native file catalog returns quoted paths without bodies and rejects private and Git-excluded files"
        )
        assert selected["path"] == str(skill / "SKILL.md")
        assert all(skill["name"] != "project-disabled" for skill in descriptions)
        assert SKILL_MARKER not in json.dumps(descriptions)
        report["checks"].append(
            "actual effective project catalog omits disabled skill; discovery retains exact path and no body"
        )
        subagents = frontend.call("subagents", {"conversation_id": conversation})["subagents"]
        explore = next(row for row in subagents if row["name"] == "explore")
        assert explore["plan_eligible"] and explore["description"]
        assert set(explore) == {"name", "description", "plan_eligible"}
        unknown = {
            "conversation_id": conversation,
            "submission_key": "unknown-subagent",
            "text": "@unknown",
            "subagent_mentions": [{"name": "unknown", "start": 0, "end": 8}],
        }
        frontend.call("prompt", unknown, error = "invalid")
        build_only = next(row for row in subagents if not row["plan_eligible"])
        frontend.call(
            "configure", {"conversation_id": conversation, "configuration": {"mode": "plan"}}
        )
        frontend.call(
            "prompt",
            {
                "conversation_id": conversation,
                "submission_key": "plan-ineligible",
                "text": "@" + build_only["name"],
                "subagent_mentions": [
                    {
                        "name": build_only["name"],
                        "start": 0,
                        "end": len(("@" + build_only["name"]).encode()),
                    }
                ],
            },
            error = "invalid",
        )
        frontend.call(
            "configure", {"conversation_id": conversation, "configuration": {"mode": "build"}}
        )
        assert not provider_requests
        report["checks"].append(
            "real native subagent catalog; unknown and Plan-ineligible identities rejected without inference"
        )
        frontend.call("view", {"conversation_id": conversation})
        prefix = "é @project-visual @explore inspect this image "
        text = prefix + files["files"][0]["mention"]
        start = len("é ".encode())
        subagent_start = len("é @project-visual ".encode())
        image = png(hashlib.shake_256(b"studio-input-contract").digest(768 * 768 * 3), 768, 768)
        assert 512 * 1024 < len(image) < 10 * 1024 * 1024
        original = {
            "conversation_id": conversation,
            "submission_key": "combined-native-key",
            "text": text,
            "skill_mentions": [
                {
                    "name": selected["qualified_name"],
                    "path": selected["path"],
                    "start": start,
                    "end": start + len("@project-visual".encode()),
                }
            ],
            "subagent_mentions": [
                {
                    "name": explore["name"],
                    "start": subagent_start,
                    "end": subagent_start + len("@explore"),
                }
            ],
            "file_mentions": [
                {
                    "path": "file with spaces.txt",
                    "kind": "file",
                    "start": len(prefix.encode()),
                    "end": len(text.encode()),
                }
            ],
            "images": [{"mime_type": "image/png", "data": base64.b64encode(image).decode()}],
        }
        receipt = frontend.call("prompt", original)
        request_id = receipt["request_id"]
        while True:
            completion = next(
                (
                    item["event"]
                    for item in frontend.events
                    if item.get("event", {}).get("type") == "completed"
                    and item["event"]["request_id"] == request_id
                ),
                None,
            )
            if completion:
                break
            event = frontend.frame()
            trace.append({"process": frontend.label, "response": event})
            frontend.observe(event)
        assert completion["failed"] is False, completion
        assert len(provider_requests) == 1 and not provider_errors, (
            provider_requests,
            provider_errors,
        )
        report["checks"].append(
            "completed real product-plugin/native combined file body, skill body, subagent context and image request consumed by loopback provider"
        )
        reasoning = {}
        for item in frontend.events:
            event = item.get("event", {})
            if event.get("type") == "text_delta" and event["row"]["kind"] == "reasoning":
                key = event["row"]["id"]
                text = reasoning.get(key, "")
                assert len(text.encode()) == event["offset"], event
                reasoning[key] = text + event["delta"]
        assert THINKING in reasoning.values(), reasoning
        captured = frontend.call("view", {"conversation_id": conversation})
        page = frontend.call(
            "read_entries",
            {
                "conversation_id": conversation,
                "cut": captured["event"]["root"]["cut"],
                "max_entries": 128,
                "max_bytes": 262144,
            },
        )
        expanded = []
        for row in page["rows"]:
            if row["kind"] != "content_ref":
                expanded.append(row)
                continue
            identity = {"conversation_id": conversation, "transfer_id": "test-" + row["entry_id"]}
            frontend.call("open_public_entry", {**identity, **row["content_ref"]})
            chunks, offset = [], 0
            try:
                while True:
                    chunk = frontend.call("read_public_entry", identity)
                    assert chunk["offset"] == offset, chunk
                    chunks.append(chunk["data"])
                    offset += len(chunk["data"].encode())
                    if chunk["done"]:
                        break
            finally:
                frontend.call("close_public_entry", identity)
            expanded.extend(json.loads("".join(chunks)))
        page["rows"] = expanded
        user = next(
            row
            for row in page["rows"]
            if row["kind"] == "user" and "@project-visual" in row["text"]
        )
        assert user["image_count"] == 1, user
        assert all(SKILL_MARKER not in json.dumps(row) for row in page["rows"])
        assert original["images"][0]["data"] not in json.dumps(page)
        assert any(
            row["kind"] == "reasoning" and row["text"] == THINKING for row in page["rows"]
        ), page
        assert FILE_MARKER not in json.dumps(page)
        report["checks"].append(
            "live and saved rows expose Full thinking; saved public user row counts images without base64 or private file and skill bodies"
        )
        altered = dict(
            original,
            text = "changed @project-visual",
            file_mentions = [],
            subagent_mentions = [],
            skill_mentions = [
                {
                    "name": "project-visual",
                    "path": "/different/identity/SKILL.md",
                    "start": 8,
                    "end": 23,
                }
            ],
            images = [
                {"mime_type": "image/png", "data": base64.b64encode(png(b"\x00\x00\xff")).decode()}
            ],
        )
        assert frontend.call("prompt", altered)["request_id"] == request_id
        assert len(provider_requests) == 1
        exact = frontend.call("state", {"conversation_id": conversation})
        assert [
            request
            for request in exact["requests"]
            if request["submission_key"] == original["submission_key"]
        ] == [
            {"id": request_id, "status": "completed", "submission_key": original["submission_key"]}
        ]
        frontend.call("close", {"conversation_id": conversation})
        frontend.finish()
        reopened = launch("after-reopen")
        reopened.call("open", {"conversation_id": conversation})
        assert reopened.call("prompt", original)["request_id"] == request_id
        assert len(provider_requests) == 1
        reopened.finish()
        report["checks"].append(
            "same native key returns original request after changed text/path/image retry and new process reopen; exactly one provider request"
        )
        report.update(
            status = "passed",
            conversation_id = conversation,
            request_id = request_id,
            public_user_row = user,
        )
    except BaseException as error:
        report.update(status = "failed", error = repr(error))
        raise
    finally:
        for process in processes:
            process.cleanup()
        server.shutdown()
        server.server_close()
        thread.join(timeout = 5)
        report["provider_request_count"] = len(provider_requests)
        report["provider_errors"] = provider_errors
        (out / "provider-requests.json").write_text(
            json.dumps(provider_requests, indent = 2), encoding = "utf-8"
        )
        (out / "stdio.json").write_text(json.dumps(trace, indent = 2), encoding = "utf-8")
        (out / "report.json").write_text(json.dumps(report, indent = 2), encoding = "utf-8")
        print(json.dumps({"status": report["status"], "report": str(out / "report.json")}))


if __name__ == "__main__":
    main()

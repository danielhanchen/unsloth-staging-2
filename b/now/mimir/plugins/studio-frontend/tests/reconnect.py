#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0
# Modified for Studio on 2026-12-23. The copyright above covers Unsloth's contributions only.

"""Production-component restart/history regression with a deterministic loopback provider.

Runs real Mimir processes, not SDK mocks or an external live model. Every run
retains isolated journals, framed traces, exact artifact hashes and a report.
"""

from __future__ import annotations

import argparse
import hashlib
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import os
from pathlib import Path
import queue
import subprocess
import threading
import time
import uuid

from smoke import Frontend, TIMEOUT


def digest(path: Path) -> str:
    value = hashlib.sha256()
    with path.open("rb") as file:
        for chunk in iter(lambda: file.read(1024 * 1024), b""):
            value.update(chunk)
    return value.hexdigest()


def delta(text: str) -> bytes:
    return (
        "data: "
        + json.dumps({"choices": [{"delta": {"content": text}, "finish_reason": None}]})
        + "\n\n"
    ).encode()


DONE = b'data: {"choices":[{"delta":{},"finish_reason":"stop"}]}\n\ndata: [DONE]\n\n'


class Provider:
    def __init__(self):
        self.pending = queue.Queue()
        self.calls = []
        self.streams = []
        fixture = self

        class Handler(BaseHTTPRequestHandler):
            def do_POST(self):
                body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
                fixture.calls.append({"path": self.path, "body": body})
                if not self.path.endswith("/chat/completions"):
                    self.send_error(404)
                    return
                stream = queue.Queue()
                fixture.streams.append(stream)
                fixture.pending.put((body, stream))
                self.send_response(200)
                self.send_header("Content-Type", "text/event-stream")
                self.send_header("Connection", "close")
                self.end_headers()
                try:
                    while True:
                        item = stream.get(timeout = TIMEOUT)
                        if item is None:
                            return
                        data, written = item
                        self.wfile.write(data)
                        self.wfile.flush()
                        written.set()
                except (BrokenPipeError, ConnectionResetError):
                    pass

            def do_GET(self):
                fixture.calls.append({"path": self.path})
                self.send_error(404)

            def log_message(self, *unused):
                pass

        self.server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.thread = threading.Thread(target = self.server.serve_forever, daemon = True)
        self.thread.start()

    @property
    def url(self):
        return f"http://127.0.0.1:{self.server.server_port}/v1"

    def request(self):
        body, stream = self.pending.get(timeout = TIMEOUT)
        assert "### PRIMARY OBJECTIVE" in body["messages"][0]["content"], body
        return stream

    def send(self, stream, data: bytes):
        written = threading.Event()
        stream.put((data, written))
        assert written.wait(TIMEOUT), "provider write deadline"

    def complete(self, stream, text: str):
        self.send(stream, delta(text) + DONE)
        stream.put(None)

    def unchanged(self, count: int):
        time.sleep(0.25)
        assert len(self.calls) == count, self.calls
        assert self.pending.empty(), "duplicate admission reached inference"

    def close(self):
        for stream in self.streams:
            stream.put(None)
        self.server.shutdown()
        self.server.server_close()
        self.thread.join(timeout = 5)


class Consumer(Frontend):
    def event(self, predicate):
        deadline = time.monotonic() + TIMEOUT
        while True:
            for index, frame in enumerate(self.events):
                if predicate(frame):
                    return self.events.pop(index)
            assert time.monotonic() < deadline, "view predicate deadline"
            frame = self.frame()
            self.trace.append({"process": self.label, "response": frame})
            assert "subscription" in frame, frame
            self.observe(frame)

    def completed(self, request):
        frame = self.event(
            lambda frame: frame.get("event", {}).get("type") == "completed"
            and frame["event"]["request_id"] == request
        )
        assert not frame["event"]["failed"], frame
        return frame

    def page(
        self,
        conversation,
        cut,
        anchor = "latest",
    ):
        return self.call(
            "read_entries",
            {
                "conversation_id": conversation,
                "cut": cut,
                "anchor": anchor,
                "max_entries": 1,
                "max_bytes": 1024,
            },
        )

    def expanded(self, conversation, rows):
        result = []
        for row in rows:
            if row["kind"] != "content_ref":
                result.append(row)
                continue
            identity = {
                "conversation_id": conversation,
                "transfer_id": "expanded-" + row["entry_id"],
            }
            self.call("open_public_entry", {**identity, **row["content_ref"]})
            chunks = []
            try:
                while True:
                    chunk = self.call("read_public_entry", identity)
                    chunks.append(chunk["data"])
                    if chunk["done"]:
                        break
            finally:
                self.call("close_public_entry", identity)
            result.extend(json.loads("".join(chunks)))
        return result

    def history(self, conversation, cut):
        pages, seen = [], set()
        page = self.page(conversation, cut)
        while True:
            assert page["cut"] == cut
            if page["first_id"] is not None:
                assert page["first_id"] not in seen, "history pagination failed to advance"
                seen.add(page["first_id"])
            pages.append(page)
            if not page["older"]:
                break
            assert page["first_id"] is not None
            page = self.page(conversation, cut, {"before": page["first_id"]})
            assert len(pages) < 256, "history read exceeded test bound"
        return [row for page in reversed(pages) for row in page["rows"]], pages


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
    out = args.out.resolve() / ("studio-reconnect-" + uuid.uuid4().hex[:12])
    home, agent, project = [out / "sandbox" / name for name in ["home", "agent", "project"]]
    for path in [home, agent, project]:
        path.mkdir(parents = True)
    alias = project.parent / "project-alias"
    alias.symlink_to(project, target_is_directory = True)
    provider = Provider()
    trace, processes = [], []
    report = {
        "status": "running",
        "evidence": "deterministic provider, real native processes and production Wasm",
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
        json.dumps({"defaultProvider": "reconnect-test", "defaultModel": "offline"}),
        encoding = "utf-8",
    )
    (agent / "models.json").write_text(
        json.dumps(
            {
                "providers": {
                    "reconnect-test": {
                        "name": "Deterministic reconnect fixture",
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
    (agent / "trust.json").write_text(
        json.dumps({str(project.parent): True, str(project): False}), encoding = "utf-8"
    )
    saved_policy = {name: (agent / name).read_bytes() for name in ["settings.json", "trust.json"]}
    # Saved denial should suppress local settings but preserve repository instructions.
    (project / ".mimir").mkdir()
    (project / ".mimir/settings.json").write_text('{"defaultModel":"ignored"}', encoding = "utf-8")
    (project / "AGENTS.md").write_text("RECONNECT_PROJECT_GUIDELINE", encoding = "utf-8")
    (project / ".mimir/AGENTS.md").write_text("RECONNECT_LOCAL_GUIDELINE", encoding = "utf-8")
    (project / "preserved.txt").write_text("preserve saved project data\n", encoding = "utf-8")

    def launch(label):
        frontend = Consumer(binary, env, home, out, label, trace)
        processes.append(frontend)
        return frontend

    def checked(label):
        report["checks"].append(label)

    def prompt(frontend, conversation, key, text):
        return frontend.call(
            "prompt", {"conversation_id": conversation, "submission_key": key, "text": text}
        )

    def assert_identity(frontend, conversation, key, original, text):
        before = len(provider.calls)
        receipt = prompt(frontend, conversation, key, text)
        assert receipt == {
            "conversation_id": conversation,
            "submission_key": key,
            "request_id": original,
        }, receipt
        state = frontend.call("state", {"conversation_id": conversation})
        keyed = [request for request in state["requests"] if request["submission_key"] == key]
        assert len(keyed) == 1 and keyed[0]["id"] == original, state
        frontend.call("ping")
        provider.unchanged(before)
        return state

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
        owner = launch("owner")
        state = owner.call("create", {"cwd": str(alias)})
        conversation = state["info"]["id"]
        report["conversation_id"] = conversation
        assert state["info"]["cwd"] == str(project.resolve())
        assert state["configuration"]["model"] == "offline"
        start = owner.call("view", {"conversation_id": conversation})
        old_cut = start["event"]["root"]["cut"]
        prompt(owner, conversation, "lost-ack", "Return the deterministic retained answer.")
        trace.append(
            {
                "process": owner.label,
                "operation": "discard_prompt_ack",
                "submission_key": "lost-ack",
            }
        )
        held = provider.request()
        messages = json.dumps(provider.calls[-1]["body"]["messages"])
        assert "RECONNECT_PROJECT_GUIDELINE" in messages and "RECONNECT_LOCAL_GUIDELINE" in messages
        checked("ordinary prompt retains AGENTS.md and .mimir/AGENTS.md under explicit denial")
        uncertain = owner.call("state", {"conversation_id": conversation})
        original = next(
            request["id"]
            for request in uncertain["requests"]
            if request["submission_key"] == "lost-ack"
        )
        report["original_request_id"] = original
        recovered = assert_identity(
            owner, conversation, "lost-ack", original, "Changed text must not execute."
        )
        assert recovered["active_request"] == original
        checked(
            "lost acceptance delivery recovered by saved key while running, changed payload does not admit work"
        )
        owner.call("close_view", {"subscription": start["subscription"]})
        assert owner.call("state", {"conversation_id": conversation})["active_request"] == original
        contender = launch("contender")
        contender.call("open", {"conversation_id": conversation}, error = "busy")
        contender.finish()
        reattached = owner.call("view", {"conversation_id": conversation})
        assert reattached["event"]["state"]["active_request"] == original
        provider.complete(held, "retained-answer-" + "z" * 100000)
        owner.completed(original)
        capture = owner.call("view", {"conversation_id": conversation})
        cut = capture["event"]["root"]["cut"]
        rows, pages = owner.history(conversation, cut)
        answer = [
            row
            for row in owner.expanded(conversation, rows)
            if row["kind"] == "assistant" and row.get("text", "").startswith("retained-answer-")
        ]
        assert (
            len(answer) == 1 and answer[0]["entry_id"] is not None and not answer[0]["clipped"]
        ), answer
        assert answer[0]["text"] == "retained-answer-" + "z" * 100000, "saved text is lossless"
        assert len(pages) > 1 and any(
            not owner.expanded(conversation, page["rows"]) for page in pages
        ), pages
        assert len({row["id"] for row in rows}) == len(rows)
        old_rows, _ = owner.history(conversation, old_cut)
        assert not any(row.get("text", "").startswith("retained-answer-") for row in old_rows)
        report["bounded_history_pages"] = len(pages)
        report["saved_answer_entry"] = answer[0]["entry_id"]
        forward, page = [], owner.page(conversation, cut, {"before": pages[-1]["last_id"]})
        assert not page["older"] and not page["rows"]
        anchor = pages[-1]["first_id"]
        forward.extend(pages[-1]["rows"])
        while True:
            page = owner.page(conversation, cut, {"after": anchor})
            forward.extend(page["rows"])
            if not page["newer"]:
                break
            assert page["last_id"] and page["last_id"] != anchor
            anchor = page["last_id"]
        assert forward == rows
        checked(
            "view detach/rejoin retains accepted work, busy owner refusal, captured-cut 1-entry/1-KiB paging and oversized chunk decoding"
        )
        project.chmod(0)
        try:
            owner.call("open", {"conversation_id": conversation}, error = "denied")
        finally:
            project.chmod(0o755)
        missing_live = project.with_name("live-project-preserved")
        project.rename(missing_live)
        try:
            owner.call("open", {"conversation_id": conversation}, error = "not_found")
        finally:
            missing_live.rename(project)
        still_owned = owner.call("open", {"conversation_id": conversation})
        assert still_owned["info"]["id"] == conversation and still_owned["info"]["cwd"] == str(
            project.resolve()
        )
        assert len(still_owned["requests"]) == 1 and still_owned["requests"][0]["id"] == original
        assert still_owned["active_request"] is None
        late_contender = launch("retained-owner-contender")
        late_contender.call("open", {"conversation_id": conversation}, error = "busy")
        late_contender.finish()
        checked(
            "compatible retained attachment deliberately reopened: OS-denied/missing saved folder refused, same owner preserved and no lease takeover"
        )
        owner.finish()
        restarted = launch("completed-restart")
        reopened = restarted.call("open", {"conversation_id": conversation})
        assert reopened["info"]["id"] == conversation and reopened["info"]["cwd"] == str(
            project.resolve()
        )
        assert reopened["active_request"] is None
        assert_identity(
            restarted, conversation, "lost-ack", original, "Restart must not replay this."
        )
        restart_view = restarted.call("view", {"conversation_id": conversation})
        assert restart_view["event"]["type"] == "start"
        restored, _ = restarted.history(conversation, restart_view["event"]["root"]["cut"])
        assert restored == rows, "reopen changed authoritative saved history"
        checked(
            "completed process/plugin restart returns original identity without inference and preserves canonical history"
        )

        interrupted = prompt(
            restarted, conversation, "owner-loss", "Hold for abrupt process loss."
        )["request_id"]
        crashed_stream = provider.request()
        restarted.process.kill()
        code = restarted.process.wait(timeout = 30)
        restarted.stderr.close()
        trace.append({"process": restarted.label, "operation": "abrupt_exit", "code": code})
        assert code < 0
        crashed_stream.put(None)
        successor = launch("interrupted-restart")
        after_loss = successor.call("open", {"conversation_id": conversation})
        assert after_loss["active_request"] is None
        interrupted_state = assert_identity(
            successor,
            conversation,
            "owner-loss",
            interrupted,
            "Do not turn recovery into continuation.",
        )
        interrupted_request = next(
            request for request in interrupted_state["requests"] if request["id"] == interrupted
        )
        assert interrupted_request["status"] == "interrupted", interrupted_state
        continuation = prompt(
            successor,
            conversation,
            "explicit-continuation",
            "Continue explicitly after owner loss.",
        )["request_id"]
        assert continuation != interrupted
        provider.complete(provider.request(), "explicit-successor-answer")
        continued_view = successor.call("view", {"conversation_id": conversation})
        deadline = time.monotonic() + TIMEOUT
        while continued_view["event"]["state"]["active_request"] is not None:
            successor.completed(continuation)
            continued_view = successor.call("view", {"conversation_id": conversation})
            assert time.monotonic() < deadline
        checked(
            "abrupt process loss releases lease, interrupted key recovers identity without inference, new key explicitly continues"
        )
        successor.finish()

        denied = launch("denied-folder")
        project.chmod(0)
        try:
            denied.call("open", {"conversation_id": conversation}, error = "denied")
        finally:
            project.chmod(0o755)
        denied.finish()
        moved = project.with_name("project-preserved")
        project.rename(moved)
        try:
            missing = launch("missing-folder")
            missing.call("open", {"conversation_id": conversation}, error = "not_found")
            missing.finish()
            project.symlink_to(home, target_is_directory = True)
            try:
                redirected = launch("retargeted-folder")
                redirected.call("open", {"conversation_id": conversation}, error = "invalid")
                redirected.finish()
            finally:
                project.unlink()
        finally:
            moved.rename(project)
        final = launch("restored-folder")
        restored_state = final.call("open", {"conversation_id": conversation})
        assert restored_state["info"]["cwd"] == str(project.resolve())
        assert restored_state["info"]["id"] == conversation
        checked(
            "saved canonical folder denied/missing errors are actionable; restoration reopens same ID without substitute or fork"
        )

        slow_start = final.call("view", {"conversation_id": conversation})
        slow_request = prompt(
            final, conversation, "slow-reader", "Exercise the bounded native suffix."
        )["request_id"]
        slow_stream = provider.request()
        # Unread stdout fills the pipe and exceeds the native 4096-record suffix, forcing a real reset.
        provider.send(slow_stream, delta("reset-answer-") + delta("r" * 32) * 6000)
        time.sleep(2)
        reset = final.event(
            lambda frame: frame.get("subscription") == slow_start["subscription"]
            and frame.get("event", {}).get("type") == "reset"
        )
        assert reset["event"]["state"]["active_request"] == slow_request
        recovering_cut = reset["event"]["root"]["cut"]
        before_checkpoint, _ = final.history(conversation, recovering_cut)
        assert not any(row.get("text", "").startswith("reset-answer-") for row in before_checkpoint)
        provider.send(slow_stream, DONE)
        slow_stream.put(None)
        checkpoint = final.event(
            lambda frame: frame.get("subscription") == slow_start["subscription"]
            and frame.get("event", {}).get("type") == "checkpoint"
        )
        assert checkpoint["position"] > reset["position"]
        final.completed(slow_request)
        saved, _ = final.history(conversation, checkpoint["event"]["cut"])
        reset_answers = [
            row
            for row in final.expanded(conversation, saved)
            if row.get("text", "").startswith("reset-answer-")
        ]
        assert (
            len(reset_answers) == 1
            and not reset_answers[0]["clipped"]
            and reset_answers[0]["entry_id"]
        ), reset_answers
        assert (
            reset_answers[0]["text"] == "reset-answer-" + "r" * 32 * 6000
        ), "saved response is lossless"
        positions = [
            frame["response"]["position"]
            for frame in trace
            if frame.get("process") == final.label
            and "response" in frame
            and frame["response"].get("subscription") == slow_start["subscription"]
            and "position" in frame["response"]
        ]
        assert positions == sorted(positions), positions
        report["slow_reader"] = {
            "reset_position": reset["position"],
            "checkpoint_position": checkpoint["position"],
            "recovering_cut": recovering_cut,
            "saved_entry": reset_answers[0]["entry_id"],
        }
        checked(
            "actual pipe-backpressured slow reader resets recovering, immutable incomplete cut, ordered checkpoint and one saved lossless response"
        )
        final.finish()
        assert (project / "preserved.txt").read_text(
            encoding = "utf-8"
        ) == "preserve saved project data\n"
        for name, data in saved_policy.items():
            assert (agent / name).read_bytes() == data
        assert len(provider.calls) == 4, provider.calls
        report["request_ids"] = [original, interrupted, continuation, slow_request]
        checked(
            "exactly four deliberately admitted inference turns; shared policy and project data unchanged"
        )
        report["status"] = "passed"
    except BaseException as exc:
        report["status"] = "failed"
        report["error"] = repr(exc)
        raise
    finally:
        project.chmod(0o755) if project.exists() else None
        for frontend in processes:
            frontend.cleanup()
        provider.close()
        (out / "provider.json").write_text(json.dumps(provider.calls, indent = 2), encoding = "utf-8")
        (out / "stdio.json").write_text(json.dumps(trace, indent = 2), encoding = "utf-8")
        report["provider_requests"] = len(provider.calls)
        (out / "report.json").write_text(json.dumps(report, indent = 2), encoding = "utf-8")
        print(json.dumps({"status": report["status"], "report": str(out / "report.json")}))


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0
# Modified for Studio on 2026-12-23. The copyright above covers Unsloth's contributions only.

"""Real production-Wasm question delivery with transient views and a gated provider.

No external inference or inherited credentials. The actual native ask_user tool
must finish, clear waiting, and publish live/durable accepted history before the
fixture releases the next provider response.
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import subprocess
import shutil
import uuid

from reconnect import Consumer, Provider, digest
from smoke import TIMEOUT


def main():
    parser = argparse.ArgumentParser(description = __doc__)
    parser.add_argument("--mimir", type = Path, required = True)
    parser.add_argument("--package", type = Path, required = True)
    parser.add_argument("--out", type = Path, required = True)
    parser.add_argument("--install-timeout", type = int, default = 300)
    parser.add_argument(
        "--cache-from",
        type = Path,
        help = "Copy only a prior run's content-fingerprinted Wasmtime cache",
    )
    args = parser.parse_args()
    if not 1 <= args.install_timeout <= 600:
        parser.error("--install-timeout must be 1..600 seconds")
    binary, package = args.mimir.resolve(), args.package.resolve()
    out = args.out.resolve() / ("studio-questions-" + uuid.uuid4().hex[:12])
    home, agent, project = [out / "sandbox" / name for name in ["home", "agent", "project"]]
    for path in [home, agent, project]:
        path.mkdir(parents = True)
    if args.cache_from:
        shutil.copytree(args.cache_from, agent / "cache/wasmtime")
    provider = Provider()
    trace, processes = [], []
    report = {
        "status": "running",
        "binary": str(binary),
        "binary_sha256": digest(binary),
        "package": str(package),
        "wasm_sha256": digest(package / "plugin.wasm"),
        "timeout_seconds": TIMEOUT,
        "install_timeout_seconds": args.install_timeout,
        "checks": [],
        "evidence": "real production Wasm and native tool; gated loopback fixture",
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
        json.dumps({"defaultProvider": "questions-test", "defaultModel": "offline"}),
        encoding = "utf-8",
    )
    (agent / "models.json").write_text(
        json.dumps(
            {
                "providers": {
                    "questions-test": {
                        "name": "Deterministic question fixture",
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

    def checked(label):
        report["checks"].append(label)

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
        owner = Consumer(binary, env, home, out, "owner", trace)
        processes.append(owner)
        state = owner.call("create", {"cwd": str(project)})
        conversation = state["info"]["id"]
        for _ in range(3):
            probe = owner.call("view", {"conversation_id": conversation})
            owner.call("close_view", {"subscription": probe["subscription"]})
        start = owner.call("view", {"conversation_id": conversation})
        live = start["subscription"]
        peers = [
            owner.call("view", {"conversation_id": conversation})["subscription"] for _ in range(2)
        ]
        report["peer_subscriptions"] = peers
        request = owner.call(
            "prompt",
            {
                "conversation_id": conversation,
                "submission_key": "question",
                "text": "Ask the deterministic fixture question.",
            },
        )["request_id"]
        stream = provider.request()
        boundaries = [(128, 1024, 16 * 1024), (129, 1025, 16 * 1024 + 1), (4096, 8192, 32 * 1024)]
        question = {
            "questions": [
                {
                    "id": "q" * id_bytes,
                    "prompt": "Choose the exact fixture label.",
                    "allow_multiple": False,
                    "options": [
                        {"label": "l" * label_bytes, "description": "Exact offered value"},
                        {"label": "alternative", "description": "Do not choose"},
                    ],
                }
                for id_bytes, label_bytes, _ in boundaries
            ]
        }
        report["answer_control_bytes"] = boundaries
        tool = {
            "choices": [
                {
                    "delta": {
                        "tool_calls": [
                            {
                                "index": 0,
                                "id": "call_question_fixture",
                                "type": "function",
                                "function": {"name": "ask_user", "arguments": json.dumps(question)},
                            }
                        ]
                    },
                    "finish_reason": None,
                }
            ]
        }
        provider.send(
            stream,
            ("data: " + json.dumps(tool) + "\n\n").encode()
            + b'data: {"choices":[{"delta":{},"finish_reason":"tool_calls"}]}\n\ndata: [DONE]\n\n',
        )
        stream.put(None)
        waiting = owner.event(
            lambda frame: frame.get("subscription") == live
            and frame.get("event", {}).get("type") == "state"
            and frame["event"]["state"].get("user_requests")
        )
        assert len(waiting["event"]["state"]["user_requests"]) == 1, waiting
        pending_request = waiting["event"]["state"]["user_requests"][0]
        pending = pending_request["id"]
        report.update(
            conversation_id = conversation,
            subscription = live,
            request_id = request,
            user_request_id = pending,
            waiting_position = waiting["position"],
        )
        assert pending_request["questions"] == question["questions"], waiting
        assert pending_request["source"] == {"kind": "main"}, waiting
        assert "approval" not in pending_request, waiting
        owner.call("summaries")
        asked = owner.event(
            lambda frame: frame.get("subscription") == "summaries"
            and frame["event"]["type"] == "summary"
            and frame["event"]["summary"]["waiting"]
        )
        assert asked["event"]["summary"]["waiting"] == [
            {"kind": "question", "source": {"kind": "main"}, "request_id": pending}
        ], asked
        answer = {
            "conversation_id": conversation,
            "subscription": live,
            "user_request_id": pending,
            "answers": [
                {
                    "question_id": "q" * id_bytes,
                    "selected_options": ["l" * label_bytes],
                    "freeform_text": "t" * text_bytes,
                    "none_of_above": False,
                }
                for id_bytes, label_bytes, text_bytes in boundaries
            ],
        }
        for index in range(12):
            probe = owner.call("view", {"conversation_id": conversation})
            assert [r["id"] for r in probe["event"]["state"]["user_requests"]] == [pending]
            owner.call("close_view", {"subscription": probe["subscription"]})
            owner.call(
                "answer", dict(answer, user_request_id = "stale-" + str(index)), error = "stale_answer"
            )
        checked("12 transient views and stale commands preserve the waiting question")
        old_views = [live, *peers]
        before = len(provider.calls)
        reopened = owner.call("open", {"conversation_id": conversation})
        assert reopened["active_request"] == request
        assert [r["id"] for r in reopened["user_requests"]] == [pending]
        owner.call("ping")
        invalidations = [
            frame for frame in owner.events if frame.get("event", {}).get("type") == "invalidated"
        ]
        assert sorted(invalidations, key = lambda frame: frame["subscription"]) == sorted(
            [
                {
                    "subscription": subscription,
                    "event": {"type": "invalidated", "reason": "reopened"},
                }
                for subscription in old_views
            ],
            key = lambda frame: frame["subscription"],
        ), invalidations
        for subscription in old_views:
            owner.call("answer", dict(answer, subscription = subscription), error = "stale_answer")
        renewed = [owner.call("view", {"conversation_id": conversation}) for _ in old_views]
        for view in renewed:
            assert view["event"]["state"]["active_request"] == request
            assert [r["id"] for r in view["event"]["state"]["user_requests"]] == [pending]
            assert view["subscription"] not in old_views
        live, *peers = [view["subscription"] for view in renewed]
        answer["subscription"] = live
        waiting = {"position": renewed[0]["position"]}
        provider.unchanged(before)
        report["reopen_invalidations"] = invalidations
        report["renewed_subscriptions"] = [live, *peers]
        checked(
            "same-ID reopen notifies all three views, revokes old answers, and read-only resubscription preserves exact request without inference"
        )
        wrong_label = json.loads(json.dumps(answer))
        wrong_label["answers"][2]["selected_options"] = ["not-an-offered-label"]
        owner.call("answer", wrong_label, error = "invalid_answer")
        ack = owner.call("answer", answer)
        assert ack == {
            key: answer[key] for key in ["conversation_id", "subscription", "user_request_id"]
        } | {"accepted": True}, ack
        continuation = provider.request()
        checked("exact answer acknowledgement and held actual provider continuation")
        cleared = owner.event(
            lambda frame: frame.get("subscription") == live
            and frame.get("position", 0) > waiting["position"]
            and frame.get("event", {}).get("type") == "state"
            and frame["event"]["state"].get("active_request") == request
            and frame["event"]["state"].get("user_requests") == []
        )
        accepted = owner.event(
            lambda frame: frame.get("subscription") == live
            and any(row.get("answer") for row in frame.get("event", {}).get("rows", []))
        )
        checkpoint = owner.event(
            lambda frame: frame.get("subscription") == live
            and frame.get("event", {}).get("type") == "checkpoint"
            and frame["position"] > accepted["position"]
        )
        rows, pages = owner.history(conversation, checkpoint["event"]["cut"])
        answers = [row for row in owner.expanded(conversation, rows) if row.get("answer")]
        assert len(answers) == 1 and answers[0]["kind"] == "user", answers
        assert answers[0]["answer"]["request_id"] == request
        assert answers[0]["answer"]["user_request_id"] == pending
        assert answers[0]["answer"]["answers"] == answer["answers"]
        assert (
            answers[0]["answer"]["questions"] == question["questions"]
        ), "the answer row carries what was asked"
        checked(
            "native controls and saved answers preserve IDs 128/129/4096, labels 1024/1025/8192 and freeform 16384/16385/32768 bytes; wrong label is rejected natively"
        )
        report.update(
            cleared_position = cleared["position"],
            accepted_position = accepted["position"],
            checkpoint_position = checkpoint["position"],
            saved_answer = answers[0],
        )
        for peer in peers:
            frame = owner.event(
                lambda frame: frame.get("subscription") == peer
                and any(row.get("answer") for row in frame.get("event", {}).get("rows", []))
            )
            live_answers = [row for row in frame["event"]["rows"] if row.get("answer")]
            assert len(live_answers) == 1 and live_answers[0]["answer"] == answers[0]["answer"]
        checked(
            "cleared active state, accepted rows on all three retained views and one durable answer arrive before continuation"
        )
        owner.call("answer", answer, error = "stale_answer")
        provider.complete(continuation, "Fixture completed after acceptance was observed.")
        owner.completed(request)
        state = owner.call("state", {"conversation_id": conversation})
        assert state["active_request"] is None and state["user_requests"] == []
        assert len(provider.calls) == 2, provider.calls
        owner.finish()
        checked("duplicate rejected, exactly two provider requests, terminal cleanup and clean EOF")
        report["status"] = "passed"
    except BaseException as exc:
        report["status"] = "failed"
        report["error"] = repr(exc)
        raise
    finally:
        provider.close()
        for process in processes:
            process.cleanup()
        report["provider_requests"] = provider.calls
        (out / "stdio.json").write_text(json.dumps(trace, indent = 2), encoding = "utf-8")
        (out / "report.json").write_text(json.dumps(report, indent = 2), encoding = "utf-8")
        print(json.dumps({"status": report["status"], "report": str(out / "report.json")}))


if __name__ == "__main__":
    main()

"""PR 26109: what a question about "line N" of an attached file sends to the model.

A stand-in connection answers with exactly the numbered lines (`<attachment_lines>`) its request
carried, so the reply on screen is what a model gets, without loading one.
"""

from __future__ import annotations

import json
import random
import re
import sys
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from pr_ui_scenes._common import Session, api_delete, api_get, api_post  # noqa: E402
from studio_test_kit.auth import seed_init_script  # noqa: E402
from studio_test_kit.ui import open_chat, send_prompt  # noqa: E402

NAME, MODEL = "Echo of the request", "numbered-lines-received"
BLOCK = re.compile(r"<attachment_lines name=(.*?)>\n(.*?)\n</attachment_lines>", re.S)


def source(count: int) -> list[str]:
    rnd = random.Random(1)
    left = "amber birch cedar delta ember frost grove hazel ivory jade koala lemon maple north olive".split()
    right = "anchor basket candle drawer engine fabric garden hammer island jacket kettle ladder mirror".split()
    names = [f"{a}_{b}" for a in left for b in right]
    rnd.shuffle(names)
    return [
        f"{n} = round({names[i - 1]} * 1.{rnd.randint(2, 99)}, 2)"
        for i, n in enumerate(names[:count])
    ]


def last_user_text(body: dict) -> str:
    content = [m for m in body["messages"] if m["role"] == "user"][-1]["content"]
    return content if isinstance(content, str) else "\n".join(p.get("text", "") for p in content)


def stand_in(question: str, asked: list[str]):
    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *_):
            pass

        def do_GET(self):
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.end_headers()
            self.wfile.write(
                json.dumps({"object": "list", "data": [{"id": MODEL, "object": "model"}]}).encode()
            )

        def do_POST(self):
            body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            sent = last_user_text(body) if body.get("messages") else ""
            reply = question
            if question in sent and "prices.py" in sent:
                asked.append(sent)
                found = BLOCK.findall(sent)
                reply = (
                    "Numbered lines sent with this question:\n"
                    + "\n".join(f"```text\n{name}\n{lines}\n```" for name, lines in found)
                    if found
                    else "Numbered lines sent with this question: none."
                )
            chunk = {"id": "x", "object": "chat.completion.chunk", "model": MODEL}
            frames = [
                {
                    **chunk,
                    "choices": [{"index": 0, "delta": {"role": "assistant", "content": reply}}],
                },
                {**chunk, "choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}]},
            ]
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.end_headers()
            self.wfile.write(
                (
                    "".join(f"data: {json.dumps(f)}\n\n" for f in frames) + "data: [DONE]\n\n"
                ).encode()
            )

    return Handler


async def drive(
    session: Session,
    out_dir: Path,
    label: str,
    *,
    line: int = 163,
    question: str = "",
) -> tuple[list[Path], dict]:
    text = source(182)
    file = out_dir / "prices.py"
    file.write_text("\n".join(text) + "\n", encoding = "utf-8")
    question = question or f"What does line {line} do?"

    for row in api_get(session, "/api/providers/") or []:
        if row.get("display_name") == NAME:
            api_delete(session, f"/api/providers/{row['id']}")
    asked: list[str] = []
    server = ThreadingHTTPServer(("127.0.0.1", 0), stand_in(question, asked))
    threading.Thread(target = server.serve_forever, daemon = True).start()
    provider = api_post(
        session,
        "/api/providers/",
        {
            "provider_type": "vllm",
            "display_name": NAME,
            "base_url": f"http://127.0.0.1:{server.server_port}/v1",
            "models": [MODEL],
            "available_models": [MODEL],
        },
    )["id"]
    init = seed_init_script(
        session,
        [],
        extra_local_storage = {
            "unsloth_chat_last_external_checkpoint": f"external::{provider}::{MODEL}",
            "unsloth_chat_external_provider_keys": json.dumps({provider: "stand-in"}),
            "unsloth_chat_auto_title": "false",
        },
    )

    async with open_chat(
        session.base_url, init_scripts = [init], viewport = (1440, 900), headless = True
    ) as sp:
        page = sp.page
        posts: list[str] = []
        page.on("request", lambda r: posts.append(r.url) if r.method == "POST" else None)
        await page.wait_for_function(
            "(id) => (localStorage.getItem('unsloth_chat_external_providers') || '').includes(id)",
            arg = provider,
            timeout = 60_000,
        )
        await page.locator('button[aria-label="Tools and attachments"]:visible').first.click()
        async with page.expect_file_chooser(timeout = 20_000) as chooser:
            await page.get_by_text("Add photos & files").first.click()
        await (await chooser.value).set_files(str(file))
        await page.wait_for_timeout(2500)
        await send_prompt(sp, question)
        reply = page.locator(".aui-assistant-message-content").last
        try:
            for left in (2, 1, 0):  # a busy machine can drop the first connection
                try:
                    await reply.get_by_text(
                        "Numbered lines sent with this question"
                    ).first.wait_for(timeout = 60_000)
                    break
                except Exception:
                    if not left:
                        raise
                    await page.get_by_role("button", name = "Retry").last.click(timeout = 10_000)
        except Exception as exc:
            await page.screenshot(path = str(out_dir / "failed.png"))
            raise RuntimeError(f"no reply; the page posted to {posts}") from exc
        await page.wait_for_timeout(1500)
        await page.locator('[data-role="user"]').last.get_by_text("prices.py").first.click()
        name = text[line - 1].split(" = ")[0]
        await page.get_by_text(
            re.compile(rf"^\s*{name}\s*=|^{name}$")
        ).last.scroll_into_view_if_needed(timeout = 15_000)
        await page.wait_for_timeout(1200)
        shot = out_dir / f"{label.lower()}_line_{line}.png"
        await page.screenshot(path = str(shot), animations = "disabled")
        answer_text = await reply.inner_text()

    server.shutdown()
    if not asked:
        raise RuntimeError("no request with the question")
    found = BLOCK.findall(asked[-1])
    return [shot], {
        "file_sent": text[line - 1] in asked[-1],
        "numbered_lines_sent": [list(f) for f in found],
        "true_line": text[line - 1],
        "reply_names_true_line": text[line - 1] in answer_text,
    }

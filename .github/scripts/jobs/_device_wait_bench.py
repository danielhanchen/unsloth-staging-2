"""Studio's cost while a reply is pending, on a real device (Windows / macOS / Linux), headed, with a real GPU.

Standalone: needs only `playwright` and `psutil`. Studio must already run at --url.
  python device_wait_bench.py --url http://127.0.0.1:8899 --home <UNSLOTH_STUDIO_HOME> --password <pw> \
      --browser msedge --label base --out results_base.json [--reps 3] [--dpr 1]

Per config: CPU % of the browser's whole process tree and, where nvidia-smi exists, mean GPU utilisation, over a
6 s window while the reply is pending (a local fake provider that holds its stream open). `frame` configs put the
sidebar in the Desktop app's pinned title-bar layout (Windows / Linux app), where the glass is one 100vw layer.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import shutil
import statistics
import subprocess
import threading
import time
import urllib.error
import urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import psutil
from playwright.async_api import async_playwright

WINDOW_S = 6.0
MODEL = "bench-model"


def sse(obj: dict) -> bytes:
    return b"data: " + json.dumps(obj).encode() + b"\n\n"


HEAD = sse(
    {
        "id": "b",
        "object": "chat.completion.chunk",
        "model": MODEL,
        "choices": [{"index": 0, "delta": {"role": "assistant", "content": ""}}],
    }
)


class PendingServer:
    """OpenAI-style endpoint that answers every completion with a stream held open for `hold` seconds."""

    def __init__(self, hold: float = 40.0):
        hold_s = hold

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, *_a):
                pass

            def _cors(self):
                self.send_header("Access-Control-Allow-Origin", "*")
                self.send_header("Access-Control-Allow-Headers", "*")
                self.send_header("Access-Control-Allow-Methods", "GET, POST, OPTIONS")

            def do_OPTIONS(self):
                self.send_response(204)
                self._cors()
                self.end_headers()

            def do_GET(self):
                body = json.dumps(
                    {"object": "list", "data": [{"id": MODEL, "object": "model"}]}
                ).encode()
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self._cors()
                self.end_headers()
                self.wfile.write(body)

            def do_POST(self):
                self.rfile.read(int(self.headers.get("Content-Length") or 0))
                self.send_response(200)
                self.send_header("Content-Type", "text/event-stream")
                self.send_header("Cache-Control", "no-cache")
                self._cors()
                self.end_headers()
                try:
                    self.wfile.write(HEAD)
                    self.wfile.flush()
                    time.sleep(hold_s)
                    self.wfile.write(
                        sse(
                            {
                                "id": "b",
                                "object": "chat.completion.chunk",
                                "model": MODEL,
                                "choices": [
                                    {
                                        "index": 0,
                                        "delta": {"content": "ok"},
                                        "finish_reason": "stop",
                                    }
                                ],
                            }
                        )
                    )
                    self.wfile.write(b"data: [DONE]\n\n")
                except OSError:
                    pass

        self.httpd = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.port = self.httpd.server_address[1]
        threading.Thread(target = self.httpd.serve_forever, daemon = True).start()


def call(
    url: str,
    method: str = "GET",
    payload = None,
    token: str | None = None,
    raw: bytes | None = None,
    ctype: str = "application/json",
):
    data = (
        raw if raw is not None else (json.dumps(payload).encode() if payload is not None else None)
    )
    req = urllib.request.Request(url, data = data, method = method)
    if data is not None:
        req.add_header("Content-Type", ctype)
    if token:
        req.add_header("Authorization", f"Bearer {token}")
    with urllib.request.urlopen(req, timeout = 60) as r:
        body = r.read()
    return json.loads(body) if body else {}


def login(base: str, home: Path, password: str) -> dict:
    boot = home / "auth" / ".bootstrap_password"
    if boot.exists():
        first = boot.read_text().strip()
        tok = call(f"{base}/api/auth/login", "POST", {"username": "unsloth", "password": first})
        return call(
            f"{base}/api/auth/change-password",
            "POST",
            {"current_password": first, "new_password": password},
            token = tok["access_token"],
        )
    return call(f"{base}/api/auth/login", "POST", {"username": "unsloth", "password": password})


def gpu_sampler():
    """Mean GPU utilisation (%) sampled every 250 ms between start() and stop(); None without nvidia-smi."""
    exe = shutil.which("nvidia-smi")
    samples: list[float] = []
    stop = threading.Event()

    def run():
        while not stop.is_set():
            try:
                out = subprocess.run(
                    [exe, "--query-gpu=utilization.gpu", "--format=csv,noheader,nounits"],
                    capture_output = True,
                    text = True,
                    timeout = 5,
                ).stdout
                samples.append(float(out.strip().splitlines()[0]))
            except Exception:  # noqa: BLE001
                pass
            stop.wait(0.25)

    t = threading.Thread(target = run, daemon = True)
    if exe:
        t.start()

    def finish():
        stop.set()
        if exe:
            t.join(3)
        return round(statistics.mean(samples), 1) if samples else None

    return finish


def browser_cpu() -> float:
    total = 0.0
    for p in psutil.Process().children(recursive = True):
        try:
            t = p.cpu_times()
            total += t.user + t.system
        except psutil.Error:
            pass
    return total


async def measure(seconds: float = WINDOW_S) -> dict:
    finish = gpu_sampler()
    c0, t0 = browser_cpu(), time.monotonic()
    await asyncio.sleep(seconds)
    c1, t1 = browser_cpu(), time.monotonic()
    return {"cpu_pct": round(100 * (c1 - c0) / (t1 - t0), 1), "gpu_util": finish()}


FRAME_JS = """() => { document.documentElement.style.setProperty('--studio-custom-titlebar-height', '34px');
  const c = document.querySelector('[data-slot="sidebar-container"]'); if (c) c.setAttribute('data-windows-glass-frame', 'true'); return !!c; }"""
STATE_JS = """() => ({ glass: document.documentElement.getAttribute('data-glass'), static: !!document.querySelector('[data-glass-static]'),
  dpr: devicePixelRatio, ua: navigator.userAgent, waiting: !!document.querySelector('.generating-glint'),
  anims: document.getAnimations().filter(a => a.playState === 'running').map(a => a.animationName || a.constructor.name).slice(0, 12),
  frame: (() => { const f = document.querySelector('[data-windows-glass-frame]'); if (!f) return null; const cs = getComputedStyle(f, '::before');
    return [cs.content, cs.backdropFilter, cs.width]; })() })"""


async def run_config(pw, args, base: str, tok: dict, provider_id: str, cfg: dict) -> dict:
    mat = cfg.get("material", "solid")
    call(
        f"{base}/api/settings/client-preferences",
        "PUT",
        {"material": {"material": mat, "style": mat if mat != "solid" else "liquid-3d"}},
        token = tok["access_token"],
    )
    seed = {
        "unsloth_auth_token": tok["access_token"],
        "unsloth_auth_refresh_token": tok.get("refresh_token", ""),
        "unsloth_chat_external_providers": "[]",
        "unsloth_chat_external_provider_keys": "{}",
        "unsloth_chat_connections_enabled": "true",
        "unsloth_chat_auto_title": "false",
        "unsloth_chat_tools_enabled": "false",
        "unsloth_chat_code_tools_enabled": "false",
        "unsloth_chat_mcp_enabled": "false",
        "unsloth_chat_deep_research_enabled": "false",
        "unsloth_chat_last_external_checkpoint": f"external::{provider_id}::{MODEL}",
    }
    if mat != "solid":
        seed["unsloth_window_material"] = json.dumps(
            {"state": {"material": mat, "style": mat}, "version": 0}
        )
    seed.update(cfg.get("ls", {}))
    init = (
        "(() => { const s = %s; for (const k of Object.keys(s)) try { localStorage.setItem(k, s[k]); } catch (e) {} })();"
        % json.dumps(seed)
    )
    launcher = pw.webkit if args.browser == "webkit" else pw.chromium
    kw = {"headless": not args.headed}
    if args.browser in ("msedge", "chrome"):
        kw["channel"] = args.browser
    browser = await launcher.launch(**kw)
    ctx_kw = {"viewport": {"width": 1500, "height": 950}}
    if args.dpr:
        ctx_kw["device_scale_factor"] = args.dpr
    ctx = await browser.new_context(**ctx_kw)
    await ctx.add_init_script(init)
    page = await ctx.new_page()
    out: dict = {"config": cfg, "label": args.label}
    try:
        await page.goto(base + "/")
        await page.wait_for_timeout(5000)
        if cfg.get("frame"):
            out["frame_set"] = await page.evaluate(FRAME_JS)
            await page.wait_for_timeout(1500)
        out["idle_state"] = await page.evaluate(STATE_JS)
        out["idle"] = await measure()
        box = page.locator("form:has(textarea) textarea").first
        await box.click()
        await box.fill("Say something when you are ready.")
        await box.press("Enter")
        await page.wait_for_selector(".generating-glint", timeout = 15000)
        await page.mouse.move(1400, 900)
        await page.wait_for_timeout(2500)
        out["wait_state"] = await page.evaluate(STATE_JS)
        out["wait"] = await measure()
        if args.shots:
            shot = Path(args.out).with_suffix("").as_posix() + f"_{cfg['name']}.png"
            await page.screenshot(path = shot)
            out["shot"] = shot
    except Exception as e:  # noqa: BLE001
        out["error"] = repr(e)[:500]
    finally:
        await ctx.close()
        await browser.close()
    return out


CONFIGS = [
    {"name": "solid"},
    {"name": "liquid3d", "material": "liquid-3d"},
    {"name": "frosted", "material": "frosted"},
    {"name": "frame_liquid3d", "material": "liquid-3d", "frame": True},
    {"name": "frame_frosted", "material": "frosted", "frame": True},
    {
        "name": "frame_liquid3d_static_off",
        "material": "liquid-3d",
        "frame": True,
        "ls": {"unsloth_static_glass": "0"},
    },
]


async def amain(args) -> None:
    base = args.url.rstrip("/")
    tok = login(base, Path(args.home), args.password)
    server = PendingServer()
    for p in call(f"{base}/api/providers/", token = tok["access_token"]) or []:
        if p.get("display_name") == "Wait Bench":
            call(f"{base}/api/providers/{p['id']}", "DELETE", token = tok["access_token"])
    pid = call(
        f"{base}/api/providers/",
        "POST",
        {
            "provider_type": "custom",
            "display_name": "Wait Bench",
            "base_url": f"http://127.0.0.1:{server.port}/v1",
            "models": [MODEL],
            "available_models": [MODEL],
        },
        token = tok["access_token"],
    )["id"]
    configs = [c for c in CONFIGS if not args.only or c["name"] in args.only.split(",")]
    results = []
    async with async_playwright() as pw:
        for rep in range(args.reps):
            for cfg in configs:
                r = await run_config(pw, args, base, tok, pid, cfg)
                r["rep"] = rep
                results.append(r)
                print(
                    json.dumps(
                        {
                            k: r.get(k)
                            for k in (
                                "label",
                                "rep",
                                "config",
                                "idle",
                                "wait",
                                "wait_state",
                                "error",
                            )
                        }
                    )[:700],
                    flush = True,
                )
                Path(args.out).write_text(json.dumps(results, indent = 1))
    call(
        f"{base}/api/settings/client-preferences",
        "PUT",
        {"material": {"material": "solid", "style": "liquid-3d"}},
        token = tok["access_token"],
    )
    print(
        f"\nSUMMARY {args.label} (median over reps): config | idle cpu | wait cpu | wait gpu util | static"
    )
    for cfg in configs:
        rows = [r for r in results if r["config"]["name"] == cfg["name"] and "wait" in r]
        if rows:
            gpus = [r["wait"]["gpu_util"] for r in rows if r["wait"]["gpu_util"] is not None]
            print(
                f"{cfg['name']:28s} {statistics.median(r['idle']['cpu_pct'] for r in rows):6.1f} "
                f"{statistics.median(r['wait']['cpu_pct'] for r in rows):6.1f} "
                f"{statistics.median(gpus) if gpus else '-':>6} {rows[-1]['wait_state'].get('static')}"
            )


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", required = True)
    ap.add_argument("--home", required = True)
    ap.add_argument("--password", required = True)
    ap.add_argument(
        "--browser", default = "chromium", choices = ["chromium", "msedge", "chrome", "webkit"]
    )
    ap.add_argument("--headed", action = "store_true")
    ap.add_argument("--dpr", type = float, default = 0)
    ap.add_argument("--label", default = "run")
    ap.add_argument("--out", required = True)
    ap.add_argument("--reps", type = int, default = 3)
    ap.add_argument("--only", default = "")
    ap.add_argument("--shots", action = "store_true")
    asyncio.run(amain(ap.parse_args()))

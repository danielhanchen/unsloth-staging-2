#!/usr/bin/env python3
"""Real Unsloth Desktop (Tauri) CPU while a chat reply is pending (issue 24446).

Drives a measurement-only Desktop build (jobs/desktop_wait.py patch_shell(): own bundle id, UIPERF_HOME profile root,
UIPERF_BENCH_JS init script) against an existing Studio install, in an isolated profile:

    python desktop_wait_bench.py --bin unsloth-studio-head --studio-root STUDIO_HOME --password PW \
        --label head --out head.json [--materials solid,liquid-3d,frosted] [--reps 3] [--display :97]

The init script seeds the chat model (a local provider whose stream never finishes), sends one message
after --send-after seconds and posts the page state (waiting, glass, frame, static copy) back here.
CPU = whole app process tree (shell + webview + backend), one core = 100, per --window s.
"""

from __future__ import annotations

import argparse
import json
import os
import platform
import shutil
import signal
import statistics
import subprocess
import sys
import tempfile
import threading
import time
import urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import psutil

sys.path.insert(0, str(Path(__file__).resolve().parent))
from _device_wait_bench import MODEL, PendingServer, call, gpu_sampler, login  # noqa: E402

WIN = os.name == "nt"
STATE: dict = {}


class StateServer:
    def __init__(self):
        class H(BaseHTTPRequestHandler):
            def log_message(self, *_a):
                pass

            def do_OPTIONS(self):
                self.send_response(204)
                self.send_header("Access-Control-Allow-Origin", "*")
                self.send_header("Access-Control-Allow-Headers", "*")
                self.end_headers()

            def do_POST(self):
                body = self.rfile.read(int(self.headers.get("Content-Length") or 0))
                try:
                    STATE.update(json.loads(body))
                    STATE["_t"] = time.monotonic()
                except ValueError:
                    pass
                self.send_response(204)
                self.send_header("Access-Control-Allow-Origin", "*")
                self.end_headers()

        self.httpd = ThreadingHTTPServer(("127.0.0.1", 0), H)
        self.port = self.httpd.server_address[1]
        threading.Thread(target = self.httpd.serve_forever, daemon = True).start()


JS = r"""(() => {
  if (!/^(tauri:|https?:\/\/tauri\.localhost)/.test(location.href) && location.hostname !== 'tauri.localhost') return;
  const seed = __SEED__;
  for (const k of Object.keys(seed)) try { localStorage.setItem(k, seed[k]); } catch (e) {}
  const report = () => fetch('http://127.0.0.1:__SPORT__/s', { method: 'POST', body: JSON.stringify({
    href: location.href, waiting: !!document.querySelector('.generating-glint'),
    static: !!document.querySelector('[data-glass-static]'), glass: document.documentElement.getAttribute('data-glass'),
    frame: !!document.querySelector('[data-windows-glass-frame]'), dpr: devicePixelRatio,
    classes: document.documentElement.className, textarea: !!document.querySelector('form textarea'),
    sent: sessionStorage.getItem('uiperf_sent') === '1', ua: navigator.userAgent,
    anims: document.getAnimations().filter(a => a.playState === 'running').map(a => a.animationName || '').slice(0, 12) }) }).catch(() => {});
  setInterval(report, 1000);
  const css = __CSS__;
  if (css) document.addEventListener('DOMContentLoaded', () => { const st = document.createElement('style'); st.textContent = css; document.head.append(st); });
  const send = () => {
    if (sessionStorage.getItem('uiperf_sent') === '1') return;
    const t = document.querySelector('form textarea');
    if (!t) return void setTimeout(send, 1000);
    Object.getOwnPropertyDescriptor(HTMLTextAreaElement.prototype, 'value').set.call(t, 'Say something when you are ready.');
    t.dispatchEvent(new Event('input', { bubbles: true }));
    setTimeout(() => {
      t.dispatchEvent(new KeyboardEvent('keydown', { key: 'Enter', code: 'Enter', keyCode: 13, which: 13, bubbles: true, cancelable: true }));
      sessionStorage.setItem('uiperf_sent', '1');
    }, 600);
  };
  setTimeout(send, __SEND_MS__);
})();"""


def tree(proc: psutil.Process) -> list[psutil.Process]:
    try:
        return [proc] + proc.children(recursive = True)
    except psutil.Error:
        return []


EXTRA_NAMES: list[str] = []


def windowserver_s() -> float | None:
    """WindowServer's CPU seconds (macOS; ps reads root processes that psutil may not)."""
    if sys.platform != "darwin":
        return None
    out = subprocess.run(["ps", "-A", "-o", "time=,comm="], capture_output = True, text = True).stdout
    for line in out.splitlines():
        t, _, comm = line.strip().partition(" ")
        if comm.strip().endswith("/WindowServer"):
            days, _, hms = t.rpartition("-")
            parts = [float(x) for x in hms.split(":")]
            secs = sum(v * 60**i for i, v in enumerate(reversed(parts)))
            return secs + (int(days) * 86400 if days else 0)
    return None


def cpu_window(root: psutil.Process, seconds: float) -> dict:
    procs = tree(root)
    seen = {p.pid for p in procs}
    for p in psutil.process_iter(["name"]):
        if p.pid not in seen and any(n == (p.info["name"] or "") for n in EXTRA_NAMES):
            procs.append(p)
    t0 = {}
    for p in procs:
        try:
            c = p.cpu_times()
            t0[p.pid] = (p, c.user + c.system, p.name())
        except psutil.Error:
            pass
    ws0 = windowserver_s()
    time.sleep(seconds)
    ws1 = windowserver_s()
    per: dict[str, float] = {}
    for pid, (p, before, name) in t0.items():
        try:
            c = p.cpu_times()
            per[name] = per.get(name, 0.0) + (c.user + c.system - before)
        except psutil.Error:
            pass
    ws = round(100 * (ws1 - ws0) / seconds, 1) if ws0 is not None and ws1 is not None else None
    return {
        "total": round(100 * sum(per.values()) / seconds, 1),
        "windowserver": ws,
        "with_windowserver": round(100 * sum(per.values()) / seconds + ws, 1)
        if ws is not None
        else None,
        "by_name": {
            k: round(100 * v / seconds, 1)
            for k, v in sorted(per.items(), key = lambda kv: -kv[1])[:8]
        },
    }


def kill_tree(proc: subprocess.Popen):
    if WIN:
        subprocess.run(["taskkill", "/T", "/F", "/PID", str(proc.pid)], capture_output = True)
        return
    try:
        os.killpg(proc.pid, signal.SIGTERM)
        proc.wait(timeout = 20)
    except (ProcessLookupError, subprocess.TimeoutExpired):
        try:
            os.killpg(proc.pid, signal.SIGKILL)
        except ProcessLookupError:
            pass


def window_bbox(pids: set[int]):
    """Screen rect of the largest visible top-level window owned by one of pids (Windows only)."""
    import ctypes
    from ctypes import wintypes

    user32 = ctypes.windll.user32
    best: list = []

    def cb(hwnd, _l):
        pid = wintypes.DWORD()
        user32.GetWindowThreadProcessId(hwnd, ctypes.byref(pid))
        if pid.value in pids and user32.IsWindowVisible(hwnd):
            r = wintypes.RECT()
            user32.GetWindowRect(hwnd, ctypes.byref(r))
            area = (r.right - r.left) * (r.bottom - r.top)
            if area > 0 and (not best or area > best[0]):
                best[:] = [area, (r.left, r.top, r.right, r.bottom)]
        return True

    user32.EnumWindows(ctypes.WINFUNCTYPE(wintypes.BOOL, wintypes.HWND, wintypes.LPARAM)(cb), 0)
    return best[1] if best else None


def screenshot(
    path: Path,
    display: str | None,
    root: psutil.Process | None = None,
) -> bool:
    try:
        from PIL import ImageGrab

        if WIN or sys.platform == "darwin":
            bbox = window_bbox({p.pid for p in tree(root)}) if (WIN and root) else None
            if bbox is None:
                print(
                    "screenshot skipped: no app window rect (whole-screen grabs are not taken on a shared machine)"
                )
                return False
            img = ImageGrab.grab(bbox = bbox, all_screens = True)
        else:
            img = ImageGrab.grab(xdisplay = display)
        img.save(path)
        return True
    except Exception as e:  # noqa: BLE001
        print("screenshot failed:", e)
        return False


def studio_session(args, fn):
    """Start the Studio alone, log in, run fn(base, token), stop it."""
    exe = Path(args.studio_root) / "bin" / ("unsloth.exe" if WIN else "unsloth")
    port = 8961
    env = dict(os.environ, UNSLOTH_STUDIO_HOME = str(args.studio_root))
    log = open(Path(args.workdir) / "prep_studio.log", "a")
    kw = (
        {"creationflags": subprocess.CREATE_NEW_PROCESS_GROUP}
        if WIN
        else {"start_new_session": True}
    )
    p = subprocess.Popen(
        [str(exe), "studio", "-p", str(port)], env = env, stdout = log, stderr = subprocess.STDOUT, **kw
    )
    base = f"http://127.0.0.1:{port}"
    try:
        for _ in range(180):
            try:
                with urllib.request.urlopen(base + "/api/health", timeout = 5):
                    break
            except Exception:  # noqa: BLE001
                time.sleep(2)
        tok = login(base, Path(args.studio_root), args.password)
        if "access_token" not in tok:
            tok = call(
                f"{base}/api/auth/login", "POST", {"username": "unsloth", "password": args.password}
            )
        return fn(base, tok["access_token"])
    finally:
        kill_tree(p)
        time.sleep(2)


def add_provider(args, base: str, token: str) -> str:
    for prov in call(f"{base}/api/providers/", token = token) or []:
        if prov.get("display_name") == "Wait Bench":
            call(f"{base}/api/providers/{prov['id']}", "DELETE", token = token)
    pid = call(
        f"{base}/api/providers/",
        "POST",
        {
            "provider_type": "custom",
            "display_name": "Wait Bench",
            "base_url": f"http://127.0.0.1:{args.pending_port}/v1",
            "api_key": "x",
            "models": [MODEL],
        },
        token = token,
    )
    return pid.get("id") or pid.get("provider_id")


PREFS: dict = {}


def set_material(base: str, token: str, mat: str):
    call(
        f"{base}/api/settings/client-preferences",
        "PUT",
        {"material": {"material": mat, "style": mat if mat != "solid" else "liquid-3d"}},
        token = token,
    )
    if PREFS:
        call(f"{base}/api/settings/personalization", "PUT", PREFS, token = token)


def run_one(args, provider_id: str, material: str, rep: int, sport: int) -> dict:
    home = Path(tempfile.mkdtemp(prefix = f"home_{args.label}_", dir = args.workdir))
    (home / ".unsloth").mkdir()
    (home / ".unsloth" / "desktop_studio_home").write_text(
        str(Path(args.studio_root).resolve()), encoding = "utf-8"
    )
    seed = {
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
    seed.update(json.loads(args.seed_json or "{}"))
    if material != "solid":
        seed["unsloth_window_material"] = json.dumps(
            {"state": {"material": material, "style": material}, "version": 0}
        )
    js_path = home / "bench.js"
    js_path.write_text(
        JS.replace("__SEED__", json.dumps(seed))
        .replace("__SPORT__", str(sport))
        .replace("__SEND_MS__", str(int(args.send_after * 1000)))
        .replace("__CSS__", json.dumps(args.css)),
        encoding = "utf-8",
    )
    env = dict(os.environ, UIPERF_BENCH_JS = str(js_path), UIPERF_HOME = str(home))
    env.pop("UNSLOTH_STUDIO_HOME", None)
    if not WIN:
        env.update(
            HOME = str(home),
            XDG_CONFIG_HOME = str(home / ".config"),
            XDG_DATA_HOME = str(home / ".local/share"),
            XDG_CACHE_HOME = str(home / ".cache"),
            XDG_RUNTIME_DIR = str(home / "run"),
        )
        (home / "run").mkdir(mode = 0o700)
        if args.display:
            env["DISPLAY"] = args.display
            env.pop("WAYLAND_DISPLAY", None)
    STATE.clear()
    log = open(home / "desktop.log", "w")
    kw = (
        {"creationflags": subprocess.CREATE_NEW_PROCESS_GROUP}
        if WIN
        else {"start_new_session": True}
    )
    app = subprocess.Popen(
        [str(Path(args.bin).resolve())], env = env, stdout = log, stderr = subprocess.STDOUT, **kw
    )
    root = psutil.Process(app.pid)
    out: dict = {"label": args.label, "material": material, "rep": rep}
    try:
        t0 = time.monotonic()
        while time.monotonic() - t0 < args.load_timeout and not STATE.get("textarea"):
            time.sleep(1)
        out["load_s"] = round(time.monotonic() - t0, 1)
        if not STATE.get("textarea"):
            out["error"] = "chat composer never appeared"
            out["state"] = dict(STATE)
            return out
        time.sleep(3)
        if not STATE.get("sent"):
            out["idle_state"] = dict(STATE)
            out["idle"] = cpu_window(root, args.window)
        while time.monotonic() - t0 < args.load_timeout + args.send_after and not STATE.get(
            "waiting"
        ):
            time.sleep(0.5)
        if not STATE.get("waiting"):
            out["error"] = "reply never went pending"
            out["state"] = dict(STATE)
            return out
        time.sleep(2.5)
        out["wait_state"] = dict(STATE)
        finish = gpu_sampler()
        out["wait"] = cpu_window(root, args.window)
        out["wait"]["gpu_util"] = finish()
        out["wait_after"] = {"waiting": STATE.get("waiting")}
        if rep == 0:
            shot = Path(args.out).with_name(f"{args.label}_{material}.png")
            out["shot"] = shot.name if screenshot(shot, args.display, root) else None
        return out
    finally:
        kill_tree(app)
        time.sleep(2)
        shutil.rmtree(home, ignore_errors = True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--bin", required = True)
    ap.add_argument("--studio-root", required = True)
    ap.add_argument("--password", required = True)
    ap.add_argument("--label", required = True)
    ap.add_argument("--out", required = True)
    ap.add_argument("--materials", default = "solid,liquid-3d,frosted")
    ap.add_argument("--reps", type = int, default = 3)
    ap.add_argument("--window", type = float, default = 8.0)
    ap.add_argument("--send-after", type = float, default = 25.0)
    ap.add_argument("--load-timeout", type = float, default = 180.0)
    ap.add_argument("--display", default = None)
    ap.add_argument("--workdir", default = None)
    ap.add_argument(
        "--prefs-json",
        default = "",
        help = "server personalization payload (appearance: palette...), as a JSON object",
    )
    ap.add_argument("--seed-json", default = "", help = "extra localStorage entries, as a JSON object")
    ap.add_argument("--css", default = "", help = "stylesheet injected into the app page (diagnostics)")
    ap.add_argument(
        "--extra-names", default = "", help = "comma list of process names counted with the app tree"
    )
    args = ap.parse_args()
    PREFS.update(json.loads(args.prefs_json or "{}"))
    EXTRA_NAMES.extend(n for n in args.extra_names.split(",") if n)
    args.workdir = args.workdir or tempfile.mkdtemp(prefix = "desk_bench_")
    Path(args.workdir).mkdir(parents = True, exist_ok = True)
    pending = PendingServer(hold = 600)
    args.pending_port = pending.port
    sserver = StateServer()
    provider_id = studio_session(args, lambda b, t: add_provider(args, b, t))
    print("provider", provider_id, "platform", platform.platform(), flush = True)
    rows = []
    for mat in args.materials.split(","):
        studio_session(args, lambda b, t: set_material(b, t, mat))
        for rep in range(args.reps):
            r = run_one(args, provider_id, mat, rep, sserver.port)
            rows.append(r)
            Path(args.out).write_text(json.dumps(rows, indent = 1), encoding = "utf-8")
            ws = r.get("wait_state", {})
            print(
                f"{args.label} {mat} rep{rep}: idle {r.get('idle', {}).get('total')} wait {r.get('wait', {}).get('total')}"
                f" static={ws.get('static')} frame={ws.get('frame')} glass={ws.get('glass')} err={r.get('error')}",
                flush = True,
            )
    print(f"\nSUMMARY {args.label}: material | idle cpu | wait cpu | static | frame")
    for mat in args.materials.split(","):
        rs = [r for r in rows if r["material"] == mat and "wait" in r]
        if not rs:
            print(f"{mat:12s} no data")
            continue
        idle = [r["idle"]["total"] for r in rs if "idle" in r]
        print(
            f"{mat:12s} {statistics.median(idle) if idle else '-':>6} {statistics.median(r['wait']['total'] for r in rs):>6}"
            f" {rs[-1]['wait_state'].get('static')} {rs[-1]['wait_state'].get('frame')}"
        )


if __name__ == "__main__":
    main()

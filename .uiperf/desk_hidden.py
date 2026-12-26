"""Windows: what the real Desktop page does while its window is minimised or in the tray, base vs head shell.
desk_hidden.py --patch hid.patch --out DIR [--reps 2]   (run in a checkout of upstream main; builds both shells from it)
Per side: visibilityState, frames/s, CPU, private memory, GPU memory while shown / minimised / in the tray; keys typed right after
each return reach the composer; a reply that streams while hidden is complete; 10 fast minimise/restore rounds end shown."""
import argparse, ctypes, json, os, platform, secrets, shutil, subprocess, sys, tempfile, threading, time
from ctypes import wintypes
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
HERE = Path(__file__).resolve().parent; sys.path.insert(0, str(HERE)); sys.path.insert(0, str(HERE.parent.parent/"jobs"))
import psutil
import _desk_bench as db
from _device_wait_bench import HEAD, MODEL, sse
from desktop_wait import patch_shell, sh
u = ctypes.windll.user32; SW_MIN, SW_RESTORE = 6, 9
TOKENS = 100
class Drip:  # one token every 0.2 s: 20 s of reply
    def __init__(self):
        outer = self; self.sent = 0; self.posts = []; self.ends = []; self.done = threading.Event()
        class H(BaseHTTPRequestHandler):
            def log_message(self, *a): pass
            def cors(self): [self.send_header(k, "*") for k in ("Access-Control-Allow-Origin", "Access-Control-Allow-Headers", "Access-Control-Allow-Methods")]
            def do_OPTIONS(self): self.send_response(204); self.cors(); self.end_headers()
            def do_GET(self):
                b = json.dumps({"object": "list", "data": [{"id": MODEL, "object": "model"}]}).encode(); self.send_response(200); self.send_header("Content-Type", "application/json"); self.cors(); self.end_headers(); self.wfile.write(b)
            def do_POST(self):
                self.rfile.read(int(self.headers.get("Content-Length") or 0)); self.send_response(200); self.send_header("Content-Type", "text/event-stream"); self.cors(); self.end_headers(); outer.sent = 0; outer.done.clear(); outer.posts.append(time.time())
                try:
                    self.wfile.write(HEAD); self.wfile.flush()
                    for i in range(TOKENS):
                        self.wfile.write(sse({"id": "b", "object": "chat.completion.chunk", "model": MODEL, "choices": [{"index": 0, "delta": {"content": f"tok{i} "}, "finish_reason": None}]})); self.wfile.flush(); outer.sent = i + 1; time.sleep(0.2)
                    self.wfile.write(sse({"id": "b", "object": "chat.completion.chunk", "model": MODEL, "choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}]})); self.wfile.write(b"data: [DONE]\n\n"); self.wfile.flush()
                except OSError as e: print("drip:", e)
                outer.ends.append(time.time()); outer.done.set()
        self.httpd = ThreadingHTTPServer(("127.0.0.1", 0), H); self.port = self.httpd.server_address[1]; threading.Thread(target=self.httpd.serve_forever, daemon=True).start()
JS = r"""(() => {
  if (location.hostname !== 'tauri.localhost' && !/^tauri:/.test(location.href)) return;
  const seed = __SEED__; for (const k in seed) try { localStorage.setItem(k, seed[k]) } catch (e) {}
  let raf = 0, on = false, changes = [], sent = false, firstFrame = null; const tick = () => { raf++; if (on) requestAnimationFrame(tick) };
  document.addEventListener('visibilitychange', () => { changes.push([Date.now(), document.visibilityState]); if (!document.hidden) { firstFrame = -1; requestAnimationFrame(() => { firstFrame = Date.now() }) } });
  const report = async () => { const t = document.querySelector('form textarea'); const a = [...document.querySelectorAll('[data-role="assistant"]')].pop();
    try { const r = await fetch('http://127.0.0.1:__SPORT__/s', { method: 'POST', body: JSON.stringify({ vis: document.visibilityState, raf, t: Date.now(), textarea: !!t, value: t && t.value, focused: document.hasFocus(), active: document.activeElement === t,
      changes, firstFrame, reply: a ? a.textContent.length : 0, last: a ? (a.textContent.match(/tok(\d+)/g) || []).length : 0, w: innerWidth, h: innerHeight }) }) } catch (e) {} };
  setInterval(report, 250);
  const cmd = new EventSource('http://127.0.0.1:__CPORT__/c'); const set = (t, v) => { Object.getOwnPropertyDescriptor(HTMLTextAreaElement.prototype, 'value').set.call(t, v); t.dispatchEvent(new Event('input', { bubbles: true })) };
  cmd.onmessage = (e) => { if (e.data === 'rafon') { if (!on) { on = true; requestAnimationFrame(tick) } return } if (e.data === 'rafoff') { on = false; return } const t = document.querySelector('form textarea'); if (!t) return; if (e.data === 'focus') t.focus(); if (e.data === 'clear') set(t, '');
    if (e.data.startsWith('send')) { set(t, e.data === 'send' ? 'Count for me.' : 'And once more.'); setTimeout(() => t.dispatchEvent(new KeyboardEvent('keydown', { key: 'Enter', code: 'Enter', keyCode: 13, which: 13, bubbles: true, cancelable: true })), 600) } };
})();"""
class Commands:
    def __init__(self):
        outer = self; self.q = []; self.cv = threading.Condition()
        class H(BaseHTTPRequestHandler):
            def log_message(self, *a): pass
            def do_GET(self):
                self.send_response(200); self.send_header("Content-Type", "text/event-stream"); self.send_header("Access-Control-Allow-Origin", "*"); self.end_headers(); n = len(outer.q)
                try:
                    while True:
                        with outer.cv: outer.cv.wait_for(lambda: len(outer.q) > n, timeout=5)
                        self.wfile.write(b": k\n\n" if len(outer.q) == n else b"".join(f"data: {x}\n\n".encode() for x in outer.q[n:])); self.wfile.flush(); n = len(outer.q)
                except OSError: pass
        self.httpd = ThreadingHTTPServer(("127.0.0.1", 0), H); self.port = self.httpd.server_address[1]; threading.Thread(target=self.httpd.serve_forever, daemon=True).start()
    def send(self, x):
        with self.cv: self.q.append(x); self.cv.notify_all()
def main_window(pids, visible_only=False):
    best = []
    def cb(h, _):
        p = wintypes.DWORD(); u.GetWindowThreadProcessId(h, ctypes.byref(p))
        if p.value in pids and (u.IsWindowVisible(h) or not visible_only):
            c = ctypes.create_unicode_buffer(128); u.GetClassNameW(h, c, 128); t = ctypes.create_unicode_buffer(128); u.GetWindowTextW(h, t, 128); r = wintypes.RECT(); u.GetWindowRect(h, ctypes.byref(r)); best.append(((r.right-r.left)*(r.bottom-r.top), h, c.value, t.value))
        return True
    u.EnumWindows(ctypes.WINFUNCTYPE(wintypes.BOOL, wintypes.HWND, wintypes.LPARAM)(cb), 0); return sorted([b for b in best if b[2] == "Tauri Window" or "nsloth" in b[3]], reverse=True)
def type_keys(s):
    for ch in s.upper(): u.keybd_event(ord(ch), 0, 0, 0); time.sleep(.03); u.keybd_event(ord(ch), 0, 2, 0); time.sleep(.05)
def gpu_mb(pids):
    r = subprocess.run(["powershell", "-NoProfile", "-Command", "(Get-Counter '\\GPU Process Memory(*)\\Dedicated Usage' -ErrorAction SilentlyContinue).CounterSamples | % { $_.InstanceName + '=' + $_.CookedValue }"], capture_output=True, text=True).stdout; tot = 0; n = 0
    for line in r.splitlines():
        k, _, v = line.partition("=")
        if k.startswith("pid_") and int(k.split("_")[1]) in pids: tot += float(v); n += 1
    return round(tot / 2**20) if n else None
def mem(root):
    pr = db.tree(root); out = {"private_mb": 0, "working_set_mb": 0}
    for p in pr:
        try: m = p.memory_info(); out["private_mb"] += m.private / 2**20; out["working_set_mb"] += m.wset / 2**20
        except psutil.Error: pass
    return {k: round(v) for k, v in out.items()} | {"gpu_mb": gpu_mb({p.pid for p in pr})}
S = db.STATE; CMDS = []
def wait(pred, t=20):
    e = time.monotonic() + t
    while time.monotonic() < e:
        if pred(): return True
        time.sleep(.1)
    return False
def sample(root, label, settle=6, window=8):
    CMDS[-1].send("rafon"); time.sleep(settle); a = dict(S); time.sleep(4); b = dict(S); CMDS[-1].send("rafoff"); time.sleep(3); c = db.cpu_window(root, window)
    return {"label": label, "vis": b.get("vis"), "fps": round((b["raf"] - a["raf"]) * 1000 / max(1, b["t"] - a["t"]), 1), "cpu": c["total"], "cpu_by": c["by_name"], **mem(root)}
def typed(cmds, label):
    """Keys pressed now land in the composer, with no click."""
    v0 = S.get("value") or ""; type_keys("abc"); ok = wait(lambda: (S.get("value") or "").lower().endswith("abc"), 6); r = {"label": label, "ok": bool(ok and (S.get("value") or "").lower().endswith("abc")), "value": S.get("value"), "focused": S.get("focused"), "active": S.get("active")}; cmds.send("clear"); wait(lambda: not S.get("value"), 4); return r
def back(t0):
    ok = wait(lambda: S.get("vis") == "visible" and S.get("t", 0) > t0 and (S.get("firstFrame") or 0) != -1, 10); ff = S.get("firstFrame"); return {"visible": ok, "first_frame_ms": ff - t0 if ff and ff > t0 else None}
def run(binary, label, a, provider, drip, sport, env_extra):
    home = Path(tempfile.mkdtemp(prefix=f"h_{label}_", dir=a.workdir)); (home/".unsloth").mkdir(); (home/".unsloth"/"desktop_studio_home").write_text(str(Path(a.studio_root).resolve()), encoding="utf-8"); cmds = Commands(); CMDS.append(cmds)
    seed = {"unsloth_chat_external_providers": "[]", "unsloth_chat_external_provider_keys": "{}", "unsloth_chat_connections_enabled": "true", "unsloth_chat_auto_title": "false", "unsloth_chat_tools_enabled": "false", "unsloth_chat_code_tools_enabled": "false", "unsloth_chat_mcp_enabled": "false", "unsloth_chat_deep_research_enabled": "false", "unsloth_chat_last_external_checkpoint": f"external::{provider}::{MODEL}"}
    (home/"b.js").write_text(JS.replace("__SEED__", json.dumps(seed)).replace("__SPORT__", str(sport)).replace("__CPORT__", str(cmds.port)), encoding="utf-8")
    for cfg in (Path(os.environ["APPDATA"])/"ai.unsloth.uiperfbench", Path(os.environ["LOCALAPPDATA"])/"ai.unsloth.uiperfbench"): shutil.rmtree(cfg, ignore_errors=True); cfg.mkdir(parents=True, exist_ok=True); (cfg/"close-to-tray-v1").write_text(a.tray_text, encoding="utf-8")
    env = dict(os.environ, UIPERF_BENCH_JS=str(home/"b.js"), UIPERF_HOME=str(home), **env_extra); env.pop("UNSLOTH_STUDIO_HOME", None); S.clear(); log = open(a.out/f"{label}.app.log", "w")
    app = subprocess.Popen([str(binary)], env=env, stdout=log, stderr=subprocess.STDOUT, creationflags=subprocess.CREATE_NEW_PROCESS_GROUP); root = psutil.Process(app.pid); o = {"label": label, "samples": [], "typed": [], "back": {}}
    try:
        if not wait(lambda: S.get("textarea"), 300): o["error"] = "composer never appeared"; o["state"] = dict(S); return o
        time.sleep(8)
        if label == "warmup": time.sleep(20); o["warmup"] = True; return o  # the first start shows the welcome dialog once per Studio folder
        wins = main_window({app.pid}); o["windows"] = [w[1:] for w in wins][:5]; h = wins[0][1]; front = lambda: (u.keybd_event(0x12, 0, 0, 0), u.SetForegroundWindow(h), u.keybd_event(0x12, 0, 2, 0))
        front(); time.sleep(1); cmds.send("focus"); time.sleep(1); o["typed"].append(typed(cmds, "at start")); o["samples"].append(sample(root, "shown")); db.screenshot(a.out/f"{label}_1_shown.png", None, root)
        u.ShowWindow(h, SW_MIN); o["samples"].append(sample(root, "minimised", 10)); t0 = int(time.time()*1000); u.ShowWindow(h, SW_RESTORE); front(); o["back"]["restore"] = back(t0); time.sleep(.5); o["typed"].append(typed(cmds, "after restore")); o["samples"].append(sample(root, "restored")); db.screenshot(a.out/f"{label}_2_restored.png", None, root)
        u.PostMessageW(h, 0x0010, 0, 0); time.sleep(3); o["tray"] = {"window_visible": bool(u.IsWindowVisible(h)), "app_alive": app.poll() is None}
        if a.long_tray and app.poll() is None and not u.IsWindowVisible(h):
            t_in = time.time(); time.sleep(a.long_tray); gaps = []; last = S.get("t"); e = time.monotonic() + 130
            while time.monotonic() < e:
                if S.get("t") != last: gaps.append(S["t"] - last); last = S["t"]
                time.sleep(.05)
            drip.done.clear(); drip.posts.clear(); drip.ends.clear(); t0 = time.time(); cmds.send("send"); one = wait(lambda: drip.posts, 90); wait(lambda: drip.sent > 5, 20); cmds.send("send2"); two = wait(lambda: len(drip.posts) > 1, 150); wait(lambda: len(drip.ends) > 1, 90); time.sleep(2)
            o["long_tray"] = {"minutes_hidden": round((time.time()-t_in)/60, 1), "vis": S.get("vis"), "page_timer_gap_ms": {"median": sorted(gaps)[len(gaps)//2] if gaps else None, "max": max(gaps, default=None), "n": len(gaps)},
                "first_request_after_s": round(drip.posts[0]-t0, 1) if one else None, "first_reply_ends_s": round(drip.ends[0]-t0, 1) if drip.ends else None, "queued_request_after_first_end_s": round(drip.posts[1]-drip.ends[0], 1) if two and drip.ends else None, "tokens_on_page_while_hidden": S.get("last"), "sent": drip.sent, **mem(root)}
        if app.poll() is None and not u.IsWindowVisible(h):
            o["samples"].append(sample(root, "tray", 10)); t0 = int(time.time()*1000); second = subprocess.Popen([str(binary)], env=env, stdout=log, stderr=subprocess.STDOUT); o["back"]["second launch"] = back(t0); time.sleep(1); o["back"]["second launch"]["exit"] = second.poll(); front(); time.sleep(.5); o["typed"].append(typed(cmds, "after tray")); o["samples"].append(sample(root, "shown again")); db.screenshot(a.out/f"{label}_3_from_tray.png", None, root)
        for _ in range(10): u.ShowWindow(h, SW_MIN); time.sleep(.15); u.ShowWindow(h, SW_RESTORE); time.sleep(.15)
        front(); time.sleep(2); o["after_10_rounds"] = {"vis": S.get("vis"), "iconic": bool(u.IsIconic(h))}; o["typed"].append(typed(cmds, "after 10 rounds"))
        u.ShowWindow(h, 3); time.sleep(2); o["maximised"] = [S.get("vis"), S.get("w"), S.get("h")]; u.ShowWindow(h, SW_RESTORE); time.sleep(1)
        drip.done.clear(); drip.posts.clear(); drip.ends.clear(); cmds.send("send"); streaming = wait(lambda: drip.posts and drip.sent > 5, 40); u.ShowWindow(h, SW_MIN); time.sleep(3); busy = db.cpu_window(root, 8); drip.done.wait(60); time.sleep(3); hidden = dict(S); t0 = int(time.time()*1000); u.ShowWindow(h, SW_RESTORE); front(); wait(lambda: S.get("last") == TOKENS, 15)
        o["reply_while_hidden"] = {"started": streaming, "cpu": busy["total"], "cpu_by": busy["by_name"], "sent": drip.sent, "seen_while_hidden": hidden.get("last"), "seen_after": S.get("last"), "ms_after_restore": int(time.time()*1000) - t0}; time.sleep(1); db.screenshot(a.out/f"{label}_4_reply.png", None, root); o["changes"] = len(S.get("changes") or [])
        return o
    finally: db.kill_tree(app); time.sleep(3); log.close(); cmds.httpd.shutdown()
if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--patch", required=True); ap.add_argument("--out", type=Path, required=True); ap.add_argument("--reps", type=int, default=2); ap.add_argument("--tray-text", default="true"); ap.add_argument("--long-tray", type=int, default=0, help="also stay in the tray this many seconds"); ap.add_argument("--arms", default="base,head,novis"); ap.add_argument("--studio-root"); ap.add_argument("--bins"); a = ap.parse_args(); a.out = a.out.resolve(); a.out.mkdir(parents=True, exist_ok=True)
    repo = Path.cwd(); tmp = Path(os.environ.get("RUNNER_TEMP") or repo/".desk").resolve()/"hid"; tmp.mkdir(parents=True, exist_ok=True); a.workdir = str(tmp); tauri, front = repo/"studio"/"src-tauri", repo/"studio"/"frontend"
    if not a.studio_root:
        a.studio_root = str(tmp/"studio"); env = dict(os.environ, UNSLOTH_STUDIO_HOME=a.studio_root, UNSLOTH_SKIP_AUTOSTART="1", UNSLOTH_NONINTERACTIVE="1", UV_NO_MODIFY_PATH="1")
        sh(["powershell", "-NoProfile", "-ExecutionPolicy", "Bypass", "-File", "install.ps1", "--local", "--no-torch"], cwd=repo, env=env)
    if not a.bins:
        if not (front/"dist"/"index.html").exists(): sh("npx vite build --logLevel warn", cwd=front)
        cenv = dict(os.environ, CARGO_TARGET_DIR=str(tmp/"target"), TAURI_SIGNING_PRIVATE_KEY="", TAURI_SIGNING_PRIVATE_KEY_PASSWORD=""); bins = {}
        for side in ("base", "head"):
            if side == "head":
                sh(["git", "checkout", "-q", "HEAD", "--", "studio/src-tauri"], cwd=repo); sh(["git", "apply", "--whitespace=nowarn", str(Path(a.patch).resolve())], cwd=repo)
                f = tauri/"src"/"window_visibility.rs"; t = f.read_text(encoding="utf-8"); assert "SetMemoryUsageTargetLevel(level)" in t; f.write_text(t.replace("let _ = view.SetMemoryUsageTargetLevel(level);", 'if std::env::var_os("UIPERF_NO_LOW").is_none() { let _ = view.SetMemoryUsageTargetLevel(level); }'), encoding="utf-8")
            patch_shell(tauri); (tauri/"build.rs").touch(); t0 = time.time(); sh(["cargo", "build", "-q"], cwd=tauri, env=cenv); bins[side] = a.out.parent/f"{side}-unsloth.exe"; shutil.copy2(tmp/"target"/"debug"/"unsloth-studio.exe", bins[side]); print("built", side, round(time.time()-t0), "s", flush=True)
    else: bins = dict(x.split("=", 1) for x in a.bins.split(","))
    a.password = secrets.token_urlsafe(12); drip = Drip(); a.pending_port = drip.port; state = db.StateServer(); provider = db.studio_session(a, lambda b, t: db.add_provider(a, b, t)); rows = []; print(platform.platform(), provider, flush=True)
    arms = {"base": ("base", {}), "head": ("head", {}), "novis": ("head", {"UIPERF_NO_LOW": "1"})}
    print("warmup", run(bins["base"], "warmup", a, provider, drip, state.port, {}).get("error", "ok"), flush=True)
    for r in range(a.reps):
        for n in (a.arms.split(",") if r % 2 == 0 else a.arms.split(",")[::-1]):
            side, extra = arms[n]
            try: o = run(bins[side], f"{n}{r}", a, provider, drip, state.port, extra)
            except Exception as e: o = {"label": f"{n}{r}", "error": repr(e)}
            rows.append(o); (a.out/"hidden.json").write_text(json.dumps(rows, indent=1), encoding="utf-8"); print("\n==", o["label"], o.get("error", "")); [print("  ", s["label"], {k: v for k, v in s.items() if k not in ("label", "cpu_by")}) for s in o.get("samples", [])]; [print("   typed", t) for t in o.get("typed", [])]; print("  ", {k: o.get(k) for k in ("tray", "long_tray", "back", "after_10_rounds", "maximised", "reply_while_hidden", "changes")}, flush=True)

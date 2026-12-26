"""Windows, real programs as cover (Task Manager as in the report). Windows: do the holiday decorations of the real desktop app stop while its window is covered, and go on at once after? desk_cover_test.py --exe EXE --out OUT.json
Counts canvas draws and running endless animations in the app's own page (WebView2 debugging port) and asks the app itself (main_window_covered)."""
import argparse, ctypes, json, os, re, subprocess, sys, tempfile, time, urllib.request
from ctypes import wintypes
import psutil
from playwright.sync_api import sync_playwright
ap = argparse.ArgumentParser(); ap.add_argument("--exe", required=True); ap.add_argument("--out", required=True); ap.add_argument("--port", type=int, default=9345); ap.add_argument("--shot", default=""); a = ap.parse_args()
u = ctypes.windll.user32; ctypes.windll.shcore.SetProcessDpiAwareness(2); W, H = u.GetSystemMetrics(0), u.GetSystemMetrics(1); print("screen", W, H)
INIT = """(() => { window.__UNSLOTH_SOFTWARE_COMPOSITING__ = false; try { localStorage.setItem('palette', 'evergreen'); localStorage.setItem('theme', 'dark'); localStorage.setItem('unsloth_holiday', JSON.stringify({ state: { greetings: true, snow: true, embers: true, frost: true, lights: true }, version: 0 })); } catch {}
  window.__draws = 0; for (const [C, m] of [[window.OffscreenCanvasRenderingContext2D, 'clearRect'], [window.CanvasRenderingContext2D, 'clearRect'], [window.WebGLRenderingContext, 'drawArrays']]) { if (!C) continue; const f = C.prototype[m]; C.prototype[m] = function () { window.__draws++; return f.apply(this, arguments); }; } })();"""
FACTS = "() => ({ url: location.href, size: `${innerWidth}x${innerHeight}@${devicePixelRatio}`, palette: document.documentElement.getAttribute('data-palette'), canvases: document.querySelectorAll('canvas').length, ids: [...document.querySelectorAll('[data-testid^=holiday]')].map((e) => e.dataset.testid), text: document.body.innerText.slice(0, 120) })"
LOOK = "() => ({ draws: window.__draws, moving: document.getAnimations().filter((x) => x.playState === 'running' && /^(holiday|deco|fireside)-/.test(x.animationName || '')).length, hidden: document.hidden, t: performance.now() })"
ASK = "() => { window.__ans = 'pending'; Promise.race([window.__TAURI_INTERNALS__.invoke('main_window_covered').catch((e) => 'refused: ' + String(e).slice(0, 60)), new Promise((ok) => setTimeout(ok, 700, 'no answer'))]).then((v) => { window.__ans = v; }); }"
import faulthandler; faulthandler.dump_traceback_later(200, repeat=True)
LOG = lambda *x: print(time.strftime("%H:%M:%S"), *x, flush=True)
OPEN = []
def win(x, y, w, h, extra="pass"):
    OPEN.append(subprocess.Popen([sys.executable, "-c", f"import tkinter as t, ctypes; ctypes.windll.shcore.SetProcessDpiAwareness(2); r=t.Tk(); r.overrideredirect(False); r.title('cover'); r.configure(bg='#224466'); r.geometry('{w}x{h}+{x}+{y}'); {extra}; r.lift(); r.focus_force(); r.mainloop()"], stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=open(a.out + ".cover.log", "a"))); return OPEN[-1]
def kill(*ps):
    for p in ps: p.kill(); p.wait()
def ask(page):
    try: page.evaluate(ASK); time.sleep(1); return page.evaluate('() => window.__ans')
    except Exception as e: return type(e).__name__
def tree(pid):
    p = psutil.Process(pid); return [p, *p.children(recursive=True)]
def hwnd(pid):
    hit = []
    @ctypes.WINFUNCTYPE(wintypes.BOOL, wintypes.HWND, wintypes.LPARAM)
    def cb(h, _):
        d = wintypes.DWORD(); u.GetWindowThreadProcessId(h, ctypes.byref(d))
        if d.value == pid and u.IsWindowVisible(h) and u.GetWindowTextLengthW(h): hit.append(h)
        return True
    u.EnumWindows(cb, 0); return hit[0] if hit else None
prof = tempfile.mkdtemp(prefix="cov"); env = dict(os.environ, WEBVIEW2_USER_DATA_FOLDER=prof, WEBVIEW2_ADDITIONAL_BROWSER_ARGUMENTS=f"--remote-debugging-port={a.port}"); app = subprocess.Popen([a.exe], env=env, stdin=subprocess.DEVNULL, stdout=open(a.out + '.app.log', 'w'), stderr=subprocess.STDOUT); rows = []; out = {"rows": rows}
try:
    for _ in range(120):
        time.sleep(1)
        try: json.load(urllib.request.urlopen(f"http://127.0.0.1:{a.port}/json", timeout=2)); break
        except Exception: pass
    else: sys.exit("the app's page never offered a debugging port")
    with sync_playwright() as pw:
        br = pw.chromium.connect_over_cdp(f"http://127.0.0.1:{a.port}"); time.sleep(8); ctx = br.contexts[0]; ctx.add_init_script(INIT); page = max(ctx.pages, key=lambda p: p.evaluate("() => innerWidth * innerHeight")); page.reload(); time.sleep(12); out["page"] = page.evaluate(FACTS); print(json.dumps(out["page"])); h = hwnd(app.pid)
        r = wintypes.RECT(); u.MoveWindow(h, 100, 60, min(900, W - 160), min(600, H - 140), True); time.sleep(1); u.GetWindowRect(h, ctypes.byref(r)); print("window", r.left, r.top, r.right, r.bottom)
        def state(name, want, settle=3.0):
            LOG('->', name)
            time.sleep(settle); LOG('   asking the page'); x = page.evaluate(LOOK); cpu0 = sum(sum(p.cpu_times()[:2]) for p in tree(app.pid) if p.is_running()); time.sleep(4); y = page.evaluate(LOOK); cpu1 = sum(sum(p.cpu_times()[:2]) for p in tree(app.pid) if p.is_running()); s = (y["t"] - x["t"]) / 1000
            row = dict(state=name, draws_per_s=round((y["draws"] - x["draws"]) / s, 1), moving=y["moving"], hidden=y["hidden"], app_says_covered=ask(page), foreground=u.GetForegroundWindow() == h, cpu=round(100 * (cpu1 - cpu0) / 4, 1), want_moving=want); row["ok"] = (row["draws_per_s"] > 5 or row["moving"] > 0) == want and (want or not row["foreground"]); rows.append(row); print(json.dumps(row), flush=True); json.dump(out, open(a.out, 'w'), indent=1)
        def until(cond, limit=6):
            t = time.time()
            while time.time() - t < limit:
                b = page.evaluate(LOOK)["draws"]; time.sleep(0.12); m = page.evaluate(LOOK)["draws"] > b
                if m == cond: return round(time.time() - t, 2)
            return None
        def front(w=None):
            w = w or h; t = u.GetWindowThreadProcessId(u.GetForegroundWindow(), None); me = ctypes.windll.kernel32.GetCurrentThreadId(); u.AttachThreadInput(me, t, True); u.ShowWindow(w, 9 if w == h else 5); u.BringWindowToTop(w); u.SetForegroundWindow(w); u.AttachThreadInput(me, t, False); time.sleep(0.3); ok = u.GetForegroundWindow() == w; LOG("app" if w == h else "cover", "in front now:", ok); return ok
        def cover(*box):  # another window that the user is working in, as in the report
            p = win(*box); end = time.time() + 15
            while not (w := hwnd(p.pid)) and time.time() < end: time.sleep(0.1)
            time.sleep(0.4); assert w, "no cover window: " + open(a.out + ".cover.log").read()[-300:]; assert front(w) or front(w), "the cover did not become the active window"; return p
        front(); state("in front", True); k32 = ctypes.windll.kernel32
        def tops():
            hit = {}
            @ctypes.WINFUNCTYPE(wintypes.BOOL, wintypes.HWND, wintypes.LPARAM)
            def cb(w, _):
                r2 = wintypes.RECT(); u.GetWindowRect(w, ctypes.byref(r2)); b = ctypes.create_unicode_buffer(200); u.GetClassNameW(w, b, 200); d = wintypes.DWORD(); u.GetWindowThreadProcessId(w, ctypes.byref(d))
                if u.IsWindowVisible(w) and r2.right - r2.left > 200 and r2.bottom - r2.top > 150 and w != h: hit[w] = (b.value, d.value)
                return True
            u.EnumWindows(cb, 0); return hit
        for name, cmd in (("Task Manager", ["taskmgr.exe"]), ("Notepad", ["notepad.exe"]), ("Edge", ["cmd", "/c", "start", "msedge", "--no-first-run", "--user-data-dir=" + tempfile.mkdtemp(), "about:blank"]), ("File Explorer", ["explorer.exe", "C:\\"]), ("Settings", ["cmd", "/c", "start", "ms-settings:"])):
            before = tops(); subprocess.Popen(cmd, stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL); w = None; end = time.time() + 25
            while not w and time.time() < end:
                time.sleep(0.5); new = {x: v for x, v in tops().items() if x not in before and v[0] not in ("Shell_TrayWnd", "Progman", "WorkerW")}; w = next(iter(new), None)
            if not w: rows.append(dict(state=f"covered by {name}", ok=None, note="the program did not open here")); print(json.dumps(rows[-1]), flush=True); continue
            time.sleep(3); u.ShowWindow(w, 9); u.SetWindowPos(w, 0, 0, 0, W, H, 0x4); time.sleep(0.5); act = front(w) or front(w); u.GetWindowRect(w, ctypes.byref(r)); info = dict(cls=new[w][0], style=hex(u.GetWindowLongW(w, -16) & 0xffffffff), ex=hex(u.GetWindowLongW(w, -20) & 0xffffffff), box=[r.left, r.top, r.right, r.bottom], active=act); LOG(name, info)
            state(f"covered by {name}", False); rows[-1].update(info); u.PostMessageW(w, 0x10, 0, 0); time.sleep(1.5); front(); state(f"{name} closed, app in front", True)
        if a.shot:
            try: page.screenshot(path=a.shot)
            except Exception as e: print("shot", e)
except Exception as e: out['error'] = f'{type(e).__name__}: {str(e)[:600]}'
finally:
    for c in OPEN: c.poll() is None and c.kill()
    json.dump(out, open(a.out, "w"), indent=1); print(json.dumps({k: v for k, v in out.items() if k != "rows"})); print("ALL OK" if "error" not in out and len(rows) > 2 and all(x["ok"] is not False for x in rows) else f"NOT ALL OK ({len(rows)} rows)")
    for p in reversed(tree(app.pid) if psutil.pid_exists(app.pid) else []):
        try: p.kill()
        except psutil.Error: pass
subprocess.run(['taskkill', '/F', '/IM', 'msedgewebview2.exe'], capture_output=True); sys.stdout.flush(); os._exit(0)

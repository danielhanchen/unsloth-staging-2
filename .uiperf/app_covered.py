"""Does the Unsloth desktop app keep drawing when another window covers it? app_covered.py --exe <unsloth-studio.exe> --out out.json [--secs 8]
Starts the app with a debugging port, gives its page the holiday look, then counts animation frames and CPU in five states. Clicks nothing."""
import argparse, json, os, re, subprocess, sys, time, urllib.request
import psutil
from playwright.sync_api import sync_playwright
ap = argparse.ArgumentParser(); ap.add_argument("--exe", required=True); ap.add_argument("--out", required=True); ap.add_argument("--secs", type=float, default=8); ap.add_argument("--port", type=int, default=9344); a = ap.parse_args()
import ctypes; from ctypes import wintypes
u = ctypes.windll.user32
COVER = "import tkinter as t; r=t.Tk(); r.title('ws5 cover'); r.configure(bg='#224466'); r.state('zoomed'); r.lift(); r.focus_force(); r.mainloop()"
HALF = "import tkinter as t; r=t.Tk(); r.title('ws5 cover'); r.configure(bg='#224466'); w,h=r.winfo_screenwidth(),r.winfo_screenheight(); r.geometry(f'{w//2}x{h}+0+0'); r.lift(); r.focus_force(); r.mainloop()"
COUNT = """(ms) => new Promise((ok) => { let n = 0; const t = performance.now(); const end = () => ok({ frames: n, ms: Math.round(performance.now() - t), hidden: document.hidden, focus: document.hasFocus() }); const f = () => { n++; if (performance.now() - t < ms) requestAnimationFrame(f); else end(); }; requestAnimationFrame(f); setTimeout(end, ms + 1500); })"""
LOOK = """() => { localStorage.setItem('palette', 'evergreen'); localStorage.setItem('theme', 'dark'); localStorage.setItem('unsloth_holiday', JSON.stringify({ state: { greetings: true, snow: true, embers: true, frost: true, lights: true }, version: 0 })); }"""
def tree(pid):
    p = psutil.Process(pid); return [p, *p.children(recursive=True)]
def kind(p):
    try: c = " ".join(p.cmdline()); n = p.name().lower()
    except psutil.Error: return None
    m = re.search(r"--type=([\w-]+)", c); return None if "msedgewebview2" not in n and "unsloth" not in n else (m[1] if m else ("manager" if "webview2" in n else "app"))
def cpu(ps):
    o = {}
    for p, k in ps:
        try: t = p.cpu_times(); o[k] = o.get(k, 0) + t.user + t.system
        except psutil.Error: pass
    return o
def hwnd(pid):
    hit = []
    @ctypes.WINFUNCTYPE(wintypes.BOOL, wintypes.HWND, wintypes.LPARAM)
    def cb(h, _):
        d = wintypes.DWORD(); u.GetWindowThreadProcessId(h, ctypes.byref(d))
        if d.value == pid and u.IsWindowVisible(h) and u.GetWindowTextLengthW(h): hit.append(h)
        return True
    u.EnumWindows(cb, 0); return hit[0] if hit else None
import tempfile; profile = tempfile.mkdtemp(prefix="ws5cov")
env = dict(os.environ, WEBVIEW2_USER_DATA_FOLDER=profile, WEBVIEW2_ADDITIONAL_BROWSER_ARGUMENTS=f"--remote-debugging-port={a.port}"); app = subprocess.Popen([a.exe], env=env); rows = []
try:
    for _ in range(90):
        time.sleep(1)
        try: json.load(urllib.request.urlopen(f"http://127.0.0.1:{a.port}/json", timeout=2)); break
        except Exception: pass
    else: sys.exit("the app's page never offered a debugging port")
    with sync_playwright() as pw:
        br = pw.chromium.connect_over_cdp(f"http://127.0.0.1:{a.port}"); time.sleep(6); pages = [p for c in br.contexts for p in c.pages]; print("pages", [(p.url[:80], p.title()[:40]) for p in pages]); page = max(pages, key=lambda p: p.evaluate("() => innerWidth * innerHeight")); page.evaluate(LOOK); page.reload(); time.sleep(8)
        print("page", page.evaluate("() => ({ url: location.href, size: `${innerWidth}x${innerHeight}@${devicePixelRatio}`, palette: document.documentElement.getAttribute('data-palette'), canvases: document.querySelectorAll('canvas').length, motion: document.getAnimations().length, text: document.body.innerText.slice(0, 160) })"))
        h = hwnd(app.pid); cover = None
        def state(name, before=None):
            time.sleep(4); ps = [(p, kind(p)) for p in tree(app.pid)]; ps = [x for x in ps if x[1]]; b = cpu(ps); t = time.time(); time.sleep(a.secs); e = cpu(ps); dt = time.time() - t; r = page.evaluate(COUNT, 4000)
            row = dict(state=name, foreground=u.GetForegroundWindow() == h, frames_per_s=round(1000 * r["frames"] / max(r["ms"], 1), 1), page_says_hidden=r["hidden"], core_pct={k: round(100 * (e[k] - b.get(k, 0)) / dt, 1) for k in e if e[k] - b.get(k, 0) > .02}); row["core_total"] = round(sum(row["core_pct"].values()), 1); row["machine_pct"] = round(row["core_total"] / psutil.cpu_count(), 2); rows.append(row); print(json.dumps(row), flush=True)
        u.ShowWindow(h, 9); u.SetForegroundWindow(h); state("in front")
        cover = subprocess.Popen([sys.executable, "-c", HALF]); state("half covered"); cover.kill()
        cover = subprocess.Popen([sys.executable, "-c", COVER]); state("fully covered"); cover.kill()
        state("uncovered again"); u.ShowWindow(h, 6); state("minimised"); u.ShowWindow(h, 9); state("restored")
finally:
    json.dump(rows, open(a.out, "w"), indent=1); [p.kill() for p in reversed(tree(app.pid)) if p.is_running()] if psutil.pid_exists(app.pid) else None

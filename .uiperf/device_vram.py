"""Real-device window GPU memory of Unsloth Studio's page, per state and look (headed, real GPU, real display).

  python device_vram.py --repo <unsloth checkout> --dist LABEL=DIR [--dist LABEL2=DIR2] --browser msedge|chrome|webkit|chromium --out out.json
States: launch, Settings open, closed, menu, long chat scrolled, 15 s quiet, minimised (Windows). Per state: dedicated + shared GPU memory of
the browser tree from the OS counters (Windows: GPU Process Memory, the Task Manager figure; macOS: footprint of the GPU process),
plus RSS. CSS knockouts run the same page with one rule switched off. Fresh browser per (label, look, rep); labels interleaved."""
from __future__ import annotations
import argparse, json, os, platform, re, statistics, subprocess, sys, time
from pathlib import Path
ap = argparse.ArgumentParser()
ap.add_argument("--repo", type=Path, required=True); ap.add_argument("--dist", action="append", required=True)
ap.add_argument("--browser", default="msedge"); ap.add_argument("--looks", default="default,liquid-3d,liquid-3d+wallpaper")
ap.add_argument("--turns", type=int, default=60); ap.add_argument("--reps", type=int, default=2); ap.add_argument("--out", type=Path, required=True)
ap.add_argument("--knockouts", default=""); ap.add_argument("--shots", action="store_true"); ap.add_argument("--args", default="")
a = ap.parse_args()
sys.path.insert(0, str(a.repo / "tests" / "studio"))
import _area_matrix as am
import psutil
from playwright.sync_api import sync_playwright
WIN, MAC = platform.system() == "Windows", platform.system() == "Darwin"
KO = {"": "", "no_backdrop": "*,*::before,*::after{backdrop-filter:none!important;-webkit-backdrop-filter:none!important}",
      "no_mask": "*,*::before,*::after{mask-image:none!important;-webkit-mask-image:none!important}",
      "no_willchange": "*,*::before,*::after{will-change:auto!important}", "no_shadow": "*,*::before,*::after{box-shadow:none!important}",
      "no_filter": "*,*::before,*::after{filter:none!important}"}
def tree(pid):
    try: p = psutil.Process(pid); return [p] + p.children(recursive=True)
    except psutil.Error: return []
def gpu_mb(pids):
    """{'dedicated': MB, 'shared': MB, 'per': {pid: MB}} for the pids."""
    if WIN:
        ps = ("$ErrorActionPreference='SilentlyContinue';(Get-Counter '\\GPU Process Memory(*)\\Dedicated Usage','\\GPU Process Memory(*)\\Shared Usage').CounterSamples"
              " | ForEach-Object { \"$($_.Path)|$($_.CookedValue)\" }")
        out = subprocess.run(["powershell", "-NoProfile", "-Command", ps], capture_output=True, text=True, timeout=60).stdout
        r = {"dedicated": 0.0, "shared": 0.0, "per": {}}
        for line in out.splitlines():
            m = re.search(r"pid_(\d+)_.*\\(dedicated|shared) usage\|([\d.,E+]+)", line, re.I)
            if m and int(m[1]) in pids:
                v = float(m[3].replace(",", ".")) / 2**20; r[m[2].lower()] += v
                if m[2].lower() == "dedicated": r["per"][m[1]] = round(r["per"].get(m[1], 0) + v, 1)
        return {k: (round(v, 1) if not isinstance(v, dict) else v) for k, v in r.items()}
    if MAC:
        r = {"dedicated": 0.0, "shared": 0.0, "per": {}}
        for pid in pids:
            o = subprocess.run(["footprint", "-p", str(pid)], capture_output=True, text=True, timeout=60).stdout
            m = re.search(r"Footprint:\s*([\d.]+)\s*(KB|MB|GB)", o); g = 0.0
            for v, u, name in re.findall(r"^\s*([\d.]+)\s*(KB|MB|GB)\s.*?(IOSurface|IOAccelerator[^\n]*|Owned physical[^\n]*graphics[^\n]*)\s*$", o, re.M):
                g += float(v) * {"KB": 1/1024, "MB": 1, "GB": 1024}[u]
            fp = float(m[1]) * {"KB": 1/1024, "MB": 1, "GB": 1024}[m[2]] if m else 0.0
            r["dedicated"] += g; r["shared"] += fp; r["per"][str(pid)] = [round(g, 1), round(fp, 1)]
        return {k: (round(v, 1) if not isinstance(v, dict) else v) for k, v in r.items()}
    return {}
def rss(ps):
    t = 0
    for p in ps:
        try: t += p.memory_info().rss
        except psutil.Error: pass
    return round(t / 2**20, 1)
def minimise(pids, restore=False):
    if not WIN: return False
    import ctypes; from ctypes import wintypes
    u = ctypes.windll.user32; hs = []
    @ctypes.WINFUNCTYPE(wintypes.BOOL, wintypes.HWND, wintypes.LPARAM)
    def cb(h, _):
        p = wintypes.DWORD(); u.GetWindowThreadProcessId(h, ctypes.byref(p))
        if p.value in pids and (u.IsWindowVisible(h)) and u.GetWindowTextLengthW(h): hs.append(h)
        return True
    u.EnumWindows(cb, 0)
    for h in hs: u.ShowWindow(h, 9 if restore else 6)
    return bool(hs)
def one(pw, label, dist, look, ko, rep):
    me = psutil.Process(); before = {c.pid for c in me.children(recursive=True)}
    kw = {"headless": False, "args": ["--start-maximized", *[x for x in a.args.split() if x]]}
    if a.browser == "webkit": br = pw.webkit.launch(headless=False)
    else: br = pw.chromium.launch(channel=None if a.browser == "chromium" else a.browser, **kw)
    srv, base = am.serve_app(Path(dist)); nc = br.new_context
    def ctx(**k):
        if a.browser == "webkit":
            c = nc(viewport={"width": 1600, "height": 950}); c.grant_permissions = lambda *x, **y: None; return c
        return nc(no_viewport=True)
    br.new_context = ctx; res = {"label": label, "look": look, "knockout": ko, "rep": rep, "states": {}}
    try:
        if a.browser == "webkit": br.new_browser_cdp_session = lambda: None  # the driver's CDP session is not used here
        pg = am.Page(br, base, a.turns, {m["name"]: m for m in am.app_modes()}[look], am.settings_tabs()); page = pg.page
        if KO[ko]: page.add_style_tag(content=KO[ko])
        page.wait_for_timeout(1500)
        res["view"] = page.evaluate("()=>({w:innerWidth,h:innerHeight,dpr:devicePixelRatio,ua:navigator.userAgent})")
        def snap(n, wait=3000):
            page.wait_for_timeout(wait); ps = [p for p in me.children(recursive=True) if p.pid not in before]
            if MAC: ps += [p for p in psutil.process_iter(["name", "create_time"]) if "WebKit" in (p.info["name"] or "") and p.info["create_time"] > t0 - 1]
            g = gpu_mb({p.pid for p in ps}); g["rss"] = rss(ps); res["states"][n] = g; print(label, look, ko or "-", rep, n, {k: v for k, v in g.items() if k != "per"}, flush=True)
            if a.shots and rep == 0 and n in ("launch", "settings"): page.screenshot(path=str(a.out.with_name(f"{label}_{look}_{ko or 'full'}_{n}.png")))
        snap("launch", 5000)
        mod = "Meta" if MAC else "Control"
        page.keyboard.press(f"{mod}+Comma"); page.wait_for_selector('[role="dialog"]', timeout=15000); snap("settings")
        page.keyboard.press("Escape"); page.wait_for_function("()=>!document.querySelector('[role=\"dialog\"]')"); snap("settings_closed")
        page.evaluate(am.SCROLL, ["thread", 120, 120]); snap("scrolled"); snap("quiet_20s", 20000)
        if WIN:
            pids = {p.pid for p in me.children(recursive=True) if p.pid not in before}
            if minimise(pids): snap("minimised_10s", 10000); minimise(pids, True); snap("restored")
        pg.close()
    except Exception as e: res["error"] = f"{type(e).__name__}: {str(e)[:300]}"; print("ERR", res["error"], flush=True)
    finally: br.close(); srv.shutdown()
    return res
t0 = time.time(); rows = []; dists = dict(d.split("=", 1) for d in a.dist); order = list(dists)
with sync_playwright() as pw:
    for rep in range(a.reps):
        for look in a.looks.split(","):
            for ko in ([""] + [k for k in a.knockouts.split(",") if k]):
                for label in (order if rep % 2 == 0 else order[::-1]):
                    t0 = time.time(); rows.append(one(pw, label, dists[label], look, ko, rep)); a.out.write_text(json.dumps(rows, indent=1))
print("\nSUMMARY (median MB: dedicated GPU | rss)")
keys = sorted({(r["label"], r["look"], r["knockout"]) for r in rows}); st = ["launch", "settings", "settings_closed", "scrolled", "quiet_20s", "minimised_10s", "restored"]
for k in keys:
    rs = [r for r in rows if (r["label"], r["look"], r["knockout"]) == k]
    print("|", " | ".join(k), "|", " | ".join(f"{s}: " + (f"{statistics.median(v):.0f}" if (v := [r['states'][s].get('dedicated', 0) for r in rs if s in r['states']]) else "-") + "/" + (f"{statistics.median(v):.0f}" if (v := [r['states'][s]['rss'] for r in rs if s in r['states']]) else "-") for s in st), "|")

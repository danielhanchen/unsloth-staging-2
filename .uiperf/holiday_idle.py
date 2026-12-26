"""What an idle Studio welcome page costs with the holiday theme and glass, on a real GPU and screen.
holiday_idle.py --repo <unsloth checkout> --dist LABEL=DIR [--dist L2=DIR2] --out DIR [--browser msedge] [--secs 15] [--reps 2] [--only a,b] [--headless] [--args "..."]
Per config a fresh browser: CPU seconds per process type (psutil), private memory per type, GPU memory + 3D engine use (Windows counters), then a 4 s trace that counts frames.
Occlusion detection is off, as in WebView2 (the desktop app), so a window in front does not stop the page."""
import argparse, collections, json, os, platform, re, statistics, subprocess, sys, time
from pathlib import Path
ap = argparse.ArgumentParser(); ap.add_argument("--repo", type=Path, required=True); ap.add_argument("--dist", action="append", required=True); ap.add_argument("--out", type=Path, required=True); ap.add_argument("--browser", default="msedge"); ap.add_argument("--secs", type=float, default=15); ap.add_argument("--reps", type=int, default=2)
ap.add_argument("--only", default=""); ap.add_argument("--headless", action="store_true"); ap.add_argument("--args", default=""); ap.add_argument("--shots", action="store_true"); ap.add_argument("--owners", action="store_true"); ap.add_argument("--soak", type=int, default=0, help="page memory once more after this many seconds"); ap.add_argument("--trace-secs", type=float, default=4); a = ap.parse_args()
sys.path.insert(0, str(a.repo / "tests/studio")); a.out.mkdir(parents=True, exist_ok=True)
import psutil
import _area_matrix as am
from playwright.sync_api import sync_playwright
WIN = platform.system() == "Windows"
ALL = {"greetings": True, "snow": True, "embers": True, "frost": True, "lights": True}; OFF = {**ALL, "snow": False, "embers": False, "frost": False, "lights": False}; WALL = {"scope": "all", "conversation": 100}
def cfg(material="solid", palette=None, wall=False, holiday=None, css="", desk=False): return dict(material=material, palette=palette, wall=wall, holiday=holiday, css=css, desk=desk)
NOBLUR = "{backdrop-filter:none!important;-webkit-backdrop-filter:none!important}"; FRAMEBLUR = "[data-windows-glass-frame]::before,[data-windows-glass-frame]::after" + NOBLUR; ALLBLUR = "*,*::before,*::after" + NOBLUR
G = "liquid-3d"; E = "evergreen"; NOANIM = "*,*::before,*::after{animation:none!important}"
CONFIGS = {"plain": cfg(), "glass": cfg(G, None, True), "xmas": cfg("solid", E, False, ALL), "xmas+glass": cfg(G, E, True, ALL), "xmas+glass -snow": cfg(G, E, True, {**ALL, "snow": False}), "xmas+glass -embers": cfg(G, E, True, {**ALL, "embers": False}),
    "xmas+glass -lights": cfg(G, E, True, {**ALL, "lights": False}), "xmas+glass -frost": cfg(G, E, True, {**ALL, "frost": False}), "xmas+glass only colours": cfg(G, E, True, OFF), "xmas+glass no css motion": cfg(G, E, True, ALL, NOANIM), "xmas+glass only css motion": cfg(G, E, True, {**ALL, "snow": False, "embers": False}),
    "desk plain": cfg(desk=True), "desk glass": cfg(G, None, True, desk=True), "desk xmas+glass": cfg(G, E, True, ALL, desk=True), "desk xmas+glass -sidebar blur": cfg(G, E, True, ALL, FRAMEBLUR, True), "desk xmas+glass -all blur": cfg(G, E, True, ALL, ALLBLUR, True),
    **{f"x {n}": {**cfg(G, E, True, h), "x": x} for n, x, h in (("now", "", ALL), ("no snow", "", {**ALL, "snow": False}), ("no embers", "", {**ALL, "embers": False}), ("neither", "", {**ALL, "snow": False, "embers": False}), ("e1", "e1", ALL), ("direct", "direct", ALL), ("s2d", "s2d", ALL), ("s2d no embers", "s2d", {**ALL, "embers": False}), ("e1 s2d", "e1 s2d", ALL))},
    "busy xmas+glass": {**cfg(G, E, True, ALL, desk=True), "busy": True}, "busy no embers": {**cfg(G, E, True, {**ALL, "embers": False}, desk=True), "busy": True}, "fireside": cfg("solid", "fireside", False, ALL, desk=True),
    **{f"desk xmas+glass {n}": cfg(G, E, True, h, desk=True) for n, h in (("-snow", {**ALL, "snow": False}), ("-embers", {**ALL, "embers": False}), ("-lights", {**ALL, "lights": False}), ("-frost", {**ALL, "frost": False}), ("colours only", OFF))}, "fireside colours only": cfg("solid", "fireside", False, OFF, desk=True),
    "xmas+transparent": cfg("transparent", E, True, ALL), "xmas+frosted": cfg("frosted", E, True, ALL)}
def ps(cmd): return subprocess.run(["powershell", "-NoProfile", "-Command", "$ErrorActionPreference='SilentlyContinue';" + cmd], capture_output=True, text=True, timeout=90).stdout
def gpu(pids):
    if not WIN:
        import shutil
        if not shutil.which("nvidia-smi"): return {}
        q = lambda f: subprocess.run(["nvidia-smi", f"--query-gpu={f}", "--format=csv,noheader,nounits"], capture_output=True, text=True).stdout.split()
        return {"dedicated": float(q("memory.used")[0]), "utilization": statistics.median(float(q("utilization.gpu")[0]) for _ in range(8))}
    out = ps("(Get-Counter '\\GPU Process Memory(*)\\Dedicated Usage','\\GPU Process Memory(*)\\Shared Usage','\\GPU Engine(*)\\Utilization Percentage' -SampleInterval 2 -MaxSamples 2).CounterSamples | ForEach-Object { \"$($_.Path)|$($_.CookedValue)\" }"); r = collections.Counter(); n = 2
    for line in out.splitlines():
        m = re.search(r"pid_(\d+)_.*\\(dedicated usage|shared usage|utilization percentage)\|([\d.,E+-]+)", line, re.I)
        if m and int(m[1]) in pids:
            v = float(m[3].replace(",", ".")); k = m[2].lower().split()[0]; r[k] += (v if k == "utilization" else v / 2**20) / n
    return {k: round(v, 1) for k, v in r.items()}
def kind(p):
    try: c = " ".join(p.cmdline())
    except psutil.Error: return "gone"
    m = re.search(r"--type=([\w-]+)", c); t = m[1] if m else ("browser" if re.search(r"msedge|chrom|headless", p.name(), re.I) else "other")
    return {"gpu-process": "gpu", "renderer": "page"}.get(t, t)
def cpu(procs):
    out = collections.Counter()
    for p, k in procs:
        try: t = p.cpu_times(); out[k] += t.user + t.system
        except psutil.Error: pass
    return out
def mem(procs):
    out = collections.Counter()
    if platform.system() == "Darwin":  # the Activity Monitor figure; it holds the graphics memory of a process
        for p, k in procs:
            o = subprocess.run(["footprint", "-p", str(p.pid)], capture_output=True, text=True).stdout; m = re.search(r"Footprint:\s*([\d.]+)\s*(KB|MB|GB)", o); out[k] += float(m[1]) * {"KB": 1 / 1024, "MB": 1, "GB": 1024}[m[2]] if m else 0
        return {k: round(v) for k, v in out.items() if v >= 1}
    for p, k in procs:
        try: out[k] += p.memory_full_info().uss / 2**20
        except psutil.Error: pass
    return {k: round(v) for k, v in out.items() if v >= 1}
WATCH = {"viz::Display::DrawAndSwap": "drawn", "Display::DrawAndSwap": "drawn", "ProxyMain::BeginMainFrame": "page frames", "ThreadProxy::BeginMainFrame": "page frames", "UpdateLayoutTree": "restyles", "Paint": "paints", "Commit": "commits", "RasterTask": "raster"}
def trace(br, page, secs=4):
    c = br.new_browser_cdp_session(); ev, done = [], []; c.on("Tracing.dataCollected", lambda d: ev.extend(d["value"])); c.on("Tracing.tracingComplete", lambda d: done.append(1))
    c.send("Tracing.start", {"traceConfig": {"includedCategories": ["cc", "viz", "benchmark", "devtools.timeline"]}, "transferMode": "ReportEvents"}); page.wait_for_timeout(int(secs * 1000)); c.send("Tracing.end")
    for _ in range(100):
        if done: break
        page.wait_for_timeout(100)
    n = collections.Counter(WATCH[e["name"]] for e in ev if e.get("name") in WATCH and e.get("ph") in ("X", "B")); return {k: round(v / secs, 1) for k, v in n.items()}
def owners(br, page):
    """Who holds the graphics memory: Chrome's own memory report, and the layers of the page with their size and element."""
    c = br.new_browser_cdp_session(); ev, done = [], []; c.on("Tracing.dataCollected", lambda d: ev.extend(d["value"])); c.on("Tracing.tracingComplete", lambda d: done.append(1))
    c.send("Tracing.start", {"traceConfig": {"includedCategories": ["disabled-by-default-memory-infra"], "excludedCategories": ["*"], "memoryDumpConfig": {"triggers": []}}, "transferMode": "ReportEvents"}); page.wait_for_timeout(500); c.send("Tracing.requestMemoryDump", {"levelOfDetail": "detailed"}); page.wait_for_timeout(1500); c.send("Tracing.end")
    for _ in range(100):
        if done: break
        page.wait_for_timeout(100)
    tot = collections.Counter(); big = []
    for e in ev:
        al = (e.get("args", {}).get("dumps") or {}).get("allocators") or {}
        names = sorted(al); leaf = {n for i, n in enumerate(names) if not (i + 1 < len(names) and names[i + 1].startswith(n + "/"))}
        for n in leaf:
            z = (al[n].get("attrs") or {}).get("size", {}).get("value"); z = int(z, 16) / 2**20 if z else 0
            if re.match("gpu|cc|canvas|skia|viz|shared_memory|media|discardable", n): tot["/".join(re.sub("0x[0-9a-f]+|[0-9]+", "#", n).split("/")[:3])] += z; big.append((round(z, 1), f"{e['pid']} {n[:110]}", {k: v.get("value") for k, v in (al[n].get("attrs") or {}).items() if k not in ("size",)}))
    p = page.context.new_cdp_session(page); got = []; p.on("LayerTree.layerTreeDidChange", lambda e: e.get("layers") and got.append(e["layers"])); p.send("DOM.enable"); p.send("DOM.getDocument", {"depth": 0}); p.send("LayerTree.enable"); page.wait_for_timeout(1500); L = []
    for l in (got[-1] if got else []):
        n, why = "", []
        try: d = p.send("DOM.describeNode", {"backendNodeId": l["backendNodeId"]})["node"]; at = dict(zip(d.get("attributes", [])[::2], d.get("attributes", [])[1::2])); n = f"{d['nodeName'].lower()} {at.get('data-testid', '')} {at.get('class', '')[:70]}"
        except Exception: pass
        try: why = p.send("LayerTree.compositingReasons", {"layerId": l["layerId"]}).get("compositingReasonIds", [])[:3]
        except Exception: pass
        L.append((round(l["width"] * l["height"] * 16 / 2**20, 1), l["width"], l["height"], l["drawsContent"], n, why))
    p.send("LayerTree.disable"); return dict(totals={k: round(v, 1) for k, v in tot.most_common(24)}, biggest=sorted(big, key=lambda x: -x[0])[:45], layers=sorted(L, key=lambda x: -x[0])[:60], layer_count=len(L))
def one(pw, label, dist, name, rep):
    c = CONFIGS[name]; me = psutil.Process(); before = {x.pid for x in me.children(recursive=True)}
    args = ["--start-maximized", "--disable-features=CalculateNativeWinOcclusion", "--disable-backgrounding-occluded-windows", *a.args.split()]
    br = pw.chromium.launch(channel=None if a.browser == "chromium" else a.browser, headless=a.headless, args=args); srv, base = am.serve_app(Path(dist)); nc = br.new_context; res = dict(label=label, config=name, rep=rep)
    def ctx(**k):
        x = nc(viewport={"width": 1440, "height": 900}, device_scale_factor=2) if a.headless else nc(no_viewport=True)
        x.add_init_script("localStorage.setItem('unsloth_holiday', %s)" % json.dumps(json.dumps({"state": c["holiday"] or OFF, "version": 0})))
        x.add_init_script("localStorage.setItem('x', %s)" % json.dumps(c.get("x", ""))); x.add_init_script("window.__UNSLOTH_SOFTWARE_COMPOSITING__ = false"); return x
    br.new_context = ctx
    try:
        s = {**am.DEFAULT, "material": c["material"], "theme": "dark"}
        if c["palette"]: s.update(palette=c["palette"], **({"season": "christmas"} if (c["holiday"] or OFF)["frost"] else {}))  # the season check waits for the frost
        if c["wall"]: s["wallpaper"] = dict(WALL)
        pg = am.Page(br, base, 6, {"name": name, "base": None, "set": s}, am.settings_tabs()); page = pg.page
        page.goto(f"{base}/chat", wait_until="load"); page.wait_for_function("() => document.documentElement.hasAttribute('data-chat-welcome')", timeout=30000); page.mouse.move(700, 120)
        if c["desk"]: assert page.evaluate(am.DESKTOP_FRAME), "no sidebar to frame"
        if c["css"]: page.add_style_tag(content=c["css"])
        if c.get("busy"): page.evaluate("() => { const d = document.createElement('div'); d.style.cssText = 'position:fixed;left:40px;top:40px;width:9px;height:9px;background:#888;z-index:99'; document.body.append(d); let n = 0; const f = () => { d.style.left = `${40 + (n++ % 2)}px`; requestAnimationFrame(f); }; f(); }")
        page.wait_for_timeout(9000)
        res["facts"] = page.evaluate("""() => { const h = document.documentElement, q = (t) => document.querySelectorAll(`[data-testid="${t}"]`).length; const g = document.createElement('canvas').getContext('webgl'); const e = g && g.getExtension('WEBGL_debug_renderer_info'); const r = g ? g.getParameter(e ? e.UNMASKED_RENDERER_WEBGL : g.RENDERER) : 'none'; g?.getExtension('WEBGL_lose_context')?.loseContext();
          return { size: `${innerWidth}x${innerHeight}@${devicePixelRatio}`, palette: h.getAttribute('data-palette'), glass: h.getAttribute('data-glass'), still: document.querySelectorAll('[data-glass-static]').length, frame: document.querySelectorAll('[data-windows-glass-frame]').length, wall: h.hasAttribute('data-chat-wallpaper-ready'), band: q('holiday-snow-band'), embers: q('holiday-embers-window'), lights: q('holiday-lights'), frost: q('holiday-frost'), canvases: document.querySelectorAll('canvas').length, motion: document.getAnimations().length, hidden: document.hidden, renderer: r }; }""")
        want = c["holiday"] or OFF; f = res["facts"]; on = bool(c["palette"])
        assert not f["hidden"] and (f["band"] > 0) == (on and want["snow"]) and (f["embers"] > 0) == (on and want["embers"]) and (f["lights"] > 0) == (on and want["lights"]) and (f["frost"] > 0) == (on and want["frost"]) and f["wall"] == c["wall"], f"the look did not apply: {f}"
        procs = [(x, kind(x)) for x in me.children(recursive=True) if x.pid not in before]; procs = [(x, k) for x, k in procs if k not in ("other", "gone")]; t0 = time.time(); b = cpu(procs); page.wait_for_timeout(int(a.secs * 1000)); e = cpu(procs); dt = time.time() - t0
        res["core"] = {k: round(100 * (e[k] - b[k]) / dt, 1) for k in e if e[k] - b[k] > 0.02}; res["core_total"] = round(sum(e.values()) / dt * 100 - sum(b.values()) / dt * 100, 1); res["machine"] = round(res["core_total"] / psutil.cpu_count(), 2)
        res["mem"] = mem(procs); res["gpu"] = gpu({x.pid for x, _ in procs}); res["frames"] = trace(br, page, a.trace_secs)
        if a.owners and rep == 0: res["owners"] = owners(br, page)
        if a.soak:
            v = []
            for _ in range(a.soak // 10): page.wait_for_timeout(10000); v.append(round(mem(procs).get("page", 0)))
            res["soak_page_MB"] = v
        if a.shots and rep == 0: page.screenshot(path=str(a.out / f"{label}_{name.replace(' ', '_').replace('+', '_')}.png"))
        pg.close()
    except Exception as ex: res["error"] = f"{type(ex).__name__}: {str(ex)[:400]}"
    finally: br.close(); srv.shutdown()
    print(json.dumps(res), flush=True); return res
rows = []; dists = dict(d.split("=", 1) for d in a.dist); names = [n for n in CONFIGS if not a.only or n in a.only.split(",")]
with sync_playwright() as pw:
    for rep in range(a.reps):
        for name in names:
            for label in (list(dists) if rep % 2 == 0 else list(dists)[::-1]): rows.append(one(pw, label, dists[label], name, rep)); (a.out / "holiday_idle.json").write_text(json.dumps(rows, indent=1))
med = lambda v: round(statistics.median(v), 1) if v else "-"
print(f"\nSUMMARY {psutil.cpu_count()} logical CPUs, median of {a.reps} (CPU in % of one core)\n| build | look | all CPU | graphics | page | browser | % of the machine | memory graphics / page MB | GPU memory own + shared MB | 3D engine % | frames drawn / page frames / restyles per s |\n|---|---|---|---|---|---|---|---|---|---|---|")
for name in names:
    for label in dists:
        R = [r for r in rows if r["config"] == name and r["label"] == label and "core" in r]
        if not R: print(f"| {label} | {name} | failed: {[r.get('error', '')[:160] for r in rows if r['config'] == name][:1]} |"); continue
        g = lambda k, s: med([r[k].get(s, 0) for r in R]); print(f"| {label} | {name} | {med([r['core_total'] for r in R])} | {g('core', 'gpu')} | {g('core', 'page')} | {g('core', 'browser')} | {med([r['machine'] for r in R])} | {g('mem', 'gpu')} / {g('mem', 'page')} | {g('gpu', 'dedicated')} + {g('gpu', 'shared')} | {g('gpu', 'utilization')} | {g('frames', 'drawn')} / {g('frames', 'page frames')} / {g('frames', 'restyles')} |")
if a.soak: print("\nSOAK page MB every 10 s\n" + "\n".join(f"{r['label']} | {r['config']} | {r.get('soak_page_MB')}" for r in rows))

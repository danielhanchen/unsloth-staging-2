"""Cost of opening a long chat: load (cold), then switch away and back (warm) + main-thread CPU profile by function.
ui_open.py --dist D --turns 40,200,600 [--profile]"""
import argparse, json, sys, os, collections, statistics
from pathlib import Path
ap = argparse.ArgumentParser()
ap.add_argument("--dist", required=True); ap.add_argument("--repo", type=Path, default=Path(os.environ.get("WORKSPACE", "."))/"unsloth")
ap.add_argument("--turns", default="40,200,600"); ap.add_argument("--profile", action="store_true"); ap.add_argument("--leg", default="return"); ap.add_argument("--settle", type=int, default=1500, help="ms to wait after load, so leftover colouring of code is done"); ap.add_argument("--reps", type=int, default=3); ap.add_argument("--throttle", type=float, default=1)
a = ap.parse_args(); sys.path.insert(0, str(a.repo/"tests/studio"))
import _area_matrix as am
from playwright.sync_api import sync_playwright
def tm(c):
    m = {x["name"]: x["value"] for x in c.send("Performance.getMetrics")["metrics"]}
    return {k: m[k] * 1000 for k in ("ScriptDuration", "LayoutDuration", "RecalcStyleDuration", "TaskDuration")}
def prof(pr, top=40):
    n = {x["id"]: x for x in pr["nodes"]}; self_ = collections.Counter(); dt = pr["timeDeltas"]
    for s, d in zip(pr["samples"], dt): self_[s] += d
    agg = collections.Counter()
    for i, t in self_.items():
        cf = n[i]["callFrame"]; agg[f"{cf['functionName'] or '(anon)'} {cf['url'].split('/')[-1]}:{cf['lineNumber']+1}:{cf['columnNumber']}"] += t
    for k, v in agg.most_common(top): print(f"     {v/1000:8.1f} ms {k}")
MODE = am.app_modes()[0]
with sync_playwright() as p:
    br = p.chromium.launch(headless=True)
    for d in a.dist.split(","):
        srv, base = am.serve_app(Path(d))
        for t in map(int, a.turns.split(",")):
            rows = []
            for r in range(a.reps):
                pg = am.Page(br, base, t, MODE, am.settings_tabs()); page = pg.page; c = pg.ctx.new_cdp_session(page)
                if a.throttle > 1: c.send("Emulation.setCPUThrottlingRate", {"rate": a.throttle})
                c.send("Performance.enable", {"timeDomain": "threadTicks"}); page.wait_for_timeout(a.settle)
                page.evaluate("()=>{window.__lt=[];new PerformanceObserver(l=>{for(const e of l.getEntries())window.__lt.push(e.duration)}).observe({entryTypes:['longtask']})}")
                row = {}
                for leg in ("leave", "return"):
                    if a.profile and leg == a.leg and r == a.reps - 1: c.send("Profiler.enable"); c.send("Profiler.setSamplingInterval", {"interval": 200}); c.send("Profiler.start")
                    b = tm(c); page.evaluate("()=>{window.__lt.length=0}")
                    if leg == "leave": page.keyboard.press(("Meta" if sys.platform == "darwin" else "Control") + "+Shift+KeyO"); page.wait_for_function("()=>!document.querySelector('[data-role=\"assistant\"]')", timeout=20000)
                    else: page.evaluate("(id)=>{const e=[...document.querySelectorAll('[data-slot=\"sidebar-container\"] a, [data-slot=\"sidebar-container\"] button')].find(x=>x.textContent.includes('Gate'));e.click()}", None); page.wait_for_function(am.THREAD_LOADED, arg=2*t, timeout=60000)
                    page.wait_for_timeout(2500); e = tm(c); row[leg] = {k: e[k]-b[k] for k in b}; row[leg]["longest"] = max(page.evaluate("()=>window.__lt") or [0]); row[leg]["blocked"] = sum(max(0, x-50) for x in page.evaluate("()=>window.__lt"))
                    if a.profile and leg == a.leg and r == a.reps - 1: pr = c.send("Profiler.stop")["profile"]; prof(pr)
                rows.append(row); pg.close()
            for leg in ("leave", "return"):
                print(Path(d).name, f"turns={t} {leg:7}", {k: round(statistics.median(x[leg][k] for x in rows)) for k in rows[0][leg]}, flush=True)
        srv.shutdown()
    br.close()

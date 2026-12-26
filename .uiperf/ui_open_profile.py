"""What opening one surface costs, by function and by kind of work, base against head. ui_open_profile.py --dist A,B [--area browser_pane] [--turns 40] [--reps 6]"""
import argparse, os, sys, collections, json, statistics
from pathlib import Path
ap = argparse.ArgumentParser(); ap.add_argument("--dist", required=True); ap.add_argument("--repo", type=Path, default=Path(os.environ["WORKSPACE"])/"wt_gate"); ap.add_argument("--area", default="browser_pane"); ap.add_argument("--turns", type=int, default=40); ap.add_argument("--reps", type=int, default=6); ap.add_argument("--top", type=int, default=25); a = ap.parse_args(); sys.path.insert(0, str(a.repo/"tests/studio"))
import _area_matrix as am
from playwright.sync_api import sync_playwright
src = (Path(__file__).parent/"ui_panel_profile.py").read_text(); ns = {"collections": collections, "a": argparse.Namespace(callers="")}; exec(src[src.index("def agg(pr)"):src.index("tabs = a.tabs")], ns); agg = ns["agg"]
KEYS = ("TaskDuration", "ScriptDuration", "LayoutDuration", "RecalcStyleDuration", "LayoutCount", "RecalcStyleCount", "Nodes"); names = a.dist.split(","); s = am.AREAS[a.area]; R = {n: [] for n in names}; T = {n: collections.Counter() for n in names}; M = {n: collections.Counter() for n in names}
with sync_playwright() as p:
    br = p.chromium.launch(headless=True); srv = {n: am.serve_app(Path(n)) for n in names}
    for r in range(a.reps):
        for n in (names if r % 2 == 0 else names[::-1]):
            for prof in (False, True):
                pg = am.Page(br, srv[n][1], a.turns, am.app_modes()[0], am.settings_tabs()); c = pg.ctx.new_cdp_session(pg.page); s.get("setup") and (pg.act(s["setup"]), pg.page.wait_for_timeout(1200)); c.send("Performance.enable", {"timeDomain": "threadTicks"}); m = lambda: {x["name"]: x["value"] * (1000 if "Duration" in x["name"] else 1) for x in c.send("Performance.getMetrics")["metrics"] if x["name"] in KEYS}
                if prof: c.send("Profiler.enable"); c.send("Profiler.setSamplingInterval", {"interval": 200}); c.send("Profiler.start")
                b = m(); assert pg.act(s["open"]), "no control"; ok = pg.wait(s["ready"], 0); e = m(); pg.page.wait_for_timeout(600); e2 = m()
                if prof: me, tot = agg(c.send("Profiler.stop")["profile"]); M[n].update(me); T[n].update(tot)
                else: R[n].append({k: e2[k] - b[k] for k in KEYS}); ok or print("not ready", n)
                pg.close()
    br.close()
for n in names: print(f"{Path(n).name:18} " + "  ".join(f"{k} {statistics.median(x[k] for x in R[n]):.0f}" for k in KEYS) + "   task " + " ".join(f"{x['TaskDuration']:.0f}" for x in R[n]))
if len(names) > 1:
    b, h = names; idle = lambda k: k.startswith(("(idle)", "(root)"))
    for lab, X in (("self", M), ("with callees", T)): print(f" {lab}, largest increases (profiled runs):"); [print(f"  {(X[h][k]-X[b][k])/a.reps:+7.1f} ms {X[b][k]/a.reps:7.1f} -> {X[h][k]/a.reps:7.1f}  {k}") for k in sorted(set(X[h]) | set(X[b]), key=lambda k: X[b][k]-X[h][k])[:a.top] if not idle(k)]

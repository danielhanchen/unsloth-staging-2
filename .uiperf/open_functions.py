"""Which functions run while one gate area opens (unminified dist): time with callees and own time, mean of N first openings.
open_functions.py DIST [--area browser_pane] [--reps 6] [--turns 40] [--top 60] [--grep REGEX]"""
import argparse, collections, os, re, sys
from pathlib import Path
ap = argparse.ArgumentParser(); ap.add_argument("dist"); ap.add_argument("--area", default="browser_pane"); ap.add_argument("--turns", type=int, default=40); ap.add_argument("--reps", type=int, default=6); ap.add_argument("--top", type=int, default=60); ap.add_argument("--grep", default=""); ap.add_argument("--repo", type=Path, default=Path(os.environ.get("WORKSPACE", "."))/"wt_perf")
a = ap.parse_args(); sys.path.insert(0, str(a.repo/"tests/studio"))
import _area_matrix as am
from playwright.sync_api import sync_playwright
src = (Path(__file__).parent/"ui_panel_profile.py").read_text(); ns = {"collections": collections, "a": argparse.Namespace(callers="")}; exec(src[src.index("def agg(pr)"):src.index("tabs = a.tabs")], ns); agg = ns["agg"]
s = am.AREAS[a.area]; me, tot = collections.Counter(), collections.Counter()
with sync_playwright() as p:
    br = p.chromium.launch(headless=True); srv, url = am.serve_app(Path(a.dist))
    for r in range(a.reps):
        pg = am.Page(br, url, a.turns, am.app_modes()[0], am.settings_tabs()); page = pg.page; s.get("setup") and pg.act(s["setup"]); page.wait_for_timeout(2500); c = pg.ctx.new_cdp_session(page)
        c.send("Profiler.enable"); c.send("Profiler.setSamplingInterval", {"interval": 200}); c.send("Profiler.start"); assert pg.act(s["open"]); pg.wait(s["ready"], 0); page.wait_for_timeout(900)
        m, t = agg(c.send("Profiler.stop")["profile"]); me.update(m); tot.update(t); pg.close()
    br.close()
rx = re.compile(a.grep) if a.grep else None; skip = re.compile(r"^\((idle|root|program)")
print(f"{Path(a.dist).name} {a.area}: busy {sum(v for k, v in me.items() if not skip.match(k))/a.reps:.0f} ms, program {sum(v for k, v in me.items() if k.startswith('(program'))/a.reps:.0f} ms")
for lab, X in (("with callees", tot), ("own time", me)):
    print(" " + lab); [print(f"  {v/a.reps:7.1f} ms  {k}") for k, v in [(k, v) for k, v in X.most_common() if not skip.match(k) and (not rx or rx.search(k))][:a.top if lab[0] == "w" else 25]]

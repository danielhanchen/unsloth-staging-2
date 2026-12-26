"""Which code forces each style / layout pass while one gate area opens (unminified dist): time and count per JS caller, summed over N openings.
open_layouts.py DIST[,DIST2] [--area browser_pane] [--reps 4] [--turns 40]"""
import argparse, collections, json, os, sys, tempfile
from pathlib import Path
ap = argparse.ArgumentParser(); ap.add_argument("dists"); ap.add_argument("--area", default="browser_pane"); ap.add_argument("--turns", type=int, default=40); ap.add_argument("--reps", type=int, default=4); ap.add_argument("--repo", type=Path, default=Path(os.environ.get("WORKSPACE", "."))/"wt_panel"); ap.add_argument("--top", type=int, default=16)
a = ap.parse_args(); sys.path.insert(0, str(a.repo/"tests/studio"))
import _area_matrix as am
from playwright.sync_api import sync_playwright
s = am.AREAS[a.area]
with sync_playwright() as p:
    br = p.chromium.launch(headless=True, timeout=600000)
    for d in a.dists.split(","):
        srv, url = am.serve_app(Path(d)); ms = collections.Counter(); n = collections.Counter(); el = collections.Counter(); free = 0
        for r in range(a.reps):
            pg = am.Page(br, url, a.turns, am.app_modes()[0], am.settings_tabs()); page = pg.page; s.get("setup") and (pg.act(s["setup"]), page.wait_for_timeout(1200)); page.wait_for_timeout(2000); f = tempfile.mktemp(suffix=".json")
            br.start_tracing(page=page, path=f, categories=["devtools.timeline", "disabled-by-default-devtools.timeline", "disabled-by-default-devtools.timeline.stack"]); assert pg.act(s["open"]); pg.wait(s["ready"], 0); page.wait_for_timeout(1000); br.stop_tracing(); ev = json.load(open(f))["traceEvents"]; os.unlink(f); pg.close()
            for e in ev:
                if e.get("ph") != "X" or e["name"] not in ("UpdateLayoutTree", "Layout"): continue
                b = e.get("args", {}).get("beginData") or {}; st = b.get("stackTrace") or []
                who = " < ".join(f"{x['functionName'] or '(anon)'}@{x['url'].split('/')[-1].split('-')[0]}:{x['lineNumber']}" for x in st[:4]) if st else "(the frame itself)"
                k = (e["name"], who); ms[k] += e.get("tdur", e["dur"])/1000; n[k] += 1; el[k] += e.get("args", {}).get("elementCount", 0) or 0
        print(f"== {Path(d).name} {a.area}, per opening: style {sum(v for k, v in ms.items() if k[0] != 'Layout')/a.reps:.0f} ms in {sum(v for k, v in n.items() if k[0] != 'Layout')/a.reps:.0f}, layout {sum(v for k, v in ms.items() if k[0] == 'Layout')/a.reps:.0f} ms in {sum(v for k, v in n.items() if k[0] == 'Layout')/a.reps:.0f}", flush=True)
        for k, v in ms.most_common(a.top): print(f"  {v/a.reps:6.1f} ms x{n[k]/a.reps:4.1f} {el[k]/a.reps:6.0f} el  {k[0][:6]}  {k[1][:230]}", flush=True)
        srv.shutdown()
    br.close()

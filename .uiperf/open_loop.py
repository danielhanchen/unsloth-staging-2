"""Open the same long chat again and again, builds alternating; for each open that fails print why (failed requests, console, page errors, rows).
open_loop.py --dists main=D,pr=D [--turns 600] [--n 15] [--limit 60]"""
import argparse, collections, json, os, sys, time
from pathlib import Path
ap = argparse.ArgumentParser(); ap.add_argument("--dists", required=True); ap.add_argument("--turns", type=int, default=600); ap.add_argument("--n", type=int, default=15); ap.add_argument("--limit", type=int, default=60); a = ap.parse_args()
sys.path.insert(0, str(Path(os.environ["WORKSPACE"])/"wt_gate/tests/studio"))
import _area_matrix as am
from playwright.sync_api import sync_playwright
arms = [x.split("=", 1) for x in a.dists.split(",")]; res = collections.defaultdict(list); why = collections.Counter()
with sync_playwright() as p:
    br = p.chromium.launch(headless=True); srv = {n: am.serve_app(Path(d)) for n, d in arms}
    for i in range(a.n):
        for n, _ in (arms if i % 2 == 0 else arms[::-1]):
            log = []; new = br.new_context
            def ctx(**k):
                c = new(**k); c.on("page", lambda g: (g.on("requestfailed", lambda r: log.append(f"{r.failure} {r.url.rsplit('/', 1)[-1][:40]}")), g.on("pageerror", lambda e: log.append("pageerror " + str(e)[:150])), g.on("crash", lambda *_: log.append("CRASH")))); c.set_default_timeout(a.limit * 1000); pages.append(c); return c
            pages = []; br.new_context = ctx; t = time.time(); err = ""
            wf = am.THREAD_LOADED
            try: pg = am.Page(br, srv[n][1], a.turns, am.app_modes()[0], am.settings_tabs()); ok = True
            except Exception as e: ok = False; err = str(e).splitlines()[0][:80]
            br.new_context = new; s = time.time() - t; net = sum("NETWORK_CHANGED" in x for x in log); res[n].append((ok, round(s, 1), net))
            if not ok: why[n, "network changed" if net else "OTHER"] += 1; print(f"{i} {n} FAILED after {s:.0f} s {err}; network changed {net}; {log[:4]}; rows", pages[0].pages[0].evaluate("() => document.querySelectorAll('[data-role]').length") if pages and pages[0].pages else "?", flush=True)
            elif net: print(f"{i} {n} opened in {s:.1f} s although {net} requests failed: {log[:2]}", flush=True)
            for c in pages: c.close()
    br.close()
for n, _ in arms: r = res[n]; ok = sorted(x[1] for x in r if x[0]); print(f"{n}: opened {len(ok)} of {len(r)}, median {ok[len(ok)//2] if ok else '-'} s, slowest {ok[-1] if ok else '-'} s; failures {dict((k[1], v) for k, v in why.items() if k[0] == n)}")

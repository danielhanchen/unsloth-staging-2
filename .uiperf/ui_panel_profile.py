"""Which functions cost more while a side panel tab is open and a reply streams. ui_panel_profile.py --dist RAW [--tabs closed,Activity] [--turns 200] [--reps 2] [--edits N]"""
import argparse, os, sys, collections
from pathlib import Path
ap = argparse.ArgumentParser(); ap.add_argument("--dist", required=True); ap.add_argument("--repo", type=Path, default=Path(os.environ.get("WORKSPACE", "."))/"wt_gate"); ap.add_argument("--tabs", default="closed,Activity"); ap.add_argument("--turns", type=int, default=200); ap.add_argument("--reps", type=int, default=2); ap.add_argument("--chars", type=int, default=12000); ap.add_argument("--top", type=int, default=24); ap.add_argument("--callers", default=""); a = ap.parse_args(); sys.path.insert(0, str(a.repo/"tests/studio"))
import long_thread_ab as lt, _area_matrix as am
from playwright.sync_api import sync_playwright
lt.lengthen_stream(a.chars); src = (Path(__file__).parent/"ui_panel.py").read_text(); ns = {}; exec(src[src.index("PANEL = "):src.index("def count(c)")], ns); tab = ns["tab"]
def agg(pr):
    n = {x["id"]: x for x in pr["nodes"]}; s = collections.Counter(); par = {c: x["id"] for x in pr["nodes"] for c in x.get("children", [])}
    for i, d in zip(pr["samples"], pr["timeDeltas"]): s[i] += d / 1000
    name = lambda i: f"{n[i]['callFrame']['functionName'] or '(anon)'}:{n[i]['callFrame']['lineNumber']} @{n[i]['callFrame']['url'].split('/')[-1].split('-')[0]}"; me, tot = collections.Counter(), collections.Counter()
    for i, t in s.items():
        me[name(i)] += t; seen = set(); j = i
        while j is not None:
            k = name(j)
            if k not in seen: seen.add(k); tot[k] += t
            j = par.get(j)
    for i, t in s.items():
        nm = n[i]['callFrame']['functionName']
        if nm and nm in a.callers.split(','): tot[f'CALL {nm} <- {name(par[i])} <- {name(par.get(par[i], par[i]))}'] += t
    return me, tot
tabs = a.tabs.split(","); M = {t: collections.Counter() for t in tabs}; T = {t: collections.Counter() for t in tabs}
with sync_playwright() as p:
    br = p.chromium.launch(headless=True); srv, base = am.serve_app(Path(a.dist))
    for r in range(a.reps):
        for t in (tabs if r % 2 == 0 else tabs[::-1]):
            pg = am.Page(br, base, a.turns, am.app_modes()[0], am.settings_tabs()); page = pg.page; tab(page, t); c = pg.ctx.new_cdp_session(page); page.locator(".aui-composer-input").first.click(); page.keyboard.type(am.STREAM_PROMPT); page.wait_for_timeout(1500)
            c.send("Profiler.enable"); c.send("Profiler.setSamplingInterval", {"interval": 300}); c.send("Profiler.start"); page.keyboard.press("Enter"); assert pg.wait(("streamed", am.STREAM_END), 0), "reply did not finish"; page.wait_for_timeout(500); me, tot = agg(c.send("Profiler.stop")["profile"]); pg.close(); M[t].update(me); T[t].update(tot)
    br.close()
idle = lambda k: k.startswith(("(idle)", "(root)")); b = tabs[0]
for t in tabs[1:]:
    print(f"\n{t} against {b}: busy {sum(v for k, v in M[b].items() if not idle(k))/a.reps:.0f} -> {sum(v for k, v in M[t].items() if not idle(k))/a.reps:.0f} ms")
    for lab, X in (("self", M), ("with callees", T)): print(f" {lab}, largest increases:"); [print(f"  {(X[t][k]-X[b][k])/a.reps:+8.0f} ms {X[b][k]/a.reps:7.0f} -> {X[t][k]/a.reps:7.0f}  {k}") for k in sorted(set(X[t]) | set(X[b]), key=lambda k: X[b][k]-X[t][k])[:a.top] if not idle(k)]

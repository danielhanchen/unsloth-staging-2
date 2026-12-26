"""Streaming cost by function: base vs head, unminified dists. ui_stream_profile.py --dist A,B --turns 600 --chars 12000 [--reps 2]
Prints self time per function for each dist and the largest differences (head - base)."""
import argparse, sys, os, collections, statistics, time
from pathlib import Path
ap = argparse.ArgumentParser(); ap.add_argument("--dist", required=True); ap.add_argument("--repo", type=Path, default=Path(os.environ.get("WORKSPACE", "."))/"unsloth")
ap.add_argument("--turns", type=int, default=600); ap.add_argument("--chars", type=int, default=12000); ap.add_argument("--reps", type=int, default=2); ap.add_argument("--top", type=int, default=30)
a = ap.parse_args(); sys.path.insert(0, str(a.repo/"tests/studio"))
import long_thread_ab as lt, _area_matrix as am
from playwright.sync_api import sync_playwright
if a.chars: lt.lengthen_stream(a.chars)
def agg(pr):
    n = {x["id"]: x for x in pr["nodes"]}; self_ = collections.Counter(); calls = collections.Counter()
    for s, d in zip(pr["samples"], pr["timeDeltas"]): self_[s] += d
    out = collections.Counter()
    for i, t in self_.items():
        cf = n[i]["callFrame"]; out[f"{cf['functionName'] or '(anon)'} @{cf['url'].split('/')[-1].split('-')[0]}"] += t / 1000
    return out
def one(br, base):
    pg = am.Page(br, base, a.turns, am.app_modes()[0], am.settings_tabs()); page = pg.page; c = pg.ctx.new_cdp_session(page)
    page.locator("form textarea").first.click(); page.keyboard.type(am.STREAM_PROMPT); page.wait_for_timeout(1500)
    c.send("Profiler.enable"); c.send("Profiler.setSamplingInterval", {"interval": 250}); c.send("Performance.enable")
    m = lambda: {x["name"]: x["value"] * 1000 for x in c.send("Performance.getMetrics")["metrics"]}
    b = m(); c.send("Profiler.start"); page.keyboard.press("Enter")
    page.wait_for_function("(t) => document.body.innerText.includes(t)", arg=am.STREAM_END, timeout=240000); page.wait_for_timeout(500)
    pr = c.send("Profiler.stop")["profile"]; e = m(); pg.close()
    return agg(pr), {k: e[k] - b[k] for k in ("TaskDuration", "ScriptDuration", "LayoutDuration", "RecalcStyleDuration")}
names = a.dist.split(","); res = {n: [] for n in names}
with sync_playwright() as p:
    br = p.chromium.launch(headless=True); srv = {n: am.serve_app(Path(n)) for n in names}
    for r in range(a.reps):
        for n in (names if r % 2 == 0 else names[::-1]):
            g, m = one(br, srv[n][1]); res[n].append((g, m)); print(Path(n).name, "rep", r, {k: round(v) for k, v in m.items()}, flush=True)
    br.close()
mean = {}
for n in names:
    t = collections.Counter()
    for g, _ in res[n]: t.update(g)
    mean[n] = {k: v / a.reps for k, v in t.items()}
b, h = mean[names[0]], mean[names[-1]]; keys = set(b) | set(h)
idle = lambda k: k.startswith(("(idle)", "(program)", "(root)"))
print("total self (no idle): base %.0f head %.0f ms" % tuple(sum(v for k, v in x.items() if not idle(k)) for x in (b, h)))
print("largest increases:"); [print(f"  {h.get(k,0)-b.get(k,0):+8.1f} ms  {b.get(k,0):8.1f} -> {h.get(k,0):8.1f}  {k}") for k in sorted(keys, key=lambda k: b.get(k,0)-h.get(k,0))[:a.top] if not idle(k)]
print("largest decreases:"); [print(f"  {h.get(k,0)-b.get(k,0):+8.1f} ms  {b.get(k,0):8.1f} -> {h.get(k,0):8.1f}  {k}") for k in sorted(keys, key=lambda k: h.get(k,0)-b.get(k,0))[:8] if not idle(k)]

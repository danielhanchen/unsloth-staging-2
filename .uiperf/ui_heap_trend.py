"""Does memory keep growing when one surface is opened again and again? ui_heap_trend.py --dist D --area tools_menu|idle [--rounds 200] [--step 25] [--turns 40]
JS heap after four garbage collections every STEP rounds, with an `idle` control that only waits as long. --sample prints which functions allocated what is still alive at the end."""
import argparse, json, os, sys, time, collections
from pathlib import Path
ap = argparse.ArgumentParser(); ap.add_argument("--dist", required=True); ap.add_argument("--repo", type=Path, default=Path(os.environ["WORKSPACE"])/"wt_gate"); ap.add_argument("--area", default="tools_menu"); ap.add_argument("--rounds", type=int, default=200); ap.add_argument("--step", type=int, default=25); ap.add_argument("--turns", type=int, default=40); ap.add_argument("--sample", action="store_true"); a = ap.parse_args()
src = (Path(__file__).parent/"ui_idempotent.py").read_text(); head, body = src.split("rows = []; names", 1); sys.argv = ["x", "--dist", a.dist, "--repo", str(a.repo), "--turns", str(a.turns)]; keep = a
exec(head); a = keep
def heap(c):
    r = count(c); return r
with sync_playwright() as p:
    br = p.chromium.launch(headless=True, args=["--js-flags=--expose-gc"]); srv, base = am.serve_app(Path(a.dist)); mode = next(m for m in am.app_modes() if m["name"] == "default")
    pg = am.Page(br, base, a.turns, mode, am.settings_tabs()); c = pg.ctx.new_cdp_session(pg.page)
    c.send("HeapProfiler.enable"); one = 0.6
    for i in range(8):
        t = time.time(); once(pg, a.area) if a.area != "idle" else pg.page.wait_for_timeout(600); one = time.time() - t
    pg.page.wait_for_timeout(1500); first = last = heap(c)
    if a.sample: c.send("HeapProfiler.startSampling", {"samplingInterval": 4096, "includeObjectsCollectedByMajorGC": False, "includeObjectsCollectedByMinorGC": False})
    print(f"{a.area:16} start {first[0]/1048576:.2f} MB, {one:.2f} s a round", flush=True)
    for n in range(a.step, a.rounds + 1, a.step):
        for _ in range(a.step):
            if a.area == "idle": pg.page.wait_for_timeout(600)
            else: once(pg, a.area)
        pg.page.wait_for_timeout(1500); x = heap(c)
        print(f"{a.area:16} {n:4} rounds {x[0]/1048576:7.2f} MB  {(x[0]-last[0])/1024/a.step:7.1f} KB/round  nodes {x[1]-last[1]:+d}  listeners {x[2]-last[2]:+d}", flush=True); last = x
    print(f"{a.area:16} total {(last[0]-first[0])/1024/a.rounds:.1f} KB/round over {a.rounds}", flush=True)
    if a.sample:
        prof = c.send("HeapProfiler.stopSampling")["profile"]; agg = collections.Counter()
        def walk(n, path):
            f = n["callFrame"]; me = f"{f['functionName'] or '(anon)'} {f['url'].split('/')[-1][:40]}:{f['lineNumber']}:{f['columnNumber']}"; path = path + [me]; agg[" < ".join(reversed(path[-4:]))] += n["selfSize"]
            for k in n.get("children", []): walk(k, path)
        walk(prof["head"], []); print(f"alive at the end, allocated in the window: {sum(agg.values())/1024:.0f} KB")
        for k, v in agg.most_common(25): print(f"  {v/1024:7.0f} KB  {k[:330]}")
    pg.close(); br.close()

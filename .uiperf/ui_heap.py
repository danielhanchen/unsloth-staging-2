"""JS heap after GC, DOM nodes, listeners per state; optional heap snapshot summary by constructor / top strings.
ui_heap.py --dist D[,D2..] --turns 0,40,200 [--snapshot]"""
import argparse, json, sys, os, collections
from pathlib import Path
ap = argparse.ArgumentParser()
ap.add_argument("--dist", required=True); ap.add_argument("--repo", type=Path, default=Path(os.environ["WORKSPACE"])/"unsloth")
ap.add_argument("--turns", default="40"); ap.add_argument("--mode", default="default"); ap.add_argument("--snapshot", action="store_true")
ap.add_argument("--out", type=Path)
a = ap.parse_args()
sys.path.insert(0, str(a.repo/"tests/studio"))
import _area_matrix as am
from playwright.sync_api import sync_playwright
def usage(c):
    for _ in range(3): c.send("HeapProfiler.collectGarbage")
    u = c.send("Runtime.getHeapUsage"); d = c.send("Memory.getDOMCounters")
    return {"used": round(u["usedSize"]/2**20,1), "total": round(u["totalSize"]/2**20,1), "emb": round(u.get("embedderHeapUsedSize",0)/2**20,1), "ext": round(u.get("backingStorageSize",0)/2**20,1), "nodes": d["nodes"], "listeners": d["jsEventListeners"], "docs": d["documents"]}
def snapshot(c):
    ch = []; c.on("HeapProfiler.addHeapSnapshotChunk", lambda e: ch.append(e["chunk"]))
    c.send("HeapProfiler.takeHeapSnapshot", {"reportProgress": False}); s = json.loads("".join(ch)); return s
def summ(s):
    m = s["snapshot"]["meta"]; f = m["node_fields"]; n = len(f); T = m["node_types"][0]; N = s["nodes"]; S = s["strings"]
    ti, ni, si = f.index("type"), f.index("name"), f.index("self_size")
    bt = collections.Counter(); bn = collections.Counter(); cnt = collections.Counter(); big = []
    for i in range(0, len(N), n):
        t = T[N[i+ti]]; sz = N[i+si]; bt[t] += sz
        nm = S[N[i+ni]]
        if t in ("string", "concatenated string", "sliced string"):
            if sz > 60000: big.append((sz, nm[:110].replace("\n", " ")))
        else: bn[(t, nm[:70])] += sz; cnt[(t, nm[:70])] += 1
    print("  by type MB:", {k: round(v/2**20, 1) for k, v in bt.most_common()})
    for k, v in bn.most_common(28): print(f"   {v/2**20:7.2f} MB n={cnt[k]:7d} {k}")
    print("  big strings:"); 
    for sz, nm in sorted(big, reverse=True)[:25]: print(f"   {sz/2**20:7.2f} MB {nm!r}")
res = []
with sync_playwright() as p:
    br = p.chromium.launch(headless=True, args=["--js-flags=--expose-gc"])
    for d in a.dist.split(","):
        srv, base = am.serve_app(Path(d))
        for t in map(int, a.turns.split(",")):
            try:
                pg = am.Page(br, base, t, {m["name"]: m for m in am.app_modes()}[a.mode], am.settings_tabs()); c = pg.ctx.new_cdp_session(pg.page)
                pg.page.wait_for_timeout(2500); u = usage(c); r = {"dist": Path(d).name, "turns": t, **u}; res.append(r); print(r, flush=True)
                if a.snapshot: s = snapshot(c); summ(s); (Path(os.environ["WORKSPACE"])/f"temp/heap_{Path(d).name}_{t}.heapsnapshot").write_text(json.dumps(s))
                pg.close()
            except Exception as e: print(Path(d).name, t, "ERR", str(e)[:200], flush=True)
        srv.shutdown()
    br.close()
if a.out: a.out.parent.mkdir(parents=True, exist_ok=True); a.out.write_text(json.dumps(res, indent=1))

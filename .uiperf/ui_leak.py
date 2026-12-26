"""Leak or warm-up? Counts after every K rounds of one area, then who holds the detached nodes. ui_leak.py --dist D --area settings [--steps 6 --k 5] [--snap]"""
import argparse, json, os, sys, collections
from pathlib import Path
ap = argparse.ArgumentParser(); ap.add_argument("--dist", required=True); ap.add_argument("--area", required=True); ap.add_argument("--steps", type=int, default=6); ap.add_argument("--k", type=int, default=5); ap.add_argument("--snap", action="store_true"); ap.add_argument("--only", default="", help="only detached nodes whose name has this text"); ap.add_argument("--turns", type=int, default=20); ap.add_argument("--repo", type=Path, default=Path(os.environ["WORKSPACE"])/"unsloth")
a = ap.parse_args(); src = (Path(__file__).parent/"ui_idempotent.py").read_text().split("rows = []; names")[0]; sys.argv = ["x", "--dist", a.dist, "--turns", str(a.turns), "--repo", str(a.repo)]; keep = a; g = {"__name__": "lib", "__file__": __file__}; exec(compile(src, "ui_idempotent", "exec"), g); once, count, am = g["once"], g["count"], g["am"]; a = keep
from playwright.sync_api import sync_playwright
def holders(c):
    ch = []; c.on("HeapProfiler.addHeapSnapshotChunk", lambda e: ch.append(e["chunk"])); c.send("HeapProfiler.takeHeapSnapshot", {"reportProgress": False}); s = json.loads("".join(ch)); m = s["snapshot"]["meta"]; nf, ef = m["node_fields"], m["edge_fields"]; N, E, S = s["nodes"], s["edges"], s["strings"]; W, X = len(nf), len(ef)
    T, ET = m["node_types"][0], m["edge_types"][0]; ty, nm, ec, dt = (nf.index(k) for k in ("type", "name", "edge_count", "detachedness")); et, en, to = (ef.index(k) for k in ("type", "name_or_index", "to_node")); n = len(N) // W
    first = [0] * (n + 1)
    for i in range(n): first[i + 1] = first[i] + N[i * W + ec]
    name = lambda i: f"{T[N[i*W+ty]]}:{S[N[i*W+nm]][:70]}"; det = [i for i in range(n) if N[i*W+dt] == 2]; ONLY = keep.only; print("  detached nodes in snapshot:", len(det), collections.Counter(S[N[i*W+nm]].split(" ")[1 if S[N[i*W+nm]].startswith("Detached") else 0][:30] for i in det).most_common(10))
    par = [-1] * n; pe = [None] * n; seen = bytearray(n); q = collections.deque([0]); seen[0] = 1  # breadth first from the root: shortest path to each object
    while q:
        i = q.popleft()
        for e in range(first[i], first[i + 1]):
            k = E[e*X+et]
            if ET[k] == "weak": continue
            j = E[e*X+to] // W
            if not seen[j]: seen[j] = 1; par[j] = i; pe[j] = (ET[k], S[E[e*X+en]] if ET[k] not in ("element", "hidden") else E[e*X+en]); q.append(j)
    ds = set(det); heads = collections.Counter(); ex = {}
    for i in [i for i in det if ONLY in S[N[i*W+nm]]]:
        j = i
        while par[j] in ds: j = par[j]
        path = []; k = par[j]; lab = f".{pe[j][1]}" if pe[j] else ""
        while k > 0 and len(path) < 26: path.append(f"{name(k)}{lab}"); lab = f".{pe[k][1]}" if pe[k] else ""; k = par[k]
        key = " <- ".join(path[:4]); heads[key] += 1; ex.setdefault(key, (name(j), path))
    for k, v in heads.most_common(14): print(f"  {v} detached via {ex[k][0]}"); [print("       ", x[:170]) for x in ex[k][1]]
with sync_playwright() as p:
    br = p.chromium.launch(headless=True, args=["--js-flags=--expose-gc"]); srv, base = am.serve_app(Path(a.dist)); pg = am.Page(br, base, a.turns, am.app_modes()[0], am.settings_tabs()); c = pg.ctx.new_cdp_session(pg.page); last = None
    for st in range(a.steps + 1):
        pg.page.wait_for_timeout(1200); x = count(c); print(f"after {st*a.k:3} rounds: heap {x[0]/2**20:6.1f} MB nodes {x[1]:6} listeners {x[2]:6}" + (f"   per round {(x[0]-last[0])/1024/a.k:7.1f} KB {(x[1]-last[1])/a.k:7.1f} {(x[2]-last[2])/a.k:7.1f}" if last else ""), flush=True); last = x
        if st < a.steps:
            for _ in range(a.k): e = once(pg, a.area); e and print("  !", e)
    if a.snap: holders(c)
    br.close()

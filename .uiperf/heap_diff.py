"""What grows when a surface is opened again and again? Two heap snapshots N rounds apart, objects counted by kind; with what holds the grown kinds. heap_diff.py --dist D --repo R --area model_picker [--warm 50 --rounds 100]"""
import collections, json, os, sys; from pathlib import Path
src = (Path(__file__).parent/"ui_idempotent.py").read_text(); head = src.split("rows = []; names", 1)[0].replace('a = ap.parse_args()', 'ap.add_argument("--area"); a = ap.parse_args()'); exec(head)
def snap(pg, c):
    buf = []; h = lambda m: buf.append(m["chunk"]); c.on("HeapProfiler.addHeapSnapshotChunk", h); print("counted", count(c)); c.send("HeapProfiler.takeHeapSnapshot", {"reportProgress": False}); pg.page.wait_for_timeout(400); c.remove_listener("HeapProfiler.addHeapSnapshotChunk", h); return json.loads("".join(buf))
def tally(S):
    m = S["snapshot"]["meta"]; N, T = S["nodes"], S["strings"]; w = len(m["node_fields"]); t = m["node_types"][0]; o = {k: i for i, k in enumerate(m["node_fields"])}; C = collections.Counter(); B = collections.Counter(); ids = {}
    for i in range(0, len(N), w):
        k = (t[N[i]], T[N[i + o["name"]]][:60] if t[N[i]] not in ("string", "concatenated string", "sliced string", "number") else t[N[i]]); C[k] += 1; B[k] += N[i + o["self_size"]]; ids[N[i + o["id"]]] = i // w
    return C, B, ids
with sync_playwright() as p:
    br = p.chromium.launch(headless=True, args=["--js-flags=--expose-gc"]); srv, base = am.serve_app(Path(a.dist)); pg = am.Page(br, base, a.turns, next(m for m in am.app_modes() if m["name"] == a.mode), am.settings_tabs()); c = pg.ctx.new_cdp_session(pg.page)
    for _ in range(a.warm): once(pg, a.area)
    pg.page.wait_for_timeout(1500); A = snap(pg, c)
    for _ in range(a.rounds): once(pg, a.area)
    pg.page.wait_for_timeout(1500); Z = snap(pg, c); pg.close(); br.close(); srv.shutdown()
ca, ba, ia = tally(A); cz, bz, iz = tally(Z); D = {k: bz[k] - ba[k] for k in bz}; print("grown in all", sum(D.values()) // 1024, "KB over", a.rounds)
top = sorted(D, key=lambda k: -D[k])[:22]
for k in top: print(f"{D[k]/1024:8.1f} KB  {cz[k]-ca[k]:+7} objects  {k}")
S = Z; m = S["snapshot"]["meta"]; N, E, T = S["nodes"], S["edges"], S["strings"]; nf, ef = len(m["node_fields"]), len(m["edge_fields"]); nt, et = m["node_types"][0], m["edge_types"][0]; ni = {k: i for i, k in enumerate(m["node_fields"])}; name = lambda i: T[N[i*nf + ni["name"]]][:50]; cnt = len(N)//nf; first = [0]*(cnt + 1)
for i in range(cnt): first[i+1] = first[i] + N[i*nf + ni["edge_count"]]
par = [-1]*cnt; pe = [""]*cnt; q = collections.deque([0]); par[0] = 0
while q:
    i = q.popleft()
    for k in range(first[i], first[i+1]):
        t, nm, to = E[k*ef], E[k*ef+1], E[k*ef+2]//nf
        if et[t] == "weak" or par[to] != -1: continue
        par[to] = i; pe[to] = str(nm) if et[t] in ("element", "hidden") else T[nm]; q.append(to)
new = [j for h, j in iz.items() if h not in ia and par[j] != -1]; G = collections.Counter(); sz = collections.Counter(); ex = {}
for j in new:
    path, x = [], j
    while x and len(path) < 400: path.append(x); x = par[x]
    own = N[j*nf + ni["self_size"]]; key = " < ".join(f"{pe[y] if not pe[y].isdigit() else '#'}:{name(y)[:28]}" for y in path[:7]); G[key] += 1; sz[key] += own; ex.setdefault(key, [f"{pe[y]}:{name(y)[:40]}" for y in path[:16]])
print("\nnew objects by what holds them (own size):")
for k, v in sz.most_common(14): print(f"{v/1024:7.1f} KB {G[k]:6}x  {k}")

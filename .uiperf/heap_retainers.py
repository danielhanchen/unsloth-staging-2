"""What keeps the page elements of a closed surface? heap_retainers.py --dist D --repo R --area model_picker [--n 10]: opens and closes it N times, takes a heap snapshot, prints the shortest strong path from the root to detached elements, grouped."""
import collections, json, os, sys; from pathlib import Path
src = (Path(__file__).parent/"ui_idempotent.py").read_text(); head = src.split("rows = []; names", 1)[0]; head = head.replace('a = ap.parse_args()', 'ap.add_argument("--area"); ap.add_argument("--n", type=int, default=10); a = ap.parse_args()'); exec(head)
with sync_playwright() as p:
    br = p.chromium.launch(headless=True, args=["--js-flags=--expose-gc"]); srv, base = am.serve_app(Path(a.dist)); pg = am.Page(br, base, a.turns, next(m for m in am.app_modes() if m["name"] == a.mode), am.settings_tabs()); c = pg.ctx.new_cdp_session(pg.page)
    for _ in range(a.n): e = once(pg, a.area)
    pg.page.wait_for_timeout(1500); print("nodes", count(c)[1], e); buf = []; c.on("HeapProfiler.addHeapSnapshotChunk", lambda m: buf.append(m["chunk"])); c.send("HeapProfiler.takeHeapSnapshot", {"reportProgress": False}); pg.page.wait_for_timeout(500); pg.close(); br.close(); srv.shutdown()
S = json.loads("".join(buf)); m = S["snapshot"]["meta"]; N, E, T = S["nodes"], S["edges"], S["strings"]; nf, ef = len(m["node_fields"]), len(m["edge_fields"]); nt, et = m["node_types"][0], m["edge_types"][0]
ni = {k: i for i, k in enumerate(m["node_fields"])}; name = lambda i: T[N[i*nf + ni["name"]]]; cnt = len(N)//nf; first = [0]*(cnt + 1)
for i in range(cnt): first[i+1] = first[i] + N[i*nf + ni["edge_count"]]
par = [-1]*cnt; pe = [None]*cnt; q = collections.deque([0]); par[0] = 0
while q:
    i = q.popleft()
    for k in range(first[i], first[i+1]):
        t, nm, to = E[k*ef], E[k*ef+1], E[k*ef+2]//nf
        if et[t] == "weak" or par[to] != -1: continue
        lab = str(nm) if et[t] in ("element", "hidden") else T[nm]
        if "WeakMap" in lab or "weak" in lab.lower() and et[t] == "internal": continue
        par[to] = i; pe[to] = f"{et[t]}:{lab}"; q.append(to)
DT = ni.get("detachedness"); isdet = lambda i: name(i).startswith("Detached ") or DT is not None and N[i*nf + DT] == 2
det = [i for i in range(cnt) if isdet(i) and par[i] != -1]; print("fields", m["node_fields"], "detached unreachable by strong refs:", sum(1 for i in range(cnt) if isdet(i) and par[i] == -1)); print("detached elements:", len(det), collections.Counter(name(i)[:60] for i in det).most_common(8)); G = collections.Counter(); ex = {}
for i in det:
    path, x = [], i
    while x: path.append(f"{pe[x]} -> {name(x)[:70]}"); x = par[x]
    path = path[::-1]; y, ch = i, [i]
    while y: y = par[y]; ch.append(y)
    ch = ch[::-1][1:]; j = next((k for k, z in enumerate(ch) if isdet(z)), len(path)); key = " | ".join(s.split(" -> ")[0] for s in path[max(0, j-7):j+1]); G[key] += 1; ex.setdefault(key, path[:j+2])
for k, n in G.most_common(6): print(f"\n### {n} elements"); print("\n".join("  " + s for s in ex[k][-22:]))

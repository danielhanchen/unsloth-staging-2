"""Group a heap snapshot's growth by closure/context source scope: heap_owner.py SNAP DIST"""
import json, sys, collections, re, glob
s = json.load(open(sys.argv[1])); m = s["snapshot"]["meta"]; f = m["node_fields"]; n = len(f); T = m["node_types"][0]; N = s["nodes"]; S = s["strings"]
ti, ni, ii, si, ec = (f.index(x) for x in ("type", "name", "id", "self_size", "edge_count")); E = s["edges"]; ef = m["edge_fields"]; en = len(ef); ET = m["edge_types"][0]
# plain Objects grouped by their property key set
offs = []; o = 0
for i in range(0, len(N), n): offs.append(o); o += N[i+ec] * en
shape = collections.Counter(); cnt = collections.Counter(); arr = collections.Counter(); arrn = collections.Counter()
for k, i in enumerate(range(0, len(N), n)):
    t = T[N[i+ti]]; nm = S[N[i+ni]]
    if t == "object" and nm in ("Object", "Set", "Map", "Array") or (t == "object" and nm.startswith("system / Context")) or t == "closure":
        ks = []
        for e in range(offs[k], offs[k] + N[i+ec]*en, en):
            et = ET[E[e]]
            if et in ("property", "context") : ks.append(S[E[e+1]])
        ks = tuple(x for x in ks if x not in ("__proto__", "map", "shared", "feedback_cell", "context", "code", "prototype"))
        key = (t, nm if len(nm) < 40 else nm[:40], ",".join(sorted(ks))[:110] if t != "closure" else "")
        shape[key] += N[i+si]; cnt[key] += 1
for k, v in shape.most_common(45): print(f"{v/2**20:7.2f} MB n={cnt[k]:7d} {k}")

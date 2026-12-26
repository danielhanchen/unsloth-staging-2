"""prof_top.py F.cpuprofile [N]: self time, time including callees, by function, in ms (without idle)"""
import collections, json, sys
p = json.load(open(sys.argv[1])); n = int(sys.argv[2]) if len(sys.argv) > 2 else 30; N = {x["id"]: x for x in p["nodes"]}; par = {c: x["id"] for x in p["nodes"] for c in x.get("children", [])}; own = collections.Counter()
for s, d in zip(p["samples"], p["timeDeltas"]): own[s] += d / 1000
name = lambda i: "{functionName} {0}:{lineNumber}".format(N[i]["callFrame"]["url"].split("/")[-1][:28], **N[i]["callFrame"]); f, tot = collections.Counter(), collections.Counter()
for i, t in own.items():
    f[name(i)] += t; seen, j = set(), i
    while j: k = name(j); seen.add(k); j = par.get(j)
    for k in seen: tot[k] += t
idle = f.get("(idle) :-1", 0); print(f"span {sum(own.values()):.0f} ms, busy {sum(own.values()) - idle:.0f} ms")
for title, c in (("SELF", f), ("WITH CALLEES", tot)): print(title); [print(f"{t:8.1f}  {k}") for k, t in c.most_common(n + 1) if not k.startswith("(idle)")]

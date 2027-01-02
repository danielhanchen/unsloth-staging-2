import json, sys
a, b = (json.load(open(p, encoding="utf-8")) for p in sys.argv[1:3]); same = 0
a, b = sorted(a), sorted(b)
a, b = ([x for x in l if x[1]] for l in (a, b))
assert [x[0] for x in a] == [x[0] for x in b]
for x, y in zip(a, b):
    if x[1:3] == y[1:3]: same += 1
    else: print("DIFF", x[0], x[1], y[1], "\n   ", json.dumps(x[2])[:500], "\n   ", json.dumps(y[2])[:500])
print(f"{same} of {len(a)} answers the same; statuses: { {s: sum(x[1] == s for x in a) for s in sorted({x[1] for x in a})} }")
for n, l in (("before", a), ("after", b)): t = [x[0] for x in l if x[-1] is True]; print(n, "torch in the server after", len(t), "of", len(l), "checks", t if len(t) < 9 else "")

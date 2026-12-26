"""Re-compare saved snapshots of chat_actions_parity.py with extra masks: rediff.py snaps.json [regex=repl ...]"""
import json, re, sys, difflib
d = json.load(open(sys.argv[1])); masks = [x.split("=>", 1) for x in sys.argv[2:]]; names = list(d); ref = names[0]; bad = 0
def m(l):
    for a, b in masks: l = re.sub(a, b, l)
    return l
for n in names[1:]:
    same = 0
    for k, v in d[ref].items():
        o = d[n].get(k, ["MISSING"]); x = [m(l) for l in v]; y = [m(l) for l in o]
        df = [l for l in difflib.unified_diff(x, y, lineterm="", n=0) if not l.startswith(("---", "+++", "@@"))]
        if not df and not v[0].startswith("FAILED"): same += 1; continue
        bad += 1; print(f"DIFF {ref} vs {n}: {k}: {len(df)} lines"); 
        for a, b in list(zip([l for l in df if l[0] == "-"], [l for l in df if l[0] == "+"]))[:2]:
            ta, tb = set(re.findall(r"\S+", a[1:])), set(re.findall(r"\S+", b[1:])); print("     -", sorted(ta - tb)[:6], "+", sorted(tb - ta)[:6])
        if v[0].startswith("FAILED") or o[0].startswith("FAILED"): print("    ", v[0][:150], "|", o[0][:150])
    print(f"{ref} vs {n}: {same}/{len(d[ref])} steps the same")
print("RESULT", "FAIL" if bad else "PASS", bad)

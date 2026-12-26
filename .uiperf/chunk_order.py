"""Is the order modules run in the one the source asks for (what the dev server does)? chunk_order.py graph.json NAME.modules.json..."""
import json, sys, os, collections
sys.path.insert(0, os.path.dirname(__file__)); G = json.load(open(sys.argv[1]))
def source(roots):
    done, out = set(), []
    for r in roots:
        if r in done: continue
        done.add(r); st = [(r, iter(G[r]["s"] or []))]
        while st:
            x, it = st[-1]
            for y in it:
                if y in G and y not in done: done.add(y); st.append((y, iter(G[y]["s"] or []))); break
            else: st.pop(); out.append(x)
    return out
def built(b, roots):
    done, out = set(), []
    for r in roots:
        if r in done: continue
        done.add(r); st = [(r, iter(b[r]["imports"]))]
        while st:
            x, it = st[-1]
            for y in it:
                if y in b and y not in done: done.add(y); st.append((y, iter(b[y]["imports"]))); break
            else: st.pop(); out.extend(m for m, size in b[x]["modules"] if size)
    return out
entry = [k for k, v in G.items() if v["e"]]; chat = [k for k in G if k.endswith("features/chat/chat-page.tsx")]; want = {m: i for i, m in enumerate(source(entry + chat))}; start = set(source(entry))
print("source order: start", len(start), "with chat", len(want))
def lis(seq):
    import bisect
    t = []
    for x in seq:
        i = bisect.bisect_left(t, x); t[i:i + 1] = [x]
    return len(t)
short = lambda m: m.split("/studio/frontend/")[-1].replace("node_modules/", "nm/")
for p in sys.argv[2:]:
    b = json.load(open(p)); e = [n for n, c in b.items() if c["entry"]]; c = [n for n, c in b.items() if c["dyn"] and any(m.endswith("features/chat/chat-page.tsx") for m, _ in c["modules"])]
    for label, roots in (("start", e), ("start+chat", e + c)):
        o = [m for m in built(b, roots) if m in want]; seq = [want[m] for m in o]; keep = lis(seq); extra = [m for m in built(b, roots) if m not in want]
        early = [m for m in built(b, e) if m in want and m not in start] if label == "start" else []
        print(f"{os.path.basename(p):22} {label:11} modules {len(o)}, out of source order {len(o) - keep}; run without being asked for {len(extra)}; chat modules already run at start {len(early)}", [short(m) for m in extra if 'icons' not in m][:40])

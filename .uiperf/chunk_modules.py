"""Do the same modules run at a start, and in the same order? chunk_modules.py BASE.modules.json OTHER.modules.json"""
import json, sys
def load(p): return json.load(open(p))
def order(b, roots):  # ES module evaluation: imports first, depth first, then the file itself
    done, out = set(), []
    def visit(n):
        st = [(n, iter(b[n]["imports"]))]; done.add(n)
        while st:
            x, it = st[-1]
            for y in it:
                if y in b and y not in done: done.add(y); st.append((y, iter(b[y]["imports"]))); break
            else: st.pop(); out.extend(m for m, size in b[x]["modules"] if size)
    for r in roots:
        if r not in done: visit(r)
    return out
short = lambda m: m.split("/studio/frontend/")[-1].replace("node_modules/", "nm/")
A, B = load(sys.argv[1]), load(sys.argv[2])
def roots(b): return [n for n, c in b.items() if c["entry"]], [n for n, c in b.items() if c["dyn"] and any(m.endswith("features/chat/chat-page.tsx") for m, _ in c["modules"])]
for label, pick in (("start", lambda r: r[0]), ("start then chat", lambda r: r[0] + r[1])):
    a, b = order(A, pick(roots(A))), order(B, pick(roots(B))); sa, sb = set(a), set(b); common = sa & sb
    print(f"{label}: modules {len(a)} -> {len(b)}; only before {len(sa - sb)}, only after {len(sb - sa)}", [short(m) for m in list(sb - sa)[:12]], [short(m) for m in list(sa - sb)[:6]])
    pa = {m: i for i, m in enumerate(x for x in a if x in common)}; seq = [pa[m] for m in b if m in common]; moved = sum(1 for i in range(1, len(seq)) if seq[i] < seq[i - 1]); print("   places where the order goes back:", moved, "same order:", seq == sorted(seq))

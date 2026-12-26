"""What each lazy page or feature loads on top of a start, per build made with --manifest. chunk_pages.py BASE OTHER..."""
import json, os, sys, functools, gzip, statistics
def load(d):
    m = json.load(open(d + "/.vite/manifest.json"))
    @functools.lru_cache(None)
    def gz(f): return len(gzip.compress(open(f"{d}/{f}", "rb").read(), 6))
    def closure(k):
        seen, st = set(), [k]
        while st:
            x = st.pop()
            if x in seen: continue
            seen.add(x); st += m[x].get("imports", [])
        return seen
    start = closure("index.html"); out = {}
    for k, v in m.items():
        if v.get("isDynamicEntry"): c = closure(k) - start; out[v.get("src") or k] = (len(c), sum(gz(m[x]["file"]) for x in c), len(closure(k)))
    return out, (len(start), sum(gz(m[x]["file"]) for x in start))
ds = sys.argv[1:]; res = [load(d) for d in ds]
print("start", [r[1] for r in res]); keys = set(res[0][0]) & set.intersection(*(set(r[0]) for r in res)); print("lazy parts", [len(r[0]) for r in res], "only in base", sorted(set(res[0][0]) - keys)[:12])
base = res[0]
for d, (r, s) in zip(ds, res): 
    diff = sorted(((r[k][1] + s[1]) - (base[0][k][1] + base[1][1]), k) for k in keys); print(os.path.basename(d), "pages heavier with the start included:", sum(x > 2000 for x, _ in diff), "lighter:", sum(x < -2000 for x, _ in diff), "worst", [(x // 1000, k.split("/")[-1]) for x, k in diff[-6:]], "median files per part", statistics.median(r[k][0] for k in keys), "max", max(r[k][0] for k in keys))
pages = [k for k in keys if k.startswith("src/features/") and ("page" in k.split("/")[-1])]
print(f"{'page (kB gzip on top of start / files)':62}" + "".join(f"{os.path.basename(d):>20}" for d in ds))
for k in sorted(pages, key=lambda k: -base[0][k][1]): print(f"{k[-60:]:62}" + "".join(f"{r[k][1] // 1000:>12} / {r[k][0]:<5}" for r, _ in res))

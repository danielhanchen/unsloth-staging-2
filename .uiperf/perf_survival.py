"""For each UI speed commit: how many of the lines it added to studio/frontend/src, src-tauri/src and tests/studio are still on main (git blame), and which commit removed most of the rest."""
import collections, os, re, subprocess, sys
from concurrent.futures import ThreadPoolExecutor
R = os.environ["WORKSPACE"] + "/unsloth"; ROOTS = ("studio/frontend/src/", "studio/src-tauri/src/", "studio/frontend/vite", "studio/backend/")
g = lambda *a: subprocess.run(["git", "-C", R, *a], capture_output=True, text=True, errors="replace").stdout
rows = [l.rstrip("\n").split("|", 3) for l in open(os.environ["WORKSPACE"] + "/temp/notes/perf_commits.txt")]; added = {}
for sha, *_ in rows:
    for l in g("show", "--numstat", "--format=", "-M", sha).splitlines():
        n, _, f = l.split("\t", 2)
        if n.isdigit() and f.startswith(ROOTS) and "/i18n/" not in f and "test" not in f and not f.endswith((".json", ".svg")): added.setdefault(sha, {})[f] = int(n)
files = sorted({f for d in added.values() for f in d}); alive = collections.Counter()
def blame(f): return collections.Counter(re.findall(r"^\^?([0-9a-f]{9})", g("blame", "-w", "-M", "--abbrev=9", "origin/main", "--", f), re.M))
with ThreadPoolExecutor(12) as ex:
    for f, c in zip(files, ex.map(blame, files)):
        for s, n in c.items(): alive[s] += n
for sha, date, who, title in rows:
    t = sum(added.get(sha, {}).values()); k = alive.get(sha[:9], 0)
    if t: print(f"{sha}|{date}|{min(100, round(100*k/t)):3}%|{k}/{t}|{title[:110]}")

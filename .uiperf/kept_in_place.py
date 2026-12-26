"""Share of each merged PR's added lines (over 12 characters, no translations, no tests) still in the same file on origin/main. kept_in_place.py PR [PR ...]"""
import collections, os, subprocess, sys
R = os.environ["WORKSPACE"] + "/unsloth"; g = lambda *a: subprocess.run(["git", "-C", R, *a], capture_output=True, text=True, errors="replace").stdout
log = dict()
for l in g("log", "--first-parent", "--format=%H|%ad|%s", "--date=short", "-n", "30000", "origin/main").splitlines():
    h, d, s = l.split("|", 2)
    if s.endswith(")") and "(#" in s: log.setdefault(s.rsplit("(#", 1)[1][:-1], (h, d, s.rsplit(" (#", 1)[0]))
now = {}
for n in sys.argv[1:]:
    if n not in log: print(f"| ? | #{n} | not on main under this number |"); continue
    h, d, s = log[n]; f = None; tot = kept = 0; gone = collections.Counter()
    for l in g("show", "--format=", "-U0", "-M", h).splitlines():
        if l.startswith("+++ "): f = l[6:] if l[4:6] == "b/" else None
        elif l.startswith("+") and f and "/i18n/" not in f and "test" not in f and f.endswith((".ts", ".tsx", ".css", ".rs", ".py", ".js", ".html", ".yml")) and len(l[1:].strip()) > 12:
            if f not in now: now[f] = collections.Counter(x.strip() for x in g("show", f"origin/main:{f}").splitlines())
            tot += 1; k = now[f][l[1:].strip()] > 0; kept += k; gone[f] += not k
    print(f"| {d} | #{n} | {100*kept//max(tot,1)}% of {tot} | {s[:95]} |" + (f" most changed: {gone.most_common(1)[0][0].split('/')[-1]}" if tot and kept/tot < .8 else ""), flush=True)

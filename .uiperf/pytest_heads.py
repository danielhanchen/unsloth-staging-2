"""Failing pytest names of staging runs, from the ____ test ____ headers. pytest_heads.py REPO BASEPR:RUN PR:RUN ...  prints what each has that the first one has not."""
import json, re, subprocess, sys
repo = sys.argv[1]; gh = lambda p: subprocess.run(["gh", "api", p], capture_output=True, text=True).stdout; S = {}
for x in sys.argv[2:]:
    if "@" in x: x, repo = x.split("@")
    pr, run = x.split(":"); s = set()
    for j in json.loads(gh(f"repos/{repo}/actions/runs/{run}/jobs?per_page=100"))["jobs"]:
        if j["conclusion"] != "failure": continue
        t = gh(f"repos/{repo}/actions/jobs/{j['id']}/logs"); h = re.findall(r"^\S+Z (?:\x1b\[[\d;]*m)*_{3,} (?:ERROR at \w+ of )?(.+?) _{3,}", t, re.M); n = re.search(r"(\d+) failed", t); print(pr, j["name"], "headers", len(h), "failed", n and n[1]); s |= set(h)
    S[pr] = s
b = next(iter(S))
for k, v in S.items(): print(k, len(v), "" if k == b else f"not in {b}: {sorted(v - S[b])}   gone: {len(S[b] - v)}")

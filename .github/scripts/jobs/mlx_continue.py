"""Base against head: replies cut and continued through the chat route, on real models (continue_probe.py)."""

import argparse, collections, json, os, subprocess, sys, tempfile
from pathlib import Path

ap = argparse.ArgumentParser()
ap.add_argument("--base")
ap.add_argument("--repos", required = True)
ap.add_argument("--asks", default = "8")
ap.add_argument("--base-backend", default = os.environ.get("STUDIO_BASE_BACKEND"))
ap.add_argument("--head-backend", default = os.environ.get("STUDIO_HEAD_BACKEND"))
ap.add_argument("--out")
a = ap.parse_args()
here, tmp = Path(__file__).resolve().parent, Path(tempfile.mkdtemp(prefix = "cont_"))
head = Path(
    a.head_backend or Path(os.environ.get("GITHUB_WORKSPACE", ".")).resolve() / "studio/backend"
)
if a.base_backend:
    base = Path(a.base_backend)
else:
    src = tmp / "base"
    src.mkdir()
    for c in (
        ["init", "-q"],
        ["fetch", "-q", "--depth", "1", "https://github.com/unslothai/unsloth", a.base],
        ["checkout", "-q", "FETCH_HEAD"],
    ):
        subprocess.run(["git", "-C", str(src), *c], check = True)
    base = src / "studio/backend"
res, bad = {}, []
for repo in a.repos.split(","):
    for arm, tree in (("base", base), ("head", head)):
        out = tmp / f"{arm}.json"
        out.unlink(missing_ok = True)
        env = dict(
            os.environ,
            STUDIO_BACKEND = str(tree),
            PYTHONUNBUFFERED = "1",
            UNSLOTH_STUDIO_HOME = str(tmp / f"home_{arm}"),
        )
        p = subprocess.run(
            [sys.executable, str(here / "continue_probe.py"), str(out), repo, "--asks", a.asks],
            env = env,
            stdout = subprocess.PIPE,
            stderr = subprocess.STDOUT,
            text = True,
            cwd = str(tmp),
        )
        want = (
            ("TREE", "LOAD", "HTTP", "SSE", "DONE", "Traceback")
            if arm == "base"
            else ("TREE", "LOAD", "HTTP", "SSE", "DONE", "Traceback", "ROW")
        )
        print(f"##### {arm} {repo} rc={p.returncode}", flush = True)
        print("\n".join(x[:420] for x in p.stdout.splitlines() if x.startswith(want)), flush = True)
        if not out.is_file():
            print(p.stdout[-5000:], flush = True)
            bad.append((arm, repo))
            continue
        res[arm, repo] = json.loads(out.read_text())
print(
    "\n| model | cut | n | begins with space or line break: base | head | glued: base | head |\n|---|---|---|---|---|---|---|"
)
for repo in a.repos.split(","):
    b, h = res.get(("base", repo)), res.get(("head", repo))
    if not (b and h):
        continue
    kinds = list(dict.fromkeys(r["kind"] for r in b["rows"] + h["rows"]))
    for k in kinds:
        x, y = [[r for r in s["rows"] if r["kind"] == k] for s in (b, h)]
        print(
            f"| {repo} | {k} | {len(x)}/{len(y)} | {sum(r['kept'] for r in x)} | {sum(r['kept'] for r in y)} | {sum(r['glued'] for r in x)} | {sum(r['glued'] for r in y)} |"
        )
        if k.startswith(("space", "line break", "thought")) and (
            not y or sum(r["kept"] for r in y) < sum(r["was"][:1].isspace() for r in y)
        ):
            print("LOST", [(r["before"], r["now"]) for r in y if not r["kept"]])
    same = sum(i == j for i, j in zip(b["own"], h["own"]))
    print(f"OWN {repo}: {same} of {len(b['own'])} replies of their own equal, base and head")
    if same != len(b["own"]) or len(b["own"]) != len(h["own"]):
        bad.append(("own reply differs", repo))
        print("DIFF", next((str(p)[:900] for p in zip(b["own"], h["own"]) if p[0] != p[1]), ""))
Path((a.out or os.environ.get("CONT_OUT") or tmp / "all.json")).write_text(
    json.dumps({f"{k[0]} {k[1]}": v for k, v in res.items()}, ensure_ascii = False)
)
print("RESULT", "FAIL " + str(bad) if bad else "OK", flush = True)
sys.exit(bool(bad))

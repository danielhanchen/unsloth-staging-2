#!/usr/bin/env python3
"""Bisect the commit that made a tiny FLUX.1 LoRA render deterministic on CPU (r1 == r2) on origin/main
(01d166c63c, 2026-11-16, renders r1 != r2; main renders r1 == r2). Uses diffusion_mini's lora cell only."""

import json
import sys
from pathlib import Path

# dmini/ for `import replay`, then the harness root ahead of it and of any $WORKSPACE/studio_regress without dmini/
sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
import replay as R
from studio_regress import diffusion_mini as DM

OUT = R.WS / "temp" / "dmini" / "bisect_nondet"
PY = str(DM.DEFAULT_PY)


def det(sha):
    t = R.tree(sha)
    o = OUT / sha[:10]
    if not (o / "results.json").exists():
        DM.run_side(str(t), o, python = PY, tier = "cpu", families = "flux.1", jobs = 1, only_cells = "lora")
    d = json.loads((o / "results.json").read_text())
    rr = {r["tag"]: r for r in d["families"][0]["cells"][0]["renders"]}
    ok = rr["r1"].get("sha") == rr["r2"].get("sha")
    print(f"[bisect] {sha[:10]} deterministic={ok}", flush = True)
    return ok


BAD = sys.argv[1] if len(sys.argv) > 1 else "01d166c63c"
GOOD = sys.argv[2] if len(sys.argv) > 2 else "origin/main"
commits = R.git("rev-list", "--reverse", f"{BAD}..{GOOD}", "--", "studio/backend").split()
lo, hi = 0, len(commits) - 1  # commits[hi] is deterministic
assert not det(BAD) and det(commits[hi])
while lo < hi:
    mid = (lo + hi) // 2
    if det(commits[mid]):
        hi = mid
    else:
        lo = mid + 1
print(f"[bisect] first deterministic commit: {commits[lo]}")
print(R.git("log", "-1", "--format=%h %cd %s", "--date=short", commits[lo]))

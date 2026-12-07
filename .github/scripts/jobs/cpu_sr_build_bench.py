"""G842: cold build time of unsloth_zoo's native CPU stochastic rounding step, base vs head zoo refs, interleaved with
A/A arms on one runner. Each build runs in its own subprocess into a fresh directory (cold extension cache).
Usage: cpu_sr_build_bench.py --arms main=main,head=BRANCH,main2=main,head2=BRANCH --repeats 3"""

import argparse, json, os, subprocess, sys, tempfile, time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from cpu_matrix import zoo_checkout  # noqa: E402

CHILD = r"""
import os, sys, time, json, resource, subprocess, tempfile
os.environ.setdefault("UNSLOTH_IS_PRESENT", "1")
import torch
from unsloth_zoo.cpu import stochastic_rounding_native as n
orig = subprocess.run
rows = []
def run(cmd, **k):
    r0 = resource.getrusage(resource.RUSAGE_CHILDREN) if hasattr(resource, "getrusage") else None
    t0 = time.perf_counter(); p = orig(cmd, **k); w = time.perf_counter() - t0
    r1 = resource.getrusage(resource.RUSAGE_CHILDREN) if r0 else None
    cpu = (r1.ru_utime - r0.ru_utime + r1.ru_stime - r0.ru_stime) if r0 else None
    flags = [a for a in (cmd if isinstance(cmd, list) else [str(cmd)]) if str(a).startswith(("-std", "/std", "-march", "-mcpu", "/arch"))]
    rows.append({"flags": flags, "rc": p.returncode, "wall_s": round(w, 2), "cpu_s": None if cpu is None else round(cpu, 2)})
    return p
n.subprocess.run = run
d = tempfile.mkdtemp()
t0 = time.perf_counter(); err = None
try:
    n._build(os.path.join(d, "sr.so" if os.name != "nt" else "sr.pyd"))
except Exception as e:
    err = repr(e)[:300]
print("RESULT " + json.dumps({"file": n.__file__, "torch": torch.__version__, "wall_s": round(time.perf_counter() - t0, 2),
                              "compiles": rows, "error": err}))
"""


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--arms", required = True)
    p.add_argument("--repeats", type = int, default = 3)
    p.add_argument("--out", default = "cpu_sr_build_bench.json")
    p.add_argument("--tiny", action = "store_true", help = "ignored (staging passes it to every job)")
    a = p.parse_args()
    if os.name == "nt":
        print(
            "note: Windows builds use the MSVC command list (unchanged by the C++ standard order)"
        )
    arms = [kv.split("=", 1) for kv in a.arms.split(",")]
    dirs = {ref: zoo_checkout(ref) for _, ref in arms}
    res = {"arms": dict(arms), "shas": {r: s for r, (_, s) in dirs.items()}, "cells": []}
    for rep in range(a.repeats):
        for name, ref in arms:
            env = dict(
                os.environ,
                PYTHONPATH = dirs[ref][0] + os.pathsep + os.environ.get("PYTHONPATH", ""),
                OMP_NUM_THREADS = "1",
            )
            env.pop("UNSLOTH_IS_PRESENT", None)
            t0 = time.perf_counter()
            pr = subprocess.run(
                [sys.executable, "-c", CHILD], env = env, capture_output = True, text = True, timeout = 1800
            )
            line = next((l for l in pr.stdout.splitlines() if l.startswith("RESULT ")), None)
            cell = json.loads(line[7:]) if line else {"error": (pr.stdout + pr.stderr)[-1500:]}
            cell.update(arm = name, ref = ref, rep = rep, proc_wall_s = round(time.perf_counter() - t0, 2))
            res["cells"].append(cell)
            c = cell.get("compiles") or []
            print(
                f"[{name}#{rep}] build wall={cell.get('wall_s')} s compiles={len(c)} "
                f"cpu={sum((x.get('cpu_s') or 0) for x in c):.2f} s ok_flags={[x['flags'] for x in c if x['rc'] == 0]} "
                f"err={cell.get('error')}",
                flush = True,
            )
    for name, _ in arms:
        w = sorted(
            x["wall_s"] for x in res["cells"] if x["arm"] == name and x.get("wall_s") is not None
        )
        if w:
            print(
                f"SUMMARY {name}: median build wall {w[len(w) // 2]} s (min {w[0]}, max {w[-1]}, n={len(w)})"
            )
    with open(a.out, "w") as fh:
        json.dump(res, fh, indent = 1)
    return 0


if __name__ == "__main__":
    sys.exit(main())

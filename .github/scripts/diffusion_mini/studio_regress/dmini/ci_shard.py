#!/usr/bin/env python3
"""diffusion_mini CPU tier as sharded CI jobs: plan the shards, run one shard (both sides + compare), aggregate.

    python studio_regress/dmini/ci_shard.py plan [--target-s 330] [--max-shards 8]       # -> JSON on stdout
    python studio_regress/dmini/ci_shard.py run --families a,b --base TREE --head TREE --out DIR --python PY
    python studio_regress/dmini/ci_shard.py aggregate --dir ARTIFACTS --plan PLAN.json   # exit 0 / 1 / 2

``plan`` puts every CPU-tier family whose configs are vendored in this copy (dmini/configs/manifest.json) into shards
balanced on COST_S (seconds per side, measured), and lists the rest as UNTESTED with the reason (gated or a licence
that this copy does not redistribute). ``run`` is ``diffusion_mini.py ab`` for its families; it writes
``shard_verdict.json`` and exits 0 PASS / 1 FAIL / 2 VOID. ``aggregate`` checks that every planned family came back
from exactly one shard and prints the merged verdict; a missing shard is VOID.

Verdict semantics are dmini_gate.py's: FAIL on any blocking flag, VOID (never a pass) when a side did not complete or a
family was never compared, UNTESTED lines for cells that failed on both sides. CI-only difference: two timing-only
flags of the ``b2b`` cells are ADVISORY on shared runners (a busy neighbour stretches a wait or moves a GC into a
request on either tree): FIRST_WAIT, and IN_REQUEST when the event is a full GC (not deferred CUTLASS units).
``DMINI_CI_TIMING_BLOCKING=1`` makes them blocking again. race_req (GPU tier only) stays advisory as in the gate.
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
SR = HERE.parent
SUITE = SR / "diffusion_mini.py"
if str(SR.parent) not in sys.path:
    sys.path.insert(0, str(SR.parent))

# Seconds per side per family, CPU tier, 4 threads (this repo's 192-core host, 2026-12-05 run of #21855's base).
# Only the balance matters; a family missing here costs DEFAULT_COST_S.
COST_S = {"qwen-image-edit": 325, "flux.1-kontext": 295, "minimax-h3": 133, "qwen-image-2.1": 120,
          "flux.2-klein": 116, "ideogram-4": 111, "hunyuanvideo-1.5": 98, "hidream-i1": 81, "wan2.1-t2v-1.3b": 81,
          "krea-2": 77, "wan2.2-ti2v-5b": 73, "ltx-2": 64, "wan2.2-t2v-a14b": 63, "qwen-image": 63,
          "cosmos3-nano": 62, "chroma": 61, "moss-image": 57, "sdxl": 56, "flux.3-klein-base": 55, "flux.3-klein": 52,
          "lumina-2": 51, "z-image": 50, "flux.1": 47, "hunyuanimage-2.1": 46, "minimax-h3-image": 45}
DEFAULT_COST_S = 100
ADVISORY_CELLS = ("race_req",)
TIMING_BLOCKING = os.environ.get("DMINI_CI_TIMING_BLOCKING", "0") == "1"


def log(*a):
    print("[dmini_ci]", *a, flush = True)


def advisory_reason(f: dict) -> str:
    """Why a blocking-class flag is reported as ADVISORY in CI ('' = it blocks)."""
    if f["cell"] in ADVISORY_CELLS:
        return "race_req is advisory until validated on a GPU"
    if TIMING_BLOCKING:
        return ""
    if f["flag"] == "FIRST_WAIT":
        return "timing-only on a shared CI runner"
    if f["flag"] == "IN_REQUEST" and str(f.get("detail", "")).startswith("gc ("):
        return "full GC inside a request: timing-only on a shared CI runner"
    return ""


def plan(target_s: int, max_shards: int) -> dict:
    from studio_regress.dmini import configs as VC
    from studio_regress.dmini import families  # noqa: F401
    from studio_regress.dmini.tiny import FAMILIES
    m = VC.manifest()["repos"]
    run, untested = [], []
    for n, f in FAMILIES.items():
        if f.needs_gpu or f.tier == "gpu":
            continue
        missing = [r for r in (f.repo, *f.extra_repos) if not VC.has(r)]
        if missing:
            why = ", ".join(f"{r} ({(m.get(r) or {}).get('class', 'not vendored')}: "
                            f"{(m.get(r) or {}).get('licence', '?')})" for r in missing)
            untested.append({"family": n, "why": f"configs not in this copy: {why}"})
        else:
            run.append(n)
    cost = {n: COST_S.get(n, DEFAULT_COST_S) for n in run}
    total = sum(cost.values())
    k = max(1, min(max_shards, len(run), -(-total // max(1, target_s))))
    bins = [{"families": [], "cost_s": 0} for _ in range(k)]
    for n in sorted(run, key = lambda x: -cost[x]):   # longest first, into the lightest shard
        b = min(bins, key = lambda b: b["cost_s"])
        b["families"].append(n)
        b["cost_s"] += cost[n]
    shards = [{"shard": i, "families": ",".join(sorted(b["families"])), "cost_s": b["cost_s"]}
              for i, b in enumerate(bins) if b["families"]]
    return {"shards": shards, "families": sorted(run), "untested": untested, "total_cost_s": total}


def classify(out: Path, rc: int, t0: float) -> dict:
    """dmini_gate.py's verdict for one ab run (plus the CI advisory list)."""
    from studio_regress.diffusion_mini import BLOCKING
    vpath = out / "verdict.json"
    res = {"verdict": "VOID", "rc": rc, "blocking": [], "advisory": [], "untested": [], "void": [], "note": ""}
    if rc not in (0, 1, 2) or not vpath.exists() or vpath.stat().st_mtime < t0:
        res["note"] = f"diffusion_mini ab exit {rc} without a fresh verdict.json: a side did not complete"
        return res
    v = json.loads(vpath.read_text())
    flags = v.get("flags") or []
    by_fam: dict = {}
    for f in flags:
        if f["flag"] in ("ERROR_BOTH", "VOID_BUILD"):
            by_fam.setdefault(f["family"], []).append(f)
            res["untested"].append(f"{f['family']}/{f['cell']} ({f['flag']}): {f['detail'][:240]}")
    cells = {}
    try:
        doc = json.loads((out / "after" / "results.json").read_text())
        cells = {fr["family"]: len(fr.get("cells") or []) for fr in doc.get("families") or []}
    except Exception:  # noqa: BLE001
        pass
    res["void"] = sorted(fam for fam, fs in by_fam.items()
                         if any(f["flag"] == "VOID_BUILD" for f in fs) or len(fs) >= max(1, cells.get(fam, 0)))
    for f in flags:
        if f["flag"] not in BLOCKING:
            continue
        why = advisory_reason(f)
        item = {"family": f["family"], "cell": f["cell"], "flag": f["flag"], "detail": f["detail"][:400]}
        (res["advisory"] if why else res["blocking"]).append({**item, "why": why} if why else item)
    res["note"] = v.get("note") or ""
    res["counts"] = v.get("counts") or {}
    if res["blocking"]:
        res["verdict"] = "FAIL"
    elif res["void"] or v.get("verdict") == "VOID":
        res["verdict"] = "VOID"
    else:
        res["verdict"] = "PASS"
    return res


def run(a) -> int:
    t0 = time.time()
    out = Path(a.out).resolve()
    out.mkdir(parents = True, exist_ok = True)
    fams = [x for x in a.families.split(",") if x]
    jobs = a.jobs or max(1, min(2, len(fams)))
    threads = a.threads or max(1, (os.cpu_count() or 4) // jobs)
    env = {**os.environ, "OMP_NUM_THREADS": str(threads), "MKL_NUM_THREADS": str(threads), "CUDA_VISIBLE_DEVICES": "",
           "HF_HUB_OFFLINE": "1"}
    env.pop("HF_TOKEN", None)
    cmd = [sys.executable, str(SUITE), "ab", "--base", a.base, "--head", a.head, "--out", str(out), "--tier", "cpu",
           "--families", ",".join(fams), "--jobs", str(jobs), "--threads", str(threads), "--python", a.python]
    log(" ".join(cmd))
    rc = subprocess.run(cmd, env = env).returncode
    res = classify(out, rc, t0)
    res.update(families = fams, wall_s = round(time.time() - t0, 1), jobs = jobs, threads = threads,
               shard = a.shard)
    (out / "shard_verdict.json").write_text(json.dumps(res, indent = 1))
    report(res, f"shard {a.shard}")
    return {"PASS": 0, "FAIL": 1}.get(res["verdict"], 2)


def report(res: dict, what: str) -> None:
    for line in res.get("untested") or []:
        print(f"UNTESTED {line}")
    for f in res.get("advisory") or []:
        print(f"ADVISORY ({f['why']}): {f['family']}/{f['cell']} {f['flag']}: {f['detail'][:300]}")
    for f in res.get("blocking") or []:
        print(f"BLOCKING {f['family']}/{f['cell']} {f['flag']}: {f['detail'][:300]}")
    extra = f"; VOID families (never compared): {', '.join(res['void'])}" if res.get("void") else ""
    print(f"{res['verdict']}: {what}: {res.get('note', '')}{extra} ({res.get('wall_s', 0) / 60:.1f} min)")


def aggregate(a) -> int:
    pl = json.loads(Path(a.plan).read_text())
    want = {n for s in pl["shards"] for n in s["families"].split(",")}
    got, shards = {}, []
    for p in sorted(Path(a.dir).rglob("shard_verdict.json")):
        r = json.loads(p.read_text())
        shards.append(r)
        for n in r.get("families") or []:
            got[n] = got.get(n, 0) + 1
    missing = sorted(want - set(got))
    dup = sorted(n for n, c in got.items() if c > 1)
    blocking = [f for r in shards for f in r.get("blocking") or []]
    advisory = [f for r in shards for f in r.get("advisory") or []]
    untested = [x for r in shards for x in r.get("untested") or []]
    void = sorted({x for r in shards for x in r.get("void") or []})
    void_shards = [r for r in shards if r["verdict"] == "VOID"]
    if blocking:
        verdict = "FAIL"
    elif missing or void or void_shards or not shards:
        verdict = "VOID"
    else:
        verdict = "PASS"
    lines = [f"## diffusion_mini CPU tier: {verdict}", ""]
    lines.append(f"Base (merge base) `{a.base_sha[:12]}`, head `{a.head_sha[:12]}`; {len(shards)} shard(s), "
                 f"{len(got)} famil{'y' if len(got) == 1 else 'ies'} compared.")
    lines.append("")
    lines.append("| shard | families | verdict | wall | notes |")
    lines.append("|---|---|---|---|---|")
    for r in sorted(shards, key = lambda r: str(r.get("shard"))):
        lines.append(f"| {r.get('shard')} | {', '.join(r.get('families') or [])} | {r['verdict']} | "
                     f"{(r.get('wall_s') or 0) / 60:.1f} min | {str(r.get('note', '')).replace('|', '/')[:200]} |")
    if blocking:
        lines += ["", "### Blocking flags (merge blockers)", "", "| family | cell | flag | detail |", "|---|---|---|---|"]
        lines += [f"| {f['family']} | {f['cell']} | {f['flag']} | {f['detail'].replace('|', '/')[:300]} |"
                  for f in blocking]
    if advisory:
        lines += ["", "### Advisory (reported, not blocking)", ""]
        lines += [f"- {f['family']}/{f['cell']} {f['flag']} ({f['why']}): {f['detail'][:300]}" for f in advisory]
    if missing or void or void_shards:
        lines += ["", "### VOID (never a pass)", ""]
        lines += [f"- shard result missing for: {', '.join(missing)}"] if missing else []
        lines += [f"- families never compared: {', '.join(void)}"] if void else []
        lines += [f"- shard {r.get('shard')}: {r.get('note')}" for r in void_shards]
    if dup:
        lines += ["", f"Families reported by more than one shard: {', '.join(dup)}"]
    lines += ["", "### UNTESTED", ""]
    lines += [f"- {u['family']}: {u['why']}" for u in pl.get("untested") or []]
    lines += [f"- {u} (failed on both sides)" for u in untested]
    if not (pl.get("untested") or untested):
        lines.append("- none")
    lines += ["", "Not covered by this CPU tier: CUDA graphs, compile on GPU, int8 / fp8, VRAM, offload and the batch "
                  "race on a GPU (the GPU tier of the suite)."]
    text = "\n".join(lines) + "\n"
    print(text)
    if os.environ.get("GITHUB_STEP_SUMMARY"):
        with open(os.environ["GITHUB_STEP_SUMMARY"], "a") as fh:
            fh.write(text)
    if a.out:
        Path(a.out).write_text(json.dumps({"verdict": verdict, "blocking": blocking, "advisory": advisory,
                                           "untested": pl.get("untested"), "untested_cells": untested,
                                           "missing": missing, "void": void}, indent = 1))
    return {"PASS": 0, "FAIL": 1}.get(verdict, 2)


def main(argv = None) -> int:
    p = argparse.ArgumentParser(description = __doc__.split("\n")[0])
    sub = p.add_subparsers(dest = "cmd", required = True)
    pp = sub.add_parser("plan")
    pp.add_argument("--target-s", type = int, default = 330, help = "suite seconds per side per shard (COST_S scale)")
    pp.add_argument("--max-shards", type = int, default = 8)
    pr = sub.add_parser("run")
    pr.add_argument("--families", required = True)
    pr.add_argument("--base", required = True)
    pr.add_argument("--head", required = True)
    pr.add_argument("--out", required = True)
    pr.add_argument("--python", default = sys.executable)
    pr.add_argument("--jobs", type = int, default = 0)
    pr.add_argument("--threads", type = int, default = 0)
    pr.add_argument("--shard", default = "")
    pa = sub.add_parser("aggregate")
    pa.add_argument("--dir", required = True)
    pa.add_argument("--plan", required = True)
    pa.add_argument("--base-sha", default = "")
    pa.add_argument("--head-sha", default = "")
    pa.add_argument("--out", default = "")
    a = p.parse_args(argv)
    if a.cmd == "plan":
        print(json.dumps(plan(a.target_s, a.max_shards)))
        return 0
    if a.cmd == "run":
        return run(a)
    return aggregate(a)


if __name__ == "__main__":
    sys.exit(main())

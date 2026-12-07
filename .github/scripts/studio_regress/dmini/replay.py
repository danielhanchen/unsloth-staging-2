#!/usr/bin/env python3
"""Replay historical Studio diffusion regressions through diffusion_mini: run the suite at the commit BEFORE a fix
(bad) and AT the fix (good), then compare both ways. The suite earns its keep when good -> bad is FAIL_HEAD with
the flag that names the regression, and bad -> good is not FAIL_HEAD.

    python scripts/dmini_replay.py list
    python scripts/dmini_replay.py run --ids R25,R61 [--tier gpu] [--out outputs/regression_history/replays]
    python scripts/dmini_replay.py compare --ids R25          # re-diff finished sides

Trees come from `git archive <sha> studio/` of $WORKSPACE/unsloth (read only: no checkout, no worktree), cached
under temp/dmini_rp/<sha>. GPU replays: wrap `run` in `gpu_queue.py run --local-check` (correctness counters only:
recompiles, captures, engagement, bytes; never timing on a B200).
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import tarfile
import io
from pathlib import Path

WS = Path(
    os.environ.get("WORKSPACE")
    or next(p for p in Path(__file__).resolve().parents if (p / "studio_regress").is_dir())
)
# The harness root first (a $WORKSPACE/studio_regress without dmini/ must not shadow it), the workspace after it.
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
if str(WS) not in sys.path:
    sys.path.append(str(WS))
REPO = WS / "unsloth"
TREES = WS / "temp" / "dmini_rp"
OUT = WS / "outputs" / "regression_history" / "replays"

# id: history row (outputs/regression_history/REGRESSIONS.md), fix PR, bad = fix's parent, good = fix, families, cells,
# tier, the flag(s) the suite must raise on good -> bad.
REPLAYS = {
    "R25": dict(
        pr = 17310,
        good = "e1e9a7cb2f",
        families = "flux.1",
        cells = "default,off",
        tier = "gpu",
        expect = ("ERROR", "RECOMPILE", "WARM_COMPILE"),
        what = "FLUX.1 fused AdaLN census inside compiled blocks: recompile per call, recompile limit on render 1",
    ),
    "R61": dict(
        pr = 20317,
        good = "9338a1069f",
        families = "qwen-image-2.1",
        cells = "int8,default",
        tier = "gpu",
        expect = ("RECOMPILE",),
        what = "Qwen-Image-2.1 int8: a new prompt length re-races CUTLASS and re-records CUDA graphs",
    ),
    "R52": dict(
        pr = 19270,
        good = "92194f2756",
        families = "wan2.2-ti2v-5b",
        cells = "default",
        tier = "gpu",
        expect = ("LEVER_CHANGED", "LEVER_LOST", "OUTPUT"),
        what = "Wan2.2 TI2V-5B Auto picked INT8 weights where bf16 stays resident (accuracy)",
    ),
    "R74": dict(
        pr = 20716,
        good = "07bdfe004e",
        families = "ltx-2",
        cells = "default",
        tier = "gpu",
        expect = ("RECOMPILE", "LEVER_LOST"),
        what = "LTX-2 block at the recompile limit dropped the whole DiT to eager",
    ),
    "R37": dict(
        pr = 18245,
        good = "cf0d15313f",
        families = "flux.3-klein-base",
        cells = "default",
        tier = "gpu",
        expect = ("LEVER_LOST",),
        what = "FLUX.3 Klein base: cfg_batch_decline refused a compiled + graphed denoiser, CFG pair not batched",
    ),
    "R23": dict(
        pr = 17106,
        good = "9d8cd39e8e",
        families = "flux.2-klein,qwen-image-2.1,z-image",
        cells = "int8",
        tier = "gpu",
        expect = ("LEVER_LOST", "OUTPUT"),
        what = "int8 GEMV: a grouped layer poisoned the per-device config and demoted per-row Linears",
    ),
    "RZ": dict(
        pr = 18134,
        good = "90a1c4797a",
        families = "flux.1,z-image",
        cells = "default,lora",
        tier = "gpu",
        expect = ("ZERO_LORA", "OUTPUT"),
        what = "a baked LoRA at weight 0 did not match no LoRA under compile; Z-Image lost fused QKV",
    ),
    "RF": dict(
        pr = 19648,
        good = "94d83efd76",
        families = "flux.1,z-image",
        cells = "bf16,lora_off",
        tier = "gpu",
        expect = ("OUTPUT", "LEVER_CHANGED"),
        what = "speed mode Off still folded an unchanged LoRA set into the weights (not bit-exact)",
    ),
    "R48": dict(
        pr = 18762,
        good = "6567e3d227",
        families = "flux.1,qwen-image-edit,z-image",
        cells = "lowvram,balanced",
        tier = "gpu",
        expect = ("ERROR", "LEVER_LOST", "OUTPUT"),
        what = "AdaLN precompute: a fallback restore left the module outside the offload group (mat1 cuda vs cpu)",
    ),
    "R14": dict(
        pr = 14682,
        good = "c5196093f4",
        families = "qwen-image-2.1",
        cells = "default",
        tier = "gpu",
        expect = ("GRAPH_MISS", "RECOMPILE"),
        what = "Qwen-Image-2.1 true CFG: the negative branch's CUDA graph was not recorded on the first render",
    ),
    "R04": dict(
        pr = 14692,
        good = "38a3a34d39",
        families = "flux.1,z-image",
        cells = "lora",
        tier = "gpu",
        expect = ("RECOMPILE",),
        what = "changing a baked LoRA's weight recompiled the denoiser and reset every CUDA graph",
    ),
    "R79": dict(
        pr = 18983,
        good = "2f9b73db8c",
        families = "flux.1,z-image",
        cells = "default,lora",
        tier = "cpu",
        expect = ("NONDET", "OUTPUT"),
        what = "constant-LoRA fold (#18872) rounded merged weights to bf16: a LoRA render changed between the "
        "first (unfolded) and later (folded) renders and drifted from PEFT",
    ),
    "R26": dict(
        pr = 17348,
        good = "cef96a9e89",
        families = "qwen-image-2.1",
        cells = "default,lora",
        tier = "cpu",
        expect = ("STALE", "OUTPUT"),
        what = "Qwen-Image-2.1 prompt cache: stale embeddings after a LoRA strength change",
    ),
    "R32": dict(
        pr = 18081,
        good = "c3ad511730",
        families = "hidream-i1",
        cells = "default,lora",
        tier = "gpu",
        expect = ("LEAK", "OUTPUT"),
        what = "HiDream: LoRA unload left requires_grad False, later renders changed",
    ),
    "R71": dict(
        pr = 20543,
        good = "d36fc547ac",
        families = "flux.1,sdxl",
        cells = "default,off",
        tier = "cpu",
        expect = ("MEMORY",),
        what = "single image run deep-copied tokenizers for batching (+38 MiB host, +0.15 s)",
    ),
    "R51": dict(
        pr = 19235,
        good = "81334d39c7",
        families = "flux.1,flux.2-klein",
        cells = "default",
        tier = "gpu",
        expect = ("LEVER_CHANGED", "OUTPUT"),
        what = "Auto INT8 attention moved FLUX.1 / FLUX.2 output past the accuracy rule",
    ),
    "R78": dict(
        pr = 20813,
        good = "f953b3769f",
        families = "flux.2-klein,qwen-image-2.1",
        cells = "b2b,b2b_gc",
        tier = "cpu",
        expect = ("FIRST_WAIT", "IN_REQUEST"),
        what = "tester r11 time to first step: #20201's whole-step check drained into the next back-to-back "
        "request, #20650's idle GC inside timed requests",
    ),
}


def git(*a) -> str:
    return subprocess.run(
        ["git", "-C", str(REPO), *a], capture_output = True, text = True, check = True
    ).stdout.strip()


def tree(sha: str) -> Path:
    full = git("rev-parse", sha)
    d = TREES / full[:10]
    if (d / ".complete").exists():
        return d
    d.mkdir(parents = True, exist_ok = True)
    data = subprocess.run(
        ["git", "-C", str(REPO), "archive", "--format=tar", full, "studio/backend"],
        capture_output = True,
        check = True,
    ).stdout
    with tarfile.open(fileobj = io.BytesIO(data)) as t:
        t.extractall(d, filter = "data")
    (d / ".complete").write_text(full)
    return d


def run(ids, tier_override, out_root: Path, py: str) -> int:
    from studio_regress import diffusion_mini as DM

    rc_all = 0
    for rid in ids:
        r = REPLAYS[rid]
        good = git("rev-parse", "--short=10", r["good"])
        bad = git("rev-parse", "--short=10", r["good"] + "^")
        tier = tier_override or r["tier"]
        o = out_root / rid
        sides = {}
        for name, sha in (("bad", bad), ("good", good)):
            t = tree(sha)
            print(f"[replay] {rid} {name} {sha} -> {o / name}", flush = True)
            sides[name] = DM.run_side(
                str(t),
                o / name,
                python = py,
                tier = tier,
                families = r["families"],
                jobs = 4,
                only_cells = r["cells"],
            )
        rc_all |= compare(rid, out_root)
    return rc_all


def compare(rid, out_root: Path) -> int:
    from studio_regress import diffusion_mini as DM

    r = REPLAYS[rid]
    o = out_root / rid
    fwd = DM.compare_sides(o / "good", o / "bad")  # the regression arriving: must be FAIL_HEAD
    rev = DM.compare_sides(o / "bad", o / "good")  # the fix arriving
    hit = sorted({f["flag"] for f in fwd.get("flags") or []} & set(r["expect"]))
    caught = fwd["verdict"] == "FAIL_HEAD" or (
        fwd["verdict"] == "DIVERGED" and "OUTPUT" in r["expect"]
    )
    rec = {
        "id": rid,
        "pr": r["pr"],
        "what": r["what"],
        "good": r["good"],
        "families": r["families"],
        "cells": r["cells"],
        "good_to_bad": {k: fwd.get(k) for k in ("verdict", "note", "counts")},
        "bad_to_good": {k: rev.get(k) for k in ("verdict", "note", "counts")},
        "expected_flags_hit": hit,
        "caught": bool(caught and hit),
        "flags": [f for f in fwd.get("flags") or []][:40],
    }
    (o / "replay.json").write_text(json.dumps(rec, indent = 1))
    print(
        f"[replay] {rid}: good->bad {fwd['verdict']} ({fwd['note']}); bad->good {rev['verdict']}; "
        f"expected flags hit {hit}; CAUGHT={rec['caught']}",
        flush = True,
    )
    return 0 if rec["caught"] else 1


def main(argv = None) -> int:
    p = argparse.ArgumentParser(description = __doc__.split("\n")[0])
    p.add_argument("cmd", choices = ("list", "run", "compare"))
    p.add_argument("--ids", default = "")
    p.add_argument("--tier", default = None)
    p.add_argument("--out", default = str(OUT))
    p.add_argument("--python", default = None)
    a = p.parse_args(argv)
    if a.cmd == "list":
        for k, r in REPLAYS.items():
            print(
                f"{k:4s} #{r['pr']:<6d} good {r['good']} {r['tier']:3s} {r['families']:22s} {r['what']}"
            )
        return 0
    ids = [i for i in a.ids.split(",") if i] or list(REPLAYS)
    if a.cmd == "compare":
        return max([compare(i, Path(a.out)) for i in ids] or [0])
    from studio_regress import diffusion_mini as DM

    py = a.python or str(DM.DEFAULT_PY)
    return run(ids, a.tier, Path(a.out), py)


if __name__ == "__main__":
    sys.exit(main())

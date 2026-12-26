"""Auto context of a GGUF against the VRAM the desktop window holds: the backend's own launch plan (tests/_launch_plan_harness.py), no weights.
  python ctx_vs_window.py --repo <unsloth checkout> [--model muse_glimmer_q4kxl] [--gb 16,24,32] [--base 400] [--spec default|off]"""
import argparse, collections, json, os, sys, tempfile
ap = argparse.ArgumentParser(); ap.add_argument("--repo", required=True); ap.add_argument("--model", default="muse_glimmer_q4kxl"); ap.add_argument("--gb", default="16,24,32")
ap.add_argument("--base", type=int, default=400, help="MiB other programs hold"); ap.add_argument("--windows", default="0,11,289,309,547,571,590,1065"); ap.add_argument("--tmp", required=True); ap.add_argument("--out")
a = ap.parse_args(); os.environ.pop("CUDA_VISIBLE_DEVICES", None); sys.path.insert(0, a.repo + "/studio/backend/tests"); sys.path.insert(0, a.repo + "/studio/backend")
import _launch_plan_harness as H
H.usable_cpus = lambda: 4
W = [int(x) for x in a.windows.split(",")]; prof = {}; ids = []
for gb in map(int, a.gb.split(",")):
    total = {16: 16380, 24: 24564, 32: 32607}[gb]
    for spec in ("on", "off"):
        for w in W:
            n = f"win{gb}_{spec}_{w}"; prof[n] = {"total_mib": total, "free_mib": total - a.base - w, **({"spec": "off"} if spec == "off" else {})}; ids.append(f"cuda-linux|{a.model}|v{gb:02d}|g4|r64|{n}")
res = H.plan_variants(tempfile.mkdtemp(dir=a.tmp), [(ids, {})], profiles=prof)[0]; out = []
for cid in ids:
    row, summ, argv = res[cid]; f = lambda k: H.flag(argv, k)
    out.append(dict(id=cid.split("|")[-1], free=prof[cid.split("|")[-1]]["free_mib"], ctx=int(f("-c")), par=f("--parallel"), kv=f"{f('--cache-type-k')}/{f('--cache-type-v')}", spec=f("--spec-type"), mmproj=bool(f("--mmproj")), mmproj_cpu="--no-mmproj-offload" in argv, ngl=f("-ngl"), fit=f("--fit"), drafter=bool(f("--model-draft") or f("-md"))))
for r in out: print(r)
if a.out: json.dump(out, open(a.out, "w"), indent=1)

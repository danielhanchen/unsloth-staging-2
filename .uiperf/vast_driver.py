"""Rent only machines with one NVIDIA driver generation: vast_driver.py keep 610 "RTX 4060 Ti" puts the others on this workspace's own list, vast_driver.py clear takes them off again."""
import json, os, sys
sys.path.insert(0, os.path.join(os.environ["WORKSPACE"], "vast")); import vast
WHY = "test needs another driver"
if sys.argv[1] == "keep":
    O = vast.search(sys.argv[3], 60, 30, 80, None, min_gpu_ram_gb=15, max_gb_cost=float("inf"), ex_cn=False); off = {o["machine_id"] for o in O if not str(o.get("driver_version")).startswith(sys.argv[2] + ".")}
    [vast.mark_bad(m, WHY) for m in off]; print("kept", sorted({(o["machine_id"], o["driver_version"]) for o in O if o["machine_id"] not in off}), "left out", len(off))
else:
    with vast.file_lock(vast.BAD + ".lock"):
        b = json.load(open(vast.BAD)) if os.path.exists(vast.BAD) else {}; k = {m: w for m, w in b.items() if WHY not in w}; open(vast.BAD, "w").write(json.dumps(k, indent=1)); print("taken off", len(b) - len(k))

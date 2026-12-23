"""The numbers of loads.json as one table; exit 1 when an arm did not finish its loads."""
import json, sys
rows = json.load(open("res/loads.json")); arms = list(dict.fromkeys(r["arm"] for r in rows)); bad = 0
for a in arms:
    mine = [r for r in rows if r["arm"] == a]; print(f"\n== {a}")
    for r in mine:
        if "load" in r: print(f"load {r['load']} pid {r['pid']} hub {'up ' if r['hub_up'] else 'OFF'} loaded {r['loaded']} engine {r['engine']} | plan {r['requests_plan']} req {r['plan_s']} s | staged {r['staged_files']} files {r['requests_stage']} req {r['stage_s']} s | load {r['requests_load']} req {r['load_s']} s", r.get("error", "")[:300])
        elif "picture" in r: print("picture", {k: v for k, v in r.items() if k != "arm"})
        else: print("later check asked", len(r["later_check_requests"]))
    bad += not any(r.get("picture") == 200 and r.get("std", 0) > 1 for r in mine) if "branch" in a else 0; bad += sum("load" in r and r["hub_up"] and not r["loaded"] for r in mine)
    bad += sum("load" in r for r in mine) != int(sys.argv[1])
sys.exit(bool(bad))

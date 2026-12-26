"""Why is each red staging run red? red_reasons.py REPO PR:RUN ...   prints each failed job with its failing tests and FAIL lines, known main reds marked."""
import re, subprocess, sys, json
KNOWN = ["browser_pane", "Open side panel", "keyboard shortcut", "Save, followed", "Enter, followed", "test_text_io_encoding", "test_object_route_factory_completeness", "test_client_tools_answer_stops", "_answer_stops", "test_every_keyboard_shortcut", "grows_vocab", "spoofed_probe"]
repo = sys.argv[1]; gh = lambda *a: subprocess.run(["gh", "api", *a], capture_output=True, text=True).stdout; base = set(open("outputs/staging11/main_reds.txt").read().split("\n")) if __import__("os").path.exists("outputs/staging11/main_reds.txt") else set()
for x in sys.argv[2:]:
    pr, run = x.split(":"); jobs = json.loads(gh(f"repos/{repo}/actions/runs/{run}/jobs?per_page=100") or '{"jobs":[]}')["jobs"]; print(f"== {pr} {run}")
    for j in jobs:
        if j["conclusion"] not in ("failure", "cancelled", "timed_out"): continue
        log = gh(f"repos/{repo}/actions/jobs/{j['id']}/logs"); open(f"outputs/staging11/{pr}_{j['id']}.log", "w").write(log); L = [re.sub(r"^\S+Z ", "", l) for l in log.splitlines()]
        hits = {re.sub(r" - .*", "", l)[:200] for l in L if re.match(r"(FAILED |ERROR tests|FAIL[: ]|not ok |✖ |AssertionError)", l)}; new = sorted(h for h in hits if not any(k in h for k in KNOWN) and h.replace("FAILED ", "").strip() not in base)
        print(f"   {j['conclusion']} {j['name']}: {len(hits)} failing lines, {len(new)} not on main's list", "" if log else "NO LOG", [s["name"] for s in j["steps"] if s["conclusion"] == "failure"]); [print("      NEW", h) for h in new[:14]]

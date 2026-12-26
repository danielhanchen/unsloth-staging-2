"""studiobench base vs head at full strength from the repo's own parity workflow. make_sbench_wf.py BRANCH BASE_SHA HEAD_SHA OUT.yml [--tier standard --reps 4]"""
import argparse, os, yaml
from pathlib import Path
a = argparse.ArgumentParser(); [a.add_argument(x) for x in ("branch", "base", "head", "out")]; a.add_argument("--tier", default="standard"); a.add_argument("--reps", default="4"); a = a.parse_args()
w = yaml.safe_load((Path(os.environ["WORKSPACE"])/"unsloth/.github/workflows/studiobench-ui-parity.yml").read_text()); w.pop(True, None); w.pop("on", None); w["name"] = "studiobench A/B"
job = next(iter(w["jobs"].values())); job["timeout-minutes"] = 345; job.pop("if", None); job.pop("needs", None); steps = []
for s in job["steps"]:
    n = s.get("name", "")
    if n.startswith("Resolve"):
        s["run"] = f"""git fetch --no-tags https://github.com/unslothai/unsloth {a.base} {a.head}
B={a.head}; [ "${{{{ matrix.arm }}}}" = result ] || B={a.base}
echo "merge_base={a.base}" >> "$GITHUB_OUTPUT"; echo "head={a.head}" >> "$GITHUB_OUTPUT"; echo "side_b=$B" >> "$GITHUB_OUTPUT"
"""
    if "Drive both sides" in n:
        s["timeout-minutes"] = 300; s["run"] = s["run"].replace("--tier fast --rungs 100K --reps 2", f"--tier {a.tier} --reps {a.reps}"); assert f"--reps {a.reps}" in s["run"]; steps.append(s)
        steps.append({"name": "Report", "if": "always()", "run": f'python -m tests.studio.studiobench --report "$OUT_DIR/payload.jsonl" --tier {a.tier} || true; cat "$OUT_DIR/summary.md" || true'})
        steps.append({"if": "always()", "uses": "actions/upload-artifact@v4", "with": {"name": "sbench-${{ matrix.arm }}", "path": "outputs/parity-*"}}); break
    s.pop("timeout-minutes", None) if "Install" in n else None; steps.append(s)
k = next(iter(w["jobs"])); w["jobs"] = {k: job}; job["steps"] = steps; w = {"name": w.pop("name"), "on": {"push": {"branches": [a.branch]}}, **w}; w.pop("concurrency", None); Path(a.out).write_text(yaml.safe_dump(w, sort_keys=False, width=1000)); print([s.get("name") or s.get("uses") for s in steps])

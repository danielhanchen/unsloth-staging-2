"""G413: interleaved A/B of CPU GGUF LoRA training arms on one runner (cpu_gguf_packed.py --one per cell).

  --arms "b=REF=<sha>+UNSLOTH_CPU_AUTO_GC=0;h=REF=<sha>+URL=https://github.com/o/r+UNSLOTH_CPU_AUTO_GC=0"

Per arm: REF (an unsloth git ref / sha checked out and put first on PYTHONPATH), URL (repo holding REF; default
unslothai/unsloth), ARM (cpu_gguf_packed arm, default packed); every other K=V is an env var for the cell.
Arms run interleaved, `--repeats` rounds. Summary: per arm median step (median over repeats), A/A spread
(max - min) / min, losses of repeat 0, decodes per step; and the loss check across arms that share ARM.

    python jobs/cpu_gguf_ab.py --arms "..." --repeats 3 --steps 16 --out ab.json
"""

import argparse, json, os, statistics, subprocess, sys, tempfile, time

HERE = os.path.dirname(os.path.abspath(__file__))


def checkout(
    ref,
    url,
    cache = {},
):
    if (url, ref) not in cache:
        d = tempfile.mkdtemp(prefix = "gguf_ab_unsloth_")
        subprocess.run(["git", "init", "-q", d], check = True)
        for attempt in range(4):
            if (
                subprocess.run(["git", "-C", d, "fetch", "-q", "--depth", "1", url, ref]).returncode
                == 0
            ):
                break
            time.sleep(15 * (attempt + 1))
        else:
            subprocess.run(["git", "-C", d, "fetch", "-q", "--depth", "1", url, ref], check = True)
        subprocess.run(["git", "-C", d, "checkout", "-q", "FETCH_HEAD"], check = True)
        sha = subprocess.run(
            ["git", "-C", d, "rev-parse", "HEAD"], capture_output = True, text = True
        ).stdout.strip()
        cache[(url, ref)] = (d, sha)
    return cache[(url, ref)]


def parse_arms(spec):
    arms = []
    for part in filter(None, (p.strip() for p in spec.split(";"))):
        name, _, rest = part.partition("=")
        kv = dict(item.split("=", 1) for item in filter(None, rest.split("+")))
        arms.append((name, kv))
    return arms


def main():
    for stream in (sys.stdout, sys.stderr):
        try:
            stream.reconfigure(errors = "replace")
        except Exception:
            pass
    p = argparse.ArgumentParser()
    p.add_argument("--arms", required = True)
    p.add_argument("--repeats", type = int, default = 3)
    p.add_argument("--steps", type = int, default = 16)
    p.add_argument("--seq", type = int, default = 128)
    p.add_argument("--batch", type = int, default = 2)
    p.add_argument("--gguf-file", default = "Qwen3-0.6B-Q4_K_M.gguf")
    p.add_argument("--timeout", type = int, default = 2400)
    p.add_argument("--out", default = "cpu_gguf_ab.json")
    p.add_argument("--tiny", action = "store_true", help = "staging_ci passes it; ignored")
    a = p.parse_args()
    arms = parse_arms(a.arms)
    report = {"arms": {}, "cells": []}
    for rep in range(a.repeats):
        for name, kv in arms:
            kv = dict(kv)
            ref, url = kv.pop("REF", None), kv.pop("URL", "https://github.com/unslothai/unsloth")
            arm = kv.pop("ARM", "packed")
            env = dict(os.environ, G413_COUNT_DECODES = "1", **kv)
            if ref:
                d, sha = checkout(ref, url)
                env["PYTHONPATH"] = d + os.pathsep + env.get("PYTHONPATH", "")
                report["arms"].setdefault(name, {})["sha"] = sha
            cmd = [
                sys.executable,
                os.path.join(HERE, "cpu_gguf_packed.py"),
                "--one",
                arm,
                "--steps",
                str(a.steps),
                "--seq",
                str(a.seq),
                "--batch",
                str(a.batch),
                "--gguf-file",
                a.gguf_file,
                "--workdir",
                os.path.abspath(f"gguf_ab_work_{name}"),
            ]
            t0 = time.time()
            try:
                pr = subprocess.run(
                    cmd,
                    stdout = subprocess.PIPE,
                    stderr = subprocess.STDOUT,
                    env = env,
                    text = True,
                    encoding = "utf-8",
                    errors = "replace",
                    timeout = a.timeout,
                )
                text = pr.stdout
            except subprocess.TimeoutExpired as e:
                text = (
                    e.stdout
                    if isinstance(e.stdout, str)
                    else (e.stdout or b"").decode("utf-8", "replace")
                )
            line = next(
                (l for l in reversed(text.splitlines()) if l.startswith("G402RESULT ")), None
            )
            res = json.loads(line[11:]) if line else {"error": text[-4000:]}
            cell = {
                **res,
                "arm": name,
                "rep": rep,
                "wall_s": round(time.time() - t0, 1),
                "cpu_arm": arm,
            }
            report["cells"].append(cell)
            print(
                "CELL",
                json.dumps({k: v for k, v in cell.items() if k not in ("step_s", "error")}),
                flush = True,
            )
            if "error" in res:
                print(res["error"][-3000:], flush = True)
    summary = {}
    for name, _ in arms:
        cells = [c for c in report["cells"] if c["arm"] == name and "median_step_s" in c]
        med = [c["median_step_s"] for c in cells]
        summary[name] = {
            "n": len(cells),
            "median_step_s": round(statistics.median(med), 4) if med else None,
            "per_rep": med,
            "aa_spread_pct": round(100 * (max(med) - min(med)) / min(med), 2)
            if len(med) > 1
            else None,
            "peak_rss_mb": [round(c.get("peak_rss_mb") or 0) for c in cells],
            "decodes_per_step": sorted({c.get("decodes_per_step") for c in cells}, key = str),
            "losses_rep0": cells[0]["losses"] if cells else None,
            "sha": report["arms"].get(name, {}).get("sha"),
        }
    first = summary[arms[0][0]]
    for name in summary:
        if summary[name]["median_step_s"] and first["median_step_s"]:
            summary[name]["vs_first_pct"] = round(
                100 * (summary[name]["median_step_s"] / first["median_step_s"] - 1), 2
            )
        summary[name]["losses_equal_first"] = summary[name]["losses_rep0"] == first["losses_rep0"]
    report["summary"] = summary
    print("SUMMARY", json.dumps(summary, indent = 1), flush = True)
    with open(a.out, "w") as f:
        json.dump(report, f, indent = 1)
    bad = [n for n, s in summary.items() if s["n"] < a.repeats]
    sys.exit(1 if bad else 0)


if __name__ == "__main__":
    main()

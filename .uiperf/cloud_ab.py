"""Browser A/B of two Studio frontends on a quiet cloud CPU box.
cloud_ab.py --arm base=REF[+patchfile] --arm head=REF[+patchfile] --run "NAME|long_thread_ab args" ... [--py "NAME|script.py args with {base} {head}"]"""
import argparse, os, subprocess, sys, glob, shutil
from pathlib import Path
ap = argparse.ArgumentParser(); ap.add_argument("--arm", action="append", required=True); ap.add_argument("--run", action="append", default=[]); ap.add_argument("--py", action="append", default=[])
a = ap.parse_args(); HERE = Path(__file__).resolve().parent; W = Path("/tmp/uiperf"); W.mkdir(exist_ok=True); OUT = Path.cwd() / "out"; OUT.mkdir(exist_ok=True)
def sh(c, cwd=None, check=True, **k):
    print("+", c, flush=True); r = subprocess.run(c, shell=True, cwd=cwd, **k)
    if check and r.returncode: raise SystemExit(f"rc {r.returncode}: {c}")
    return r.returncode
node = W / "node"
if not node.exists():
    sh("curl -fsSL https://nodejs.org/dist/v24.11.0/node-v24.11.0-linux-x64.tar.xz | tar xJ && mv node-v24.11.0-linux-x64 node", W)
os.environ["PATH"] = f"{node}/bin:" + os.environ["PATH"]; os.environ["PLAYWRIGHT_BROWSERS_PATH"] = str(W / "pw")
R = W / "src"
if not R.exists(): sh(f"git clone -q --filter=blob:none https://github.com/unslothai/unsloth {R}")
sh("git fetch -q origin main && git checkout -q origin/main", R); FE = R / "studio/frontend"
sh("npm ci --no-audit --no-fund --loglevel=error", FE)
sh(f"{sys.executable} -m pip -q install 'playwright>=1.45,<2' psutil || uv pip install -q --python {sys.executable} 'playwright>=1.45,<2' psutil"); sh(f"{sys.executable} -m playwright install --with-deps chromium > /dev/null")
dist = {}
for arm in a.arm:
    label, spec = arm.split("=", 1); ref, _, patch = spec.partition("+"); wt = W / f"wt_{label}"
    if wt.exists(): sh(f"git worktree remove --force {wt}", R, check=False)
    sh(f"git fetch -q origin {ref}", R); sh(f"git worktree add -q --force --detach {wt} FETCH_HEAD", R)
    if patch: sh(f"git apply {next(p for p in [HERE / patch, Path.cwd() / patch, Path(patch)] if p.exists()).resolve()}", wt)
    (wt / "studio/frontend/node_modules").symlink_to(FE / "node_modules"); dist[label] = W / f"dist_{label}"; shutil.rmtree(dist[label], ignore_errors=True)
    sh(f"npx vite build --config vite.long-thread.config.ts --outDir {dist[label]} > {W}/build_{label}.log 2>&1 || (tail -30 {W}/build_{label}.log; exit 1)", wt / "studio/frontend")
sh("nproc; cat /proc/loadavg; grep -m1 'model name' /proc/cpuinfo", check=False)
fmt = {k: str(v) for k, v in dist.items()}; rcs = []
for r in a.run:
    name, args = r.split("|", 1)
    c = f"{sys.executable} {R}/tests/studio/long_thread_ab.py --base {fmt['base']} --head {fmt['head']} --json {OUT}/{name}.json {args} 2>&1 | tee {OUT}/{name}.txt | grep -E 'main_ms|blocked_ms|longest|style_ms|elements|VERDICT|void|Error|cpu_ms' | cut -c1-230; exit ${{PIPESTATUS[0]}}"
    print(f"=== {name}", flush=True); rcs.append((name, sh(c, R, check=False, executable="/bin/bash")))
os.environ["WORKSPACE"] = str(W)
for r in a.py:
    name, args = r.split("|", 1); script, _, rest = args.partition(" ")
    print(f"=== {name}", flush=True); rcs.append((name, sh(f"{sys.executable} {HERE / script} --repo {R} {rest.format(**fmt)} 2>&1 | tee {OUT}/{name}.txt | tail -60 | cut -c1-260", R, check=False)))
print("RCS", rcs)

"""How long the Studio backend takes to start: wall and CPU seconds until /api/health answers and until it is quiet, N fresh processes on one home. backend_start.py SRC HOME [N]"""
import json, os, re, socket, subprocess, sys, time, urllib.request
from pathlib import Path
import psutil
src, home, n = Path(sys.argv[1]).resolve(), Path(sys.argv[2]).resolve(), int(sys.argv[3]) if len(sys.argv) > 3 else 4
env = {k: v for k, v in os.environ.items() if not re.search("TOKEN|API_KEY|SECRET", k)} | {"PYTHONPATH": os.pathsep.join([str(src), *([os.environ["EXTRA_PATH"]] if os.environ.get("EXTRA_PATH") else [])]), "UNSLOTH_STUDIO_HOME": str(home), "UNSLOTH_HOME": str(home), "HF_HOME": str(home / "hf"), "PYTHONUTF8": "1", "UNSLOTH_DISABLE_STATS": "1", "HF_HUB_OFFLINE": "1"}
for i in range(n):
    with socket.socket() as k: k.bind(("127.0.0.1", 0)); port = k.getsockname()[1]
    t = time.time(); p = subprocess.Popen([sys.executable, *(["-X", "importtime"] if os.environ.get("IMPORTTIME") else []), str(src / "studio/backend/run.py"), "--port", str(port), "--host", "127.0.0.1", "--api-only"], env=env, cwd=str(home), stdout=open(home / f"out{i}.log", "w"), stderr=open(home / f"err{i}.log", "w")); P = psutil.Process(p.pid)
    cpu = lambda: sum(sum(q.cpu_times()[:2]) for q in [P, *P.children(recursive=True)] if q.is_running()) + sum(P.cpu_times()[2:4])
    try:
        while True:
            assert p.poll() is None, (home / f"err{i}.log").read_text()[-800:]
            try: urllib.request.urlopen(f"http://127.0.0.1:{port}/api/health", timeout=2).read(); break
            except Exception: time.sleep(0.02)
        up, c1 = time.time() - t, cpu(); last, quiet = c1, 0
        while quiet < 6 and time.time() - t < 90:
            time.sleep(0.5); c = cpu(); quiet = quiet + 1 if c - last < 0.03 else 0; last = c
        print(json.dumps(dict(start=i, health_s=round(up, 2), cpu_until_health_s=round(c1, 2), cpu_until_quiet_s=round(last, 2), quiet_after_s=round(time.time() - t - 3, 1), mb=round(P.memory_full_info().uss / 2**20))), flush=True)
    finally:
        for q in [*P.children(recursive=True), P]:
            try: q.kill()
            except psutil.Error: pass
        p.wait()

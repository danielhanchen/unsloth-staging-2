"""Start one real Studio (backend and built frontend of COMMIT) with a fresh home and print its address; stops at the timeout or when temp/real_server_NAME.stop appears.
real_server.py --ref COMMIT --name NAME [--secs 1200] [-- command ...]   prints READY <base> <password> <home>; with a command, runs it with BASE_URL, STUDIO_NEW_PW, STUDIO_HOME set and exits with its code"""
import argparse, os, subprocess, sys, time
from pathlib import Path
W = Path(os.environ["WORKSPACE"]); q = argparse.ArgumentParser(); q.add_argument("--ref", required=True); q.add_argument("--name", required=True); q.add_argument("--secs", type=int, default=1200); q.add_argument("--cwd"); q.add_argument("cmd", nargs="*"); o = q.parse_args()
sys.argv = ["x", "--dists", "x=" + o.ref, "--real", "--turns", "1", "--out", "outputs/real_server"]; os.chdir(W); exec(compile((W/"scripts/perf/chat_actions_parity.py").read_text().split("def drive(")[0], "parity", "exec"))
class Ctx:
    def grant_permissions(self, *x, **k): pass
    def add_init_script(self, s): pass
    def close(self): pass
class Srv(Real):
    def window(self): return type("P", (), {"on": lambda *x: None})()
s = Srv(type("B", (), {"new_context": staticmethod(lambda **k: Ctx())}), o.name, o.ref); rc = 0
stop = W/f"temp/real_server_{o.name}.stop"; stop.unlink(missing_ok=True)
try:
    print("READY", s.base, "parity-password-1", s.home, flush=True); t0 = time.time()
    if o.cmd: rc = subprocess.run(o.cmd, cwd=o.cwd, env={**os.environ, "BASE_URL": s.base, "STUDIO_NEW_PW": "parity-password-1", "STUDIO_HOME": str(s.home)}, timeout=o.secs).returncode
    else:
        while time.time() - t0 < o.secs and not stop.exists(): time.sleep(1)
finally: s.close(); print("STOPPED", flush=True)
sys.exit(rc)

"""Run smoke.py train N times; when a run does not end, say what is still alive and dump its stacks. argv: python N"""
import json, os, subprocess, sys, time
py, N, W = sys.argv[1], int(sys.argv[2]), os.getcwd(); O = sys.argv[3]; SCRIPT = sys.argv[4]
subprocess.run(["uv", "pip", "install", "-q", "--python", py, "py-spy"]); spy = os.path.join(os.path.dirname(py), "py-spy")
# Lets py-spy (a sibling, not a parent) read this process; the process itself allows it.
open("w_smoke.py", "w").write("import ctypes, os, sys, runpy\nctypes.CDLL(None).prctl(0x59616d61, ctypes.c_ulong(-1), 0, 0, 0)\nsys.argv = sys.argv[1:]\nrunpy.run_path(sys.argv[0], run_name = '__main__')\n")
R = {"runs": 0, "seconds": [], "hangs": []}; env = dict(os.environ, PYTHONUTF8 = "1"); env.pop("UNSLOTH_ALLOW_CPU", None)
def tree(root):
    k = {}
    for p in filter(str.isdigit, os.listdir("/proc")):
        try: f = open(f"/proc/{p}/stat").read(); r = f.rsplit(")", 1)[1].split(); k[int(p)] = (int(r[1]), int(r[2]), r[0], open(f"/proc/{p}/cmdline").read().replace("\0", " ")[:200])
        except OSError: pass
    return {p: v for p, v in k.items() if p == root or v[1] == root}
T0 = time.time()
for i in range(N):
    if time.time() - T0 > 2400: break
    J = f"{O}/loop.json"; t = time.time(); f = open("loop.out", "w")
    p = subprocess.Popen([py, "-X", "faulthandler", "w_smoke.py", SCRIPT, J, "train"], stdout = f, stderr = f, env = env, start_new_session = True)
    try: rc = p.wait(150)
    except subprocess.TimeoutExpired: rc = None
    R["runs"] += 1; R["seconds"].append(round(time.time() - t, 1)); left = tree(p.pid)
    if rc is None or left:
        h = {"i": i, "rc": rc, "alive": left, "saved": json.load(open(J)).get("train") if os.path.exists(J) else None, "stacks": {}, "out": open("loop.out").read()[-600:]}
        if rc is None and len(R["hangs"]) < 3:
            for q in left:
                for a in (["--native"], []):
                    r = subprocess.run([spy, "dump", "--pid", str(q), *a], capture_output = True, text = True, timeout = 120); h["stacks"][f"{q}{a}"] = (r.stdout + r.stderr)[-9000:]
        R["hangs"].append(h)
        for q in left:
            try: os.kill(q, 9)
            except OSError: pass
        p.wait()
    elif rc: R.setdefault("rc", []).append([i, rc, open("loop.out").read()[-400:]])
    json.dump(R, open(f"{O}/loop_result.json", "w"), indent = 1)
    if len(R["hangs"]) >= 4: break
s = R["seconds"]; print("LOOP runs", R["runs"], "hangs", len(R["hangs"]), "median s", sorted(s)[len(s) // 2], "bad rc", len(R.get("rc", [])))
for h in R["hangs"][:3]:
    print("HANG", h["i"], h["rc"], h["saved"], json.dumps(h["alive"]))
    for k, v in h["stacks"].items(): print("---", k); print(v)

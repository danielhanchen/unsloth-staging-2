"""How much memory the Studio backend holds while idle, and which imports it comes from.

python backend_idle_memory.py --backend <repo>/studio/backend --home <scratch home> [--idle 45] [--detect]
Prints one JSON line per state (imported / serving / idle / after hardware detection) and the biggest imports.
"""
import argparse, builtins, gc, json, os, sys, threading, time

ap = argparse.ArgumentParser()
ap.add_argument("--backend", required=True)
ap.add_argument("--home", required=True)
ap.add_argument("--idle", type=float, default=45)
ap.add_argument("--detect", action="store_true")
ap.add_argument("--port", type=int, default=18931)
ap.add_argument("--top", type=int, default=45)
a = ap.parse_args()
home = os.path.abspath(a.home); os.makedirs(home, exist_ok=True)
os.environ.update(UNSLOTH_STUDIO_HOME=home, UNSLOTH_HOME=home, UNSLOTH_DISABLE_STATS="1", HF_HUB_OFFLINE="1")
if os.environ.get("EXTRA_PATH"): sys.path.append(os.environ["EXTRA_PATH"])
sys.path.insert(0, os.path.abspath(a.backend))
import psutil
P = psutil.Process()
HEAVY = "torch transformers numpy pandas pyarrow datasets scipy sklearn matplotlib PIL cv2 diffusers unsloth triton mcp fastmcp sympy onnxruntime sentence_transformers google".split()
def mem():
    f = P.memory_full_info()
    return round(getattr(f, "uss", f.rss) / 2**20, 1), round(f.rss / 2**20, 1)
def say(state, **k):
    u, r = mem()
    print(json.dumps({"state": state, "uss_mb": u, "rss_mb": r, "private_mb": round(getattr(P.memory_info(), "private", 0) / 2**20, 1), "modules": len(sys.modules), "threads": P.num_threads(),
                      "heavy": [m for m in HEAVY if m in sys.modules], **k}), flush=True)
say("python")
real, stack, own, first = builtins.__import__, [], {}, {}
main_thread = threading.get_ident()
def rss(): return P.memory_info().rss
def hook(name, globals=None, locals=None, fromlist=(), level=0):
    g, l, fl = globals, locals, fromlist
    if threading.get_ident() != main_thread or (level == 0 and name in sys.modules and not fl): return real(name, g, l, fl, level)
    before, n = rss(), len(sys.modules); stack.append(0)
    try: return real(name, g, l, fl, level)
    finally:
        grown = rss() - before; kids = stack.pop()
        if stack: stack[-1] += grown
        if len(sys.modules) > n:
            pkg = (g or {}).get("__package__") or ""
            key = ("." * level + name) if not level else f"{pkg}:{'.'*level}{name}"
            own[key] = own.get(key, 0) + grown - kids
            first[key] = max(first.get(key, 0), grown)
t = time.time(); builtins.__import__ = hook
import main
builtins.__import__ = real
say("imported", seconds=round(time.time() - t, 1))
def table(d, title):
    print("---", title)
    for k, v in sorted(d.items(), key=lambda x: -x[1])[: a.top]: print(f"{v/2**20:8.1f} MB  {k}")
table(first, "biggest import trees (with everything below them)")
table(own, "own share")
import uvicorn
server = uvicorn.Server(uvicorn.Config(main.app, host="127.0.0.1", port=a.port, log_level="warning"))
threading.Thread(target=server.run, daemon=True).start()
import urllib.request
def get(path):
    for _ in range(600):
        try: return json.load(urllib.request.urlopen(f"http://127.0.0.1:{a.port}{path}", timeout=60))
        except Exception as e: err = e; time.sleep(0.2)
    raise err
get("/api/health"); before = set(sys.modules); say("serving")
time.sleep(a.idle); c0 = P.cpu_times(); t0 = time.time(); time.sleep(15); c1 = P.cpu_times()
say("idle", cpu_percent_of_one_core=round(100 * (c1.user + c1.system - c0.user - c0.system) / (time.time() - t0), 2),
    came=sorted({m.split(".")[0] for m in set(sys.modules) - before})[:80])
n = gc.collect(); say("after gc", freed_objects=n)
from core.inference.diffusion_memory import _resolve_host_memory_reclaimer
back = _resolve_host_memory_reclaimer()
def give_back(state):
    t = time.perf_counter(); back(); ms = 1000 * (time.perf_counter() - t); say(state, took_ms=round(ms, 1))
give_back("after hand-back"); time.sleep(5); say("5 s later")
if a.detect:
    import utils.hardware.hardware as hw
    hw.detect_hardware(); say("after hardware detection"); gc.collect(); say("after detection, gc"); give_back("after detection, hand-back")
os._exit(0)

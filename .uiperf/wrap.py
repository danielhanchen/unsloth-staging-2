"""Runs studio/backend/run.py with one simulated NVIDIA card; DUMP.ask -> DUMP.json with the big packages and who first asked for torch; no training worker is ever started."""
import importlib.abc, json, os, runpy, subprocess, sys, threading, time, traceback
D = os.environ["RAM_DUMP"]; WHO = {}; BIG = ("torch", "transformers", "datasets", "pandas", "unsloth", "torchcodec")
class F(importlib.abc.MetaPathFinder):
    def find_spec(self, name, path=None, target=None):
        if name in BIG:
            st = traceback.extract_stack()
            if not any(f.name == "find_spec" and "util" in f.filename for f in st): WHO.setdefault(name, []).append([f"{'/'.join(f.filename.replace(os.sep, '/').split('/')[-3:])}:{f.lineno} {f.name}" for f in st if "importlib" not in f.filename and "wrap.py" not in f.filename][-16:])
sys.meta_path.insert(0, F())
def loop():
    while True:
        time.sleep(0.1)
        if os.path.exists(D + ".ask"):
            try: os.remove(D + ".ask")
            except OSError: continue
            open(D + ".tmp", "w").write(json.dumps({"big": [b for b in BIG if b in sys.modules], "who": WHO})); os.replace(D + ".tmp", D + ".json")
threading.Thread(target=loop, daemon=True).start()
sys.argv = sys.argv[1:]; sys.path.insert(0, os.path.dirname(os.path.abspath(sys.argv[0]))); os.environ["CUDA_VISIBLE_DEVICES"] = "0"
from utils.hardware import nvidia as nv, torch_facts as tf
R = {"index": "0", "uuid": "GPU-11111111-2222-3333-4444-555555555555", "name": "NVIDIA GeForce RTX 5060 Ti", "gpu_name": "NVIDIA GeForce RTX 5060 Ti", "memory.total": "16311", "memory.free": "15900", "memory.used": "411", "utilization.gpu": "0", "temperature.gpu": "31", "power.draw": "8.5", "power.limit": "180", "pcie.link.width.current": "8", "pcie.link.gen.max": "4", "pci.bus_id": "00000000:01:00.0", "compute_cap": "12.0", "driver_version": "615.71.10", "mig.mode.current": "[N/A]"}
def smi(*a, timeout=None, **k):
    q = next((x.split("=", 1)[1] for x in a if x.startswith("--query-gpu=")), None); out = None
    if q: out = ", ".join(R.get(f.strip(), "[N/A]") for f in q.split(","))
    elif a[:1] == ("-L",): out = f"GPU 0: {R['name']} (UUID: {R['uuid']})"
    elif not a: out = "Driver Version: 615.71.10  CUDA Version: 13.4"
    return subprocess.CompletedProcess(a, 0 if out else 6, (out or "") + "\n", "")
PLAIN = sys.platform == "darwin"
if PLAIN: del os.environ["CUDA_VISIBLE_DEVICES"]
else: nv.run_smi = smi; nv.get_cuda_device_info = lambda: [("0000:01:00.0", False, 16311 << 20, R["name"])]; nv.cuda_driver_major = lambda: 13
from utils.hardware import hardware as hw
if PLAIN: pass
elif hasattr(tf, "_ask_torch"): import re; tf._ask_torch = lambda stays, real=tf._ask_torch: re.sub(r'(TORCH \["[^"]+", )\w+, \d+', lambda m: m[1] + "true, 1", real(stays))
else: tf.torch_agrees_in_a_helper = hw.torch_agrees_in_a_helper = lambda facts: True
# A torch that is loaded must see the same simulated card, or a start with torch loaded skips the estimate.
def card():
    while True:
        t = sys.modules.get("torch"); c = getattr(t, "cuda", None)
        if c is not None and hasattr(t, "compile") and hasattr(c, "mem_get_info"):
            import types; G = 1 << 30
            c.is_available = lambda: True; c.device_count = lambda: 1; c.current_device = lambda: 0; c.get_device_name = lambda *a: R["name"]; c.mem_get_info = lambda *a: (15900 << 20, 16311 << 20); c.memory_allocated = c.memory_reserved = c.max_memory_allocated = lambda *a: 0; c.is_bf16_supported = lambda *a, **k: True; c.get_device_capability = lambda *a: (12, 0); c.empty_cache = c.ipc_collect = c.synchronize = lambda *a: None
            c.get_device_properties = lambda *a: types.SimpleNamespace(name=R["name"], total_memory=16311 << 20, major=12, minor=0, multi_processor_count=36, is_integrated=False, uuid=R["uuid"]); return
        time.sleep(0.02)
PLAIN or threading.Thread(target=card, daemon=True).start()
import multiprocessing.context as mc
def no_start(self): WHO.setdefault("worker", []).append([str(getattr(self._target, "__name__", ""))]); raise RuntimeError("blocked in this trace")
for c in ("SpawnProcess", "ForkProcess", "ForkServerProcess", "Process"):
    if hasattr(mc, c): getattr(mc, c).start = no_start
def slow():
    seen = {}
    while True:
        time.sleep(2)
        for i, f in sys._current_frames().items():
            st = traceback.extract_stack(f)
            if any(x.name == "check_format_response" for x in st):
                seen[i] = seen.get(i, 0) + 1
                if seen[i] > 2: print("SLOW", seen[i] * 2, " < ".join(f"{os.path.basename(x.filename)}:{x.lineno} {x.name}" for x in reversed(st[-9:])), flush=True)
            else: seen.pop(i, None)
threading.Thread(target=slow, daemon=True).start()
runpy.run_path(sys.argv[0], run_name="__main__")

"""Studio's real CPU image route in this process (router -> engine pick -> engine.begin_load / generate), one model
resident, renders driven by JSON lines on stdin. Run with CUDA_VISIBLE_DEVICES="" and the Studio venv python.

  studio_worker.py --backend DIR --repo R --gguf F [--prefetch]
stdout: "READY {json}" once loaded, "RESULT {json}" per render. stderr: SDSRV lines (sd-server stdout), PAYLOAD lines.
"""
import argparse, json, os, sys, threading, time

os.environ["UNSLOTH_IS_PRESENT"] = "1"
ap = argparse.ArgumentParser()
ap.add_argument("--backend", required=True)
ap.add_argument("--repo", required=True)
ap.add_argument("--gguf", required=True)
ap.add_argument("--prefetch", action="store_true")
a = ap.parse_args()
sys.path.insert(0, a.backend)


def say(tag, obj):
    print(tag + " " + json.dumps(obj, default=str), flush=True)


def err(*x):
    print(*x, file=sys.stderr, flush=True)


import psutil  # noqa: E402
import torch  # noqa: E402

import core.inference.sd_cpp_server as S  # noqa: E402

_orig_logger = S.logger


class _L:
    def __getattr__(self, k):
        return getattr(_orig_logger, k)

    def debug(self, msg, *args, **kw):
        if isinstance(msg, str) and msg.startswith("[sd-server]"):
            try:
                err("SDSRV", msg % args if args else msg)
            except Exception:  # noqa: BLE001
                err("SDSRV", msg, args)
        return _orig_logger.debug(msg, *args, **kw)


S.logger = _L()
_orig_img_gen = S.SdCppServer.img_gen


def _img_gen(self, payload, *args, **kw):
    try:
        err("PAYLOAD", json.dumps({k: v for k, v in payload.items() if k not in ("prompt",)}, default=str)[:4000])
    except Exception:  # noqa: BLE001
        pass
    return _orig_img_gen(self, payload, *args, **kw)


S.SdCppServer.img_gen = _img_gen

from core.inference.diffusion import get_diffusion_backend  # noqa: E402
from core.inference.diffusion_device import resolve_diffusion_device_target  # noqa: E402
from core.inference.diffusion_engine_router import (  # noqa: E402
    active_engine_name, begin_load_on, predict_engine, select_and_activate_engine,
)
import core.inference.diffusion_engine_router as router  # noqa: E402

tgt = resolve_diffusion_device_target()
backend = get_diffusion_backend()
fam = backend.validate_load_request(a.repo, gguf_filename=a.gguf, model_kind="gguf", base_repo=None)
try:
    pred = predict_engine(fam, model_kind="gguf")
except Exception as exc:  # noqa: BLE001
    pred = f"raised {type(exc).__name__}: {exc}"
engine = select_and_activate_engine(fam, model_kind="gguf", gguf_filename=a.gguf)
info = {"torch": torch.__version__, "cuda_available": torch.cuda.is_available(),
        "CVD": os.environ.get("CUDA_VISIBLE_DEVICES"), "device_backend": tgt.backend, "device": str(tgt.device),
        "family": fam.name, "predict_engine": pred, "active_engine": active_engine_name(),
        "engine_cls": type(engine).__name__, "fallback_reason": getattr(router, "_fallback_reason", None)}
err("ROUTE", json.dumps(info, default=str))

me = psutil.Process()
children = {}
peak = {"threads": 0}


def watch():
    while True:
        for ch in me.children(recursive=True):
            try:
                if ch.pid not in children:
                    children[ch.pid] = ch.cmdline()
                    err("CHILD", ch.pid, json.dumps(children[ch.pid]))
                peak["threads"] = max(peak["threads"], ch.num_threads())
            except (psutil.NoSuchProcess, psutil.AccessDenied):
                pass
        time.sleep(0.5)


threading.Thread(target=watch, daemon=True).start()

t0 = time.perf_counter()
begin_load_on(engine, lambda: engine.begin_load(a.repo, local_files_only=False, gguf_filename=a.gguf,
                                                hf_token=None, model_kind="gguf"))
status, e = {}, None
while time.perf_counter() - t0 < 5400:
    prog = engine.load_progress() or {}
    status = engine.status() or {}
    e = prog.get("error")
    if status.get("loaded") or e:
        break
    time.sleep(0.5)
load_s = time.perf_counter() - t0
if not status.get("loaded"):
    say("FAILED", {"load_s": load_s, "error": e, **info})
    sys.exit(2)
info.update(load_s=load_s, status=status)
if a.prefetch:
    say("READY", info)
    engine.unload()
    sys.exit(0)
sdsrv = [c for c in children.values() if c and os.path.basename(c[0]).startswith("sd-")]
info["sd_argv"] = sdsrv[-1] if sdsrv else None
say("READY", info)

for line in sys.stdin:
    line = line.strip()
    if not line:
        continue
    req = json.loads(line)
    if req.get("cmd") == "quit":
        break
    peak["threads"] = 0
    t = time.perf_counter()
    error = None
    try:
        res = engine.generate(prompt=req["prompt"], width=req["width"], height=req["height"], steps=req["steps"],
                              guidance=req["guidance"], seed=req["seed"])
        wall = time.perf_counter() - t
        img = res["images"][0]
        if not hasattr(img, "save"):
            import base64, io
            from PIL import Image
            if isinstance(img, str):
                img = base64.b64decode(img.split(",", 1)[-1])
            img = Image.open(io.BytesIO(img))
        img.save(req["out"])
        meta = {k: v for k, v in res.items() if k != "images"}
    except Exception:  # noqa: BLE001
        import traceback
        wall = time.perf_counter() - t
        error = traceback.format_exc()[-3000:]
        meta = {}
    say("RESULT", {"wall": wall, "error": error, "sd_threads_peak": peak["threads"],
                   "meta": json.dumps(meta, default=str)[:1500]})
try:
    engine.unload()
except Exception:  # noqa: BLE001
    pass

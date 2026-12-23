"""Loads through Studio's own HTTP routes (download plan, load, status, generate, unload), counting what goes to the Hub.
usage: driver.py TREE OUT.json LABEL PLAN   PLAN = comma list of: load, off (stop the hub), pic, wait (sit out the later check)"""
import sys, os, time, json, pathlib, signal, logging, base64, io, collections
tree, out, label, plan = pathlib.Path(sys.argv[1]).resolve(), pathlib.Path(sys.argv[2]).resolve(), sys.argv[3], sys.argv[4].split(",")
be = tree / "studio/backend"; here = pathlib.Path(__file__).resolve().parent; sys.path[:0] = [str(be), str(here)]; os.chdir(be)
E = os.environ; MLX = E["ENGINE"] == "mlx"; HUBLOG = E.get("HUB_LOG")
if MLX:
    import tiny_mflux; tiny_mflux.shrink()
import huggingface_hub
from huggingface_hub.utils import get_session
from huggingface_hub import constants
assert pathlib.Path(constants.HF_HUB_CACHE).is_relative_to(E["WORK"]), constants.HF_HUB_CACHE  # never the machine's own cache
seen = []
def tap():
    c = get_session()
    if getattr(c, "_tap", None): return
    real = c.send
    def send(r, **k):
        t = time.time()
        if E.get("BLOCK") == "1": import httpx; raise httpx.ConnectError("the Hub is unreachable (test)", request=r)
        try: return real(r, **k)
        finally: seen.append((r.method, r.url.host, r.url.path, round(time.time() - t, 3)))
    c.send = send; c._tap = True
tap()
def hub_lines(): return [json.loads(l) for l in open(HUBLOG)] if HUBLOG else []
if E.get("REHEARSE"):
    from core.inference import diffusion_engine_router as DR; DR._mlx_host_refusal = lambda: None
from fastapi import FastAPI; from fastapi.testclient import TestClient
from routes import inference as RI; from auth.authentication import get_current_subject
assert pathlib.Path(RI.__file__).is_relative_to(tree), RI.__file__
logging.basicConfig(level=logging.INFO, stream=sys.stderr)
from utils.hf_cache_settings import active_hf_hub_cache
assert pathlib.Path(active_hf_hub_cache()).is_relative_to(E["WORK"]), active_hf_hub_cache()
app = FastAPI(); app.include_router(RI.studio_router); app.dependency_overrides[get_current_subject] = lambda: "unsloth"
for d in (getattr(RI, "authenticated_via_api_key", None),):
    if d: app.dependency_overrides[d] = lambda: False
body = json.loads(E["LOAD"]); rows = json.loads(out.read_text()) if out.exists() else []
def ask(c, m, p, j=None):
    r = c.request(m, p, json=j)
    try: return r.status_code, json.loads(r.text.strip())
    except ValueError: return r.status_code, r.text[:500]
with TestClient(app) as c:
    n = sum(r["arm"] == label and "load" in r for r in rows); up = E.get("HUB_UP", "1") == "1"
    for at, step in enumerate(plan):
        if step == "off":
            print("unload", ask(c, "POST", "/images/unload")[0], flush=True)
            if E.get("HUB_PID"): os.kill(int(E["HUB_PID"]), signal.SIGTERM); time.sleep(0.5)
            else: E["BLOCK"] = "1"
            up = False; continue
        if step == "wait":
            a = len(hub_lines()); b = len(seen); time.sleep(float(E.get("CHECK_WAIT", "26"))); print(label, "later check asked", len(hub_lines()) - a if HUBLOG else len(seen) - b, flush=True)
            rows.append({"arm": label, "later_check_requests": [l[1:] for l in hub_lines()[a:]] if HUBLOG else seen[b:]}); out.write_text(json.dumps(rows, indent=1)); continue
        if step == "pic":
            t = time.time(); code, g = ask(c, "POST", "/images/generate", {"prompt": "a red apple on a table", "width": 256, "height": 256, "steps": 2, "seed": 1}); row = {"arm": label, "picture": code, "seconds": round(time.time() - t, 1), "hub_up": up}
            if code == 200 and isinstance(g, dict) and g.get("images"):
                import numpy as np; from PIL import Image
                data = next(pathlib.Path(E["UNSLOTH_STUDIO_HOME"]).rglob(g["images"][0]["id"] + "*.png")).read_bytes(); a = np.asarray(Image.open(io.BytesIO(data)).convert("RGB")); (out.parent / f"{label}_{'up' if up else 'offline'}_{n}.png").write_bytes(data)
                row.update(size=list(a.shape), std=round(float(a.std()), 2), sha=__import__("hashlib").sha256(a.tobytes()).hexdigest()[:12])
            else: row["answer"] = str(g)[:600]
            print(row, flush=True); rows.append(row); out.write_text(json.dumps(rows, indent=1)); continue
        n += 1; tap(); a0 = len(hub_lines()); b0 = len(seen); t = time.time()
        pcode, p = ask(c, "POST", "/images/download-plan", body); t1 = time.time(); a1 = len(hub_lines()); b1 = len(seen)
        staged = 0
        if isinstance(p, dict) and up:  # what the page does before the load: fetch what the plan names
            for e in p.get("entries") or ():
                for f in e["files"]: huggingface_hub.hf_hub_download(e["repo_id"], f); staged += 1
        a1s, b1s = len(hub_lines()), len(seen); t1s = time.time()
        code, l = ask(c, "POST", "/images/load", body); s = {}
        while code == 200:
            _, s = ask(c, "GET", "/images/status")
            _, pr = ask(c, "GET", "/images/load-progress")
            if s.get("loaded") or (isinstance(pr, dict) and pr.get("error")) or time.time() - t > 1500: break
            time.sleep(0.05)
        t2 = time.time(); a2 = len(hub_lines()); b2 = len(seen); hub = hub_lines()[a0:a2]
        row = {"arm": label, "load": n, "pid": os.getpid(), "hub_up": up, "plan_http": pcode, "load_http": code, "loaded": bool(s.get("loaded")), "engine": s.get("engine"), "plan_s": round(t1 - t, 2), "load_s": round(t2 - t1s, 2), "stage_s": round(t1s - t1, 2), "staged_files": staged,
               "requests_plan": (a1 - a0) if HUBLOG else b1 - b0, "requests_stage": (a1s - a1) if HUBLOG else b1s - b1, "requests_load": (a2 - a1s) if HUBLOG else b2 - b1s, "client_seen": b2 - b0, "client_hosts": dict(collections.Counter(x[1] for x in seen[b0:b2])), "plan": ({k: p.get(k) for k in ("entries", "plan_failed", "incompatible_reason")} if isinstance(p, dict) else None), "list": [x[1:] for x in hub] if HUBLOG else seen[b0:b2]}
        if not s.get("loaded"): row["error"] = str((pr or {}).get("error") if code == 200 else l)[:500]
        if isinstance(p, dict) and pcode != 200: row["plan_error"] = str(p)[:300]
        print({k: v for k, v in row.items() if k not in ("list", "plan")}, flush=True); rows.append(row); out.write_text(json.dumps(rows, indent=1))
        if s.get("loaded") and plan[at + 1:at + 2] == ["load"]: print("unload", ask(c, "POST", "/images/unload")[0], flush=True)
print("done", flush=True); os._exit(0)

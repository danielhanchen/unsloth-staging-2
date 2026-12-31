"""hub22.py HOME WORK NAME : the installed candidate, chat models with a vision file on the disk (a tiny one and Qwen3.5 2B) loaded by name while the Hub is slow, silent, refuses or is gone; also with the vision file in the folder of an older commit only (#28866). Limits: every load answers with vision on; the real model names both shapes of a picture; no load waits longer than 25 s"""
import json, os, re, shutil, subprocess, sys, time, urllib.request, urllib.error, secrets, signal
from pathlib import Path
HOME, K, name = Path(sys.argv[1]), Path(sys.argv[2]), sys.argv[3]; K.mkdir(parents=True, exist_ok=True); HERE = Path(__file__).parent; WIN = os.name == "nt"; modes = os.environ.get("MODES", "normal,slow,e503,e429,silent,refused").split(","); port = 20000 + os.getpid() % 9000; hp = port + 10000
D = K / f"run_{name}"; shutil.rmtree(D, ignore_errors=True); D.mkdir(parents=True); log = D / "hub.log"
def start_hub(): return subprocess.Popen([sys.executable, str(HERE / "hub.py"), str(hp), str(log), str(K / "answers")])
hub = start_hub(); HF = K / "hf"
M = {"text": ("unsloth/Qwen3-0.6B-GGUF", "Q4_K_M"), "vision": ("ggml-org/tinygemma3-GGUF", "Q8_0"), "real": ("unsloth/Qwen3.5-2B-GGUF", "UD-Q4_K_XL")}; bad = []
env = {**os.environ, "UNSLOTH_HOME": str(HOME), "HF_HUB_CACHE": str(HF / "hub"), "HF_HOME": str(HF), "HF_ENDPOINT": f"http://127.0.0.1:{hp}", "HF_HUB_DISABLE_TELEMETRY": "1"}
for k in ("HF_TOKEN", "HF_XET_CACHE", "HUGGING_FACE_HUB_TOKEN", "HF_HUB_OFFLINE", "HF_HUB_ENABLE_HF_TRANSFER"): env.pop(k, None)
class S:
    pw = None
    def __init__(s, endpoint=None):
        s.T = None; s.f = open(D / f"studio_{name}.log", "ab"); s.p = subprocess.Popen([str(HOME / f"studio/unsloth_studio/{'Scripts' if WIN else 'bin'}/unsloth{'.exe' if WIN else ''}"), "studio", "-H", "127.0.0.1", "-p", str(port)], env={**env, **({"HF_ENDPOINT": endpoint} if endpoint else {})}, stdout=s.f, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL, start_new_session=not WIN); t = time.time()
        while s.call("/api/health", t=5)[0] != 200:
            if time.time() - t > 240 or s.p.poll() is not None: raise SystemExit("Studio did not start: " + (D / f"studio_{name}.log").read_text()[-1500:])
            time.sleep(0.5)
        if not S.pw:
            while time.time() - t < 200 and not next((HOME).rglob(".bootstrap_password"), None): time.sleep(0.5)
            o = next((HOME).rglob(".bootstrap_password")).read_text().strip(); S.pw = "Feat-" + secrets.token_urlsafe(12); s.T = s.call("/api/auth/login", {"username": "unsloth", "password": o})[1]["access_token"]; r = s.call("/api/auth/change-password", {"current_password": o, "new_password": S.pw}); assert r[0] == 200, r
        s.T = s.call("/api/auth/login", {"username": "unsloth", "password": S.pw})[1]["access_token"]
    def call(s, path, body=None, t=600):
        q = urllib.request.Request(f"http://127.0.0.1:{port}{path}", data=json.dumps(body).encode() if body is not None else None, headers={"Content-Type": "application/json", **({"Authorization": "Bearer " + s.T} if s.T else {})})
        try:
            with urllib.request.urlopen(q, timeout=t) as r: return r.status, json.loads(r.read() or b"null")
        except urllib.error.HTTPError as e: return e.code, e.read().decode(errors="replace")[:300]
        except Exception as e: return 0, repr(e)[:200]
    def stop(s):
        try: subprocess.run(["taskkill", "/F", "/T", "/PID", str(s.p.pid)], capture_output=True) if WIN else os.killpg(s.p.pid, signal.SIGTERM); s.p.wait(40)
        except Exception: s.p.kill()
def mode(m):
    for k in range(60):
        try: return urllib.request.urlopen(f"http://127.0.0.1:{hp}/_mode?m={m}", timeout=5).read()
        except OSError: time.sleep(0.5)
    raise SystemExit("the played Hub does not answer")
def load(s, kind):
    repo, q = M[kind]; n = log.stat().st_size; t = time.time(); v = s.call("/api/inference/validate", {"model_path": repo, "gguf_variant": q}); a = time.time() - t; r = s.call("/api/inference/load", {"model_path": repo, "gguf_variant": q, "is_lora": False, "max_seq_length": 1024}); b = time.time() - t - a
    V = (r[1].get("is_vision"), "--mmproj" in (L := (D / f"studio_{name}.log").read_text(errors="replace"))[L.rfind("Starting llama-server"):][:4000]) if r[0] == 200 else None
    A = ""
    if kind == "real" and r[0] == 200: z = s.call("/v1/chat/completions", {"model": "default", "messages": [{"role": "user", "content": [{"type": "text", "text": "Name the two shapes in this picture, each with its colour, from left to right. One short sentence."}, {"type": "image_url", "image_url": {"url": PIC}}]}], "temperature": 0, "max_tokens": 80, "stream": False, "enable_thinking": False}); A = (z[1]["choices"][0]["message"].get("content") or "") if z[0] == 200 else str(z)[:200]
    good = r[0] == 200 and (kind == "text" or V == (True, True)) and (kind != "real" or all(x in A.lower() for x in ("red", "blue", "circle", "square"))); wait = a + b <= 25 or not out; (good and wait) or bad.append(f"{MODE[0]} {kind}"); print("NEW", "PASS" if good and wait else "FAIL", "Hub", MODE[0], "|", kind, WHERE[0], "|", f"load {a + b:.1f} s, vision {V}", A[:120], "" if r[0] == 200 else str(r[1])[:300], flush=True)
    s.call("/api/inference/unload", {"model_path": repo}); time.sleep(0.5); asked = [l for l in log.read_text()[n:].splitlines() if re.match(r"\d", l)]; return (v[0], round(a, 1), r[0], round(b, 1), asked, f"vision {V}" if r[0] == 200 else str(r[1])[:200])
MODE = ["normal"]; WHERE = ["(nothing known yet)"]
def png():
    import struct, zlib, base64
    w, h = 384, 192; px = lambda x, y: (220, 30, 30) if (x - 96) ** 2 + (y - 96) ** 2 < 60 ** 2 else (30, 60, 220) if 230 < x < 345 and 40 < y < 152 else (255, 255, 255)
    c = lambda t, d: struct.pack(">I", len(d)) + t + d + struct.pack(">I", zlib.crc32(t + d)); raw = b"".join(b"\0" + bytes(v for x in range(w) for v in px(x, y)) for y in range(h)); return "data:image/png;base64," + base64.b64encode(b"\x89PNG\r\n\x1a\n" + c(b"IHDR", struct.pack(">IIBBBBB", w, h, 8, 2, 0, 0, 0)) + c(b"IDAT", zlib.compress(raw)) + c(b"IEND", b"")).decode()
PIC = png()
time.sleep(1.5); out = []; pwf = K / "pw"; S.pw = pwf.read_text() if pwf.exists() else None
site = next(HOME.rglob("studio/backend/core/inference/llama_cpp.py")).parents[4]
for f in (HERE / name).rglob("*.py.txt"): shutil.copyfile(f, site / f.relative_to(HERE / name).with_suffix("")); print("ARM", name, f.name, flush=True)
if not (HF / "hub").exists():
    from huggingface_hub import hf_hub_download as d
    from huggingface_hub import HfApi
    for a, b in (("unsloth/Qwen3-0.6B-GGUF", "Qwen3-0.6B-Q4_K_M.gguf"), ("ggml-org/tinygemma3-GGUF", "tinygemma3-Q8_0.gguf"), ("ggml-org/tinygemma3-GGUF", "mmproj-tinygemma3.gguf"), ("unsloth/Qwen3.5-2B-GGUF", "Qwen3.5-2B-UD-Q4_K_XL.gguf"), ("unsloth/Qwen3.5-2B-GGUF", "mmproj-F16.gguf")): d(a, b, cache_dir=HF / "hub")
try:
    s = S(); pwf.write_text(S.pw); mode("normal")
    for x in HOME.rglob("hub_answers"): shutil.rmtree(x)
    for k in M: print("FIRST", k, load(s, k), flush=True)
    s.stop(); keep = D / "records"; rec = next((HOME).rglob("hub_answers")); shutil.rmtree(keep, ignore_errors=True); shutil.copytree(rec, keep)
    def older(back=False):   # the vision file only in the folder of another commit, as after a new commit of the repository
        for k in ("vision", "real"):
            r = HF / "hub" / ("models--" + M[k][0].replace("/", "--")) / "snapshots"; o = r / ("0" * 40)
            if back:
                n = next(x for x in r.iterdir() if x != o); [shutil.move(str(f), str(n / f.name)) for f in o.iterdir()]; o.rmdir()
            else: n = next(iter(r.iterdir())); o.mkdir(); [shutil.move(str(f), str(o / f.name)) for f in list(n.glob("mmproj*"))]
    for WHERE[0], kinds, ms in (("", ("vision", "real"), modes), ("(vision file in another commit's folder)", ("vision", "real"), [m for m in modes if m in ("slow", "silent", "refused")])):
        if WHERE[0]: older()
        for m in ms:
            shutil.rmtree(rec, ignore_errors=True); s = S(); MODE[0] = m; mode("normal" if m == "refused" else m); out.append(m)
            if m == "refused": hub.kill(); hub.wait()   # same address, nothing listens
            for k in kinds: load(s, k)
            if m == "refused": hub = start_hub(); time.sleep(1.5)
            mode("normal"); s.stop()
    older(True)
except Exception as e: import traceback; traceback.print_exc(); bad.append(repr(e)[:200]); print("NEW FAIL the script", repr(e)[:300], flush=True)
finally:
    try: s.stop()
    except Exception: pass
    hub.kill(); (D / "out.json").write_text(json.dumps(out)); print("NEW RESULT", "FAIL %s" % bad if bad else "PASS", flush=True); os._exit(bool(bad))

"""How long the first message of a fresh start takes: a real backend, llama-server and a tiny GGUF, typed and sent from the real page.
first_message.py --src CHECKOUT --dist DIR --home DIR --out FILE.json [--settle 40] [--secs 60] [--route /chat] [--tabs]   (backend python = this python)"""
import argparse, collections, json, os, re, socket, subprocess, sys, time, urllib.request
from pathlib import Path
import psutil
from playwright.sync_api import sync_playwright
ap = argparse.ArgumentParser(); ap.add_argument("--src", type=Path, required=True); ap.add_argument("--dist", type=Path, required=True); ap.add_argument("--home", type=Path, required=True); ap.add_argument("--out", type=Path, required=True); ap.add_argument("--settle", type=float, default=40); ap.add_argument("--secs", type=float, default=60); ap.add_argument("--route", default="/chat"); ap.add_argument("--gguf", type=Path, required=True); ap.add_argument("--type-ms", type=int, default=110); ap.add_argument("--paste", action="store_true"); ap.add_argument("--text", default="Once upon a time there was a little cat"); ap.add_argument("--browser", default="chromium"); ap.add_argument("--python", default=sys.executable); a = ap.parse_args()
home = a.home.resolve(); home.mkdir(parents=True, exist_ok=True)
with socket.socket() as k: k.bind(("127.0.0.1", 0)); port = k.getsockname()[1]
env = {k: v for k, v in os.environ.items() if not re.search("TOKEN|API_KEY|SECRET", k)}
env |= {"PYTHONPATH": os.pathsep.join([str(a.src.resolve())] + ([env["EXTRA_PATH"]] if env.get("EXTRA_PATH") else [])), "UNSLOTH_STUDIO_HOME": str(home), "UNSLOTH_HOME": str(home), "HF_HOME": str(home / "hf"), "PYTHONUTF8": "1", "UNSLOTH_DISABLE_STATS": "1", "HF_HUB_OFFLINE": "1"}
import hashlib, shutil
blob = a.gguf.read_bytes(); sha = "0" * 39 + "1"; repo = home / "hf/hub/models--ggml-org--stories260K-GGUF"; (repo / "refs").mkdir(parents=True); (repo / "snapshots" / sha).mkdir(parents=True); (repo / "blobs").mkdir(); (repo / "refs/main").write_text(sha)
(repo / "blobs" / hashlib.sha256(blob).hexdigest()).write_bytes(blob); (repo / "snapshots" / sha / "stories260K-Q8_0.gguf").write_bytes(blob)
env |= {"HOME": str(home), "USERPROFILE": str(home), "XDG_CACHE_HOME": str(home / "cache"), "LOCALAPPDATA": str(home / "local"), "HF_HUB_CACHE": str(home / "hf/hub")}
log = open(home / "server.log", "w"); srv = subprocess.Popen([a.python, str(a.src.resolve() / "studio/backend/run.py"), "--port", str(port), "--host", "127.0.0.1", "--frontend", str(a.dist.resolve())], env=env, cwd=str(home), stdout=log, stderr=subprocess.STDOUT)
base = f"http://127.0.0.1:{port}"
def post(path, body, token=None):
    r = urllib.request.Request(base + path, data=json.dumps(body).encode(), headers={"Content-Type": "application/json", **({"Authorization": f"Bearer {token}"} if token else {})}); return json.load(urllib.request.urlopen(r, timeout=120))
def procs():
    p = psutil.Process(srv.pid); return [p, *p.children(recursive=True)]
def torch_in():
    hit = False
    for p in procs():
        try: hit |= any("torch" in m.path.lower() and re.search(r"\.(so|dll|pyd|dylib)", m.path.lower()) for m in p.memory_maps())
        except (psutil.Error, AttributeError, NotImplementedError): 
            if sys.platform == "darwin": hit |= b"libtorch" in subprocess.run(["vmmap", str(p.pid)], capture_output=True).stdout
    return hit
def mem():
    t = 0
    for p in procs():
        try: t += p.memory_full_info().uss
        except psutil.Error: pass
    return round(t / 2**20, 1)
def cpu(): return sum(sum(p.cpu_times()[:2]) for p in procs() if p.is_running())
out = {"src": str(a.src), "type_ms": a.type_ms}
def get(path, token): return json.load(urllib.request.urlopen(urllib.request.Request(base + path, headers={"Authorization": f"Bearer {token}"}), timeout=60))
try:
    for _ in range(600):
        assert srv.poll() is None, (home / "server.log").read_text(errors="replace")[-2000:]
        try: urllib.request.urlopen(base + "/api/health", timeout=5).read(); break
        except Exception: time.sleep(0.5)
    pw_file = home / "auth" / ".bootstrap_password"; tok = post("/api/auth/login", {"username": "unsloth", "password": pw_file.read_text().strip()}); tok = post("/api/auth/change-password", {"current_password": pw_file.read_text().strip(), "new_password": "idle-check-pass-1"}, tok["access_token"]); T = tok["access_token"]
    print("model placed as a finished download")
    with sync_playwright() as pw:
        br = pw.chromium.launch(headless=True); ctx = br.new_context(viewport={"width": 1440, "height": 900}); asks = []
        ctx.add_init_script("(() => { const s = %s; for (const k in s) localStorage.setItem(k, s[k]); })()" % json.dumps({"unsloth_auth_token": T, "unsloth_auth_refresh_token": tok.get("refresh_token", ""), "unsloth_chat_auto_title": "false"}))
        page = ctx.new_page(); page.goto(base + a.route, wait_until="load"); page.wait_for_selector(".aui-composer-input", timeout=60000); page.wait_for_timeout(int(a.settle * 1000)); out["idle"] = {"mb": mem(), "torch": torch_in()}
        t0 = time.time(); page.on("request", lambda r: asks.append((round(time.time() - t0, 2), r.method, r.url.replace(base, "")[:90])) if re.search("detect_hardware|inference/load|chat-runs|chat/completions", r.url) else None)
        bad = []; page.on("response", lambda r: bad.append((r.status, r.request.method, r.url.replace(base, "")[:80], (r.text()[:300] if r.status >= 400 else ""))) if "/api/" in r.url and (r.status >= 400 or "validate" in r.url) else None)
        if os.environ.get("SHOT_IDLE"): page.screenshot(path=os.environ["SHOT_IDLE"])
        page.click(".aui-composer-input")
        if a.paste: page.wait_for_timeout(1200); page.keyboard.insert_text(a.text); page.wait_for_timeout(400)
        else: page.keyboard.type(a.text, delay=a.type_ms)
        page.keyboard.press("Enter"); sent = time.time(); out["typed_s"] = round(sent - t0, 2)
        page.wait_for_function("() => { const m = [...document.querySelectorAll('[data-role=\"assistant\"]')].pop(); return m && m.innerText.replace(/\\s/g, '').length > 12; }", timeout=150000); out["send_to_reply_s"] = round(time.time() - sent, 2)
        out["reply"] = page.evaluate("() => [...document.querySelectorAll('[data-role=\"assistant\"]')].pop().innerText.slice(0, 90)"); out["after"] = {"mb": mem(), "torch": torch_in()}; out["refused"] = bad[:6]; out["notice"] = page.evaluate("() => [...document.querySelectorAll('[data-sonner-toast]')].map((t) => t.innerText.slice(0, 300))");
        if "Load a model first" in out["reply"]: out["error"] = "no model was loaded: " + json.dumps([out["refused"], out["notice"]])[:900]; out.pop("send_to_reply_s")
        out["asks"] = asks[:12]
        if os.environ.get("SHOT"): page.screenshot(path=os.environ["SHOT"])
        br.close()
except Exception as e: out["error"] = f"{type(e).__name__}: {str(e)[:500]}"
finally:
    for p in reversed(procs() if srv.poll() is None else []):
        try: p.kill()
        except psutil.Error: pass
    a.out.write_text(json.dumps(out, indent=1)); print(json.dumps(out))

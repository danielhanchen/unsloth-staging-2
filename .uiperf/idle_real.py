"""What a real, idle Studio does on the welcome page: requests per minute, backend CPU, memory, and whether PyTorch got loaded.
idle_real.py --src CHECKOUT --dist DIR --home DIR --out FILE.json [--settle 40] [--secs 60] [--route /chat] [--tabs]   (backend python = this python)"""
import argparse, collections, json, os, re, socket, subprocess, sys, time, urllib.request
from pathlib import Path
import psutil
from playwright.sync_api import sync_playwright
ap = argparse.ArgumentParser(); ap.add_argument("--src", type=Path, required=True); ap.add_argument("--dist", type=Path, required=True); ap.add_argument("--home", type=Path, required=True); ap.add_argument("--out", type=Path, required=True); ap.add_argument("--settle", type=float, default=40); ap.add_argument("--secs", type=float, default=60); ap.add_argument("--route", default="/chat"); ap.add_argument("--browser", default="chromium"); ap.add_argument("--python", default=sys.executable); a = ap.parse_args()
home = a.home.resolve(); home.mkdir(parents=True, exist_ok=True)
with socket.socket() as k: k.bind(("127.0.0.1", 0)); port = k.getsockname()[1]
env = {k: v for k, v in os.environ.items() if not re.search("TOKEN|API_KEY|SECRET", k)}
env |= {"PYTHONPATH": os.pathsep.join([str(a.src.resolve())] + ([env["EXTRA_PATH"]] if env.get("EXTRA_PATH") else [])), "UNSLOTH_STUDIO_HOME": str(home), "UNSLOTH_HOME": str(home), "HF_HOME": str(home / "hf"), "PYTHONUTF8": "1", "UNSLOTH_DISABLE_STATS": "1", "HF_HUB_OFFLINE": "1"}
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
out = {"platform": sys.platform, "cores": psutil.cpu_count()}
try:
    for _ in range(600):
        assert srv.poll() is None, "the backend stopped: " + (home / "server.log").read_text(errors="replace")[-2000:]
        try: urllib.request.urlopen(base + "/api/health", timeout=5).read(); break
        except Exception: time.sleep(0.5)
    pw_file = home / "auth" / ".bootstrap_password"; tok = post("/api/auth/login", {"username": "unsloth", "password": pw_file.read_text().strip()}); tok = post("/api/auth/change-password", {"current_password": pw_file.read_text().strip(), "new_password": "idle-check-pass-1"}, tok["access_token"])
    out["before page"] = {"mb": mem(), "torch": torch_in()}; print(json.dumps({"before page": out["before page"]}), flush=True)
    with sync_playwright() as pw:
        br = pw.chromium.launch(channel=None if a.browser == "chromium" else a.browser, headless=True); ctx = br.new_context(viewport={"width": 1440, "height": 900}); seen = []; t0 = time.time()
        ctx.add_init_script("""(() => { const s = %s; for (const k in s) localStorage.setItem(k, s[k]); const f = window.fetch; window.__who = []; window.fetch = function (u) { const url = typeof u === 'string' ? u : u.url; if (/api\\/system|detect_hardware/.test(url)) window.__who.push(url + ' @ ' + new Error().stack.split('\\n').slice(2, 14).map((l) => l.trim().replace(/^at |https?:\\/\\/[^/]+\\/assets\\//g, '')).join(' < ')); return f.apply(this, arguments); }; })()""" % json.dumps({"unsloth_auth_token": tok["access_token"], "unsloth_auth_refresh_token": tok.get("refresh_token", ""), **json.loads(os.environ.get("SEED", "{}"))}))
        page = ctx.new_page(); page.on("request", lambda r: seen.append((round(time.time() - t0, 1), r.method, re.sub(r"[?].*", "?", r.url.replace(base, "")))) if "/api/" in r.url or r.resource_type == "websocket" else None)
        page.goto(base + a.route, wait_until="load"); page.wait_for_timeout(int(a.settle * 1000)); out["page"] = page.evaluate("() => ({ path: location.pathname, text: document.body.innerText.slice(0, 200), welcome: document.documentElement.hasAttribute('data-chat-welcome') })"); print(json.dumps(out["page"]), flush=True)
        out["loaded"] = {"mb": mem(), "torch": torch_in()}; first = list(seen); n = len(seen); c0, t1 = cpu(), time.time(); page.wait_for_timeout(int(a.secs * 1000)); c1, dt = cpu(), time.time() - t1
        idle = collections.Counter(f"{m} {u}" for _, m, u in seen[n:]); out["idle"] = {"mb": mem(), "torch": torch_in(), "backend_cpu_pct_of_core": round(100 * (c1 - c0) / dt, 2), "requests_per_min": round(60 * (len(seen) - n) / dt, 1), "which": idle.most_common(25)}
        out["load_requests"] = collections.Counter(f"{m} {u}" for _, m, u in first).most_common(80); out["who"] = page.evaluate("() => window.__who"); br.close()
finally:
    for p in reversed(procs() if srv.poll() is None else []):
        try: p.kill()
        except psutil.Error: pass
    a.out.write_text(json.dumps(out, indent=1))
print(json.dumps({k: v for k, v in out.items() if k != "load_requests"}, indent=1)); print("load:", ", ".join(f"{n}x {u}" for u, n in out.get("load_requests", [])))

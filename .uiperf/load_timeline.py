"""How long the first usable page takes: first visit (empty browser cache) and later visits, with the requests it waits for.
load_timeline.py --src CHECKOUT --dist DIR --home DIR --out FILE.json [--rounds 5] [--python PY]   (SRV_HOME, EXTRA_PATH as in heavy_user.py)"""
import argparse, json, os, re, socket, statistics as st, subprocess, sys, time, urllib.request
from pathlib import Path
import psutil
from playwright.sync_api import sync_playwright
ap = argparse.ArgumentParser(); A = ap.add_argument
A("--src", type=Path, required=True); A("--dist", type=Path, required=True); A("--home", type=Path, required=True); A("--out", type=Path, required=True); A("--rounds", type=int, default=5); A("--python", default=sys.executable); A("--path", default="/chat"); A("--shot", type=Path); A("--browser", default="chromium"); A("--starts", type=int, default=0, help="browser restarts with one kept profile, as a returning user has"); A("--locale", default=""); A("--slow", type=float, default=0, help="CPU slowdown factor (chromium)")
a = ap.parse_args(); home = a.home.resolve(); home.mkdir(parents=True, exist_ok=True); fake = Path(os.environ.get("SRV_HOME") or home / "user").resolve(); fake.mkdir(parents=True, exist_ok=True)
env = {k: v for k, v in os.environ.items() if not re.search("TOKEN|API_KEY|SECRET", k) and not re.match("HF_|HUGGINGFACE|XDG_|TORCH_|UNSLOTH_", k)}
env |= {"PYTHONPATH": os.pathsep.join([str(a.src.resolve()), *([os.environ["EXTRA_PATH"]] if os.environ.get("EXTRA_PATH") else [])]), "UNSLOTH_STUDIO_HOME": str(home), "UNSLOTH_HOME": str(home), "HF_HOME": str(home / "hf"), "HOME": str(fake), "USERPROFILE": str(fake), "PYTHONUTF8": "1", "UNSLOTH_DISABLE_STATS": "1", "HF_HUB_OFFLINE": "1"}
with socket.socket() as k: k.bind(("127.0.0.1", 0)); port = k.getsockname()[1]
base = f"http://127.0.0.1:{port}"; srv = subprocess.Popen([a.python, str(a.src.resolve() / "studio/backend/run.py"), "--port", str(port), "--host", "127.0.0.1", "--frontend", str(a.dist.resolve())], env=env, cwd=home, stdout=open(home / "server.log", "w"), stderr=subprocess.STDOUT)
def post(path, body, token=None): return json.load(urllib.request.urlopen(urllib.request.Request(base + path, data=json.dumps(body).encode(), headers={"Content-Type": "application/json", **({"Authorization": f"Bearer {token}"} if token else {})}), timeout=120))
def cpu(): p = psutil.Process(srv.pid); return sum(sum(q.cpu_times()[:2]) for q in [p, *p.children(recursive=True)] if q.is_running())
MARK = """(() => { performance.setResourceTimingBufferSize(5000); const m = window.__m = {}; const F = window.IDBFactory?.prototype, D = F?.databases; if (D) F.databases = function () { const n = Math.round(performance.now()); m.dbAsk ??= n; const p = D.call(this); p.then(() => { m.dbDone ??= Math.round(performance.now()); }); return p; }; const go = () => { const t = Math.round(performance.now()); const b = document.body; if (b) {
  if (!m.composer && document.querySelector('.aui-composer-input')) m.composer = t; if (!m.chats && /Chat 0 /.test(b.innerText)) m.chats = t; }
  if (!m.composer || !m.chats) setTimeout(go, 10); }; go(); })()"""
READ = """() => { const r = (x) => Math.round(x); return { ...window.__m, fcp: r(performance.getEntriesByName('first-contentful-paint')[0]?.startTime ?? 0), dom: r(performance.getEntriesByType('navigation')[0].domContentLoadedEventEnd),
  req: performance.getEntriesByType('resource').map((e) => [e.name.replace(location.origin, '').slice(0, 100), r(e.startTime), r(e.responseStart), r(e.responseEnd), e.encodedBodySize, e.transferSize]) }; }"""
out = {"platform": sys.platform, "cores": psutil.cpu_count(), "first": [], "again": []}
try:
    for _ in range(600):
        assert srv.poll() is None, (home / "server.log").read_text(errors="replace")[-2000:]
        try: urllib.request.urlopen(base + "/api/health", timeout=5).read(); break
        except Exception: time.sleep(0.3)
    pw0 = (home / "auth/.bootstrap_password").read_text().strip(); tok = post("/api/auth/login", {"username": "unsloth", "password": pw0}); tok = post("/api/auth/change-password", {"current_password": pw0, "new_password": "idle-check-pass-1"}, tok["access_token"])
    now = int(time.time() * 1000); [post("/api/chat/threads", {"id": f"chat-{i}", "title": f"Chat {i} about rivers", "modelType": "base", "modelId": "m", "createdAt": now - i * 60000, "updatedAt": now - i * 60000}, tok["access_token"]) for i in range(40)]
    with sync_playwright() as pw:
        LS = {"unsloth_auth_token": tok["access_token"], "unsloth_auth_refresh_token": tok["refresh_token"], "unsloth_chat_onboarding_done": "1", "unsloth_onboarding_done": "1", **({"unsloth_locale": a.locale} if a.locale else {})}
        for n in range(a.rounds):
            br = getattr(pw, a.browser).launch(headless=True); ctx = br.new_context(viewport={"width": 1440, "height": 900}); ctx.add_init_script("(() => { const s = %s; for (const k in s) if (!localStorage.getItem(k)) localStorage.setItem(k, s[k]); })()" % json.dumps(LS)); ctx.add_init_script(MARK)
            for kind in ("first", "again"):
                page = ctx.new_page(); c0 = cpu(); page.goto(base + a.path, wait_until="commit"); page.wait_for_function("() => window.__m?.composer && window.__m?.chats", timeout=90000); page.wait_for_timeout(5000)
                r = page.evaluate(READ); r["server_cpu_ms"] = round(1000 * (cpu() - c0)); out[kind].append(r)
                if a.shot and n == 0: a.shot.mkdir(parents=True, exist_ok=True); page.screenshot(path=str(a.shot / f"{kind}.png"))
                page.close()
            br.close()
        if a.starts:  # one kept profile: file cache and compiled code cache as after normal use
            out["start"] = []; prof = home / f"profile-{a.browser}"
            for n in range(a.starts):
                ctx = getattr(pw, a.browser).launch_persistent_context(str(prof), headless=True, viewport={"width": 1440, "height": 900}); ctx.add_init_script("(() => { const s = %s; for (const k in s) if (!localStorage.getItem(k)) localStorage.setItem(k, s[k]); })()" % json.dumps(LS)); ctx.add_init_script(MARK)
                page = ctx.pages[0] if ctx.pages else ctx.new_page()
                if a.slow and a.browser == "chromium": ctx.new_cdp_session(page).send("Emulation.setCPUThrottlingRate", {"rate": a.slow})
                c0 = cpu(); page.goto(base + a.path, wait_until="commit"); page.wait_for_function("() => window.__m?.composer && window.__m?.chats", timeout=90000); page.wait_for_timeout(4000)
                r = page.evaluate(READ); r["server_cpu_ms"] = round(1000 * (cpu() - c0)); out["start"].append(r); ctx.close()
            print("start", [(r["fcp"], r["composer"], r["chats"]) for r in out["start"]], flush=True)
    for kind in ("first", "again", "start"):
        if not out.get(kind): continue
        if kind == "start": out[kind] = out[kind][3:] or out[kind]
        rows = out[kind][1:] if len(out[kind]) > 2 else out[kind]; js = [max(q[3] for q in r["req"] if "/assets/" in q[0]) for r in rows]
        out[kind + "_median"] = {k: st.median(r[k] for r in rows) for k in ("fcp", "dom", "composer", "chats", "server_cpu_ms")} | {"spread_composer": [min(r["composer"] for r in rows), max(r["composer"] for r in rows)], "first_wave_files_done": st.median(max(q[3] for q in r["req"] if "/assets/" in q[0] and q[1] < 60) if any(q[1] < 60 and "/assets/" in q[0] for q in r["req"]) else 0 for r in rows), "requests": len(rows[-1]["req"]), "from_network": sum(q[5] > 0 for q in rows[-1]["req"])}
        print(kind, json.dumps(out[kind + "_median"]), flush=True)
finally:
    for p in reversed([psutil.Process(srv.pid), *psutil.Process(srv.pid).children(recursive=True)] if srv.poll() is None else []):
        try: p.kill()
        except psutil.Error: pass
    a.out.write_text(json.dumps(out, indent=1))

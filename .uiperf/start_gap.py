"""What a start does between the first content and the message box: DOM milestones, blocked stretches, requests. start_gap.py --src CHECKOUT --dist DIR --home DIR --out F.json [--engine webkit] [--starts 6]"""
import argparse, json, os, re, socket, statistics as st, subprocess, sys, time, urllib.request, shutil
from pathlib import Path
import psutil
from playwright.sync_api import sync_playwright
ap = argparse.ArgumentParser(); A = ap.add_argument; A("--src", type=Path, required=True); A("--dist", type=Path, required=True); A("--home", type=Path, required=True); A("--out", type=Path, required=True); A("--engine", default="webkit"); A("--starts", type=int, default=6); A("--python", default=sys.executable); a = ap.parse_args()
home = a.home.resolve(); shutil.rmtree(home, ignore_errors=True); (home / "user").mkdir(parents=True); src = a.src.resolve()
env = {k: v for k, v in os.environ.items() if not re.search("TOKEN|API_KEY|SECRET", k) and not re.match("HF_|HUGGINGFACE|XDG_|TORCH_|UNSLOTH_", k)} | {"PYTHONPATH": os.pathsep.join([str(src), os.environ.get("EXTRA_PATH", "")]), "UNSLOTH_STUDIO_HOME": str(home), "UNSLOTH_HOME": str(home), "HF_HOME": str(home / "hf"), "HOME": str(home / "user"), "USERPROFILE": str(home / "user"), "PYTHONUTF8": "1", "UNSLOTH_DISABLE_STATS": "1", "HF_HUB_OFFLINE": "1"}
with socket.socket() as k: k.bind(("127.0.0.1", 0)); port = k.getsockname()[1]
base = f"http://127.0.0.1:{port}"; srv = subprocess.Popen([a.python, str(src / "studio/backend/run.py"), "--port", str(port), "--host", "127.0.0.1", "--frontend", str(a.dist.resolve())], env=env, cwd=home, stdout=open(home / "server.log", "w"), stderr=subprocess.STDOUT)
def post(p, b, t=None): return json.load(urllib.request.urlopen(urllib.request.Request(base + p, data=json.dumps(b).encode(), headers={"Content-Type": "application/json", **({"Authorization": f"Bearer {t}"} if t else {})}), timeout=120))
MARK = """(() => { const m = window.__g = { blocked: [], seen: {}, dom: [], timers: [] }; let last = performance.now(); try { performance.setResourceTimingBufferSize(5000); } catch {}
 const ch = new MessageChannel(); ch.port1.onmessage = () => { const n = performance.now(); if (n - last > 40) m.blocked.push([Math.round(last), Math.round(n - last)]); last = n; if (n < 6000) ch.port2.postMessage(0); }; ch.port2.postMessage(0);
 const marks = { root: '#root > *', sidebar: '[data-sidebar=sidebar], aside', composer: '.aui-composer-input', chats: null }; let size = 0;
 const look = () => { const n = Math.round(performance.now()); for (const k in marks) if (!m.seen[k] && (k === 'chats' ? /Chat 0 /.test(document.body?.innerText || '') : document.querySelector(marks[k]))) m.seen[k] = n; const c = document.getElementsByTagName('*').length; if (Math.abs(c - size) > 25) { m.dom.push([n, c]); size = c; } if (n < 6000) setTimeout(look, 8); }; look();
 const so = window.setTimeout; window.setTimeout = function (f, d, ...r) { if (d >= 100 && performance.now() < 3000) m.timers.push([Math.round(performance.now()), d, (new Error().stack || '').split('\\n').slice(1, 3).join(' < ').replace(/https?:\\/\\/[^/]+\\/assets\\//g, '').slice(0, 150)]); return so.call(window, f, d, ...r); };
 m.idle = typeof window.requestIdleCallback; })()"""
out = []
try:
    for _ in range(600):
        try: urllib.request.urlopen(base + "/api/health", timeout=5).read(); break
        except Exception: time.sleep(0.3)
    p0 = (home / "auth/.bootstrap_password").read_text().strip(); t = post("/api/auth/login", {"username": "unsloth", "password": p0}); t = post("/api/auth/change-password", {"current_password": p0, "new_password": "idle-check-pass-1"}, t["access_token"]); now = int(time.time() * 1000)
    for i in range(40): post("/api/chat/threads", {"id": f"chat-{i}", "title": f"Chat {i} about rivers", "modelType": "base", "modelId": "m", "createdAt": now - i * 60000, "updatedAt": now - i * 60000}, t["access_token"])
    with sync_playwright() as pw:
        LS = {"unsloth_auth_token": t["access_token"], "unsloth_auth_refresh_token": t["refresh_token"], "unsloth_chat_onboarding_done": "1", "unsloth_onboarding_done": "1"}
        for n in range(a.starts):
            ctx = getattr(pw, a.engine).launch_persistent_context(str(home / "profile"), headless=True, viewport={"width": 1440, "height": 900}); ctx.add_init_script("(() => { const s = %s; for (const k in s) if (!localStorage.getItem(k)) localStorage.setItem(k, s[k]); })()" % json.dumps(LS)); ctx.add_init_script(MARK)
            page = ctx.pages[0] if ctx.pages else ctx.new_page(); page.goto(base + "/chat", wait_until="commit"); page.wait_for_timeout(6500)
            out.append(page.evaluate("() => ({ ...window.__g, fcp: Math.round(performance.getEntriesByName('first-contentful-paint')[0]?.startTime ?? 0), req: performance.getEntriesByType('resource').map((e) => [e.name.replace(location.origin, '').slice(0, 70), Math.round(e.startTime), Math.round(e.responseEnd)]) })")); ctx.close()
finally:
    for p in [*psutil.Process(srv.pid).children(recursive=True), psutil.Process(srv.pid)]:
        try: p.kill()
        except psutil.Error: pass
a.out.write_text(json.dumps(out)); r = out[-1]; med = lambda f: st.median(f(x) for x in out[2:])
print(a.engine, "fcp", med(lambda x: x["fcp"]), {k: med(lambda x: x["seen"].get(k, 9999)) for k in r["seen"]}, "requestIdleCallback:", r["idle"]); print("blocked", r["blocked"][:20]); print("dom", r["dom"][:20]); end = r["seen"].get("composer", 3000)
print("timers started before the message box:"); [print("  ", x) for x in r["timers"] if x[0] < end][:25]
print("requests before the message box:"); [print("  ", q[1], q[2], q[0]) for q in sorted(r["req"], key=lambda q: q[1]) if q[1] < end]

"""Does opening and closing search or the Library again and again leave anything behind? (rest as heavy_user.py)\nHow Studio feels with a lot in it: the real server, filled with chats, projects, pictures and files; time, work and traffic per page.
heavy_user.py --src CHECKOUT --dist DIR --home DIR --out FILE.json --chats 3000 [--msgs 6 --projects 60 --images 1500 --files 1500] [--shots DIR]"""
import argparse, collections, json, os, random, re, socket, sqlite3, subprocess, sys, time, urllib.request
from pathlib import Path
import psutil
ap = argparse.ArgumentParser(); A = ap.add_argument
A("--src", type=Path, required=True); A("--dist", type=Path); A("--home", type=Path, required=True); A("--out", type=Path); A("--chats", type=int, default=3000); A("--msgs", type=int, default=6); A("--projects", type=int, default=60); A("--images", type=int, default=1500); A("--files", type=int, default=1500); A("--shots", type=Path); A("--browser", default="chromium"); A("--python", default=sys.executable); A("--seed-only", action="store_true"); A("--profile", action="store_true"); A("--only", default=""); a = ap.parse_args()
home = a.home.resolve(); home.mkdir(parents=True, exist_ok=True); backend = str(a.src.resolve() / "studio/backend")
env = {k: v for k, v in os.environ.items() if not re.search("TOKEN|API_KEY|SECRET", k)}
env |= {"PYTHONPATH": os.pathsep.join([str(a.src.resolve()), *([os.environ["EXTRA_PATH"]] if os.environ.get("EXTRA_PATH") else [])]), "UNSLOTH_STUDIO_HOME": str(home), "UNSLOTH_HOME": str(home), "HF_HOME": str(home / "hf"), "PYTHONUTF8": "1", "UNSLOTH_DISABLE_STATS": "1", "HF_HUB_OFFLINE": "1"}
WORDS = "river harbour engine garden silver window letter market bridge castle mountain copper forest signal paper voyage lantern theory pocket winter summer dataset gradient kernel matrix tokens layer prompt answer".split()
if a.seed_only:
    sys.path.insert(0, backend); from storage import studio_db, library_db; from core.inference import image_gallery; from core import library; from PIL import Image
    r = random.Random(7); say = lambda n: " ".join(r.choice(WORDS) for _ in range(n)); now = int(time.time() * 1000); H = 3600_000
    for i in range(a.projects): studio_db.upsert_chat_project({"id": f"proj-{i}", "name": f"Project {say(2)} {i}", "instructions": None, "archived": False, "createdAt": now - i * H, "updatedAt": now - i * H})
    studio_db.upsert_chat_thread({"id": "seed", "title": "seed", "modelType": "base", "modelId": "m", "archived": False, "createdAt": now, "updatedAt": now}); studio_db.sync_chat_messages("seed", [{"id": "seed-m", "threadId": "seed", "parentId": None, "role": "user", "content": [{"type": "text", "text": "x"}], "createdAt": now}])
    db = sqlite3.connect(studio_db.studio_db_path() if hasattr(studio_db, "studio_db_path") else home / "studio.db"); db.row_factory = sqlite3.Row
    t0, m0 = dict(db.execute("select * from chat_threads where id='seed'").fetchone()), dict(db.execute("select * from chat_messages where id='seed-m'").fetchone())
    def put(table, rows): keys = list(rows[0]); db.executemany(f"insert into {table} ({','.join(keys)}) values ({','.join('?' * len(keys))})", [[x[k] for k in keys] for x in rows])
    T, M = [], []
    for i in range(a.chats):
        at = now - i * H // 2; T.append({**t0, "id": f"chat-{i}", "title": f"Chat {i} about {say(3)}", "project_id": f"proj-{i % a.projects}" if a.projects and i % 4 == 0 else None, "created_at": at - H, "updated_at": at}); prev = None
        for j in range(a.msgs):
            user = j % 2 == 0; M.append({**m0, "id": f"c{i}m{j}", "thread_id": f"chat-{i}", "parent_id": prev, "role": "user" if user else "assistant", "content_json": json.dumps([{"type": "text", "text": say(20 if user else 220)}]), "created_at": at - H + j * 1000}); prev = f"c{i}m{j}"
    put("chat_threads", T); put("chat_messages", M); db.execute("delete from chat_threads where id='seed'"); db.commit(); db.close()
    if a.images:
        for i in range(a.images):
            im = Image.linear_gradient("L").resize((512, 512)); im = Image.merge("RGB", (im.rotate(90 * (i % 4)), im, Image.new("L", im.size, i % 256))); image_gallery.save(im, {"prompt": f"{say(12)} {i}", "width": 512, "height": 512, "seed": i, "steps": 8, "guidance": 1.0, "created_at": time.time(), "model": "test/model"})
    for i in range(a.files):
        body = say(120).encode(); uid = f"{i:032x}"; library_db.insert_upload(uid, f"{say(2)} {i}.txt".replace(" ", "-"), "text/plain", len(body)); (library.uploads_dir() / uid).write_bytes(body)
    print("seeded", len(T), "chats", len(M), "messages"); sys.exit(0)
from playwright.sync_api import sync_playwright
t = time.time(); r = subprocess.run([a.python, str(Path(__file__).resolve()), "--src", str(a.src), "--home", str(home), "--seed-only", *(x for k in ("chats", "msgs", "projects", "images", "files") for x in (f"--{k}", str(getattr(a, k))))], env={**env, "PYTHONPATH": os.pathsep.join([backend, env["PYTHONPATH"]])}, capture_output=True, text=True); print(r.stdout[-300:], r.stderr[-1500:] if r.returncode else "", f"{time.time() - t:.0f}s", flush=True); assert r.returncode == 0
with socket.socket() as k: k.bind(("127.0.0.1", 0)); port = k.getsockname()[1]
log = open(home / "server.log", "w"); srv = subprocess.Popen([a.python, backend + "/run.py", "--port", str(port), "--host", "127.0.0.1", "--frontend", str(a.dist.resolve())], env=env, cwd=str(home), stdout=log, stderr=subprocess.STDOUT); base = f"http://127.0.0.1:{port}"
def post(path, body, token=None, method="POST"):
    q = urllib.request.Request(base + path, data=json.dumps(body).encode(), headers={"Content-Type": "application/json", **({"Authorization": f"Bearer {token}"} if token else {})}, method=method); return json.load(urllib.request.urlopen(q, timeout=120))
def procs(): p = psutil.Process(srv.pid); return [p, *p.children(recursive=True)]
def cpu(): return sum(sum(p.cpu_times()[:2]) for p in procs() if p.is_running())
out = {"platform": sys.platform, "cores": psutil.cpu_count(), "size": {k: getattr(a, k) for k in ("chats", "msgs", "projects", "images", "files")}, "steps": {}}
PROBE = """(() => { window.__last = performance.now(); window.__long = []; const root = document; const go = () => { new MutationObserver(() => { window.__last = performance.now(); }).observe(document.documentElement, { subtree: true, childList: true, characterData: true }); }; document.documentElement ? go() : addEventListener('DOMContentLoaded', go);
  try { new PerformanceObserver((l) => { for (const e of l.getEntries()) window.__long.push([Math.round(e.startTime), Math.round(e.duration)]); }).observe({ entryTypes: ['longtask'] }); } catch {} })()"""
try:
    for _ in range(600):
        assert srv.poll() is None, "the backend stopped: " + (home / "server.log").read_text(errors="replace")[-2000:]
        try: urllib.request.urlopen(base + "/api/health", timeout=5).read(); break
        except Exception: time.sleep(0.5)
    pw0 = (home / "auth" / ".bootstrap_password").read_text().strip(); tok = post("/api/auth/login", {"username": "unsloth", "password": pw0}); tok = post("/api/auth/change-password", {"current_password": pw0, "new_password": "idle-check-pass-1"}, tok["access_token"])
    with sync_playwright() as pw:
        br = pw.chromium.launch(channel=None if a.browser == "chromium" else a.browser, headless=True); ctx = br.new_context(viewport={"width": 1440, "height": 900})
        LS = {"unsloth_auth_token": tok["access_token"], "unsloth_auth_refresh_token": tok["refresh_token"], "unsloth_chat_onboarding_done": "1", "unsloth_onboarding_done": "1"}
        ctx.add_init_script("(() => { const s = %s; for (const k in s) if (!localStorage.getItem(k)) localStorage.setItem(k, s[k]); })()" % json.dumps(LS)); ctx.add_init_script(PROBE)
        page = ctx.new_page(); cdp = ctx.new_cdp_session(page); cdp.send("Performance.enable"); cdp.send("Network.enable"); net = []; url = {}; opened = {}
        cdp.on("Network.requestWillBeSent", lambda e: url.__setitem__(e["requestId"], (e["request"]["method"], re.sub(r"[?].*", "?", e["request"]["url"].replace(base, "")))) or opened.__setitem__(e["requestId"], time.time()))
        def done(e):
            opened.pop(e["requestId"], None); m, u = url.get(e["requestId"], ("?", "?")); net.append((time.time(), m, u, e.get("encodedDataLength", 0)))
        cdp.on("Network.loadingFinished", done); cdp.on("Network.loadingFailed", done)
        def metrics(): return {m["name"]: m["value"] for m in cdp.send("Performance.getMetrics")["metrics"]}
        def route(p): return lambda: page.evaluate("(p) => { history.pushState({}, '', p); dispatchEvent(new PopStateEvent('popstate', { state: {} })); }", p)
        def count():
            for _ in range(4): cdp.send("HeapProfiler.collectGarbage"); page.wait_for_timeout(150)
            m = metrics(); return {"nodes": int(m["Nodes"]), "listeners": int(m["JSEventListeners"]), "heap_mb": round(m["JSHeapUsedSize"] / 2**20, 2)}
        page.goto(base + "/chat"); page.wait_for_function("() => /Chat 0 /.test(document.body.innerText)", timeout=60000); page.wait_for_timeout(4000)
        def search():
            page.keyboard.press("ControlOrMeta+k"); page.locator(".chat-search-surface").wait_for(); page.locator(".chat-search-surface [role=tab]", has_text=re.compile("^Chats$")).click(); page.wait_for_timeout(120); page.keyboard.type("river"); page.wait_for_timeout(120); page.keyboard.press("Escape"); page.wait_for_function("() => !document.querySelector('.chat-search-surface')"); page.wait_for_timeout(350)
        def library():
            route("/library?show=all")(); page.wait_for_function("() => /txt/.test(document.querySelector('main')?.innerText || '')"); page.wait_for_timeout(250); route("/chat")(); page.wait_for_function("() => !!document.querySelector('.aui-composer-input')"); page.wait_for_timeout(350)
        for name, act in (("search", search), ("library", library)):
            for _ in range(5): act()
            rows = [count()]
            for _ in range(4):
                for _ in range(10): act()
                rows.append(count())
            out["steps"][name] = rows; print(json.dumps({name: rows}), flush=True)
        br.close()
finally:
    for p in reversed(procs() if srv.poll() is None else []):
        try: p.kill()
        except psutil.Error: pass
    a.out and a.out.write_text(json.dumps(out, indent=1))

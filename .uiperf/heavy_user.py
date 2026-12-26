"""How Studio feels with a lot in it: the real server, filled with chats, projects, pictures and files; time, work and traffic per page.
heavy_user.py --src CHECKOUT --dist DIR --home DIR --out FILE.json --chats 3000 [--msgs 6 --projects 60 --images 1500 --files 1500] [--shots DIR]"""
import argparse, collections, json, os, random, re, socket, sqlite3, subprocess, sys, time, urllib.request
from pathlib import Path
import psutil
ap = argparse.ArgumentParser(); A = ap.add_argument
A("--src", type=Path, required=True); A("--dist", type=Path); A("--home", type=Path, required=True); A("--out", type=Path); A("--chats", type=int, default=3000); A("--msgs", type=int, default=6); A("--projects", type=int, default=60); A("--images", type=int, default=1500); A("--files", type=int, default=1500); A("--shots", type=Path); A("--browser", default="chromium"); A("--python", default=sys.executable); A("--seed-only", action="store_true"); A("--profile", action="store_true"); A("--only", default=""); a = ap.parse_args()
home = a.home.resolve(); home.mkdir(parents=True, exist_ok=True); backend = str(a.src.resolve() / "studio/backend")
env = {k: v for k, v in os.environ.items() if not re.search("TOKEN|API_KEY|SECRET", k)}
env |= {"PYTHONPATH": os.pathsep.join([str(a.src.resolve()), *([os.environ["EXTRA_PATH"]] if os.environ.get("EXTRA_PATH") else [])]), "UNSLOTH_STUDIO_HOME": str(home), "UNSLOTH_HOME": str(home), "HF_HOME": str(home / "hf"), "PYTHONUTF8": "1", "UNSLOTH_DISABLE_STATS": "1", "HF_HUB_OFFLINE": "1"}
if os.environ.get("SRV_HOME"):  # as on a computer with no downloaded models
    env = {k: v for k, v in env.items() if k in ("HF_HOME", "HF_HUB_OFFLINE") or not re.match("HF_|HUGGINGFACE|XDG_|TORCH_|UNSLOTH_COMPILE", k)} | {"HOME": os.environ["SRV_HOME"], "USERPROFILE": os.environ["SRV_HOME"]}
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
log = open(home / "server.log", "w"); srv = subprocess.Popen([*(os.environ["SRV_WRAP"].split() if os.environ.get("SRV_WRAP") else []), a.python, backend + "/run.py", "--port", str(port), "--host", "127.0.0.1", "--frontend", str(a.dist.resolve())], env=env, cwd=str(home), stdout=log, stderr=subprocess.STDOUT); base = f"http://127.0.0.1:{port}"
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
        ctx.add_init_script("""(() => { const go = () => { if (!window.__composer && document.querySelector('.aui-composer-input')) window.__composer = Math.round(performance.now()); if (!window.__chats && /Chat 0 /.test(document.body?.innerText || '')) window.__chats = Math.round(performance.now()); if (!window.__composer || !window.__chats) setTimeout(go, 15); }; go(); })()"""); page = ctx.new_page(); cdp = ctx.new_cdp_session(page); cdp.send("Performance.enable"); cdp.send("Network.enable"); net = []; url = {}; opened = {}
        cdp.on("Network.requestWillBeSent", lambda e: url.__setitem__(e["requestId"], (e["request"]["method"], re.sub(r"[?].*", "?", e["request"]["url"].replace(base, "")))) or opened.__setitem__(e["requestId"], time.time()))
        def done(e):
            opened.pop(e["requestId"], None); m, u = url.get(e["requestId"], ("?", "?")); net.append((time.time(), m, u, e.get("encodedDataLength", 0)))
        cdp.on("Network.loadingFinished", done); cdp.on("Network.loadingFailed", done)
        def metrics(): return {m["name"]: m["value"] for m in cdp.send("Performance.getMetrics")["metrics"]}
        def step(name, act, ready, quiet=1200, cap=45, fresh=False):
            if a.only and not re.search(a.only, name): return
            n0, c0, b0, t0 = len(net), None if fresh else metrics(), cpu(), time.time(); p0 = 0 if fresh else page.evaluate("() => { window.__long.length = 0; return performance.now(); }")
            if a.profile: cdp.send("Profiler.enable"); cdp.send("Profiler.start")
            act(); err = None
            try: page.wait_for_function(ready, timeout=cap * 1000, polling=30); first = time.time() - t0
            except Exception as e: first, err = None, f"{type(e).__name__}: {str(e)[:160]}"
            stop = time.time() + cap
            while time.time() < stop:
                page.wait_for_timeout(150); busy = [i for i, s in opened.items() if "/api/" in url[i][1] and time.time() - s < 20 and not re.search("stream|events|watch|revision", url[i][1])]
                if not busy and page.evaluate("() => performance.now() - window.__last") > quiet: break
            settled = page.evaluate("() => window.__last") - p0; c1 = metrics(); g = lambda k: round((c1[k] - (c0[k] if c0 else 0)) * 1000)
            traffic = collections.defaultdict(lambda: [0, 0])
            for _, m, u, z in net[n0:]:
                if "/api/" in u: traffic[f"{m} {re.sub('chat-[0-9]+|proj-[0-9]+|[0-9a-f]{32}', 'ID', u)}"][0] += 1; traffic[f"{m} {re.sub('chat-[0-9]+|proj-[0-9]+|[0-9a-f]{32}', 'ID', u)}"][1] += z
            row = dict(first_ms=first and round(first * 1000), settled_ms=round(settled), page_cpu_ms=g("TaskDuration"), script_ms=g("ScriptDuration"), style_layout_ms=g("RecalcStyleDuration") + g("LayoutDuration"), longest_ms=max([d for _, d in page.evaluate("() => window.__long")] or [0]), nodes=page.evaluate("() => document.querySelectorAll('*').length"), server_cpu_ms=round((cpu() - b0) * 1000), requests=sum(v[0] for v in traffic.values()), kb=round(sum(v[1] for v in traffic.values()) / 1024), top=sorted(((k, *v) for k, v in traffic.items()), key=lambda x: -x[2])[:6])
            if err: row["error"] = err
            if a.profile:
                prof = cdp.send("Profiler.stop")["profile"]; dt = prof["timeDeltas"]; own = collections.Counter(); node = {x["id"]: x for x in prof["nodes"]}
                for i, s in enumerate(prof["samples"]): f = node[s]["callFrame"]; own[f"{f['functionName'] or '?'} {f['url'].rsplit('/', 1)[-1]}:{f['lineNumber'] + 1}"] += dt[i] / 1000 if i < len(dt) else 0
                row["profile"] = [(k, round(v)) for k, v in own.most_common(30) if not k.startswith(("(idle)", "(program)"))]
            if a.shots: a.shots.mkdir(parents=True, exist_ok=True); page.screenshot(path=str(a.shots / f"{a.chats}_{name.replace(' ', '_')}.png"))
            out["steps"][name] = row; print(json.dumps({name: row}), flush=True); a.out.write_text(json.dumps(out, indent=1))
        def route(p): return lambda: page.evaluate("(p) => { history.pushState({}, '', p); dispatchEvent(new PopStateEvent('popstate', { state: {} })); }", p)
        main = "(n) => document.querySelectorAll('main *, [role=main] *').length"
        step("load", lambda: page.goto(base + "/chat", wait_until="commit"), "() => !!document.querySelector('.aui-composer-input') && /Chat 0 /.test(document.body.innerText)", fresh=True)
        if os.environ.get("TIMELINE"):  # which request the first usable page waits for
            out["timeline"] = page.evaluate("""() => { const r = (x) => Math.round(x); const paint = Object.fromEntries(performance.getEntriesByType('paint').map((e) => [e.name, r(e.startTime)])); const nav = performance.getEntriesByType('navigation')[0];
              return { paint, html: [r(nav.responseStart), r(nav.responseEnd)], composer: window.__composer, chats: window.__chats, requests: performance.getEntriesByType('resource').map((e) => [e.name.replace(location.origin, '').slice(0, 90), r(e.startTime), r(e.responseStart), r(e.responseEnd), e.encodedBodySize]) }; }""")
        page.wait_for_timeout(4000)
        step("open search", lambda: page.keyboard.press("ControlOrMeta+k"), "() => { const d = document.querySelector('.chat-search-surface'); return !!d && /(Chat [0-9]+ about|[.]txt)/.test(d.innerText); }")
        step("type in search", lambda: page.keyboard.type("harbour", delay=60), "() => document.querySelector('.chat-search-surface input')?.value === 'harbour'")
        step("clear search", lambda: page.locator(".chat-search-surface input").fill(""), "() => document.querySelector('.chat-search-surface input')?.value === ''")
        for tab, pat in (("Chats", "Chat [0-9]+ about"), ("Files", "[.]txt")):
            step(f"search {tab} tab", lambda: page.locator(".chat-search-surface").get_by_role("tab", name=tab).or_(page.locator(".chat-search-surface button", has_text=re.compile(f"^{tab}$"))).first.click(), "() => /%s/.test(document.querySelector('.chat-search-surface')?.innerText || '')" % pat)
            step(f"type in {tab} tab", lambda: page.keyboard.type("har", delay=60), "() => document.querySelector('.chat-search-surface input')?.value === 'har'")
            step(f"arrow down 10x in {tab} tab", lambda: [page.keyboard.press("ArrowDown", delay=30) for _ in range(10)], "() => true")
            step(f"hover 10 rows in {tab} tab", lambda: [page.mouse.move(700 + i, 330 + 38 * (i % 8)) for i in range(10)], "() => true")
            step(f"clear in {tab} tab", lambda: page.locator(".chat-search-surface input").fill(""), "() => document.querySelector('.chat-search-surface input')?.value === ''")
        step("close search", lambda: page.keyboard.press("Escape"), "() => !document.querySelector('.chat-search-surface')")
        step("open search again", lambda: page.keyboard.press("ControlOrMeta+k"), "() => { const d = document.querySelector('.chat-search-surface'); return !!d && /(Chat [0-9]+ about|[.]txt)/.test(d.innerText); }")
        page.keyboard.press("Escape"); page.wait_for_timeout(1000)
        step("open a chat", lambda: page.get_by_text(re.compile(r"^Chat 1 about")).first.click(), "() => /chat-1(?![0-9])/.test(location.href) && document.querySelectorAll('[data-role=assistant], .aui-assistant-message-root').length > 0")
        step("change elsewhere", lambda: post("/api/chat/threads", {"id": "other-device", "title": "Chat from the phone", "modelType": "base", "modelId": "m", "createdAt": int(time.time() * 1000), "updatedAt": int(time.time() * 1000)}, tok["access_token"]) and post("/api/chat/threads/other-device/messages/od1", {"id": "od1", "threadId": "other-device", "role": "user", "content": [{"type": "text", "text": "hello"}], "createdAt": int(time.time() * 1000)}, tok["access_token"], "PUT"), "() => /Chat from the phone/.test(document.body.innerText)")
        def library():
            step("library all: back to the window", lambda: page.evaluate("() => { window.dispatchEvent(new Event('focus')); }"), "() => true")
            box = "main [role=checkbox]"
            step("library all: select a card", lambda: page.evaluate("(q) => document.querySelectorAll(q)[1].click()", box), "() => document.querySelectorAll('main [role=checkbox][data-state=checked], main [role=checkbox][aria-checked=true]').length === 1")
            step("library all: select another", lambda: page.evaluate("(q) => document.querySelectorAll(q)[4].click()", box), "() => document.querySelectorAll('main [role=checkbox][aria-checked=true]').length === 2")
            step("library all: deselect", lambda: page.keyboard.press("Escape"), "() => document.querySelectorAll('main [role=checkbox][aria-checked=true]').length === 0")
            if a.only and not re.search(a.only, "library all: type a search"): return
            page.locator("main input[placeholder*='earch']").first.click()
            step("library all: type a search", lambda: page.keyboard.type("river", delay=60), "() => [...document.querySelectorAll('main input')].some((i) => i.value === 'river')")
            step("library all: clear the search", lambda: page.locator("main input[placeholder*='earch']").first.fill(""), "() => true")
        for name, p, pat in (("projects page", "/projects", "Project "), ("library", "/library", r"\\.txt|Images|Files"), ("library all", "/library?show=all", r"\\.txt"), ("library again", "/library?show=suggested", r"\\.txt|Images"), ("images page", "/images", "."), ("back to the chat", "/chat", "."), ("hub", "/hub", ".")):
            step(name, route(p), f"() => location.pathname.startsWith('{p.split("?")[0]}') && new RegExp('{pat}').test(document.querySelector('main')?.innerText || document.body.innerText)")
            if name == "library all": library()
        step("settings", lambda: page.locator("[data-testid=sidebar-settings], button[aria-label=Settings], a[href='/settings']").first.click(), "() => !!document.querySelector('[role=dialog]')")
        page.keyboard.press("Escape"); route("/chat")(); page.wait_for_timeout(4000); n0, c0, m0, t0 = len(net), cpu(), metrics(), time.time(); page.wait_for_timeout(45000); dt = time.time() - t0; tr = collections.Counter(); [tr.update({f"{m} {u}": z}) for _, m, u, z in net[n0:]]
        out["idle"] = {"server_pct": round(100 * (cpu() - c0) / dt, 2), "page_pct": round(100 * (metrics()["TaskDuration"] - m0["TaskDuration"]) / dt, 2), "requests_per_min": round((len(net) - n0) * 60 / dt, 1), "kb_per_min": round(sum(tr.values()) / 1024 * 60 / dt, 1), "which": tr.most_common(8)}; print(json.dumps({"idle": out["idle"]}), flush=True); br.close()
finally:
    if os.environ.get("SRV_WRAP") and srv.poll() is None:  # the profiler writes its file once the server is gone
        for p in reversed(procs()[1:]): p.kill()
        srv.wait(60)
    for p in reversed(procs() if srv.poll() is None else []):
        try: p.kill()
        except psutil.Error: pass
    a.out and a.out.write_text(json.dumps(out, indent=1))

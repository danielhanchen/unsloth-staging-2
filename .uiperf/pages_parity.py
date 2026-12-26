"""Same app? Opens every page of two builds directly (real server, same data) and every Settings tab, and compares the page's HTML, every pixel and the console errors.
The first build runs twice: what differs between its own two runs is noise. pages_parity.py --src CHECKOUT --a DIST --b DIST --out DIR [--engine chromium|webkit|firefox] [--channel msedge]"""
import argparse, io, json, os, re, shutil, socket, subprocess, sys, time, urllib.request
from pathlib import Path
import psutil
from PIL import Image, ImageChops
from playwright.sync_api import sync_playwright
ap = argparse.ArgumentParser(); A = ap.add_argument
A("--src", type=Path, required=True); A("--a", type=Path, required=True); A("--b", type=Path, required=True); A("--out", type=Path, required=True); A("--engine", default="chromium"); A("--channel", default=""); A("--python", default=sys.executable); A("--only", default=""); A("--wait", type=int, default=2500, help="ms before each picture")
a = ap.parse_args(); a.out.mkdir(parents=True, exist_ok=True); out = a.out.resolve(); HEAVY = Path(__file__).parent / "heavy_user.py"
ROUTES = "/chat /studio /hub /library /images /video /audio /translate /export /projects /tasks /characters /assistants /data-recipes /api-monitor /monitor /settings /login /".split()
def env_for(home):
    e = {k: v for k, v in os.environ.items() if not re.search("TOKEN|API_KEY|SECRET", k) and not re.match("HF_|HUGGINGFACE|XDG_|TORCH_|UNSLOTH_", k)}; extra = [os.environ["EXTRA_PATH"]] if os.environ.get("EXTRA_PATH") else []; (home / "user").mkdir(parents=True, exist_ok=True)
    return e | {"PYTHONPATH": os.pathsep.join([str(a.src.resolve()), str(a.src.resolve() / "studio/backend"), *extra]), "UNSLOTH_STUDIO_HOME": str(home), "UNSLOTH_HOME": str(home), "HF_HOME": str(home / "hf"), "HOME": str(home / "user"), "USERPROFILE": str(home / "user"), "PYTHONUTF8": "1", "UNSLOTH_DISABLE_STATS": "1", "HF_HUB_OFFLINE": "1"}
seed = out / "home_seed"; shutil.rmtree(seed, ignore_errors=True); seed.mkdir()
r = subprocess.run([a.python, str(HEAVY), "--src", str(a.src), "--home", str(seed), "--seed-only", "--chats", "25", "--projects", "4", "--images", "12", "--files", "12"], env=env_for(seed), capture_output=True, text=True); print(r.stdout[-200:], r.stderr[-300:] if r.returncode else ""); assert r.returncode == 0
INIT = """(() => { Math.random = () => 0.37; const e = document.createElement('style'); e.textContent = '*{caret-color:transparent!important;animation-play-state:paused!important;transition:none!important}'; const go = () => document.head ? document.head.append(e) : setTimeout(go, 5); go();
 window.__last = 0; const w = () => { new MutationObserver(() => { window.__last = performance.now(); }).observe(document.documentElement, { subtree: true, childList: true, characterData: true }); }; document.documentElement ? w() : addEventListener('readystatechange', w, { once: true }); })()"""
HTML = r"""() => document.body.outerHTML.replace(/(radix-)?[«_:]r[_:]?[0-9a-z]+[»_:]/g, 'ID').replace(/blob:[^"')]+/g, 'BLOB').replace(/(127\.0\.0\.1|localhost):\d+/g, 'HOST').replace(/-[A-Za-z0-9_-]{8}\.(js|css|woff2|png|svg)/g, '-HASH.$1').replace(/[0-9]+([.,][0-9]+)?/g, 'N').replace(/ style=""/g, '')"""
def walk(pw, label, dist):
    home = out / f"home_{len(list(out.glob(chr(104) + "ome_[0-9]*")))}"; shutil.rmtree(home, ignore_errors=True); shutil.copytree(seed, home); got = {}
    with socket.socket() as k: k.bind(("127.0.0.1", 0)); port = k.getsockname()[1]
    base = f"http://127.0.0.1:{port}"; srv = subprocess.Popen([a.python, str(a.src.resolve() / "studio/backend/run.py"), "--port", str(port), "--host", "127.0.0.1", "--frontend", str(dist.resolve())], env=env_for(home), cwd=str(home), stdout=open(out / f"server_{label}.log", "w"), stderr=subprocess.STDOUT)
    def post(path, body, token=None): return json.load(urllib.request.urlopen(urllib.request.Request(base + path, data=json.dumps(body).encode(), headers={"Content-Type": "application/json", **({"Authorization": f"Bearer {token}"} if token else {})}), timeout=120))
    try:
        for _ in range(600):
            assert srv.poll() is None, "the backend stopped"
            try: urllib.request.urlopen(base + "/api/health", timeout=5).read(); break
            except Exception: time.sleep(0.4)
        pw0 = (home / "auth/.bootstrap_password").read_text().strip(); tok = post("/api/auth/login", {"username": "unsloth", "password": pw0}); tok = post("/api/auth/change-password", {"current_password": pw0, "new_password": "idle-check-pass-1"}, tok["access_token"])
        br = getattr(pw, a.engine).launch(headless=True, **({"channel": a.channel} if a.channel else {})); ctx = br.new_context(viewport={"width": 1440, "height": 900}, reduced_motion="reduce"); LS = {"unsloth_auth_token": tok["access_token"], "unsloth_auth_refresh_token": tok["refresh_token"], "unsloth_chat_onboarding_done": "1", "unsloth_onboarding_done": "1"}
        ctx.add_init_script("(() => { const s = %s; for (const k in s) if (!localStorage.getItem(k)) localStorage.setItem(k, s[k]); })()" % json.dumps(LS)); ctx.add_init_script(INIT)
        def shoot(page, name, errors):
            end = time.time() + 25
            while time.time() < end:
                page.wait_for_timeout(300)
                if page.evaluate("() => performance.now() - window.__last") > 1500: break
            got[name] = dict(html=page.evaluate(HTML), png=page.screenshot(animations="disabled"), errors=sorted(set(errors)), at=page.evaluate("() => location.pathname"), files=page.evaluate("() => performance.getEntriesByType('resource').filter((e) => /\\.(js|css)$/.test(e.name)).length"))
        for route in ROUTES:
            if a.only and not re.search(a.only, route): continue
            page = ctx.new_page(); errors = []; page.on("pageerror", lambda e: errors.append(str(e)[:200])); page.on("console", lambda m: m.type == "error" and errors.append(re.sub(r"[0-9]+", "N", m.text)[:200]))
            page.goto(base + route, wait_until="load"); page.wait_for_timeout(a.wait); shoot(page, route, errors)
            if route == "/settings":
                tabs = page.locator("[data-testid^=settings-tab-]:visible")
                if not tabs.count():
                    page.goto(base + "/chat", wait_until="load"); page.wait_for_timeout(2500); page.locator("[data-testid=sidebar-settings], button[aria-label=Settings], a[href='/settings']").first.click(); tabs.first.wait_for(timeout=15000); page.wait_for_timeout(1500)
                tabs = page.locator("[data-testid^=settings-tab-]:visible"); names = tabs.evaluate_all("(n) => n.map((e) => e.dataset.testid.slice(13))")
                for i, t in enumerate(names):
                    if not t: continue
                    try: tabs.nth(i).click(timeout=4000); page.wait_for_timeout(500); shoot(page, f"settings: {t[:24]}", errors)
                    except Exception as e: got[f"settings: {t[:24]}"] = dict(html=type(e).__name__, png=b"", errors=[], at="", files=0)
            page.close()
        br.close(); return got
    finally:
        for p in reversed([psutil.Process(srv.pid), *psutil.Process(srv.pid).children(recursive=True)] if srv.poll() is None else []):
            try: p.kill()
            except psutil.Error: pass
def pixels(x, y):
    if not x or not y: return -1
    p, q = (Image.open(io.BytesIO(i)).convert("RGB") for i in (x, y))
    if p.size != q.size: return -2
    d = ImageChops.difference(p, q).convert("L").point(lambda v: 255 if v > 4 else 0); return d.histogram()[255]
with sync_playwright() as pw: runs = {k: walk(pw, k, d) for k, d in (("a1", a.a), ("b", a.b), ("a2", a.a))}
rows = []; bad = 0
for name in sorted(set().union(*runs.values()), key=lambda n: list(runs["a1"]).index(n) if n in runs["a1"] else 999):
    x, y, z = (runs[k].get(name) for k in ("a1", "b", "a2"))
    if not (x and y and z): rows.append((name, "MISSING")); bad += 1; continue
    h, hn = x["html"] == y["html"] or z["html"] == y["html"], x["html"] == z["html"]; p, pn = min(pixels(x["png"], y["png"]), pixels(z["png"], y["png"])), pixels(x["png"], z["png"]); e = set(y["errors"]) - set(x["errors"]) - set(z["errors"])
    ok = (h or not hn) and (p <= max(pn, 0) * 1.5 + 60) and not e and x["at"] == y["at"]; bad += not ok; rows.append((name, "same" if ok else "DIFF", f"html {'same' if h else 'differs'} (own runs {'same' if hn else 'differ'})", f"pixels {p} (own runs {pn})", f"files {x['files']} -> {y['files']}", sorted(e)))
    if not ok:
        s = re.sub(r"[^a-z]+", "_", name.lower())
        for k, v in (("a1", x), ("b", y), ("a2", z)): (out / f"{s}_{k}.html").write_text(v["html"], encoding="utf-8"); v["png"] and (out / f"{s}_{k}.png").write_bytes(v["png"])
    if name in ("/chat", "/hub", "/studio"): [(out / f"look{name.replace('/', '_')}_{k}.png").write_bytes(v["png"]) for k, v in (("before", x), ("after", y))]
for r in rows: print("DIFF " if r[1] != "same" else "     ", *r, flush=True)
print("settings tabs compared:", sum(n.startswith("settings:") for n in runs["b"])); print(f"VERDICT {'SAME' if not bad else 'DIFFERENT'}: {len(rows) - bad} of {len(rows)} views the same"); [shutil.rmtree(h, ignore_errors=True) for h in out.glob("home_*")]

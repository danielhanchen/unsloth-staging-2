"""Same Library page? Walks two builds through the same clicks on the same files (real server, copied home) and compares the page's HTML and every pixel after each step.
library_parity.py --src CHECKOUT --a DIST --b DIST --out DIR [--files 300 --images 60] [--browser chromium] [--python PY]"""
import argparse, io, json, os, re, shutil, socket, subprocess, sys, time, urllib.request
from pathlib import Path
import psutil
from PIL import Image, ImageChops
from playwright.sync_api import sync_playwright
ap = argparse.ArgumentParser(); A = ap.add_argument
A("--src", type=Path, required=True); A("--a", type=Path, required=True); A("--b", type=Path, required=True); A("--out", type=Path, required=True); A("--files", type=int, default=300); A("--images", type=int, default=60); A("--browser", default="chromium"); A("--engine", default="chromium"); A("--python", default=sys.executable); A("--theme", default="light"); a = ap.parse_args(); a.out.mkdir(parents=True, exist_ok=True)
HEAVY = Path(__file__).parent / "heavy_user.py"; seed_home = (a.out / "home_seed").resolve(); shutil.rmtree(seed_home, ignore_errors=True); seed_home.mkdir(parents=True)
def env_for(home):
    e = {k: v for k, v in os.environ.items() if not re.search("TOKEN|API_KEY|SECRET", k)}; extra = [os.environ["EXTRA_PATH"]] if os.environ.get("EXTRA_PATH") else []
    return e | {"PYTHONPATH": os.pathsep.join([str(a.src.resolve()), str(a.src.resolve() / "studio/backend"), *extra]), "UNSLOTH_STUDIO_HOME": str(home), "UNSLOTH_HOME": str(home), "HF_HOME": str(home / "hf"), "PYTHONUTF8": "1", "UNSLOTH_DISABLE_STATS": "1", "HF_HUB_OFFLINE": "1"}
r = subprocess.run([a.python, str(HEAVY), "--src", str(a.src), "--home", str(seed_home), "--seed-only", "--chats", "20", "--projects", "3", "--images", str(a.images), "--files", str(a.files)], env=env_for(seed_home), capture_output=True, text=True); assert r.returncode == 0, r.stderr[-1500:]
def req(base, path, body, token=None, method="POST"):
    q = urllib.request.Request(base + path, data=json.dumps(body).encode(), headers={"Content-Type": "application/json", **({"Authorization": f"Bearer {token}"} if token else {})}, method=method); return json.load(urllib.request.urlopen(q, timeout=60))
HTML = r"""() => { const m = document.querySelector('main'); let h = m ? m.outerHTML : ''; const pop = [...document.querySelectorAll('[role=menu],[role=dialog],[role=alertdialog]')].map((e) => e.outerHTML).join('\n');
  return (h + pop).replace(/(radix-)?[«_:]r[_:]?[0-9a-z]+[»_:]/g, 'ID').replace(/blob:[^"')]+/g, 'BLOB').replace(/127\.0\.0\.1:\d+/g, 'HOST').replace(/ style=""/g, ''); }"""
BUSY = "() => [...document.querySelectorAll('main .animate-pulse')].some((e) => { const r = e.getBoundingClientRect(); return r.bottom > 0 && r.top < innerHeight; })"
def walk(pw, label, dist):
    home = (a.out / f"home_{label}").resolve(); shutil.rmtree(home, ignore_errors=True); shutil.copytree(seed_home, home)
    with socket.socket() as k: k.bind(("127.0.0.1", 0)); port = k.getsockname()[1]
    srv = subprocess.Popen([a.python, str(a.src.resolve() / "studio/backend/run.py"), "--port", str(port), "--host", "127.0.0.1", "--frontend", str(dist.resolve())], env=env_for(home), cwd=str(home), stdout=open(a.out / f"server_{label}.log", "w"), stderr=subprocess.STDOUT); base = f"http://127.0.0.1:{port}"; got = {}
    try:
        for _ in range(600):
            assert srv.poll() is None, "the backend stopped"
            try: urllib.request.urlopen(base + "/api/health", timeout=5).read(); break
            except Exception: time.sleep(0.5)
        pw0 = (home / "auth" / ".bootstrap_password").read_text().strip(); tok = req(base, "/api/auth/login", {"username": "unsloth", "password": pw0}); tok = req(base, "/api/auth/change-password", {"current_password": pw0, "new_password": "idle-check-pass-1"}, tok["access_token"])
        br = getattr(pw, a.engine).launch(channel=None if a.browser == "chromium" else a.browser, headless=True); ctx = br.new_context(viewport={"width": 1440, "height": 900}, reduced_motion="reduce"); LS = {"unsloth_auth_token": tok["access_token"], "unsloth_auth_refresh_token": tok["refresh_token"], "theme": a.theme}
        ctx.add_init_script("(() => { const s = %s; for (const k in s) if (!localStorage.getItem(k)) localStorage.setItem(k, s[k]); })()" % json.dumps(LS)); page = ctx.new_page(); errors = []; page.on("pageerror", lambda e: errors.append(str(e)[:200]))
        page.goto(base + "/library?show=all", wait_until="load"); box = "main [role=checkbox]"
        def settle():
            last, same, t0 = None, 0, time.time()
            while time.time() - t0 < 40:
                h = page.evaluate(HTML); same = same + 1 if h == last and not page.evaluate(BUSY) else 0; last = h
                if same >= 4: break
                page.wait_for_timeout(250)
            return last
        def step(name, act=None):
            if act: act()
            h = settle(); page.wait_for_timeout(300); got[name] = (h, page.screenshot(animations="disabled", mask=[page.locator("[data-sonner-toaster]")])); print(label, name, len(h), flush=True)
        scroll = lambda y: page.evaluate("(y) => { let e = document.querySelector('main'); while (e && !/auto|scroll/.test(getComputedStyle(e).overflowY)) e = e.parentElement; e.scrollTop = y < 0 ? e.scrollHeight : y; }", y)
        def click_box(i, shift=False): page.locator(box).nth(i).click(force=True, modifiers=["Shift"] if shift else [])
        page.wait_for_function("() => /txt/.test(document.querySelector('main')?.innerText || '')", timeout=60000)
        try: page.get_by_role("button", name="Later").first.click(timeout=4000)  # the installer card in the corner
        except Exception: pass
        page.mouse.move(720, 40); page.wait_for_timeout(300)  # park the pointer: the pop-up's button lies over a card
        step("all, grid"); step("to the bottom", lambda: scroll(-1)); step("to the middle", lambda: scroll(6000)); step("back up", lambda: scroll(0))
        page.reload(wait_until="load"); page.wait_for_function("() => /txt/.test(document.querySelector('main')?.innerText || '')", timeout=60000); step("to the bottom while it still builds", lambda: scroll(-1)); step("up again", lambda: scroll(0))
        step("one selected", lambda: click_box(2)); step("a range selected", lambda: click_box(13, True)); step("one of them taken out", lambda: click_box(6)); step("everything selected", lambda: page.keyboard.press("ControlOrMeta+a")); step("nothing selected", lambda: page.keyboard.press("Escape"))
        find = page.locator("main input[placeholder*='earch']").first
        step("search", lambda: (find.click(), page.keyboard.type("river", delay=30))); step("select in the results", lambda: click_box(1)); step("search cleared", lambda: find.fill("")); step("selection cleared", lambda: (page.mouse.click(700, 170), page.keyboard.press("Escape")))
        name = lambda: page.locator("main .group\\/library-card button[aria-label]").first.get_attribute("aria-label")
        menu = lambda i=0: (page.locator("main .group\\/library-card").nth(i).hover(), page.locator("main .group\\/library-card button[aria-haspopup=menu]").nth(i).click(force=True))
        step("a card's menu", menu); step("made a favorite", lambda: page.get_by_role("menuitem").filter(has_text=re.compile("avorite")).first.click()); step("its menu again", menu); step("menu closed", lambda: page.keyboard.press("Escape"))
        step("rename dialog", lambda: (menu(1), page.get_by_role("menuitem", name="Rename").click())); step("renamed", lambda: (page.locator("[role=dialog] input").first.fill("renamed file.txt"), page.keyboard.press("Enter")))
        lib = json.load(urllib.request.urlopen(urllib.request.Request(base + "/api/library", headers={"Authorization": f"Bearer {tok['access_token']}"}), timeout=60)); ident = sorted(i["id"] for i in lib["items"] if i["id"].startswith("upload:"))[-4]
        step("renamed on another device, window focused", lambda: (req(base, "/api/library/items", {"id": ident, "name": "from the phone.txt"}, tok["access_token"], "PATCH"), page.evaluate("() => window.dispatchEvent(new Event('focus'))"), page.wait_for_timeout(1500)))
        assert "from the phone" in got["renamed on another device, window focused"][0], "the other device's change did not show"
        step("deleted", lambda: (menu(5), page.get_by_role("menuitem", name="Delete").click(), page.wait_for_timeout(400), page.locator("[role=alertdialog] button, [role=dialog] button").filter(has_text=re.compile("^Delete$")).first.click()))
        step("list view", lambda: page.get_by_role("button", name=re.compile("[Ll]ist")).first.click()); step("list: one selected", lambda: click_box(3)); step("list: a range", lambda: click_box(9, True)); step("list: cleared", lambda: page.keyboard.press("Escape")); step("list: by size", lambda: page.locator("main button").filter(has_text=re.compile("^Size$")).first.click()); step("list: to the bottom", lambda: scroll(-1)); step("list: back up", lambda: scroll(0))
        step("grid view", lambda: page.get_by_role("button", name=re.compile("[Gg]rid")).first.click())
        for tab in ("Favorites", "Images", "Suggested", "All"): step(f"tab {tab}", lambda: page.locator("main").get_by_role("tab", name=tab).or_(page.locator("main button", has_text=re.compile(f"^{tab}$"))).first.click())
        step("a file opened", lambda: page.locator("main .group\\/library-card button[aria-label]").nth(4).click()); step("and closed", lambda: page.keyboard.press("Escape")); step("small window", lambda: page.set_viewport_size({"width": 620, "height": 800})); step("wide window", lambda: page.set_viewport_size({"width": 2200, "height": 1200}))
        got["errors"] = errors; br.close()
    finally:
        try: P = psutil.Process(srv.pid); [p.kill() for p in reversed([P, *P.children(recursive=True)])]
        except psutil.Error: pass
    return got
rows = []
with sync_playwright() as pw: R = {k: walk(pw, k, d) for k, d in (("a", a.a), ("a2", a.a), ("b", a.b))}
def cmp(x, y):
    i, j = Image.open(io.BytesIO(x[1])).convert("RGB"), Image.open(io.BytesIO(y[1])).convert("RGB")
    if i.size != j.size: return dict(html=x[0] == y[0], max="size")
    d = ImageChops.difference(i, j); return dict(html=x[0] == y[0], max=max(e[1] for e in d.getextrema()), pixels=sum(1 for p in d.convert("L").getdata() if p) if d.getbbox() else 0)
bad = 0
for name in [k for k in R["a"] if k != "errors"]:
    noise, diff = cmp(R["a"][name], R["a2"][name]), cmp(R["a"][name], R["b"][name]); ok = (diff["html"] or not noise["html"]) and (diff["max"] == 0 or (noise["max"] != "size" and diff["max"] != "size" and diff["max"] <= noise["max"])); bad += not ok; rows.append(dict(step=name, noise=noise, diff=diff, ok=ok)); print("OK  " if ok else "DIFF", name, "| main twice:", noise, "| main vs change:", diff, flush=True)
    if not ok or name in ("all, grid", "a range selected", "list: a range"):
        for k in ("a", "b"): (a.out / f"{re.sub('[^a-z]+', '_', name)}_{k}.png").write_bytes(R[k][name][1]); (a.out / f"{re.sub('[^a-z]+', '_', name)}_{k}.html").write_text(R[k][name][0])
print("page errors:", {k: v["errors"] for k, v in R.items()}); json.dump(rows, open(a.out / "library_parity.json", "w"), indent=1)
for k in ("seed", "a", "a2", "b"): shutil.rmtree(a.out / f"home_{k}", ignore_errors=True)
print(f"VERDICT {'SAME' if not bad else 'DIFFERENT'}: {len(rows) - bad} of {len(rows)} steps equal"); sys.exit(1 if bad else 0)

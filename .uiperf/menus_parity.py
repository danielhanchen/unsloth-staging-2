"""The sidebar's row menus, two builds: every step of using them by mouse, keyboard and right click must give the same menu, focus, place and picture. menus_parity.py --src S --work DIR --a DIST --b DIST [--engine chromium]"""
import argparse, io, json, re, sys, time
from pathlib import Path
from PIL import Image, ImageChops
ap = argparse.ArgumentParser(); A = ap.add_argument; A("--src"); A("--work"); A("--a"); A("--b"); A("--clean", required=True, help="seeded home, copied for every run"); A("--engine", default="chromium"); A("--python", default=sys.executable); A("--shots", type=Path); A("--keep", default="^$", help="also save the pictures of the steps matching this")
z = ap.parse_args(); T = Path(__file__).with_name("sweep.py").read_text(); G = {}
def run(dist):
    import shutil; shutil.rmtree(Path(z.work) / 'home', ignore_errors=True); shutil.copytree(z.clean, Path(z.work) / 'home')
    sys.argv = ["sweep.py", "--src", z.src, "--dist", dist, "--work", z.work, "--out", z.work + "/x.json", "--python", z.python]; g = {"__name__": "x"}
    exec(T[T.index("import argparse"):T.index("rows = []\n")].replace("Path(__file__)", f"Path({str(Path(__file__))!r})"), g); i, j = T.index("    for _ in range(900):"), T.index("    with sync_playwright()"); out = {}
    try:
        exec("\n".join(l[4:] for l in T[i:j].splitlines()), g); LS = {**g["LS"], "unsloth_sidebar_organization": json.dumps({"state": {"organizeBy": "project"}, "version": 0})}
        with g["sync_playwright"]() as pw:
            br = getattr(pw, z.engine).launch(headless=True); ctx = br.new_context(viewport={"width": 1440, "height": 900}, reduced_motion="reduce"); ctx.add_init_script("(() => { const s = %s; for (const k in s) if (!localStorage.getItem(k)) localStorage.setItem(k, s[k]); })()" % json.dumps(LS)); ctx.add_init_script("Date.now = ((o) => () => 1798200000000 + Math.floor(performance.now() / 1e9))(); Math.random = () => 0.37;" if False else "Math.random = () => 0.37;"); page = ctx.new_page(); errs = []; page.on("pageerror", lambda e: errs.append(str(e)[:160])); page.goto(g["base"] + "/chat", wait_until="load"); page.wait_for_timeout(7000)
            STATE = r"""() => { const n = (h) => h.replace(/(radix-)?[«_:]r[_:]?[0-9a-z]+[»_:]?/g, 'ID').replace(/ style="[^"]*"/g, '').replace(/ data-sweep="[^"]*"/g, ''); const L = [...document.querySelectorAll('[role=menu],[role=dialog]')].map((e) => { const r = e.getBoundingClientRect(); return [Math.round(r.x), Math.round(r.y), Math.round(r.width), Math.round(r.height), n(e.outerHTML)]; }); const f = document.activeElement; return { L, rows: window.__rows ? [...document.querySelectorAll('[data-sidebar=content] li')].map((e) => e.innerText.slice(0, 50)) : 0, top: window.__rows ? Math.round(document.querySelector('[data-sidebar=content]').scrollTop) : 0, focus: f ? f.tagName + '|' + (f.getAttribute('aria-label') || f.innerText || '').slice(0, 60) : '', open: [...document.querySelectorAll('[data-slot=sidebar-container] [data-state=open]')].map((e) => (e.getAttribute('aria-label') || e.tagName) + (e.getAttribute('aria-expanded') || '')) }; }"""
            page.set_default_timeout(5000)
            def step(name, act, wait=450):
                try: act()
                except Exception as e: print("step", name, type(e).__name__, str(e).split("waiting for")[-1][:120].replace(chr(10), " "), flush=True)
                page.wait_for_timeout(wait); out[name] = (page.evaluate(STATE), page.screenshot(animations="disabled"))
            row = lambda t: page.locator("[data-slot=sidebar-container] li", has_text=t).last; keb = lambda t: row(t).locator("button[aria-label$=options]").first; K = page.keyboard.press
            chat, other = "Chat 1 about", "Chat 2 about"; page.locator("[data-slot=sidebar-container]").get_by_text(re.compile(chat)).first.evaluate("(e) => e.scrollIntoView({ block: 'center' })"); page.wait_for_timeout(600)
            for rnd in ("first", "again"):
                step(f"{rnd} hover", lambda: row(chat).hover()); step(f"{rnd} kebab open", lambda: keb(chat).click()); step(f"{rnd} arrow down", lambda: K("ArrowDown")); step(f"{rnd} arrow down 2", lambda: K("ArrowDown"))
                for sub in ("Move to", "Sleep", "More"): step(f"{rnd} submenu {sub}", lambda: page.locator("[role=menu] [role=menuitem]", has_text=sub).first.hover(), 700)
                step(f"{rnd} submenu keyboard", lambda: K("ArrowRight")); step(f"{rnd} escape", lambda: K("Escape")); step(f"{rnd} keyboard open", lambda: (keb(chat).focus(), K("Enter"))); step(f"{rnd} type to find", lambda: K("a")); step(f"{rnd} escape 2", lambda: K("Escape"))
                step(f"{rnd} right click", lambda: row(chat).click(button="right", position={"x": 60, "y": 12})); step(f"{rnd} right submenu", lambda: page.locator("[role=menu] [role=menuitem]", has_text="Sleep").first.hover(), 700); step(f"{rnd} right click elsewhere", lambda: page.mouse.click(180, 640, button="right")); step(f"{rnd} close outside", lambda: page.mouse.click(900, 300))
                step(f"{rnd} other row", lambda: (row(other).hover(), keb(other).click())); step(f"{rnd} wheel closes", lambda: (page.mouse.move(150, 600), page.mouse.wheel(0, 300)), 700); step(f"{rnd} wheel back", lambda: page.mouse.wheel(0, -900), 700)
            def scroll(dy, n):
                page.mouse.move(150, 600)
                for _ in range(n): page.mouse.wheel(0, dy); page.wait_for_timeout(60)
            page.evaluate("() => { window.__rows = true; }")
            for n in range(1, 6): step(f"jump to the end {n}", lambda: page.evaluate("() => { const e = document.querySelector('[data-sidebar=content]'); e.scrollTop = e.scrollHeight; }"), 2500); print("rows after jump", n, len(out[f"jump to the end {n}"][0]["rows"]), flush=True)
            step("back up", lambda: scroll(-9000, 12), 900); step("list after scrolling", lambda: scroll(500, 20), 2500); step("list after more scrolling", lambda: scroll(500, 40), 3000); step("menu far down", lambda: (page.mouse.move(150, 400), page.mouse.click(150, 400, button="right"))); step("far down closed", lambda: K("Escape")); step("back at the top", lambda: scroll(-3000, 12), 900); page.evaluate("() => { window.__rows = false; }")
            step("rename dialog", lambda: (row(chat).click(button="right", position={"x": 60, "y": 12}), page.wait_for_timeout(300), page.locator("[role=menuitem]", has_text="Rename").first.click())); step("rename cancelled", lambda: K("Escape")); step("pin", lambda: (keb(other).focus(), K("Enter"), page.wait_for_timeout(300), page.locator("[role=menuitem]", has_text="Pin").first.click()), 1200); step("mark unread", lambda: (keb(chat).focus(), K("Enter"), page.wait_for_timeout(300), page.locator("[role=menuitem]", has_text="unread").first.click()), 900)
            pr = page.locator("[data-slot=sidebar-container] li", has_text=re.compile("^Project .* 0$")).first
            if pr.count(): step("project right click", lambda: pr.click(button="right", position={"x": 60, "y": 12})); step("project close", lambda: K("Escape")); step("project menu", lambda: (pr.hover(), pr.locator("button[aria-label$=options]").first.click())); step("project close 2", lambda: K("Escape"))
            else: print("no project row on screen")
            K("Escape"); [page.evaluate("async ([u, t]) => { await fetch(u, { method: 'GET', headers: { Authorization: 'Bearer ' + t } }); }", [g["base"] + "/api/chat/pins", LS["unsloth_auth_token"]])]; out["errors"] = (errs, None); br.close()
    finally:
        srv = g["srv"]
        for p in reversed([g["psutil"].Process(srv.pid), *g["psutil"].Process(srv.pid).children(recursive=True)] if srv.poll() is None else []):
            try: p.kill()
            except g["psutil"].Error: pass
    return out
a0, a1, b = run(z.a), run(z.a), run(z.b); bad = 0; norm = lambda s: re.sub(r"\d+(:\d+)?( [AP]M)?", "N", json.dumps(s))
def px(x, y):
    if x is None: return 0
    p, q = (Image.open(io.BytesIO(i)).convert("RGB") for i in (x, y)); return sum(ImageChops.difference(p, q).convert("L").histogram()[9:]) if p.size == q.size else -1
for k in a0:
    same, noise = norm(a0[k][0]) == norm(b[k][0]), norm(a0[k][0]) == norm(a1[k][0]); d, n = px(a0[k][1], b[k][1]), px(a0[k][1], a1[k][1]); menus = len(a0[k][0]["L"]) if isinstance(a0[k][0], dict) else 0; ok = (same or not noise) and d <= max(n, 0) + 12; bad += not ok
    print(f"{'ok ' if ok else 'BAD'} {k:28} menus {menus} focus {a0[k][0]['focus'][:34] if menus or isinstance(a0[k][0], dict) else a0[k][0]!s:34} html {'same' if same else 'DIFFERS'} (old against old {'same' if noise else 'differs'}) pixels {d} (noise {n})")
    if isinstance(a0[k][0], dict) and a0[k][0]["rows"]: print("    place in the list", *(f"{x[k][0]['top']} px of {len(x[k][0]['rows'])} rows" for x in (a0, a1, b)), sep=" | ")
    if (not ok or re.search(z.keep, k)) and z.shots: z.shots.mkdir(parents=True, exist_ok=True); [(z.shots / f"{k.replace(' ', '_')}_{l}.png").write_bytes(o[k][1]) for l, o in (("a", a0), ("b", b)) if o[k][1]]; (z.shots / f"{k.replace(' ', '_')}.txt").write_text(norm(a0[k][0]) + "\n\n" + norm(b[k][0]))
print("RESULT", "different steps:", bad, "of", len(a0)); sys.exit(bool(bad))

"""Cost of switching pages through the sidebar: sidebar redraws, CPU of the main thread and what the page ends as. nav_cost.py --src S --work DIR --clean HOME --dist NAME=DIR ... [--rounds 3]"""
import argparse, collections, json, re, shutil, statistics as st, sys
from pathlib import Path
ap = argparse.ArgumentParser(); A = ap.add_argument; A("--src"); A("--work"); A("--clean"); A("--dist", action="append"); A("--rounds", type=int, default=3); A("--python", default=sys.executable); z = ap.parse_args(); T = Path(__file__).with_name("sweep.py").read_text(); R = collections.defaultdict(list); END = {}
STEPS = ["Model hub", "radio:On Device", "radio:Discover", "Library", "Projects", "Images", "Train", "Scheduled", "Chat 3 about", "Chat 5 about", "New chat", "Model hub", "New chat"]
def run(name, dist):
    shutil.rmtree(Path(z.work) / "home", ignore_errors=True); shutil.copytree(z.clean, Path(z.work) / "home"); sys.argv = ["sweep.py", "--src", z.src, "--dist", dist, "--work", z.work, "--out", z.work + "/x.json", "--python", z.python]; g = {"__name__": "x"}
    exec(T[T.index("import argparse"):T.index("rows = []\n")].replace("Path(__file__)", f"Path({str(Path(__file__))!r})"), g); i, j = T.index("    for _ in range(900):"), T.index("    with sync_playwright()")
    try:
        exec("\n".join(l[4:] for l in T[i:j].splitlines()), g)
        with g["sync_playwright"]() as pw:
            br = pw.chromium.launch(headless=True); ctx = br.new_context(viewport={"width": 1440, "height": 900}); ctx.add_init_script("(() => { const s = %s; for (const k in s) if (!localStorage.getItem(k)) localStorage.setItem(k, s[k]); })()" % json.dumps(g["LS"])); page = ctx.new_page(); page.set_default_timeout(6000); errs = []; page.on("pageerror", lambda e: errs.append(str(e)[:160])); page.goto(g["base"] + "/chat", wait_until="load"); page.wait_for_timeout(8000)
            c = ctx.new_cdp_session(page); c.send("Performance.enable", {"timeDomain": "threadTicks"}); c.send("Profiler.enable"); c.send("Profiler.startPreciseCoverage", {"callCount": True, "detailed": False}); M = lambda: {x["name"]: x["value"] * 1000 for x in c.send("Performance.getMetrics")["metrics"]}
            c.send("Profiler.stopPreciseCoverage"); page.set_default_timeout(4000)
            def count():
                page.wait_for_timeout(1500)
                for _ in range(4): c.send("HeapProfiler.collectGarbage")
                d = c.send("Memory.getDOMCounters"); return d["nodes"], d["jsEventListeners"], c.send("Runtime.getHeapUsage")["usedSize"] / 1024
            page.wait_for_timeout(2500); print("sidebar:", page.evaluate("() => [...document.querySelectorAll('[data-slot=sidebar-container] a, [data-slot=sidebar-container] button')].map(e => e.innerText.trim().split('\\n')[0]).filter(Boolean).slice(0, 14)"))
            side = lambda t: page.locator("[data-slot=sidebar-container] button:visible, [data-slot=sidebar-container] a:visible", has_text=t).first.click()
            def more(t): side("More"); page.wait_for_timeout(300); page.get_by_role("menuitem", name=re.compile(t, re.I)).first.click(); page.wait_for_timeout(700)
            def trig(): return page.locator("[data-slot=select-trigger]:not([disabled]):visible, input[role=combobox]:not([disabled]):visible, main button[role=combobox]:not([disabled]):visible, main button[aria-haspopup]:not([disabled]):visible, [data-slot=sidebar-inset] button[role=combobox]:not([disabled]):visible, [data-slot=sidebar-inset] button[aria-haspopup]:not([disabled]):visible")
            def menus(limit):
                k = min(limit, trig().count()); names = []
                for x in range(k):
                    e = trig().nth(x); names.append((e.get_attribute("aria-label") or e.inner_text()).strip()[:26]); e.focus(); page.keyboard.press("Enter"); page.wait_for_timeout(350); page.keyboard.press("Escape"); page.wait_for_timeout(300)
                return names
            def loop(label, f, warm=4, rounds=12):
                try:
                    seen = None
                    for _ in range(warm): seen = f()
                    a = count()
                    for _ in range(rounds): f()
                    b = count(); print(f"{label}: per round nodes {(b[0]-a[0])/rounds:.1f} listeners {(b[1]-a[1])/rounds:.1f} heap {(b[2]-a[2])/rounds:.0f} KB | {a[0]} -> {b[0]} nodes | {seen}", flush=True)
                except Exception as e: print(label, "NOT RUN", str(e).split("\n")[0][:200], flush=True)
            def sched(): more("Scheduled"); at = page.evaluate("location.pathname"); side("New chat"); page.wait_for_timeout(500); return at
            loop("Scheduled page, there and back", sched)
            def schedm(): return menus(4)
            try: more("Scheduled"); loop("Scheduled page, its menus", schedm)
            except Exception as e: print("Scheduled menus NOT RUN", str(e)[:120])
            def dialog():
                page.get_by_role("button", name=re.compile("new task|new scheduled|create|schedule", re.I)).first.click(); page.wait_for_timeout(500); t = page.evaluate("document.querySelector('[role=dialog]')?.innerText.slice(0, 40)"); page.keyboard.press("Escape"); page.wait_for_timeout(400); return t
            loop("Scheduled page, new task window", dialog)
            side("Train"); page.wait_for_timeout(3500); print("train controls:", page.evaluate("() => { const o = {}; for (const e of document.querySelectorAll('[role=combobox],[aria-haspopup],[data-slot$=trigger]')) { if (!e.offsetParent || e.closest('[data-slot=sidebar-container]')) continue; const k = [e.tagName, e.getAttribute('role'), e.getAttribute('aria-haspopup'), e.dataset.slot, (e.getAttribute('aria-label') || e.innerText || e.placeholder || '').slice(0, 20), e.disabled ? 'off' : ''].join(' '); o[k] = 1 } return Object.keys(o).slice(0, 24) }")); loop("Train page, its menus", lambda: menus(6)); print("at", page.evaluate("location.pathname"))
            def slide():
                e = page.locator("main [role=slider]:visible, [data-slot=sidebar-inset] [role=slider]:visible").first; e.focus(); [page.keyboard.press("ArrowRight") for _ in range(5)]; [page.keyboard.press("ArrowLeft") for _ in range(5)]; page.wait_for_timeout(200); return "slider"
            loop("Train page, a slider", slide)
            def tabs():
                t = page.locator("main [role=tab]:visible, main [role=radio]:visible, [data-slot=sidebar-inset] [role=tab]:visible, [data-slot=sidebar-inset] [role=radio]:visible"); k = min(4, t.count()); n = []
                for x in range(k): n.append(t.nth(x).inner_text().strip()[:16]); t.nth(x).evaluate("e => e.click()"); page.wait_for_timeout(350)
                if k: t.nth(0).evaluate("e => e.click()"); page.wait_for_timeout(200)
                return n
            loop("Train page, its tabs", tabs)
            def chats(): [ (page.locator("[data-slot=sidebar-container] a, [data-slot=sidebar-container] button", has_text=re.compile("Chat [0-9]+ about")).nth(x).evaluate("e => e.click()"), page.wait_for_timeout(900)) for x in (0, 2) ]; at.append(page.evaluate("location.pathname + location.search")); side("New chat"); page.wait_for_timeout(400); return at[-1][:40]
            at = []; loop("two saved chats, there and back", chats)
            print(name, "page errors", errs[:2], flush=True); br.close()
    finally:
        srv = g["srv"]
        for p in reversed([g["psutil"].Process(srv.pid), *g["psutil"].Process(srv.pid).children(recursive=True)] if srv.poll() is None else []):
            try: p.kill()
            except g["psutil"].Error: pass
D = [d.split("=", 1) for d in z.dist]
for n, d in D: run(n, d)

"""Do the pages keep elements or listeners when visited again and again? pages_idem.py (options as nav_cost.py; --rounds = tours after 3 warm ones). nav_cost.py --src S --work DIR --clean HOME --dist NAME=DIR ... [--rounds 3]"""
import argparse, collections, json, re, shutil, statistics as st, sys
from pathlib import Path
ap = argparse.ArgumentParser(); A = ap.add_argument; A("--src"); A("--work"); A("--clean"); A("--dist", action="append"); A("--rounds", type=int, default=3); A("--python", default=sys.executable); z = ap.parse_args(); T = Path(__file__).with_name("sweep.py").read_text(); R = collections.defaultdict(list); END = {}; MISS = collections.Counter(); OPEN = {"Images": ["button[role=combobox]"], "Train": ["button[role=combobox]"], "New chat": ['button[data-tour="chat-model-selector"]'], "Model hub": ["button[role=combobox]"]}
STEPS = ["Model hub", "radio:On Device", "radio:Discover", "Library", "Projects", "Images", "Train", "Scheduled", "Chat 3 about", "Chat 5 about", "New chat", "Model hub", "New chat"]
def run(name, dist):
    shutil.rmtree(Path(z.work) / "home", ignore_errors=True); shutil.copytree(z.clean, Path(z.work) / "home"); sys.argv = ["sweep.py", "--src", z.src, "--dist", dist, "--work", z.work, "--out", z.work + "/x.json", "--python", z.python]; g = {"__name__": "x"}
    exec(T[T.index("import argparse"):T.index("rows = []\n")].replace("Path(__file__)", f"Path({str(Path(__file__))!r})"), g); i, j = T.index("    for _ in range(900):"), T.index("    with sync_playwright()")
    try:
        exec("\n".join(l[4:] for l in T[i:j].splitlines()), g)
        with g["sync_playwright"]() as pw:
            br = pw.chromium.launch(headless=True); ctx = br.new_context(viewport={"width": 1440, "height": 900}); ctx.add_init_script("(() => { const s = %s; for (const k in s) if (!localStorage.getItem(k)) localStorage.setItem(k, s[k]); })()" % json.dumps(g["LS"])); page = ctx.new_page(); page.set_default_timeout(6000); errs = []; page.on("pageerror", lambda e: errs.append(str(e)[:160])); page.goto(g["base"] + "/chat", wait_until="load"); page.wait_for_timeout(8000)
            c = ctx.new_cdp_session(page); c.send("Performance.enable", {"timeDomain": "threadTicks"}); c.send("Profiler.enable"); c.send("Profiler.startPreciseCoverage", {"callCount": True, "detailed": False}); M = lambda: {x["name"]: x["value"] * 1000 for x in c.send("Performance.getMetrics")["metrics"]}
            def tour():
                for s in STEPS:
                    try:
                        if s.startswith("radio:"): page.get_by_role("radio", name=s[6:]).first.click()
                        else: page.locator("[data-slot=sidebar-container] button:visible, [data-slot=sidebar-container] a:visible", has_text=s).first.click()
                    except Exception as e: MISS[name, s] += 1; continue
                    page.wait_for_timeout(700)
                    for sel in OPEN.get(s, []):
                        try: page.locator(sel).first.click(timeout=2500); page.wait_for_timeout(500); page.keyboard.press("Escape"); page.wait_for_timeout(300)
                        except Exception: MISS[name, f"{s}: {sel}"] += 1
            def count():
                page.wait_for_timeout(1500)
                for _ in range(4): c.send("HeapProfiler.collectGarbage")
                d = c.send("Memory.getDOMCounters"); return d["nodes"], d["jsEventListeners"], c.send("Runtime.getHeapUsage")["usedSize"] / 1024
            c.send("Profiler.stopPreciseCoverage")
            for _ in range(3): tour()
            seen = [count()]
            for _ in range(z.rounds): tour(); seen.append(count())
            a, b = seen[0], seen[-1]; print(f"{name}: per tour nodes {(b[0]-a[0])/z.rounds:.1f} listeners {(b[1]-a[1])/z.rounds:.1f} heap {(b[2]-a[2])/z.rounds:.0f} KB | nodes {[x[0] for x in seen]} listeners {[x[1] for x in seen]} heap MB {[round(x[2]/1024, 1) for x in seen]}", flush=True)
            print(name, "page errors", errs[:2], flush=True); br.close()
    finally:
        srv = g["srv"]
        for p in reversed([g["psutil"].Process(srv.pid), *g["psutil"].Process(srv.pid).children(recursive=True)] if srv.poll() is None else []):
            try: p.kill()
            except g["psutil"].Error: pass
D = [d.split("=", 1) for d in z.dist]
for n, d in D: run(n, d)
print("not found:", dict(MISS))

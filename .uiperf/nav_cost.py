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
            for n, s in enumerate(STEPS):
                c.send("Profiler.takePreciseCoverage"); m0 = M()
                try:
                    if s.startswith("radio:"): page.get_by_role("radio", name=s[6:]).first.click()
                    else: page.locator("[data-slot=sidebar-container] button:visible, [data-slot=sidebar-container] a:visible", has_text=s).first.click()
                except Exception as e: print(name, s, type(e).__name__); continue
                page.wait_for_timeout(1500); m1 = M(); k = sum(f["ranges"][0]["count"] for q in c.send("Profiler.takePreciseCoverage")["result"] for f in q["functions"] if f["functionName"] == "AppSidebar")
                key = f"{n:02} {s}"; R[key, name].append((k, m1["TaskDuration"] - m0["TaskDuration"], m1["ScriptDuration"] - m0["ScriptDuration"])); at = page.evaluate("() => [location.pathname, [...document.querySelectorAll('[data-slot=sidebar-container] [data-active=true]')].map((e) => e.innerText.slice(0, 30))]"); END.setdefault(key, {}).setdefault(name, set()).add(json.dumps(at))
            print(name, "page errors", errs[:2], flush=True); br.close()
    finally:
        srv = g["srv"]
        for p in reversed([g["psutil"].Process(srv.pid), *g["psutil"].Process(srv.pid).children(recursive=True)] if srv.poll() is None else []):
            try: p.kill()
            except g["psutil"].Error: pass
D = [d.split("=", 1) for d in z.dist]
for r in range(z.rounds):
    for n, d in D if r % 2 == 0 else D[::-1]: run(n, d)
for key in sorted({k for k, _ in R}): print(f"{key:18}", " | ".join(f"{n}: redraws {st.median(x[0] for x in R[key, n]):.0f}, cpu {st.median(x[1] for x in R[key, n]):.0f} [{min(x[1] for x in R[key, n]):.0f}..{max(x[1] for x in R[key, n]):.0f}] js {st.median(x[2] for x in R[key, n]):.0f}" for n, _ in D if R[key, n]), "| same end" if len(set().union(*END[key].values())) == 1 else f"| ENDS {END[key]}")
for n, _ in D: print(n, "all steps cpu", round(sum(st.median(x[1] for x in R[k, n]) for k in {k for k, m in R if m == n})), "redraws", round(sum(st.median(x[0] for x in R[k, n]) for k in {k for k, m in R if m == n})))

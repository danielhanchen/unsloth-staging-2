"""What the Live monitor costs while it is open: CPU of the page's main thread and of all browser processes over SECS, with CORES made-up cores that change every second, as it is and with parts of its motion off.
monitor_cost.py --src S --dist D --python PY [--cores 16] [--secs 16] [--where page|panel] [--fill 0 samples already in the history] [--variants now,nobars,...]"""
import argparse, collections, json, os, random, shutil, statistics as st, sys; from pathlib import Path
ap = argparse.ArgumentParser(); A = ap.add_argument; A("--src"); A("--dist"); A("--python"); A("--cores", type=int, default=16); A("--secs", type=float, default=16); A("--where", default="page"); A("--reps", type=int, default=3); A("--variants", default="now,nobars,noping,nomotion"); A("--work", default="temp/mon_w"); A("--shot", default=""); z = ap.parse_args()
W = Path(os.environ["WORKSPACE"]); T = (W / "scripts/perf/sweep.py").read_text(); work = (W / z.work).resolve(); shutil.rmtree(work / "home", ignore_errors=True); work.mkdir(exist_ok=True); shutil.copytree(W / "temp/sweep/home", work / "home"); sys.argv = ["sweep.py", "--src", z.src, "--dist", z.dist, "--work", str(work), "--out", str(work / "x.json"), "--python", z.python]; g = {"__name__": "x"}
exec(T[T.index("import argparse"):T.index("rows = []\n")].replace("Path(__file__)", f"Path({str(W / 'scripts/perf/sweep.py')!r})"), g); i, j = T.index("    for _ in range(900):"), T.index("    with sync_playwright()"); psutil = g["psutil"]
CSS = {"now": "", "nobars": "[data-testid=monitor-cpu] [title^='Core '] > div { transition: none !important }", "noping": ".animate-ping, .animate-pulse { animation: none !important }", "nomotion": "*, *::before, *::after { transition: none !important; animation: none !important }"}
def live(route):
    try: r = route.fetch(); k = r.json()
    except Exception: return route.abort()
    k["cpu"]["per_core_percent"] = [round(random.uniform(0, 100), 1) for _ in range(z.cores)]; route.fulfill(response=r, json=k)
try:
    exec("\n".join(l[4:] for l in T[i:j].splitlines()), g)
    with g["sync_playwright"]() as pw:
        br = pw.chromium.launch(headless=True, args=["--disable-gpu-vsync"] if 0 else []); R = collections.defaultdict(list); me = psutil.Process(); 
        for rep in range(z.reps):
            for v in (z.variants.split(",") if rep % 2 == 0 else z.variants.split(",")[::-1]):
                ctx = br.new_context(viewport={"width": 1440, "height": 900}, reduced_motion="no-preference"); ctx.add_init_script("(() => { const s = %s; for (const k in s) if (!localStorage.getItem(k)) localStorage.setItem(k, s[k]); })()" % json.dumps(g["LS"])); page = ctx.new_page(); page.set_default_timeout(15000); page.route("**/api/system/live*", live)
                if z.where == "page": page.goto(g["base"] + "/monitor", wait_until="load")
                else:
                    page.goto(g["base"] + "/chat", wait_until="load"); page.wait_for_timeout(5000); page.locator("[data-slot=sidebar-container] button:visible, [data-slot=sidebar-container] a:visible", has_text="Chat 3 about").first.click(); page.wait_for_timeout(2500); page.get_by_role("button", name="Open side panel").first.click(); page.wait_for_timeout(1500); page.get_by_role("button", name="Live monitor").first.click()
                page.wait_for_timeout(7000); red = page.evaluate("() => { const h = document.documentElement, was = h.classList.contains('force-reduced-motion'); h.classList.remove('force-reduced-motion'); return [was, matchMedia('(prefers-reduced-motion: reduce)').matches] }"); rep == 0 and print(v, "reduced motion: by setting, by system", red, flush=True); page.add_style_tag(content=CSS[v]) if CSS[v] else None; page.wait_for_timeout(1500); c = ctx.new_cdp_session(page); c.send("Performance.enable", {"timeDomain": "threadTicks"}); M = lambda: {x["name"]: x["value"] * 1000 for x in c.send("Performance.getMetrics")["metrics"]}
                procs = [p for p in me.children(recursive=True) if "chrom" in p.name() or "headless" in p.name()]; cpu = lambda: {p.pid: sum(p.cpu_times()[:2]) for p in procs if p.is_running()}
                page.evaluate("() => { window.__f = 0; const t = () => { window.__f++; requestAnimationFrame(t) }; if (0) t(); window.__an = document.getAnimations().length }"); m0, c0 = M(), cpu(); page.wait_for_timeout(z.secs * 1000); m1, c1 = M(), cpu()
                n = page.evaluate("() => [document.querySelectorAll(\"[title^='Core ']\").length, document.getAnimations().length, document.getElementsByTagName('*').length]")
                if z.shot and rep == 0: page.screenshot(path=f"{z.shot}_{z.where}_{v}.png")
                d = lambda k: (m1[k] - m0[k]) / z.secs; R[v].append((d("TaskDuration"), d("ScriptDuration"), d("RecalcStyleDuration"), d("LayoutDuration"), (m1["LayoutCount"] - m0["LayoutCount"]) / 1000 / z.secs, 1000 * sum(c1.get(p, 0) - c0[p] for p in c0) / z.secs, *n)); ctx.close()
        br.close()
        for v, x in R.items(): md = lambda q: st.median(y[q] for y in x); print(f"{z.where} cores {z.cores} {v:9} per second: main thread {md(0):5.1f} ms [{min(y[0] for y in x):.0f}..{max(y[0] for y in x):.0f}] (script {md(1):.1f}, style {md(2):.1f}, layout {md(3):.1f}, {md(4):.1f} layouts) | all browser processes {md(5):5.0f} ms [{min(y[5] for y in x):.0f}..{max(y[5] for y in x):.0f}] | bars {md(6):.0f}, animations {md(7):.0f}, elements {md(8):.0f}")
finally:
    srv = g["srv"]
    for p in reversed([psutil.Process(srv.pid), *psutil.Process(srv.pid).children(recursive=True)] if srv.poll() is None else []):
        try: p.kill()
        except psutil.Error: pass

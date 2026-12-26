"""What each page costs while nobody touches it, with motion ON (the saved test profile has Reduce motion on): CPU per second of the main thread and of all browser processes, and which animations run.
idle_motion.py --src S --dist D --python PY [--secs 8] [--pages /chat,...]"""
import argparse, collections, json, os, shutil, sys; from pathlib import Path
ap = argparse.ArgumentParser(); A = ap.add_argument; A("--src"); A("--dist"); A("--python"); A("--secs", type=float, default=8); A("--pages", default="/chat,/chat:thread,/chat:pane,/studio,/hub,/library,/images,/video,/audio,/translate,/export,/projects,/tasks,/characters,/assistants,/data-recipes,/api-monitor,/monitor,/settings"); A("--work", default="temp/idle_w"); A("--motion", type=int, default=1, help="1 = Reduce motion off (it is on by default in Studio)"); A("--css", default="", help="rules to try"); A("--width", type=int, default=1440); A("--reps", type=int, default=1); z = ap.parse_args()
W = Path(os.environ["WORKSPACE"]); T = (W / "scripts/perf/sweep.py").read_text(); work = (W / z.work).resolve(); work.mkdir(exist_ok=True); shutil.rmtree(work / "home", ignore_errors=True); shutil.copytree(W / "temp/sweep/home", work / "home"); sys.argv = ["sweep.py", "--src", z.src, "--dist", z.dist, "--work", str(work), "--out", str(work / "x.json"), "--python", z.python]; g = {"__name__": "x"}
exec(T[T.index("import argparse"):T.index("rows = []\n")].replace("Path(__file__)", f"Path({str(W / 'scripts/perf/sweep.py')!r})"), g); i, j = T.index("    for _ in range(900):"), T.index("    with sync_playwright()"); psutil = g["psutil"]
AN = "() => { const m = {}; for (const a of document.getAnimations()) { const e = a.effect?.target, k = (a.animationName || a.transitionProperty || 'script') + ' @ ' + (e?.tagName || '?') + '.' + String(e?.getAttribute?.('class') || '').slice(0, 45) + ' x' + (a.effect?.getTiming().iterations); m[k] = (m[k] || 0) + 1 } return m }"
try:
    exec("\n".join(l[4:] for l in T[i:j].splitlines()), g)
    with g["sync_playwright"]() as pw:
        br = pw.chromium.launch(headless=True); me = psutil.Process()
        for pth in z.pages.split(",") * z.reps:
            ctx = br.new_context(viewport={"width": z.width, "height": 900}, reduced_motion="no-preference"); ctx.add_init_script("(() => { const s = %s; for (const k in s) if (!localStorage.getItem(k)) localStorage.setItem(k, s[k]); })()" % json.dumps(g["LS"])); page = ctx.new_page(); page.set_default_timeout(15000); u, _, extra = pth.partition(":"); page.goto(g["base"] + u, wait_until="load"); page.wait_for_timeout(6000)
            try:
                if extra: page.locator("[data-slot=sidebar-container] button:visible, [data-slot=sidebar-container] a:visible", has_text="Chat 3 about").first.click(); page.wait_for_timeout(2500)
                if extra == "pane": page.get_by_role("button", name="Open side panel").first.click(); page.wait_for_timeout(2500)
                z.motion and page.evaluate("() => document.documentElement.classList.remove('force-reduced-motion')"); z.css and page.add_style_tag(content=z.css); page.mouse.move(z.width - 10, 890); page.wait_for_timeout(3000)
                c = ctx.new_cdp_session(page); c.send("Performance.enable", {"timeDomain": "threadTicks"}); M = lambda: {x["name"]: x["value"] * 1000 for x in c.send("Performance.getMetrics")["metrics"]}; procs = [p for p in me.children(recursive=True) if "chrom" in p.name() or "headless" in p.name()]; cpu = lambda: {p.pid: sum(p.cpu_times()[:2]) for p in procs if p.is_running()}
                m0, c0 = M(), cpu(); page.wait_for_timeout(z.secs * 1000); m1, c1 = M(), cpu(); d = lambda k: (m1[k] - m0[k]) / z.secs
                print(f"{pth:15} per second: main {d('TaskDuration'):5.1f} ms (script {d('ScriptDuration'):.1f} style {d('RecalcStyleDuration'):.1f} layout {d('LayoutDuration'):.1f}, {d('LayoutCount')/1000:.1f} layouts) | all processes {1000*sum(c1.get(p,0)-c0[p] for p in c0)/z.secs:4.0f} ms | {page.evaluate(AN)}", flush=True)
            except Exception as e: print(pth, type(e).__name__, str(e)[:120], flush=True)
            ctx.close()
        br.close()
finally:
    srv = g["srv"]
    for p in reversed([psutil.Process(srv.pid), *psutil.Process(srv.pid).children(recursive=True)] if srv.poll() is None else []):
        try: p.kill()
        except psutil.Error: pass

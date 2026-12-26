"""What compare mode costs while both panes write, against one chat: main thread ms per second and per word, real backend, scripted model.
compare_cost.py --ref COMMIT [--n 300] [--gap 30] [--turns 1] --out DIR [--profile]"""
import argparse, json, os, sys, time, uuid; from pathlib import Path
W = Path(os.environ["WORKSPACE"]); q = argparse.ArgumentParser(); q.add_argument("--ref", required=True); q.add_argument("--n", type=int, default=300); q.add_argument("--gap", type=float, default=30); q.add_argument("--out", default="outputs/compare_cost"); q.add_argument("--python", default=sys.executable); q.add_argument("--repo", default="wt_live"); q.add_argument("--profile", action="store_true"); q.add_argument("--rich", action="store_true"); o = q.parse_args()
sys.argv = ["x", "--dists", "x=" + o.ref, "--real", "--turns", "1", "--out", o.out, "--python", o.python, "--repo", str(W / o.repo)]; src = (W / "scripts/perf/chat_actions_parity.py").read_text().split("def drive(")[0]
src = src.replace('"models": ["parity-model"], "available_models": ["parity-model"]', '"models": ["parity-model", "second-model"], "available_models": ["parity-model", "second-model"]').replace('"data": [{"id": "parity-model", "object": "model"}]', '"data": [{"id": "parity-model", "object": "model"}, {"id": "second-model", "object": "model"}]'); src = src.replace('"PYTHONPATH": str(src)', '"PYTHONPATH": os.pathsep.join([str(src), os.environ.get("EXTRA_PATH", "")])'); exec(compile(src, "parity", "exec"))
if not o.rich: REPLY[:] = [{"index": 0, "delta": {"content": f"word{i} " + ("\n\n" if i % 40 == 39 else "")}, "finish_reason": None} for i in range(o.n)] + [{"index": 0, "delta": {}, "finish_reason": "stop"}]
am.STREAM_MS = o.gap
def cost(page, c, run, name):
    M = lambda: {x["name"]: x["value"] * 1000 for x in c.send("Performance.getMetrics")["metrics"]}
    if o.profile: c.send("Profiler.enable"); c.send("Profiler.setSamplingInterval", {"interval": 500}); c.send("Profiler.start")
    page.evaluate("() => { window.__lt = []; new PerformanceObserver((l) => { for (const e of l.getEntries()) window.__lt.push(Math.round(e.duration)) }).observe({ entryTypes: ['longtask'] }) }"); m0, t0 = M(), time.time(); run(); m1, dt = M(), time.time() - t0
    if o.profile: Path(o.out, name.replace(" ", "_") + ".cpuprofile").write_text(json.dumps(c.send("Profiler.stop")["profile"]))
    lt = page.evaluate("() => window.__lt"); d = lambda k: m1[k] - m0[k]
    print(f"{name:26} {dt:5.1f} s  main thread {d('TaskDuration'):6.0f} ms = {d('TaskDuration')/dt:5.0f} ms/s (script {d('ScriptDuration')/dt:.0f}, style {d('RecalcStyleDuration')/dt:.0f}, layout {d('LayoutDuration')/dt:.0f}; {d('LayoutCount')/1000/dt:.0f} layouts/s) long tasks {len(lt)}, longest {max(lt or [0])} ms", flush=True)
with sync_playwright() as pw:
    br = pw.chromium.launch(headless=True); pg = Real(br, "cmp", o.ref); page = pg.page
    try:
        def ready(): c = pg.ctx.new_cdp_session(page); c.send("Performance.enable", {"timeDomain": "threadTicks"}); return c
        def words(): return page.evaluate("() => [...document.querySelectorAll('[data-role=\"assistant\"]')].slice(-2).map((a) => (a.textContent.match(/word\\d+/g) || []).length)")
        def send(text, panes):
            n = len(pg.model.asked); b = page.locator("textarea:visible:not(.system-prompt-box)").last; b.click(); page.keyboard.type(text); page.keyboard.press("Enter"); t = time.time()
            while time.time() - t < 240:
                page.wait_for_timeout(400); w = words()
                if len(pg.model.asked) >= n + panes and (all(x >= o.n for x in w[-panes:]) if not o.rich else not page.evaluate("() => !!document.querySelector('.aui-composer-cancel')")): break
            page.wait_for_timeout(1500); print("   asked", len(pg.model.asked) - n, "words", w, flush=True)
        page.wait_for_timeout(4000); c = ready(); cost(page, c, lambda: send("one", 1), "one chat"); cost(page, c, lambda: send("again", 1), "one chat again"); page.screenshot(path=f"{o.out}/one.png")
        page.goto(f"{pg.base}/chat?compare={uuid.uuid4()}", wait_until="load"); page.wait_for_timeout(5000); page.screenshot(path=f"{o.out}/compare0.png")
        for i, name in enumerate(("parity-model", "second-model")):
            page.locator(".compare-model-picker button").nth(i if i == 0 else -1).click(); page.wait_for_timeout(1500); page.get_by_role("tab").last.click(); page.wait_for_timeout(1500); page.screenshot(path=f"{o.out}/pick{i}.png"); page.get_by_text(name, exact=False).last.click(); page.wait_for_timeout(1200)
        page.keyboard.press("Escape"); page.screenshot(path=f"{o.out}/compare1.png"); c = ready(); cost(page, c, lambda: send("both", 2), "compare"); cost(page, c, lambda: send("both again", 2), "compare again"); page.screenshot(path=f"{o.out}/compare2.png"); print("errors", pg.errors[:3])
    finally: pg.close(); br.close()

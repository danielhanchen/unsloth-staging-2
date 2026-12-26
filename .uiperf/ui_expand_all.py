"""What "Expand all" in the Changes tab costs by itself, after the page has settled. ui_expand_all.py --dist A,B [--turns 200] [--edits 20] [--reps 5]
Main-thread CPU (threadTicks) from the click until 1.5 s later, page elements added, then scrolling the list to its end."""
import os, sys, statistics
from pathlib import Path
src = (Path(__file__).parent/"ui_panel.py").read_text(); exec(src[:src.index("names = a.dist.split")]); a.edits or sys.exit("needs --edits")
names = a.dist.split(","); R = {n: [] for n in names}
with sync_playwright() as p:
    br = p.chromium.launch(headless=True); srv = {n: am.serve_app(Path(n)) for n in names}
    for r in range(a.reps):
        for n in (names if r % 2 == 0 else names[::-1]):
            pg = am.Page(br, srv[n][1], a.turns, am.app_modes()[0], am.settings_tabs()); page = pg.page; c = pg.ctx.new_cdp_session(page); c.send("Performance.enable", {"timeDomain": "threadTicks"})
            m = lambda: {x["name"]: x["value"] * (1000 if "Duration" in x["name"] else 1) for x in c.send("Performance.getMetrics")["metrics"] if x["name"] in KEYS}
            tab(page, "Changes"); page.wait_for_timeout(6000); page.locator("[data-edits-scope]").locator("xpath=..").get_by_label("More").click(); item = page.get_by_role("menuitem", name="Expand all"); item.wait_for(); page.wait_for_timeout(600)
            els = lambda: page.evaluate("document.querySelectorAll('*').length"); n0 = els(); b = m(); item.click(); page.wait_for_timeout(1500); e = m(); n1 = els()
            b2 = m(); page.evaluate("""async () => { const l = document.querySelector('[data-edits-file]').parentElement; for (let y = 0; y < l.scrollHeight; y += 400) { l.scrollTop = y; await new Promise(requestAnimationFrame); await new Promise(requestAnimationFrame); } }"""); page.wait_for_timeout(500); e2 = m(); n2 = els()
            o = {"expand": e["TaskDuration"] - b["TaskDuration"], "script": e["ScriptDuration"] - b["ScriptDuration"], "layout+style": e["LayoutDuration"] + e["RecalcStyleDuration"] - b["LayoutDuration"] - b["RecalcStyleDuration"], "elements": n1 - n0, "scroll to end": e2["TaskDuration"] - b2["TaskDuration"], "elements at end": n2 - n0}
            R[n].append(o); print(Path(n).name, r, {k: round(v) for k, v in o.items()}, flush=True); pg.close()
    br.close()
for n in names: print(f"{Path(n).name:16}" + "  ".join(f"{k} {statistics.median(x[k] for x in R[n]):.0f}" for k in R[n][0]))

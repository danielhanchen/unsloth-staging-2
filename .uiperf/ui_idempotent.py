"""Does opening and closing each surface leave the page as it was? ui_idempotent.py --dist D[,D2] [--areas all] [--warm 6] [--rounds 20] [--mode default]
Per area: warm-up rounds, GC, count; N more rounds, GC, count. A surface that keeps something per use grows with N. Also: theme / material / chat switching.
Flags: > 0.5 nodes, > 0.25 listeners or > 12 KB of JS heap per round."""
import argparse, json, os, sys
from pathlib import Path
ap = argparse.ArgumentParser(); ap.add_argument("--dist", required=True); ap.add_argument("--repo", type=Path, default=Path(os.environ["WORKSPACE"])/"unsloth"); ap.add_argument("--areas", default="all"); ap.add_argument("--warm", type=int, default=6); ap.add_argument("--rounds", type=int, default=20); ap.add_argument("--turns", type=int, default=20); ap.add_argument("--mode", default="default"); ap.add_argument("--json", type=Path)
a = ap.parse_args(); sys.path.insert(0, str(a.repo/"tests/studio"))
import _area_matrix as am
if "Activity" in str(am.AREAS["pane_activity"]) and os.environ.get("STEPS_TAB"): am.AREAS["pane_activity"] = am.pane_tab("Steps")  # renamed in #24966
from playwright.sync_api import sync_playwright
SKIP = {"idle", "wait", "stream", "type"}  # not a surface
EXTRA = {"theme": "() => { const s = document.documentElement.classList; const d = s.contains('dark'); s.toggle('dark', !d); s.toggle('dark', d) }", "resize": None, "new_chat_and_back": None}
def count(c):
    c.send("Runtime.evaluate", {"expression": "void (window.__gateFocusins = [], window.__gateTarget = null)"})  # the harness keeps every focused element there
    for _ in range(4): c.send("HeapProfiler.collectGarbage")
    u = c.send("Runtime.getHeapUsage"); d = c.send("Memory.getDOMCounters"); return u["usedSize"], d["nodes"], d["jsEventListeners"]
def once(pg, name):
    page = pg.page
    if name == "settings_menus":  # the enabled selects of Settings > General, opened and closed inside the open dialog
        S = '[role="dialog"] button[role="combobox"]:not([disabled])'
        if not page.query_selector('[role="dialog"]'): page.keyboard.press(("Meta" if sys.platform == "darwin" else "Control") + "+Comma"); page.wait_for_selector(S, timeout=15000); page.wait_for_timeout(500)
        for k in range(min(2, page.locator(S).count())): page.locator(S).nth(k).click(); page.wait_for_timeout(300); page.keyboard.press("Escape"); page.wait_for_timeout(300)
        return "" if page.query_selector('[role="dialog"]') else "dialog closed"
    if name == "resize": page.set_viewport_size({"width": 700, "height": 800}); page.wait_for_timeout(250); page.set_viewport_size({"width": 1440, "height": 900}); page.wait_for_timeout(250); return ""
    if name == "new_chat_and_back":
        page.keyboard.press(("Meta" if sys.platform == "darwin" else "Control") + "+Shift+KeyO"); page.wait_for_function("()=>!document.querySelector('[data-role=\"assistant\"]')", timeout=20000)
        page.evaluate("()=>{const e=[...document.querySelectorAll('[data-slot=\"sidebar-container\"] a, [data-slot=\"sidebar-container\"] button')].find(x=>x.textContent.includes('Gate'));e.click()}"); page.wait_for_function(am.THREAD_LOADED, arg=2*a.turns, timeout=60000); return ""
    if name == "theme": page.emulate_media(color_scheme="dark"); page.wait_for_timeout(120); page.emulate_media(color_scheme="light"); page.wait_for_timeout(120); return ""
    s = am.AREAS[name]; pg.reset()
    if s.get("setup") and not pg.act(s["setup"]): return "setup not found"
    if s.get("setup"): pg.wait(("settle",), 0)
    if name == "chat_summary" and page.query_selector('[data-slot="activity-sidebar"]'): pg.act(s["close"]); pg.wait(s["gone"], 0)  # a missed click would leave every later round reversed
    base = page.evaluate("() => window.__gateOverlays()"); r = s["ready"]; pg.attr_before = page.evaluate("([s, a]) => window.__gateAttr(s, a)", [r[1], r[2]]) if r[0] == "changed" else None; pg.focusins_before = page.evaluate("() => window.__gateFocusins.length")
    if not pg.act(s["open"]): return pg.last_error or "control not found"
    ok = pg.wait(r, base)
    if s.get("close"): pg.act(s["close"]); ok = pg.wait(s["gone"], base + 1) and ok
    if s.get("teardown"): pg.act(s["teardown"]); pg.wait(("settle",), 0)
    return "" if ok else "did not open or close"
rows = []; names = [n for n in am.AREAS if n not in SKIP] + list(EXTRA) if a.areas == "all" else a.areas.split(",")
with sync_playwright() as p:
    br = p.chromium.launch(headless=True, args=["--js-flags=--expose-gc"])
    for dist in a.dist.split(","):
        srv, base = am.serve_app(Path(dist)); mode = next(m for m in am.app_modes() if m["name"] == a.mode)
        for n in names:
            pg = am.Page(br, base, a.turns, mode, am.settings_tabs()); c = pg.ctx.new_cdp_session(pg.page); err = ""
            try:
                for _ in range(a.warm): err = once(pg, n) or err
                pg.page.wait_for_timeout(1500); x = count(c)
                for _ in range(a.rounds): err = once(pg, n) or err
                pg.page.wait_for_timeout(1500); y = count(c); h, nd, li = [(q - w) / a.rounds for w, q in zip(x, y)]
                bad = nd > .5 or li > .25 or h > 12 * 1024; rows.append({"dist": Path(dist).name, "area": n, "heap_b": round(h), "nodes": round(nd, 2), "listeners": round(li, 2), "flag": bad, "err": err, "raw": [x, y]}); print(f"{Path(dist).name} {n:20} per round: heap {h/1024:7.1f} KB  nodes {nd:6.2f}  listeners {li:6.2f}  {'GROWS' if bad else 'ok'} {err} elements {x[1]} -> {y[1]}, listeners {x[2]} -> {y[2]}", flush=True)
            except Exception as e: rows.append({"dist": Path(dist).name, "area": n, "err": repr(e)[:200]}); print(Path(dist).name, n, "NOT_RUN", repr(e)[:160], flush=True)
            finally: pg.close()
        srv.shutdown()
    br.close()
if a.json: a.json.write_text(json.dumps(rows, indent=1))

"""Opening and closing a dropdown in Settings over a chat of N turns, several builds, real clicks and keys.
select_close_ab.py --repo CHECKOUT --dists base=DIR,fix=DIR [--engine webkit] [--turns 2,40,100] [--reps 7] [--shots DIR]
Prints per step the longest gap between two frames (ms, median and spread), the <style> tags added and removed, and the computed look of the open list."""
import argparse, json, statistics as st, sys, os
from pathlib import Path
ap = argparse.ArgumentParser(); A = ap.add_argument; A("--repo", type=Path, required=True); A("--dists", required=True); A("--engine", default="webkit"); A("--turns", default="2,40,100"); A("--reps", type=int, default=7); A("--shots", type=Path); A("--chat", default="", help="menus of the chat page itself instead: CSS of their buttons, split by ;;"); a = ap.parse_args()
sys.path.insert(0, str(a.repo / "tests/studio")); import _area_matrix as am
from playwright.sync_api import sync_playwright
class Plain:
    def __init__(self, br): self.br = br
    def new_browser_cdp_session(self): return None
    def new_context(self, **k): c = self.br.new_context(**k); c.grant_permissions = lambda *x, **y: None; c.new_cdp_session = lambda p: type("C", (), {"send": lambda s, *x, **y: {"metrics": [{"name": "ScriptDuration", "value": 0}]}, "detach": lambda s: None})(); return c
WATCH = """() => { window.__s = [0, 0]; window.__t = []; new MutationObserver((l) => { for (const m of l) { for (const n of m.addedNodes) if (n.nodeType === 1) __s[0] += (n.tagName === 'STYLE') + n.querySelectorAll('style').length; for (const n of m.removedNodes) if (n.nodeType === 1) for (const x of [n, ...n.querySelectorAll('style')]) if (x.tagName === 'STYLE') __t.push(x.textContent.slice(0, 160)); for (const n of m.removedNodes) if (n.nodeType === 1) __s[1] += (n.tagName === 'STYLE') + n.querySelectorAll('style').length; } }).observe(document, { subtree: true, childList: true });
 window.__gap = () => { let last = performance.now(), max = 0, on = true; const f = () => { const t = performance.now(); max = Math.max(max, t - last); last = t; if (on) requestAnimationFrame(f); }; requestAnimationFrame(f); return () => { on = false; return Math.max(max, performance.now() - last); }; }; }"""
LOOK = """() => { const v = document.querySelector('[data-radix-select-viewport]'), s = getComputedStyle(v), r = v.getBoundingClientRect(), o = {}; for (const p of s) o[p] = s.getPropertyValue(p); const b = getComputedStyle(v, '::-webkit-scrollbar'); return JSON.stringify([o, b.display, b.width, [r.x, r.y, r.width, r.height], v.clientWidth, v.parentElement.childElementCount]); }"""
arms = dict(x.split("=", 1) for x in a.dists.split(",")); mode = next(m for m in am.app_modes() if m["name"] in ("default", "plain", "light")) if any(m["name"] in ("default", "plain", "light") for m in am.app_modes()) else am.app_modes()[0]; looks = {}
with sync_playwright() as pw:
    br = getattr(pw, a.engine).launch(headless=True); wrap = br if a.engine == "chromium" else Plain(br)
    for turns in map(int, a.turns.split(",")):
        for name, dist in arms.items():
            srv, base = am.serve_app(Path(dist)); P = am.Page(wrap, base, turns, mode, am.settings_tabs()); p = P.page
            try:
                if a.chat:
                    p.evaluate(WATCH); L = '[data-radix-popper-content-wrapper],[role=dialog]'
                    for css in a.chat.split(";;"):
                        t = p.locator(css + ":visible").first; got = {"open": [], "close": []}
                        if not t.count(): print("  no such button", css, flush=True); continue
                        for n in range(a.reps + 2):
                            p.evaluate("() => { window.__end = __gap(); }"); t.click(); p.wait_for_selector(L); p.wait_for_timeout(800); o = p.evaluate("() => __end()"); p.evaluate("() => { window.__end = __gap(); }"); p.keyboard.press("Escape"); p.wait_for_selector(L, state="detached"); p.wait_for_timeout(800); c = p.evaluate("() => __end()")
                            if n > 1: got["open"].append(o); got["close"].append(c)
                        print(a.engine, f"{turns} turns", name, css, *(f"{k}: {st.median(v):.0f} ms ({min(v):.0f}-{max(v):.0f})" for k, v in got.items()), "elements", p.evaluate("() => document.querySelectorAll('*').length"), "body", p.evaluate("() => [...document.body.children].map((e) => e.tagName).join(' ')"), "errors", P.errors, flush=True)
                    continue
                p.evaluate(WATCH); p.keyboard.press(P.chord("Mod+Comma")); p.locator('button[data-testid="settings-tab-browser"]').click(timeout=60000); p.wait_for_selector('[role=dialog] [data-slot=select-trigger]:not([disabled])', timeout=60000); p.wait_for_timeout(3000); trig = p.locator('[role=dialog] [data-slot=select-trigger]:not([disabled]):visible').first; got = {"open": [], "close": []}
                for n in range(a.reps + 1):
                    p.evaluate("() => { window.__end = __gap(); }"); trig.click(); p.wait_for_selector('[data-radix-select-viewport]'); p.wait_for_timeout(700); o = p.evaluate("() => __end()")
                    if n == 0:
                        looks[turns, name] = p.evaluate(LOOK)
                        if a.shots: a.shots.mkdir(parents=True, exist_ok=True); p.screenshot(path=str(a.shots / f"{a.engine}_{turns}_{name}.png"), animations="disabled")
                    p.evaluate("() => { window.__end = __gap(); }"); p.keyboard.press("Escape"); p.wait_for_selector('[data-radix-select-viewport]', state="detached"); p.wait_for_timeout(700 if turns < 60 else 2500); c = p.evaluate("() => __end()")
                    if n: got["open"].append(o); got["close"].append(c)
                print(a.engine, f"{turns} turns", name, *(f"{k}: {st.median(v):.0f} ms ({min(v):.0f}-{max(v):.0f})" for k, v in got.items()), "style tags in/out", p.evaluate("() => __s"), p.evaluate("() => __t.filter((x) => !x.includes('radix-select'))"), "elements", p.evaluate("() => document.querySelectorAll('*').length"), "errors", P.errors, flush=True)
            finally: P.close(); srv.shutdown()
    for (t, n), l in ({} if a.chat else looks).items():
        b = json.loads(looks[t, next(iter(arms))]); x = json.loads(l); print("look", t, n, "same" if b[:5] == x[:5] else {k: (b[0].get(k), x[0].get(k)) for k in x[0] if b[0].get(k) != x[0].get(k)} or (b[1:], x[1:]), "children", b[5], x[5])
    br.close()

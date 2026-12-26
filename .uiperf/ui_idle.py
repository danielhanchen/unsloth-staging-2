"""What does an idle page do? 20 s with a finished chat open, no input: timers, frames, style/layout/paint counts and who scheduled them. ui_idle.py DIST [mode,...] [--turns N]"""
import collections, json, os, sys
from pathlib import Path
W = Path(os.environ["WORKSPACE"]); sys.path.insert(0, str(W/"unsloth/tests/studio"))
import _area_matrix as am
from playwright.sync_api import sync_playwright
HOOK = """(() => { const w = window, c = w.__idle = { on: false, n: {} }; const at = () => (new Error().stack.split('\\n').slice(2, 5).map((l) => l.trim().replace(/^at /, '').replace(/https?:\\/\\/[^/]+\\/assets\\//, '')).join(' < ')); const hit = (k, s) => { if (c.on) { const q = k + ' | ' + s; c.n[q] = (c.n[q] || 0) + 1 } };
  const wrap = (name, label) => { const o = w[name].bind(w); w[name] = (f, ms, ...r) => { const s = at(); return o(typeof f === 'function' ? (...x) => { hit(label + (ms === undefined ? '' : ' ' + ms), s); return f(...x) } : f, ms, ...r) } };
  wrap('setTimeout', 'timeout'); wrap('setInterval', 'interval'); const raf = w.requestAnimationFrame.bind(w); w.requestAnimationFrame = (f) => { const s = at(); return raf((t) => { hit('frame', s); return f(t) }) };
  const fe = w.fetch.bind(w); w.fetch = (u, ...r) => { hit('fetch ' + String(u?.url ?? u).split('?')[0], at()); return fe(u, ...r) } })()"""
modes = sys.argv[2].split(",") if len(sys.argv) > 2 else ["default"]
with sync_playwright() as p:
    br = p.chromium.launch(headless=True); srv, base = am.serve_app(Path(sys.argv[1]))
    for m in [x for x in am.app_modes() if x["name"] in modes] or am.app_modes()[:1]:
        real = br.new_context
        def ctx(*a, **k): c = real(*a, **k); c.add_init_script(HOOK); return c
        br.new_context = ctx; pg = am.Page(br, base, 100, m, []); br.new_context = real
        pg.page.wait_for_timeout(8000); c = pg.ctx.new_cdp_session(pg.page); c.send("Performance.enable"); g = lambda: {x["name"]: x["value"] for x in c.send("Performance.getMetrics")["metrics"]}
        x = g(); pg.page.evaluate("() => { __idle.on = true }"); pg.page.wait_for_timeout(20000); n = pg.page.evaluate("() => { __idle.on = false; return __idle.n }"); y = g(); d = lambda k: y[k] - x[k]
        print(f"== {m['name']}: 20 s idle: task {d('TaskDuration')*1e3:.0f} ms script {d('ScriptDuration')*1e3:.0f} ms layouts {d('LayoutCount'):.0f} style recalcs {d('RecalcStyleCount'):.0f}  animations running {pg.page.evaluate('() => document.getAnimations().filter((a) => a.playState === \"running\").length')}")
        for k, v in sorted(n.items(), key=lambda t: -t[1])[:14]: print(f"  {v:4}  {k[:230]}")
        pg.close()
    br.close()

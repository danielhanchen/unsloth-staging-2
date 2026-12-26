"""Which addEventListener calls are never undone? Runs an area N times after a warm-up and lists the net adds by caller, plus nodes kept by caller of the listener's target.
ui_listeners.py DIST area[,area] [rounds]"""
import collections, json, os, sys
from pathlib import Path
HERE = Path(__file__).parent; DIST, AREAS, N = sys.argv[1], sys.argv[2].split(","), int(sys.argv[3]) if len(sys.argv) > 3 else 10
src = (HERE/"ui_idempotent.py").read_text().split("rows = []; names")[0]; sys.argv = ["x", "--dist", DIST]; g = {"__name__": "lib", "__file__": str(HERE/"ui_idempotent.py")}; exec(compile(src, "ui_idempotent", "exec"), g); once, count, am = g["once"], g["count"], g["am"]
from playwright.sync_api import sync_playwright
HOOK = """(() => { const live = window.__live = new Map(), ids = new WeakMap(); let id = 0; const key = (o) => { if (typeof o !== 'object' && typeof o !== 'function' || !o) return 0; if (!ids.has(o)) ids.set(o, ++id); return ids.get(o) };
  const P = EventTarget.prototype, add = P.addEventListener, rm = P.removeEventListener; const cap = (o) => !!(typeof o === 'boolean' ? o : o?.capture); const k = (t, e, f, o) => key(t) + '|' + e + '|' + key(f) + '|' + cap(o);
  P.addEventListener = function (e, f, o) { const t = this ?? window, q = k(t, e, f, o); if (f && !live.has(q)) { const s = new Error().stack.split('\\n').slice(2, 9).map((l) => l.trim().replace(/^at /, '').replace(/https?:\\/\\/[^/]+\\/assets\\//, '')).join(' < '); live.set(q, [e, t.constructor?.name + (t.nodeName ? ' ' + t.nodeName + (t.id ? '#' + t.id : '') : ''), s, new WeakRef(t), !!o?.once]); o?.signal?.addEventListener?.call && add.call(o.signal, 'abort', () => live.delete(q), { once: true }) } return add.call(t, e, f, o) };
  P.removeEventListener = function (e, f, o) { live.delete(k(this ?? window, e, f, o)); return rm.call(this ?? window, e, f, o) };
  window.__net = () => { const n = {}; for (const [, [e, t, s, r, once]] of live) { const o = r.deref(); if (!o || (o.nodeType && !o.isConnected)) continue; const q = e + ' on ' + t + (once ? ' (once)' : '') + ' | ' + s; n[q] = (n[q] || 0) + 1 } return n } })()"""
with sync_playwright() as p:
    br = p.chromium.launch(headless=True, args=["--js-flags=--expose-gc"]); srv, base = am.serve_app(Path(DIST)); real = br.new_context
    def ctx(*a, **k): c = real(*a, **k); c.add_init_script(HOOK); return c
    br.new_context = ctx
    for ar in AREAS:
        pg = am.Page(br, base, 20, am.app_modes()[0], am.settings_tabs()); c = pg.ctx.new_cdp_session(pg.page)
        for _ in range(8): e = once(pg, ar); e and print("  !", e)
        pg.page.wait_for_timeout(1500); x, a = count(c), pg.page.evaluate("() => __net()")
        for _ in range(N): once(pg, ar)
        pg.page.wait_for_timeout(1500); y, b = count(c), pg.page.evaluate("() => __net()"); print(f"## {ar}: per round nodes {(y[1]-x[1])/N:.2f} listeners {(y[2]-x[2])/N:.2f}")
        for k in sorted(b, key=lambda k: -(b[k] - a.get(k, 0)))[:8]:
            if b[k] - a.get(k, 0) >= N * .5: print(f"  +{b[k]-a.get(k,0)}  {k[:420]}")
        pg.close()
    br.close()

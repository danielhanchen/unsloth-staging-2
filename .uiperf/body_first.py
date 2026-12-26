"""What a new first / last child of <body> costs by itself: body_first.py --src S --dist D --work DIR --python PY [--engine webkit] [--routes /hub,/chat]
Forces style and layout; 'with filler' = the same with an empty <template> as the first child of body all the time."""
import re, sys
from pathlib import Path
a0 = sys.argv[1:]; g = lambda k, d=None: a0[a0.index(k) + 1] if k in a0 else d
P = Path(__file__).with_name("act_profile.py"); T = P.read_text(); sys.argv = ["act_profile.py", "--src", g("--src"), "--dist", g("--dist"), "--work", g("--work"), "--python", g("--python"), "--act", "click:x"]
exec(T[T.index("import argparse"):T.index("try:\n    exec(setup)")].replace("Path(__file__)", f"Path({str(P)!r})")); E = g("--engine", "webkit")
JS = """async () => { const med = (a) => a.sort((x, y) => x - y)[a.length >> 1], b = document.body, out = {}, force = () => { const l = document.elementsFromPoint(5, 5); return b.offsetHeight + getComputedStyle(b.lastElementChild).color.length + getComputedStyle(document.getElementById('root')).color.length + l.length; };
 const mk = () => { const s = document.createElement('span'); s.setAttribute('data-radix-focus-guard', ''); s.tabIndex = 0; s.style.cssText = 'outline:none;opacity:0;position:fixed;pointer-events:none'; return s; }; let n;
 const T = async (k, on, off) => { const A = [], B = []; for (let i = 0; i < 7; i++) for (const [f, to] of [[on, A], [off, B]]) { force(); await new Promise((r) => setTimeout(r, 70)); force(); const t = performance.now(); f(); force(); to.push(performance.now() - t); } out[k] = med(A).toFixed(0) + '/' + med(B).toFixed(0); };
 const kids = [...b.children].map((e) => e.tagName + (e.id ? '#' + e.id : '')).slice(0, 12).join(' '); const el = (t, css) => () => { const e = document.createElement(t); if (css) e.style.cssText = css; return e; };
 const NEW = { guard: mk, 'plain div': el('div'), 'fixed div': el('div', 'position:fixed;left:0;top:0;width:9px;height:9px') }, FILL = { none: null, template: el('template'), 'hidden div': el('div', 'display:none'), 'fixed empty div': el('div', 'position:fixed;width:0;height:0;overflow:hidden;visibility:hidden'), 'autosize textarea': el('textarea', 'min-height:0;max-height:none;height:0;visibility:hidden;overflow:hidden;position:absolute;z-index:-1000;top:0;right:0;display:block') };
 for (const [fk, ff] of Object.entries(FILL)) { const f = ff && ff(); if (f) { b.append(f); force(); await new Promise((r) => setTimeout(r, 300)); } for (const nk in NEW) await T(nk + ' behind ' + fk, () => { n = NEW[nk](); b.append(n); }, () => n.remove()); f && f.remove(); force(); await new Promise((r) => setTimeout(r, 300)); }
 return [document.querySelectorAll('*').length, kids, out]; }"""
try:
    exec(setup)
    with sync_playwright() as pw:
        br = getattr(pw, E).launch(headless=True); ctx = br.new_context(viewport={"width": 1440, "height": 900}); ctx.add_init_script("(() => { const s = %s; for (const k in s) if (!localStorage.getItem(k)) localStorage.setItem(k, s[k]); })()" % json.dumps(LS)); page = ctx.new_page(); page.route("**/api/health*", lambda r: (lambda x: r.fulfill(response=x, json={**x.json(), "chat_only": False, "chat_only_reason": None}))(r.fetch()))
        CY = """async () => { const med = (a) => a.sort((x, y) => x - y)[a.length >> 1], b = document.body, root = document.getElementById('root'), out = {}, force = () => { const l = document.elementsFromPoint(5, 5); return b.offsetHeight + getComputedStyle(b.lastElementChild).color.length + getComputedStyle(root).color.length + l.length; };
 const mk = () => { const s = document.createElement('span'); s.setAttribute('data-radix-focus-guard', ''); s.tabIndex = 0; s.style.cssText = 'outline:none;opacity:0;position:fixed;pointer-events:none'; return s; }; let n, m;
 const T = async (k, on, off) => { const A = [], B = []; for (let i = 0; i < 7; i++) for (const [f, to] of [[on, A], [off, B]]) { force(); await new Promise((r) => setTimeout(r, 70)); force(); const t = performance.now(); f(); force(); to.push(performance.now() - t); } out[k] = med(A).toFixed(0) + '/' + med(B).toFixed(0); };
 const S = async (tag) => { await T(tag + ' guard first', () => { n = mk(); b.prepend(n); }, () => n.remove()); await T(tag + ' guard last', () => { n = mk(); b.append(n); }, () => n.remove()); await T(tag + ' both', () => { n = mk(); m = mk(); b.prepend(n); b.append(m); }, () => { n.remove(); m.remove(); }); };
 const t = () => document.createElement('template'); await S('as is:'); const e = t(); b.append(e); await S('filler end:'); const f = t(); b.prepend(f); await S('filler both:'); e.remove(); await S('filler start:'); f.remove(); return [[...b.children].map((e) => e.tagName + (e.id ? '#' + e.id : '')).join(' '), out]; }"""
        for via in (0, 1) if "--cycles" in a0 else ():
            page.goto(base + ("/chat" if via else "/hub"), wait_until="load"); page.wait_for_timeout(9000)
            if via: page.locator("[data-slot=sidebar] button:has-text('Model hub'), [data-slot=sidebar] a:has-text('Model hub')").first.click(); page.wait_for_timeout(7000)
            for cyc in (0, 2):
                for _ in range(cyc):
                    page.evaluate(FIND, ["/hub", 99]); q = page.evaluate(AT, "button:Filters"); page.mouse.click(q["x"], q["y"]); page.wait_for_timeout(900); page.keyboard.press("Escape"); page.wait_for_timeout(900)
                k, o = page.evaluate(CY); print(f"{E} /hub {'from chat' if via else 'direct'} after {cyc} menus, body {k}"); [print("   ", x, v) for x, v in o.items()]; sys.stdout.flush()
        for r in ("" if "--cycles" in a0 else g("--routes", "/hub,/chat")).split(",") if "--cycles" not in a0 else (): page.goto(base + r, wait_until="load"); page.wait_for_timeout(9000); print(E, r, *page.evaluate(JS), flush=True)
        br.close()
finally:
    for p in reversed([psutil.Process(srv.pid), *psutil.Process(srv.pid).children(recursive=True)] if srv.poll() is None else []):
        try: p.kill()
        except psutil.Error: pass

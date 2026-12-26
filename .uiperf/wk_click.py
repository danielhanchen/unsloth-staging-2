"""Which part of a click blocks WebKit: wk_click.py --src S --dist D --work DIR --python PY --route /hub --at '^button:Auto' [--engine webkit] [--drop REGEX: take out the CSS rules whose selector matches]
--open: opening and closing (Escape) a menu instead, per group of dropped rules, times seen from the click to the end of the blocks.
Hover, press, release and away one by one, element.focus() / blur() by themselves, then the attribute changes of one click."""
import re, sys
from pathlib import Path
a0 = sys.argv[1:]; g = lambda k, d=None: a0[a0.index(k) + 1] if k in a0 else d
P = Path(__file__).with_name("act_profile.py"); T = P.read_text(); sys.argv = ["act_profile.py", "--src", g("--src"), "--dist", g("--dist"), "--work", g("--work"), "--python", g("--python"), "--act", "click:x"]
exec(T[T.index("import argparse"):T.index("try:\n    exec(setup)")].replace("Path(__file__)", f"Path({str(P)!r})"))
E, ROUTE, AT_ = g("--engine", "webkit"), g("--route", "/hub"), g("--at", "^button:Auto"); DROPS = [x for i, x in enumerate(a0) if i and a0[i - 1] == "--drop"]
BEAT2 = "(() => { window.__b = []; let last = performance.now(); const f = () => { const t = performance.now(), d = t - last; last = t; if (d > 12) __b.push(Math.round(d)); setTimeout(f, 2); }; f(); })()"
DROP = r"""(rx) => { const R = new RegExp(rx); let n = 0; const walk = (o) => { for (let i = o.cssRules.length - 1; i >= 0; i--) { const r = o.cssRules[i]; if (r.selectorText !== undefined && R.test(r.selectorText)) { o.deleteRule(i); n++; } else if (r.cssRules && r.cssRules.length) walk(r); } }; for (const s of document.styleSheets) try { walk(s); } catch {} return n; }"""
FOC = r"""async (lab) => { const e = [...document.querySelectorAll('[data-sweep]')].filter((x) => x.getAttribute('data-sweep') === lab).pop(), med = (a) => a.sort((x, y) => x - y)[a.length >> 1], out = {}; const force = () => getComputedStyle(document.body.lastElementChild).color.length + document.body.offsetHeight + getComputedStyle(e).color.length;
 for (const [k, f, u] of [['focus', () => e.focus(), () => e.blur()], ['focus, no ring', () => e.focus({ focusVisible: false }), () => e.blur()], ['attr on it', () => e.setAttribute('data-ws5', '1'), () => e.removeAttribute('data-ws5')], ['class on it', () => e.classList.add('ws5'), () => e.classList.remove('ws5')], ['aria-pressed', () => e.setAttribute('aria-pressed', 'mixed'), () => e.setAttribute('aria-pressed', 'true')]]) { const A = [], B = []; for (let i = 0; i < 5; i++) { force(); await new Promise((r) => setTimeout(r, 80)); force(); let t = performance.now(); f(); force(); A.push(performance.now() - t); await new Promise((r) => setTimeout(r, 80)); force(); t = performance.now(); u(); force(); B.push(performance.now() - t); } out[k] = med(A).toFixed(0) + '/' + med(B).toFixed(0); } return out; }"""
try:
    exec(setup)
    with sync_playwright() as pw:
        br = getattr(pw, E).launch(headless=True); ctx = br.new_context(viewport={"width": 1440, "height": 900}); ctx.add_init_script("(() => { const s = %s; for (const k in s) if (!localStorage.getItem(k)) localStorage.setItem(k, s[k]); })()" % json.dumps(LS)); ctx.add_init_script(BEAT2); page = ctx.new_page(); page.route("**/api/health*", lambda r: (lambda x: r.fulfill(response=x, json={**x.json(), "chat_only": False, "chat_only_reason": None}))(r.fetch()))
        # --drop via:TEXT = start on /chat and go to the page with the sidebar button TEXT; --drop filler = an empty <template> behind #root
        for d in [None, *DROPS]:
            via = d.split(":", 1)[1] if (d or "").startswith("via:") else ""; page.goto(base + ("/chat" if via else ROUTE), wait_until="load"); page.wait_for_timeout(10000); n = page.evaluate(DROP, d) if d and not via and d != "filler" else 0
            if via: page.locator(f"[data-slot=sidebar] button:has-text('{via}'), [data-slot=sidebar] a:has-text('{via}')").first.click(); page.wait_for_timeout(8000)
            if d == "filler": page.evaluate("() => document.getElementById('root').after(document.createElement('template'))")
            print("  body:", page.evaluate("() => location.pathname + ' ' + [...document.body.children].map((e) => e.tagName + (e.id ? '#' + e.id : '')).join(' ')")); page.wait_for_timeout(1500); F = [l["lab"] for l in page.evaluate(FIND, [ROUTE, 99])["out"]]; lab = next((l for l in F if re.search(AT_, l)), None)
            if not lab: raise SystemExit(f"nothing matches: {F[:80]}")
            q = page.evaluate(AT, lab); R = {}
            def part(k, f): page.evaluate("() => { __b.length = 0; }"); f(); page.wait_for_timeout(700); R.setdefault(k, []).append(sum(page.evaluate("() => __b.slice()")))
            if "--open" in a0:
                for i in range(int(g("--reps", "6"))): part("open", lambda: page.mouse.click(q["x"], q["y"])); lay = page.evaluate(LAYERS); part("close", lambda: page.keyboard.press("Escape"))
                if "--log" in a0:
                    page.evaluate("""() => { window.__l = []; const t0 = performance.now(), at = () => Math.round(performance.now() - t0), nm = (e) => e.nodeType !== 1 ? e.nodeName : e.tagName + (e.id ? '#' + e.id.slice(0, 14) : '') + [...e.attributes].filter((a) => /^(data-|role)/.test(a.name)).map((a) => '[' + a.name + ']').slice(0, 3).join(''); window.__push = (x) => __l.push(at() + ' ' + x);
                      new MutationObserver((M) => { for (const m of M) { if (m.type === 'childList') { if (m.target === document.body || m.target.childElementCount > 3) for (const [q, w] of [[m.addedNodes, '+'], [m.removedNodes, '-']]) for (const n of q) __push(w + nm(n) + ' in ' + nm(m.target)); } else __push(nm(m.target).slice(0, 40) + ' ' + m.attributeName + '=' + (m.target.getAttribute(m.attributeName) ?? 'gone').slice(0, 50)); } }).observe(document, { subtree: true, childList: true, attributes: true });
                      for (const k of ['focusin', 'focusout', 'keydown', 'click']) addEventListener(k, (e) => __push(k + ' ' + nm(e.target).slice(0, 60)), true); let last = performance.now(); const f = () => { const t = performance.now(); if (t - last > 12) __push('BLOCK ' + Math.round(t - last)); last = t; setTimeout(f, 2); }; f(); }""")
                    page.mouse.click(q["x"], q["y"]); page.wait_for_timeout(1000); page.evaluate("() => __push('========== Escape')"); page.keyboard.press("Escape"); page.wait_for_timeout(1000); print("   ", "\n    ".join(page.evaluate("() => __l")[:90]))
                print("  body after:", page.evaluate("() => [...document.body.children].map((e) => e.tagName + (e.id ? '#' + e.id : '')).join(' ')")); print(f"{E} {ROUTE} {lab} dropped {d!r}: {n} rules, layers when open {lay}; blocked open {sorted(R['open'])[len(R['open']) // 2]} {R['open']} close {sorted(R['close'])[len(R['close']) // 2]} {R['close']}", flush=True); continue
            for _ in range(6): part("hover", lambda: page.mouse.move(q["x"], q["y"])); part("press", page.mouse.down); part("release", page.mouse.up); part("away", lambda: page.mouse.move(q["x"], q["y"] + 400)); part("nothing", lambda: None)
            print(f"\n### {E} {ROUTE} {lab} dropped {d!r}: {n} rules"); print("  blocked", {k: sorted(v)[len(v) // 2] for k, v in R.items()}, R); print("  forced", page.evaluate(FOC, lab), flush=True)
            if d is None:
                page.evaluate("""() => { window.__m = []; new MutationObserver((M) => { for (const m of M) { const e = m.target, w = m.type === 'attributes' ? m.attributeName + '=' + (e.getAttribute(m.attributeName) || '').slice(0, 60) + ' (was ' + (m.oldValue || '').slice(0, 40) + ')' : '+' + m.addedNodes.length + ' -' + m.removedNodes.length; __m.push((e.tagName || e.nodeName) + '.' + String(e.className || '').slice(0, 50) + ' ' + w); } }).observe(document, { subtree: true, childList: true, attributes: true, attributeOldValue: true }); }"""); page.mouse.click(q["x"], q["y"]); page.wait_for_timeout(900); [print("   ", x) for x in page.evaluate("() => __m.slice(0, 24)")]
        br.close()
finally:
    for p in reversed([psutil.Process(srv.pid), *psutil.Process(srv.pid).children(recursive=True)] if srv.poll() is None else []):
        try: p.kill()
        except psutil.Error: pass

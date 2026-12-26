"""What one step changes in the page, and how long WebKit is blocked: wk_step.py --src S --dist D --work DIR --python PY --steps '/images|type:Guidance' '/library|open:Library settings|click:^button:Appearance' [--engine webkit] [--css CSS]
Logs style tags in and out, sheets edited from script, attributes and variables set on html / body / #root, and the blocks over 12 ms; every step runs --reps times."""
import re, sys
from pathlib import Path
a0 = sys.argv[1:]; g = lambda k, d=None: a0[a0.index(k) + 1] if k in a0 else d
P = Path(__file__).with_name("act_profile.py"); T = P.read_text(); sys.argv = ["act_profile.py", "--src", g("--src"), "--dist", g("--dist"), "--work", g("--work"), "--python", g("--python"), "--act", "click:x"]
exec(T[T.index("import argparse"):T.index("try:\n    exec(setup)")].replace("Path(__file__)", f"Path({str(P)!r})"))
E = g("--engine", "webkit"); REPS = int(g("--reps", "4")); CSS = g("--css", ""); i = a0.index("--steps") + 1; STEPS = []
while i < len(a0) and not a0[i].startswith("--"): STEPS.append(a0[i]); i += 1
SPY = r"""(() => { const L = window.__log = [], on = (k, v) => { if (window.__on) L.push([Math.round(performance.now() - window.__t0), k, String(v).slice(0, 150)]); }; let last = performance.now(); const f = () => { const t = performance.now(), d = t - last; last = t; if (d > 12) on('BLOCK', Math.round(d)); setTimeout(f, 2); }; f();
 for (const k of ['insertRule', 'deleteRule', 'replaceSync', 'replace']) { const o = CSSStyleSheet.prototype[k]; if (o) CSSStyleSheet.prototype[k] = function (...x) { on(k, x[0]); return o.apply(this, x); }; }
 const d = Object.getOwnPropertyDescriptor(Document.prototype, 'adoptedStyleSheets'); if (d) Object.defineProperty(Document.prototype, 'adoptedStyleSheets', { ...d, set(v) { on('adopted', v.length); d.set.call(this, v); } });
 const sp = CSSStyleDeclaration.prototype.setProperty; CSSStyleDeclaration.prototype.setProperty = function (n, v, p) { if (n[0] === '-') { const e = [document.documentElement, document.body, document.getElementById('root')].find((x) => x && x.style === this); on(this.parentRule ? 'rule var' : e ? 'var on ' + (e.id || e.tagName) : 'var on element', n + '=' + v); } return sp.call(this, n, v, p); };
 const w = () => new MutationObserver((M) => { for (const m of M) { if (m.type === 'attributes') { const e = m.target; if (e === document.documentElement || e === document.body || e.id === 'root') on('attr ' + (e.id || e.tagName), m.attributeName + '=' + e.getAttribute(m.attributeName)); } else { for (const [q, w2] of [[m.addedNodes, '+'], [m.removedNodes, '-']]) for (const n of q) { if (n.nodeName === '#text' && m.target.nodeName === 'STYLE') on(w2 + 'text in style', n.data); if (n.nodeType === 1) for (const s of [n, ...n.querySelectorAll('style,link')]) if (/^(STYLE|LINK)$/.test(s.tagName)) on(w2 + s.tagName, (s.href || s.textContent)); } } } }).observe(document, { subtree: true, childList: true, attributes: true, characterData: true }); w(); })()"""
try:
    exec(setup)
    with sync_playwright() as pw:
        br = getattr(pw, E).launch(headless=True)
        for step in STEPS:
            route, *acts = step.split("|"); ctx = br.new_context(viewport={"width": 1440, "height": 900}); ctx.add_init_script("(() => { const s = %s; for (const k in s) if (!localStorage.getItem(k)) localStorage.setItem(k, s[k]); })()" % json.dumps(LS)); ctx.add_init_script(SPY); page = ctx.new_page(); page.route("**/api/health*", lambda r: (lambda x: r.fulfill(response=x, json={**x.json(), "chat_only": False, "chat_only_reason": None}))(r.fetch()))
            page.goto(base + route, wait_until="load"); page.wait_for_timeout(9000); CSS and page.add_style_tag(content=CSS)
            def cpu():
                t = 0
                for q in psutil.process_iter(["name", "cmdline"]):
                    try:
                        if re.search(r"WebPr|WebKitWebProcess|WebContent|web-process", (q.info["name"] or "") + " ".join(q.info["cmdline"] or [])[:300]) and q.ppid() != 1 or "WebContent" in (q.info["name"] or ""): c_ = q.cpu_times(); t += c_.user + c_.system
                    except psutil.Error: pass
                return t * 1000
            def pos(rx):
                F = [l["lab"] for l in page.evaluate(FIND, [route, 99])["out"]]
                for l in F:
                    if re.search(rx, l): return page.evaluate(AT, l)
                raise RuntimeError(f"nothing matches {rx}: {F[:60]}")
            def do(x):
                k, rx = x.split(":", 1)
                if k in ("open", "click", "type"): q = pos(rx); page.mouse.click(q["x"], q["y"])
                if k == "key": page.keyboard.press(rx)
            print(f"\n### {E} {step}", page.evaluate("() => document.querySelectorAll('*').length"), "elements", flush=True)
            try:
                for x in acts[:-1]: do(x); page.wait_for_timeout(1500)
                last = acts[-1]; lay = page.evaluate(LAYERS); B = []; U = []; page.wait_for_timeout(1500); u0 = cpu(); page.wait_for_timeout(1500); base_u = cpu() - u0
                if last.startswith("type:"): do(last); page.wait_for_timeout(1200)
                for n in range(REPS):
                    page.evaluate("() => { __log.length = 0; __t0 = performance.now(); __on = true; }"); u0 = cpu()
                    if last.startswith("type:"): page.keyboard.type("1" if n % 2 == 0 else "2")
                    else: do(last)
                    page.wait_for_timeout(1500); U.append(round(cpu() - u0 - base_u)); L = page.evaluate("() => { __on = false; return __log.slice(); }"); b = [int(x[2]) for x in L if x[1] == "BLOCK"]; B.append(sum(b))
                    if n in (0, REPS - 1):
                        print(f"  time {n + 1}: blocked {sum(b)} ms, longest {max(b or [0])}"); c = {}
                        for t, k, v in L: c.setdefault((k, v[:90]) if k != "BLOCK" else (k, ""), []).append(t if k != "BLOCK" else f"{t}:{v}")
                        for (k, v), t in list(c.items())[:26]: print("     ", k, v, f"x{len(t)}" if k != "BLOCK" else t[:12])
                    if not last.startswith("type:"):
                        for _ in range(3):
                            if page.evaluate(LAYERS) <= lay: break
                            page.keyboard.press("Escape"); page.wait_for_timeout(700)
                print("  blocked per time", B, "median", sorted(B)[len(B) // 2], "| CPU over idle", U, "median", sorted(U)[len(U) // 2], "| idle CPU in 1.5 s", round(base_u), flush=True)
            except Exception as e: print("  FAILED", type(e).__name__, str(e)[:500], flush=True)
            ctx.close()
        br.close()
finally:
    for p in reversed([psutil.Process(srv.pid), *psutil.Process(srv.pid).children(recursive=True)] if srv.poll() is None else []):
        try: p.kill()
        except psutil.Error: pass

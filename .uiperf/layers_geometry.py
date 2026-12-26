"""Place and size of everything inside every menu, list and dialog of every page, for one build; two builds are compared with --compare.
layers_geometry.py --src S --dist D --work DIR --python PY --out F.json [--engine webkit] [--only REGEX] [--heights 900,560] [--seconds 300 per page and height]
layers_geometry.py --compare BASE.json BASE_AGAIN.json FIX.json : exit 1 when FIX differs where BASE agrees with itself. Every control is opened twice: the second opening is the one that no longer restyles the page."""
import json, re, sys
from pathlib import Path
a0 = sys.argv[1:]; g = lambda k, d=None: a0[a0.index(k) + 1] if k in a0 else d
if "--compare" in a0:
    i = a0.index("--compare"); X = [json.load(open(f)) for f in a0[i + 1:i + 4]]; bad = noise = same = 0; only = [set(x) for x in X]
    for k in sorted(only[0] & only[1] & only[2]):
        p, q, r = (x[k] for x in X)
        if p != q: noise += 1; continue
        if p == r: same += 1; continue
        bad += 1; print("DIFFERS", k); n = 0
        for u, v in zip(p, r):
            for w, y in zip(u, v):
                if w != y and n < 6: n += 1; print("    base", json.dumps(w)[:170], "\n    fix ", json.dumps(y)[:170])
    long_ = sum(any(l and l[0][5] for l in X[0][k]) for k in only[0]); print(f"RESULT {bad} differ, {same} the same, {noise} not stable between two runs of base; seen only by some runs {len((only[0] | only[1] | only[2]) - (only[0] & only[1] & only[2]))}; layers with a scrolling list {long_}"); sys.exit(bool(bad))
P = Path(__file__).with_name("act_profile.py"); T = P.read_text(); sys.argv = ["act_profile.py", "--src", g("--src"), "--dist", g("--dist"), "--work", g("--work"), "--python", g("--python"), "--act", "click:x"]
exec(T[T.index("import argparse"):T.index("try:\n    exec(setup)")].replace("Path(__file__)", f"Path({str(P)!r})")); E = g("--engine", "webkit"); OUT = {}
GEO = r"""() => { const R = (e) => { const r = e.getBoundingClientRect(); return [r.x, r.y, r.width, r.height].map((v) => Math.round(v * 2) / 2); }; const L = [...document.querySelectorAll('[role=dialog],[role=alertdialog],[role=menu],[role=listbox],[data-radix-popper-content-wrapper]')].filter((e) => e.getBoundingClientRect().width > 3 && getComputedStyle(e).visibility !== 'hidden');
 return L.map((l) => { const S = [...l.querySelectorAll('*'), l].filter((e) => e.scrollHeight > e.clientHeight + 1 && /auto|scroll/.test(getComputedStyle(e).overflowY)); return [[...R(l), 'layer', S.length > 0], ...S.slice(0, 5).map((e) => ['scroller', e.offsetWidth, e.clientWidth, e.scrollWidth, e.scrollHeight]), ...[...l.querySelectorAll('[role^=menuitem],[role=option],[cmdk-item],button,input,label,h2,h3,p')].slice(0, 160).map((e) => [...R(e), e.tagName, (e.innerText || '').replace(/\d+/g, 'N').slice(0, 24)])]; }); }"""
try:
    exec(setup)
    with sync_playwright() as pw:
        br = getattr(pw, E).launch(headless=True)
        for route in ROUTES:
            if g("--only") and not re.search(g("--only"), route): continue
            for H in map(int, g("--heights", "900,560").split(",")):
                ctx = br.new_context(viewport={"width": 1440, "height": H}, reduced_motion="reduce"); ctx.add_init_script("(() => { const s = %s; for (const k in s) if (!localStorage.getItem(k)) localStorage.setItem(k, s[k]); })()" % json.dumps(LS)); ctx.add_init_script("Math.random = () => 0.37;"); page = ctx.new_page(); page.set_default_timeout(9000)
                page.route("**/api/health*", lambda r: (lambda x: r.fulfill(response=x, json={**x.json(), "chat_only": False, "chat_only_reason": None}))(r.fetch())); go = lambda: (page.goto(base + route, wait_until="load", timeout=60000), page.wait_for_timeout(5500)); go(); end = time.time() + int(g("--seconds", "300")); n = 0; path = page.evaluate("() => location.pathname + location.search")
                labs = [l["lab"] for l in page.evaluate(FIND, [route, 3])["out"] if l["kind"] == "click" and not SKIP.search(l["text"])]
                for lab in labs:
                    if time.time() > end: break
                    try:
                        for turn in ("first", "again"):
                            page.evaluate(FIND, [route, 3]); q = page.evaluate(AT, lab)
                            if not q or not (0 <= q["y"] < H): break
                            page.mouse.click(q["x"], q["y"]); page.wait_for_timeout(900)
                            if page.evaluate("() => location.pathname + location.search") != path: go(); break
                            if not page.evaluate(LAYERS): break
                            OUT[f"{route} {H} {lab} [{turn}]"] = page.evaluate(GEO); n += 1
                            for _ in range(4):
                                page.keyboard.press("Escape"); page.wait_for_timeout(350)
                                if not page.evaluate(LAYERS): break
                            else: go(); break
                    except Exception as e: print("  ", route, lab, type(e).__name__, str(e)[:120], flush=True); go()
                print(route, H, len(labs), "controls,", n, "openings", flush=True); ctx.close()
        br.close()
finally:
    Path(g("--out")).parent.mkdir(parents=True, exist_ok=True); Path(g("--out")).write_text(json.dumps(OUT))
    for p in reversed([psutil.Process(srv.pid), *psutil.Process(srv.pid).children(recursive=True)] if srv.poll() is None else []):
        try: p.kill()
        except psutil.Error: pass

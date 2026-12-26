"""Do the live training charts look the same in two builds? Both get the same made-up run live, up to the same last step, then the same actions; every chart's drawing and the page's pixels are compared after each.
live_train_parity.py --src S --dist BASE,FIX --python PY [--steps 200] [--grow 30] [--rl] [--engine webkit] --out DIR"""
import io, json, os, re, sys; from pathlib import Path
WS = Path(os.environ["WORKSPACE"]); T = (WS / "scripts/perf/live_train.py").read_text(); argv = sys.argv[1:]
def take(k, d, flag=False):
    if k not in argv: return d
    i = argv.index(k); v = True if flag else argv[i + 1]; del argv[i:i + (1 if flag else 2)]; return v
OUT = Path(take("--out", "temp/lt_parity")); GROW = int(take("--grow", 30)); STEPS = int(take("--steps", 200)); sys.argv = ["x", *argv, "--steps", str(STEPS)]; os.environ["LT_STOP"] = str(STEPS + GROW); OUT.mkdir(parents=True, exist_ok=True)
exec(T[T.index("import argparse"):T.index("with sync_playwright()")].replace('"LT_RATE": z.rate', '"LT_RATE": z.rate, "LT_STOP": os.environ["LT_STOP"]').replace('rmtree(W, ignore_errors=True); W.mkdir(parents=True)', 'rmtree(W, ignore_errors=True); W.mkdir(parents=True)'))
from PIL import Image, ImageChops
j = (WS / "scripts/perf/sweep.py").read_text(); j = "\n".join(l[4:] for l in j[j.index("    for _ in range(900):"):j.index("    with sync_playwright()")].splitlines())
DOM = r"""() => [...document.querySelectorAll('[data-slot=chart]')].map((e) => { const r = e.getBoundingClientRect(); return [Math.round(r.width), Math.round(r.height), e.innerHTML.replace(/(recharts\d*-|chart-|clipPath|recharts-)[\w«»:-]*?(?=[ "')\]-])/g, '$1ID').replace(/_r_\w+_|«\w+»|:r\w+:/g, 'ID')] })"""
def shoot(page, name, S, full=True): page.wait_for_timeout(700); S[name] = (page.evaluate(DOM), page.screenshot())
def scroller(page, y): page.evaluate("(y) => { const c = document.querySelector('[data-slot=chart]'); let e = c && c.parentElement; while (e && !(e.scrollHeight > e.clientHeight + 40 && /auto|scroll/.test(getComputedStyle(e).overflowY))) e = e.parentElement; (e || document.scrollingElement).scrollTop = y }", y)
R = []
with sync_playwright() as pw:
    br = getattr(pw, z.engine).launch(headless=True)
    for dist in z.dist.split(","):
        shutil.rmtree(W / "home", ignore_errors=True); shutil.copytree(WS / "temp/sweep/home", W / "home"); srv, base = start(STEPS, dist); g["base"] = base; g["srv"] = srv; exec(j, g); S = {}
        try:
            ctx = br.new_context(viewport={"width": 1440, "height": 900}, reduced_motion="reduce"); ctx.add_init_script("(() => { const s = %s; for (const k in s) if (!localStorage.getItem(k)) localStorage.setItem(k, s[k]); })()" % json.dumps(g["LS"])); page = ctx.new_page(); errs = []; page.on("pageerror", lambda e: errs.append(str(e)[:200])); page.on("console", lambda m: m.type == "error" and "Failed to load" not in m.text and errs.append(m.text[:160]))
            def health(r):
                try: x = r.fetch(); k = x.json(); k.update(chat_only=False, chat_only_reason=None, **({"device_type": "cuda"} if "device_type" in k else {})); r.fulfill(response=x, json=k)
                except Exception: r.abort()
            page.route("**/api/health*", health); page.goto(base + "/studio", wait_until="load"); page.add_style_tag(content=".animate-spin, .animate-spin * { visibility: hidden !important } [data-testid=llama-update-banner] { display: none !important }"); page.wait_for_selector("[data-slot=chart] svg", timeout=60000); first = page.evaluate("() => document.body.innerText.match(/Step (\\d+)/)?.[1]")
            page.wait_for_function("(n) => document.body.innerText.includes('Step ' + n + ' /')", arg=STEPS + GROW, timeout=180000); page.wait_for_timeout(6000); shoot(page, "after the live steps", S)
            page.evaluate("() => { window.__pr = null; addEventListener('beforeprint', () => { window.__pr = 0 }); addEventListener('afterprint', () => 0); matchMedia('print').addEventListener('change', () => 0) }")
            if z.engine == "chromium": page.evaluate(f"() => {{ const dom = {DOM}; const was = dom(); window.addEventListener('beforeprint', () => queueMicrotask(() => {{ window.__print = dom() }})); }}"); page.pdf(path=str(OUT / f"{len(R)}.pdf"), print_background=True); page.wait_for_timeout(500); P = page.evaluate("() => window.__print"); S["what print gets"] = (P or [], page.screenshot()); print("charts in the print", len(P or []), "last x label", [re.findall(r">(\d+)</tspan>", c[2])[-1:] for c in (P or [])]); page.wait_for_timeout(500)
            box = page.locator("[data-slot=chart]").first.bounding_box(); page.mouse.move(box["x"] + box["width"] * 0.6, box["y"] + box["height"] * 0.5); shoot(page, "pointer over the loss chart", S); page.mouse.move(5, 890)
            scroller(page, 99999); shoot(page, "scrolled to the end", S)
            box = page.locator("[data-slot=chart]").last.bounding_box(); page.mouse.move(box["x"] + box["width"] * 0.4, box["y"] + box["height"] * 0.4); shoot(page, "pointer over the last chart", S); page.mouse.move(5, 890)
            page.set_viewport_size({"width": 1000, "height": 800}); shoot(page, "smaller window", S); scroller(page, 0); shoot(page, "smaller window, back at the top", S); page.set_viewport_size({"width": 1440, "height": 900})
            page.evaluate("() => document.documentElement.classList.toggle('dark')"); shoot(page, "dark", S); scroller(page, 500); shoot(page, "dark, middle", S); page.evaluate("() => document.documentElement.classList.toggle('dark')"); scroller(page, 0)
            b = page.locator("[data-slot=chart]").first.locator("xpath=ancestor::*[4]"); gear = page.get_by_role("button", name=re.compile("chart settings|charts? ?settings|chart", re.I)).first
            if gear.count():
                gear.click(); shoot(page, "chart settings open", S)
                for r in ("switch", "slider"):
                    for i in range(page.get_by_role(r).count()):
                        e = page.get_by_role(r).nth(i)
                        if not e.is_visible(): continue
                        if r == "switch": e.click()
                        else: e.focus(); [page.keyboard.press("ArrowLeft") for _ in range(6)]
                        shoot(page, f"{r} {i}", S)
                for i in range(page.locator("[role=dialog] [role=combobox]").count()):
                    page.locator("[role=dialog] [role=combobox]").nth(i).click(); page.wait_for_timeout(300); page.keyboard.press("ArrowDown"); page.keyboard.press("Enter"); shoot(page, f"choice {i}", S)
                page.keyboard.press("Escape"); shoot(page, "settings closed", S); scroller(page, 99999); shoot(page, "settings closed, end", S)
            print(Path(dist).name, "first step seen", first, "last", STEPS + GROW, "states", len(S), "charts", len(S["after the live steps"][0]), "errors", errs[:3], flush=True); R.append(S); ctx.close()
        finally: kill(srv)
    br.close()
bad = 0
for k in R[0]:
    a, b = R[0][k], R[1].get(k)
    if b is None: print("MISSING", k); bad += 1; continue
    d = [i for i, (x, y) in enumerate(zip(a[0], b[0])) if x != y]; i0, i1 = (Image.open(io.BytesIO(x[1])).convert("RGB") for x in (a, b)); df = ImageChops.difference(i0, i1); bb = df.getbbox(); px = [max(p) for p in df.getdata()] if bb else []; n = sum(v > 0 for v in px); top = max(px, default=0); same = not d and len(a[0]) == len(b[0])
    if not same or n: bad += 1; i0.save(OUT / f"{k.replace(' ', '_').replace(',', '')}_a.png"); i1.save(OUT / f"{k.replace(' ', '_').replace(',', '')}_b.png")
    if d: x, y = a[0][d[0]][2], b[0][d[0]][2]; q = next((i for i, (u, v) in enumerate(zip(x, y)) if u != v), min(len(x), len(y))); print("   ", x[max(0, q - 60):q + 60], "\n    ", y[max(0, q - 60):q + 60])
    print(f"{'same' if same else 'DRAWING DIFFERS ' + str(d):24} pixels {n:7} strongest {top:3} {bb or ''} {k}")
print("states", len(R[0]), "with a difference", bad)

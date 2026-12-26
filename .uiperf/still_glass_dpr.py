"""Is the sidebar's still glass copy (static-glass.ts) the same picture as Chromium's live blur on scaled screens?
still_glass_dpr.py --repo CHECKOUT --dist DIR --out DIR [--browser chromium] [--headless] [--scales 1,1.25,1.5,1.75,2,2.5] [--looks a,b] [--layouts desk,web] [--args "..."]
Same page, same content: picture 1 with the copy up, then a hidden <canvas> in the wallpaper sends it back to the live blur, picture 2.
Prints, per case, the largest channel difference over the sidebar and the title strip and how many pixels differ by more than 2 and 8, and where."""
import argparse, io, json, sys, shutil, re
from pathlib import Path
ap = argparse.ArgumentParser(); ap.add_argument("--repo", type=Path, required=True); ap.add_argument("--dist", type=Path, required=True); ap.add_argument("--out", type=Path, required=True); ap.add_argument("--browser", default="chromium"); ap.add_argument("--headless", action="store_true")
ap.add_argument("--scales", default="1,1.25,1.5,1.75,2,2.5"); ap.add_argument("--looks", default="liquid-3d,frosted,blurred"); ap.add_argument("--layouts", default="desk,web"); ap.add_argument("--walls", default="image,plain"); ap.add_argument("--args", default=""); a = ap.parse_args()
sys.path.insert(0, str(a.repo / "tests/studio")); a.out.mkdir(parents=True, exist_ok=True)
import numpy as np
from PIL import Image
import _area_matrix as am
from playwright.sync_api import sync_playwright
dist = a.out / "dist_ungated"; shutil.rmtree(dist, ignore_errors=True); shutil.copytree(a.dist, dist); hit = 0
for f in dist.rglob("*.js"):
    s = f.read_text(encoding="utf-8"); n = re.sub(r"(window|globalThis)\.devicePixelRatio===1\?", "true?", s)
    if n != s: hit += 1; f.write_text(n, encoding="utf-8")
print("files with the scaling gate removed:", hit); assert hit == 1, "the gate was not found exactly once"
BOX = """() => { const f = document.querySelector('[data-slot="sidebar-container"][data-windows-glass-frame]'); const s = document.querySelector('[data-slot="sidebar-inner"]').getBoundingClientRect(); const bar = f ? parseFloat(getComputedStyle(document.documentElement).getPropertyValue('--studio-custom-titlebar-height')) || 34 : 0; return { side: [s.left, s.top, s.width, s.height], bar, still: document.querySelectorAll('[data-glass-static]').length, dpr: devicePixelRatio, glass: document.documentElement.getAttribute('data-glass'), w: innerWidth, h: innerHeight }; }"""
def shot(page): return np.asarray(Image.open(io.BytesIO(page.screenshot(scale="device", animations="disabled", caret="hide"))).convert("RGB")).astype(int)
rows = []
def one(br, base, scale, look, layout, wall):
    r = dict(scale=scale, look=look, layout=layout, wall=wall); nc = br.new_context
    br.new_context = lambda **k: nc(viewport={"width": 1440, "height": 900}, device_scale_factor=scale)
    try:
        s = {**am.DEFAULT, "material": look, "theme": "dark"}
        if wall == "image": s["wallpaper"] = {"scope": "all", "conversation": 100}
        pg = am.Page(br, base, 4, {"name": f"{look} {scale}", "base": None, "set": s}, am.settings_tabs()); page = pg.page
        page.goto(f"{base}/chat", wait_until="load"); page.wait_for_function("() => document.documentElement.hasAttribute('data-chat-welcome')", timeout=30000)
        if layout == "desk": assert page.evaluate(am.DESKTOP_FRAME)
        page.mouse.move(1000, 700)
        page.wait_for_function("() => document.querySelector('[data-glass-static]')", timeout=20000); page.wait_for_timeout(1500); b = page.evaluate(BOX); one_ = shot(page); again = shot(page)
        page.evaluate("() => { const w = document.querySelector('.chat-wallpaper:not(.glass-static *)') || document.querySelector('.chat-wallpaper'); const c = document.createElement('canvas'); c.hidden = true; w.append(c); }")
        page.wait_for_function("() => !document.querySelector('[data-glass-static]')", timeout=10000); page.wait_for_timeout(1500); assert page.evaluate(BOX)["still"] == 0; two = shot(page)
        x, y, w, h = [round(v * scale) for v in b["side"]]; bar = round(b["bar"] * scale); d = abs(one_ - two).max(axis=2); noise = abs(one_ - again).max(axis=2); r["size"] = list(one_.shape[:2]); r["box"] = b
        for name, box in {"sidebar": (slice(0 if bar else y, y + h), slice(x, x + w)), **({"title strip": (slice(0, bar), slice(0, one_.shape[1]))} if bar else {}), "window": (slice(None), slice(None))}.items():
            e = d[box]; at = np.argwhere(e > 2); r[name] = dict(max=int(e.max()), over2=int((e > 2).sum()), over8=int((e > 8).sum()), noise=int(noise[box].max()), where=([int(v) for v in at.min(0)] + [int(v) for v in at.max(0)]) if len(at) else None)
        tag = f"{layout}_{look}_{wall}_{scale}"; Image.fromarray(one_.astype("uint8")).save(a.out / f"{tag}_copy.png"); Image.fromarray(two.astype("uint8")).save(a.out / f"{tag}_live.png"); Image.fromarray((d * 20).clip(0, 255).astype("uint8")).save(a.out / f"{tag}_diffx20.png"); pg.close()
    except Exception as e: r["error"] = f"{type(e).__name__}: {str(e)[:300]}"
    finally: br.new_context = nc
    rows.append(r); print(json.dumps(r), flush=True); (a.out / "still_glass_dpr.json").write_text(json.dumps(rows, indent=1))
with sync_playwright() as pw:
    srv, base = am.serve_app(dist); br = pw.chromium.launch(channel=None if a.browser == "chromium" else a.browser, headless=a.headless, args=a.args.split())
    pg = br.new_page(); print("renderer", pg.evaluate("() => { const g = document.createElement('canvas').getContext('webgl'); const e = g && g.getExtension('WEBGL_debug_renderer_info'); return g ? g.getParameter(e ? e.UNMASKED_RENDERER_WEBGL : g.RENDERER) : 'none'; }"), br.version); pg.close()
    for layout in a.layouts.split(","):
        for wall in a.walls.split(","):
            for look in a.looks.split(","):
                for scale in [float(v) for v in a.scales.split(",")]: one(br, base, scale, look, layout, wall)
    br.close(); srv.shutdown()
print("\n| layout | backdrop | look | scale | sidebar max / px>2 / px>8 | title strip max / px>2 / px>8 | noise |\n|---|---|---|---|---|---|---|")
for r in rows:
    f = lambda k: f"{r[k]['max']} / {r[k]['over2']} / {r[k]['over8']}" if k in r else "-"
    print(f"| {r['layout']} | {r['wall']} | {r['look']} | {r['scale']} | {f('sidebar') if 'error' not in r else r['error'][:120]} | {f('title strip')} | {r.get('window', {}).get('noise', '-')} |")

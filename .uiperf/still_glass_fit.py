"""Find the mirror offset Chromium uses at the right / bottom edge of a live backdrop blur on scaled screens.
still_glass_fit.py REPO DIST(ungated) SCALE LOOK LAYOUT  -> per offset (device px): max difference at the right and bottom edge."""
import io, json, sys
from pathlib import Path
repo, dist, scale, look, layout = Path(sys.argv[1]), Path(sys.argv[2]), float(sys.argv[3]), sys.argv[4], sys.argv[5]
sys.path.insert(0, str(repo / "tests/studio"))
import numpy as np
from PIL import Image
import _area_matrix as am
from playwright.sync_api import sync_playwright
def shot(page): return np.asarray(Image.open(io.BytesIO(page.screenshot(scale="device", animations="disabled", caret="hide"))).convert("RGB")).astype(int)
SHIFT = """([dx, dy]) => { let n = 0; const g = document.querySelector('.glass-static-copy'); const r = -parseFloat(g.style.left);
 for (const t of g.querySelectorAll('.glass-static-tile')) { const c = t.firstElementChild, L = parseFloat(t.style.left), T = parseFloat(t.style.top); c.dataset.l ??= parseFloat(c.style.left); c.dataset.t ??= parseFloat(c.style.top);
  const right = L > r && t.style.transform.startsWith('scale(-1'), low = T > r && / -1\\)$/.test(t.style.transform); c.style.left = (Number(c.dataset.l) - (right ? 2 * dx : 0)) + 'px'; c.style.top = (Number(c.dataset.t) - (low ? 2 * dy : 0)) + 'px'; n += right + low; } return [n, r, g.style.filter, g.offsetWidth, g.offsetHeight]; }"""
with sync_playwright() as pw:
    srv, base = am.serve_app(dist); br = pw.chromium.launch(headless=True); nc = br.new_context
    br.new_context = lambda **k: nc(viewport={"width": 1440, "height": 900}, device_scale_factor=scale)
    s = {**am.DEFAULT, "material": look, "theme": "dark", "wallpaper": {"scope": "all", "conversation": 100}}
    pg = am.Page(br, base, 4, {"name": "fit", "base": None, "set": s}, am.settings_tabs()); page = pg.page
    page.goto(f"{base}/chat", wait_until="load"); page.wait_for_function("() => document.documentElement.hasAttribute('data-chat-welcome')", timeout=30000)
    if layout == "desk": assert page.evaluate(am.DESKTOP_FRAME)
    page.mouse.move(1000, 700); page.wait_for_function("() => document.querySelector('[data-glass-static]')", timeout=20000); page.wait_for_timeout(1200)
    copies = {}
    for d in (-3, -2, -1.5, -1, -0.5, 0, 0.5, 1, 1.5, 2, 3):
        print("shift", d, page.evaluate(SHIFT, [d / scale, d / scale])); page.wait_for_timeout(300); copies[d] = shot(page)
    page.evaluate("() => { const c = document.createElement('canvas'); c.hidden = true; document.querySelector('.chat-wallpaper:not(.glass-static *)').append(c); }")
    page.wait_for_function("() => !document.querySelector('[data-glass-static]')", timeout=10000); page.wait_for_timeout(1200); live = shot(page)
    H, WW = live.shape[:2]; side = round(280 * scale); bar = round(34 * scale)
    for d, c in copies.items():
        e = abs(c - live).max(axis=2); right = e[:bar, -140:] if layout == "desk" else e[:-160, side - 140:side]; low = e[-140:, :side - (0 if layout == "desk" else 140)]
        print(json.dumps({"shift_device_px": d, "right_max": int(right.max()), "right_mean": round(float(right.mean()), 3), "bottom_max": int(low.max()), "bottom_mean": round(float(low.mean()), 3)}))
    c = copies[0]; col = side // 2
    print("bottom profile live - copy, green, last 60 device px:", (live[-60:, col, 1] - c[-60:, col, 1]).tolist()); print("live", live[-60:, col, 1].tolist())
    np.savez_compressed("/tmp/x.npz" if False else str(Path(__file__).resolve().parents[2] / "temp" / f"fit_{layout}_{look}_{scale}.npz"), live=live.astype("uint8"), copy=c.astype("uint8")); pg.close(); br.close(); srv.shutdown()

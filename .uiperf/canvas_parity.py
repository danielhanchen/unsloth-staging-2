"""The ember and snow drawing calls on a canvas and through an OffscreenCanvas: same pixels? canvas_parity.py [--browser chromium|msedge] [--args "..."]"""
import argparse, io, json
from PIL import Image, ImageChops
from playwright.sync_api import sync_playwright
ap = argparse.ArgumentParser(); ap.add_argument("--browser", default="chromium"); ap.add_argument("--args", default=""); a = ap.parse_args()
PAGE = """<body style="margin:0;background:#12301c"><canvas id=c style="display:block;width:1440px;height:900px"></canvas><script>
const c = document.getElementById('c'), off = location.hash === '#off', b = off ? c.transferControlToOffscreen() : c, x = b.getContext('2d'), d = 1.5; let s = 7; const r = () => (s = s * 16807 % 2147483647) / 2147483647;
b.width = 1440 * d; b.height = 900 * d; x.setTransform(d, 0, 0, d, 0, 0); let n = 0;
const stamp = document.createElement('canvas'); stamp.width = stamp.height = 64; const y = stamp.getContext('2d'), g = y.createRadialGradient(32, 32, 0, 32, 32, 32); g.addColorStop(0, 'rgba(255,214,120,1)'); g.addColorStop(1, 'rgba(196,52,14,0)'); y.fillStyle = g; y.fillRect(0, 0, 64, 64);
const frame = () => { s = 7; x.clearRect(0, 0, 1440, 900); x.globalCompositeOperation = 'lighter';
  for (let i = 0; i < 60; i++) { const px = r() * 1440, py = r() * 900, z = .7 + r(), al = r(); x.fillStyle = `rgba(255,${100 + r() * 90 | 0},50,${al * .22})`; x.beginPath(); x.arc(px, py, z * 3.2, 0, Math.PI * 2); x.fill(); x.fillStyle = `rgba(255,150,50,${al})`; x.beginPath(); x.arc(px, py, z, 0, Math.PI * 2); x.fill(); }
  for (let i = 0; i < 60; i++) { x.globalAlpha = r() * .3; const q = 4 + r() * 14; x.drawImage(stamp, r() * 1440, r() * 900, q * 2, q * 2.5); } x.globalAlpha = 1; if (++n < 12) requestAnimationFrame(frame); else document.title = 'done'; }; frame(); </script>"""
with sync_playwright() as pw:
    br = pw.chromium.launch(channel=None if a.browser == "chromium" else a.browser, headless=True, args=a.args.split()); shots = {}
    for k in ("", "#off"):
        ctx = br.new_context(viewport={"width": 1440, "height": 900}, device_scale_factor=2); p = ctx.new_page(); p.route("http://t.test/", lambda r: r.fulfill(content_type="text/html", body=PAGE)); p.goto("http://t.test/" + k); p.wait_for_function("() => document.title === 'done'"); p.wait_for_timeout(700); shots[k] = Image.open(io.BytesIO(p.screenshot())).convert("RGB")
        if not k: print("renderer", p.evaluate("() => { const g = document.createElement('canvas').getContext('webgl'); const e = g?.getExtension('WEBGL_debug_renderer_info'); return g ? g.getParameter(e ? e.UNMASKED_RENDERER_WEBGL : g.RENDERER) : 'none'; }"))
    d = ImageChops.difference(shots[""], shots["#off"]).convert("L"); h = d.histogram(); bg = Image.new("RGB", shots[""].size, "#12301c"); drawn = sum(ImageChops.difference(shots[""], bg).convert("L").histogram()[1:]); print("drawn pixels", drawn, "different pixels", sum(h[1:]), "largest step", max(i for i, v in enumerate(h) if v)); br.close()

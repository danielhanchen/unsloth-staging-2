"""Small dots on a window-sized canvas: which way to draw them makes the browser keep multisampled buffers, and do they look the same?
dots_msaa.py --browser chromium|msedge [--args "..."] [--out DIR] [--dark 0|1]"""
import argparse, io, json, collections, re, statistics as st
from pathlib import Path
from PIL import Image, ImageChops
from playwright.sync_api import sync_playwright
ap = argparse.ArgumentParser(); ap.add_argument("--browser", default="chromium"); ap.add_argument("--args", default=""); ap.add_argument("--out", type=Path, default=Path("dots")); ap.add_argument("--engine", default="chromium"); ap.add_argument("--modes", default="none,arc,roundRect,ellipse,gradient,sprite"); a = ap.parse_args(); a.out.mkdir(parents=True, exist_ok=True)
PAGE = """<body style="margin:0;background:%s"><canvas id=c style="display:block;width:1440px;height:900px"></canvas><script>
const [mode, light] = location.hash.slice(1).split('-'), c = document.getElementById('c'), x = c.getContext('2d'), d = 1.5; c.width = 1440 * d; c.height = 900 * d; x.setTransform(d, 0, 0, d, 0, 0); let n = 0, s;
const rnd = () => (s = s * 16807 %% 2147483647) / 2147483647, T = Math.PI * 2;
const dot = { none() {}, arc(X, Y, r) { x.beginPath(); x.arc(X, Y, r, 0, T); x.fill(); }, ellipse(X, Y, r) { x.beginPath(); x.ellipse(X, Y, r, r, 0, 0, T); x.fill(); }, roundRect(X, Y, r) { x.beginPath(); x.roundRect(X - r, Y - r, r * 2, r * 2, r); x.fill(); },
  gradient(X, Y, q, C, A) { const e = .5 / d, r = Math.sqrt(Math.max(e * e, q * q - e * e / 3)), g = x.createRadialGradient(X, Y, r - e, X, Y, r + e); g.addColorStop(0, `rgba(${C},${A})`); g.addColorStop(1, `rgba(${C},0)`); x.fillStyle = g; const R = r + e; x.fillRect(X - R, Y - R, R * 2, R * 2); },
  cached(X, Y, r, C, A) { const st = Math.log(1.05), R = r * d, k = Math.round(Math.log(R) / st), z = Math.exp(k * st), K = k + C; let S = kept.get(K); if (!S) { const m = Math.sqrt(Math.max(.25, z * z - 1 / 12)), g = x.createRadialGradient(0, 0, m - .5, 0, 0, m + .5); g.addColorStop(0, `rgb(${C})`); g.addColorStop(1, `rgba(${C},0)`); S = [m + .5, g]; kept.set(K, S); } x.setTransform(R / z, 0, 0, R / z, X * d, Y * d); x.globalAlpha = A; x.fillStyle = S[1]; x.fillRect(-S[0], -S[0], S[0] * 2, S[0] * 2); x.globalAlpha = 1; x.setTransform(d, 0, 0, d, 0, 0); }, 
  sprite(X, Y, r, C, A) { const k = C; let S = stamps.get(k); if (!S) { S = document.createElement('canvas'); S.width = S.height = 64; const y = S.getContext('2d'); y.fillStyle = `rgb(${C})`; y.beginPath(); y.arc(32, 32, 30, 0, T); y.fill(); stamps.set(k, S); } const R = r * 32 / 30; x.globalAlpha = A; x.drawImage(S, X - R, Y - R, R * 2, R * 2); x.globalAlpha = 1; } }, stamps = new Map(), kept = new Map();
const frame = () => { s = 7; x.clearRect(0, 0, 1440, 900); x.globalCompositeOperation = light ? 'source-over' : 'lighter';
  for (let i = 0; i < 60; i++) { const X = 12 + (i %% 10) * 140 + rnd() * 9, Y = 30 + (i / 10 | 0) * 140 + rnd() * 9, r = .7 + rnd() * 1.3, A = .15 + rnd() * .8, C = `255,${100 + (rnd() * 6 | 0) * 16},50`; for (const [R, B] of [[r * 3.2, A * .22], [r, A]]) { x.fillStyle = `rgba(${C},${B})`; dot[mode](X, Y, R, C, B); } }
  if (++n < 90) requestAnimationFrame(frame); else document.title = 'done'; }; frame(); </script>"""
def dump(br, page):
    c = br.new_browser_cdp_session(); ev, done = [], []; c.on("Tracing.dataCollected", lambda d: ev.extend(d["value"])); c.on("Tracing.tracingComplete", lambda d: done.append(1))
    c.send("Tracing.start", {"traceConfig": {"includedCategories": ["disabled-by-default-memory-infra"], "excludedCategories": ["*"], "memoryDumpConfig": {"triggers": []}}, "transferMode": "ReportEvents"}); page.wait_for_timeout(300)
    c.send("Tracing.requestMemoryDump", {"deterministic": False, "levelOfDetail": "detailed"}); page.wait_for_timeout(300); c.send("Tracing.end")
    for _ in range(100):
        if done: break
        page.wait_for_timeout(100)
    tot = collections.Counter(); ms = []
    for e in ev:
        for n, v in ((e.get("args", {}).get("dumps") or {}).get("allocators") or {}).items():
            at = v.get("attrs") or {}; z = at.get("size", {}).get("value"); z = int(z, 16) / 2**20 if z else 0
            if re.match(r"skia/gpu_resources/resource_|gpu/dawn/device_[^/]+/texture|gpu/shared_images/client_[^/]+/mailbox_[^/]+$", n):
                k = n.split("/")[0] + "/" + n.split("/")[1]; tot[k] += z; lab = at.get("label", {}).get("value", "")
                if re.search("MSAA|DepthStencil", str(lab)): ms.append(f"{lab} {at.get('dimensions', {}).get('value')} {z:.0f} MB")
    return tot, ms
rows = []
with sync_playwright() as pw:
    for light in ("", "light"):
        shots = {}
        for mode in a.modes.split(","):
            br = getattr(pw, a.engine).launch(headless=True, **(dict(channel=None if a.browser == "chromium" else a.browser, args=a.args.split()) if a.engine == "chromium" else {})); ctx = br.new_context(viewport={"width": 1440, "height": 900}, device_scale_factor=2); p = ctx.new_page()
            p.route("http://t.test/", lambda r: r.fulfill(content_type="text/html", body=PAGE % ("#f6f1e8" if light else "#12301c"))); p.goto(f"http://t.test/#{mode}-{light}"); p.wait_for_function("() => document.title === 'done'", timeout=90000); p.wait_for_timeout(400)
            tot, ms = dump(br, p) if a.engine == 'chromium' else (collections.Counter(), []); shots[mode] = im = Image.open(io.BytesIO(p.screenshot())).convert("RGB"); im.save(a.out / f"{light or 'dark'}_{mode}.png")
            if mode == "none":
                rend = p.evaluate("() => { const g = document.createElement('canvas').getContext('webgl'); const e = g?.getExtension('WEBGL_debug_renderer_info'); return g ? g.getParameter(e ? e.UNMASKED_RENDERER_WEBGL : g.RENDERER) : 'none'; }"); print("renderer", rend, br.version, flush=True)
            row = dict(look=light or "dark", mode=mode, dawn=round(tot["gpu/dawn"]), skia=round(tot["skia/gpu_resources"]), shared=round(tot["gpu/shared_images"]), msaa=ms)
            if mode not in ("none", "arc") and "arc" in shots:
                A, B, N = shots["arc"], im, shots["none"]; df = ImageChops.difference(A, B).convert("L"); h = df.histogram(); m = lambda i: sum(k * v for k, v in enumerate(ImageChops.difference(i, N).convert("L").histogram())); dr = sum(ImageChops.difference(A, N).convert("L").histogram()[1:])
                row |= dict(drawn=dr, differ=sum(h[1:]), over2=sum(h[3:]), over8=sum(h[9:]), largest=max(i for i, v in enumerate(h) if v), light_ratio=round(m(B) / max(1, m(A)), 4))
            rows.append(row); print(json.dumps(row), flush=True); br.close()
(a.out / "dots.json").write_text(json.dumps(rows, indent=1))

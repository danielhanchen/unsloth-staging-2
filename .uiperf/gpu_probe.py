"""Which way of starting Edge draws the page on the graphics card, and does the OS counter see it? Last line: "PICK <args>" or "PICK NONE <reason>" (exit 1).
Per way: Edge's own report (edge://gpu), GPU memory blank -> 24 full-size patterned layers (about 150 MB if the card draws them) -> 256 MB of WebGL textures (control for the counter)."""
import re, subprocess, sys
import psutil
from playwright.sync_api import sync_playwright
D3D = "--use-angle=d3d11 --ignore-gpu-blocklist --enable-gpu-rasterization"
WAYS = [("window", ""), ("window d3d11", D3D), ("no window", "--headless=new"), ("no window d3d11", "--headless=new " + D3D)]
LAYERS = "<body style='margin:0'>" + "".join(f"<div style='position:absolute;inset:{i}px;will-change:transform;opacity:.9;background:repeating-linear-gradient({i*7}deg,#{i%10}3{i%7}9{i%9}5,#fff {3+i}px,#2{i%8}4 {9+i}px)'>layer {i}</div>" for i in range(24))
TEX = """() => { const g = document.createElement('canvas').getContext('webgl'); if (!g) return 'no webgl'; window.__g = g; window.__t = []; const px = new Uint8Array(2048*2048*4).fill(120);
  for (let i = 0; i < 16; i++) { const t = g.createTexture(); g.bindTexture(g.TEXTURE_2D, t); g.texImage2D(g.TEXTURE_2D, 0, g.RGBA, 2048, 2048, 0, g.RGBA, g.UNSIGNED_BYTE, px); window.__t.push(t); } g.finish();
  const e = g.getExtension('WEBGL_debug_renderer_info'); return (e ? g.getParameter(e.UNMASKED_RENDERER_WEBGL) : 'unknown') + ' error ' + g.getError(); }"""
DEEP = "() => { const out = []; const walk = (n) => { if (n.nodeType === 3) out.push(n.textContent); if (n.shadowRoot) walk(n.shadowRoot); for (const c of n.childNodes) if (!/^(STYLE|SCRIPT)$/.test(c.nodeName)) walk(c); }; walk(document.body); return out.map((x) => x.trim()).filter(Boolean).join('\\n'); }"
def gpu(pids):
    ps = "$ErrorActionPreference='SilentlyContinue';(Get-Counter '\\GPU Process Memory(*)\\Dedicated Usage','\\GPU Process Memory(*)\\Shared Usage').CounterSamples | ForEach-Object { \"$($_.Path)|$($_.CookedValue)\" }"
    out = subprocess.run(["powershell", "-NoProfile", "-Command", ps], capture_output=True, text=True, timeout=60).stdout
    return sum(float(m[2].replace(",", ".")) for m in re.finditer(r"pid_(\d+)_[^|\n]*\|([\d.,E+]+)", out, re.I) if int(m[1]) in pids) / 2**20
pick = None; why = "no way started"
with sync_playwright() as p:
    for name, args in WAYS:
        me = psutil.Process(); before = {c.pid for c in me.children(recursive=True)}
        try:
            br = p.chromium.launch(channel="msedge", headless=False, args=["--window-size=1920,1080", *args.split()]); ctx = br.new_context(no_viewport=True); pg = ctx.new_page(); pids = lambda: {c.pid for c in me.children(recursive=True)} - before
            try:
                pg.goto("edge://gpu", timeout=20000); pg.wait_for_timeout(4000); text = pg.evaluate(DEEP); lines = [" ".join(x.split()) for x in re.findall(r"(?:Compositing|Rasterization|WebGL|Canvas)\s*:?\s*\n?[^\n]+", text)][:4]
            except Exception as e: lines = [f"edge://gpu failed: {str(e)[:120]}"]
            pg.close(); pg = ctx.new_page(); pg.goto("about:blank"); pg.wait_for_timeout(3000); a = gpu(pids()); pg.set_content(LAYERS); pg.wait_for_timeout(4000); b = gpu(pids()); r = pg.evaluate(TEX); pg.wait_for_timeout(3000); c = gpu(pids()); br.close()
            counter, page = c - b >= 128, b - a >= 40; ok = counter and page
            print(f"{name:16} blank {a:.0f} -> layers {b:.0f} -> textures {c:.0f} MB | counter {'works' if counter else 'DOES NOT SEE 256 MB'} | page on the card: {'yes' if page else 'no'} | {r} | {'; '.join(lines)}", flush=True)
            if ok and pick is None: pick = f"--window-size=1920,1080 {args}".strip()
            elif not ok: why = "the counter does not see a known 256 MB" if not counter else "the card is reached, but the page itself is not drawn on it"
        except Exception as e: print(f"{name:16} FAILED {type(e).__name__}: {str(e)[:220]}", flush=True)
print("PICK", pick or f"NONE {why}"); sys.exit(pick is None)

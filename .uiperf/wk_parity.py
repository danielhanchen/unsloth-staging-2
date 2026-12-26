"""Pixel parity of dists as the Linux Desktop draws them (Playwright WebKit or Chromium, title-bar frame emulated).
wk_parity.py --dists main=D,pr=D[,fix=D] --out DIR [--engine webkit|chromium] [--looks frosted,liquid-3d,transparent] [--themes light,dark] [--scenes welcome,chat,mid]
First dist is the reference. Prints per scene: pixels off by more than 4/255, largest step, bounding box; exit 1 if any pair differs."""
import argparse, json, os, shutil, sys, tempfile
from pathlib import Path
from urllib.parse import urlparse
ap = argparse.ArgumentParser(); ap.add_argument("--dists", required=True); ap.add_argument("--out", type=Path, required=True); ap.add_argument("--repo", type=Path, default=Path(os.environ["WORKSPACE"])/"unsloth")
ap.add_argument("--engine", default="webkit"); ap.add_argument("--looks", default="frosted,liquid-3d,transparent"); ap.add_argument("--themes", default="light,dark"); ap.add_argument("--scenes", default="welcome,chat,mid"); ap.add_argument("--dpr", default="1.25")
ap.add_argument("--aa", action="store_true", help="also shoot the reference twice (noise floor)"); ap.add_argument("--css", default="", help="NAME=FILE: extra stylesheet for one dist")
a = ap.parse_args(); sys.path.insert(0, str(a.repo/"tests/studio"))
import _area_matrix as am
from PIL import Image, ImageChops
from playwright.sync_api import sync_playwright
a.out.mkdir(parents=True, exist_ok=True)
DESK = """() => { const r = document.documentElement; r.classList.add('tauri', 'render-linux'); r.style.setProperty('--studio-custom-titlebar-height', '34px');
  const c = document.querySelector('[data-slot="sidebar-container"]'); if (c) c.setAttribute('data-windows-glass-frame', 'true'); return !!c; }"""
STILL = "*,*::before,*::after{animation:none!important;transition:none!important;caret-color:transparent!important}[data-sonner-toaster]{display:none!important}"
FACTS = """() => { const rowTop = (() => { const r = document.querySelector('[data-role][aria-posinset="40"]'), w = document.querySelector('.aui-thread-viewport'); return r && w ? [r.getBoundingClientRect().top, w.scrollTop, w.scrollHeight] : null })(); const q = s => document.querySelector(s), cs = (e, p) => e ? getComputedStyle(e, p) : null; const r = document.documentElement;
  const f = q('[data-windows-glass-frame]'), v = q('.aui-thread-viewport'), c = q('.unsloth-composer-surface');
  return { rowTop, welcome: r.hasAttribute('data-chat-welcome'), ready: r.hasAttribute('data-chat-wallpaper-workspace-ready'), glass: r.getAttribute('data-glass') || (r.hasAttribute('data-glass-clear') ? 'clear' : null),
    before: f && [cs(f, '::before').width, cs(f, '::before').maskImage.slice(0, 24), cs(f, '::before').clipPath.slice(0, 24)], after: f && [cs(f, '::after').content, cs(f, '::after').width, cs(f, '::after').height],
    mask: v && cs(v).maskImage.slice(0, 24), composerBlur: c && (cs(c).backdropFilter || cs(c).webkitBackdropFilter), blursInViewport: v ? [...v.querySelectorAll('*')].flatMap((e) => ['', '::before', '::after'].filter((x) => { const k = getComputedStyle(e, x || null), b = k.backdropFilter || k.webkitBackdropFilter; return b && b !== 'none' && (!x || k.content !== 'none') }).map((x) => String(e.className.baseVal ?? e.className).slice(0, 60) + x)).slice(0, 12) : [], composerInViewport: !!(c && c.closest('.aui-thread-viewport')), parked: document.querySelectorAll('[data-scroller-parked]').length, code: document.querySelectorAll('[data-streamdown="code-block-body"]').length }; }"""
def shoot(br, base, name, look, theme, css, dpr):
    api = am.Api(40); ctx = br.launch_persistent_context(tempfile.mkdtemp(dir=a.out), headless=True, viewport={"width": 1440, "height": 900}, device_scale_factor=dpr, user_agent="Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/605.1.15 (KHTML, like Gecko) Version/27.0 Safari/605.1.15" if a.engine == "webkit" else None)
    ctx.add_init_script("Object.defineProperty(Navigator.prototype,'platform',{get:()=>'Linux x86_64'});")
    ctx.add_init_script("(() => { let s = 7; Math.random = () => { s = (s + 0x6D2B79F5) | 0; let t = Math.imul(s ^ (s >>> 15), 1 | s); t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t; return ((t ^ (t >>> 14)) >>> 0) / 4294967296 } })();")
    mode = {**am.DEFAULT, "material": look, "theme": theme}
    ctx.add_init_script("(() => { const v = %s; for (const k in v) localStorage.setItem(k, v[k]); })()" % json.dumps({"unsloth_auth_token": am.auth_token(), "unsloth_auth_refresh_token": "r", "unsloth_window_material": am.material_storage(mode), "theme": theme}))
    ctx.route(lambda u: urlparse(u).path.startswith("/api/"), api.handle); ctx.route(lambda u: not u.startswith((base, "blob:", "data:")), lambda r: r.fulfill(status=204, body=""))
    pg = ctx.new_page(); pg.set_default_timeout(150000); pg.set_default_navigation_timeout(150000); shots = {}
    chat = f"{base}/chat?thread={api.rec['id']}"; pg.goto(chat, wait_until="load"); pg.wait_for_function(am.THREAD_LOADED, arg=80)
    pg.wait_for_function("async () => (await indexedDB.databases()).some((d) => d.name && d.name.startsWith('unsloth-chat-background'))", timeout=40000); pg.wait_for_timeout(500)
    for _ in range(20):
        seeded = pg.evaluate("async (x) => { try { return await (%s)(x) } catch (e) { return 'ERR ' + (e && (e.name + ': ' + e.message)) } }" % am.SEED_WALLPAPER, {"scope": "all", "conversation": 100, "blur": 0})
        if seeded == "ok": break
        pg.wait_for_timeout(1500)
    assert seeded == "ok", seeded
    def ready():
        pg.wait_for_function("() => document.documentElement.hasAttribute('data-chat-wallpaper-ready')"); assert pg.evaluate(DESK); pg.add_style_tag(content=STILL + css); pg.mouse.move(1435, 450); pg.wait_for_timeout(2500)
    for sc in a.scenes.split(","):
        if sc == "welcome": pg.goto(f"{base}/chat", wait_until="load"); pg.wait_for_function("() => document.documentElement.hasAttribute('data-chat-welcome')")
        else: pg.goto(chat, wait_until="load"); pg.wait_for_function(am.THREAD_LOADED, arg=80)
        ready()
        if sc == "mid": pg.evaluate("""async () => { const v = document.querySelector('.aui-thread-viewport'), nap = (ms) => new Promise((r) => setTimeout(r, ms)); let calm = 0;
            for (let i = 0; i < 60 && calm < 4; i++) { let row = v.querySelector('[data-role][aria-posinset="40"]'); if (!row) { v.scrollTop = v.scrollHeight / 2; await nap(400); continue }
              const off = Math.round(row.getBoundingClientRect().top - v.getBoundingClientRect().top - 120); if (Math.abs(off) > 0) { v.scrollTop += off; calm = 0 } else calm++; await nap(400) } return calm }"""); pg.wait_for_timeout(1000)
        p = a.out / f"{look}_{theme}_{sc}_{dpr:g}x_{name}.png"; pg.screenshot(path=str(p)); shots[sc] = (p, pg.evaluate(FACTS))
    ctx.close(); return shots
def diff(x, y):
    A, B = Image.open(x).convert("RGB"), Image.open(y).convert("RGB")
    if A.size != B.size: return ("size", A.size, B.size)
    d = ImageChops.difference(A, B); g = d.convert("RGB").split(); m = ImageChops.lighter(ImageChops.lighter(g[0], g[1]), g[2]); h = m.histogram(); over = sum(h[5:]); top = max(i for i, n in enumerate(h) if n)
    return over, top, m.point(lambda v: 255 if v > 4 else 0).getbbox()
bad = 0; css = dict(x.split("=", 1) for x in a.css.split(",")) if a.css else {}
with sync_playwright() as p:
    br = getattr(p, a.engine); print(a.engine, flush=True)
    ds = [x.split("=", 1) for x in a.dists.split(",")]; 
    if a.aa: ds.insert(1, [ds[0][0] + "-again", ds[0][1]])
    srv = {n: am.serve_app(Path(d))[1] for n, d in ds}
    for look in a.looks.split(","):
        for theme, dpr in [(t, float(x)) for t in a.themes.split(",") for x in a.dpr.split(",")]:
            got = {n: shoot(br, srv[n], n, look, theme, Path(css[n]).read_text() if n in css else "", dpr) for n, _ in ds}; ref = ds[0][0]
            for sc in a.scenes.split(","):
                if look == a.looks.split(",")[0] and theme == a.themes.split(",")[0] and a.dpr.startswith(f"{dpr:g}"):
                    for n, _ in ds: print("   facts", sc, n, json.dumps(got[n][sc][1]), flush=True)
                for n, _ in ds[1:]:
                    r = diff(got[ref][sc][0], got[n][sc][0]); differs = r[0] != 0; bad += differs and not n.endswith("-again")
                    print(f"{look:12} {theme:5} {dpr:g}x {sc:8} {n:12} px>4: {r[0]}  max step: {r[1]}  box: {r[2]}", flush=True)
for d in a.out.glob('tmp*'): shutil.rmtree(d, ignore_errors=True)
sys.exit(1 if bad else 0)

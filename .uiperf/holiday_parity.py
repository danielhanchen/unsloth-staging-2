"""Same picture? Freezes the holiday lights of two builds at the same moments and compares every pixel; also samples how the lights move."""
import argparse, json, sys, io
from pathlib import Path
ap = argparse.ArgumentParser(); ap.add_argument("--repo", type=Path, required=True); ap.add_argument("--dist", action="append", required=True); ap.add_argument("--out", type=Path, required=True); ap.add_argument("--browser", default="chromium"); ap.add_argument("--args", default=""); a = ap.parse_args()
sys.path.insert(0, str(a.repo.resolve() / "tests/studio")); a.out.mkdir(parents=True, exist_ok=True)
import _area_matrix as am
from PIL import Image, ImageChops
from playwright.sync_api import sync_playwright
ON = {"greetings": True, "snow": False, "embers": False, "frost": True, "lights": True}; ALL = {**ON, "snow": True, "embers": True}
MOMENTS = [0, 400, 1100, 2300, 4700]
LOOKS = {"dark glass": ("dark", "liquid-3d", True, False), "light glass": ("light", "liquid-3d", True, False), "dark glass desktop": ("dark", "liquid-3d", True, True), "dark solid": ("dark", "solid", False, False)}
FREEZE = """(t) => { const P = window.__ct ??= Object.getOwnPropertyDescriptor(Animation.prototype, 'currentTime');
  Object.defineProperty(Animation.prototype, 'currentTime', { configurable: true, get: P.get, set() {} });
  let n = 0; for (const x of document.getAnimations()) { const name = x.animationName || ''; if (/^(holiday|deco|fireside)-/.test(name)) { x.pause(); P.set.call(x, t); n++; } } return n; }"""
MOVE = """() => new Promise((done) => { const b = document.querySelector('.holiday-bulb-glow'); const t0 = performance.now(), v = []; const f = () => { const o = Number(getComputedStyle(b).opacity); if (!v.length || v[v.length - 1][1] !== o) v.push([Math.round(performance.now() - t0), o]); performance.now() - t0 < 5000 ? requestAnimationFrame(f) : done(v); }; f(); })"""
def shoot(pw, label, dist, look):
    theme, material, wall, desk = LOOKS[look]; br = pw.chromium.launch(channel=None if a.browser == "chromium" else a.browser, headless=True, args=a.args.split()); srv, base = am.serve_app(Path(dist)); nc = br.new_context; shots = {}
    def ctx(**k):
        x = nc(viewport={"width": 1440, "height": 900}, device_scale_factor=2); x.add_init_script("localStorage.setItem('unsloth_holiday', %s)" % json.dumps(json.dumps({"state": ON, "version": 0}))); x.add_init_script("window.__UNSLOTH_SOFTWARE_COMPOSITING__ = false; (() => { let n = 7; Math.random = () => { n = (n * 16807) % 2147483647; return n / 2147483647; }; })()"); return x
    br.new_context = ctx
    try:
        s = {**am.DEFAULT, "material": material, "theme": theme, "palette": "evergreen", "season": "christmas"}
        if wall: s["wallpaper"] = {"scope": "all", "conversation": 100}
        pg = am.Page(br, base, 6, {"name": look, "base": None, "set": s}, am.settings_tabs()); page = pg.page
        page.goto(f"{base}/chat", wait_until="load"); page.wait_for_function("() => document.documentElement.hasAttribute('data-chat-welcome')", timeout=30000); page.mouse.move(700, 120)
        if desk: assert page.evaluate(am.DESKTOP_FRAME), "no sidebar to frame"
        page.wait_for_timeout(6000); assert page.locator('[data-testid="holiday-lights"]').count() and page.locator('[data-testid="holiday-frost"]').count(), "no lights"
        move = page.evaluate(MOVE)
        for t in MOMENTS:
            n = page.evaluate(FREEZE, t); assert n > 5, f"only {n} animations"; page.wait_for_timeout(700); shots[t] = page.screenshot(animations="allow", caret="hide")
        pg.close()
    finally: br.close(); srv.shutdown()
    return shots, move, n
dists = dict(d.split("=", 1) for d in a.dist); (l0, d0), (l1, d1) = dists.items(); rows = []
with sync_playwright() as pw:
    for look in LOOKS:
        try:
            r = {k: shoot(pw, k, d, look) for k, d in (("main", d0), ("main again", d0), ("fix", d1))}
            for t in MOMENTS:
                im = {k: Image.open(io.BytesIO(v[0][t])).convert("RGB") for k, v in r.items()}; row = dict(look=look, moment=t, animations=r["fix"][2])
                for k in ("main again", "fix"):
                    d = ImageChops.difference(im["main"], im[k]); px = sum(1 for p in d.convert("L").getdata() if p) if d.getbbox() else 0; row[k] = dict(max=max(x[1] for x in d.getextrema()), pixels=px)
                rows.append(row); print(json.dumps(row), flush=True)
                if t in (400, 2300):
                    for k in ("main", "fix"): im[k].save(a.out / f"{look.replace(' ', '_')}_{t}_{k}.png")
            for k in ("main", "fix"):
                v = r[k][1]; j = [abs(y[1] - x[1]) for x, y in zip(v, v[1:])]; row = dict(look=look, build=k, changes_per_s=round(len(j) / 5, 1), biggest_step=round(max(j or [0]), 3), low=min(x[1] for x in v), high=max(x[1] for x in v)); rows.append(row); print(json.dumps(row), flush=True)
        except Exception as e: rows.append(dict(look=look, error=f"{type(e).__name__}: {str(e)[:300]}")); print(json.dumps(rows[-1]), flush=True)
        (a.out / "parity.json").write_text(json.dumps(rows, indent=1))
bad = [r for r in rows if "error" in r or ("fix" in r and r["fix"]["max"] > r["main again"]["max"])]; print("VERDICT", "SAME PICTURE" if not bad and rows else f"DIFFERENT or failed: {len(bad)}"); sys.exit(1 if bad else 0)

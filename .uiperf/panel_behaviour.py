"""Does the side panel behave the same in two builds? Opens, drags, shuts, reopens, full view, chat on the right, keyboard, window sizes.
panel_behaviour.py --base DIST --head DIST --repo DIR --out DIR [--engine chromium] [--sides left,right] [--runs 1]
After every step it records the boxes of the chat, the handle and the panel, the split's settings and a picture. Exit 1 if a box moves by over
1 px or a setting differs. It also samples the panel's width per frame while it opens and closes (reported, not judged: frames are timing)."""
import argparse, io, json, sys
from pathlib import Path
ap = argparse.ArgumentParser(); ap.add_argument("--base", type=Path, required=True); ap.add_argument("--head", type=Path, required=True); ap.add_argument("--repo", type=Path, required=True); ap.add_argument("--out", type=Path, required=True)
ap.add_argument("--engine", default="chromium"); ap.add_argument("--sides", default="left,right"); ap.add_argument("--turns", type=int, default=40); ap.add_argument("--motion", default="default,on")
a = ap.parse_args(); sys.path.insert(0, str(a.repo/"tests/studio"))
import _area_matrix as am
from PIL import Image, ImageChops
from playwright.sync_api import sync_playwright
a.out.mkdir(parents=True, exist_ok=True)
STATE = """() => { const b = (s) => { const e = document.querySelector(s); if (!e) return null; const r = e.getBoundingClientRect(); return [r.x, r.y, r.width, r.height].map(Math.round) };
  const g = document.querySelector('.chat-artifact-split'), h = g && g.querySelector(':scope > [data-slot=resizable-handle]'), v = document.querySelector('.aui-thread-viewport');
  return { chat: b('#chat-thread'), panel: b('#chat-artifact'), handle: b('.chat-artifact-split > [data-slot=resizable-handle]'), viewport: b('.aui-thread-viewport'), composer: b('.unsloth-composer-surface'),
    full: g && g.hasAttribute('data-browser-full-view'), animating: g && g.getAttribute('data-artifact-layout-animating'), visible: (document.querySelector('.chat-artifact-pop-surface') || {getAttribute(){}}).getAttribute('data-artifact-surface-visible'),
    handleOff: h && (h.getAttribute('aria-disabled') || h.getAttribute('data-separator')), values: h && ['aria-valuemin', 'aria-valuemax', 'aria-valuenow'].map((k) => Math.round(Number(h.getAttribute(k)))), open: !!document.querySelector('[aria-label="Browser tabs"]'),
    prefs: (() => { try { const s = JSON.parse(localStorage.getItem('unsloth_browser_prefs')).state; return [s.chatSide, s.dockWidth === null ? null : Math.round(s.dockWidth)] } catch { return null } })() } }"""
SAMPLE = """() => { window.__w = []; const t0 = performance.now(); const f = () => { const e = document.querySelector('#chat-artifact'); window.__w.push([Math.round(performance.now() - t0), e ? Math.round(e.getBoundingClientRect().width) : -1]); if (performance.now() - t0 < 900) requestAnimationFrame(f) }; requestAnimationFrame(f) }"""
STILL = "*,*::before,*::after{caret-color:transparent!important}[data-sonner-toaster]{display:none!important}"


class NoClip:  # WebKit and Firefox refuse the clipboard grants the gate's page asks for
    def __init__(self, br): self.br = br
    def __getattr__(self, k): return getattr(self.br, k)
    def new_context(self, **k):
        c = self.br.new_context(**k); c.grant_permissions = lambda *x, **y: None; return c


def run(br, url, side, motion):
    mode = next(m for m in am.app_modes() if m["name"] == ("default" if motion == "default" else "solid+motion"))
    pg = am.Page(NoClip(br), url, a.turns, mode, am.settings_tabs()); page = pg.page; page.set_default_timeout(30_000); out = {}; widths = {}
    page.add_style_tag(content=STILL)
    if side == "right":
        page.evaluate("() => { const k = 'unsloth_browser_prefs', v = JSON.parse(localStorage.getItem(k) || '{\"state\":{},\"version\":1}'); v.state.chatSide = 'right'; const s = JSON.stringify(v); localStorage.setItem(k, s); window.dispatchEvent(new StorageEvent('storage', { key: k, newValue: s })) }"); page.wait_for_timeout(600)
    def step(name, act, wait=1100, sample=False):
        try:
            if sample: page.evaluate(SAMPLE)
            act(); page.mouse.move(700, 300); page.wait_for_timeout(wait); out[name] = page.evaluate(STATE); out[name]["png"] = page.screenshot()
            if sample: widths[name] = page.evaluate("() => window.__w")
        except Exception as e:  # noqa: BLE001
            out[name] = {"error": str(e).split("\n")[0][:200], "png": page.screenshot()}
    opened = lambda: page.locator(am.PANE_OPEN).filter(visible=True).first.click()
    shut = lambda: page.locator(am.PANE_CLOSE).filter(visible=True).first.click()
    def drag(dx=None, to=None):
        b = page.locator(".chat-artifact-split > [data-slot=resizable-handle]").bounding_box(); x, y = b["x"] + b["width"]/2, b["y"] + b["height"]/2
        end = to if to is not None else x + dx; page.mouse.move(x, y); page.mouse.down(); page.mouse.move((x + end)/2, y, steps=6); page.mouse.move(end, y, steps=6); page.mouse.up()
    grow, away = (-1, 1) if side == "left" else (1, -1)
    split = lambda: page.locator(".chat-artifact-split").bounding_box()
    step("closed", lambda: None)
    step("open", opened, sample=True)
    step("wider", lambda: drag(grow*150))
    step("widest", lambda: drag(to=split()["x"] + (20 if side == "left" else split()["width"] - 20)))
    step("narrowest", lambda: drag(to=split()["x"] + split()["width"]*(0.76 if side == "left" else 0.24)))
    step("close", shut, sample=True)
    step("reopen", opened, sample=True)
    full = lambda: page.keyboard.press("Meta+Shift+KeyF" if sys.platform == "darwin" else "Control+Shift+KeyF")
    fullb = page.get_by_role("button", name="full view")
    step("full view", lambda: fullb.first.click() if fullb.count() else full())
    step("back to split", lambda: fullb.first.click() if fullb.count() else full())
    step("keyboard", lambda: (page.locator(".chat-artifact-split > [data-slot=resizable-handle]").focus(), page.keyboard.press("ArrowLeft"), page.keyboard.press("ArrowLeft")))
    step("small window", lambda: page.set_viewport_size({"width": 1050, "height": 800}))
    step("big window", lambda: page.set_viewport_size({"width": 1600, "height": 900}))
    step("close big", shut); step("small closed", lambda: page.set_viewport_size({"width": 1050, "height": 800})); step("normal closed", lambda: page.set_viewport_size({"width": 1440, "height": 900}))
    step("open again", opened)
    step("drag shut", lambda: drag(to=split()["x"] + (split()["width"] - 4 if side == "left" else 4)))
    step("open after drag", opened)
    for _ in range(3): shut(); page.wait_for_timeout(60); opened(); page.wait_for_timeout(60)
    step("quick toggles", lambda: None, 1500)
    errs = list(pg.errors); pg.close(); return out, widths, errs


def pixels(x, y):
    A, B = (Image.open(io.BytesIO(z)).convert("RGB") for z in (x, y))
    if A.size != B.size: return -1, 255
    g = ImageChops.difference(A, B).split(); m = ImageChops.lighter(ImageChops.lighter(g[0], g[1]), g[2]); h = m.histogram(); return sum(h[9:]), max((i for i, n in enumerate(h) if n), default=0)


bad = 0
with sync_playwright() as p:
    br = getattr(p, a.engine).launch(headless=True); B, H = am.serve_app(a.base)[1], am.serve_app(a.head)[1]
    for motion in a.motion.split(","):
        for side in a.sides.split(","):
            (x, wx, ex), (y, wy, ey) = run(br, B, side, motion), run(br, H, side, motion); print(f"== {a.engine} motion={motion} chat side={side} page errors {ex[:2]} / {ey[:2]}", flush=True); bad += ex != ey
            for s in x:
                px = pixels(x[s].pop("png"), y[s].pop("png")) if "png" in x[s] and "png" in y[s] else None; diff = {}
                for k in sorted(set(x[s]) | set(y[s])):
                    u, v = x[s].get(k), y[s].get(k); same = u == v or (isinstance(u, list) and isinstance(v, list) and len(u) == len(v) and all(isinstance(m, (int, float)) and isinstance(n, (int, float)) and abs(m - n) <= 1 for m, n in zip(u, v)))
                    if not same: diff[k] = [u, v]
                bad += bool(diff); print(f"{'DIFF' if diff else 'same'} {s:16} panel {x[s].get('panel')} chat {x[s].get('chat')} | pixels over 8 levels: {px} {json.dumps(diff) if diff else ''}", flush=True)
            for s in wx: print(f"  widths {s}: main {[w for _, w in wx[s]][::4]}\n{'':10}new {[w for _, w in wy[s]][::4]}")
    br.close()
print("SUMMARY", "all steps equal" if not bad else f"{bad} steps differ"); sys.exit(1 if bad else 0)

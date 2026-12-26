"""Pixel parity of two Studio builds over glass looks, themes, page states and shells, in one browser engine.

look_parity.py --base DIST --head DIST --out DIR [--engine chromium|firefox|webkit] [--looks a,b] [--art plain,image]
  [--shells web,frame,linux] [--themes light,dark] [--scenes ...] [--dpr 1,1.25] [--repo DIR]
The reference is photographed twice ("again"): a difference no larger than that one is noise. Every shot also records
the facts that say whether the new code ran (cover shown, still copy on). Prints one line per scene, a summary, and
writes results.json; keeps the pictures of every scene over --keep (largest step) only.
Exit 1 if a scene differs by more than --step levels on more than --pixels pixels beyond the reference's own noise."""
import argparse, json, os, shutil, sys, tempfile, time
from pathlib import Path
from urllib.parse import urlparse

ap = argparse.ArgumentParser()
ap.add_argument("--base", type=Path, required=True); ap.add_argument("--head", type=Path, required=True); ap.add_argument("--out", type=Path, required=True)
ap.add_argument("--repo", type=Path, default=Path(__file__).resolve().parents[2]); ap.add_argument("--engine", default="chromium")
ap.add_argument("--looks", default="solid,frosted,blurred,liquid,liquid-3d,transparent,liquid-3d+magnify,liquid-3d+shrink")
ap.add_argument("--art", default="plain,image"); ap.add_argument("--shells", default="web"); ap.add_argument("--themes", default="light,dark"); ap.add_argument("--dpr", default="1")
ap.add_argument("--scenes", default="bottom,mid,top,multi,typing,waiting,settings,panel,collapsed,narrow,welcome")
ap.add_argument("--soft", action="store_true", help="tell the page it is drawn without a GPU (the app's own test switch)"); ap.add_argument("--step", type=int, default=8); ap.add_argument("--pixels", type=int, default=60); ap.add_argument("--keep", type=int, default=8)
a = ap.parse_args(); sys.path.insert(0, str(a.repo / "tests" / "studio"))
import _area_matrix as am  # noqa: E402
from PIL import Image, ImageChops  # noqa: E402
from playwright.sync_api import sync_playwright  # noqa: E402

a.out.mkdir(parents=True, exist_ok=True)
STILL = ("*,*::before,*::after{animation:none!important;transition:none!important;caret-color:transparent!important}"
         "[data-sonner-toaster]{display:none!important}")
RANDOM = ("(() => { let s = 7; Math.random = () => { s = (s + 0x6D2B79F5) | 0; let t = Math.imul(s ^ (s >>> 15), 1 | s);"
          " t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t; return ((t ^ (t >>> 14)) >>> 0) / 4294967296 } })();")
LINUX = "() => { document.documentElement.classList.add('tauri', 'render-linux'); return true }"
FACTS = """() => { const q = (s) => document.querySelector(s), r = document.documentElement, c = q('.thread-glass-cover'), v = q('.aui-thread-viewport');
  const vis = (e) => !!e && getComputedStyle(e).display !== 'none' && e.getBoundingClientRect().height > 0;
  return { cover: vis(c), mask: v ? getComputedStyle(v).maskImage !== 'none' : null, still: document.querySelectorAll('[data-glass-static]').length,
    moving: document.querySelectorAll('[data-glass-moving]').length, soft: r.hasAttribute('data-glass-motion'), plain: r.hasAttribute('data-glass-plain'),
    glass: r.getAttribute('data-glass'), clear: r.hasAttribute('data-glass-clear'), top: v && Math.round(v.scrollTop), high: v && v.scrollHeight,
    lens: document.querySelectorAll('.glass-lens').length, busy: !!q('.aui-composer-cancel') } }"""
MID = """async (at) => { const v = document.querySelector('.aui-thread-viewport'), nap = (ms) => new Promise((r) => setTimeout(r, ms)); let calm = 0;
  v.style.scrollBehavior = 'auto';
  for (let i = 0; i < 60 && calm < 4; i++) { const row = v.querySelector(`[data-role][aria-posinset="${at}"]`);
    if (!row) { v.scrollTop = at < 5 ? 0 : v.scrollHeight / 2; await nap(300); continue }
    const off = at < 5 ? -Math.round(v.scrollTop) : Math.round(row.getBoundingClientRect().top - v.getBoundingClientRect().top - 120);
    if (off) { v.scrollTop += off; calm = 0 } else calm++; await nap(300) }
  return calm }"""


def shoot(br, url, look, art, shell, theme, dpr):
    """{scene: (png bytes, facts)} for one build; a persistent context, because private WebKit cannot store the picture."""
    material, _, lens = look.partition("+"); t0 = time.time()
    mode = {**am.DEFAULT, "material": material, "theme": theme, **({"lens": lens} if lens else {})}
    api = am.Api(40); prof = tempfile.mkdtemp(dir=a.out, prefix="prof_"); shots = {}
    ctx = br.launch_persistent_context(prof, headless=True, viewport={"width": 1440, "height": 900}, device_scale_factor=dpr)
    if shell == "linux":
        ctx.add_init_script("Object.defineProperty(Navigator.prototype,'platform',{get:()=>'Linux x86_64'});")
    ctx.add_init_script(RANDOM)
    if a.soft:
        ctx.add_init_script("window.__UNSLOTH_SOFTWARE_COMPOSITING__ = true")
    init = {"unsloth_auth_token": am.auth_token(), "unsloth_auth_refresh_token": "r", "unsloth_window_material": am.material_storage(mode), "theme": theme}
    ctx.add_init_script("(() => { const v = %s; for (const k in v) localStorage.setItem(k, v[k]); })()" % json.dumps(init))
    ctx.add_init_script(f"{am.STREAM_SHIM}({json.dumps([am.stream_frames(), am.STREAM_MS])})")
    ctx.route(lambda u: urlparse(u).path.startswith("/api/"), api.handle)
    ctx.route(lambda u: not u.startswith((url, "blob:", "data:")), lambda r: r.fulfill(status=204, body=""))
    pg = ctx.new_page(); pg.set_default_timeout(90_000); pg.set_default_navigation_timeout(90_000)
    chat = f"{url}/chat?thread={api.rec['id']}"

    def settle(ms=1800):
        if shell != "web":
            assert pg.evaluate(am.DESKTOP_FRAME)
        if shell == "linux":
            pg.evaluate(LINUX)
        pg.add_style_tag(content=STILL); pg.mouse.move(1435, 450); pg.wait_for_timeout(ms)

    def load(path):
        pg.goto(path, wait_until="load")
        if path == chat:
            pg.wait_for_function(am.THREAD_LOADED, arg=80)
        else:
            pg.wait_for_function("() => document.documentElement.hasAttribute('data-chat-welcome')")
        settle()

    def snap(name):
        shots[name] = (pg.screenshot(), pg.evaluate(FACTS))

    pg.goto(chat, wait_until="load"); pg.wait_for_function(am.THREAD_LOADED, arg=80)
    if art == "image":
        pg.wait_for_function("async () => (await indexedDB.databases()).some((d) => d.name && d.name.startsWith('unsloth-chat-background'))")
        seeded = ""
        for _ in range(12):
            seeded = pg.evaluate("async (x) => { try { return await (%s)(x) } catch (e) { return 'ERR ' + e } }" % am.SEED_WALLPAPER, {"scope": "all", "conversation": 100, "blur": 0})
            if seeded == "ok":
                break
            pg.wait_for_timeout(1000)
        assert seeded == "ok", seeded
    box = pg.locator(".aui-composer-input").first
    for sc in a.scenes.split(","):
        try:
            if sc == "welcome":
                load(f"{url}/chat")
            elif sc == "narrow":
                pg.set_viewport_size({"width": 820, "height": 900}); load(chat)
            else:
                load(chat)
            if sc in ("mid", "top"):
                pg.evaluate(MID, 40 if sc == "mid" else 1); pg.wait_for_timeout(1500)
            elif sc == "multi":
                box.fill("one\ntwo\nthree\nfour\nfive\nsix\nseven"); pg.wait_for_timeout(1800)
            elif sc == "typing":  # taken while the glass is held still by the key presses
                box.click(); pg.wait_for_timeout(2500); shots["rest"] = (pg.screenshot(), pg.evaluate(FACTS)); pg.keyboard.type("abc", delay=40)
            elif sc == "waiting":
                box.fill(am.WAIT_PROMPT); pg.keyboard.press("Enter"); pg.locator(".aui-composer-cancel").first.wait_for(); pg.wait_for_timeout(2500)
            elif sc == "settings":
                for keys in ("Meta+Comma", "Control+Comma") if sys.platform == "darwin" else ("Control+Comma", "Meta+Comma"):  # Linux WebKit calls itself a Mac
                    pg.keyboard.press(keys)
                    try:
                        pg.get_by_role("dialog").first.wait_for(timeout=6000); break
                    except Exception:  # noqa: BLE001
                        continue
                pg.get_by_role("dialog").first.wait_for(timeout=3000); pg.wait_for_timeout(2000)
            elif sc == "panel":
                pg.locator(am.PANE_OPEN).first.click(); pg.wait_for_timeout(2500)
            elif sc == "collapsed":
                pg.keyboard.press("Meta+KeyB" if sys.platform == "darwin" else "Control+KeyB"); pg.wait_for_timeout(2000)
            snap(sc); print(f"   shot {sc} {time.time() - t0:.0f}s", file=sys.stderr, flush=True)
            if sc == "narrow":
                pg.set_viewport_size({"width": 1440, "height": 900})
        except Exception as e:  # noqa: BLE001
            shots[sc] = (None, {"error": str(e).split("\n")[0][:160]}); print(f"   ERROR {sc} {time.time() - t0:.0f}s {str(e)[:300]}", file=sys.stderr, flush=True)
    ctx.close(); shutil.rmtree(prof, ignore_errors=True)
    return shots


def diff(x, y):
    """(pixels over 4, pixels over --step, largest step, box of the pixels over 4)"""
    import io
    A, B = (Image.open(io.BytesIO(z)).convert("RGB") for z in (x, y))
    if A.size != B.size:
        return (10**9, 10**9, 255, None)
    g = ImageChops.difference(A, B).split(); m = ImageChops.lighter(ImageChops.lighter(g[0], g[1]), g[2]); h = m.histogram()
    return sum(h[5:]), sum(h[a.step + 1:]), max((i for i, n in enumerate(h) if n), default=0), m.point(lambda v: 255 if v > 4 else 0).getbbox()


def strip(png):
    """The glass that stands still: the sidebar, and the title bar strip above the page."""
    import io
    z = Image.open(io.BytesIO(png)).convert("RGB"); k = z.width / 1440; out = Image.new("RGB", z.size); out.paste(z.crop((0, 0, int(279 * k), z.height)), (0, 0)); out.paste(z.crop((0, 0, z.width, int(34 * k))), (0, 0)); b = io.BytesIO(); out.save(b, "PNG"); return b.getvalue()


rows, bad = [], []
with sync_playwright() as p:
    br = getattr(p, a.engine); base, head = am.serve_app(a.base)[1], am.serve_app(a.head)[1]
    for shell in a.shells.split(","):
        for art in a.art.split(","):
            for look in a.looks.split(","):
                for theme in a.themes.split(","):
                    for dpr in map(float, a.dpr.split(",")):
                        got = {n: shoot(br, u, look, art, shell, theme, dpr) for n, u in (("main", base), ("again", base), ("pr", head))}
                        for sc in a.scenes.split(","):
                            tag = f"{a.engine} {shell} {art} {look} {theme} {dpr:g}x {sc}"; f = {n: got[n][sc][1] for n in got}; errs = [n for n in got if got[n][sc][0] is None]
                            if errs:
                                rows.append({"tag": tag, "error": {n: f[n] for n in errs}}); bad.append(tag); print("ERR ", tag, f[errs[0]], flush=True); continue
                            noise, d = diff(got["main"][sc][0], got["again"][sc][0]), diff(got["main"][sc][0], got["pr"][sc][0])
                            over = d[1] > a.pixels and d[1] > 2 * noise[1]
                            if sc == "typing" and all(got[n].get("rest") for n in got):  # sidebar + title bar while typing against main at rest
                                part = lambda z: strip(z)
                                rest = {"main_typing": diff(part(got["main"]["rest"][0]), part(got["main"][sc][0]))[:3], "pr_typing": diff(part(got["main"]["rest"][0]), part(got["pr"][sc][0]))[:3], "pr_rest": diff(part(got["main"]["rest"][0]), part(got["pr"]["rest"][0]))[:3]}
                                rows.append({"tag": tag + " (sidebar against main at rest)", "rest": rest}); print("REST", tag, json.dumps(rest), flush=True)
                            rows.append({"tag": tag, "noise": noise, "diff": d, "facts": f, "over": over}); over and bad.append(tag)
                            print("OVER" if over else "same" if d[0] == 0 else "tiny", tag, "| pr px>4 %d px>%d %d max %d box %s" % (d[0], a.step, *d[1:]), "| noise %d %d %d" % noise[:3],
                                  "| cover %s still %s->%s moving %s->%s" % (f["pr"]["cover"], f["main"]["still"], f["pr"]["still"], f["main"]["moving"], f["pr"]["moving"]), flush=True)
                            if d[2] > a.keep:
                                for n in got:
                                    (a.out / f"{tag.replace(' ', '_')}_{n}.png").write_bytes(got[n][sc][0])
(a.out / "results.json").write_text(json.dumps(rows))
ok = [r for r in rows if "diff" in r]; rows = [r for r in rows if "rest" not in r]
print(f"SUMMARY {a.engine}: {len(rows)} scenes, {sum(r['diff'][0] == 0 for r in ok)} identical (no step over 4), {sum(r['over'] for r in ok)} over the limit, {len(rows) - len(ok)} errors;"
      f" cover shown in {sum(r['facts']['pr']['cover'] for r in ok)}, largest step {max((r['diff'][2] for r in ok), default=0)}, most pixels over {a.step}: {max((r['diff'][1] for r in ok), default=0)}")
sys.exit(1 if bad else 0)

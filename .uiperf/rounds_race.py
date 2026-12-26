"""Where a reply rests after an earlier block is closed while the answer is being written, for clicks at fixed delays after its last text.
rounds_race.py --base DIST --head DIST [--repo DIR] [--reps 8] [--delays 0,40,80,120,200,300,500] [--engine chromium]
Prints, per delay and build, the resting offsets of the last line from the box above the composer and how often each occurred."""
import argparse, collections, importlib.util, json, sys
from pathlib import Path
from urllib.parse import urlparse
ap = argparse.ArgumentParser(); ap.add_argument("--base", type=Path, required=True); ap.add_argument("--head", type=Path, required=True); ap.add_argument("--repo", type=Path, default=Path(".")); ap.add_argument("--reps", type=int, default=8); ap.add_argument("--delays", default="0,40,80,120,200,300,500"); ap.add_argument("--engine", default="chromium"); ap.add_argument("--turns", type=int, default=2); ap.add_argument("--mark", default="ANSWER-HALF", help="the text whose arrival starts the delay"); ap.add_argument("--still", action="store_true", help="no animations, as in the real-install scene")
a = ap.parse_args(); sys.path.insert(0, str(a.repo / "tests/studio"))
import _area_matrix as am
from playwright.sync_api import sync_playwright
src = (Path(__file__).parent / "rounds_parity.py").read_text(); ns = {"am": am}; exec(src[src.index('PUMP = '):src.index('STILL = ')], ns); exec(src[src.index('short = am.stream_frames()'):src.index('out = lambda i, t')], ns); PUMP, think, say, start, end, d = (ns[k] for k in ("PUMP", "think", "say", "start", "end", "d"))
ROW = "[...document.querySelectorAll('[data-role=\"assistant\"]')].pop()"
rounds = [f for k in range(6) for f in [*think(2, f"round {k}"), start("web_search", f"s{k}", {"query": f"q {k}"}), end("web_search", f"s{k}", "found")]]; answer = [d({"content": f"Finding {i} is written out in full here. " + ("\n\n" if i % 4 == 3 else "")}) for i in range(12)] + [d({"content": "ANSWER-HALF. "})]
REST = f"""() => {{ const v = document.querySelector('.aui-thread-viewport'), r = {ROW}; const w = document.createTreeWalker(r, NodeFilter.SHOW_TEXT); let n, hit = null; while ((n = w.nextNode())) if (n.data.includes('ANSWER-HALF')) hit = n;
  const g = document.createRange(); g.selectNodeContents(hit); return {{ y: Math.round(g.getBoundingClientRect().top), pad: Math.round(parseFloat(document.querySelector('.aui-scroll-stabilizer')?.style.getPropertyValue('--aui-scroll-stabilizer') || '0')), gap: Math.round(v.scrollHeight - v.scrollTop - v.clientHeight) }} }}"""
# The click fires inside the page, a fixed time after the last text is on screen: no driver round trip in between.
ARM = f"""(ms) => {{ window.__clicked = false; const go = () => {{ const r = {ROW}; if (!r || !r.textContent.includes(__MARK__)) return requestAnimationFrame(go); setTimeout(() => {{ {ROW}.querySelector('[data-slot="reasoning-trigger"]').click(); window.__clicked = true; }}, ms); }}; requestAnimationFrame(go); }}""".replace("__MARK__", json.dumps(a.mark))
def one(br, url, ms):
    ctx = br.new_context(viewport={"width": 1500, "height": 1000}); api = am.Api(a.turns); init = {"unsloth_auth_token": am.auth_token(), "unsloth_auth_refresh_token": "r", "unsloth_window_material": am.material_storage(am.DEFAULT), "theme": "light"}
    ctx.add_init_script("(() => { const v = %s; for (const k in v) localStorage.getItem(k) ?? localStorage.setItem(k, v[k]); })()" % json.dumps(init)); ctx.add_init_script(PUMP); ctx.route(lambda u: urlparse(u).path.startswith("/api/"), api.handle); ctx.route(lambda u: not u.startswith((url, "blob:", "data:")), lambda r: r.fulfill(status=204, body=""))
    pg = ctx.new_page(); chat = f"{url}/chat?thread={api.rec['id']}"; pg.goto(chat, wait_until="load"); pg.wait_for_function(am.THREAD_LOADED, arg=2 * a.turns)
    pg.evaluate("() => { const k = 'unsloth_chat_preferences', v = JSON.parse(localStorage.getItem(k) || '{\"state\":{},\"version\":0}'); Object.assign(v.state, { thinkingVisibility: 'expanded', toolVisibility: 'expanded' }); localStorage.setItem(k, JSON.stringify(v)); }"); pg.reload(wait_until="load"); pg.wait_for_function(am.THREAD_LOADED, arg=2 * a.turns); pg.wait_for_timeout(800)
    if a.still: pg.add_style_tag(content="*,*::before,*::after{animation:none!important;transition:none!important}")
    pg.locator("form textarea").first.click(); pg.keyboard.type(am.STREAM_PROMPT); pg.keyboard.press("Enter"); pg.wait_for_function("() => window.__open === 1"); pg.evaluate("(f) => window.__push(f, false)", rounds); pg.wait_for_timeout(900)
    pg.evaluate(ARM, ms); pg.evaluate("(f) => window.__push(f, false)", answer); pg.wait_for_function("() => window.__clicked"); pg.wait_for_timeout(2200); r = pg.evaluate(REST); ctx.close(); return r["y"], r["pad"], r["gap"]
with sync_playwright() as p:
    br = getattr(p, a.engine).launch(headless=True); srv = {n: am.serve_app(x) for n, x in (("base", a.base), ("head", a.head))}; tot = {"base": collections.Counter(), "head": collections.Counter()}
    for ms in map(int, a.delays.split(",")):
        c = {"base": collections.Counter(), "head": collections.Counter()}
        for r in range(a.reps):
            for n in ("base", "head") if r % 2 == 0 else ("head", "base"): c[n][one(br, srv[n][1], ms)] += 1
        for n in c: tot[n].update(c[n]); print(f"delay {ms:4} ms  {n}: " + ", ".join(f"y={k[0]} pad={k[1]} gap={k[2]} x{v}" for k, v in c[n].most_common()), flush=True)
    br.close()
for n in tot: print("ALL", n, dict(collections.Counter({k: v for k, v in tot[n].items()}).most_common()))

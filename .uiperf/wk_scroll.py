"""Frame times of a long chat in Playwright's WebKit taking the Linux Desktop paths. wk_scroll.py --dists base=D,head=D[,head2=D,base2=D] [--turns 150]
Per dist: open, sweep to the top and back (frame ms: median, p95, longest), and a code block's own scroll position after it left the screen and came back."""
import argparse, json, os, shutil, statistics as st, sys, tempfile
from pathlib import Path
from urllib.parse import urlparse
ap = argparse.ArgumentParser(); ap.add_argument("--dists", required=True); ap.add_argument("--repo", type=Path, default=Path(os.environ["WORKSPACE"])/"unsloth"); ap.add_argument("--turns", type=int, default=150); ap.add_argument("--reps", type=int, default=3); ap.add_argument("--look", default="frosted"); ap.add_argument("--dpr", type=float, default=1)
a = ap.parse_args(); sys.path.insert(0, str(a.repo/"tests/studio"))
import _area_matrix as am
from playwright.sync_api import sync_playwright
_turn = am.turn
def turn(tid, t, parent):  # every sixth reply ends with a code block taller and wider than its cap
    pair = _turn(tid, t, parent)
    if t % 6 == 2: next(x for x in pair[1]["content"] if x["type"] == "text")["text"] += "\n\n```python\n" + "\n".join(f"def step_{t}_{i}(value, other=None):  # {'long tail ' * (i % 9 * 3)}" for i in range(140)) + "\n```\n"
    return pair
am.turn = turn
UA = "Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/605.1.15 (KHTML, like Gecko) Version/27.0 Safari/605.1.15"
SWEEP = """async ([dir, step, n]) => { const v = document.querySelector('.aui-thread-viewport'); const t = []; let last = await new Promise(requestAnimationFrame);
  for (let i = 0; i < n; i++) { v.scrollTop += dir * step; const now = await new Promise(requestAnimationFrame); t.push(now - last); last = now; } return { t, top: v.scrollTop, height: v.scrollHeight }; }"""
CODE = """async () => { const v = document.querySelector('.aui-thread-viewport'), nap = (ms) => new Promise((r) => setTimeout(r, ms)); const tall = () => [...v.querySelectorAll('[data-streamdown="code-block-body"]')].filter((e) => e.scrollHeight > e.clientHeight + 40);
  for (let i = 0; i < 80 && !tall().length; i++) { v.scrollTop -= 700; await nap(120) } const c = tall()[0]; if (!c) return 'no tall code block';
  c.scrollIntoView({ block: 'center' }); await nap(600); c.scrollTop = 37; await nap(200); const at = v.scrollTop, box = c.getBoundingClientRect(), before = [c.scrollTop, box.width, box.height, v.scrollHeight];
  v.scrollTop = at - 1500; await nap(700); const parked = c.hasAttribute('data-scroller-parked'), away = [c.isConnected, v.scrollHeight]; v.scrollTop = at; await nap(700); const b2 = c.getBoundingClientRect();
  return { before, parked, away, after: [c.scrollTop, b2.width, b2.height, v.scrollHeight], moved: b2.top - box.top }; }"""
def one(p, base):
    api = am.Api(a.turns); d = tempfile.mkdtemp(); ctx = p.webkit.launch_persistent_context(d, headless=True, viewport={"width": 1440, "height": 900}, device_scale_factor=a.dpr, user_agent=UA)
    ctx.add_init_script("Object.defineProperty(Navigator.prototype,'platform',{get:()=>'Linux x86_64'});")
    ctx.add_init_script("(() => { const v = %s; for (const k in v) localStorage.setItem(k, v[k]); })()" % json.dumps({"unsloth_auth_token": am.auth_token(), "unsloth_auth_refresh_token": "r", "unsloth_window_material": am.material_storage({**am.DEFAULT, "material": a.look}), "theme": "light"}))
    ctx.route(lambda u: urlparse(u).path.startswith("/api/"), api.handle); ctx.route(lambda u: not u.startswith((base, "blob:", "data:")), lambda r: r.fulfill(status=204, body=""))
    pg = ctx.new_page(); pg.set_default_timeout(150000); pg.goto(f"{base}/chat?thread={api.rec['id']}", wait_until="load"); pg.wait_for_function(am.THREAD_LOADED, arg=2*a.turns)
    pg.evaluate("() => document.documentElement.classList.add('tauri', 'render-linux')"); pg.wait_for_timeout(2500); t = []
    for dir in (-1, 1): r = pg.evaluate(SWEEP, [dir, 260, 240]); t += r["t"][5:]
    code = pg.evaluate(CODE); ctx.close(); shutil.rmtree(d, ignore_errors=True); s = sorted(t); return {"median": st.median(s), "p95": s[int(.95*len(s))], "max": s[-1], "over33": sum(x > 33.4 for x in s), "n": len(s), "code": code}
with sync_playwright() as p:
    ds = [x.split("=", 1) for x in a.dists.split(",")]; srv = {n: am.serve_app(Path(d))[1] for n, d in ds}
    for rep in range(a.reps):
        for n, _ in (ds if rep % 2 == 0 else ds[::-1]):
            try: r = one(p, srv[n]); print(f"rep {rep} {n:6} frame ms median {r['median']:6.1f} p95 {r['p95']:6.1f} max {r['max']:6.1f} over 33 ms {r['over33']}/{r['n']}  code {json.dumps(r['code'])}", flush=True)
            except Exception as e: print(f"rep {rep} {n} NOT_RUN {e!r}"[:300], flush=True)

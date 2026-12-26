"""How often would #24896's pill observer measure? Same observer options on the running app: records and callbacks while idle, typing and streaming."""
import os, sys
from pathlib import Path
W = Path(os.environ["WORKSPACE"]); sys.path.insert(0, str(W/"unsloth/tests/studio"))
import _area_matrix as am
from playwright.sync_api import sync_playwright
INIT = """() => { const pill = document.querySelector('.composer-pill-btn'); let row = pill; while (row && !row.closest('form')) row = row.parentElement; row = pill.parentElement; window.__c = { cb: 0, what: {} }; const typed = ({ target }) => target.nodeName === 'TEXTAREA' || target.parentNode?.nodeName === 'TEXTAREA';
  let up = row; for (let i = 0; i < 2 && up.parentElement && up.parentElement.nodeName !== 'FORM'; i++) up = up.parentElement; window.__root = up.className.slice(0, 80);
  new MutationObserver((r) => { if (!r.every(typed)) { __c.cb++; for (const m of r) { const k = m.type + ' ' + (m.target.className?.baseVal ?? m.target.className ?? m.target.parentElement?.className ?? '').toString().slice(0, 70); __c.what[k] = (__c.what[k] || 0) + 1 } } }).observe(up, { childList: true, characterData: true, subtree: true }); return window.__root }"""
with sync_playwright() as p:
    br = p.chromium.launch(headless=True); srv, base = am.serve_app(Path(sys.argv[1])); pg = am.Page(br, base, 40, am.app_modes()[0], []); print("root", pg.page.evaluate(INIT)); read = lambda n: (print(n, pg.page.evaluate("() => { const r = window.__c; window.__c = { cb: 0, what: {} }; return r }"), flush=True))
    pg.page.wait_for_timeout(4000); read("idle 4 s"); s = am.AREAS["type"]; pg.reset(); pg.act(s["open"]); pg.wait(s["ready"], 0); read("type")
    s = am.AREAS["stream"]; pg.reset(); pg.act(s["open"]); print("done", pg.wait(s["ready"], 0)); pg.page.wait_for_timeout(500); read("stream"); br.close()

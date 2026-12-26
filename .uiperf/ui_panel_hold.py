"""Who holds the closed side panel. ui_panel_hold.py --dist D [--n 10] [--tab launcher] [--only TEXT]"""
import argparse, os, sys, json, collections
from pathlib import Path
ap = argparse.ArgumentParser(); ap.add_argument("--dist", required=True); ap.add_argument("--repo", type=Path, default=Path(os.environ["WORKSPACE"])/"wt_gate"); ap.add_argument("--n", type=int, default=10); ap.add_argument("--tab", default="launcher"); ap.add_argument("--only", default=""); a = ap.parse_args(); sys.path.insert(0, str(a.repo/"tests/studio"))
import _area_matrix as am
from playwright.sync_api import sync_playwright
src = (Path(__file__).parent/"ui_panel.py").read_text(); ns = {}; exec(src[src.index("PANEL = "):src.index("def one(br")], ns); s2 = (Path(__file__).parent/"ui_leak.py").read_text(); g = {"json": json, "collections": collections, "keep": a}; exec(s2[s2.index("def holders(c)"):s2.index("with sync_playwright()")], g)
with sync_playwright() as p:
    br = p.chromium.launch(headless=True, args=["--js-flags=--expose-gc"]); srv, base = am.serve_app(Path(a.dist)); pg = am.Page(br, base, 20, am.app_modes()[0], am.settings_tabs()); page = pg.page; c = pg.ctx.new_cdp_session(page)
    for _ in range(a.n): ns["tab"](page, a.tab) if _ == 0 else (page.locator('button[aria-label="Open side panel"]').first.click(), page.locator(ns["PANEL"]).first.wait_for(), page.mouse.move(700, 450), page.wait_for_timeout(500)); ns["shut"](page); page.wait_for_timeout(300)
    page.wait_for_timeout(1500); ns["count"](c); g["holders"](c); br.close()

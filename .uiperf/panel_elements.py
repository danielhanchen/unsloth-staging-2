"""Where a side panel tab's page elements are, per build: count by region + a picture. panel_elements.py --dist A,B --repo R --out DIR [--tabs Files,"Side chat",Activity] [--turns 40]"""
import argparse, json, sys
from pathlib import Path
ap = argparse.ArgumentParser(); ap.add_argument("--dist", required=True); ap.add_argument("--repo", type=Path, required=True); ap.add_argument("--out", type=Path, required=True); ap.add_argument("--tabs", default="Files,Side chat,Activity"); ap.add_argument("--turns", type=int, default=40); a = ap.parse_args()
sys.path.insert(0, str(a.repo / "tests/studio")); a.out.mkdir(parents=True, exist_ok=True)
import _area_matrix as am
from playwright.sync_api import sync_playwright
PANEL = '[aria-label="Browser tabs"]'
COUNT = """() => { const all = document.querySelectorAll('*').length; const out = { all, rows: document.querySelectorAll('[data-role]').length, files: document.querySelectorAll('[data-chat-file]').length, sources: document.querySelectorAll('[role=radio],[role=tab]').length };
  const by = {}; for (const e of document.body.querySelectorAll('*')) { let k = null; for (let n = e; n && n !== document.body; n = n.parentElement) { const s = n.getAttribute('data-slot') || (n.getAttribute('aria-label') && 'aria:' + n.getAttribute('aria-label').slice(0, 30)) || (n.id && '#' + n.id.slice(0, 20)) || (n.hasAttribute('data-role') && 'message row') || (n.tagName === 'ASIDE' && 'aside') || (n.tagName === 'MAIN' && 'main'); if (s) { k = s; break; } } by[k || 'other'] = (by[k || 'other'] || 0) + 1; }
  out.top = Object.entries(by).sort((x, y) => y[1] - x[1]).slice(0, 14); const tags = {}; for (const e of document.querySelectorAll('*')) { const k = e.tagName.toLowerCase(); tags[k] = (tags[k] || 0) + 1; } out.tags = Object.entries(tags).sort((x, y) => y[1] - x[1]).slice(0, 8); return out; }"""
with sync_playwright() as p:
    br = p.chromium.launch(headless=True)
    for i, d in enumerate(a.dist.split(",")):
        url = am.serve_app(Path(d))[1]
        for tab in a.tabs.split(","):
            pg = am.Page(br, url, a.turns, am.app_modes()[0], am.settings_tabs()); page = pg.page; page.wait_for_timeout(800); before = page.evaluate(COUNT)
            try:
                page.locator('button[aria-label="Open side panel"], button[aria-label="New tab"]').first.click(); page.locator(PANEL).first.wait_for(timeout=8000); page.wait_for_timeout(700)
                page.locator(PANEL + " ~ * button, section button, aside button").filter(has_text=tab).filter(visible=True).first.click(timeout=5000)
                for wait in (300, 1500, 4000): page.wait_for_timeout(wait); r = page.evaluate(COUNT); print(["OLD", "NEW"][i], tab, f"after {wait} ms", json.dumps({k: r[k] for k in ("all", "rows", "files", "sources")}), "closed", before["all"], "rows", before["rows"], flush=True)
                print("   regions", r["top"]); print("   tags", r["tags"], "errors", pg.errors[:2], flush=True)
            except Exception as e: print(["OLD", "NEW"][i], tab, "FAILED", str(e)[:200], flush=True)
            page.screenshot(path=str(a.out / f"{['old', 'new'][i]}_{tab.replace(' ', '_')}.png")); pg.close()

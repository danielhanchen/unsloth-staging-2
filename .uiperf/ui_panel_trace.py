"""Main-thread time by kind of work (Chromium trace) while a reply streams, per side panel tab. ui_panel_trace.py --dist D [--tabs closed,Activity,Files] [--turns 200] [--reps 2] [--css FILE] ; also counts tabs and leftovers after N opens (--reopen N)"""
import argparse, os, sys, collections, json, statistics
from pathlib import Path
ap = argparse.ArgumentParser(); ap.add_argument("--dist", required=True); ap.add_argument("--repo", type=Path, default=Path(os.environ["WORKSPACE"])/"wt_gate"); ap.add_argument("--tabs", default="closed,Activity,Files"); ap.add_argument("--turns", type=int, default=200); ap.add_argument("--reps", type=int, default=2); ap.add_argument("--chars", type=int, default=6000); ap.add_argument("--css", default=""); ap.add_argument("--reopen", type=int, default=0); a = ap.parse_args(); sys.path.insert(0, str(a.repo/"tests/studio"))
import long_thread_ab as lt, _area_matrix as am
from playwright.sync_api import sync_playwright
lt.lengthen_stream(a.chars); src = (Path(__file__).parent/"ui_panel.py").read_text(); ns = {}; exec(src[src.index("PANEL = "):src.index("def one(br")], ns); tab, count, shut = ns["tab"], ns["count"], ns["shut"]
EV = ("FunctionCall", "UpdateLayoutTree", "Layout", "PrePaint", "Paint", "Layerize", "Commit", "HitTest", "EventDispatch", "FireAnimationFrame", "RunMicrotasks", "v8.callFunction", "PaintArtifactCompositor::Update", "LocalFrameView::RunPaintLifecyclePhase", "IntersectionObserverController::computeIntersections", "MinorGC", "MajorGC", "UpdateLayer")
with sync_playwright() as p:
    br = p.chromium.launch(headless=True, args=["--js-flags=--expose-gc"]); D = a.dist.split(","); srv = {d: am.serve_app(Path(d)) for d in D}
    if a.reopen:
        for d in D:
            pg = am.Page(br, srv[d][1], 20, am.app_modes()[0], am.settings_tabs()); page = pg.page; c = pg.ctx.new_cdp_session(page)
            for k in range(4):
                for _ in range(a.reopen): tab(page, "launcher"); shut(page); page.wait_for_timeout(250)
                page.wait_for_timeout(1500); x = count(c); tab(page, "launcher"); n = page.locator(ns["PANEL"] + " [role=tab]").count(); shut(page); print(Path(d).name, f"after {(k+1)*a.reopen:3} opens: heap {x[0]/2**20:.1f} MB nodes {x[1]} listeners {x[2]}  tabs {n}", flush=True)
            pg.close()
        br.close(); sys.exit()
    out = collections.defaultdict(list)
    for r in range(a.reps):
        for t in a.tabs.split(","):
            for d in D:
                pg = am.Page(br, srv[d][1], a.turns, am.app_modes()[0], am.settings_tabs()); page = pg.page; a.css and page.add_style_tag(path=a.css); tab(page, t); page.locator(".aui-composer-input").first.click(); page.keyboard.type(am.STREAM_PROMPT); page.wait_for_timeout(1200)
                br.start_tracing(page=page, categories=["devtools.timeline", "blink", "cc", "disabled-by-default-devtools.timeline"], screenshots=False); page.keyboard.press("Enter"); assert pg.wait(("streamed", am.STREAM_END), 0); ev = json.loads(br.stop_tracing())["traceEvents"]
                main = {(e["pid"], e["tid"]) for e in ev if e.get("ph") == "M" and e.get("name") == "thread_name" and e["args"].get("name") == "CrRendererMain"}; busy = collections.Counter()
                for e in ev:
                    if e.get("ph") == "X" and (e["pid"], e["tid"]) in main: busy[e["name"]] += e.get("tdur", 0) / 1000
                pid = max(main, key=lambda k: sum(1 for e in ev if (e["pid"], e["tid"]) == k)); out[(d, t)].append(busy); pg.close()
    names = sorted({k for v in out.values() for b in v for k in b}, key=lambda k: -max(statistics.median(b[k] for b in v) for v in out.values()))[:34]
    print("main thread CPU ms".ljust(62) + "".join(f"{Path(d).name[-12:]}/{t}"[:22].rjust(24) for d, t in out)); [print(k[:60].ljust(62) + "".join(f"{statistics.median(b[k] for b in v):24.0f}" for v in out.values())) for k in names]
    br.close()

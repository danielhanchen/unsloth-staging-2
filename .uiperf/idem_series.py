"""(REPO = checkout with tests/studio) Raw counts after every STEP rounds, page slowed down by RATE: idem_series.py DIST AREA RATE STEP N"""
import sys, os
dist, area, rate, step, n = sys.argv[1], sys.argv[2], float(sys.argv[3]), int(sys.argv[4]), int(sys.argv[5])
W = os.environ["WORKSPACE"]; repo = os.environ.get("REPO", W + "/unsloth")
src = open(W + "/scripts/perf/ui_idempotent.py").read().split("rows = []")[0]
sys.argv = ["x", "--dist", dist, "--repo", repo]
exec(src)
with sync_playwright() as p:
    br = p.chromium.launch(headless=True, args=["--js-flags=--expose-gc"]); srv, base = am.serve_app(Path(dist)); mode = next(m for m in am.app_modes() if m["name"] == "default")
    pg = am.Page(br, base, a.turns, mode, am.settings_tabs()); c = pg.ctx.new_cdp_session(pg.page)
    if rate > 1: c.send("Emulation.setCPUThrottlingRate", {"rate": rate})
    for i in range(n + 1):
        errs = [once(pg, area) for _ in range(step)]; pg.page.wait_for_timeout(1500); h, nd, li = count(c)
        print(f"{area} rate {rate} after {(i+1)*step:3} rounds: nodes {nd} listeners {li} heap {h//1024} KB errors {sorted(set(e for e in errs if e))}", flush=True)
    pg.close(); srv.shutdown(); br.close()

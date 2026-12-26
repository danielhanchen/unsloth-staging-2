"""Main-thread time of opening one gate area, by kind of work and by the largest single tasks, from a trace (median run).
open_trace.py DIST [--area browser_pane] [--turns 40] [--reps 5] [--repo DIR]"""
import argparse, collections, json, os, sys, tempfile
from pathlib import Path
ap = argparse.ArgumentParser(); ap.add_argument("dist"); ap.add_argument("--area", default="browser_pane"); ap.add_argument("--turns", type=int, default=40); ap.add_argument("--reps", type=int, default=5); ap.add_argument("--repo", type=Path, default=Path(os.environ.get("WORKSPACE", "."))/"wt_perf"); ap.add_argument("--mode", default="default"); ap.add_argument("--second", action="store_true", help="measure the second opening on the same page")
a = ap.parse_args(); sys.path.insert(0, str(a.repo/"tests/studio"))
import _area_matrix as am
from playwright.sync_api import sync_playwright
s = am.AREAS[a.area]; runs = []; mode = {m["name"]: m for m in am.app_modes()}[a.mode]
with sync_playwright() as p:
    br = p.chromium.launch(headless=True); srv, url = am.serve_app(Path(a.dist))
    for r in range(a.reps):
        pg = am.Page(br, url, a.turns, mode, am.settings_tabs()); page = pg.page; s.get("setup") and (pg.act(s["setup"]), page.wait_for_timeout(1200)); page.wait_for_timeout(1500)
        if a.second: pg.act(s["open"]); pg.wait(s["ready"], 0); page.wait_for_timeout(900); pg.act(s["close"]); page.wait_for_timeout(1500)
        f = tempfile.mktemp(suffix=".json"); br.start_tracing(page=page, path=f, categories=["devtools.timeline", "disabled-by-default-devtools.timeline", "v8.execute", "blink.user_timing", "toplevel"])
        assert pg.act(s["open"]); pg.wait(s["ready"], 0); page.wait_for_timeout(900); br.stop_tracing(); ev = json.load(open(f))["traceEvents"]; os.unlink(f); pg.close()
        names = {(e["pid"], e["tid"]): e["args"]["name"] for e in ev if e.get("name") == "thread_name"}; busy = collections.Counter()
        X = [e for e in ev if e.get("ph") == "X" and e.get("tdur") and names.get((e["pid"], e["tid"])) == "CrRendererMain"]
        for e in X: busy[e["pid"]] += e["tdur"] if e["name"] == "ThreadControllerImpl::RunTask" else 0
        pid = max(busy, key=busy.get); X = sorted((e for e in X if e["pid"] == pid), key=lambda e: (e["ts"], -e["dur"])); kind = collections.Counter(); cnt = collections.Counter(); stack = []; tasks = []
        for e in X:  # self CPU time by event name
            while stack and stack[-1]["ts"] + stack[-1]["dur"] <= e["ts"]: stack.pop()
            kind[e["name"]] += e["tdur"]/1000; cnt[e["name"]] += 1
            if stack: kind[stack[-1]["name"]] -= e["tdur"]/1000
            stack.append(e)
        t0 = min(e["ts"] for e in X)
        for e in X:
            if e["name"] == "ThreadControllerImpl::RunTask" and e["tdur"] > 8000:
                inner = collections.Counter()
                for x in X:
                    if x is not e and e["ts"] <= x["ts"] < e["ts"] + e["dur"] and x["name"] in ("FunctionCall", "UpdateLayoutTree", "Layout", "PrePaint", "Paint", "Layerize", "Commit", "EvaluateScript", "v8.compile", "TimerFire", "FireAnimationFrame", "EventDispatch", "RunMicrotasks", "MajorGC", "MinorGC", "V8.GCFinalizeMC", "IntersectionObserverController::computeIntersections"): inner[x["name"]] += x["tdur"]/1000
                tasks.append((round((e["ts"]-t0)/1000), round(e["tdur"]/1000), {k: round(v) for k, v in inner.most_common(5)}))
        runs.append((busy[pid]/1000, kind, cnt, tasks))
    br.close()
runs.sort(key=lambda r: r[0]); tot, kind, cnt, tasks = runs[len(runs)//2]
print(f"{Path(a.dist).name} {a.area}{' second' if a.second else ''}: busy {[round(r[0]) for r in runs]} ms"); print("  self ms:", {k: round(v, 1) for k, v in kind.most_common(16) if v > 1}); print("  counts:", {k: cnt[k] for k in ("UpdateLayoutTree", "Layout", "Paint", "PrePaint", "Layerize", "FunctionCall", "FireAnimationFrame", "TimerFire")})
for t in sorted(tasks, key=lambda t: -t[1])[:8]: print("  task at", t[0], "ms:", t[1], "ms", t[2])

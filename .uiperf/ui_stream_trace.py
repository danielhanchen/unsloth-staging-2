"""Which style / layout passes a streamed reply causes and who forces them (unminified dist), from a trace.
ui_stream_trace.py --dist A[,B] --cells 40:tools,40:code [--chars 12000] [--reps 3]"""
import collections, json, os, runpy, statistics, sys, tempfile
from pathlib import Path
argv = sys.argv[:]; import argparse
ap = argparse.ArgumentParser(); ap.add_argument("--dist", required=True); ap.add_argument("--repo", type=Path, default=Path(".")); ap.add_argument("--cells", default="40:tools"); ap.add_argument("--chars", type=int, default=12000); ap.add_argument("--reps", type=int, default=3); ap.add_argument("--top", type=int, default=22)
a = ap.parse_args(); sys.path.insert(0, str(a.repo / "tests/studio"))
import _area_matrix as am
from playwright.sync_api import sync_playwright
src = (Path(__file__).parent / "ui_stream_growth.py").read_text(); ns = {"am": am, "a": a}; exec("short = am.stream_frames" + src.split("short = am.stream_frames")[1].split("def agg(pr)")[0], ns); frames = ns["frames"]
dists = a.dist.split(","); cells = [(int(c.split(":")[0]), c.split(":")[1]) for c in a.cells.split(",")]; R = collections.defaultdict(list)
KINDS = ("RunTask", "ThreadControllerImpl::RunTask")
def top(st): return next((f"{f.get('functionName') or '(anon)'}:{f.get('lineNumber')} @{f.get('url', '').split('/')[-1].rsplit('-', 1)[0]}" for f in st or [] if f.get("url")), "frame (not forced)")
with sync_playwright() as p:
    br = p.chromium.launch(headless=True); srv = {d: am.serve_app(Path(d)) for d in dists}
    for r in range(a.reps):
        for turns, kind in cells:
            for d in dists if r % 2 == 0 else dists[::-1]:
                am.stream_frames = lambda k=kind: frames(k); am.STREAM_TIMEOUT_MS = 60000 + 4 * am.STREAM_MS * len(frames(kind))
                pg = am.Page(br, srv[d][1], turns, am.app_modes()[0], am.settings_tabs()); page = pg.page; page.locator("form textarea").first.click(); page.keyboard.type(am.STREAM_PROMPT); page.wait_for_timeout(1500)
                f = tempfile.mktemp(suffix=".json"); br.start_tracing(page=page, path=f, categories=["devtools.timeline", "disabled-by-default-devtools.timeline", "disabled-by-default-devtools.timeline.stack", "toplevel"])
                page.keyboard.press("Enter"); assert pg.wait(("streamed", am.STREAM_END), 0), "did not finish"; page.wait_for_timeout(500); br.stop_tracing(); ev = json.load(open(f))["traceEvents"]; os.unlink(f); pg.close()
                names = {(e["pid"], e["tid"]): e["args"]["name"] for e in ev if e.get("name") == "thread_name"}; busy = collections.Counter(); X = [e for e in ev if e.get("ph") == "X" and names.get((e["pid"], e["tid"])) == "CrRendererMain"]
                for e in X: busy[e["pid"]] += e.get("tdur", 0) if e["name"] in KINDS else 0
                pid = max(busy, key=busy.get); X = sorted((e for e in X if e["pid"] == pid), key=lambda e: (e["ts"], -e["dur"])); kind_ms, cnt, stack = collections.Counter(), collections.Counter(), []
                for e in X:
                    while stack and stack[-1]["ts"] + stack[-1]["dur"] <= e["ts"]: stack.pop()
                    t = e.get("tdur", 0) / 1000; kind_ms[e["name"]] += t; cnt[e["name"]] += 1
                    if stack: kind_ms[stack[-1]["name"]] -= t
                    stack.append(e)
                who = collections.defaultdict(lambda: [0, 0.0, 0]); big = []
                for e in X:
                    if e["name"] in ("UpdateLayoutTree", "Layout"):
                        g = e.get("args", {}); bd = g.get("beginData", {}); n = g.get("elementCount", bd.get("dirtyObjects", 0)) or 0; w = who[(e["name"], top(bd.get("stackTrace")))]; w[0] += 1; w[1] += e.get("tdur", 0) / 1000; w[2] += n; e["name"] == "UpdateLayoutTree" and big.append((n, round(e.get("tdur", 0) / 1000, 2)))
                R[(d, turns, kind)].append((busy[pid] / 1000, kind_ms, cnt, who, big)); print(Path(d).name, turns, kind, "rep", r, f"busy {busy[pid] / 1000:.0f} ms", {k: round(kind_ms[k]) for k in ("UpdateLayoutTree", "Layout", "PrePaint", "Paint", "Layerize", "Commit", "FunctionCall")}, flush=True)
    br.close()
for (d, turns, kind), runs in sorted(R.items(), key=lambda kv: (kv[0][1], kv[0][2], kv[0][0])):
    runs.sort(key=lambda r: r[0]); tot, km, cnt, who, big = runs[len(runs) // 2]; print(f"\n##### {Path(d).name} {turns} turns, {kind}: busy {[round(r[0]) for r in runs]} ms, median {tot:.0f}")
    print("  self ms:", {k: round(v, 1) for k, v in km.most_common(18) if v > 3}); print("  counts:", {k: cnt[k] for k in ("UpdateLayoutTree", "Layout", "Paint", "PrePaint", "FunctionCall", "FireAnimationFrame", "TimerFire")}); el = sorted((b[0] for b in big), reverse=True); print("  restyled elements:", sum(el), "largest passes:", sorted(big, reverse=True)[:12])
    for (n, w), v in sorted(who.items(), key=lambda kv: -kv[1][1])[:a.top]: print(f"   {n:16} {v[0]:5}x {v[1]:7.1f} ms {v[2]:8} elements  {w}")

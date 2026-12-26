"""What grows while a reply streams: main-thread time by function for several chats on ONE unminified dist.
ui_stream_growth.py --dist DIST --cells 40:prose,600:prose,40:reasoning,40:code,40:tools [--chars 12000] [--reps 4] [--top 45]
Every cell is TURNS:KIND; the first one is the reference the others are compared with (own time and time with callees)."""
import argparse, collections, os, statistics, sys
from pathlib import Path
ap = argparse.ArgumentParser(); ap.add_argument("--dist", required=True); ap.add_argument("--repo", type=Path, default=Path(os.environ.get("WORKSPACE", ".")) / "unsloth")
ap.add_argument("--cells", default="40:prose,600:prose"); ap.add_argument("--chars", type=int, default=12000); ap.add_argument("--reps", type=int, default=4); ap.add_argument("--top", type=int, default=45); ap.add_argument("--callers", default="", help="also list who calls these native functions"); ap.add_argument("--brief", action="store_true")
a = ap.parse_args(); sys.path.insert(0, str(a.repo / "tests/studio"))
import _area_matrix as am
from playwright.sync_api import sync_playwright
short = am.stream_frames; N = max(1, a.chars // 60); LINE = "Streaming prose for the long reply, sixty characters a frame. "
def frames(kind):
    out = short(); d = lambda x: {**out[0], "choices": [{"index": 0, "delta": x, "finish_reason": None}]}
    body = [i for i, f in enumerate(out) if (f.get("choices") or [{}])[0].get("delta", {}).get("content")]; end = body[-1]
    if kind == "prose": extra = [d({"content": LINE}) for _ in range(N)]
    elif kind == "paragraphs": extra = [d({"content": LINE + ("\n\n" if k % 6 == 5 else "")}) for k in range(N)]
    elif kind == "code": extra = [d({"content": "```python\n"})] + [d({"content": f"value_{k} = compute(items[{k}], scale=0.5)  # step {k} of the job\n"}) for k in range(N)] + [d({"content": "```\n\n"})]
    elif kind == "table": extra = [d({"content": "| name | value | note |\n|---|---|---|\n"})] + [d({"content": f"| row {k} | {k * 3} | {LINE[:36]} |\n"}) for k in range(N)] + [d({"content": "\n"})]
    elif kind == "reasoning": return out[:1] + [d({"reasoning_content": LINE + ("\n\n" if k % 6 == 5 else "")}) for k in range(N)] + out[1:]
    elif kind in ("tools", "agent"):
        calls = []
        for k in range(max(4, N // 5)):
            t = {"tool_name": "web_search", "tool_call_id": f"g{k}"}; calls += [d({"reasoning_content": LINE}), {"type": "tool_start", **t, "arguments": {"query": f"query {k}"}}, d({"reasoning_content": LINE}), {"type": "tool_end", **t, "result": LINE * 4}, d({"reasoning_content": LINE})]
        if kind == "agent": out = out[:end] + [d({"content": LINE + ("\n\n" if k % 6 == 5 else "")}) for k in range(2 * N)] + out[end:]  # then a long answer
        return out[:1] + calls + out[1:]
    else: raise SystemExit(f"unknown kind {kind}")
    return out[:end] + extra + out[end:]
def agg(pr):
    n = {x["id"]: x for x in pr["nodes"]}; s = collections.Counter(); par = {c: x["id"] for x in pr["nodes"] for c in x.get("children", [])}
    for i, t in zip(pr["samples"], pr["timeDeltas"]): s[i] += t / 1000
    name = lambda i: f"{n[i]['callFrame']['functionName'] or '(anon)'}:{n[i]['callFrame']['lineNumber'] + 1} @{n[i]['callFrame']['url'].split('/')[-1].rsplit('-', 1)[0]}"; me, tot = collections.Counter(), collections.Counter()
    for i, t in s.items():
        if n[i]["callFrame"]["functionName"] in a.callers.split(",") and n[i]["callFrame"]["functionName"]: tot[f"CALL {n[i]['callFrame']['functionName']} <- {name(par[i])} <- {name(par.get(par[i], par[i]))}"] += t
        me[name(i)] += t; seen = set(); j = i
        while j is not None:
            k = name(j); k in seen or tot.update({k: t}); seen.add(k); j = par.get(j)
    return me, tot
def one(br, base, turns, kind):
    am.stream_frames = lambda: frames(kind); am.STREAM_TIMEOUT_MS = max(30000, 30000 + 4 * am.STREAM_MS * len(frames(kind)))
    pg = am.Page(br, base, turns, am.app_modes()[0], am.settings_tabs()); page = pg.page; c = pg.ctx.new_cdp_session(page)
    page.locator("form textarea").first.click(); page.keyboard.type(am.STREAM_PROMPT); page.wait_for_timeout(1500)
    c.send("Profiler.enable"); c.send("Profiler.setSamplingInterval", {"interval": 250}); c.send("Performance.enable")
    m = lambda: {x["name"]: x["value"] * (1000 if x["name"].endswith("Duration") else 1) for x in c.send("Performance.getMetrics")["metrics"]}
    b = m(); c.send("Profiler.start"); page.keyboard.press("Enter"); assert pg.wait(("streamed", am.STREAM_END), 0), f"{turns}:{kind} did not finish"; page.wait_for_timeout(500)
    pr = c.send("Profiler.stop")["profile"]; e = m(); pg.close()
    return (*agg(pr), {k: e[k] - b[k] for k in ("TaskDuration", "ScriptDuration", "LayoutDuration", "RecalcStyleDuration", "LayoutCount", "RecalcStyleCount")})
dists = a.dist.split(","); cells = [(d, int(c.split(":")[0]), c.split(":")[1]) for c in a.cells.split(",") for d in dists]; res = {c: [] for c in cells}
with sync_playwright() as p:
    br = p.chromium.launch(headless=True); srv = {d: am.serve_app(Path(d)) for d in dists}
    for r in range(a.reps):
        for c in cells if r % 2 == 0 else cells[::-1]:
            res[c].append(one(br, srv[c[0]][1], *c[1:])); print(Path(c[0]).name, *c[1:], "rep", r, {k: round(v) for k, v in res[c][-1][2].items()}, flush=True)
    br.close()
if len(dists) > 1:
    print("\nMEDIAN [min-max], first dist -> last dist")
    for c in cells[::len(dists)]:
        for k in res[c][0][2]:
            v = [[r[2][k] for r in res[(d, *c[1:])]] for d in (dists[0], dists[-1])]; m = [statistics.median(x) for x in v]; print(f"  {c[1]:4} {c[2]:11} {k:20} {m[0]:7.0f} [{min(v[0]):.0f}-{max(v[0]):.0f}] -> {m[1]:7.0f} [{min(v[1]):.0f}-{max(v[1]):.0f}]  {m[1] / max(m[0], 1e-9):.3f}x{'' if min(v[0]) > max(v[1]) or max(v[0]) < min(v[1]) else '  (overlap)'}")
if a.brief: raise SystemExit
skip = ("(idle)", "(root)"); mean = {}
for c in cells:
    x = [collections.Counter(), collections.Counter()]
    for r in res[c]: x[0].update(r[0]); x[1].update(r[1])
    mean[c] = [{k: v / a.reps for k, v in y.items() if not k.startswith(skip)} for y in x]
for c in cells:
    md = {k: round(statistics.median(r[2][k] for r in res[c])) for k in res[c][0][2]}; print(f"\n##### {Path(c[0]).name} {c[1]} turns, {c[2]}: own time {sum(v for k, v in mean[c][0].items() if not k.startswith('(program')):.0f} ms {md}")
    for lab, i in (("own time", 0), ("with callees", 1)):
        print(f" {lab}"); [print(f"  {v:8.1f} ms  {k}") for k, v in sorted(mean[c][i].items(), key=lambda kv: -kv[1])[:a.top]]
    if c != cells[0]:
        for lab, i in (("own time", 0), ("with callees", 1)):
            h, b = mean[c][i], mean[cells[0]][i]; print(f" GROWTH over {cells[0]}: {lab}"); [print(f"  {h.get(k, 0) - b.get(k, 0):+8.1f} ms  {b.get(k, 0):8.1f} -> {h.get(k, 0):8.1f}  {k}") for k in sorted(set(h) | set(b), key=lambda k: b.get(k, 0) - h.get(k, 0))[:a.top]]

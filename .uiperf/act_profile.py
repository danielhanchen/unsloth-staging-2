"""Which functions one action runs (readable build): act_profile.py --src S --dist RAW --work DIR --route /chat [--open "button:Model.*" ...] --act click:REGEX|wheel:CSS|drag:REGEX|keys:REGEX|type:REGEX [--reps 5] [--top 45] [--grep RE] [--throttle 1]
Same server and data as sweep.py; prints time with callees and own time per function, layouts and who forced them."""
import argparse, collections, json, re, sys, time
from pathlib import Path
ap = argparse.ArgumentParser(); A = ap.add_argument; A("--src"); A("--dist"); A("--work"); A("--route", default="/chat"); A("--open", action="append", default=[]); A("--act", required=True); A("--reps", type=int, default=5); A("--top", type=int, default=45); A("--grep", default=""); A("--python", default=sys.executable); A("--first", action="store_true", help="count the first time too"); A("--trace", action="store_true", help="time per kind of work and the slowest CSS selectors instead of functions"); A("--count", default="", help="how often functions matching REGEX run, per action"); A("--css", default=""); A("--view", default="1440x900"); A("--light", action="store_true", help="trace without selector statistics, for true times"); A("--ls", action="append", default=[], help="KEY=VALUE local storage")
z = ap.parse_args(); T = Path(__file__).with_name("sweep.py").read_text(); sys.argv = ["sweep.py", "--src", z.src, "--dist", z.dist, "--work", z.work, "--out", z.work + "/x.json", "--python", z.python]
exec(T[T.index("import argparse"):T.index("rows = []\n")].replace("Path(__file__)", f"Path({str(Path(__file__))!r})"))
i, j = T.index("    for _ in range(900):"), T.index("    with sync_playwright()"); setup = "\n".join(l[4:] for l in T[i:j].splitlines())
def agg(p):
    N = {x["id"]: x for x in p["nodes"]}; par = {c: x["id"] for x in p["nodes"] for c in x.get("children", [])}; own = collections.Counter(); me, tot = collections.Counter(), collections.Counter()
    for s, d in zip(p["samples"], p["timeDeltas"][1:] + [0]): own[s] += d / 1000
    nm = lambda x: (lambda f: f"{f['functionName'] or '(anon)'} {f['url'].rsplit('/', 1)[-1].split('?')[0]}:{f['lineNumber'] + 1}")(N[x]["callFrame"])
    for s, v in own.items():
        me[nm(s)] += v; seen = set(); x = s
        while x is not None:
            k = nm(x)
            if k not in seen: seen.add(k); tot[k] += v
            x = par.get(x)
    return me, tot
try:
    exec(setup)
    with sync_playwright() as pw:
        br = pw.chromium.launch(headless=True); ctx = br.new_context(viewport=dict(zip(("width", "height"), map(int, z.view.split("x"))))); LS.update(dict(x.split("=", 1) for x in z.ls)); ctx.add_init_script("(() => { const s = %s; for (const k in s) if (!localStorage.getItem(k)) localStorage.setItem(k, s[k]); })()" % json.dumps(LS)); ctx.add_init_script(INIT); page = ctx.new_page(); page.on("pageerror", lambda e: print("page error", str(e)[:200]))
        def health(r):
            try: x = r.fetch(); k = x.json(); k.update(chat_only=False, chat_only_reason=None, **({"device_type": "cuda"} if "device_type" in k else {})); r.fulfill(response=x, json=k)
            except Exception: r.abort()
        page.route("**/api/health*", health); c = ctx.new_cdp_session(page); c.send("Performance.enable", {"timeDomain": "threadTicks"}); page.goto(base + z.route, wait_until="load"); z.css and page.add_style_tag(content=z.css); page.wait_for_timeout(9000)
        def pos(rx):
            for l in page.evaluate(FIND, [z.route, 99])["out"]:
                if re.search(rx, l["lab"]): return page.evaluate(AT, l["lab"]), l["lab"]
            raise SystemExit(f"nothing matches {rx}: {[l['lab'] for l in page.evaluate(FIND, [z.route, 99])['out']][:80]}")
        for o in z.open: q, _ = pos(o); page.mouse.click(q["x"], q["y"]); page.wait_for_timeout(1200)
        kind, rx = z.act.split(":", 1); base_layers = page.evaluate(LAYERS); M = lambda: {x["name"]: x["value"] for x in c.send("Performance.getMetrics")["metrics"]}
        def act():
            if kind == "wheel":
                b = page.evaluate("(s) => { const r = document.querySelector(s).getBoundingClientRect(); return [r.x + r.width / 2, r.y + Math.min(r.height, 700) / 2]; }", rx); page.mouse.move(*b)
                for n in range(12): page.mouse.wheel(0, 120); page.wait_for_timeout(30)
            elif kind == "click": q, _ = pos(rx); page.mouse.click(q["x"], q["y"])
            elif kind == "drag":
                q, _ = pos(rx); page.mouse.move(q["x"], q["y"]); page.mouse.down()
                for n in range(24): page.mouse.move(q["x"] + (n if n < 12 else 24 - n) * 6, q["y"]); page.wait_for_timeout(16)
                page.mouse.up()
            elif kind == "keys":
                for n in range(12): page.keyboard.press(rx); page.wait_for_timeout(30)
            elif kind == "type": q, _ = pos(rx); page.mouse.click(q["x"], q["y"]); page.keyboard.type("river 12", delay=30)
        def back():
            for _ in range(4):
                if page.evaluate(LAYERS) <= base_layers: break
                page.keyboard.press("Escape"); page.wait_for_timeout(500)
            if kind == "type": [page.keyboard.press("Backspace") for _ in range(8)]
            page.wait_for_timeout(500)
        if z.count:
            c.send("Profiler.enable"); c.send("Profiler.startPreciseCoverage", {"callCount": True, "detailed": False})
            for n in range(z.reps):
                c.send("Profiler.takePreciseCoverage"); act(); page.wait_for_timeout(900); got = collections.Counter()
                for s in c.send("Profiler.takePreciseCoverage")["result"]:
                    for f in s["functions"]:
                        if f["ranges"][0]["count"] and re.search(z.count, f["functionName"]): got[f["functionName"]] += f["ranges"][0]["count"]
                print("calls, action", n + 1, dict(got.most_common(24)), flush=True); back()
            br.close(); raise SystemExit
        if z.trace:
            own, cnt, sel, inval = collections.Counter(), collections.Counter(), {}, collections.Counter(); act(); page.wait_for_timeout(900); back()
            for n in range(z.reps):
                ev, done = [], []; h1 = lambda d: ev.extend(d["value"]); h2 = lambda d: done.append(1); c.on("Tracing.dataCollected", h1); c.on("Tracing.tracingComplete", h2)
                c.send("Tracing.start", {"categories": "devtools.timeline,disabled-by-default-devtools.timeline" + ("" if z.light else ",disabled-by-default-blink.debug,disabled-by-default-devtools.timeline.invalidationTracking"), "transferMode": "ReportEvents"}); act(); page.wait_for_timeout(900); c.send("Tracing.end")
                while not done: page.wait_for_timeout(50)
                c.remove_listener("Tracing.dataCollected", h1); c.remove_listener("Tracing.tracingComplete", h2); back()
                mt = collections.Counter((e["pid"], e["tid"]) for e in ev if e["name"] in ("UpdateLayoutTree", "Layout", "FunctionCall")).most_common(1)[0][0]; X = sorted((e for e in ev if e.get("ph") == "X" and (e["pid"], e["tid"]) == mt), key=lambda e: (e["ts"], -e.get("dur", 0))); st_ = []
                for e in X:
                    d = e.get("tdur", e.get("dur", 0))
                    while st_ and st_[-1][0] <= e["ts"]: st_.pop()
                    if st_: own[st_[-1][1]] -= d
                    own[e["name"]] += d; cnt[e["name"]] += 1; st_.append((e["ts"] + e.get("dur", 0), e["name"]))
                    if e["name"] == "UpdateLayoutTree": own["  elements restyled"] += e["args"].get("elementCount", 0) * 1000
                if n == 0: print("example:", str(next((e["args"] for e in ev if e["name"] == "SelectorStats"), "no SelectorStats"))[:260])
                if n == z.reps - 1 and not z.light:
                    print("RECALCS of the last action (elements, ms, what was marked before):"); pend = []; t0 = X[0]["ts"]
                    for e in sorted((e for e in ev if (e["pid"], e["tid"]) == mt), key=lambda e: e["ts"]):
                        if e["name"] in ("StyleRecalcInvalidationTracking", "ScheduleStyleInvalidationTracking", "StyleInvalidatorInvalidationTracking"): D = e["args"]["data"]; pend.append(f"{e['name'][:10]} {D.get('reason', '')} {D.get('extraData', '')} <{(D.get('nodeName') or '')[:60]}> {D.get('changedClass') or D.get('changedAttribute') or D.get('changedPseudo') or ''} {'SUBTREE' if D.get('subtree') else ''} {str(D.get('invalidationList') or '')[:200]}")
                        if e["name"] == "UpdateLayoutTree":
                            if e["args"].get("elementCount", 0) > 100: print(f"  at {(e['ts'] - t0) / 1000:.0f} ms: {e['args']['elementCount']} elements, {e.get('dur', 0) / 1000:.1f} ms"); [print("       ", v, k) for k, v in collections.Counter(pend).most_common(24)]
                            pend = []
                for e in ev:
                    if e["name"] == "SelectorStats":
                        for r in (e["args"].get("selector_stats") or e["args"].get("data") or next(iter(e["args"].values()), {})).get("selector_timings", []): x = sel.setdefault(r["selector"], [0, 0, 0]); x[0] += r.get("elapsed (us)", r.get("elapsed", 0)); x[1] += r["match_attempts"]; x[2] += r["match_count"]
                    if e["name"] in ("StyleRecalcInvalidationTracking", "ScheduleStyleInvalidationTracking"): D = e["args"]["data"]; inval[f"{D.get('reason')} {D.get('extraData', '')} {D.get('nodeName', '')[:70]} {D.get('changedClass') or D.get('changedAttribute') or D.get('changedPseudo') or ''} {D.get('invalidatedSelectorId', '')}"] += 1
            print("own thread time per kind, per action:"); [print(f"  {v / 1000 / z.reps:8.1f} {'ms' if not k.startswith('  ') else '  '} {cnt[k] / z.reps:6.1f}x {k}") for k, v in own.most_common(22)]
            print("selectors, ms per action (attempts, matches):", round(sum(v[0] for v in sel.values()) / 1000 / z.reps, 1)); [print(f"  {v[0] / 1000 / z.reps:7.2f} ms {v[1] // z.reps:7} {v[2] // z.reps:6}  {k[:190]}") for k, v in sorted(sel.items(), key=lambda kv: -kv[1][0])[:z.top]]
            print("why restyled:"); [print(f"  {v / z.reps:7.1f}  {k[:200]}") for k, v in inval.most_common(25)]
            br.close(); raise SystemExit
        c.send("Profiler.enable"); c.send("Profiler.setSamplingInterval", {"interval": 150}); me, tot, met = collections.Counter(), collections.Counter(), []
        for n in range(z.reps + (0 if z.first or kind == "wheel" else 1)):
            count = n > 0 or z.first or kind == "wheel"; m0 = M(); c.send("Profiler.start"); act(); page.wait_for_timeout(700); p = c.send("Profiler.stop")["profile"]; m1 = M()
            if count: x, y = agg(p); me.update(x); tot.update(y); met.append({k: round((m1[k] - m0[k]) * (1000 if "Duration" in k else 1), 1) for k in ("TaskDuration", "ScriptDuration", "RecalcStyleDuration", "LayoutDuration", "LayoutCount", "RecalcStyleCount", "Nodes")})
            back()
        print("per action:", *met, sep="\n  "); g = re.compile(z.grep) if z.grep else None; skip = re.compile(r"^\((idle|root|program)"); R = len(met)
        for lab, X, k in (("with callees", tot, z.top), ("own time", me, z.top // 2)): print(lab); [print(f"  {v / R:7.1f} ms  {n}") for n, v in [(n, v) for n, v in X.most_common() if not skip.match(n) and (not g or g.search(n))][:k]]
        br.close()
finally:
    for p in reversed([psutil.Process(srv.pid), *psutil.Process(srv.pid).children(recursive=True)] if srv.poll() is None else []):
        try: p.kill()
        except psutil.Error: pass

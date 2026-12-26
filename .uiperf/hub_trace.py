"""What the Model hub costs: opening the page, opening a model, going back, twice each on a real server with data.
hub_trace.py --src S --dist DIST --work DIR [--rounds 3] [--model REGEX] [--top 25] [--requests]
Per step: time to the last change of the page, main thread CPU, script / style / layout / paint, longest task, elements restyled, functions with callees (readable build)."""
import argparse, collections, json, re, shutil, statistics as st, sys, os
from pathlib import Path
ap = argparse.ArgumentParser(); A = ap.add_argument; A("--src"); A("--dist"); A("--work"); A("--rounds", type=int, default=3); A("--top", type=int, default=25); A("--grep", default="."); A("--python", default=sys.executable); A("--requests", action="store_true"); A("--plain", action="store_true", help="no trace, CPU only"); A("--count", default="", help="how often functions matching REGEX run (with --plain)"); z = ap.parse_args(); T = Path(__file__).with_name("sweep.py").read_text()
shutil.rmtree(Path(z.work) / "home", ignore_errors=True); shutil.copytree(Path(os.environ["WORKSPACE"]) / "temp/sweep/home", Path(z.work) / "home"); sys.argv = ["sweep.py", "--src", z.src, "--dist", z.dist, "--work", z.work, "--out", z.work + "/x.json", "--python", z.python]; g = {"__name__": "x"}
exec(T[T.index("import argparse"):T.index("rows = []\n")].replace("Path(__file__)", f"Path({str(Path(__file__))!r})"), g); i, j = T.index("    for _ in range(900):"), T.index("    with sync_playwright()")
R = collections.defaultdict(list); FN = collections.defaultdict(collections.Counter); EV = collections.defaultdict(collections.Counter); REQ = collections.defaultdict(list)
def functions(ev, tid):
    N, par, own = {}, {}, collections.Counter()
    for e in ev:
        if e["name"] == "Profile" or e["name"] == "ProfileChunk":
            if e["name"] == "ProfileChunk":
                d = e["args"]["data"]; cp = d.get("cpuProfile", {})
                for n in cp.get("nodes", []): N[(e["id"], n["id"])] = n["callFrame"]; par[(e["id"], n["id"])] = (e["id"], n["parent"]) if "parent" in n else None
                for s, t in zip(cp.get("samples", []), d.get("timeDeltas", [])): own[(e["id"], s)] += t / 1000
    me, tot = collections.Counter(), collections.Counter(); nm = lambda x: f"{N[x]['functionName'] or '(anon)'} {N[x].get('url','').rsplit('/',1)[-1][:28]}:{N[x].get('lineNumber',-1)+1}"
    for s, v in own.items():
        if s not in N: continue
        me[nm(s)] += v; seen = set(); x = s
        while x is not None and x in N:
            k = nm(x)
            if k not in seen: seen.add(k); tot[k] += v
            x = par.get(x)
    return me, tot
try:
    exec("\n".join(l[4:] for l in T[i:j].splitlines()), g)
    with g["sync_playwright"]() as pw:
        br = pw.chromium.launch(headless=True); ctx = br.new_context(viewport={"width": 1440, "height": 900}); ctx.add_init_script("(() => { const s = %s; for (const k in s) if (!localStorage.getItem(k)) localStorage.setItem(k, s[k]); })()" % json.dumps(g["LS"])); page = ctx.new_page(); page.set_default_timeout(15000); page.on("pageerror", lambda e: print("page error", str(e)[:160])); reqs = []; page.on("request", lambda r: reqs.append(r.method + " " + r.url.replace(g["base"], "")[:140]))
        page.goto(g["base"] + "/chat", wait_until="load"); page.wait_for_timeout(9000); c = ctx.new_cdp_session(page); c.send("Performance.enable", {"timeDomain": "threadTicks"}); z.count and (c.send("Profiler.enable"), c.send("Profiler.startPreciseCoverage", {"callCount": True, "detailed": False})); M = lambda: {x["name"]: x["value"] * 1000 for x in c.send("Performance.getMetrics")["metrics"]}
        nav = lambda t: page.locator("[data-slot=sidebar-container] button:visible, [data-slot=sidebar-container] a:visible", has_text=t).first.click()
        def card():
            b = page.evaluate("() => { window.__nth = (window.__nth || 0) + 1; const e = [...document.querySelectorAll('main button, main a, main [role=button]')].filter((x) => /gguf/i.test(x.innerText || x.getAttribute('aria-label') || '') && x.getBoundingClientRect().height > 40 && x.getBoundingClientRect().y > 150 && x.getBoundingClientRect().y < 860)[window.__nth]; if (!e) return null; const r = e.getBoundingClientRect(); return [r.x + 30, r.y + r.height / 2, (e.getAttribute('aria-label') || e.innerText).slice(0, 60)] }"); assert b, "no model card"; page.mouse.click(b[0], b[1]); return b[2]
        STEPS = [("hub", lambda: nav("Model hub")), ("model", card), ("back", lambda: page.go_back()), ("chat", lambda: nav("New chat"))]
        for n in range(z.rounds):
            for name, act in STEPS:
                key = f"{name} {'first' if n == 0 else 'again'}"; ev, done = [], []; h1 = lambda d: ev.extend(d["value"]); h2 = lambda d: done.append(1); reqs.clear(); z.count and c.send("Profiler.takePreciseCoverage"); m0 = M(); page.evaluate("() => { window.__t0 = performance.now(); window.__last = 0; window.__mo?.disconnect(); window.__mo = new MutationObserver(() => { window.__last = performance.now() - window.__t0 }); window.__mo.observe(document.body, { subtree: true, childList: true, attributes: true, characterData: true }) }")
                if not z.plain: c.on("Tracing.dataCollected", h1); c.on("Tracing.tracingComplete", h2); c.send("Tracing.start", {"categories": "devtools.timeline,disabled-by-default-devtools.timeline,disabled-by-default-v8.cpu_profiler", "transferMode": "ReportEvents"})
                what = act(); page.wait_for_timeout(4000 if n == 0 else 2500); m1 = M(); calls = collections.Counter(); [calls.update({f["functionName"] + ":" + q["url"].rsplit("/", 1)[-1][:12]: f["ranges"][0]["count"]}) for q in (c.send("Profiler.takePreciseCoverage")["result"] if z.count else []) for f in q["functions"] if f["ranges"][0]["count"] and re.search(z.count, f["functionName"])]; calls and print(key, dict(calls.most_common(40)), flush=True); last = page.evaluate("() => window.__last"); els = page.evaluate("() => document.getElementsByTagName('*').length")
                if not z.plain:
                    c.send("Tracing.end")
                    while not done: page.wait_for_timeout(50)
                    c.remove_listener("Tracing.dataCollected", h1); c.remove_listener("Tracing.tracingComplete", h2)
                    mt = collections.Counter((e["pid"], e["tid"]) for e in ev if e["name"] in ("UpdateLayoutTree", "Layout", "FunctionCall")).most_common(1)[0][0]; X = sorted((e for e in ev if e.get("ph") == "X" and (e["pid"], e["tid"]) == mt), key=lambda e: (e["ts"], -e.get("dur", 0))); st_ = []; own = collections.Counter(); longest = 0
                    for e in X:
                        d = e.get("tdur", e.get("dur", 0)) / 1000
                        if e["name"] == "RunTask": longest = max(longest, d)
                        while st_ and st_[-1][0] <= e["ts"]: st_.pop()
                        if st_: own[st_[-1][1]] -= d
                        own[e["name"]] += d; st_.append((e["ts"] + e.get("dur", 0), e["name"]))
                        if e["name"] == "UpdateLayoutTree": own["  elements restyled"] += e["args"].get("elementCount", 0)
                    EV[key].update(own); EV[key]["  longest task (sum)"] += longest; me, tot = functions(ev, mt); FN[key].update(tot)
                R[key].append((m1["TaskDuration"] - m0["TaskDuration"], m1["ScriptDuration"] - m0["ScriptDuration"], m1["RecalcStyleDuration"] - m0["RecalcStyleDuration"], m1["LayoutDuration"] - m0["LayoutDuration"], last, els, len(reqs), what if isinstance(what, str) else "")); REQ[key].append(list(reqs))
        br.close()
finally:
    srv = g["srv"]
    for p in reversed([g["psutil"].Process(srv.pid), *g["psutil"].Process(srv.pid).children(recursive=True)] if srv.poll() is None else []):
        try: p.kill()
        except g["psutil"].Error: pass
for k, v in R.items():
    md = lambda q: st.median(x[q] for x in v); print(f"\n#### {k}: cpu {md(0):.0f} ms (script {md(1):.0f}, style {md(2):.0f}, layout {md(3):.0f}), last change at {md(4):.0f} ms, {md(5):.0f} elements, {md(6):.0f} requests {v[-1][7]}"); n = len(v)
    if not z.plain:
        print("  own time:", ", ".join(f"{a} {b/n:.0f}" for a, b in EV[k].most_common(16)))
        for a, b in [x for x in FN[k].most_common(400) if re.search(z.grep, x[0])][:z.top]: print(f"   {b/n:7.1f}  {a}")
    if z.requests:
        for q in REQ[k][0]: print("     ", q)

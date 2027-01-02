"""Time any action on two builds: act_time.py --src TREE --dists base=DIR,fix=DIR --work DIR --python PY --plan FILE.py [--rounds 3] [--only REGEX] [--count] [--profile] [--trace] [--shots DIR] [--engine webkit]
FILE.py: PLAN = {"name": dict(route="/hub", ready=lambda p: ..., step=lambda p, i: ..., steps=12, gap=150)}   p = Playwright page; ready is not measured; optional: init=JS before load, routes=lambda p: p.route(...), load=True (measure the page load itself), wait=ms after load
main = main thread ms per step, script / style+layout part of it, req = API requests in all; --count = component draws per step instead of times (own copy of the build); --profile = functions with the most own time; --trace = first round only: main thread by kind of work, and which function made the page lay out or restyle (count, ms, elements)"""
import argparse, collections, json, os, re, runpy, shutil, statistics as st, sys
from pathlib import Path
ap = argparse.ArgumentParser(); A = ap.add_argument; A("--src", required=True); A("--dists", required=True); A("--work", required=True); A("--python", required=True); A("--plan", required=True); A("--rounds", type=int, default=3); A("--only", default=""); A("--engine", default="chromium"); A("--count", action="store_true"); A("--profile", action="store_true"); A("--trace", action="store_true"); A("--shots", default=""); z = ap.parse_args()
arms = [a.split("=", 1) for a in z.dists.split(",")]; PLAN = {k: v for k, v in runpy.run_path(z.plan)["PLAN"].items() if re.search(z.only, k)}; R = collections.defaultdict(lambda: collections.defaultdict(list)); W = Path(os.environ["WORKSPACE"]); tmp = []
def counted(d):
    D = W / f"temp/dists/count_{os.getpid()}_{len(tmp)}"; shutil.copytree(d, D, copy_function=os.link); tmp.append(D)
    for p in D.rglob("*.js"):
        t = p.read_text(errors="surrogateescape"); u = re.sub(r"\bfunction ([A-Z]\w*)\((?:[\w$, ]*|\{[^()]*?\}(?:, \w+)?)\) \{", lambda x: x[0] if x[1] in ("FiberNode", "ReactElement") or x[1].startswith("Synthetic") else x[0] + f' if (globalThis.__n) globalThis.__n["{x[1]}"] = (globalThis.__n["{x[1]}"] || 0) + 1;', t)
        if u != t: p.unlink(); p.write_text(u, errors="surrogateescape")
    return str(D)
T = Path(__file__).with_name("sweep.py").read_text()
def traced(ev, label, name, n):
    main = {(e["pid"], e["tid"]) for e in ev if e.get("ph") == "M" and e.get("name") == "thread_name" and e["args"].get("name") == "CrRendererMain"}; xs = sorted((e for e in ev if e.get("ph") == "X" and (e["pid"], e["tid"]) in main), key=lambda e: (e["pid"], e["ts"], -e.get("dur", 0))); own = collections.Counter(); cnt = collections.Counter(); who = collections.defaultdict(lambda: [0, 0.0, 0]); stack = []
    for e in xs:
        while stack and (stack[-1]["pid"] != e["pid"] or stack[-1]["ts"] + stack[-1].get("dur", 0) <= e["ts"]): stack.pop()
        d = e.get("tdur", e.get("dur", 0)) / 1000; own[e["name"]] += d; cnt[e["name"]] += 1
        if stack: own[stack[-1]["name"]] -= d
        stack.append(e)
        if e["name"] in ("Layout", "UpdateLayoutTree"):
            g = e.get("args", {}); f = (g.get("beginData") or {}).get("stackTrace") or []; k = "(frame)" if not f else " < ".join(f"{x['functionName'] or '?'} {re.sub('-[^-]*$', '', x['url'].rsplit('/', 1)[-1])}:{x['lineNumber']}" for x in f[:3]); w = who[(e["name"][:6], k)]; w[0] += 1; w[1] += d; w[2] += g.get("elementCount", 0) or (g.get("beginData") or {}).get("dirtyObjects", 0)
    print(f"\n== {label} | {name} | own main thread ms per step, count per step"); [print(f"{v / n:8.1f} {cnt[k] / n:8.1f}  {k}") for k, v in own.most_common(18)]
    print(f"== {label} | {name} | layouts and restyles by caller: ms, count, elements per step"); [print(f"{w[1] / n:8.1f} {w[0] / n:7.1f} {w[2] / n:8.0f}  {k[0]} {k[1][:230]}") for k, w in sorted(who.items(), key=lambda q: -q[1][1])[:22]]
try:
    if z.count: arms = [(n, counted(d)) for n, d in arms]; z.rounds = 1
    for rnd in range(z.rounds):
        for name, dist in (arms if rnd % 2 == 0 else arms[::-1]):
            work = Path(z.work + "_" + name); work.mkdir(parents=True, exist_ok=True); sys.argv = ["sweep.py", "--src", z.src, "--dist", dist, "--work", str(work), "--out", z.work + "_x.json", "--python", z.python]
            if not (work / "home/seeded").exists() and (W / "temp/sweep/home/seeded").exists(): shutil.copytree(W / "temp/sweep/home", work / "home", dirs_exist_ok=True, symlinks=True)
            exec(T[T.index("import argparse"):T.index("rows = []\n")].replace("Path(__file__)", f"Path({str(Path(__file__))!r})")); i, j = T.index("    for _ in range(900):"), T.index("    with sync_playwright()")
            try:
                exec("\n".join(l[4:] for l in T[i:j].splitlines()))
                with sync_playwright() as pw:
                    br = getattr(pw, z.engine).launch(headless=True)
                    for label, pl in PLAN.items():
                        ctx = br.new_context(viewport={"width": 1440, "height": 900}); ctx.add_init_script("(() => { const s = %s; for (const k in s) if (!localStorage.getItem(k)) localStorage.setItem(k, s[k]); })()" % json.dumps(LS)); pl.get("init") and ctx.add_init_script(pl["init"]); ctx.add_init_script("window.__n = {}"); page = ctx.new_page(); errs = []; page.on("pageerror", lambda e: errs.append(str(e)[:300]))
                        def health(r):
                            try: x = r.fetch(); k = x.json(); k.update(chat_only=False, chat_only_reason=None, **({"device_type": "cuda"} if "device_type" in k else {})); r.fulfill(response=x, json=k)
                            except Exception: r.abort()
                        page.route("**/api/health*", health); pl.get("routes") and pl["routes"](page); page.base = base; reqs = collections.Counter(); page.on("request", lambda r: "/api/" in r.url and reqs.update([re.sub(r"\?.*|[0-9a-f-]{20,}", "", r.url.split("/api/")[1])])); CR = z.engine == "chromium"; c = ctx.new_cdp_session(page) if CR else None
                        CR and c.send("Performance.enable", {"timeDomain": "threadTicks"}); CR or page.add_init_script(BEAT)
                        def M():
                            if not CR: return {"TaskDuration": page.evaluate("window.__busy || 0") / 1000}
                            return {x["name"]: x["value"] for x in c.send("Performance.getMetrics")["metrics"]}
                        prof = z.profile and CR and rnd == 0
                        tr = z.trace and CR and rnd == 0
                        if prof: c.send("Profiler.enable"); c.send("Profiler.setSamplingInterval", {"interval": 200})
                        load = pl.get("load"); start = lambda: (page.evaluate("window.__n = {}") if not load else None, reqs.clear(), prof and c.send("Profiler.start"), M())[-1]
                        try:
                            if load: a = start()
                            page.goto(base + pl["route"], wait_until="load", timeout=120000); page.wait_for_timeout(pl.get("wait", 5000)); n = pl.get("steps", 10)
                            if load: n = 1
                            else:
                                pl.get("ready") and pl["ready"](page); page.wait_for_timeout(800); tr and br.start_tracing(page=page, categories=["devtools.timeline", "blink", "blink.debug", "cc", "v8", "disabled-by-default-devtools.timeline", "disabled-by-default-devtools.timeline.stack", "disabled-by-default-devtools.timeline.invalidationTracking"][:7]); a = start()
                                for k in range(n): pl["step"](page, k); page.wait_for_timeout(pl.get("gap", 150))
                                page.wait_for_timeout(pl.get("after", 400))
                            if tr and not load: traced(json.loads(br.stop_tracing())["traceEvents"], label, name, n)
                            d = M(); g = lambda *ks: 1000 * sum(d.get(k, 0) - a.get(k, 0) for k in ks) / n; R[label][name].append((g("TaskDuration"), g("ScriptDuration"), g("RecalcStyleDuration", "LayoutDuration"), sum(reqs.values())))
                            if prof:
                                P = c.send("Profiler.stop")["profile"]; own = collections.Counter(); by = {x["id"]: x["callFrame"] for x in P["nodes"]}
                                for s, t in zip(P["samples"], P["timeDeltas"]): f = by[s]; own[f"{f['functionName'] or '(anonymous)'} {f['url'].rsplit('/', 1)[-1]}:{f['lineNumber'] + 1}:{f['columnNumber'] + 1}"] += t / 1000
                                print(f"\n== {label} | {name} | own time in ms, whole run"); [print(f"{v:8.1f}  {k}") for k, v in own.most_common(22)]
                            if z.count: C = page.evaluate("window.__n"); print(f"{label:34} | {name:5} | draws per step {sum(C.values()) / n:7.1f} | " + ", ".join(f"{k} {v / n:.1f}" for k, v in sorted(C.items(), key=lambda q: -q[1])[:14]), flush=True)
                            if rnd == 0: print(f"   {label} | {name} | requests {dict(reqs.most_common(8))}", flush=True)
                            if z.shots and rnd == 0: Path(z.shots).mkdir(parents=True, exist_ok=True); page.screenshot(path=f"{z.shots}/{re.sub('[^a-z0-9]+', '_', label.lower())}_{name}.png", animations="disabled")
                        except Exception as e: print(f"!! {label} | {name}: {str(e)[:2500]}", flush=True); z.shots and page.screenshot(path=f"{z.shots}/ERR_{name}.png")
                        if errs: print(f"!! page errors {label} | {name}: {errs[:3]}", flush=True)
                        ctx.close()
                    br.close()
            finally: srv.terminate(); srv.wait(20)
    if not z.count:
        f = lambda v, n: f"{st.median(x[n] for x in v):7.1f} ({min(x[n] for x in v):.1f}-{max(x[n] for x in v):.1f})"
        for l, by in R.items():
            for n, _ in arms:
                if by[n]: print(f"{l:34} | {n:5} | main {f(by[n], 0)} | script {f(by[n], 1)} | style+layout {f(by[n], 2)} ms per step | req {[x[3] for x in by[n]]}", flush=True)
finally:
    for D in tmp: shutil.rmtree(D, ignore_errors=True)

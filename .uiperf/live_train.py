"""What a running training costs: size and time of each history request, the page's main thread per second on ROUTE, and the server's CPU.
live_train.py --src S --dist D[,D2] --python PY [--steps 200,5000,20000] [--rate 2] [--routes /studio,/chat] [--secs 20] [--rl] [--reps 1] [--profile F.cpuprofile] [--engine webkit]"""
import argparse, json, os, re, shutil, socket, statistics as st, subprocess, sys, time, urllib.request; from pathlib import Path
import psutil
from playwright.sync_api import sync_playwright
ap = argparse.ArgumentParser(); A = ap.add_argument; A("--src", required=True); A("--dist", required=True); A("--python", default=sys.executable); A("--steps", default="200,5000,20000"); A("--rate", default="2"); A("--routes", default="/studio,/chat"); A("--secs", type=float, default=20); A("--rl", action="store_true"); A("--reps", type=int, default=1); A("--profile", default=""); A("--shot", default=""); A("--engine", default="chromium"); A("--work", default="temp/lt_w"); A("--hidden", action="store_true", help="after loading, tell the page that its window is hidden"); z = ap.parse_args()
WS = Path(os.environ["WORKSPACE"]); T = (WS / "scripts/perf/sweep.py").read_text(); W = (WS / z.work).resolve(); shutil.rmtree(W, ignore_errors=True); W.mkdir(parents=True); shutil.copytree(WS / "temp/sweep/home", W / "home")
g = {"__name__": "x", "__file__": str(WS / "scripts/perf/sweep.py")}; sys.argv = ["sweep.py", "--src", z.src, "--dist", z.dist.split(",")[0], "--work", str(W), "--out", str(W / "x.json"), "--python", z.python]
exec(T[T.index("import argparse"):T.index("seed = W / \"home\"")], g); g["seed"] = W / "home"
for l in T.splitlines():
    if l.strip().startswith("BEAT") or l.startswith("LS ") or l.startswith("LS="): exec(l.strip(), g)
SRC = Path(z.src).resolve(); LIVE = WS / "scripts/perf/live_train_server.py"
def start(steps, dist):
    with socket.socket() as k: k.bind(("127.0.0.1", 0)); port = k.getsockname()[1]
    log = open(W / f"server_{steps}.log", "w"); e = g["env_for"](W / "home") | {"LT_STEPS": str(steps), "LT_RATE": z.rate, "LT_RL": "1" if z.rl else "0"}
    p = subprocess.Popen([z.python, "-u", str(LIVE), str(SRC / "studio/backend/run.py"), "--port", str(port), "--host", "127.0.0.1", "--frontend", str(Path(dist).resolve())], env=e, cwd=str(W / "home"), stdout=log, stderr=subprocess.STDOUT); base = f"http://127.0.0.1:{port}"
    for _ in range(900):
        if p.poll() is not None: sys.exit("server ended: " + (W / f"server_{steps}.log").read_text()[-1500:])
        try: urllib.request.urlopen(base + "/api/health", timeout=3); break
        except Exception: time.sleep(0.5)
    for _ in range(200):
        if "LIVE RUN READY" in (W / f"server_{steps}.log").read_text(): break
        time.sleep(0.3)
    return p, base
def kill(p):
    for q in reversed([psutil.Process(p.pid), *psutil.Process(p.pid).children(recursive=True)] if p.poll() is None else []):
        try: q.kill()
        except psutil.Error: pass
exec(z_login := "\n".join(l for l in T.splitlines() if l.startswith("def post")), g)
with sync_playwright() as pw:
    br = getattr(pw, z.engine).launch(headless=True); CR = z.engine == "chromium"
    for steps in map(int, z.steps.split(",")):
        for rep in range(z.reps):
            for dist in z.dist.split(","):
                srv, base = start(steps, dist); g["base"] = base
                try:
                    j = T[T.index("    for _ in range(900):"):T.index("    with sync_playwright()")]; g["srv"] = srv; exec("\n".join(l[4:] for l in j.splitlines()), g); tok = g["LS"]["unsloth_auth_token"]
                    if rep == 0 and dist == z.dist.split(",")[0]:
                        for path in ("/api/train/status", "/api/train/metrics"):
                            t = []
                            for _ in range(5): t0 = time.time(); b = urllib.request.urlopen(urllib.request.Request(base + path, headers={"Authorization": f"Bearer {tok}"}), timeout=60).read(); t.append((time.time() - t0) * 1000)
                            print(f"steps {steps:6} {path:20} {len(b)/1024:8.0f} KB  {st.median(t):6.0f} ms", flush=True)
                    for route in z.routes.split(","):
                        ctx = br.new_context(viewport={"width": 1440, "height": 900}); ctx.add_init_script("(() => { const s = %s; for (const k in s) if (!localStorage.getItem(k)) localStorage.setItem(k, s[k]); })()" % json.dumps(g["LS"])); page = ctx.new_page(); errs = []; page.on("pageerror", lambda e: errs.append(str(e)[:200])); net = [0]; page.on("response", lambda q: "/api/train/" in q.url and net.__setitem__(0, net[0] + int(q.headers.get("content-length", 0))))
                        def health(r):
                            try: x = r.fetch(); j = x.json(); j.update(chat_only=False, chat_only_reason=None, **({"device_type": "cuda"} if "device_type" in j else {})); r.fulfill(response=x, json=j)
                            except Exception: r.abort()
                        page.route("**/api/health*", health); CR or page.add_init_script(g["BEAT"]); page.goto(base + route, wait_until="load"); page.wait_for_timeout(9000)
                        if CR: c = ctx.new_cdp_session(page); c.send("Performance.enable", {"timeDomain": "threadTicks"})
                        M = (lambda: {x["name"]: x["value"] * 1000 for x in c.send("Performance.getMetrics")["metrics"]}) if CR else (lambda: {"TaskDuration": page.evaluate("() => window.__busy || 0"), "JSHeapUsedSize": 0})
                        sp = psutil.Process(srv.pid); sc = lambda: sum(sum(q.cpu_times()[:2]) for q in [sp, *sp.children(recursive=True)])
                        if z.profile and CR: c.send("Profiler.enable"); c.send("Profiler.setSamplingInterval", {"interval": 500}); c.send("Profiler.start")
                        if z.hidden: page.evaluate("() => { Object.defineProperty(document, 'hidden', { configurable: true, get: () => true }); Object.defineProperty(document, 'visibilityState', { configurable: true, get: () => 'hidden' }); document.dispatchEvent(new Event('visibilitychange')) }"); page.wait_for_timeout(500)
                        page.evaluate("() => { window.__lt = []; try { new PerformanceObserver((l) => { for (const e of l.getEntries()) window.__lt.push(Math.round(e.duration)) }).observe({ entryTypes: ['longtask'] }) } catch {} }"); net[0] = 0; m0, s0, t0 = M(), sc(), time.time(); page.wait_for_timeout(z.secs * 1000); m1, s1, dt = M(), sc(), time.time() - t0
                        if z.profile and CR: Path(f"{z.profile}_{route.strip('/')}_{steps}.cpuprofile").write_text(json.dumps(c.send("Profiler.stop")["profile"]))
                        lt = page.evaluate("() => window.__lt"); n = page.evaluate("() => [document.querySelectorAll('.recharts-surface').length, document.getElementsByTagName('*').length]"); d = lambda k: (m1.get(k, 0) - m0.get(k, 0)) / dt
                        if z.shot: page.screenshot(path=f"{z.shot}_{route.strip('/')}_{steps}.png")
                        print(f"steps {steps:6} {Path(dist).name:10} {route:8} rep {rep} page {d('TaskDuration'):6.1f} ms/s (script {d('ScriptDuration'):.1f} style {d('RecalcStyleDuration'):.1f} layout {d('LayoutDuration'):.1f}) longest {max(lt or [0])} ms, {len(lt)} long | server {1000*(s1-s0)/dt:6.0f} ms/s | {net[0]/1024/dt:7.1f} KB/s | charts {n[0]} elements {n[1]} errors {errs[:1]}", flush=True); ctx.close()
                finally: kill(srv)
    br.close()

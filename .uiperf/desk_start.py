"""How long the real desktop app takes to show itself, per build, starts taken in turns. desk_start.py --exe before=EXE --exe after=EXE --out OUT.json [--starts 9]"""
import argparse, http.server, json, os, queue, shutil, statistics as st, subprocess, sys, tempfile, threading, time
import psutil
ap = argparse.ArgumentParser(); A = ap.add_argument; A("--exe", action="append", required=True); A("--out", required=True); A("--starts", type=int, default=9); A("--shot", default=""); a = ap.parse_args(); got = queue.Queue()
class H(http.server.BaseHTTPRequestHandler):
    def do_POST(self): got.put(json.loads(self.rfile.read(int(self.headers["Content-Length"])))); self.send_response(204); self.end_headers()
    def log_message(self, *x): pass
threading.Thread(target=http.server.ThreadingHTTPServer(("127.0.0.1", 8899), H).serve_forever, daemon=True).start()
arms = dict(x.split("=", 1) for x in a.exe); rows = {k: [] for k in arms}; homes = {k: tempfile.mkdtemp(prefix=f"start_{k}_") for k in arms}
def stop(p):
    for q in reversed([p, *p.children(recursive=True)] if p.is_running() else []):
        try: q.kill()
        except psutil.Error: pass
    if sys.platform == "win32": subprocess.run(["taskkill", "/F", "/IM", "msedgewebview2.exe"], capture_output=True)
for n in range(a.starts):
    for k in (list(arms) if n % 2 == 0 else list(arms)[::-1]):
        h = homes[k]; env = dict(os.environ, WEBVIEW2_USER_DATA_FOLDER=h, HOME=h if sys.platform != "win32" else os.environ.get("HOME", h), CFFIXED_USER_HOME=h, XDG_DATA_HOME=h + "/share", XDG_CACHE_HOME=h + "/cache", XDG_CONFIG_HOME=h + "/config")
        t0 = time.time(); p = subprocess.Popen([arms[k]], env=env, stdin=subprocess.DEVNULL, stdout=open(a.out + f".{k}.log", "a"), stderr=subprocess.STDOUT); r = None
        try: r = got.get(timeout=60)
        except queue.Empty: print(k, n, "no report", "exit code", p.poll())
        if r:
            r["window_ms"] = round(r["origin"] - 1000 * t0); r["seen_ms"] = round(r["origin"] - 1000 * t0 + (r.get("shown") or 0)); rows[k].append(r); print(k, n, {x: round(v) if isinstance(v, float) else v for x, v in r.items() if x not in ("origin", "ua")}, flush=True)
        if a.shot and n == a.starts - 1 and sys.platform == "win32":
            from PIL import ImageGrab; ImageGrab.grab().save(f"{a.shot}_{k}.png")
        stop(psutil.Process(p.pid)) if p.poll() is None else None; time.sleep(2)
json.dump(rows, open(a.out, "w"), indent=1); print("| build | starts | files at start | all loaded | page drawn | first content | from launch to drawn |\n|---|---|---|---|---|---|---|")
for k, v in rows.items():
    w = v[2:] or v; f = lambda x: (lambda q: f"{st.median(q):.0f} ({min(q):.0f} to {max(q):.0f})" if q else "-")([r[x] for r in w if r.get(x) is not None]); print(f"| {k} | {len(w)} | {f('early')} | {f('loaded')} | {f('shown')} | {f('fcp')} | {f('seen_ms')} |")
os._exit(0)

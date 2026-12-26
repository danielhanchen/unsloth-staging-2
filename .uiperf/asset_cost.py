"""CPU one asset request costs in each layer of the server, straight through ASGI (no network, no test client). asset_cost.py HOME SRC DIST"""
import os, sys, time, asyncio, statistics as st
from pathlib import Path
home, src, dist = (os.path.abspath(x) for x in sys.argv[1:4]); os.makedirs(home, exist_ok=True)
for k in list(os.environ):
    if k.startswith(("HF_", "HUGGINGFACE", "XDG_", "UNSLOTH_")): del os.environ[k]
os.environ.update(UNSLOTH_STUDIO_HOME=home, UNSLOTH_HOME=home, HF_HOME=home + "/hf", HOME=home + "/user", UNSLOTH_DISABLE_STATS="1", HF_HUB_OFFLINE="1"); sys.path[:0] = [src + "/studio/backend", src]
import main
main.setup_frontend(main.app, Path(dist)); files = sorted((Path(dist) / "assets").glob("*.js"), key=lambda p: p.stat().st_size)
small = [f for f in files if 300 < f.stat().st_size < 1000][:60]; mid = [f for f in files if 3000 < f.stat().st_size < 9000][:60]; big = files[-6:]
def scope(name): return {"type": "http", "asgi": {"version": "3.0"}, "http_version": "1.1", "method": "GET", "scheme": "http", "path": "/assets/" + name, "raw_path": ("/assets/" + name).encode(), "root_path": "", "query_string": b"", "headers": [(b"host", b"127.0.0.1:8888"), (b"accept-encoding", b"gzip, deflate, br, zstd"), (b"accept", b"*/*"), (b"origin", b"http://127.0.0.1:8888"), (b"referer", b"http://127.0.0.1:8888/chat"), (b"user-agent", b"Mozilla/5.0 Chrome/140")], "client": ("127.0.0.1", 5555), "server": ("127.0.0.1", 8888), "state": {}, "app": main.app}
async def one(app, name):
    async def receive(): return {"type": "http.request", "body": b"", "more_body": False}
    got = []
    async def send(m): got.append(m)
    await app(scope(name), receive, send); return got
async def run():
    if main.app.middleware_stack is None: main.app.middleware_stack = main.app.build_middleware_stack()
    chain = [("whole app", main.app)]; m = main.app.middleware_stack
    while m is not None: chain.append((type(m).__name__, m)); m = getattr(m, "app", None)
    r = await one(main.app, small[0].name); print("status", r[0]["status"], {k.decode(): v.decode()[:60] for k, v in r[0]["headers"]})
    for label, group in (("small", small), ("mid", mid), ("big", big)):
        for f in group: await one(main.app, f.name)
        print(f"-- {label}: {len(group)} files, {sum(f.stat().st_size for f in group) // len(group)} bytes each")
        prev = None
        for name, layer in chain:
            if label != "small" and name != "whole app": continue
            c, w = [], []
            for _ in range(5):
                a, b = time.process_time(), time.perf_counter()
                for f in group: await one(layer, f.name)
                c.append(1000 * (time.process_time() - a) / len(group)); w.append(1000 * (time.perf_counter() - b) / len(group))
            v = min(c); print(f"{name:42} cpu {v:7.3f} ms  wall {min(w):7.3f} ms" + (f"   layer before cost {prev - v:6.3f}" if prev is not None else "")); prev = v
    from starlette.staticfiles import StaticFiles
    mount = next(r for r in main.app.router.routes if getattr(r, "path", "") == "/assets")
    async def files_only(name):
        s = scope(name); s["path"] = "/" + name; s["app"] = main.app; got = []
        async def send(m): got.append(m)
        async def receive(): return {"type": "http.request", "body": b"", "more_body": False}
        await mount.app(s, receive, send)
    for label, app in (("gzip + files (mount only)", files_only),):
        for g, group in (("small", small), ("mid", mid), ("big", big)):
            c = []; w = []
            for _ in range(5):
                a, b = time.process_time(), time.perf_counter()
                for f in group: await app(f.name)
                c.append(1000 * (time.process_time() - a) / len(group)); w.append(1000 * (time.perf_counter() - b) / len(group))
            print(f"{label:30} {g:6} cpu {min(c):7.3f} wall {min(w):7.3f}")
asyncio.run(run())

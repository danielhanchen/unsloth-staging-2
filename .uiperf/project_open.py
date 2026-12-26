"""Opening a project with long chats: requests, bytes, time until the rows are there and until the last chat data has arrived, main thread CPU, heap.
project_open.py --src S --clean HOME --work DIR --dists A,B [--chats 15 --turns 60 --rounds 3] [--latency MS --mbit N]"""
import argparse, json, random, shutil, sqlite3, statistics, sys, time
from pathlib import Path
ap = argparse.ArgumentParser(); A = ap.add_argument
for f in ("--src", "--clean", "--work", "--dists"): A(f, required=True)
A("--chats", type=int, default=15); A("--turns", type=int, default=60); A("--rounds", type=int, default=3); A("--latency", type=float, default=0); A("--mbit", type=float, default=0); A("--python", default=sys.executable); A("--shots", type=Path); A("--wait", type=float, default=120); A("--debug", type=Path)
z = ap.parse_args(); T = Path(__file__).with_name("sweep.py").read_text(); ALL = {}
def seed(home):
    db = next(p for p in home.rglob("studio.db")); c = sqlite3.connect(db); ids = [r[0] for r in c.execute("select id from chat_threads where project_id='proj-0' order by created_at desc")][:z.chats]; rnd = random.Random(3); words = "table layer market castle river token gradient answer summer kernel".split(); say = lambda n: " ".join(rnd.choice(words) for _ in range(n)); size = 0
    c.execute("update chat_threads set project_id=null where project_id='proj-0' and id not in (%s)" % ",".join("?" * len(ids)), ids)
    for n, t in enumerate(ids):
        at = c.execute("select created_at from chat_threads where id=?", (t,)).fetchone()[0]; c.execute("delete from chat_messages where thread_id=?", (t,)); par = None
        for i in range(z.turns):
            q = [{"type": "text", "text": f"Question {n} {say(12)}" if i == 0 else say(30)}]
            if i == 3 and n % 3 == 0: q.append({"type": "image", "image": "data:image/png;base64," + "".join(rnd.choice("ABCDEFGH01234567") for _ in range(700_000))})
            r = [{"type": "reasoning", "text": say(150)}, {"type": "tool-call", "toolCallId": f"{t}-{i}", "toolName": "web_search", "args": {"query": say(6)}, "argsText": "{}", "result": say(900)}, {"type": "text", "text": say(220)}]
            for role, body in (("user", q), ("assistant", r)):
                mid = f"{t}-{role}-{i}"; b = json.dumps(body); size += len(b); c.execute("insert into chat_messages(id,thread_id,parent_id,role,content_json,created_at) values(?,?,?,?,?,?)", (mid, t, par, role, b, at + i * 2000 + (role == "assistant") * 900)); par = mid
    c.commit(); c.close(); return len(ids), size
def run(dist, rnd):
    home = Path(z.work) / "home"; shutil.rmtree(home, ignore_errors=True); shutil.copytree(z.clean, home); n, size = seed(home)
    sys.argv = ["sweep.py", "--src", z.src, "--dist", dist, "--work", z.work, "--out", z.work + "/x.json", "--python", z.python]; g = {"__name__": "x"}
    exec(T[T.index("import argparse"):T.index("rows = []\n")].replace("Path(__file__)", f"Path({str(Path(__file__))!r})"), g); i, j = T.index("    for _ in range(900):"), T.index("    with sync_playwright()"); out = []
    try:
        exec("\n".join(l[4:] for l in T[i:j].splitlines()), g)
        with g["sync_playwright"]() as pw:
            br = pw.chromium.launch(headless=True)
            for k in range(3):
                ctx = br.new_context(viewport={"width": 1440, "height": 900}); ctx.add_init_script("(() => { const s = %s; for (const k in s) if (!localStorage.getItem(k)) localStorage.setItem(k, s[k]); })()" % json.dumps(g["LS"])); page = ctx.new_page(); page.goto(g["base"] + "/projects", wait_until="load"); page.wait_for_timeout(6000); c = ctx.new_cdp_session(page); c.send("Performance.enable", {"timeDomain": "threadTicks"}); c.send("Network.enable")
                if z.latency or z.mbit: c.send("Network.emulateNetworkConditions", {"offline": False, "latency": z.latency, "downloadThroughput": z.mbit * 125_000 or -1, "uploadThroughput": -1})
                got = {"bytes": 0, "reqs": 0}; U = {}
                c.on("Network.requestWillBeSent", lambda e: (U.__setitem__(e["requestId"], e["request"]["url"]), got.__setitem__("reqs", got["reqs"] + 1))); c.on("Network.dataReceived", lambda e: got.__setitem__("bytes", got["bytes"] + e["dataLength"] * ("/api/chat/" in U.get(e["requestId"], ""))))
                m = lambda: {x["name"]: x["value"] for x in c.send("Performance.getMetrics")["metrics"]}; a = m(); t0 = time.time(); page.get_by_role("button", name="Project mountain silver 0").last.click()
                if z.debug: page.wait_for_timeout(9000); page.screenshot(path=str(z.debug)); print(page.url, page.evaluate("() => [document.querySelectorAll('main').length, document.body.innerText.slice(0, 1500), (document.querySelector('main') || document.body).innerText.length]")); raise SystemExit
                page.wait_for_function("(n) => ((document.querySelector('main') || document.body).innerText.match(/Chat \\d+ about/g) || []).length >= n", arg=n, timeout=z.wait * 1000); rows = time.time() - t0; last = [time.time(), -1]
                while time.time() - last[0] < 2.5: page.wait_for_timeout(100); last = [time.time(), got["bytes"]] if got["bytes"] != last[1] else last
                dt = last[0] - t0; page.wait_for_timeout(2500); b = m(); c.send("HeapProfiler.enable"); text = page.evaluate("() => (document.querySelector('main') || document.body).innerText")
                out.append({"rows ms": rows * 1000, "quiet ms": dt * 1000, "cpu": (b["TaskDuration"] - a["TaskDuration"]) * 1000, "heap": b["JSHeapUsedSize"] / 1e6, "MB": got["bytes"] / 1e6, "reqs": got["reqs"], "text": text}); z.shots and k == 0 and rnd == 0 and (z.shots.mkdir(parents=True, exist_ok=True), page.screenshot(path=str(z.shots / (Path(dist).name + ".png")), animations="disabled")); ctx.close()
            br.close()
    finally:
        srv = g["srv"]
        for p in reversed([g["psutil"].Process(srv.pid), *g["psutil"].Process(srv.pid).children(recursive=True)] if srv.poll() is None else []):
            try: p.kill()
            except g["psutil"].Error: pass
    return n, size, out
for r in range(z.rounds):
    for d in z.dists.split(","):
        n, size, out = run(d, r); ALL.setdefault(d, []).extend(out); print(Path(d).name, f"{n} chats, {size / 1e6:.1f} MB stored", *(f"{k} {[round(o[k], 1) for o in out]}" for k in ("rows ms", "quiet ms", "cpu", "heap", "MB", "reqs")), flush=True)
base = None
for d, o in ALL.items():
    print("MEDIAN", Path(d).name, {k: round(statistics.median(x[k] for x in o), 1) for k in ("rows ms", "quiet ms", "cpu", "heap", "MB", "reqs")}, "n", len(o)); texts = {x["text"] for x in o}; base = base or texts; print("   page text the same as", Path(z.dists.split(",")[0]).name + ":", texts <= base, len(texts))

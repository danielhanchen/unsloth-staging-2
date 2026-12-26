"""How many chats the sidebar has loaded after scroll gestures that last the same real time in both builds (the browser makes the wheel steps, nothing waits for the page): scroll_pages.py --src S --work DIR --clean HOME --dists A,B [--rounds 3] [--speed 3000] [--secs 1.5]"""
import argparse, json, shutil, sys
from pathlib import Path
ap = argparse.ArgumentParser(); A = ap.add_argument
for f in ("--src", "--work", "--clean", "--dists"): A(f, required=True)
A("--rounds", type=int, default=3); A("--speed", type=int, default=3000); A("--secs", type=float, default=1.5); A("--gestures", type=int, default=6); A("--python", default=sys.executable)
z = ap.parse_args(); T = Path(__file__).with_name("sweep.py").read_text(); ALL = {}
def run(dist):
    shutil.rmtree(Path(z.work) / "home", ignore_errors=True); shutil.copytree(z.clean, Path(z.work) / "home")
    sys.argv = ["sweep.py", "--src", z.src, "--dist", dist, "--work", z.work, "--out", z.work + "/x.json", "--python", z.python]; g = {"__name__": "x"}
    exec(T[T.index("import argparse"):T.index("rows = []\n")].replace("Path(__file__)", f"Path({str(Path(__file__))!r})"), g); i, j = T.index("    for _ in range(900):"), T.index("    with sync_playwright()"); out = []
    try:
        exec("\n".join(l[4:] for l in T[i:j].splitlines()), g)
        with g["sync_playwright"]() as pw:
            br = pw.chromium.launch(headless=True)
            for _ in range(3):
                ctx = br.new_context(viewport={"width": 1440, "height": 900}); ctx.add_init_script("(() => { const s = %s; for (const k in s) if (!localStorage.getItem(k)) localStorage.setItem(k, s[k]); })()" % json.dumps(g["LS"])); page = ctx.new_page(); page.goto(g["base"] + "/chat", wait_until="load"); page.wait_for_timeout(6000); c = ctx.new_cdp_session(page); seq = []
                for _ in range(z.gestures):
                    c.send("Input.synthesizeScrollGesture", {"x": 150, "y": 600, "yDistance": -int(z.speed * z.secs), "speed": z.speed, "gestureSourceType": "mouse"}); page.wait_for_timeout(1500)
                    seq.append(page.evaluate("() => { const e = document.querySelector('[data-sidebar=content]'); return [e.querySelectorAll('li').length, Math.round(e.scrollTop)]; }"))
                out.append(seq); ctx.close()
            br.close()
    finally:
        srv = g["srv"]
        for p in reversed([g["psutil"].Process(srv.pid), *g["psutil"].Process(srv.pid).children(recursive=True)] if srv.poll() is None else []):
            try: p.kill()
            except g["psutil"].Error: pass
    return out
for r in range(z.rounds):
    for d in z.dists.split(","):
        for seq in run(d): ALL.setdefault(d, []).append(seq); print(d.rsplit("/", 1)[-1], "rows after each gesture", [s[0] for s in seq], "place", [s[1] for s in seq], flush=True)
import statistics
for d, seqs in ALL.items(): print("MEAN", d.rsplit("/", 1)[-1], [round(statistics.mean(s[k][0] for s in seqs), 1) for k in range(z.gestures)], "n", len(seqs))

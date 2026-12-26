"""Where does the chat come to rest when a tool ends? The same tool round again and again in one reply, on two Studio builds.
rounds_rest.py --base DIST --head DIST --repo DIR --out DIR [--engine chromium] [--rates 1,4,8] [--prefs think_open,fold] [--pages 3] [--rounds 10]
Per round: distance from the bottom at rest, and the biggest step the page made on the way. rate = CPU slowdown (Chromium only)."""
import argparse, collections, json, sys
from pathlib import Path
ap = argparse.ArgumentParser(); [ap.add_argument(f"--{k}", type=Path, required=True) for k in ("base", "head", "repo", "out")]; ap.add_argument("--engine", default="chromium"); ap.add_argument("--rates", default="1,4,8"); ap.add_argument("--prefs", default="think_open,fold"); ap.add_argument("--pages", type=int, default=3); ap.add_argument("--rounds", type=int, default=10); ap.add_argument("--still", type=int, default=1)
k = ap.parse_args(); k.out.mkdir(parents=True, exist_ok=True)
src = (Path(__file__).parent / "rounds_parity.py").read_text(); head = src.split("def pixels(", 1)[0]; run_at = head.index("def run(br, url, pref)")
sys.argv = ["x", "--base", str(k.base), "--head", str(k.head), "--out", str(k.out), "--repo", str(k.repo), "--engine", k.engine]; exec(head[:run_at])
opening = head[head.index("    ctx = br.new_context", run_at):head.index("shots = {}\n", run_at)].rstrip().rstrip(";")
exec("def begin(br, url, pref):\n" + opening + "\n    return ctx, pg, errors\n")
SCROLL = """() => { const v = document.querySelector('.aui-thread-viewport'); const w = [...v.querySelectorAll('*')].filter((e) => e.children.length === 0 && /^Working/.test(e.textContent.trim())).pop(); return { top: v.scrollTop, max: v.scrollHeight - v.clientHeight, high: v.scrollHeight, work: w ? Math.round(w.getBoundingClientRect().top) : null }; }"""
WATCH = """() => { const v = document.querySelector('.aui-thread-viewport'); window.__w = []; const until = performance.now() + 2500; const f = () => { window.__w.push([Math.round(v.scrollTop), v.scrollHeight - v.clientHeight]); if (performance.now() < until) requestAnimationFrame(f); }; requestAnimationFrame(f); }"""
def calm(pg):
    last, n = None, 0
    for _ in range(40):
        pg.wait_for_timeout(150); s = pg.evaluate(SCROLL); n = n + 1 if s == last else 0; last = s
        if n >= 5: break
    return last
rows = []
with sync_playwright() as p:
    br = getattr(p, k.engine).launch(headless=True); srv = {n: am.serve_app(x) for n, x in (("base", k.base), ("head", k.head))}
    for rate in ([int(x) for x in k.rates.split(",")] if k.engine == "chromium" else [1]):
        for pref in k.prefs.split(","):
            for page in range(k.pages):
                for arm in (("base", "head") if page % 2 == 0 else ("head", "base")):
                    ctx, pg, errors = begin(br, srv[arm][1], pref)
                    if rate > 1: ctx.new_cdp_session(pg).send("Emulation.setCPUThrottlingRate", {"rate": rate})
                    push = lambda f: pg.evaluate("([f, e]) => window.__push(f, e)", [f, False]); push(think(20, "a longer thought")); calm(pg)
                    for r in range(k.rounds):
                        i = f"r{r}"; pg.evaluate("(n) => { window.__tick = n; }", r + 1); push(think(6, f"round {r}")); push([start("python", i, {"code": f"print({r})\nprint(2)"})]); pg.wait_for_timeout(500); push([out(i, "1\n"), out(i, "2\n")]); before = calm(pg)
                        pg.evaluate(WATCH); push([end("python", i, "1\n2\n")]); after = calm(pg); w = pg.evaluate("() => window.__w")
                        rows.append(dict(rate=rate, pref=pref, page=page, arm=arm, round=r, gap=round(after["max"] - after["top"]), gap_before=round(before["max"] - before["top"]), shrink=round(before["high"] - after["high"]), work=after["work"], path=[x for q, x in enumerate(w) if q == 0 or x != w[q - 1]][:14]))
                    errors and print("page errors", arm, errors[:2]); ctx.close()
            for arm in ("base", "head"):
                R = [x for x in rows if x["arm"] == arm and x["rate"] == rate and x["pref"] == pref]
                print(f"{k.engine} x{rate} {pref:10} {arm} n={len(R)} gap at rest {dict(collections.Counter(x['gap'] for x in R).most_common(6))}  'Working' y {dict(collections.Counter(x['work'] for x in R).most_common(5))}  shrink {dict(collections.Counter(x['shrink'] for x in R).most_common(4))}", flush=True)
json.dump(rows, open(k.out / f"rest_{k.engine}.json", "w"))

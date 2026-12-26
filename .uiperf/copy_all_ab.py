"""Select the whole chat and copy it: page processor time (thread ticks) per arm, fresh page each time, arms in ABBA order.
copy_all_ab.py --dists main=D,pr=D [--turns 40,200] [--reps 8] [--copies 3]   prints medians and a paired bootstrap 95% interval; exit 1 if the copied text differs"""
import argparse, hashlib, json, os, random, statistics as st, sys, time
from pathlib import Path
ap = argparse.ArgumentParser(); ap.add_argument("--dists", required=True); ap.add_argument("--turns", default="40,200"); ap.add_argument("--reps", type=int, default=8); ap.add_argument("--copies", type=int, default=3); ap.add_argument("--repo", type=Path, default=Path(os.environ["WORKSPACE"])/"wt_gate"); ap.add_argument("--out", type=Path, default=Path("outputs/copy_all_ab.json")); a = ap.parse_args()
sys.path.insert(0, str(a.repo/"tests/studio")); import _area_matrix as am; from playwright.sync_api import sync_playwright
K = ("TaskDuration", "ScriptDuration", "LayoutDuration", "RecalcStyleDuration")
def met(c): m = {x["name"]: x["value"] for x in c.send("Performance.getMetrics")["metrics"]}; return [m[k] * 1000 for k in K]
arms = dict(x.split("=", 1) for x in a.dists.split(",")); names = list(arms); rows = []; texts = {}
with sync_playwright() as p:
    br = p.chromium.launch(headless=True); srv = {n: am.serve_app(Path(d)) for n, d in arms.items()}
    for t in map(int, a.turns.split(",")):
        for r in range(a.reps):
            for n in (names if r % 2 == 0 else names[::-1]):
                pg = am.Page(br, srv[n][1], t, am.app_modes()[0], am.settings_tabs()); page = pg.page; page.wait_for_timeout(1500); c = pg.ctx.new_cdp_session(page); c.send("Performance.setTimeDomain", {"timeDomain": "threadTicks"}); c.send("Performance.enable")
                for k in range(a.copies):
                    page.evaluate("async () => { await navigator.clipboard.writeText('SENTINEL'); const v = document.querySelector('.aui-thread-viewport'); v.focus({ preventScroll: true }); const s = getSelection(); s.removeAllRanges(); const g = document.createRange(); g.selectNodeContents(v); s.addRange(g); }"); page.wait_for_timeout(300); m0 = met(c); w = time.monotonic(); page.keyboard.press("Control+C"); txt = "SENTINEL"
                    while txt == "SENTINEL" and time.monotonic() - w < 60: txt = page.evaluate("() => navigator.clipboard.readText()"); txt == "SENTINEL" and time.sleep(.05)
                    wall = (time.monotonic() - w) * 1000; page.wait_for_timeout(600); m1 = met(c); rows.append({"turns": t, "rep": r, "arm": n, "copy": k, "wall": wall, "chars": len(txt), **{x: y - z for x, y, z in zip(K, m1, m0)}}); texts.setdefault((t, k), {}).setdefault(n, set()).add(hashlib.sha1(txt.encode()).hexdigest()[:10]); page.evaluate("() => getSelection().removeAllRanges()"); page.wait_for_timeout(300)
                pg.close()
    br.close(); [s[0].shutdown() for s in srv.values()]
a.out.write_text(json.dumps(rows)); random.seed(3407); base, head = names[0], names[-1]
for t in sorted({x["turns"] for x in rows}):
    for k in range(a.copies):
        for m in ("TaskDuration", "ScriptDuration", "wall"):
            g = lambda n: {x["rep"]: x[m] for x in rows if (x["turns"], x["copy"], x["arm"]) == (t, k, n)}; B, H = g(base), g(head); d = [H[i] - B[i] for i in B]; bs = sorted(st.median(random.choices(d, k=len(d))) for _ in range(4000))
            print(f"{t:4} turns copy {k+1} {m:15} {base} {st.median(B.values()):7.0f} ms  {head} {st.median(H.values()):7.0f} ms  difference {st.median(d):+6.0f} [{bs[100]:+.0f}, {bs[3899]:+.0f}]", flush=True)
bad = [k for k, v in texts.items() if len({h for s in v.values() for h in s}) != 1]; print("copied text the same everywhere" if not bad else f"COPIED TEXT DIFFERS {bad} {texts}"); sys.exit(bool(bad))

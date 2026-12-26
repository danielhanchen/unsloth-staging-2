"""CPU of one area of the long-chat gate per appearance, fresh page each time, arms in ABBA order.
area_modes_ab.py --dists main=D,pr=D --area wait --modes default,frosted,blurred [--turns 40] [--reps 8] [--out F]"""
import argparse, json, os, statistics as st, sys
from pathlib import Path
ap = argparse.ArgumentParser(); ap.add_argument("--dists", required=True); ap.add_argument("--repo", type=Path, default=Path(os.environ.get("WORKSPACE", "."))/"wt_perf"); ap.add_argument("--area", default="wait"); ap.add_argument("--modes", default="default,frosted,blurred"); ap.add_argument("--turns", type=int, default=40); ap.add_argument("--reps", type=int, default=8); ap.add_argument("--out", type=Path, default=Path("outputs/area_modes_ab.json")); a = ap.parse_args()
sys.path.insert(0, str(a.repo/"tests/studio")); import _area_matrix as am; from playwright.sync_api import sync_playwright
arms = dict(x.split("=", 1) for x in a.dists.split(",")); M = {m["name"]: m for m in am.app_modes()}; rows = []
with sync_playwright() as p:
    br = p.chromium.launch(headless=True); srv = {n: am.serve_app(Path(d)) for n, d in arms.items()}
    for r in range(a.reps):
        for n in (list(arms) if r % 2 == 0 else list(arms)[::-1]):
            for m in a.modes.split(","):
                pg = am.Page(br, srv[n][1], a.turns, M[m], am.settings_tabs()); c = pg.sweep(am.with_deps([a.area]))[a.area]; pg.close(); rows.append({"arm": n, "mode": m, "rep": r, **{k: v for k, v in c.items() if isinstance(v, (int, float, str))}}); print(n, m, r, {k: v for k, v in rows[-1].items() if k in ("cpu_ms", "main_ms", "status", "style_ms", "layout_ms")}, flush=True)
    br.close(); [s[0].shutdown() for s in srv.values()]
a.out.write_text(json.dumps(rows))
for m in a.modes.split(","):
    for k in ("cpu_ms", "main_ms"):
        print(m, k, *[f"{n} {st.median(v):.0f} {sorted(round(x) for x in v)}" for n in arms for v in [[x[k] for x in rows if x['arm'] == n and x['mode'] == m and k in x]] if v], sep="  ")

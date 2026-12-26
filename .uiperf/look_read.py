"""look_read.py DIR... : judges look_parity.py artifacts. A scene counts as REAL only if the PR differs from BOTH photos of main, at the same scroll position.
Prints per job: scenes, identical, noise, REAL ones with their numbers; --sheet OUT.png puts the REAL ones side by side (main | PR | difference x8)."""
import json, sys
from pathlib import Path
from PIL import Image, ImageChops
args = sys.argv[1:]; sheet = args[args.index("--sheet") + 1] if "--sheet" in args else None; dirs = [Path(x) for x in args if x != "--sheet" and x != sheet]; keep = []
def d(x, y):
    g = ImageChops.difference(x, y).split(); m = ImageChops.lighter(ImageChops.lighter(g[0], g[1]), g[2]); h = m.histogram(); return sum(h[5:]), sum(h[9:]), sum(h[25:]), max((i for i, n in enumerate(h) if n), default=0), m.point(lambda v: 255 if v > 8 else 0).getbbox(), m
for D in dirs:
    f = D/"shots"/"results.json"
    if not f.exists(): print("##", D.name, "no results.json;", (D/"rc.txt").read_text().strip() if (D/"rc.txt").exists() else ""); continue
    R = json.loads(f.read_text()); proof = [r for r in R if "rest" in r]; R = [r for r in R if "rest" not in r]; ok = [r for r in R if "diff" in r]; same = [r for r in ok if r["diff"][0] == 0]; small = [r for r in ok if r["diff"][0] and r["diff"][2] <= 8]; rest = [r for r in ok if r["diff"][2] > 8]; noise = []; real = []
    for r in rest:
        a = r["facts"]; pos = lambda n: (a[n]["top"], a[n]["high"]); t = r["tag"].replace(" ", "_"); I = {n: Image.open(D/"shots"/f"{t}_{n}.png").convert("RGB") for n in ("main", "again", "pr")}
        x, y = d(I["main"], I["pr"]), d(I["again"], I["pr"]); best = min(x, y, key=lambda z: z[1]); moved = pos("pr") not in (pos("main"), pos("again"))
        if best[1] <= 60: noise.append((r["tag"], "equals one photo of main" if best[1] < 5 else f"{best[1]} px over 8, max {best[3]}"))
        elif moved: noise.append((r["tag"], f"scrolled differently {pos('main')} {pos('pr')}"))
        else: real.append((r["tag"], best[:5], r["noise"][:3])); keep.append((r["tag"], I["main"], I["pr"], best[5], best[4]))
    c = [r for r in ok if r["facts"]["pr"]["cover"]]; s = [r for r in ok if r["facts"]["pr"]["still"]]
    print(f"## {D.name}: {len(R)} scenes, {len(same)} identical, {len(small)} at most 8 of 255 levels, {len(noise)} noise, {len(real)} REAL, {len(R) - len(ok)} errors | cover active in {len(c)}, still copy in {len(s)} | most px over 8 among the small ones 0, cover scenes largest step {max((r['diff'][2] for r in c), default=0)}")
    for t, b, n in real: print(f"   REAL {t}: px over 4/8/24 = {b[0]}/{b[1]}/{b[2]}, max {b[3]}, box {b[4]}; main against itself {n}")
    for t, w in noise: print(f"   noise {t}: {w}")
    for r in proof:
        if "rest" in r: print("   REST", r["tag"].replace(" (sidebar against main at rest)", ""), "| main typing px>4/8 %d/%d max %d | PR typing %d/%d max %d | PR at rest %d/%d max %d" % (*r["rest"]["main_typing"], *r["rest"]["pr_typing"], *r["rest"]["pr_rest"]))
    for r in R:
        if "error" in r: print("   ERROR", r["tag"], str(r["error"])[:160])
if sheet and keep:
    rows = []
    for t, m, p, df, b in keep[:14]:
        x0, y0, x1, y1 = b; w = max(260, x1 - x0 + 40); h = max(120, y1 - y0 + 40); x0 = max(0, min(x0 - 20, m.width - w)); y0 = max(0, min(y0 - 20, m.height - h)); bx = (x0, y0, min(m.width, x0 + w), min(m.height, y0 + h))
        c = [z.crop(bx) for z in (m, p)] + [df.crop(bx).point(lambda v: min(255, v*8)).convert("RGB")]; W = sum(i.width for i in c) + 16; im = Image.new("RGB", (W, c[0].height), "red"); x = 0
        for i in c: im.paste(i, (x, 0)); x += i.width + 8
        im.thumbnail((1500, 500)); rows.append(im); print("sheet row:", t, bx)
    S = Image.new("RGB", (max(i.width for i in rows), sum(i.height + 8 for i in rows)), "blue"); y = 0
    for i in rows: S.paste(i, (0, y)); y += i.height + 8
    S.save(sheet); print("sheet", S.size)

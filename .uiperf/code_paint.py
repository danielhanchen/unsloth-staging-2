"""Do code blocks paint the same in two builds? Per character of every fence: colour, background, italic, weight, underline as computed, light and dark; plus a picture of each fence compared pixel by pixel.
code_paint.py --dists main=D,pr=D [--turns 20] [--engine chromium] [--out DIR]"""
import argparse, io, json, os, sys
from pathlib import Path
ap = argparse.ArgumentParser(); ap.add_argument("--dists", required=True); ap.add_argument("--turns", type=int, default=20); ap.add_argument("--engine", default="chromium"); ap.add_argument("--repo", type=Path, default=Path(os.environ["WORKSPACE"])/"wt_gate"); ap.add_argument("--out", type=Path, default=Path("outputs/code_paint")); a = ap.parse_args()
sys.path.insert(0, str(a.repo/"tests/studio")); a.out.mkdir(parents=True, exist_ok=True)
import _area_matrix as am
from PIL import Image, ImageChops
from playwright.sync_api import sync_playwright
PAINT = r"""() => [...document.querySelectorAll('.aui-thread-root pre code')].map((code) => { const out = []; const w = document.createTreeWalker(code, NodeFilter.SHOW_TEXT); let n;
  while ((n = w.nextNode())) { const e = n.parentElement, s = getComputedStyle(e); let bg = '', deco = ''; for (let p = e; p && p !== code; p = p.parentElement) { const q = getComputedStyle(p); if (!bg && q.backgroundColor !== 'rgba(0, 0, 0, 0)') bg = q.backgroundColor; if (!deco && q.textDecorationLine !== 'none') deco = q.textDecorationLine; }
    for (const ch of n.data) out.push([ch, s.color, bg, s.fontStyle, s.fontWeight, deco].join('|')); }
  const lines = [...code.children].map((l) => { const b = getComputedStyle(l, '::before'); return [b.color, b.content, b.fontStyle, b.fontWeight].join('|'); }); return { out, lines }; })"""
modes = [m for m in am.app_modes()]; light = modes[0]; dark = next((m for m in modes if "dark" in json.dumps(m).lower()), None); print("modes", light, dark)
got = {}
with sync_playwright() as p:
    br = getattr(p, a.engine).launch(headless=True)
    for spec in a.dists.split(","):
        name, d = spec.split("=", 1); srv, base = am.serve_app(Path(d))
        for m in (light, dark):
            pg = am.Page(br, base, a.turns, m, am.settings_tabs()); page = pg.page; page.mouse.move(1435, 450); page.wait_for_timeout(4000)
            f = page.evaluate(PAINT); shots = []
            for i in range(page.locator('.aui-thread-root pre').count()):
                e = page.locator('.aui-thread-root pre').nth(i); e.scroll_into_view_if_needed(); page.wait_for_timeout(500); shots.append(Image.open(io.BytesIO(e.screenshot())).convert("RGB"))
            tag = "light" if m is light else "dark"; got[name, tag] = (f, shots); [s.save(a.out/f"{name}_{tag}_{i}.png") for i, s in enumerate(shots)]; print(name, tag, "fences", len(f), "chars", sum(len(x["out"]) for x in f), "colours", len({c.split("|")[1] for x in f for c in x["out"]}), "italic", sum("|italic|" in c for x in f for c in x["out"]), flush=True); pg.close()
    br.close()
names = [s.split("=")[0] for s in a.dists.split(",")]; bad = 0
for n in names[1:]:
    for tag in ("light", "dark"):
        (f, s), (g, t) = got[names[0], tag], got[n, tag]; chars = sum(x != y for u, v in zip(f, g) for x, y in zip(u["out"], v["out"])) + sum(len(u["out"]) != len(v["out"]) for u, v in zip(f, g)); nums = sum(u["lines"] != v["lines"] for u, v in zip(f, g))
        px = [sum(1 for q in ImageChops.difference(x, y).getdata() if q != (0, 0, 0)) if x.size == y.size else f"size {x.size} {y.size}" for x, y in zip(s, t)]; bad += bool(chars or nums or any(px) or len(f) != len(g) or len(s) != len(t) or not f)
        print(f"{names[0]} vs {n} {tag}: fences {len(f)}/{len(g)}, characters painted differently {chars}, line numbers {nums}, pixels {px}", flush=True)
print("RESULT", "FAIL" if bad else "PASS")

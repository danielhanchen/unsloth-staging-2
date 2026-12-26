"""GPU / compositor memory of the Studio page per state, from Chromium memory-infra dumps.
ui_mem.py --dist DIR [--repo unsloth] --turns 40 --modes default,liquid-3d --dpr 2 --out x.json
Runs the gate's own page driver (tests/studio/_area_matrix.py) on a prebuilt dist with GPU raster (SwiftShader)."""
import argparse, json, sys, time, collections, os
from pathlib import Path
ap = argparse.ArgumentParser()
ap.add_argument("--dist", type=Path, required=True); ap.add_argument("--repo", type=Path, default=Path(os.environ["WORKSPACE"])/"unsloth")
ap.add_argument("--turns", type=int, default=40); ap.add_argument("--modes", default="default,liquid-3d")
ap.add_argument("--dpr", type=float, default=2); ap.add_argument("--size", default="1440x900")
ap.add_argument("--css", default=""); ap.add_argument("--states", default="launch,settings,settings_closed,scrolled")
ap.add_argument("--headed", action="store_true"); ap.add_argument("--wallpaper", action="store_true")
ap.add_argument("--layers", action="store_true"); ap.add_argument("--out", type=Path)
a = ap.parse_args()
sys.path.insert(0, str(a.repo/"tests/studio"))
import _area_matrix as am
from playwright.sync_api import sync_playwright
W, H = map(int, a.size.split("x"))

class P(am.Page):
    pass

def dump(browser):
    cdp = browser.new_browser_cdp_session(); ev = []; done = []
    cdp.on("Tracing.dataCollected", lambda e: ev.extend(e["value"]))
    cdp.on("Tracing.tracingComplete", lambda e: done.append(1))
    cdp.send("Tracing.start", {"transferMode": "ReportEvents", "traceConfig": {"includedCategories": ["disabled-by-default-memory-infra"], "excludedCategories": ["*"], "memoryDumpConfig": {"triggers": []}}})
    cdp.send("Tracing.requestMemoryDump", {"deterministic": False, "levelOfDetail": "detailed"})
    cdp.send("Tracing.end")
    t = time.time()
    while not done and time.time()-t < 60: pg_wait(50)
    cdp.detach()
    names = {}; out = collections.defaultdict(dict)
    for e in ev:
        if e.get("ph") == "M" and e.get("name") == "process_name": names[e["pid"]] = e["args"]["name"]
    for e in ev:
        if e.get("ph") in ("v", "V"):
            d = e.get("args", {}).get("dumps", {})
            al = d.get("allocators") or {}
            for k, v in al.items():
                s = v.get("attrs", {}).get("size")
                if s: out[(e["pid"], names.get(e["pid"], "?"))][k] = int(s["value"], 16)
    return out

def summarise(d):
    r = {}
    for (pid, name), al in d.items():
        for k, v in al.items():
            parts = k.split("/")
            if name in ("GPU Process", "Gpu", "GPU"):
                if parts[0] in ("gpu", "skia", "viz", "cc") and len(parts) == (3 if parts[0]=="gpu" and len(parts)>2 else len(parts)):
                    key = "/".join(p for p in parts[:3] if not p.startswith("0x"))
                    key = "GPU:" + "/".join(x for x in key.split("/") if not x.startswith("client_") and not x.startswith("context_"))
                    if not any(o != k and k.startswith(o + "/") for o in al): r[key] = r.get(key, 0) + v
            elif name == "Renderer":
                if parts[0] in ("cc",) and not any(o != k and o.startswith(k + "/") for o in al):
                    r["R:cc/" + (parts[1] if len(parts) > 1 else "")] = r.get("R:cc/" + (parts[1] if len(parts) > 1 else ""), 0) + v
                if k in ("v8/main/heap", "blink_gc/main/heap", "malloc", "partition_alloc/partitions"): r["R:" + k] = r.get("R:" + k, 0) + v
    return {k: round(v / 2**20, 1) for k, v in sorted(r.items()) if v > 2**18}

LAYERS = "x"
def layers(page):
    c = page.context.new_cdp_session(page); got = []
    c.on("LayerTree.layerTreeDidChange", lambda e: got.append(e.get("layers")))
    c.send("DOM.enable"); c.send("DOM.getDocument", {"depth": 0}); c.send("LayerTree.enable"); page.wait_for_timeout(500)
    ls = [g for g in got if g]; res = []
    for l in (ls[-1] if ls else []):
        if not l.get("drawsContent"): continue
        nm = ""
        if l.get("backendNodeId"):
            try:
                n = c.send("DOM.describeNode", {"backendNodeId": l["backendNodeId"]})["node"]; at = n.get("attributes", [])
                am_ = dict(zip(at[::2], at[1::2])); nm = f"{n['nodeName'].lower()}#{am_.get('id','')}.{am_.get('class','')[:80]} {am_.get('data-slot','')}"
            except Exception as e: nm = "?" + str(e)[:40]
        rs = []
        try: rs = c.send("LayerTree.compositingReasons", {"layerId": l["layerId"]}).get("compositingReasonIds", [])
        except Exception: pass
        res.append((l["width"] * l["height"], f"{l['width']:.0f}x{l['height']:.0f}", nm, rs))
    c.send("LayerTree.disable"); c.detach()
    return sorted(res, key=lambda x: -x[0])

with sync_playwright() as p:
    args = ["--use-angle=swiftshader", "--enable-unsafe-swiftshader", "--enable-gpu-rasterization", "--ignore-gpu-blocklist", "--force-gpu-rasterization"]
    br = p.chromium.launch(headless=not a.headed, args=args, channel="chromium")
    onc = br.new_context
    br_new = lambda **k: onc(**{**k, "viewport": {"width": W, "height": H}, "device_scale_factor": a.dpr})
    br.new_context = br_new
    srv, base = am.serve_app(a.dist); results = {}
    allm = {m["name"]: m for m in am.app_modes()}
    if a.modes == "list": print(list(allm)); sys.exit()
    for mn in a.modes.split(","):
        pg = P(br, base, a.turns, allm[mn], am.settings_tabs()); page = pg.page
        pg_wait = page.wait_for_timeout
        if a.css: page.add_style_tag(content=a.css)
        def snap(st):
            page.wait_for_timeout(1500); d = dump(br); s = summarise(d); results.setdefault(mn, {})[st] = s
            g = sum(v for k, v in s.items() if k.startswith("GPU:gpu/shared_images") or k.startswith("GPU:gpu/shared")) 
            print(f"{mn:12} {st:16}", json.dumps(s), flush=True)
            if a.layers:
                for x in layers(page)[:14]: print("     ", x[1], x[2], x[3])
        for st in a.states.split(","):
            if st == "launch": snap(st)
            elif st == "settings": page.keyboard.press("Control+Comma"); page.wait_for_selector('[role="dialog"]'); snap(st)
            elif st == "settings_closed": page.keyboard.press("Escape"); page.wait_for_function("()=>!document.querySelector('[role=\"dialog\"]')"); snap(st)
            elif st == "scrolled": page.evaluate(am.SCROLL, ["thread", am.SCROLL_FRAMES, am.SCROLL_STEP_PX]); snap(st)
            elif st == "quiet": page.wait_for_timeout(8000); snap(st)
        pg.close()
    br.close(); srv.shutdown()
if a.out: a.out.parent.mkdir(parents=True, exist_ok=True); a.out.write_text(json.dumps(results, indent=1))

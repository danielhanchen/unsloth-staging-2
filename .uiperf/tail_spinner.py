"""Images and Video strips with more than one page, two builds: same pictures at both ends of the strip, and what the page costs at rest (Studio's default settings).
tail_spinner.py --src S --python PY --dist base=DIR --dist head=DIR --out DIR [--reps 3]"""
import argparse, collections, io, json, os, re, shutil, statistics as st, sys; from pathlib import Path
ap = argparse.ArgumentParser(); A = ap.add_argument; A("--src"); A("--python"); A("--dist", action="append"); A("--out"); A("--reps", type=int, default=3); A("--secs", type=float, default=8); A("--widths", default="1440"); z = ap.parse_args()
from PIL import Image, ImageChops
W = Path(os.environ["WORKSPACE"]); T = (W / "scripts/perf/sweep.py").read_text(); out = (W / z.out).resolve(); out.mkdir(parents=True, exist_ok=True); D = dict(x.split("=", 1) for x in z.dist); R = collections.defaultdict(list); P = {}
VID = lambda n: {"id": f"v{n:03}", "url": f"/api/inference/video/gallery/v{n:03}/file", "prompt": f"clip {n}", "seed": n, "width": 640, "height": 384, "num_frames": 49, "fps": 24, "steps": 8, "guidance": 1.0, "created_at": 1766600000 - n * 60, "duration_s": 2.0, "repo_id": "unsloth/LTX-2-GGUF", "model": "unsloth/LTX-2-GGUF", "size_bytes": 1000}
def run(name, dist, rep):
    work = out / "w"; shutil.rmtree(work, ignore_errors=True); work.mkdir(); shutil.copytree(W / "temp/sweep/home", work / "home"); sys.argv = ["sweep.py", "--src", z.src, "--dist", dist, "--work", str(work), "--out", str(work / "x.json"), "--python", z.python]; g = {"__name__": "x"}
    exec(T[T.index("import argparse"):T.index("rows = []\n")].replace("Path(__file__)", f"Path({str(W / 'scripts/perf/sweep.py')!r})"), g); i, j = T.index("    for _ in range(900):"), T.index("    with sync_playwright()"); psutil = g["psutil"]
    try:
        exec("\n".join(l[4:] for l in T[i:j].splitlines()), g)
        with g["sync_playwright"]() as pw:
            br = pw.chromium.launch(headless=True); me = psutil.Process()
            for w in map(int, z.widths.split(",")):
                for pth in ("/images", "/video"):
                    ctx = br.new_context(viewport={"width": w, "height": 900}); ctx.add_init_script("(() => { const s = %s; for (const k in s) if (!localStorage.getItem(k)) localStorage.setItem(k, s[k]); })()" % json.dumps(g["LS"])); page = ctx.new_page(); page.set_default_timeout(15000); errs = []; page.on("pageerror", lambda e: errs.append(str(e)[:100])); held = []
                    def vids(r):
                        if re.search(r"offset=0(&|$)", r.request.url): r.fulfill(json={"videos": [VID(n) for n in range(50)], "has_more": True})
                        else: held.append(r)
                    if pth == "/video": page.route(re.compile(r"/api/inference/video/gallery\?"), vids)
                    else: page.route(re.compile(r"/api/.*/gallery\?"), lambda r: held.append(r) if re.search(r"offset=[1-9]", r.request.url) else r.continue_())
                    def card(r):  # this server has no graphics card: say it has one, or the Video page stays locked
                        x = r.fetch(); k = x.json()
                        for f in ("video_unavailable_reason", "video_disabled_reason", "chat_only_reason"):
                            if f in k: k[f] = None
                        k.update(chat_only=False, **({"device_type": "cuda"} if "device_type" in k else {}), **({"video_supported": True} if "video_supported" in k else {})); r.fulfill(response=x, json=k)
                    page.route("**/api/health*", card); page.route("**/api/system/hardware*", card); page.route("**/api/system/gpu*", card); page.route(re.compile(r"/api/inference/video/gallery/v\d+/signed-url"), lambda r: r.fulfill(json={"url": "/clip.webm"})); page.route("**/clip.webm*", lambda r: r.fulfill(body=(W / "temp/clip.webm").read_bytes(), content_type="video/webm")); page.goto(g["base"] + pth, wait_until="load"); page.wait_for_timeout(9000);
                    for _ in range(3):  # the notices (an update, a runtime to install) come at any time: not part of the comparison
                        for t in ("Later",):
                            q = page.get_by_role("button", name=t, exact=True)
                            if q.count(): q.first.click(); page.wait_for_timeout(400)
                    page.wait_for_timeout(800); page.mouse.move(w - 5, 5); page.wait_for_timeout(1500)
                    TAIL = "() => { const s = [...document.querySelectorAll('.size-16.shrink-0 > svg[aria-label=Loading]')].pop(); if (!s) return null; const r = s.getBoundingClientRect(), b = s.closest('.overflow-x-auto'); return { x: Math.round(r.x), y: Math.round(r.y), strip: [b.scrollWidth, b.clientWidth, b.offsetHeight], animations: document.getAnimations().length } }"
                    c = ctx.new_cdp_session(page); c.send("Performance.enable", {"timeDomain": "threadTicks"}); procs = [p for p in me.children(recursive=True) if "chrom" in p.name() or "headless" in p.name()]; cpu = lambda: {p.pid: sum(p.cpu_times()[:2]) for p in procs if p.is_running()}; c0 = cpu(); page.wait_for_timeout(z.secs * 1000); c1 = cpu(); R[w, pth, name].append(1000 * sum(c1.get(p, 0) - c0[p] for p in c0) / z.secs); info = page.evaluate(TAIL)  # after the reading: asking a skipped part for its place wakes it
                    if rep == 0:
                        shot = lambda: Image.open(io.BytesIO(page.screenshot())).convert("RGB"); P[w, pth, "start", name] = shot()
                        page.evaluate("() => { const b = [...document.querySelectorAll('.size-16.shrink-0 > svg[aria-label=Loading]')].pop().closest('.overflow-x-auto'); b.scrollLeft = 1e6 }"); page.wait_for_timeout(1500); page.evaluate("() => document.getAnimations().forEach((a) => { a.pause(); a.currentTime = 400 })"); page.wait_for_timeout(300); end = page.evaluate(TAIL); P[w, pth, "end", name] = shot(); print(name, w, pth, "at rest", info, "| scrolled to the end", end, "| next page asked", len(held), "| page errors", errs[:2], flush=True)
                    [r.abort() for r in held]; ctx.close()
            br.close()
    finally:
        srv = g["srv"]
        for p in reversed([psutil.Process(srv.pid), *psutil.Process(srv.pid).children(recursive=True)] if srv.poll() is None else []):
            try: p.kill()
            except psutil.Error: pass
for rep in range(z.reps):
    for n in (list(D) if rep % 2 == 0 else list(D)[::-1]): run(n, D[n], rep)
a, b = list(D)
for k in sorted({k[:3] for k in P}):
    x, y = P[(*k, a)], P[(*k, b)]; h = ImageChops.difference(x, y).convert("L").histogram(); print("picture", *k, "pixels that differ", sum(h[1:]), "over 2 levels", sum(h[3:])); x.save(out / f"{k[1][1:]}_{k[0]}_{k[2]}_{a}.png"); y.save(out / f"{k[1][1:]}_{k[0]}_{k[2]}_{b}.png")
for k in sorted(R): print("at rest", *k, f"all browser processes {st.median(R[k]):.0f} ms per second", [round(x) for x in R[k]])
shutil.rmtree(out / "w", ignore_errors=True)

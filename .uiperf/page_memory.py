"""Memory of the page process and its scripts after a start. page_memory.py --src S --home H [--python PY] LABEL=DIST..."""
import argparse, json, os, re, shutil, socket, statistics as st, subprocess, sys, time, urllib.request
from pathlib import Path
import psutil
from playwright.sync_api import sync_playwright
ap = argparse.ArgumentParser(); A = ap.add_argument; A("dists", nargs="+"); A("--src", type=Path, required=True); A("--home", type=Path, required=True); A("--python", default=sys.executable); A("--reps", type=int, default=5); a = ap.parse_args(); T = Path(__file__).with_name("start_gap.py").read_text(); rows = {}; HOME = str(a.home)
i, j = T.index("home = a.home"), T.index("MARK = "); boot = T[i:j]; i, j = T.index("    for _ in range(600):"), T.index("    with sync_playwright()"); setup = "\n".join(l[4:] for l in T[i:j].splitlines())
for r in range(a.reps):
    for x in (a.dists if r % 2 == 0 else a.dists[::-1]):
        label, dist = x.split("=", 1); a.dist = Path(dist); a.home = Path(f"{HOME}_{r}_{label}"); exec(boot)
        try:
            exec(setup); LS = {"unsloth_auth_token": t["access_token"], "unsloth_auth_refresh_token": t["refresh_token"], "unsloth_chat_onboarding_done": "1", "unsloth_onboarding_done": "1"}
            with sync_playwright() as pw:
                me = {p.pid for p in psutil.Process().children(recursive=True)}; br = pw.chromium.launch(headless=True); ctx = br.new_context(viewport={"width": 1440, "height": 900}); ctx.add_init_script("(() => { const s = %s; for (const k in s) if (!localStorage.getItem(k)) localStorage.setItem(k, s[k]); })()" % json.dumps(LS)); page = ctx.new_page(); page.goto(base + "/chat"); page.wait_for_timeout(9000)
                c = ctx.new_cdp_session(page); c.send("HeapProfiler.collectGarbage"); c.send("HeapProfiler.collectGarbage"); page.wait_for_timeout(500); h = c.send("Runtime.getHeapUsage")
                uss = max(p.memory_full_info().uss for p in psutil.Process().children(recursive=True) if p.pid not in me and "--type=renderer" in " ".join(p.cmdline())); rows.setdefault(label, []).append((uss / 2**20, h["usedSize"] / 2**20, h.get("backingStorageSize", 0) / 2**20, h.get("embedderHeapUsedSize", 0) / 2**20)); br.close()
        finally:
            for p in [*psutil.Process(srv.pid).children(recursive=True), psutil.Process(srv.pid)]:
                try: p.kill()
                except psutil.Error: pass
for k, v in rows.items(): print(k, "page process", round(st.median(x[0] for x in v), 1), [round(x[0]) for x in v], "JS heap", round(st.median(x[1] for x in v), 1), "backing", round(st.median(x[2] for x in v), 1), "embedder", round(st.median(x[3] for x in v), 1), "MB")

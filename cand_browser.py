# SPDX-License-Identifier: AGPL-3.0-only
"""cand_browser.py OUT.json : after cand_use.py: the installed Studio in a real browser (Playwright, Chromium): sign in, one question typed and sent, the answer read from the page, page errors. Needs the password file of cand_use.py."""
import json, os, re, subprocess, sys, time, urllib.request
OUT = sys.argv[1]; WIN = os.name == "nt"; X = ".exe" if WIN else ""; U = os.environ.get("UNSLOTH_HOME") or os.path.join(os.path.expanduser("~"), ".unsloth"); PORT = 18948; B = f"http://127.0.0.1:{PORT}"; PW = open(os.path.join(U, "cand_password.txt")).read(); R = {}; bad = []; TOK = None
EXE = os.environ.get("CAND_EXE") or next(p for p in (os.path.join(U, "studio", "bin", "unsloth" + X), os.path.join(U, "studio", "unsloth_studio", "Scripts" if WIN else "bin", "unsloth" + X)) if os.path.exists(p))
def step(n, ok, **k): R[n] = {"ok": bool(ok), **k}; ok or bad.append(n); print("browser", "PASS" if ok else "FAIL", n, json.dumps(k, default=str)[:900], flush=True); json.dump({"bad": bad, "steps": R}, open(OUT, "w"), indent=1, default=str)
def call(path, body=None, t=60):
    h = {"Content-Type": "application/json", **({"Authorization": "Bearer " + TOK} if TOK else {})}
    try:
        with urllib.request.urlopen(urllib.request.Request(B + path, data=json.dumps(body).encode() if body is not None else None, headers=h), timeout=t) as r: return r.status, json.loads(r.read() or b"null")
    except Exception as e: return 0, repr(e)[:300]
def _patient(call0):   # Hugging Face answers a shared address of test machines with 429 now and then: wait, that is no fault of Unsloth
    import time
    def f(path, *a, **k):
        for n in range(16):
            r = call0(path, *a, **k)
            if path not in ("/api/inference/load", "/api/train/start") or r[0] == 200 or not re.search("429|rate.limit", str(r[1])): return r
            print("  Hugging Face says 429, waiting 60 s (%d)" % (n + 1), flush=True); time.sleep(60)
        return r
    return f
call = _patient(call)
p = subprocess.Popen([EXE, "studio", "-H", "127.0.0.1", "-p", str(PORT)], stdout=open(OUT + ".server.log", "wb"), stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL); t = time.time()
try:
    while time.time() - t < 300 and call("/api/health", t=5)[0] != 200: time.sleep(1)
    TOK = call("/api/auth/login", {"username": "unsloth", "password": PW})[1]["access_token"]; s, j = call("/api/inference/load", {"model_path": "unsloth/Qwen3.5-%s-GGUF" % ("4B" if "--card" in sys.argv else "2B"), "gguf_variant": "UD-Q4_K_XL", "is_lora": False, "max_seq_length": 8192}, t=1200); step("model loads", s == 200, http=s, error=str(j)[:200] if s != 200 else "none")
    CARD = "--card" in sys.argv; CARDNAME = ""; call("/api/system/live"); call("/api/system?gpu_max_age=1&probe_lora_precision=false"); time.sleep(3); s, live = call("/api/system/live"); s2, sy = call("/api/system?gpu_max_age=1&probe_lora_precision=false"); g = (sy.get("gpu") or {}) if s2 == 200 else {}
    if CARD:
        v = subprocess.run(["nvidia-smi", "--query-gpu=name,memory.used,temperature.gpu,power.draw", "--format=csv,noheader,nounits"], capture_output=True, text=True).stdout.strip(); dv = [{k: d.get(k) for k in ("name", "memory_total_gb", "vram_used_gb", "gpu_utilization_pct", "temperature_c", "power_draw_w", "power_limit_w")} for d in g.get("devices") or []]; d0 = dv[0] if dv else {}
        near = lambda a, b, r: a is not None and abs(a - b) <= r; sm = [z.strip() for z in v.splitlines()[0].split(",")] if v else []; num = lambda z: float(z) if re.match(r"^[\d.]+$", z) else None
        ok = bool(sm) and near(d0.get("vram_used_gb"), num(sm[1]) / 1024, 0.7) and (num(sm[2]) is None or near(d0.get("temperature_c"), num(sm[2]), 10)) and (num(sm[3]) is None or d0.get("power_draw_w") is not None) and d0.get("gpu_utilization_pct") is not None; CARDNAME = re.sub("NVIDIA|GeForce", "", sm[0]).strip() if sm else ""
        step("live monitor: real values of the card", ok, studio=dv, nvidia_smi=v)
    c = live.get("cpu") or {} if s == 200 else {}; step("live monitor: counters", s == 200 and c.get("per_core_percent") and live.get("network") and (live.get("process") or {}).get("processes"), cpu=c.get("name"), cores=len(c.get("per_core_percent") or []), disk=live.get("disk") if s == 200 else live, software=live.get("software") if s == 200 else "")
    from playwright.sync_api import sync_playwright
    with sync_playwright() as pw:
        q = pw.chromium.launch(channel=os.environ.get("CAND_CHANNEL") or None).new_page(viewport={"width": 1400, "height": 900}); errs = []; q.on("pageerror", lambda e: errs.append(str(e)[:200])); q.set_default_timeout(60000)
        try:
            q.goto(B, wait_until="domcontentloaded"); q.locator("#password").wait_for(state="visible"); q.wait_for_timeout(1500); q.fill("#password", PW); q.locator('button[type="submit"]').click(); box = q.locator('textarea[aria-label="Message input"]'); box.wait_for(state="visible"); step("page opens, sign in", True)
            q.wait_for_timeout(2500); box.click(); box.fill("What is the capital of France? Answer with one word."); q.locator('button[aria-label="Send message"]').click(); t = time.time(); got = ""
            while time.time() - t < 240 and not re.search("Paris", got):
                q.wait_for_timeout(1000); m = q.locator('[data-role="assistant"]'); got = m.last.inner_text() if m.count() else ""
            step("chat in the browser", "Paris" in got, answer=got[-300:], seconds=round(time.time() - t))
        except Exception as e: step("page", False, error=repr(e)[:600])
        n0 = len(errs); chat_errs = errs[:]; pages = {}
        def look(name, path, ready, words=(), then=None):   # the pages that are new in this release: these decide
            k = len(errs); t = time.time()
            try:
                q.goto(B + path, wait_until="domcontentloaded", timeout=60000); q.locator(ready).first.wait_for(state="visible"); then and then(); q.wait_for_timeout(5000); x = q.locator("body").inner_text(); miss = [w for w in words if w.lower() not in x.lower()]; wrong = [w for w in ("Something went wrong", "Unexpected Application Error") if w.lower() in x.lower()]
                q.screenshot(path=OUT + f".{name}.png"); step("page " + name, not (miss or wrong or errs[k:]), missing=miss, wrong=wrong, errors=errs[k:][:3], seconds=round(time.time() - t), text=" ".join(x.split())[-500:] if name == "monitor" or miss else "")
            except Exception as e:
                try: q.screenshot(path=OUT + f".{name}.png")
                except Exception: pass
                step("page " + name, False, error=repr(e)[:400], errors=errs[k:][:3])
        look("audio", "/audio", '[data-testid="audio-composer"]'); look("monitor", "/monitor", 'button:has-text("Detailed")', ["CPU"] + ([CARDNAME] if CARDNAME else []))
        look("monitor-detailed", "/monitor", 'button:has-text("Detailed")', ["CPU"] + ([CARDNAME] if CARDNAME else []), lambda: q.locator('button:has-text("Detailed")').first.click())
        look("images", "/images", '[data-testid="images-composer"]'); look("picture-library", "/library?show=images", "main, #root"); look("audio-library", "/library?show=audio", "main, #root")
        look("model-providers", "/chat", 'button[aria-label="Settings"]:visible', ["Model providers"], lambda: (q.locator('button[aria-label="Settings"]:visible').first.click(), q.locator('[data-testid="settings-tab-connections"]').first.click()))
        try:   # a walk through all pages of the router: information
            q.screenshot(path=OUT + ".png")
            for r in ("chat", "audio", "monitor", "images", "video", "hub", "studio", "library", "data-recipes", "projects", "translate", "export", "tasks", "characters", "assistants", "api-monitor", "settings"):
                k = len(errs); q.goto(B + "/" + r, wait_until="domcontentloaded", timeout=30000); q.wait_for_timeout(2500); x = q.locator("body").inner_text(); why = [e for e in errs[k:]][:2] + (["nearly empty page"] if len(x) < 80 else []) + [w for w in ("Something went wrong", "Not Found", "Unexpected Application Error") if w.lower() in x.lower()]
                pages[r] = why or "ok"
                if r in ("audio", "monitor") or why: q.screenshot(path=OUT + f".{r}.png")
        except Exception as e: pages["stopped"] = repr(e)[:300]
        step("walk through the pages (information)", True, not_ok={k: v for k, v in pages.items() if v != "ok"}, opened=len(pages)); errs = chat_errs
        step("no script error in the page", not errs, errors=errs[:5])
finally:
    subprocess.run(["taskkill", "/F", "/T", "/PID", str(p.pid)], capture_output=True) if WIN else p.terminate()
print("BROWSER", "FAIL %s" % bad if bad else "PASS"); sys.exit(bool(bad))
